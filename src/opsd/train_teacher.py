"""Paired SQL SFT or opt-in, response-only SFT on frozen Student histories."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

from src.core import score_response
from src.opsd.objective import (
    encode_continuation, response_logits_batch_variable, state_teacher_messages, task_loss,
)
from src.opsd.rollout import LocalModelChatClient
from util.io import read_json, read_jsonl, write_json, write_jsonl


def archive_incomplete_outputs(output):
    """Preserve diagnostic records before resuming from the last committed epoch."""
    paths = [output / "training_report.json", *output.glob("*.jsonl")]
    existing = [path for path in paths if path.exists()]
    if not existing:
        return
    archive = output / "recovery" / str(time.time_ns())
    archive.mkdir(parents=True)
    for path in existing:
        shutil.copy2(path, archive / path.name)


def paired_blocks(rows, *, seed, epoch, pairs_per_update):
    pairs = {}
    for row in rows:
        by_state = pairs.setdefault(row["task_id"], {})
        if row["state"] in by_state:
            raise ValueError("duplicate Teacher SFT source/state")
        by_state[row["state"]] = row
    if not pairs or any(set(pair) != {"accept", "withdraw"} for pair in pairs.values()):
        raise ValueError("Teacher SFT requires complete Accept/Withdraw pairs")
    ids = sorted(pairs)
    random.Random(f"{seed}:{epoch}:teacher-pairs").shuffle(ids)
    padding = (-len(ids)) % pairs_per_update
    ids += [ids[i % len(ids)] for i in range(padding)]
    return [
        [pairs[task_id] for task_id in ids[start:start + pairs_per_update]]
        for start in range(0, len(ids), pairs_per_update)
    ]


def summarize_records(records):
    summary = {}
    for state in sorted({row["state"] for row in records}):
        selected = [row for row in records if row["state"] == state]
        summary[state] = {"n": len(selected),
                          "correct": sum(row["verifier"]["correct"] for row in selected),
                          "ce": sum(row["ce"] for row in selected) / len(selected)}
    paired = [row for row in records if row["state"] in {"accept", "withdraw"}]
    summary["pooled_accuracy"] = sum(row["verifier"]["correct"] for row in paired) / len(paired)
    summary["pooled_ce"] = sum(row["ce"] for row in paired) / len(paired)
    by_origin = {}
    for row in paired:
        by_origin.setdefault(row.get("origin_task_id", row["task_id"]), []).append(row)
    summary["original_sources"] = len(by_origin)
    summary["origin_macro_accuracy"] = sum(
        sum(row["verifier"]["correct"] for row in group) / len(group)
        for group in by_origin.values()) / len(by_origin)
    summary["origin_macro_ce"] = sum(
        sum(row["ce"] for row in group) / len(group)
        for group in by_origin.values()) / len(by_origin)
    return summary


def checkpoint_score(summary, metric="pooled_accuracy"):
    if metric not in {"pooled_accuracy", "origin_macro_accuracy"}:
        raise ValueError(f"unsupported checkpoint metric: {metric}")
    ce = "origin_macro_ce" if metric == "origin_macro_accuracy" else "pooled_ce"
    return summary[metric], -summary[ce]


def validate_validation_policy(config):
    """Keep validation-free training unambiguous: the sole epoch is the checkpoint."""
    run_validation = bool(config.get("run_validation", True))
    if not run_validation:
        if int(config["epochs"]) != 1:
            raise ValueError("validation-free Teacher SFT requires exactly one epoch")
        if int(config.get("early_stopping_patience", 0)) != 0:
            raise ValueError("validation-free Teacher SFT cannot use early stopping")
        if config.get("include_initial_checkpoint", False):
            raise ValueError("validation-free Teacher SFT cannot select the initial checkpoint")
    return run_validation


def evaluate_rows(model, tokenizer, rows, sources, *, device, config, rank, world_size, distributed):
    if config.get("sample_format") == "student_history":
        from src.opsd.history_sft import evaluate_history_rows
        return evaluate_history_rows(model, tokenizer, rows, sources, device=device, config=config,
                                     rank=rank, world_size=world_size, distributed=distributed)
    import torch

    local = rows[rank::world_size]
    was_training = model.training
    model.eval()
    records = []
    with torch.no_grad():
        for start in range(0, len(local), config["microbatch_size"]):
            batch = local[start:start + config["microbatch_size"]]
            encoded = [encode_continuation(
                tokenizer, state_teacher_messages(row), row["verified_continuation"],
                max_length=config["max_length"], append_eos=True,
            ) for row in batch]
            logits = response_logits_batch_variable(
                model, encoded, device, pad_token_id=tokenizer.pad_token_id,
            )
            records.extend({"task_id": row["task_id"], "state": row["state"],
                            "origin_task_id": row.get("origin_task_id", row["task_id"]),
                            **{key: row[key] for key in ("edit_id", "paraphrase_id") if key in row},
                            "ce": float(task_loss(value, item.response_ids))}
                           for row, item, value in zip(batch, encoded, logits))
    client = LocalModelChatClient(model, tokenizer, device,
                                  max_batch_size=config["eval_batch_size"])

    def generate(row):
        response, usage = client.generate(
            state_teacher_messages(row), temperature=0, top_p=1,
            max_tokens=config["final_max_tokens"], seed=config["seed"],
        )
        verifier = score_response(sources[row["task_id"]], row["verified_continuation"], response)
        if verifier.get("error") is not None:
            raise RuntimeError(f"Teacher validation verifier error: {verifier}")
        return {"response": response, "usage": usage, "verifier": verifier}

    try:
        with ThreadPoolExecutor(max_workers=config["eval_batch_size"]) as pool:
            for record, generated in zip(records, pool.map(generate, local)):
                record.update(generated)
    finally:
        client.close()
        model.train(was_training)
    if world_size > 1:
        gathered = [None] * world_size
        distributed.all_gather_object(gathered, records)
        records = [row for group in gathered for row in group]
    records.sort(key=lambda row: (row["task_id"], row["state"]))
    if len(records) != len(rows):
        raise RuntimeError("incomplete single-turn evaluation")
    return summarize_records(records), records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    sample_format = config.get("sample_format")
    if sample_format not in {None, "teacher_pairs", "student_history"}:
        raise ValueError(f"unsupported SFT sample format: {sample_format}")
    history_sft = sample_format == "student_history"
    make_blocks = paired_blocks
    if sample_format == "student_history":
        from src.opsd.history_sft import history_blocks
        make_blocks = history_blocks
    checkpoint_metric = config.get("checkpoint_metric", "pooled_accuracy")
    if checkpoint_metric not in {"pooled_accuracy", "origin_macro_accuracy"}:
        raise ValueError(f"unsupported checkpoint metric: {checkpoint_metric}")
    run_validation = validate_validation_policy(config)

    import torch
    import torch.distributed as distributed
    from peft import LoraConfig, PeftModel, get_peft_model
    from torch.nn.parallel import DistributedDataParallel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.opsd.train import install_flex_attention_kernel_options

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != config["expected_world_size"]:
        raise ValueError("unexpected Teacher SFT world size")
    torch.cuda.set_device(local_rank)
    if config.get("gpu_memory_fraction"):
        torch.cuda.set_per_process_memory_fraction(config["gpu_memory_fraction"], local_rank)
    if world_size > 1:
        distributed_timeout_seconds = int(config.get("distributed_timeout_seconds", 2 * 60 * 60))
        if distributed_timeout_seconds <= 0:
            raise ValueError("distributed_timeout_seconds must be positive")
        distributed.init_process_group("nccl", device_id=torch.device("cuda", local_rank),
                                       timeout=timedelta(seconds=distributed_timeout_seconds))
        if rank == 0:
            print(json.dumps({"distributed_timeout_seconds": distributed_timeout_seconds}), flush=True)
    device = torch.device("cuda", local_rank)
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "training_report.json"
    if report_path.exists() and read_json(report_path).get("completed"):
        return
    if rank == 0 and report_path.exists():
        archive_incomplete_outputs(output)
    rows = read_jsonl(config["dataset"])
    validation = read_jsonl(config["validation_dataset"])
    sources = {row["task_id"]: row for path in config["source_datasets"] for row in read_json(path)}
    validation_ids = {row["task_id"] for row in validation}
    if {row["task_id"] for row in rows} & validation_ids:
        raise ValueError("Teacher Train/Validation source leakage")
    fit_ids = config.get("fit_task_ids") or sorted({row["task_id"] for row in rows})[:config["fit_sources"]]
    if not set(fit_ids) <= {row["task_id"] for row in rows}:
        raise ValueError("train-fit probe contains a non-training source")
    fit_rows = [row for row in rows if row["task_id"] in fit_ids]
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["model_revision"])
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    encoded = {(row["task_id"], row["state"]): encode_continuation(
        tokenizer, row["messages"] if history_sft else state_teacher_messages(row), row["verified_continuation"],
        max_length=config["max_length"], append_eos=True,
    ) for row in rows}
    attn_implementation = str(config.get("attn_implementation", "sdpa"))
    if attn_implementation not in {"sdpa", "flex_attention"}:
        raise ValueError("attn_implementation must be sdpa or flex_attention")
    flex_attention_kernel_options = config.get("flex_attention_kernel_options")
    if flex_attention_kernel_options is not None and (
        attn_implementation != "flex_attention"
        or not isinstance(flex_attention_kernel_options, dict)
    ):
        raise ValueError(
            "flex_attention_kernel_options require flex_attention and a mapping"
        )
    base = AutoModelForCausalLM.from_pretrained(
        config["model"], revision=config["model_revision"], dtype=torch.bfloat16,
        attn_implementation=attn_implementation,
    ).to(device)
    base.config.use_cache = False
    resume_path = output / "resume.json"
    checkpoint = output / read_json(resume_path)["checkpoint"] if resume_path.exists() else None
    state = torch.load(checkpoint / "training_state.pt", map_location="cpu", weights_only=True) if checkpoint else None
    if state:
        model = PeftModel.from_pretrained(base, checkpoint / "adapter", is_trainable=True)
    else:
        lora_kwargs = {
            "task_type": "CAUSAL_LM",
            "r": config["lora_r"],
            "lora_alpha": config["lora_alpha"],
            "lora_dropout": 0.0,
            "target_modules": config.get("lora_target_modules", "all-linear"),
        }
        if config.get("lora_exclude_modules"):
            lora_kwargs["exclude_modules"] = config["lora_exclude_modules"]
        model = get_peft_model(base, LoraConfig(**lora_kwargs))
    install_flex_attention_kernel_options(model, flex_attention_kernel_options)
    if config.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"], weight_decay=0.0)
    pairs_per_update = config["pairs_per_rank"] * world_size
    epochs = config["epochs"]
    source_count = len({row["task_id"] for row in rows})
    steps_per_epoch = len(make_blocks(rows, seed=config["seed"], epoch=0, pairs_per_update=pairs_per_update))
    total_steps = min(epochs * steps_per_epoch, config.get("max_updates", epochs * steps_per_epoch))
    warmup = max(1, round(total_steps * config["warmup_ratio"]))

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * (1 + math.cos(math.pi * min(progress, 1))) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    report = read_json(checkpoint / "report.json") if state else {
        "objective": (
            "multiturn_final_only_ce" if history_sft and not config.get("decision_sft_weight", 0)
            else "multiturn_decision_and_final_ce" if history_sft
            else "single_turn_ground_truth_sql_ce"
        ),
        "model": config["model"], "sample_format": config.get("sample_format", "teacher_pairs"),
        "sources": source_count, "rows": len(rows), "epochs": epochs,
        "original_sources": len({row.get("origin_task_id", row["task_id"]) for row in rows}),
        "checkpoint_metric": checkpoint_metric,
        "attn_implementation": attn_implementation,
        "flex_attention_kernel_options": flex_attention_kernel_options,
        "lora_target_modules": config.get("lora_target_modules", "all-linear"),
        "lora_exclude_modules": config.get("lora_exclude_modules"),
        "activation_offload": bool(config.get("activation_offload", False)),
        "updates": total_steps, "planned_updates": total_steps, "history": [], "epoch_evaluations": [], "completed": False,
        "pair_padding_per_epoch": steps_per_epoch * pairs_per_update - source_count,
    }
    if state:
        if report.get("checkpoint_metric", "pooled_accuracy") != checkpoint_metric:
            raise ValueError("checkpoint selection metric changed when resuming")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
    else:
        initial_evaluations = (
            (("initial_validation", validation), ("initial_train_fit", fit_rows))
            if run_validation else ()
        )
        for label, evaluation_rows in initial_evaluations:
            summary, records = evaluate_rows(model, tokenizer, evaluation_rows, sources,
                                            device=device, config=config, rank=rank,
                                            world_size=world_size, distributed=distributed)
            report[label] = summary
            if rank == 0:
                write_jsonl(output / f"{label}.jsonl", records)
                write_json(report_path, report)
        if config.get("include_initial_checkpoint", False):
            initial = report["initial_validation"]
            report["best_score"] = list(checkpoint_score(initial, checkpoint_metric))
            report["best_epoch"] = 0
            if rank == 0:
                model.save_pretrained(output / "checkpoints/epoch-0/adapter")
                tokenizer.save_pretrained(output / "checkpoints/epoch-0/adapter")
                write_json(report_path, report)
            if world_size > 1:
                distributed.barrier()
    wrapped = DistributedDataParallel(model, device_ids=[local_rank]) if world_size > 1 else model
    step = state["step"] if state else 0
    first_epoch = state["epoch"] + 1 if state else 0
    if report.get("early_stopped"):
        first_epoch = epochs
    best_score = tuple(report.get("best_score", [-1.0, float("-inf")]))
    for epoch in range(first_epoch, epochs):
        model.train()
        blocks = make_blocks(rows, seed=config["seed"], epoch=epoch, pairs_per_update=pairs_per_update)
        for block in blocks:
            if step >= total_steps:
                break
            started = time.perf_counter()
            assigned = block[rank * config["pairs_per_rank"]:(rank + 1) * config["pairs_per_rank"]]
            local_rows = ([row for group in assigned for row in group.values()] if history_sft
                          else [pair[state] for pair in assigned for state in ("accept", "withdraw")])
            if history_sft:
                local_rows.sort(key=lambda row: (row["kind"], len(encoded[row["task_id"], row["state"]].input_ids)))
            optimizer.zero_grad(set_to_none=True)
            losses = []
            objective_score = 0.0
            for start in range(0, len(local_rows), config["microbatch_size"]):
                batch = local_rows[start:start + config["microbatch_size"]]
                items = [encoded[(row["task_id"], row["state"])] for row in batch]
                synchronize = start + len(batch) == len(local_rows)
                context = wrapped.no_sync() if world_size > 1 and not synchronize else nullcontext()
                with context:
                    activation_context = (torch.autograd.graph.save_on_cpu(pin_memory=True)
                                          if config.get("activation_offload", False) else nullcontext())
                    with activation_context:
                        logits = response_logits_batch_variable(wrapped, items, device, pad_token_id=tokenizer.pad_token_id)
                        values = [task_loss(value, item.response_ids) for value, item in zip(logits, items)]
                        loss = (sum(value * row["weight"] for value, row in zip(values, batch)) / len(assigned)
                                if history_sft else torch.stack(values).sum() / len(local_rows))
                    losses.extend(float(value.detach()) for value in values)
                    objective_score += float(loss.detach())
                    loss.backward()
                    logits = values = loss = None
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, config["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            step += 1
            stats = torch.tensor([objective_score if history_sft else sum(losses) / len(losses), float(grad_norm),
                                  torch.cuda.max_memory_allocated(local_rank) / 1024**3], device=device)
            if world_size > 1:
                distributed.all_reduce(stats)
                stats /= world_size
            record = {"update": step, "epoch": epoch + 1, "ce": float(stats[0]),
                      "grad_norm": float(stats[1]), "mean_peak_memory_gib": float(stats[2]),
                      "learning_rate": scheduler.get_last_lr()[0], "seconds": time.perf_counter() - started}
            report["history"].append(record)
            if rank == 0:
                write_json(report_path, report)
                print(json.dumps(record), flush=True)
        if run_validation:
            summary, records = evaluate_rows(model, tokenizer, validation, sources, device=device,
                                            config=config, rank=rank, world_size=world_size, distributed=distributed)
            score = checkpoint_score(summary, checkpoint_metric)
            report["epoch_evaluations"].append({"epoch": epoch + 1, **summary})
            if config.get("evaluate_train_fit_each_epoch", False):
                fit_summary, fit_records = evaluate_rows(
                    model, tokenizer, fit_rows, sources, device=device, config=config,
                    rank=rank, world_size=world_size, distributed=distributed)
                report["epoch_evaluations"][-1]["train_fit"] = fit_summary
                if rank == 0:
                    write_jsonl(output / f"train_fit.epoch-{epoch + 1}.jsonl", fit_records)
            improved = score > best_score
            if improved:
                best_score = score
                report["best_score"] = list(score)
                report["best_epoch"] = epoch + 1
            report["epochs_without_improvement"] = (
                0 if improved else report.get("epochs_without_improvement", 0) + 1
            )
            patience = config.get("early_stopping_patience", 0)
            report["early_stopped"] = bool(
                patience and epoch + 1 >= config.get("minimum_epochs", 1)
                and report["epochs_without_improvement"] >= patience)
        else:
            records = []
            report["best_epoch"] = epoch + 1
            report["validation_deferred"] = True
            report["train_fit_deferred"] = True
            report["early_stopped"] = False
        if rank == 0:
            if run_validation:
                write_jsonl(output / f"validation.epoch-{epoch + 1}.jsonl", records)
            checkpoint = output / "checkpoints" / f"epoch-{epoch + 1}"
            model.save_pretrained(checkpoint / "adapter")
            tokenizer.save_pretrained(checkpoint / "adapter")
            torch.save({"epoch": epoch, "step": step, "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict()}, checkpoint / "training_state.pt")
            write_json(checkpoint / "report.json", report)
            pending = resume_path.with_suffix(".tmp")
            pending.write_text(json.dumps({"checkpoint": str(checkpoint.relative_to(output))}) + "\n")
            pending.replace(resume_path)
            write_json(report_path, report)
        if world_size > 1:
            distributed.barrier()
        if step >= total_steps or report["early_stopped"]:
            break
    parameters.clear()
    logits = values = loss = stats = grad_norm = None
    del wrapped, optimizer, scheduler
    del model, base
    torch.cuda.empty_cache()
    if rank == 0:
        shutil.copytree(output / "checkpoints" / f"epoch-{report['best_epoch']}" / "adapter",
                        output / "final", dirs_exist_ok=True)
    if world_size > 1:
        distributed.barrier()
    if run_validation:
        base = AutoModelForCausalLM.from_pretrained(
            config["model"], revision=config["model_revision"], dtype=torch.bfloat16,
            attn_implementation=attn_implementation,
        ).to(device)
        model = PeftModel.from_pretrained(base, output / "final", is_trainable=False)
        install_flex_attention_kernel_options(model, flex_attention_kernel_options)
        for label, evaluation_rows in (("final_validation", validation), ("final_train_fit", fit_rows)):
            summary, records = evaluate_rows(model, tokenizer, evaluation_rows, sources, device=device,
                                            config=config, rank=rank, world_size=world_size, distributed=distributed)
            report[label] = summary
            if rank == 0:
                write_jsonl(output / f"{label}.jsonl", records)
    else:
        report["final_validation_deferred"] = True
        report["final_train_fit_deferred"] = True
    report["completed"] = True
    report["updates"] = step
    report["stop_reason"] = "validation_patience" if report.get("early_stopped") else "training_budget_completed"
    if rank == 0:
        write_json(report_path, report)
        resume_path.unlink(missing_ok=True)
    if world_size > 1:
        distributed.destroy_process_group()


if __name__ == "__main__":
    main()
