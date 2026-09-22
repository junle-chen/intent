"""Checkpoint/resume hooks for an isolated OPSD trainer snapshot."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random

import torch


ROUTING_KEYS = {
    "output", "execution_host", "train_gpus", "user_base_url",
    "student_vllm_base_url", "checkpoint_updates", "checkpoint_every",
    "student_vllm_keep_last_adapters",
    "resume_checkpoint", "max_updates", "run_pretraining_validation",
    "run_final_validation", "save_optimizer_checkpoint",
    "resume_execution_overrides",
}

EXECUTION_DEFAULTS = {
    "student_generation_backend": "hf",
    "student_vllm_max_num_seqs": None,
    "student_forward_batch_size": 1,
    "student_forward_token_budget": None,
    "distributed_timeout_seconds": 7200,
}


def save_epoch_checkpoint(model, tokenizer, optimizer, *, output, update, config,
                          rank, world_size, distributed, save_adapter):
    state = {"python": random.getstate(), "torch": torch.get_rng_state(),
             "cuda": torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None}
    if world_size > 1:
        states = [None] * world_size
        distributed.all_gather_object(states, state)
    else:
        states = [state]
    directory = Path(output) / "checkpoints" / f"update-{update}"
    try:
        error = None
        if rank == 0:
            try:
                pending = directory.with_name(directory.name + ".incomplete")
                if directory.exists():
                    raise FileExistsError(f"checkpoint already exists: {directory}")
                pending.mkdir(parents=True, exist_ok=False)
                save_adapter(model, tokenizer, pending / "adapter")
                torch.save({"completed_updates": update, "optimizer": optimizer.state_dict(),
                            "rng_by_rank": states, "config": config}, pending / "training_state.pt")
                (pending / "checkpoint.json").write_text(json.dumps({
                    "completed": True, "update": update, "world_size": world_size,
                    "optimizer_continues": True,
                    "automatic_resume_implemented": False,
                }, indent=2) + "\n")
                pending.rename(directory)
            except Exception as caught:
                error = caught
        status = [None if error is None else f"{type(error).__name__}: {error}"]
        if world_size > 1:
            distributed.broadcast_object_list(status, src=0)
        if status[0] is not None:
            if error is not None:
                raise error
            raise RuntimeError(f"rank-0 epoch checkpoint failed: {status[0]}")
    finally:
        random.setstate(state["python"])
        torch.set_rng_state(state["torch"])
        if state["cuda"] is not None:
            torch.cuda.set_rng_state(state["cuda"])


def training_contract(config):
    return {k: v for k, v in config.items() if k not in ROUTING_KEYS}


def validate_resume_contract(saved, current):
    """Allow only explicitly recorded execution changes; keep method/data strict."""
    before, after = training_contract(saved), training_contract(current)
    changes = current.get("resume_execution_overrides", {})
    for key, change in changes.items():
        if key not in EXECUTION_DEFAULTS or set(change) != {"from", "to"}:
            raise ValueError(f"invalid resume execution override: {key}")
        old = before.get(key, EXECUTION_DEFAULTS[key])
        new = after.get(key, EXECUTION_DEFAULTS[key])
        # A subsequent resume already contains the recorded execution transition.
        if new != change["to"] or old not in (change["from"], change["to"]):
            raise ValueError(f"resume execution override does not match config: {key}")
        before.pop(key, None)
        after.pop(key, None)
    if before != after:
        raise ValueError("resume would change the training contract")
    return changes


def restore_training_state(model, optimizer, state, *, rank, world_size, load_adapter):
    if len(state["rng_by_rank"]) != world_size:
        raise ValueError("resume requires the original number of training ranks")
    load_adapter(model)
    optimizer.load_state_dict(state["optimizer"])
    restored = optimizer.state_dict()
    if restored["param_groups"] != state["optimizer"]["param_groups"]:
        raise ValueError("optimizer parameter groups did not restore exactly")
    for key, values in state["optimizer"]["state"].items():
        for name, expected in values.items():
            actual = restored["state"][key][name]
            equal = (torch.equal(actual.cpu(), expected.cpu())
                     if isinstance(expected, torch.Tensor) else actual == expected)
            if not equal:
                raise ValueError(f"optimizer state did not restore: {key}/{name}")
    return state["rng_by_rank"][rank]


def restore_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def restore_checkpoint(config, model, optimizer, *, rank, world_size):
    source = config.get("resume_checkpoint")
    if not source:
        return None
    source = Path(source).resolve()
    hashes = json.loads((source / "recovery_hashes.json").read_text())
    for name, expected in hashes.items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"checkpoint file changed: {name}")
    meta = json.loads((source / "recovery.json").read_text())
    state = torch.load(source / "training_state.pt", map_location="cpu", weights_only=False)
    validate_resume_contract(state["config"], config)
    if not json.loads((source / "checkpoint.json").read_text())["completed"]:
        raise ValueError("checkpoint is incomplete")
    if meta["update"] != state["completed_updates"]:
        raise ValueError("checkpoint update mismatch")
    from peft import set_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights

    def load_adapter(student):
        weights = load_peft_weights(str(source / "adapter"), device="cpu")
        result = set_peft_model_state_dict(student, weights, adapter_name="default")
        missing = [key for key in result.missing_keys if "lora_" in key]
        if missing or result.unexpected_keys:
            raise ValueError(f"adapter state mismatch: {missing}, {result.unexpected_keys}")

    rng = restore_training_state(model, optimizer, state, rank=rank,
                                 world_size=world_size, load_adapter=load_adapter)
    return {"update": state["completed_updates"], "rng": rng,
            "report": meta["report"], "logs": meta["logs"], "source": str(source)}


def initialize_logs(output, resume, rank):
    for name in (f"online_rollouts.rank-{rank}.jsonl",
                 f"student_final_responses.rank-{rank}.jsonl"):
        target = Path(output) / name
        if target.exists():
            raise FileExistsError("use a new output directory when resuming")
        data = b""
        if resume:
            info = resume["logs"][str(rank)][name]
            with Path(info["path"]).open("rb") as handle:
                data = handle.read(info["bytes"])
            if len(data) != info["bytes"] or hashlib.sha256(data).hexdigest() != info["sha256"]:
                raise ValueError("saved rollout prefix changed since checkpoint")
        target.write_bytes(data)


def save_checkpoint(model, tokenizer, optimizer, *, output, update, config,
                    rank, world_size, distributed, save_adapter, report):
    output = Path(output).resolve()
    logs = {}
    for name in (f"online_rollouts.rank-{rank}.jsonl",
                 f"student_final_responses.rank-{rank}.jsonl"):
        path = output / name
        data = path.read_bytes()
        logs[name] = {"path": str(path), "bytes": len(data),
                      "sha256": hashlib.sha256(data).hexdigest()}
    gathered = [None] * world_size
    if world_size > 1:
        distributed.all_gather_object(gathered, logs)
    else:
        gathered[0] = logs

    def save_with_report(student, tok, destination):
        save_adapter(student, tok, destination)
        (destination.parent / "recovery.json").write_text(json.dumps({
            "format": 1, "update": update, "report": report,
            "logs": {str(i): value for i, value in enumerate(gathered)},
            "resume_entrypoint": "src.opsd.resumable_checkpoint",
        }, indent=2) + "\n")

    save_epoch_checkpoint(model, tokenizer, optimizer, output=output, update=update,
                          config=config, rank=rank, world_size=world_size,
                          distributed=distributed, save_adapter=save_with_report)
    error = [None]
    if rank == 0:
        try:
            directory = output / "checkpoints" / f"update-{update}"
            names = ["training_state.pt", "recovery.json", "checkpoint.json"]
            names += [str(p.relative_to(directory)) for p in (directory / "adapter").iterdir()
                      if p.is_file()]
            hashes = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                      for name in names}
            pending = directory / "recovery_hashes.json.pending"
            pending.write_text(json.dumps(hashes, indent=2) + "\n")
            pending.replace(directory / "recovery_hashes.json")
        except Exception as caught:
            error[0] = repr(caught)
    if world_size > 1:
        distributed.broadcast_object_list(error, src=0)
    if error[0]:
        raise RuntimeError(f"checkpoint integrity record failed: {error[0]}")


def instrument_trainer(source):
    """Patch reviewed lifecycle anchors, leaving the loss/optimizer code intact."""
    replacements = [
        ('    run_pretraining_validation = bool(config.get("run_pretraining_validation", True))\n',
         '''    from src.opsd.resumable_checkpoint import (
        restore_checkpoint, restore_rng, initialize_logs, save_checkpoint,
    )
    resume = restore_checkpoint(config, student, optimizer, rank=rank, world_size=world_size)
    resume_update = resume["update"] if resume else 0
    if resume_update >= len(schedule):
        raise ValueError("resume checkpoint already covers the requested schedule")
    if resume and config.get("run_pretraining_validation", True):
        raise ValueError("resume must skip pretraining validation")
    run_pretraining_validation = bool(config.get("run_pretraining_validation", True))
'''),
        ('student_client, publisher, student, completed_updates=0,',
         'student_client, publisher, student, completed_updates=resume_update,'),
        ('    if rank == 0:\n        write_json(output / "config.json", config)\n',
         '''    if resume:
        report["history"] = resume["report"]["history"]
        if len(report["history"]) != resume_update:
            raise ValueError("checkpoint report does not cover its updates")
        report["resumed_from"] = resume["source"]
        report["resume_execution_overrides"] = config.get("resume_execution_overrides", {})
    if rank == 0:
        if (output / "training_report.json").exists():
            raise FileExistsError("use a new output directory for training/resume")
        write_json(output / "config.json", config)
'''),
        ('    rollout_log.write_text("", encoding="utf-8")\n    response_log.write_text("", encoding="utf-8")\n',
         '''    initialize_logs(output, resume, rank)
    if resume:
        restore_rng(resume["rng"])
'''),
        ('        for update, global_block in enumerate(schedule, start=1):\n',
         '''        for update, global_block in enumerate(schedule, start=1):
            if update <= resume_update:
                continue
'''),
        ('                print(json.dumps(record, ensure_ascii=False), flush=True)\n        if world_size > 1:\n',
         '''                print(json.dumps(record, ensure_ascii=False), flush=True)
            interval = int(config.get("checkpoint_every", 0))
            if ((interval and update % interval == 0)
                    or update in config.get("checkpoint_updates", [])
                    or update == len(schedule)):
                save_checkpoint(
                    student, tokenizer, optimizer, output=output, update=update,
                    config=config, rank=rank, world_size=world_size,
                    distributed=distributed, save_adapter=save_adapter, report=report,
                )
        if world_size > 1:
'''),
    ]
    for before, after in replacements:
        if source.count(before) != 1:
            raise ValueError(f"trainer resume anchor changed: {before[:75]!r}")
        source = source.replace(before, after)
    return source
