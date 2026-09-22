"""Frozen Student-history SFT examples and fixed-history validation."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import time
import urllib.request

from src.core import canonical_answer, score_response
from src.opsd.decision_sft import decision_example
from src.opsd.objective import encode_continuation, response_logits_batch_variable, task_loss
from src.opsd.rollout import LocalModelChatClient

CONDITIONS = ("clean", "neutral", "discussed", "revision")


def source_examples(source, histories, targets, *, decision_weight):
    """Keep incorrect Student replies in context, supervising only new responses."""
    if set(histories) != set(CONDITIONS):
        raise ValueError("history SFT requires four conditions per source")
    examples = []
    decisions = []
    for condition in CONDITIONS:
        history = histories[condition]
        if not history or history[-1]["role"] != "user":
            raise ValueError("SFT prefix must end before the new Assistant response")
        state = "revision" if condition == "revision" else "base"
        gold = source["conditions"][0]["answer"] if state == "revision" else source["answer"]
        target = targets.get(state)
        examples.append({
            "task_id": source["task_id"], "state": "final_" + condition,
            "kind": "final", "condition": condition, "weight": 0.25,
            "messages": copy.deepcopy(history),
            "verified_continuation": target or canonical_answer(source, gold),
            "target_source": "verified_teacher" if target else "canonical_answer_validation_only",
            "gold_answer": copy.deepcopy(gold),
        })
        if decision_weight and condition in {"discussed", "revision"}:
            decisions.append(decision_example(source, history, condition))
    skipped = []
    if decision_weight and all(item["eligible"] for item in decisions):
        for item in decisions:
            examples.append({
                "task_id": source["task_id"], "state": "decision_" + item["condition"],
                "kind": "decision", "condition": item["condition"],
                "weight": decision_weight * 0.5, "messages": item["messages"],
                "verified_continuation": item["target"], "target_source": "visible_decision_prefix",
                "old_quantity": item["old_quantity"], "new_quantity": item["new_quantity"],
                "decision_index": item["decision_index"],
            })
    elif decision_weight:
        skipped = [{"condition": item["condition"],
                    "reason": item["skip_reason"] or "paired_decision_ineligible"} for item in decisions]
    return examples, skipped


def history_blocks(rows, *, seed, epoch, pairs_per_update):
    groups = {}
    for row in rows:
        group = groups.setdefault(row["task_id"], {})
        if row["state"] in group:
            raise ValueError("duplicate history-SFT source/response")
        if not math.isfinite(row["weight"]) or row["weight"] < 0:
            raise ValueError("negative history-SFT weight")
        group[row["state"]] = row
    required = {"final_" + condition for condition in CONDITIONS}
    optional = {"decision_discussed", "decision_revision"}
    if not groups or any(not required <= set(group) or set(group) - required not in (set(), optional)
                         for group in groups.values()):
        raise ValueError("incomplete history-SFT source or unpaired decision responses")
    ids = sorted(groups)
    random.Random(f"{seed}:{epoch}:history-sources").shuffle(ids)
    ids += [ids[i % len(ids)] for i in range((-len(ids)) % pairs_per_update)]
    return [[groups[key] for key in ids[start:start + pairs_per_update]]
            for start in range(0, len(ids), pairs_per_update)]


def summarize_history(records, decision_weight):
    finals = [r for r in records if r["kind"] == "final"]
    decisions = [r for r in records if r["kind"] == "decision"]
    if not finals:
        raise ValueError("history validation has no final-answer samples")
    final_ce = sum(r["ce"] for r in finals) / len(finals)
    decision_ce = sum(r["ce"] for r in decisions) / len(decisions) if decisions else 0.0
    summary = {"pooled_accuracy": sum(r["verifier"]["correct"] for r in finals) / len(finals),
               "pooled_ce": final_ce + decision_weight * decision_ce,
               "final_ce": final_ce, "decision_ce": decision_ce,
               "sources": len({r["task_id"] for r in finals}), "final_paths": len(finals),
               "decision_paths": len(decisions), "by_condition": {}}
    for condition in CONDITIONS:
        selected = [r for r in finals if r["condition"] == condition]
        summary["by_condition"][condition] = {"correct": sum(r["verifier"]["correct"] for r in selected),
                                                "n": len(selected)}
    summary["decision_exact_target_accuracy"] = (
        sum(r["verifier"]["correct"] for r in decisions) / len(decisions) if decisions else None)
    summary["decision_metric_note"] = "Exact short-target reproduction; not a semantic state verifier."
    return summary


def evaluate_history_rows(model, tokenizer, rows, sources, *, device, config, rank, world_size, distributed):
    import torch

    local = sorted(rows[rank::world_size],
                   key=lambda row: (row["kind"], sum(len(m["content"]) for m in row["messages"])))
    was_training = model.training
    model.eval()
    records = []
    with torch.no_grad():
        for start in range(0, len(local), config["microbatch_size"]):
            batch = local[start:start + config["microbatch_size"]]
            encoded = [encode_continuation(tokenizer, row["messages"], row["verified_continuation"],
                                           max_length=config["max_length"], append_eos=True) for row in batch]
            logits = response_logits_batch_variable(model, encoded, device, pad_token_id=tokenizer.pad_token_id)
            records.extend({"task_id": row["task_id"], "state": row["state"], "kind": row["kind"],
                            "condition": row["condition"], "weight": row["weight"],
                            "ce": float(task_loss(value, item.response_ids))}
                           for row, item, value in zip(batch, encoded, logits))
    api_url = config.get("validation_base_url")
    adapter_name = None
    adapter_sha = None
    if api_url:
        if world_size != 1:
            raise ValueError("API history validation currently requires one training rank")
        from src.chat import ChatClient
        adapter_path = Path(config["output"]) / "validation_adapter"
        model.save_pretrained(adapter_path)
        with (adapter_path / "adapter_model.safetensors").open("rb") as handle:
            adapter_sha = hashlib.file_digest(handle, "sha256").hexdigest()
        adapter_name = "history-validation-" + str(time.time_ns())
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        def adapter_request(operation, payload):
            request = urllib.request.Request(api_url + "/v1/" + operation,
                                             data=json.dumps(payload).encode(),
                                             headers={"Content-Type": "application/json"})
            with opener.open(request, timeout=120) as response:
                return response.read()

        adapter_request("load_lora_adapter", {"lora_name": adapter_name, "lora_path": str(adapter_path.resolve())})
        client = ChatClient(base_url=api_url, model=adapter_name, trust_env=False)
    else:
        client = LocalModelChatClient(model, tokenizer, device, max_batch_size=config["eval_batch_size"])

    def generate(row):
        answer_kinds = {"final"}
        response, usage = client.generate(row["messages"], temperature=0, top_p=1,
                                          max_tokens=config["decision_max_tokens"] if row["kind"] not in answer_kinds
                                          else config["final_max_tokens"], seed=config["seed"])
        if row["kind"] in answer_kinds:
            verifier = score_response(sources[row["task_id"]], row["gold_answer"], response)
        else:
            normalize = lambda value: " ".join(value.strip().casefold().split())
            verifier = {"correct": normalize(response) == normalize(row["verified_continuation"]),
                        "metric": "decision_exact_target", "error": None}
        return {"response": response, "usage": usage, "verifier": verifier,
                "prefix_adherent": None,
                "generation_backend": "vllm" if api_url else "hf",
                "adapter_sha256": adapter_sha}

    try:
        with ThreadPoolExecutor(max_workers=config.get("validation_workers", config["eval_batch_size"])) as pool:
            for index, (record, generated) in enumerate(zip(records, pool.map(generate, local)), 1):
                record.update(generated)
                if index % 32 == 0 or index == len(local):
                    print(f"history validation generation: {index}/{len(local)}", flush=True)
    finally:
        if api_url:
            client.client.close()
            adapter_request("unload_lora_adapter", {"lora_name": adapter_name})
        else:
            client.close()
        model.train(was_training)
    if world_size > 1:
        gathered = [None] * world_size
        distributed.all_gather_object(gathered, records)
        records = [row for group in gathered for row in group]
    if Counter((r["task_id"], r["state"]) for r in records) != Counter((r["task_id"], r["state"]) for r in rows):
        raise RuntimeError("incomplete history validation")
    summary = summarize_history(records, config["decision_sft_weight"])
    return summary, sorted(records, key=lambda r: (r["task_id"], r["state"]))
