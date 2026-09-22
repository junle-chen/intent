"""Prepare, train, and evaluate the trajectory-matched SFT control for Intent-OPSD."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from typing import Any
import urllib.request

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=False)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CONDITIONS = ("clean", "neutral", "discussed", "revision")
ACTIVE_RUNTIME_PREFIXES = (
    "src/",
    "tasks/",
    "util/",
    "prompts/",
)
ACTIVE_RUNTIME_FILES = {
    "answer_sanitization.py",
    "math_answer.py",
    "artifact_digest.py",
    "task_base.py",
    "utils.py",
    "scripts/evaluate_opsd.py",
}


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    pending.replace(path)


def write_rows(path: Path, values: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in values)
    )
    pending.replace(path)


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def message_digest(messages: list[dict[str, str]]) -> str:
    payload = json.dumps(
        messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def matrix_cell(matrix_path: Path, model_key: str, domain: str) -> tuple[dict, dict]:
    matrix = read(matrix_path)
    if matrix.get("protocol") != "opsd4-trajectory-matched-final-only-sft-v1":
        raise ValueError("unexpected matched-SFT matrix protocol")
    try:
        cell = matrix["cells"][model_key][domain]
    except KeyError as error:
        raise ValueError(f"unknown matched-SFT cell: {model_key}/{domain}") from error
    return matrix, cell


def source_answer(source: dict[str, Any], state: str) -> Any:
    return source["conditions"][0]["answer"] if state == "revision" else source["answer"]


def source_objective_matches(cell: dict, config: dict, report: dict) -> bool:
    expected = cell.get("source_objective", "student_prefix_js")
    if expected not in {"student_prefix_js", "student_prefix_js+response_prefix_forward_kl"}:
        raise ValueError(f"unsupported matched-SFT source objective: {expected}")
    if report.get("objective") != expected:
        return False
    if expected == "student_prefix_js":
        return not config.get("lambda_response_prefix_kl", 0)
    tokens = config.get("response_prefix_kl_tokens", 0)
    weight = float(config.get("lambda_response_prefix_kl", 0))
    return (
        cell.get("source_objective") == expected
        and isinstance(tokens, int) and tokens > 0
        and math.isfinite(weight) and weight > 0
        and report.get("response_prefix_kl_tokens") == tokens
        and report.get("lambda_response_prefix_kl") == weight
    )


def resolve_known_target_exceptions(
    cell: dict[str, Any],
) -> tuple[Path | None, set[tuple[str, str]]]:
    requested = cell.get("allowed_unverified_targets", [])
    if not requested:
        return None, set()
    if not cell.get("known_target_validation_audit") or not cell.get(
        "known_target_validation_audit_sha256"
    ):
        raise ValueError("known target exceptions require a hash-pinned validation audit")
    audit_path = resolve_path(cell["known_target_validation_audit"])
    if digest(audit_path) != cell["known_target_validation_audit_sha256"]:
        raise ValueError("known target validation audit changed")
    audited = {
        (str(row["task_id"]), str(row["state"]))
        for row in read(audit_path).get("failures", [])
    }
    allowed = {
        (str(row["task_id"]), str(row["state"]))
        for row in requested
    }
    if allowed != audited:
        raise ValueError("known target exception allowlist differs from the frozen audit")
    return audit_path, allowed


def source_training_complete(cell: dict, config: dict, report: dict, report_path: Path) -> bool:
    """Accept an explicitly audited epoch when post-training Validation was waived."""
    if report.get("completed") is True:
        return True
    if not cell.get("source_completion_audit"):
        return False
    audit = read(resolve_path(cell["source_completion_audit"]))
    training = audit.get("training", {})
    validation = audit.get("validation", {})
    updates = report.get("updates", 0)
    adapter = report_path.parent / "final/adapter_model.safetensors"
    return bool(
        audit.get("status") == "completed"
        and audit.get("completion_policy") == "one_epoch_then_test_no_validation"
        and audit.get("model") == config["model"]
        and training.get("epoch_completed") is True
        and training.get("adapter_saved") is True
        and training.get("updates") == updates
        and training.get("paths_per_update") == report.get("paths_per_update")
        and validation.get("status") == "waived_after_post_rollout_stall_by_user"
        and validation.get("report_completed_flag_left_unchanged") is True
        and report.get("epochs") == 1 and updates > 0
        and [row["update"] for row in report.get("history", [])] == list(range(1, updates + 1))
        and all(math.isfinite(row["loss"]) and math.isfinite(row["grad_norm"])
                for row in report["history"])
        and audit.get("hashes", {}).get("training_report") == digest(report_path)
        and adapter.is_file() and audit.get("hashes", {}).get("adapter") == digest(adapter)
    )


def collect_occurrences(
    rollout_paths: list[Path],
    *,
    local_sources_per_rank: int,
    expected_world_size: int,
) -> list[dict[str, Any]]:
    """Collect one C/N/D/R prefix bundle for every recorded OPSD4 source visit."""

    if len(rollout_paths) != expected_world_size:
        raise ValueError(
            f"expected {expected_world_size} rollout shards, found {len(rollout_paths)}"
        )
    occurrences: dict[tuple[int, int, str], dict[str, Any]] = {}
    for rank, path in enumerate(rollout_paths):
        for line_number, row in enumerate(read_rows(path), start=1):
            task_id = str(row["task_id"])
            update = int(row["update"])
            state = str(row["state"])
            key = (update, rank, task_id)
            occurrence = occurrences.setdefault(
                key,
                {
                    "update": update,
                    "rank": rank,
                    "task_id": task_id,
                    "first_line": line_number,
                    "histories": {},
                    "targets": {},
                    "provenance": {},
                },
            )
            target = str(row["teacher_competence_continuation"])
            previous_target = occurrence["targets"].setdefault(state, target)
            if previous_target != target:
                raise ValueError("one OPSD4 source visit has inconsistent targets")
            paths = row["paths"]
            diagnostics = row["diagnostics"]
            if len(paths) != len(diagnostics):
                raise ValueError("OPSD4 path/diagnostic count mismatch")
            for path_index, (messages, diagnostic) in enumerate(zip(paths, diagnostics)):
                condition = str(diagnostic["condition"])
                expected_state = "revision" if condition == "revision" else "base"
                if state != expected_state:
                    raise ValueError("OPSD4 condition/state routing mismatch")
                if not diagnostic.get("information_complete"):
                    raise ValueError("matched-SFT prefix is not information complete")
                if not messages or messages[-1].get("role") != "user":
                    raise ValueError("matched-SFT prefix must end at the final User turn")
                if condition in occurrence["histories"]:
                    raise ValueError("duplicate OPSD4 condition within one source visit")
                occurrence["histories"][condition] = copy.deepcopy(messages)
                occurrence["provenance"][condition] = {
                    "rollout": relative(path),
                    "line": line_number,
                    "path_index": path_index,
                    "messages_sha256": message_digest(messages),
                }

    by_update_rank: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for occurrence in occurrences.values():
        by_update_rank[occurrence["update"], occurrence["rank"]].append(occurrence)
    updates = sorted({update for update, _rank in by_update_rank})
    if updates != list(range(1, len(updates) + 1)):
        raise ValueError("OPSD4 updates are not contiguous and one-indexed")
    ordered = []
    for update in updates:
        for rank in range(expected_world_size):
            values = sorted(
                by_update_rank[update, rank], key=lambda row: row["first_line"]
            )
            if len(values) != local_sources_per_rank:
                raise ValueError(
                    f"OPSD4 update {update}/rank {rank} has {len(values)} sources; "
                    f"expected {local_sources_per_rank}"
                )
            for local_index, occurrence in enumerate(values):
                if set(occurrence["histories"]) != set(CONDITIONS):
                    raise ValueError("OPSD4 source visit does not contain C/N/D/R")
                if set(occurrence["targets"]) != {"base", "revision"}:
                    raise ValueError("OPSD4 source visit lacks Base/Revision targets")
                occurrence["local_index"] = local_index
                ordered.append(occurrence)
    return ordered


def build_train_data(
    occurrences: list[dict[str, Any]],
    sources: dict[str, dict[str, Any]],
    condition_weights: dict[str, float],
    verified_targets: dict[tuple[str, str], str],
    *,
    execute_verifier: bool,
    allowed_unverified_targets: set[tuple[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    from src.core import score_response

    train_rows = []
    synthetic_sources = []
    target_checks = {}
    allowed_unverified_targets = allowed_unverified_targets or set()
    admitted_known_failures = []
    target_echoes = []
    prompt_hashes = {}
    original_visits = Counter()
    for occurrence in occurrences:
        original_id = occurrence["task_id"]
        if original_id not in sources:
            raise ValueError(f"OPSD4 rollout source missing from source dataset: {original_id}")
        original_visits[original_id] += 1
        synthetic_id = (
            f"{original_id}::opsd4-u{occurrence['update']:04d}-"
            f"r{occurrence['rank']}-i{occurrence['local_index']}"
        )
        source = copy.deepcopy(sources[original_id])
        source["origin_task_id"] = original_id
        source["task_id"] = synthetic_id
        synthetic_sources.append(source)
        for state, target in occurrence["targets"].items():
            if verified_targets.get((original_id, state)) != target:
                raise ValueError(
                    f"OPSD4 rollout target differs from admitted bank: {original_id}/{state}"
                )
            key = (original_id, state, target)
            if key not in target_checks:
                verdict = {"correct": True, "evidence": "model_matched_admission_bank"}
                if execute_verifier:
                    verdict = score_response(source, source_answer(source, state), target)
                    if not verdict["correct"]:
                        if (original_id, state) not in allowed_unverified_targets:
                            raise ValueError(f"unverified matched-SFT target: {original_id}/{state}")
                        admitted_known_failures.append({
                            "task_id": original_id,
                            "state": state,
                            "verdict": copy.deepcopy(verdict),
                        })
                target_checks[key] = verdict
        for condition in CONDITIONS:
            state = "revision" if condition == "revision" else "base"
            messages = occurrence["histories"][condition]
            target = occurrence["targets"][state]
            history_assistant = [
                message["content"]
                for message in messages
                if message.get("role") == "assistant"
            ]
            if target in history_assistant:
                target_echoes.append(
                    {
                        "task_id": original_id,
                        "synthetic_task_id": synthetic_id,
                        "condition": condition,
                    }
                )
            prompt_sha = message_digest(messages)
            prompt_hashes[f"{synthetic_id}/{condition}"] = prompt_sha
            if prompt_sha != occurrence["provenance"][condition]["messages_sha256"]:
                raise ValueError("matched-SFT prompt changed while constructing data")
            train_rows.append(
                {
                    "task_id": synthetic_id,
                    "origin_task_id": original_id,
                    "state": f"final_{condition}",
                    "kind": "final",
                    "condition": condition,
                    "weight": float(condition_weights[condition]),
                    "messages": messages,
                    "verified_continuation": target,
                    "target_source": "matched_opsd4_admission_verified_continuation",
                    "gold_answer": copy.deepcopy(source_answer(source, state)),
                    "opsd_update": occurrence["update"],
                    "opsd_rank": occurrence["rank"],
                    "opsd_local_index": occurrence["local_index"],
                    "opsd_rollout_provenance": occurrence["provenance"][condition],
                }
            )
    audit = {
        "recorded_source_occurrences": len(occurrences),
        "unique_original_sources": len(original_visits),
        "padded_source_occurrences": sum(original_visits.values()) - len(original_visits),
        "rows": len(train_rows),
        "rows_by_condition": dict(Counter(row["condition"] for row in train_rows)),
        "target_checks": len(target_checks),
        "target_verification": (
            "admission_bank_plus_live_verifier"
            if execute_verifier
            else "admission_bank_and_frozen_executable_admission_audit"
        ),
        "target_echo_rows": len(target_echoes),
        "target_echo_sources": len({row["task_id"] for row in target_echoes}),
        "target_echo_examples": target_echoes[:100],
        "allowed_unverified_targets": admitted_known_failures,
        "prompt_hashes": prompt_hashes,
    }
    return train_rows, synthetic_sources, audit


def build_validation_data(
    histories_path: Path,
    sources_path: Path,
    targets_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from src.opsd.history_sft import source_examples

    sources = {str(row["task_id"]): row for row in read(sources_path)}
    targets = {
        (str(row["task_id"]), str(row["state"])): row
        for row in read_rows(targets_path)
    }
    histories: dict[str, dict[str, Any]] = defaultdict(dict)
    for row in read_rows(histories_path):
        task_id = str(row["task_id"])
        if task_id not in sources:
            continue
        messages = row["messages"]
        if not messages or messages[-1].get("role") != "assistant":
            raise ValueError("validation history does not end in an Assistant response")
        histories[task_id][str(row["condition"])] = messages[:-1]
    if not set(sources) <= set(histories):
        raise ValueError("validation histories do not cover validation sources")
    validation = []
    selected_sources = []
    for task_id, source in sorted(sources.items()):
        state_targets = {
            state: targets[task_id, state]["verified_continuation"]
            for state in ("base", "revision")
            if (task_id, state) in targets
            and targets[task_id, state].get("verified_continuation")
        }
        if source.get("task") == "code" and set(state_targets) != {"base", "revision"}:
            continue
        examples, skipped = source_examples(
            source, histories[task_id], state_targets, decision_weight=0.0
        )
        if skipped:
            raise ValueError("unexpected validation decision examples")
        validation.extend(examples)
        selected_sources.append(source)
    if not validation:
        raise ValueError("matched-SFT validation is empty")
    return validation, selected_sources


def copy_snapshot(snapshot: Path, inputs: list[Path]) -> None:
    if snapshot.exists():
        return
    for directory in ("baseline", "src", "tasks", "util", "prompts"):
        for source in (ROOT / directory).rglob("*"):
            if source.is_file() and source.suffix in {".py", ".txt"}:
                target = snapshot / source.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
    for source in [*ROOT.glob("*.py"), *inputs]:
        target = snapshot / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    database_link = snapshot / "data/spider"
    database_link.parent.mkdir(parents=True, exist_ok=True)
    database_link.symlink_to(ROOT / "data/spider", target_is_directory=True)


def verify_snapshot(output: Path) -> None:
    snapshot = output / "snapshot"
    hashes = read(output / "snapshot_hashes.json")
    for name, expected in hashes.items():
        if digest(snapshot / name) != expected:
            raise ValueError(f"matched-SFT snapshot changed: {name}")


def prepare(matrix_path: Path, model_key: str, domain: str) -> Path:
    matrix, cell = matrix_cell(matrix_path, model_key, domain)
    run_validation = bool(
        cell.get("run_validation", matrix["training"].get("run_validation", True))
    )
    output = ROOT / matrix["output_root"] / model_key / domain
    if (output / "prepared.json").exists():
        verify_snapshot(output)
        return output

    opsd_config_path = resolve_path(cell["opsd_training_config"])
    opsd_eval_path = resolve_path(cell["opsd_evaluation_config"])
    validation_histories_path = (
        resolve_path(matrix["validation_histories"][domain])
        if run_validation else None
    )
    required_paths = [opsd_config_path, opsd_eval_path]
    if validation_histories_path is not None:
        required_paths.append(validation_histories_path)
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(path)
    opsd = read(opsd_config_path)
    evaluation = read(opsd_eval_path)
    opsd_output = resolve_path(opsd["output"])
    report_path = opsd_output / "training_report.json"
    if not report_path.exists():
        raise RuntimeError("corresponding OPSD4 training is not complete")
    report = read(report_path)

    known_target_audit_path, allowed_unverified_targets = (
        resolve_known_target_exceptions(cell)
    )
    source_complete = source_training_complete(cell, opsd, report, report_path)
    if not source_complete:
        raise RuntimeError("corresponding OPSD4 training is not complete")

    admission_audit_path = (
        resolve_path(cell["admission_audit"]) if cell.get("admission_audit") else None
    )
    report_admission = report.get("teacher_admission_audit") or {}
    admission_ok = report_admission.get("teacher_generation_only") is True
    admission_evidence = {"source": "training_report", **report_admission}
    if not admission_ok and admission_audit_path is not None:
        audit = read(admission_audit_path)
        target_path = resolve_path(opsd["dataset"])
        admission_ok = bool(
            audit.get("passed") is True
            and not audit.get("failures")
            and audit.get("model") == opsd["model"]
            and audit.get("model_revision") == opsd["model_revision"]
            and audit.get("targets_sha256") == digest(target_path)
            and int(audit.get("complete_pairs", -1)) * 2
            == int(audit.get("target_records", -2))
        )
        admission_evidence = {"source": relative(admission_audit_path), **audit}

    expected_weights = {condition: 0.25 for condition in CONDITIONS}
    invariants = {
        "epochs": opsd.get("epochs") == matrix["training"]["epochs"] == 1,
        "learning_rate": float(opsd["learning_rate"])
        == float(matrix["training"]["learning_rate"]),
        "lora_r": int(opsd["lora_r"]) == int(matrix["training"]["lora_r"]),
        "lora_alpha": int(opsd["lora_alpha"])
        == int(matrix["training"]["lora_alpha"]),
        "seed": int(opsd["seed"]) == int(matrix["training"]["seed"]),
        "condition_weights": opsd["condition_weights"] == expected_weights,
        "objective": source_objective_matches(cell, opsd, report),
        "completed": source_complete,
        "report_epochs": int(report.get("epochs", -1)) == 1,
        "report_weights": report.get("condition_weights") == expected_weights,
        "teacher_admission": admission_ok,
        "evaluation_model": evaluation["base_model"] == opsd["model"],
        "evaluation_revision": evaluation["model_revision"]
        == opsd["model_revision"],
    }
    if not all(invariants.values()):
        failed = sorted(key for key, value in invariants.items() if not value)
        raise ValueError(f"OPSD4 fairness invariants failed: {failed}")

    rollout_paths = sorted(opsd_output.glob("online_rollouts.rank-*.jsonl"))
    occurrences = collect_occurrences(
        rollout_paths,
        local_sources_per_rank=int(opsd["local_microbatches_per_update"]),
        expected_world_size=int(opsd["expected_world_size"]),
    )
    if len({row["update"] for row in occurrences}) != int(report["updates"]):
        raise ValueError("recorded OPSD4 rollout count disagrees with training report")
    source_path = resolve_path(opsd["source_dataset"])
    admitted_target_path = resolve_path(opsd["dataset"])
    validation_source_path = (
        resolve_path(opsd["validation_source_dataset"]) if run_validation else None
    )
    validation_target_path = (
        resolve_path(opsd["validation_dataset"]) if run_validation else None
    )
    sources = {str(row["task_id"]): row for row in read(source_path)}
    verified_targets = {
        (str(row["task_id"]), str(row["state"])): str(row["verified_continuation"])
        for row in read_rows(admitted_target_path)
    }
    train_rows, synthetic_sources, data_audit = build_train_data(
        occurrences,
        sources,
        expected_weights,
        verified_targets,
        execute_verifier=domain in {"math", "actions"},
        allowed_unverified_targets=allowed_unverified_targets,
    )
    if run_validation:
        validation_rows, validation_sources = build_validation_data(
            validation_histories_path, validation_source_path, validation_target_path
        )
    else:
        validation_rows, validation_sources = [], []
    original_ids = {row["origin_task_id"] for row in train_rows}
    admission_sources = int(
        report_admission.get("sources", admission_evidence.get("complete_pairs", -1))
    )
    if len(original_ids) != admission_sources:
        raise ValueError("matched-SFT source IDs disagree with OPSD4 admission")

    inputs = [
        matrix_path,
        opsd_config_path,
        opsd_eval_path,
        report_path,
        source_path,
        admitted_target_path,
        *rollout_paths,
    ]
    if run_validation:
        inputs += [
            validation_source_path,
            validation_target_path,
            validation_histories_path,
        ]
    if admission_audit_path is not None:
        inputs.append(admission_audit_path)
    if known_target_audit_path is not None:
        inputs.append(known_target_audit_path)
    if cell.get("source_completion_audit"):
        inputs.append(resolve_path(cell["source_completion_audit"]))
    input_hashes = {relative(path): digest(path) for path in inputs}
    snapshot = output / "snapshot"
    copy_snapshot(snapshot, inputs)
    write_rows(snapshot / "matched_data/train.jsonl", train_rows)
    write_rows(snapshot / "matched_data/validation.jsonl", validation_rows)
    write(snapshot / "matched_data/train_sources.json", synthetic_sources)
    write(snapshot / "matched_data/validation_sources.json", validation_sources)
    data_audit.update(
        {
            "passed": True,
            "model_key": model_key,
            "domain": domain,
            "opsd_updates": report["updates"],
            "source_objective": report["objective"],
            "opsd_world_size": opsd["expected_world_size"],
            "opsd_local_sources_per_rank": opsd["local_microbatches_per_update"],
            "condition_weights": expected_weights,
            "prefix_policy": "exact recorded model-own OPSD4 paths ending at final User",
            "target_policy": "C/N/D -> Base; R -> Revision verified continuation",
            "metadata_not_prompted": ["gold_answer", "origin_task_id", "provenance"],
            "validation_deferred": not run_validation,
            "known_target_exception_policy": (
                "hash-pinned-as-recorded-sensitivity-arm"
                if allowed_unverified_targets else None
            ),
        }
    )
    write(output / "data_audit.json", data_audit)
    resolved = {
        "protocol": matrix["protocol"],
        "model_key": model_key,
        "domain": domain,
        "model": opsd["model"],
        "model_revision": opsd["model_revision"],
        "opsd_training_config": relative(opsd_config_path),
        "opsd_evaluation_config": relative(opsd_eval_path),
        "opsd_output": relative(opsd_output),
        "opsd_training_report": relative(report_path),
        "source_objective": report["objective"],
        "allowed_unverified_targets": [
            {"task_id": task_id, "state": state}
            for task_id, state in sorted(allowed_unverified_targets)
        ],
        "evaluate_base": bool(cell.get("evaluate_base", True)),
        "output": relative(output),
        "epochs": 1,
        "learning_rate": float(opsd["learning_rate"]),
        "learning_rate_schedule": "constant",
        "lora_r": int(opsd["lora_r"]),
        "lora_alpha": int(opsd["lora_alpha"]),
        "seed": int(opsd["seed"]),
        "expected_world_size": int(opsd["expected_world_size"]),
        "pairs_per_rank": int(opsd["local_microbatches_per_update"]),
        "expected_updates": int(report["updates"]),
        "max_length": int(opsd["max_length"]),
        "microbatch_size": int(
            cell.get(
                "microbatch_size",
                matrix["training"]["microbatch_size_by_domain"][domain],
            )
        ),
        "eval_batch_size": int(matrix["training"]["eval_batch_size"]),
        "fit_sources": int(matrix["training"]["fit_sources"]),
        "final_max_tokens": int(opsd["final_assistant_max_tokens"]),
        "decision_max_tokens": int(opsd["intermediate_assistant_max_tokens"]),
        "gradient_checkpointing": bool(opsd.get("gradient_checkpointing", False)),
        "run_validation": run_validation,
        "activation_offload": bool(cell.get("activation_offload", False)),
        "training_python": cell.get(
            "training_python",
            opsd.get("training_python", matrix["runtimes"]["training_python"]),
        ),
        "evaluation_python": matrix["runtimes"]["evaluation_python"],
        "serving_python": matrix["runtimes"]["serving_python"],
        "evaluation_template": evaluation,
    }
    for name in (
        "gpu_memory_fraction",
        "distributed_timeout_seconds",
        "lora_target_modules",
        "lora_exclude_modules",
        "attn_implementation",
        "flex_attention_kernel_options",
    ):
        if opsd.get(name) is not None:
            resolved[name] = copy.deepcopy(opsd[name])
    write(output / "resolved.json", resolved)
    write(output / "input_hashes.json", input_hashes)
    write(
        output / "snapshot_hashes.json",
        {
            str(path.relative_to(snapshot)): digest(path)
            for path in snapshot.rglob("*")
            if path.is_file()
        },
    )
    write(
        output / "prepared.json",
        {
            "completed": True,
            "prepared_at": datetime.now(timezone.utc).isoformat(),
            "invariants": invariants,
            "source_completion_audit": cell.get("source_completion_audit"),
            "admission_evidence": admission_evidence,
        },
    )
    verify_snapshot(output)
    return output


def training_config(output: Path, *, smoke: bool) -> dict[str, Any]:
    resolved = read(output / "resolved.json")
    snapshot = output / "snapshot"
    train = read_rows(snapshot / "matched_data/train.jsonl")
    validation = read_rows(snapshot / "matched_data/validation.jsonl")
    sources = read(snapshot / "matched_data/train_sources.json")
    validation_sources = read(snapshot / "matched_data/validation_sources.json")
    stage = output / ("smoke" if smoke else "train")
    config = {
        "protocol": resolved["protocol"],
        "model": resolved["model"],
        "model_revision": resolved["model_revision"],
        "sample_format": "student_history",
        "output": str(stage),
        "dataset": str(snapshot / "matched_data/train.jsonl"),
        "validation_dataset": str(snapshot / "matched_data/validation.jsonl"),
        "source_datasets": [
            str(snapshot / "matched_data/train_sources.json"),
            str(snapshot / "matched_data/validation_sources.json"),
        ],
        "expected_world_size": resolved["expected_world_size"],
        "epochs": 1,
        "minimum_epochs": 1,
        "early_stopping_patience": 0,
        "learning_rate": resolved["learning_rate"],
        "learning_rate_schedule": "constant",
        "decision_sft_weight": 0.0,
        "pairs_per_rank": resolved["pairs_per_rank"],
        "microbatch_size": resolved["microbatch_size"],
        "eval_batch_size": resolved["eval_batch_size"],
        "fit_sources": resolved["fit_sources"],
        "fit_task_ids": sorted({row["task_id"] for row in train})[
            : resolved["fit_sources"]
        ],
        "final_max_tokens": resolved["final_max_tokens"],
        "decision_max_tokens": resolved["decision_max_tokens"],
        "max_length": resolved["max_length"],
        "seed": resolved["seed"],
        "lora_r": resolved["lora_r"],
        "lora_alpha": resolved["lora_alpha"],
        "warmup_ratio": 0.0,
        "max_grad_norm": 1.0,
        "gradient_checkpointing": resolved["gradient_checkpointing"],
        "checkpoint_metric": "pooled_accuracy",
        "evaluate_train_fit_each_epoch": False,
        "include_initial_checkpoint": False,
        "run_validation": resolved.get("run_validation", True),
        "activation_offload": resolved.get("activation_offload", False),
    }
    for name in (
        "gpu_memory_fraction",
        "distributed_timeout_seconds",
        "lora_target_modules",
        "lora_exclude_modules",
        "attn_implementation",
        "flex_attention_kernel_options",
    ):
        if resolved.get(name) is not None:
            config[name] = copy.deepcopy(resolved[name])
    if smoke:
        first_update = min(row["opsd_update"] for row in train)
        smoke_train = [row for row in train if row["opsd_update"] == first_update]
        smoke_ids = {row["task_id"] for row in smoke_train}
        smoke_sources = [row for row in sources if row["task_id"] in smoke_ids]
        if config["run_validation"]:
            validation_id = validation[0]["task_id"]
            smoke_validation = [
                row for row in validation if row["task_id"] == validation_id
            ]
            smoke_validation_sources = [
                row for row in validation_sources if row["task_id"] == validation_id
            ]
        else:
            smoke_validation = []
            smoke_validation_sources = []
        write_rows(output / "smoke_train.jsonl", smoke_train)
        write_rows(output / "smoke_validation.jsonl", smoke_validation)
        write(output / "smoke_train_sources.json", smoke_sources)
        write(output / "smoke_validation_sources.json", smoke_validation_sources)
        local_sources = len(smoke_ids)
        config.update(
            dataset=str(output / "smoke_train.jsonl"),
            validation_dataset=str(output / "smoke_validation.jsonl"),
            source_datasets=[
                str(output / "smoke_train_sources.json"),
                str(output / "smoke_validation_sources.json"),
            ],
            expected_world_size=1,
            pairs_per_rank=local_sources,
            fit_task_ids=sorted(smoke_ids)[:1],
            fit_sources=1,
            max_updates=1,
        )
    return config


def run_training(output: Path, *, smoke: bool, gpus: str) -> None:
    lock_path = output / (".smoke.lock" if smoke else ".training.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_training_locked(output, smoke=smoke, gpus=gpus)


def run_training_locked(output: Path, *, smoke: bool, gpus: str) -> None:
    verify_snapshot(output)
    config = training_config(output, smoke=smoke)
    stage = Path(config["output"])
    report_path = stage / "training_report.json"
    if report_path.exists() and read(report_path).get("completed"):
        return
    write(stage / "launch_config.json", config)
    world_size = int(config["expected_world_size"])
    gpu_ids = [value for value in gpus.split(",") if value]
    if len(gpu_ids) != world_size:
        raise ValueError(f"training needs {world_size} GPUs, got {gpu_ids}")
    python = read(output / "resolved.json")["training_python"]
    command = [python]
    if world_size > 1:
        command += [
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={world_size}",
        ]
    command += [
        "-m",
        "baseline.opsd4_matched_sft.train",
        "--config",
        str(stage / "launch_config.json"),
    ]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=",".join(gpu_ids),
        PYTHONPATH=str(output / "snapshot"),
        PYTHONDONTWRITEBYTECODE="1",
        TOKENIZERS_PARALLELISM="false",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        NCCL_IB_DISABLE="1",
    )
    write(stage / "command.json", {"cwd": str(output / "snapshot"), "argv": command})
    write(output / "status.json", {"phase": "smoke" if smoke else "train", "state": "running"})
    with (stage / "train.log").open("a") as log:
        subprocess.run(
            command,
            cwd=output / "snapshot",
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    report = read(report_path)
    expected_updates = 1 if smoke else read(output / "resolved.json")["expected_updates"]
    if not (
        report.get("completed")
        and report.get("objective") == "multiturn_final_only_ce"
        and report.get("epochs") == 1
        and report.get("updates") == expected_updates
        and all(
            abs(float(step["learning_rate"]) - float(config["learning_rate"])) < 1e-12
            for step in report["history"]
        )
    ):
        raise ValueError("completed SFT report violates matched training protocol")
    verify_snapshot(output)


def audit_active_runtime(template: dict[str, Any]) -> dict[str, Any]:
    if not template.get("use_active_runtime"):
        return {"required": False, "passed": True, "checked": 0}
    original_root = ROOT / template["run_root"]
    original_hash_path = original_root / "input_hashes.json"
    if not original_hash_path.exists():
        raise RuntimeError("matching OPSD4 active-runtime evaluation has not frozen inputs")
    original_hashes = read(original_hash_path)
    checked = {}
    for name, expected in original_hashes.items():
        if name in ACTIVE_RUNTIME_FILES or name.startswith(ACTIVE_RUNTIME_PREFIXES):
            path = ROOT / name
            if not path.exists() or digest(path) != expected:
                raise ValueError(f"active evaluation runtime drifted from OPSD4: {name}")
            checked[name] = expected
    if not checked:
        raise ValueError("OPSD4 active-runtime hash set is empty")
    return {"required": True, "passed": True, "checked": len(checked)}


def wait_health(port: int, process: subprocess.Popen, label: str) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _attempt in range(360):
        if process.poll() is not None:
            raise RuntimeError(f"{label} service exited")
        try:
            with opener.open(f"http://127.0.0.1:{port}/health", timeout=5):
                return
        except OSError:
            time.sleep(2)
    raise RuntimeError(f"{label} service startup timed out")


class EvaluationInProgressError(RuntimeError):
    pass


@contextmanager
def evaluation_lock(output: Path):
    # mkdir is exclusive across both the owner's local XFS and remote NFS mounts.
    directory = output / ".evaluation.lock.d"
    try:
        directory.mkdir()
    except FileExistsError as error:
        raise EvaluationInProgressError(f"evaluation already owns {directory}") from error
    owner = directory / "owner.json"
    try:
        write(owner, {"host": socket.gethostname(), "pid": os.getpid(), "started_at": time.time()})
        yield
    finally:
        owner.unlink(missing_ok=True)
        directory.rmdir()


def write_evaluation_config(path: Path, config: dict[str, Any]) -> None:
    if path.exists():
        if read(path) != config:
            raise ValueError("existing evaluation configuration differs; preserve frozen settings and use physical GPU overrides")
        return
    write(path, config)


def run_evaluation(
    output: Path,
    *,
    assistant_gpu: str,
    user_gpu: str,
    assistant_port: int,
    user_port: int,
    physical_assistant_gpu: str | None = None,
    physical_user_gpu: str | None = None,
) -> None:
    with evaluation_lock(output):
        summary = output / "evaluation/formal/summary.json"
        if summary.exists() and read(summary).get("completed"):
            return
        run_evaluation_locked(
            output,
            assistant_gpu=assistant_gpu,
            user_gpu=user_gpu,
            assistant_port=assistant_port,
            user_port=user_port,
            physical_assistant_gpu=physical_assistant_gpu,
            physical_user_gpu=physical_user_gpu,
        )


def service_hardware_config(
    config: dict[str, Any],
    *,
    physical_assistant_gpu: str | None,
    physical_user_gpu: str | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    service_config = copy.deepcopy(config)
    physical = {
        "assistant": physical_assistant_gpu or str(config["assistant_gpu"]),
        "user": physical_user_gpu or str(config["user_gpu"]),
    }
    service_config["assistant_gpu"] = physical["assistant"]
    service_config["user_gpu"] = physical["user"]
    return service_config, {
        "frozen_logical_gpus": {
            "assistant": str(config["assistant_gpu"]),
            "user": str(config["user_gpu"]),
        },
        "physical_gpus": physical,
        "operational_mapping_only": True,
    }


def run_evaluation_locked(
    output: Path,
    *,
    assistant_gpu: str,
    user_gpu: str,
    assistant_port: int,
    user_port: int,
    physical_assistant_gpu: str | None = None,
    physical_user_gpu: str | None = None,
) -> None:
    verify_snapshot(output)
    resolved = read(output / "resolved.json")
    report_path = output / "train/training_report.json"
    if not report_path.exists() or not read(report_path).get("completed"):
        raise RuntimeError("matched SFT training is not complete")
    template = resolved["evaluation_template"]
    runtime_audit = audit_active_runtime(template)
    eval_root = output / "evaluation"
    config = copy.deepcopy(template)
    config.update(
        run_root=relative(eval_root),
        adapter=relative(output / "train/final"),
        adapter_identity=f"opsd4-matched-sft-{resolved['model_key']}-{resolved['domain']}",
        adapter_model=f"opsd4-matched-sft-{resolved['model_key']}-{resolved['domain']}",
        candidate_name="sft_matched",
        evaluate_base=bool(resolved.get("evaluate_base", True)),
        include_main_table_base=False,
        assistant_gpu=str(assistant_gpu),
        user_gpu=str(user_gpu),
        assistant_port=int(assistant_port),
        user_port=int(user_port),
        evaluation_python=resolved["evaluation_python"],
        serving_python=resolved["serving_python"],
    )
    eval_config_path = output / "evaluation_config.json"
    write_evaluation_config(eval_config_path, config)
    spec = importlib.util.spec_from_file_location(
        "matched_sft_evaluator", ROOT / "scripts/evaluate_opsd.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    evaluation_output, reference, snapshot, dataset, sources = module.freeze(
        config, eval_config_path
    )
    module.write(evaluation_output / "config.json", config)
    service_config, hardware_audit = service_hardware_config(
        config,
        physical_assistant_gpu=physical_assistant_gpu,
        physical_user_gpu=physical_user_gpu,
    )
    write(output / "evaluation_hardware.json", hardware_audit)
    module.make_services(service_config, evaluation_output)
    services = []
    try:
        for role in ("user", "assistant"):
            log = (evaluation_output / f"{role}-service.log").open("a")
            process = subprocess.Popen(
                ["bash", str(evaluation_output / f"serve_{role}.sh")],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            services.append((role, process, log))
            wait_health(config[f"{role}_port"], process, role)
        module.probe(config, evaluation_output)
        for phase in ("smoke", "formal"):
            write(output / "status.json", {"phase": f"test_{phase}", "state": "running"})
            module.evaluate(
                config, phase, evaluation_output, reference, snapshot, dataset, sources
            )
            module.freeze(config, eval_config_path)
    finally:
        for _role, process, _log in reversed(services):
            if process.poll() is None:
                process.terminate()
        for _role, process, log in reversed(services):
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=30)
            log.close()
    write(output / "evaluation_runtime_audit.json", runtime_audit)
    write(output / "status.json", {"phase": "evaluate", "state": "completed"})
    verify_snapshot(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, help="matrix generated by intent_opsd.py sft-config")
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--domain", choices=("math", "actions", "code", "database"), required=True
    )
    parser.add_argument("--phase", choices=("prepare", "smoke", "train", "evaluate"), required=True)
    parser.add_argument("--gpus")
    parser.add_argument("--assistant-gpu")
    parser.add_argument("--user-gpu")
    parser.add_argument("--assistant-port", type=int)
    parser.add_argument("--user-port", type=int)
    parser.add_argument("--physical-assistant-gpu")
    parser.add_argument("--physical-user-gpu")
    args = parser.parse_args()
    matrix_path = resolve_path(args.matrix)
    output = prepare(matrix_path, args.model, args.domain)
    try:
        if args.phase in {"smoke", "train"}:
            if not args.gpus:
                parser.error("--gpus is required for smoke/train")
            run_training(output, smoke=args.phase == "smoke", gpus=args.gpus)
            write(output / "status.json", {"phase": args.phase, "state": "completed"})
        elif args.phase == "evaluate":
            if None in (args.assistant_gpu, args.user_gpu, args.assistant_port, args.user_port):
                parser.error("evaluate requires Assistant/User GPU and port arguments")
            run_evaluation(
                output,
                assistant_gpu=args.assistant_gpu,
                user_gpu=args.user_gpu,
                assistant_port=args.assistant_port,
                user_port=args.user_port,
                physical_assistant_gpu=args.physical_assistant_gpu,
                physical_user_gpu=args.physical_user_gpu,
            )
    except EvaluationInProgressError:
        raise
    except Exception as error:
        write(
            output / "status.json",
            {"phase": args.phase, "state": "failed", "error": repr(error)},
        )
        raise


if __name__ == "__main__":
    main()
