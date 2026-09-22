#!/usr/bin/env python3
"""Render and run the current single-stage Intent-OPSD protocol.

This is the reusable entrypoint for new runs.  It deliberately keeps the
protocol choices in ``configs/intent.json`` and accepts only deployment
choices (model, domain, host, GPUs, ports, and output roots) on the command
line.  The legacy ``counterfactual-only`` value written into training configs
is the current trainer's internal name for the joint four-condition objective.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import time
from typing import Any
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.config import DEFAULT_SPEC, load_spec, spec_hashes, serving_settings
CONDITIONS = ("clean", "neutral", "discussed", "revision")
RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
MODEL_ALIASES = {
    "qwen38": "Qwen3-8B",
    "qwen34": "Qwen3-4B-Instruct-2507",
    "qwen25": "Qwen2.5-7B-Instruct",
    "llama31": "Llama-3.1-8B-Instruct",
    "qwen36": "Qwen3.6-27B",
    "gemma4": "Gemma-4-26B-A4B",
}

EXECUTION_KEYS = (
    "student_generation_batch_size", "student_forward_batch_size",
    "student_forward_response_chunk_size", "student_forward_activation_offload",
    "gradient_checkpointing", "gpu_memory_fraction", "distributed_timeout_seconds",
    "attn_implementation", "flex_attention_kernel_options", "student_generation_backend",
    "student_vllm_timeout", "student_vllm_max_num_seqs", "student_vllm_keep_last_adapters",
    "student_forward_token_budget", "rollout_workers", "validation_rollout_workers",
    "run_pretraining_validation", "run_final_validation", "validate_all_sources",
    "save_validation_records", "save_validation_progress", "checkpoint_every",
    "save_optimizer_checkpoint", "smoke_max_updates", "reuse_validation_report",
    "require_teacher_competence",
)
INPUT_KEYS = (
    "dataset", "model_admission_audit", "source_dataset", "validation_source_dataset",
    "validation_dataset", "reuse_validation_report", "admission_manifest",
    "train_admission_ledger", "validation_admission_ledger", "validation_admitted_sources",
    "validation_clean_sources", "preparation_report", "train_admission_report",
    "validation_admission_report",
)


def apply_run_settings(config: dict, domain: dict, *, student_port: int | None) -> None:
    for key in EXECUTION_KEYS:
        if key in domain:
            config[key] = copy.deepcopy(domain[key])
    inputs = domain.get("input_files", {})
    unknown = set(inputs) - set(INPUT_KEYS)
    if unknown:
        raise ValueError(f"unsupported input fields: {sorted(unknown)}")
    config.update({key: repo_relative(path) for key, path in inputs.items()})
    if not config.get("require_teacher_competence", True):
        config["admission_input_hashes"] = copy.deepcopy(domain.get("input_hashes", {}))
    if domain.get("admission_input_files"):
        config["admission_input_files"] = copy.deepcopy(domain["admission_input_files"])
    expected = domain.get("expected_world_size")
    if expected is not None and config["expected_world_size"] != expected:
        raise ValueError(f"this recipe requires {expected} training GPUs; use the shared spec for another layout")
    if student_port is not None and "student_generation_backend" not in config:
        config["student_generation_backend"] = "vllm"
    if config.get("student_generation_backend", "hf") == "vllm":
        if student_port is None:
            raise ValueError("vLLM Student requires --student-port and a running LoRA-enabled Student service")
        config["student_vllm_base_url"] = f"http://127.0.0.1:{student_port}"
    elif student_port is not None:
        raise ValueError("--student-port requires student_generation_backend=vllm in the specification")


def verify_spec(manifest: dict, path: str | Path) -> None:
    if file_sha256(path) != manifest["spec_sha256"]:
        raise ValueError("Intent-OPSD specification changed after config resolution")
    if "spec_files" in manifest and spec_hashes(path) != manifest["spec_files"]:
        raise ValueError("an inherited specification changed after config resolution")


def read_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    return json.loads(path.read_text(encoding="utf-8"))


def repo_relative(path: str | Path) -> str:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    try:
        resolved = path.resolve().relative_to(ROOT)
    except ValueError as error:
        raise ValueError(f"path must stay inside the repository: {path}") from error
    # Keep stable input aliases in generated configs, while checking that their
    # targets stay in the repository. Old workspace aliases still resolve here.
    logical = Path(os.path.abspath(path))
    if ".." not in path.parts and logical.is_relative_to(ROOT):
        return str(logical.relative_to(ROOT))
    return str(resolved)


def file_sha256(path: str | Path) -> str:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def hash_repo_files(paths: list[Path]) -> dict[str, str]:
    resolved = sorted({path.resolve() for path in paths})
    missing = [path for path in resolved if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"required frozen inputs are missing: {missing}")
    return {repo_relative(path): file_sha256(path) for path in resolved}


def freeze_standard_training_inputs(config_dir: Path) -> Path:
    """Bind a standard-domain run to the live code, data, prompts and configs."""

    manifest = read_json(config_dir / "manifest.json")
    spec_path = ROOT / manifest["spec"]
    verify_spec(manifest, spec_path)
    train = read_json(config_dir / "train.json")
    paths = [*(ROOT / p for p in spec_hashes(spec_path)), Path(__file__), *config_dir.glob("*.json")]
    for folder in (
        ROOT / "src/opsd",
        ROOT / "src/evaluation",
        ROOT / "src/construction",
        ROOT / "tasks",
        ROOT / "util",
    ):
        paths.extend(folder.rglob("*.py"))
    paths.extend(
        ROOT / name
        for name in (
            "answer_sanitization.py",
            "artifact_digest.py",
            "math_answer.py",
            "task_base.py",
            "src/__init__.py",
            "src/config.py",
            "src/chat.py",
            "src/core.py",
        )
    )
    paths.extend((ROOT / "prompts").rglob("*.txt"))
    paths.extend(
        ROOT / train[key]
        for key in (
            "dataset",
            "model_admission_audit",
            "source_dataset",
            "validation_source_dataset",
            "validation_dataset",
            "user_simulator_prompt",
        )
    )
    if train.get("reuse_validation_report"):
        paths.append(ROOT / train["reuse_validation_report"])
    hashes = hash_repo_files(paths)
    output = config_dir.parent / "training_input_hashes.json"
    write_once(output, hashes)
    return output


def write_once(path: Path, value: dict[str, Any]) -> None:
    serialized = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError(
                f"refusing to change frozen config {path}; choose a new --run-name "
                "or --config-dir"
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(serialized, encoding="utf-8")
    temporary.replace(path)


def write_status(path: Path, phase: str, state: str, **extra: Any) -> None:
    value = {
        "protocol": "intent-opsd-runner-v1",
        "phase": phase,
        "state": state,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        **extra,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def parse_gpus(value: str) -> list[str]:
    gpus = [item.strip() for item in value.split(",")]
    if not gpus or any(not item.isdigit() for item in gpus):
        raise ValueError("--train-gpus must be a comma-separated list of GPU indices")
    if len(gpus) != len(set(gpus)):
        raise ValueError("--train-gpus contains duplicate GPU indices")
    return gpus


def resolve(
    spec: dict[str, Any], model_key: str, domain_key: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    canonical_model_key = MODEL_ALIASES.get(model_key, model_key)
    if spec.get("experiment_models") and canonical_model_key not in spec["experiment_models"]:
        raise ValueError(f"{model_key!r} is not included in this experiment recipe")
    try:
        model = copy.deepcopy(spec["models"][canonical_model_key])
    except KeyError as error:
        raise ValueError(f"unknown model {model_key!r}") from error
    try:
        domain = copy.deepcopy(spec["domains"][domain_key])
    except KeyError as error:
        raise ValueError(f"unknown domain {domain_key!r}") from error
    domain.update(copy.deepcopy(model.get("domain_defaults", {})))
    overrides = copy.deepcopy(spec.get("model_domain_overrides", {}).get(canonical_model_key, {}).get(domain_key, {}))
    profile = overrides.pop("execution_profile", None)
    if profile:
        domain.update(copy.deepcopy(spec["execution_profiles"][profile]))
    domain.update(overrides)
    return model, domain


def default_run_paths(
    run_name: str, model_slug: str, domain: str
) -> tuple[str, str, str]:
    if run_name and not RUN_NAME.fullmatch(run_name):
        raise ValueError("--run-name must contain only letters, digits, '.', '_' or '-'")
    prefix = f"runs/{run_name}" if run_name else "runs"
    root = f"{prefix}/{model_slug}/{domain}"
    return f"{root}/opsd", f"{root}/evaluation", f"{root}/configs"


def admission_root(model_slug: str, domain: str, override: str | None) -> str:
    if override:
        return repo_relative(override)
    return f"outputs/admission/{model_slug}/{domain}"


def common_training_config(spec: dict[str, Any]) -> dict[str, Any]:
    config = copy.deepcopy(spec["training"])
    config["huggingface_home"] = spec["runtimes"]["huggingface_home"]
    config["huggingface_hub_cache"] = spec["runtimes"]["huggingface_hub_cache"]
    config["huggingface_offline"] = spec["runtimes"].get("huggingface_offline", False)
    if tuple(config["condition_weights"]) != CONDITIONS:
        raise ValueError("Intent-OPSD condition order changed")
    if any(config["condition_weights"][name] != 0.25 for name in CONDITIONS):
        raise ValueError("Intent-OPSD requires equal four-condition weights")
    if config["baseline_method"] != "counterfactual-only":
        raise ValueError("trainer compatibility key changed")
    if config["lambda_invariance"] != 0 or config["pair_clean_neutral_prefix"]:
        raise ValueError("the joint protocol must not enable an auxiliary C/N loss")
    return config


def check_training_inputs(config: dict, domain: dict, domain_key: str) -> dict:
    """Verify saved input identities and Teacher evidence without model inference."""
    from src.opsd.admission_evidence import validate_admitted_bank, validate_model_admitted_bank

    def rows(path):
        return [json.loads(line) for line in (ROOT / path).read_text().splitlines() if line.strip()]

    paths = {config[key] for key in INPUT_KEYS if config.get(key)}
    paths.add(config["user_simulator_prompt"])
    hashes = {path: file_sha256(path) for path in sorted(paths)}
    for path, expected in domain.get("input_hashes", {}).items():
        if file_sha256(path) != expected:
            raise ValueError(f"historical input changed: {path}")
    bank = rows(config["dataset"])
    sources = read_json(config["source_dataset"])
    if domain_key == "database":
        manifest = read_json(config["admission_manifest"])
        for path, expected in manifest["input_hashes"].items():
            location = config.get("admission_input_files", {}).get(expected, path)
            if file_sha256(location) != expected:
                raise ValueError(f"admission evidence changed: {location}")
        audit = validate_admitted_bank(
            bank, sources, rows(config["train_admission_ledger"]), manifest,
            model=config["model"], revision=config["model_revision"],
        )
        validate_admitted_bank(
            rows(config["validation_dataset"]), read_json(config["validation_admitted_sources"]),
            rows(config["validation_admission_ledger"]), manifest,
            model=config["model"], revision=config["model_revision"],
        )
    else:
        evidence = read_json(config["model_admission_audit"])
        if evidence["targets_sha256"] != hashes[config["dataset"]]:
            raise ValueError("Teacher targets differ from their admission audit")
        if evidence.get("dataset_sha256") != hashes[config["source_dataset"]]:
            raise ValueError("source dataset differs from its admission audit")
        if config.get("require_teacher_competence", True):
            audit = validate_model_admitted_bank(
                bank, sources, evidence, model=config["model"],
                revision=config["model_revision"], domain=domain_key,
            )
        else:
            # Two original Actions banks use the older audit schema. Keep their
            # bytes and original trainer flag; require their recorded file hashes
            # and generation-only audit at the launcher boundary.
            if domain_key != "actions" or not domain.get("input_hashes"):
                raise ValueError("historical admission requires hash-bound Actions inputs")
            required = {config[key] for key in ("dataset", "source_dataset", "model_admission_audit")}
            if not required <= domain["input_hashes"].keys():
                raise ValueError("historical admission must bind sources, targets and audit by hash")
            valid = (
                evidence["protocol"] == "actions-teacher-generated-admission-audit-v1"
                and evidence["passed"] is True and not evidence.get("failures")
                and evidence["model"] == config["model"]
                and evidence["model_revision"] == config["model_revision"]
                and evidence["target_records"] == len(bank) == 2 * evidence["complete_pairs"]
            )
            if not valid:
                raise ValueError("historical Actions admission audit is invalid")
            keys = {(str(row["task_id"]), row["state"]) for row in bank}
            ids = {task_id for task_id, _ in keys}
            if len(keys) != len(bank) or keys != {(task_id, state) for task_id in ids for state in ("base", "revision")}:
                raise ValueError("historical Actions bank has duplicate or incomplete pairs")
            if not ids <= {str(row["task_id"]) for row in sources}:
                raise ValueError("historical Actions bank contains unknown sources")
            audit = {"sources": len(ids), "rows": len(bank), "teacher_generation_only": True}
    expected = domain.get("expected_admitted_sources")
    if expected is not None and audit["sources"] != expected:
        raise ValueError(f"expected {expected} admitted sources, found {audit['sources']}; this is a different admission cohort")
    return {"admitted_sources": audit["sources"], "input_files": len(hashes),
            "teacher_generation_only": audit["teacher_generation_only"], "passed": True}


def check_experiments(args: argparse.Namespace) -> dict:
    spec = load_spec(args.spec)
    runtimes = spec["runtimes"]
    results = []
    for model_key in ([args.model] if args.model else spec.get("experiment_models", list(spec["models"]))):
        for domain_key in ([args.domain] if args.domain else spec["domains"]):
            try:
                model, domain = resolve(spec, model_key, domain_key)
                common = dict(model_key=model_key, execution_host="preflight",
                    train_gpus=",".join(str(i) for i in range(domain.get("expected_world_size", 1))),
                    user_port=8040, assistant_port=8050, train_output="runs/preflight/opsd",
                    training_python=runtimes["training_python"], evaluation_python=runtimes["evaluation_python"],
                    serving_python=runtimes["serving_python"],
                    student_port=8060 if domain.get("student_generation_backend", spec["training"].get("student_generation_backend")) == "vllm" else None)
                if domain["runner"] == "database":
                    config = build_database_config(spec, **common)
                else:
                    config = build_standard_configs(spec, **common, domain_key=domain_key,
                        evaluation_output="runs/preflight/evaluation", admission_root_override=None)["train"]
                result = check_training_inputs(config, domain, domain_key)
                result.update(world_size=config["expected_world_size"], generation_backend=config.get("student_generation_backend", "hf"))
            except (OSError, ValueError, KeyError, AssertionError) as error:
                result = {"passed": False, "error": str(error) or type(error).__name__}
            results.append({"model": model_key, "domain": domain_key, **result})
    runtime_results = {}
    dependency_results = {}
    if args.runtime:
        for role, modules in {"training": ["torch", "transformers", "peft", "accelerate"],
                              "evaluation": ["numpy", "openai", "httpx", "sqlparse"], "serving": ["vllm"]}.items():
            code = "import importlib.util,json; names=" + repr(modules) + "; print(json.dumps({n:importlib.util.find_spec(n) is not None for n in names}))"
            try:
                process = subprocess.run([runtimes[f"{role}_python"], "-c", code], capture_output=True, text=True, timeout=30)
                checks = json.loads(process.stdout) if process.returncode == 0 else {"interpreter": False}
            except (OSError, ValueError, subprocess.TimeoutExpired):
                checks = {"interpreter": False}
            runtime_results[role] = checks
            python = runtimes[f"{role}_python"]
            if python not in dependency_results:
                try:
                    process = subprocess.run([python, "-m", "pip", "check"], capture_output=True, text=True, timeout=30)
                    dependency_results[python] = {
                        "passed": process.returncode == 0,
                        "details": process.stdout.strip() or "pip check could not complete",
                    }
                except (OSError, subprocess.TimeoutExpired) as error:
                    dependency_results[python] = {"passed": False, "details": type(error).__name__}
    return {"passed": all(row["passed"] for row in results) and all(all(c.values()) for c in runtime_results.values())
            and all(check["passed"] for check in dependency_results.values()),
            "cells": results, "runtime_modules": runtime_results,
            "runtime_dependencies": {role: dependency_results[runtimes[f"{role}_python"]]
                                     for role in runtime_results},
            "scope": "Offline input/recipe/module/dependency checks; no GPU, model-weight or service readiness test."}


def build_standard_configs(
    spec: dict[str, Any],
    *,
    model_key: str,
    domain_key: str,
    execution_host: str,
    train_gpus: str,
    user_port: int,
    assistant_port: int,
    train_output: str,
    evaluation_output: str,
    admission_root_override: str | None,
    training_python: str,
    evaluation_python: str,
    serving_python: str,
    student_port: int | None = None,
    student_forward_response_chunk_size: int | None = None,
) -> dict[str, dict[str, Any]]:
    model, domain = resolve(spec, model_key, domain_key)
    if domain["runner"] != "standard":
        raise ValueError(f"{domain_key} requires the Database runner")
    gpus = parse_gpus(train_gpus)
    sources_per_update = int(domain["sources_per_update"])
    if sources_per_update % len(gpus):
        raise ValueError(
            f"{len(gpus)} GPUs do not divide the {sources_per_update}-source batch"
        )
    if user_port == assistant_port:
        raise ValueError("User and Assistant ports must differ")
    root = admission_root(model["slug"], domain_key, admission_root_override)
    train = common_training_config(spec)
    train.update(
        protocol=spec["protocol"],
        model=model["model"],
        model_revision=model["revision"],
        dataset=f"{root}/train_targets.jsonl",
        model_admission_audit=f"{root}/train_targets.audit.json",
        admission_domain=domain_key,
        require_teacher_competence=True,
        source_dataset=domain["source_dataset"],
        validation_source_dataset=domain["validation_source_dataset"],
        validation_dataset=f"{root}/validation_targets.jsonl",
        user_simulator_prompt=domain["user_simulator_prompt"],
        output=repo_relative(train_output),
        execution_host=execution_host,
        train_gpus=",".join(gpus),
        expected_world_size=len(gpus),
        local_microbatches_per_update=sources_per_update // len(gpus),
        user_base_url=f"http://127.0.0.1:{user_port}",
        user_model=spec["user"]["model"],
        user_revision=spec["user"]["revision"],
        user_temperature=spec["user"]["temperature"],
        max_length=domain["max_length"],
        generation_max_model_len=domain["max_length"],
        generation_static_cache_length=domain["max_length"],
        intermediate_assistant_max_tokens=domain[
            "intermediate_assistant_max_tokens"
        ],
        final_assistant_max_tokens=domain["final_assistant_max_tokens"],
        assistant_temperature=domain["assistant_temperature"],
        assistant_top_p=domain["assistant_top_p"],
        student_generation_batch_size=domain["student_generation_batch_size"],
        student_forward_batch_size=domain["student_forward_batch_size"],
    )
    if model.get("lora_exclude_modules"):
        train["lora_exclude_modules"] = model["lora_exclude_modules"]
    apply_run_settings(train, domain, student_port=student_port)
    if student_forward_response_chunk_size is not None:
        if student_forward_response_chunk_size < 1:
            raise ValueError("Student response chunk override must be positive")
        train["student_forward_response_chunk_size"] = (
            student_forward_response_chunk_size
        )
    smoke = copy.deepcopy(train)
    smoke.update(output=train["output"] + "_smoke", max_updates=1, validation_task_limit=1)
    smoke_options = spec.get("smoke", {})
    unknown_smoke_options = set(smoke_options) - {
        "run_pretraining_validation", "run_final_validation",
    }
    if unknown_smoke_options:
        raise ValueError(f"unsupported smoke options: {sorted(unknown_smoke_options)}")
    smoke.update(copy.deepcopy(smoke_options))
    candidate = "intent_opsd"
    serving = serving_settings(spec, "evaluation")
    evaluation = {
        "run_root": repo_relative(evaluation_output),
        "dataset": spec["evaluation"]["dataset"],
        "domain": domain_key,
        "expected_sources": domain["expected_test_sources"],
        "evaluate_base": True,
        "include_main_table_base": False,
        "use_active_runtime": True,
        "adapter": train["output"] + "/final",
        "adapter_identity": f"intent-opsd-{model['slug']}-{domain_key}",
        "base_model": model["model"],
        "model_revision": model["revision"],
        "adapter_model": f"intent-opsd-{model['slug']}-{domain_key}",
        "user_model": spec["user"]["model"],
        "user_revision": spec["user"]["revision"],
        "user_simulator_prompt": domain["user_simulator_prompt"],
        "conditions": spec["evaluation"]["conditions"],
        "workers_per_condition": spec["evaluation"]["workers_per_condition"],
        "rollout_seed": spec["evaluation"]["rollout_seed"],
        "serving": serving,
        "assistant_max_num_seqs": serving.get("assistant_max_num_seqs", 96),
        "assistant_max_num_batched_tokens": serving.get("assistant_max_num_batched_tokens", serving.get("max_num_batched_tokens", 65536)),
        "assistant_gpu": gpus[0],
        "user_gpu": "remote",
        "assistant_port": assistant_port,
        "user_port": user_port,
        "evaluation_python": evaluation_python,
        "serving_python": serving_python,
        "candidate_name": candidate,
        "huggingface_home": train["huggingface_home"],
        "huggingface_hub_cache": train["huggingface_hub_cache"],
        "huggingface_offline": train["huggingface_offline"],
        "assistant_language_model_only": bool(
            model.get("assistant_language_model_only", False)
        ),
    }
    return {"smoke": smoke, "train": train, "evaluation": evaluation}


def build_database_config(
    spec: dict[str, Any],
    *,
    model_key: str,
    execution_host: str,
    train_gpus: str,
    user_port: int,
    assistant_port: int,
    train_output: str,
    training_python: str,
    evaluation_python: str,
    student_port: int | None = None,
    student_forward_response_chunk_size: int | None = None,
    serving_python: str | None = None,
    admission_root_override: str | None = None,
) -> dict[str, Any]:
    model, domain = resolve(spec, model_key, "database")
    gpus = parse_gpus(train_gpus)
    sources_per_update = int(domain["sources_per_update"])
    if sources_per_update % len(gpus):
        raise ValueError(
            f"{len(gpus)} GPUs do not divide the {sources_per_update}-source batch"
        )
    data_root = admission_root(model["slug"], "database", admission_root_override)
    serving = serving_settings(spec, "evaluation")
    config = common_training_config(spec)
    config.update(
        protocol=spec["protocol"],
        model=model["model"],
        model_revision=model["revision"],
        dataset=f"{data_root}/train_targets.jsonl",
        validation_dataset=f"{data_root}/validation_targets.jsonl",
        source_dataset=f"{data_root}/train_admitted_sources.json",
        validation_source_dataset=f"{data_root}/validation_full.json",
        output=repo_relative(train_output),
        execution_host=execution_host,
        train_gpus=",".join(gpus),
        expected_world_size=len(gpus),
        local_microbatches_per_update=sources_per_update // len(gpus),
        user_base_url=f"http://127.0.0.1:{user_port}",
        user_port=user_port,
        user_gpu="remote",
        user_model=spec["user"]["model"],
        user_revision=spec["user"]["revision"],
        user_temperature=spec["user"]["temperature"],
        user_simulator_prompt=domain["user_simulator_prompt"],
        max_length=domain["max_length"],
        generation_max_model_len=domain["max_length"],
        generation_static_cache_length=domain["max_length"],
        intermediate_assistant_max_tokens=domain[
            "intermediate_assistant_max_tokens"
        ],
        final_assistant_max_tokens=domain["final_assistant_max_tokens"],
        assistant_temperature=domain["assistant_temperature"],
        assistant_top_p=domain["assistant_top_p"],
        student_generation_batch_size=domain["student_generation_batch_size"],
        student_forward_batch_size=domain["student_forward_batch_size"],
        gradient_checkpointing=domain["gradient_checkpointing"],
        gpu_memory_fraction=domain["gpu_memory_fraction"],
        require_teacher_competence=True,
        admission_manifest=f"{data_root}/admission_manifest.json",
        train_admission_ledger=f"{data_root}/train_teacher_generations.jsonl",
        validation_admission_ledger=f"{data_root}/validation_teacher_generations.jsonl",
        validation_admitted_sources=f"{data_root}/validation_admitted_sources.json",
        validation_clean_sources=f"{data_root}/validation_candidates.json",
        preparation_report=f"{data_root}/preparation.json",
        train_admission_report=f"{data_root}/train_admission.json",
        validation_admission_report=f"{data_root}/validation_admission.json",
        evaluation_dataset=spec["evaluation"]["dataset"],
        use_active_runtime=True,
        extra_snapshot_files=[domain["user_simulator_prompt"]],
        evaluation_gpu=gpus[0],
        evaluation_port=assistant_port,
        evaluation_model=f"intent-opsd-{model['slug']}-database",
        evaluation_session=f"intent-opsd-{model_key}-database-assistant",
        evaluation_python=evaluation_python,
        training_python=training_python,
        serving_python=serving_python or spec["runtimes"]["serving_python"],
        serving=serving,
        include_main_table_base=False,
        stop_evaluation_service_on_completion=True,
        evaluation_max_num_seqs=serving.get("assistant_max_num_seqs", 96),
        evaluation_max_num_batched_tokens=serving.get("assistant_max_num_batched_tokens", serving.get("max_num_batched_tokens", 65536)),
        serving_invariant=bool(model.get("serving_invariant", True)),
        assistant_language_model_only=bool(
            model.get("assistant_language_model_only", False)
        ),
        minimum_train_free_mib=domain["minimum_train_free_mib"],
        save_validation_records=True,
        gpu_placement_note="Resolved by the reusable Intent-OPSD runner.",
    )
    if model.get("lora_exclude_modules"):
        config["lora_exclude_modules"] = model["lora_exclude_modules"]
    apply_run_settings(config, domain, student_port=student_port)
    if student_forward_response_chunk_size is not None:
        if student_forward_response_chunk_size < 1:
            raise ValueError("Student response chunk override must be positive")
        config["student_forward_response_chunk_size"] = (
            student_forward_response_chunk_size
        )
    return config


def render_run_bundle(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    spec = load_spec(args.spec)
    model, domain = resolve(spec, args.model, args.domain)
    default_train, default_evaluation, default_configs = default_run_paths(
        args.run_name, model["slug"], args.domain
    )
    train_output = args.train_output or default_train
    evaluation_output = args.evaluation_output or default_evaluation
    config_dir = ROOT / repo_relative(args.config_dir or default_configs)
    runtimes = spec["runtimes"]
    training_python = args.training_python or runtimes["training_python"]
    evaluation_python = args.evaluation_python or runtimes["evaluation_python"]
    serving_python = args.serving_python or runtimes["serving_python"]
    args.training_python = training_python
    args.evaluation_python = evaluation_python
    args.serving_python = serving_python
    if domain["runner"] == "standard":
        configs = build_standard_configs(
            spec,
            model_key=args.model,
            domain_key=args.domain,
            execution_host=args.execution_host,
            train_gpus=args.train_gpus,
            user_port=args.user_port,
            assistant_port=args.assistant_port,
            train_output=train_output,
            evaluation_output=evaluation_output,
            admission_root_override=args.admission_root,
            training_python=training_python,
            evaluation_python=evaluation_python,
            serving_python=serving_python,
            student_port=getattr(args, "student_port", None),
            student_forward_response_chunk_size=getattr(
                args, "student_forward_response_chunk_size", None
            ),
        )
        filenames = {
            "smoke": "smoke.json",
            "train": "train.json",
            "evaluation": "evaluation.json",
        }
        if getattr(args, "skip_validation", False):
            for stage in ("smoke", "train"):
                configs[stage].update(
                    run_pretraining_validation=False,
                    run_final_validation=False,
                )
    else:
        configs = {
            "database": build_database_config(
                spec,
                model_key=args.model,
                execution_host=args.execution_host,
                train_gpus=args.train_gpus,
                user_port=args.user_port,
                assistant_port=args.assistant_port,
                train_output=train_output,
                training_python=training_python,
                evaluation_python=evaluation_python,
                serving_python=serving_python,
                admission_root_override=args.admission_root,
                student_port=getattr(args, "student_port", None),
                student_forward_response_chunk_size=getattr(
                    args, "student_forward_response_chunk_size", None
                ),
            )
        }
        filenames = {"database": "database.json"}
        if getattr(args, "skip_validation", False):
            configs["database"].update(
                run_pretraining_validation=False,
                run_final_validation=False,
            )
    gpus = parse_gpus(args.train_gpus)
    manifest = {
        "protocol": "intent-opsd-resolved-config-v1",
        "spec": repo_relative(args.spec),
        "spec_sha256": file_sha256(args.spec),
        "spec_files": spec_hashes(args.spec),
        "run_name": args.run_name,
        "model_key": args.model,
        "model_slug": model["slug"],
        "model": model["model"],
        "model_revision": model["revision"],
        "domain": args.domain,
        "runner": domain["runner"],
        "execution_host": args.execution_host,
        "train_gpus": gpus,
        "sources_per_update": domain["sources_per_update"],
        "paths_per_update": domain["sources_per_update"]
        * domain["paths_per_source"],
        "validation_policy": (
            "deferred_by_explicit_run_override"
            if getattr(args, "skip_validation", False)
            else "configured_default"
        ),
        "files": filenames,
    }
    for role, name in filenames.items():
        write_once(config_dir / name, configs[role])
    write_once(config_dir / "manifest.json", manifest)
    return config_dir, manifest


def build_admission_spec(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    spec = load_spec(args.spec)
    args.training_python = args.training_python or spec["runtimes"]["training_python"]
    model, domain = resolve(spec, args.model, args.domain)
    if not args.teacher_url:
        raise ValueError("--teacher-url is required for admission")
    _, _, default_configs = default_run_paths(args.run_name, model["slug"], args.domain)
    config_dir = ROOT / repo_relative(args.config_dir or default_configs)
    if domain["runner"] == "database":
        if not args.teacher_provenance:
            raise ValueError("Database admission requires --teacher-provenance")
        data_root = admission_root(model["slug"], "database", args.admission_root)
        value = {
            "protocol": "database-teacher-generated-admission-v1",
            "data_output": data_root,
            "teacher_base_url": args.teacher_url,
            "teacher_model": model["model"],
            "model_revision": model["revision"],
            "teacher_service_provenance": repo_relative(args.teacher_provenance),
            "admission_workers": domain["admission_workers"],
            "seed": spec["training"]["seed"],
            "repair_config": domain["repair_config"],
            "prompt_root": domain["prompt_root"],
            "train_source": "data/training/database/train.json",
            "validation_source": "data/training/database/validation.json",
        }
        filename = "database_admission.json"
    else:
        root = admission_root(model["slug"], args.domain, args.admission_root)
        value = {
            "protocol": "model-specific-teacher-generation-v1",
            "domain": args.domain,
            "dataset": domain["source_dataset"],
            "output": f"{root}/train_targets.jsonl",
            "audit_output": f"{root}/train_targets.audit.json",
            "validation_source": domain["validation_source_dataset"],
            "validation_output": f"{root}/validation_targets.jsonl",
            "validation_audit_output": f"{root}/validation_targets.audit.json",
            "base_url": args.teacher_url,
            "model": model["model"],
            "model_revision": model["revision"],
            "workers": domain["admission_workers"],
            "max_tokens": domain["admission_max_tokens"],
            "samples": 4,
            "attempts": 6,
            "seed": spec["training"]["seed"],
        }
        filename = "admission.json"
    write_once(config_dir / filename, value)
    manifest = {
        "protocol": "intent-opsd-admission-spec-v1",
        "spec": repo_relative(args.spec),
        "spec_sha256": file_sha256(args.spec),
        "spec_files": spec_hashes(args.spec),
        "run_name": args.run_name,
        "model_key": args.model,
        "model": model["model"],
        "model_revision": model["revision"],
        "domain": args.domain,
        "file": filename,
    }
    write_once(config_dir / "admission_manifest.json", manifest)
    return config_dir, value


def admission_commands(
    args: argparse.Namespace, config_dir: Path, value: dict[str, Any]
) -> list[list[str]]:
    if args.domain == "database":
        path = config_dir / "database_admission.json"
        return [
            [
                args.training_python,
                "-m",
                "src.opsd.database_admission",
                "--config",
                str(path),
                "--phase",
                phase,
            ]
            for phase in ("prepare", "admit")
        ]
    return [
        [
            args.training_python,
            "-m",
            "scripts.admit_intent_opsd",
            "--domain",
            value["domain"],
            "--dataset",
            dataset,
            "--output",
            output,
            "--audit-output",
            audit,
            "--base-url",
            value["base_url"],
            "--model",
            value["model"],
            "--model-revision",
            value["model_revision"],
            "--workers",
            str(value["workers"]),
            "--max-tokens",
            str(value["max_tokens"]),
            "--samples",
            str(value["samples"]),
            "--attempts",
            str(value["attempts"]),
            "--seed",
            str(value["seed"]),
        ]
        for dataset, output, audit in (
            (value["dataset"], value["output"], value["audit_output"]),
            (value["validation_source"], value["validation_output"], value["validation_audit_output"]),
        )
    ]


def export_validation_histories(train_path: Path, config_dir: Path) -> tuple[str, dict]:
    """Reuse final OPSD Validation dialogues without generating another cohort."""
    train = read_json(train_path) if train_path.is_file() else {}
    records_path = ROOT / train.get("output", "") / "validation_final_records.json"
    if not train or not records_path.is_file():
        raise ValueError("this SFT recipe requires --validation-histories or a completed OPSD run with save_validation_records=true")
    sources = read_json(train["validation_source_dataset"])
    expected = {(str(row["task_id"]), condition) for row in sources for condition in CONDITIONS}
    rows = []
    seen = set()
    for record in read_json(records_path):
        for diagnostic in record["diagnostics"]:
            task_id, condition = str(record["row"]["task_id"]), diagnostic["condition"]
            key = task_id, condition
            if key in seen or key not in expected or not diagnostic["information_complete"]:
                raise ValueError("final Validation has duplicate, unknown or incomplete trajectories")
            seen.add(key)
            rows.append({"task_id": task_id, "condition": condition,
                         "messages": diagnostic["raw_history"] + [
                             {"role": "assistant", "content": diagnostic["student_final_response"]}]})
    if seen != expected:
        raise ValueError("final Validation records do not cover all sources and conditions")
    output = config_dir / "matched_validation_histories.jsonl"
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if output.exists() and output.read_text() != payload:
        raise ValueError("frozen matched-SFT validation histories changed")
    if not output.exists():
        output.write_text(payload)
    return repo_relative(output), {"path": repo_relative(records_path), "sha256": file_sha256(records_path)}


def render_matched_sft(args: argparse.Namespace) -> Path:
    """Bind a matched control to one locally generated OPSD run."""
    spec = load_spec(args.spec)
    config_dir = ROOT / repo_relative(args.opsd_config_dir)
    manifest = read_json(config_dir / "manifest.json")
    verify_spec(manifest, args.spec)
    domain = manifest["domain"]
    _, settings = resolve(spec, manifest["model_key"], domain)
    sft_settings = {**spec["matched_sft"], **settings.get("matched_sft", {})}
    histories = args.validation_histories or sft_settings.get("validation_histories")
    run_validation = not getattr(args, "no_validation", False) and bool(
        args.validation_histories or sft_settings.get("run_validation", False)
    )
    if manifest["runner"] == "database":
        pipeline = read_json(config_dir / "database.json")
        output = ROOT / pipeline["output"]
        train_path = output / "train/config.json"
        evaluation_path = output / "evaluation_config.json"
    else:
        train_path = config_dir / "train.json"
        evaluation_path = config_dir / "evaluation.json"
    history_source = None
    if run_validation and not histories:
        histories, history_source = export_validation_histories(train_path, config_dir)
    training = {
        key: copy.deepcopy(spec["training"][key])
        for key in ("epochs", "learning_rate", "lora_r", "lora_alpha", "seed", "condition_weights")
    }
    training.update(copy.deepcopy(spec["matched_sft"]))
    training["run_validation"] = run_validation
    matrix = {
        "protocol": "opsd4-trajectory-matched-final-only-sft-v1",
        "output_root": repo_relative(args.output_root or config_dir.parent / "matched_sft"),
        "runtimes": spec["runtimes"],
        "training": training,
        "validation_histories": (
            {domain: repo_relative(histories)} if run_validation else {}
        ),
        "cells": {manifest["model_key"]: {domain: {
            "opsd_training_config": repo_relative(train_path),
            "opsd_evaluation_config": repo_relative(evaluation_path),
            "source_objective": "student_prefix_js",
        }}},
    }
    cell = matrix["cells"][manifest["model_key"]][domain]
    if history_source:
        matrix["validation_history_source"] = history_source
    cell.update({key: copy.deepcopy(sft_settings[key]) for key in ("microbatch_size", "activation_offload") if key in sft_settings})
    if training_config := (read_json(train_path) if train_path.exists() else None):
        if training_config.get("model_admission_audit"):
            cell["admission_audit"] = training_config["model_admission_audit"]
    path = config_dir / "matched_sft.json"
    write_once(path, matrix)
    return path


def run_command(
    command: list[str], *, log: Path | None = None, env: dict[str, str] | None = None
) -> None:
    print("RUN " + " ".join(command), flush=True)
    if log is None:
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=True,
        )


def stage_ready(output: Path, *, archive_incomplete: bool) -> bool:
    report = output / "training_report.json"
    if report.exists() and read_json(report).get("completed") is True:
        return True
    if not output.exists() or not any(output.iterdir()):
        return False
    if not archive_incomplete:
        raise RuntimeError(
            f"incomplete output exists at {output}; pass --archive-incomplete "
            "to move it aside explicitly"
        )
    suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
    archived = output.with_name(output.name + f"_incomplete_{suffix}")
    output.rename(archived)
    print(f"ARCHIVED {output} -> {archived}", flush=True)
    return False


def wait_for_gpus(gpus: list[str], minimum_free_mib: int, timeout: int) -> None:
    deadline = time.monotonic() + timeout
    while True:
        free = [
            int(
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "-i",
                        gpu,
                        "--query-gpu=memory.free",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                ).strip()
            )
            for gpu in gpus
        ]
        if all(value >= minimum_free_mib for value in free):
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"GPUs {gpus} did not reach {minimum_free_mib} MiB free; observed {free}"
            )
        time.sleep(30)


def wait_http(port: int, session: str, timeout: int = 1800) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with opener.open(f"http://127.0.0.1:{port}/health", timeout=5):
                return
        except OSError:
            exists = subprocess.run(
                ["tmux", "has-session", "-t", session], capture_output=True
            ).returncode == 0
            if not exists:
                raise RuntimeError(f"service session exited: {session}")
            time.sleep(5)
    raise TimeoutError(f"service on port {port} did not become healthy")


def training_admission_evidence(report: dict, config: dict) -> dict:
    audit = report.get("teacher_admission_audit") or {}
    if audit.get("teacher_generation_only"):
        return audit
    if config.get("require_teacher_competence") is False and config.get("admission_input_hashes"):
        audit = check_training_inputs(config, {"input_hashes": config["admission_input_hashes"]}, config["admission_domain"])
        return {**audit, "source": config["model_admission_audit"],
                "audit_sha256": file_sha256(config["model_admission_audit"])}
    raise RuntimeError("training did not use model-matched Teacher admission")


def validate_training_report(path: Path, config: dict[str, Any]) -> None:
    report = read_json(path)
    if not report.get("completed"):
        raise RuntimeError(f"training did not complete: {path}")
    expected_paths = (
        config["expected_world_size"]
        * config["local_microbatches_per_update"]
        * len(config["condition_weights"])
    )
    if report["objective"] != "student_prefix_js":
        raise RuntimeError("training used a non-Intent-OPSD objective")
    if report["paths_per_update"] != expected_paths:
        raise RuntimeError("training paths/update differ from the resolved config")
    if report["updates"] != len(report["history"]):
        raise RuntimeError("training report is incomplete")
    training_admission_evidence(report, config)
    for row in report["history"]:
        if not math.isfinite(row["loss"]) or not math.isfinite(row["grad_norm"]):
            raise RuntimeError("training produced a non-finite loss or gradient")


def configure_huggingface_runtime(config: dict[str, Any]) -> None:
    home = Path(config["huggingface_home"]).expanduser()
    hub = Path(config["huggingface_hub_cache"]).expanduser()
    if config.get("huggingface_offline", False) and (not home.is_dir() or not hub.is_dir()):
        raise FileNotFoundError(f"shared Hugging Face cache is unavailable: {home}, {hub}")
    home.mkdir(parents=True, exist_ok=True)
    hub.mkdir(parents=True, exist_ok=True)
    values = {
        "HF_HOME": str(home),
        "HF_HUB_CACHE": str(hub),
        "HUGGINGFACE_HUB_CACHE": str(hub),
        "TRANSFORMERS_CACHE": str(hub),
        "HF_HUB_OFFLINE": "1" if config.get("huggingface_offline", True) else "0",
    }
    os.environ.update(values)


def adapter_hashes(path: Path) -> dict[str, str]:
    files = [item for item in path.iterdir() if item.is_file()]
    if not files or not (path / "adapter_model.safetensors").is_file():
        raise RuntimeError(f"final adapter is incomplete: {path}")
    return {item.name: file_sha256(item) for item in sorted(files)}


def validate_evaluation_summary(
    path: Path, *, expected_sources: int, candidate_name: str = "intent_opsd"
) -> dict[str, Any]:
    summary = read_json(path)
    if summary.get("completed") is not True or summary.get("phase") != "formal":
        raise RuntimeError(f"formal evaluation is incomplete: {path}")
    if summary.get("sources") != expected_sources:
        raise RuntimeError("formal evaluation source denominator changed")
    if set(summary.get("runs", {})) != {"base", candidate_name}:
        raise RuntimeError("formal evaluation is missing Base or Intent-OPSD")
    expected_paths = expected_sources * len(CONDITIONS)
    for name, run in summary["runs"].items():
        if run.get("paths") != expected_paths:
            raise RuntimeError(f"{name} evaluation path denominator changed")
        if run.get("failure_types", {}).get("runtime_error", 0):
            raise RuntimeError(f"{name} evaluation contains runtime errors")
        if set(run.get("by_condition", {})) != set(CONDITIONS):
            raise RuntimeError(f"{name} evaluation conditions are incomplete")
        if any(
            row.get("paths") != expected_sources
            for row in run["by_condition"].values()
        ):
            raise RuntimeError(f"{name} per-condition denominator changed")
    return summary


def finalize_standard_audit(config_dir: Path) -> Path:
    train = read_json(config_dir / "train.json")
    evaluation = read_json(config_dir / "evaluation.json")
    train_output = ROOT / train["output"]
    evaluation_output = ROOT / evaluation["run_root"]
    report_path = train_output / "training_report.json"
    summary_path = evaluation_output / "formal/summary.json"
    comparison_path = evaluation_output / "formal/vs_base.json"
    input_hashes_path = freeze_standard_training_inputs(config_dir)
    validate_training_report(report_path, train)
    summary = validate_evaluation_summary(
        summary_path, expected_sources=int(evaluation["expected_sources"])
    )
    if not comparison_path.is_file():
        raise RuntimeError("formal paired Base comparison is missing")
    report = read_json(report_path)
    expected_validation_paths = len(read_json(train["validation_source_dataset"])) * len(
        CONDITIONS
    )
    validation_deferred = not bool(train.get("run_final_validation", True))
    if validation_deferred:
        if report.get("final_validation") is not None or not report.get(
            "final_validation_deferred"
        ):
            raise RuntimeError("training report does not record deferred final Validation")
        validation_paths = 0
    else:
        validation_paths = expected_validation_paths
        if report.get("final_validation", {}).get("paths") != validation_paths:
            raise RuntimeError("formal full Validation summary is missing")
    audit = {
        "protocol": "intent-opsd-standard-final-audit-v1",
        "status": "completed",
        "model": train["model"],
        "model_revision": train["model_revision"],
        "domain": evaluation["domain"],
        "base_generated": True,
        "training": {
            "updates": report["updates"],
            "paths_per_update": report["paths_per_update"],
            "validation_paths": validation_paths,
            "validation_deferred": validation_deferred,
            "teacher_generation_only": training_admission_evidence(report, train)["teacher_generation_only"],
            "admission_evidence": training_admission_evidence(report, train),
        },
        "evaluation": {
            "sources": summary["sources"],
            "paths_per_run": summary["sources"] * len(CONDITIONS),
            "runs": {
                name: {
                    "correct": run["correct"],
                    "paths": run["paths"],
                }
                for name, run in summary["runs"].items()
            },
        },
        "hashes": {
            "training_inputs": file_sha256(input_hashes_path),
            "training_report": file_sha256(report_path),
            "evaluation_inputs": file_sha256(evaluation_output / "input_hashes.json"),
            "evaluation_summary": file_sha256(summary_path),
            "paired_comparison": file_sha256(comparison_path),
            "adapter": adapter_hashes(train_output / "final"),
        },
    }
    output = train_output / "final_audit.json"
    write_once(output, audit)
    return output


def finalize_database_audit(config_dir: Path) -> Path:
    config = read_json(config_dir / "database.json")
    output = ROOT / config["output"]
    report_path = output / "train/training_report.json"
    summary_path = output / "evaluation/formal/summary.json"
    comparison_path = output / "evaluation/formal/vs_base.json"
    validate_training_report(report_path, config)
    report = read_json(report_path)
    validation_deferred = not bool(config.get("run_final_validation", True))
    if validation_deferred and (
        report.get("final_validation") is not None
        or not report.get("final_validation_deferred")
    ):
        raise RuntimeError("Database training report does not record deferred final Validation")
    summary = validate_evaluation_summary(
        summary_path, expected_sources=107, candidate_name="opsd4"
    )
    if not comparison_path.is_file():
        raise RuntimeError("Database paired Base comparison is missing")
    if read_json(output / "status.json").get("state") != "completed":
        raise RuntimeError("Database pipeline did not reach its completed state")
    audit = {
        "protocol": "intent-opsd-database-final-audit-v1",
        "status": "completed",
        "model": config["model"],
        "model_revision": config["model_revision"],
        "domain": "database",
        "base_generated": True,
        "training": {
            "updates": report["updates"],
            "paths_per_update": report["paths_per_update"],
            "validation_deferred": validation_deferred,
        },
        "evaluation": {
            "sources": summary["sources"],
            "paths_per_run": summary["sources"] * len(CONDITIONS),
            "runs": {
                name: {"correct": run["correct"], "paths": run["paths"]}
                for name, run in summary["runs"].items()
            },
        },
        "hashes": {
            "snapshot": file_sha256(output / "snapshot_hashes.json"),
            "databases": file_sha256(output / "database_hashes.json"),
            "training_report": file_sha256(report_path),
            "evaluation_inputs": file_sha256(output / "evaluation/input_hashes.json"),
            "evaluation_summary": file_sha256(summary_path),
            "paired_comparison": file_sha256(comparison_path),
            "adapter": adapter_hashes(output / "train/final"),
        },
    }
    final_path = output / "final_audit.json"
    write_once(final_path, audit)
    return final_path


def run_standard(args: argparse.Namespace, config_dir: Path) -> None:
    manifest = read_json(config_dir / "manifest.json")
    if socket.gethostname().split(".")[0] != manifest["execution_host"]:
        raise RuntimeError(
            f"expected host {manifest['execution_host']}, got {socket.gethostname()}"
        )
    status = config_dir.parent / "status.json"
    configure_huggingface_runtime(read_json(config_dir / "train.json"))
    freeze_standard_training_inputs(config_dir)
    phases = [args.phase] if args.phase != "all" else ["smoke", "train", "evaluate"]
    gpus = manifest["train_gpus"]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=",".join(gpus),
        PYTHONPATH=str(ROOT),
        PYTHONDONTWRITEBYTECODE="1",
        TOKENIZERS_PARALLELISM="false",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        NCCL_IB_DISABLE="1",
        TORCH_NCCL_ASYNC_ERROR_HANDLING="1",
        TORCH_NCCL_ENABLE_MONITORING="0",
        TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="7200",
    )
    for phase in phases:
        if phase in {"smoke", "train"}:
            config_path = config_dir / f"{phase}.json"
            config = read_json(config_path)
            output = ROOT / config["output"]
            if stage_ready(output, archive_incomplete=args.archive_incomplete):
                if read_json(output / "config.json") != config:
                    raise ValueError("completed training output belongs to a different configuration")
                validate_training_report(output / "training_report.json", config)
                continue
            wait_for_gpus(gpus, args.minimum_free_mib, args.gpu_wait_timeout)
            write_status(status, phase, "running")
            output.mkdir(parents=True, exist_ok=True)
            command = [
                args.training_python,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={len(gpus)}",
                "scripts/train_opsd.py",
                "--config",
                str(config_path),
            ]
            run_command(command, log=output / "train.log", env=env)
            validate_training_report(output / "training_report.json", config)
            freeze_standard_training_inputs(config_dir)
            continue
        if phase != "evaluate":
            raise ValueError(f"unsupported standard phase {phase}")
        train = read_json(config_dir / "train.json")
        validate_training_report(
            ROOT / train["output"] / "training_report.json", train
        )
        config_path = config_dir / "evaluation.json"
        evaluation = read_json(config_path)
        output = ROOT / evaluation["run_root"]
        summary = output / "formal/summary.json"
        if summary.exists() and read_json(summary).get("completed") is True:
            continue
        write_status(status, "evaluation_prepare", "running")
        run_command(
            [
                args.evaluation_python,
                "scripts/evaluate_opsd.py",
                "--config",
                str(config_path),
                "--phase",
                "prepare",
            ],
            log=config_dir.parent / "evaluation.log",
        )
        session = re.sub(
            r"[^A-Za-z0-9_-]",
            "-",
            f"intent-opsd-{args.run_name or 'run'}-{args.model}-{args.domain}-assistant",
        )
        if subprocess.run(
            ["tmux", "has-session", "-t", session], capture_output=True
        ).returncode == 0:
            raise RuntimeError(f"conflicting tmux session: {session}")
        command = (
            f"cd {shlex.quote(str(ROOT))} && exec bash "
            f"{shlex.quote(str(output / 'serve_assistant.sh'))} > "
            f"{shlex.quote(str(output / 'service.log'))} 2>&1"
        )
        subprocess.run(["tmux", "new-session", "-d", "-s", session, command], check=True)
        try:
            wait_http(int(evaluation["assistant_port"]), session)
            write_status(status, "evaluation", "running")
            run_command(
                [
                    args.evaluation_python,
                    "scripts/evaluate_opsd.py",
                    "--config",
                    str(config_path),
                    "--phase",
                    "all",
                ],
                log=config_dir.parent / "evaluation.log",
            )
        finally:
            subprocess.run(["tmux", "kill-session", "-t", session], check=False)
        result = read_json(summary)
        if set(result["runs"]) != {"base", "intent_opsd"}:
            raise RuntimeError("evaluation is missing Base or Intent-OPSD")
        freeze_standard_training_inputs(config_dir)
    if "evaluate" in phases:
        finalize_standard_audit(config_dir)
    write_status(status, args.phase, "completed")


def run_database(args: argparse.Namespace, config_dir: Path) -> None:
    configure_huggingface_runtime(read_json(config_dir / "database.json"))
    if args.phase in {"smoke", "train"}:
        raise ValueError("Database owns its smoke/train sequence; use --phase all")
    phase = "evaluate" if args.phase == "evaluate" else "all"
    command = [
        args.training_python,
        "scripts/run_database_opsd.py",
        "--config",
        str(config_dir / "database.json"),
        "--phase",
        phase,
    ]
    run_command(command, log=config_dir.parent / "database.log")
    if phase in {"evaluate", "all"}:
        finalize_database_audit(config_dir)


def planned_run_commands(
    args: argparse.Namespace, config_dir: Path, manifest: dict[str, Any]
) -> list[list[str]]:
    if manifest["runner"] == "database":
        phase = "evaluate" if args.phase == "evaluate" else "all"
        return [[
            args.training_python,
            "scripts/run_database_opsd.py",
            "--config",
            str(config_dir / "database.json"),
            "--phase",
            phase,
        ]]
    phases = [args.phase] if args.phase != "all" else ["smoke", "train", "evaluate"]
    commands: list[list[str]] = []
    for phase in phases:
        if phase in {"smoke", "train"}:
            commands.append([
                args.training_python,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={len(manifest['train_gpus'])}",
                "scripts/train_opsd.py",
                "--config",
                str(config_dir / f"{phase}.json"),
            ])
        else:
            commands.extend([
                [
                    args.evaluation_python,
                    "scripts/evaluate_opsd.py",
                    "--config",
                    str(config_dir / "evaluation.json"),
                    "--phase",
                    "prepare",
                ],
                [
                    args.evaluation_python,
                    "scripts/evaluate_opsd.py",
                    "--config",
                    str(config_dir / "evaluation.json"),
                    "--phase",
                    "all",
                ],
            ])
    return commands


def add_spec_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--spec", default=str(DEFAULT_SPEC))
    parser.add_argument("--model", required=True)
    parser.add_argument("--domain", choices=tuple(load_spec()["domains"]), required=True)
    parser.add_argument("--run-name", default="", help="optional experiment group under runs/")
    parser.add_argument("--config-dir")


def add_run_arguments(parser: argparse.ArgumentParser) -> None:
    add_spec_argument(parser)
    parser.add_argument("--execution-host", default=socket.gethostname().split(".")[0], help="execution host (default: current host)")
    parser.add_argument("--train-gpus", required=True)
    parser.add_argument("--user-port", type=int, required=True)
    parser.add_argument("--assistant-port", type=int, required=True)
    parser.add_argument(
        "--student-port",
        type=int,
        help="local Student vLLM endpoint; required for recipes with vLLM generation",
    )
    parser.add_argument(
        "--student-forward-response-chunk-size",
        type=int,
        help="override the execution-only Student response replay chunk size",
    )
    parser.add_argument("--train-output")
    parser.add_argument("--evaluation-output")
    parser.add_argument("--admission-root")
    parser.add_argument("--training-python")
    parser.add_argument("--evaluation-python")
    parser.add_argument("--serving-python")
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="skip both pretraining and final Validation, while retaining smoke and formal Test",
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    check_parser = subparsers.add_parser("check", help="check recipes and admission inputs without model inference")
    check_parser.add_argument("--spec", default=str(DEFAULT_SPEC))
    check_parser.add_argument("--model")
    check_parser.add_argument("--domain", choices=tuple(load_spec()["domains"]))
    check_parser.add_argument("--runtime", action="store_true", help="also check modules and pip dependency consistency in each Python runtime")
    sft_parser = subparsers.add_parser("sft-config", help="derive a matched-SFT matrix from one OPSD run")
    sft_parser.add_argument("--spec", default=str(DEFAULT_SPEC))
    sft_parser.add_argument("--opsd-config-dir", required=True)
    sft_parser.add_argument("--output-root")
    validation = sft_parser.add_mutually_exclusive_group()
    validation.add_argument("--validation-histories")
    validation.add_argument("--no-validation", action="store_true")
    render_parser = subparsers.add_parser("render", help="write one model/domain config bundle")
    add_run_arguments(render_parser)
    admit_parser = subparsers.add_parser("admit", help="build model-matched Teacher admission")
    add_spec_argument(admit_parser)
    admit_parser.add_argument("--teacher-url", required=True)
    admit_parser.add_argument("--teacher-provenance")
    admit_parser.add_argument("--admission-root")
    admit_parser.add_argument("--training-python")
    admit_parser.add_argument("--dry-run", action="store_true")
    run_parser = subparsers.add_parser("run", help="render and execute one model/domain run")
    add_run_arguments(run_parser)
    run_parser.add_argument(
        "--phase", choices=("smoke", "train", "evaluate", "all"), default="all"
    )
    run_parser.add_argument("--minimum-free-mib", type=int, default=76000)
    run_parser.add_argument("--gpu-wait-timeout", type=int, default=7200)
    run_parser.add_argument("--archive-incomplete", action="store_true")
    run_parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "check":
        result = check_experiments(args)
        print(json.dumps(result, indent=2))
        if not result["passed"]:
            raise SystemExit(1)
        return

    if args.command == "sft-config":
        print(json.dumps({"matrix": str(render_matched_sft(args))}, indent=2))
        return

    if args.command == "admit":
        config_dir, value = build_admission_spec(args)
        commands = admission_commands(args, config_dir, value)
        if args.dry_run:
            print(json.dumps({"config_dir": str(config_dir), "commands": commands}, indent=2))
            return
        for command in commands:
            run_command(command, log=config_dir.parent / "admission.log")
        return

    config_dir, manifest = render_run_bundle(args)
    if args.command == "render":
        print(json.dumps({"config_dir": str(config_dir), **manifest}, indent=2))
        return
    if args.dry_run:
        print(
            json.dumps(
                {
                    "config_dir": str(config_dir),
                    **manifest,
                    "commands": planned_run_commands(args, config_dir, manifest),
                },
                indent=2,
            )
        )
        return
    status = config_dir.parent / "status.json"
    try:
        _, domain = resolve(load_spec(args.spec), args.model, args.domain)
        training_path = config_dir / ("database.json" if manifest["runner"] == "database" else "train.json")
        check_training_inputs(read_json(training_path), domain, args.domain)
        if manifest["runner"] == "database":
            run_database(args, config_dir)
        else:
            run_standard(args, config_dir)
    except BaseException as error:
        write_status(status, args.phase, "failed", error=repr(error))
        raise


if __name__ == "__main__":
    main()
