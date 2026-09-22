"""OPSD training: online Student histories distilled from effective conditions."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from pathlib import Path
from typing import Any

from src.chat import ChatClient
from src.evaluation import run as evaluation_run
from src.opsd.decision_sft import decision_example
from src.opsd.objective import (
    chunk_on_policy_path,
    encode_continuation,
    encode_token_continuation,
    on_policy_path_batch_indices,
    paired_path_js,
    path_batches,
    path_js,
    path_js_from_logits,
    response_logits,
    response_logits_batch,
    response_logits_batch_variable,
    response_prefix_chunk_weight,
    response_prefix_forward_kl,
    task_loss,
    state_teacher_messages,
    teacher_state_weights,
    weighted_forward_kl,
)
from src.opsd.rollout import (
    BASE_CONDITIONS,
    LocalModelChatClient,
    condition_bundle,
    encode_clean_neutral_probe,
    encode_fixed_continuation_bundle,
    encode_on_policy_bundle,
    generate_on_policy_bundle,
    generate_on_policy_conditions,
)
from util.io import read_json, read_jsonl, write_json


CONDITIONS = (*BASE_CONDITIONS, "revision")
STUDENT_PREFIX_METHODS = frozenset(
    {
        "student-prefix-clean-neutral",
        "paired-counterfactual",
        "counterfactual-only",
    }
)
VERIFIED_TARGET_METHODS = frozenset({"verified-target"})


def uses_student_prefix(method: str) -> bool:
    return method in STUDENT_PREFIX_METHODS


def resolve_student_prefix_divergence(config: dict[str, Any], method: str) -> str:
    divergence = config.get("student_prefix_divergence", "js")
    if divergence not in {"js", "forward_kl"}:
        raise ValueError("student_prefix_divergence must be js or forward_kl")
    if divergence != "js" and not uses_student_prefix(method):
        raise ValueError("forward_kl requires Student-prefix training")
    return divergence


def resolve_student_final_answer(config: dict[str, Any], method: str) -> bool:
    required = uses_student_prefix(method)
    enabled = bool(config.get("score_student_final_answer", required))
    if enabled != required:
        raise ValueError(
            "score_student_final_answer also controls final generation; "
            "it must be enabled for Student-prefix training and disabled for fixed-target training"
        )
    return enabled


def install_flex_attention_kernel_options(model: Any, options: Any) -> None:
    if options is None:
        return
    if not isinstance(options, dict):
        raise ValueError("flex_attention_kernel_options must be a mapping")
    frozen_options = dict(options)

    def inject(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]):
        kwargs = dict(kwargs)
        kwargs.setdefault("kernel_options", frozen_options)
        return args, kwargs

    model.register_forward_pre_hook(inject, with_kwargs=True)


@contextmanager
def frozen_teacher_view(student: Any, *, adapter_name: str | None = None):
    """Select a frozen reference, restoring the trainable Student on every exit."""
    was_training = student.training
    student.eval()
    try:
        if adapter_name is None:
            with student.disable_adapter():
                yield student
        else:
            student.set_adapter(adapter_name, inference_mode=True)
            yield student
    finally:
        if adapter_name is not None:
            student.set_adapter("default")
        student.train(was_training)


def resolve_condition_weights(
    configured: dict[str, float] | None, defaults: dict[str, float]
) -> dict[str, float]:
    if configured is None:
        return dict(defaults)
    if set(configured) != set(defaults):
        raise ValueError("condition_weights must name every active condition exactly once")
    weights = {condition: float(configured[condition]) for condition in defaults}
    if any(not math.isfinite(weight) or weight < 0 for weight in weights.values()):
        raise ValueError("condition_weights must be finite and non-negative")
    if not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-8):
        raise ValueError("condition_weights must sum to 1")
    return weights


def instruction(config: dict[str, Any], role: str) -> str:
    prompt = config.get(f"{role}_prompt")
    if prompt:
        return Path(prompt).read_text(encoding="utf-8").strip()
    if role == "student":
        return str(
            config.get("student_instruction", config.get("assistant_instruction", ""))
        )
    return str(config.get("teacher_instruction", ""))


def system_prompt_override(config: dict[str, Any], role: str) -> str | None:
    prompt = config.get(f"{role}_system_prompt")
    if not prompt:
        return None
    text = Path(prompt).read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"{role}_system_prompt is empty")
    return text


def optional_int(config: dict[str, Any], key: str) -> int | None:
    value = config.get(key)
    return None if value is None else int(value)


def configure_user_simulator_prompt(config: dict[str, Any]) -> None:
    """Optionally freeze training rollouts to an explicit User prompt artifact."""

    prompt_path = config.get("user_simulator_prompt")
    if not prompt_path:
        return
    text = Path(prompt_path).read_text(encoding="utf-8")
    required = {
        "[[CONVERSATION_SO_FAR]]",
        "[[SHARDS_REVEALED]]",
        "[[SHARDS_NOT_REVEALED]]",
    }
    missing = sorted(required - set(token for token in required if token in text))
    if missing:
        raise ValueError(f"user_simulator_prompt is missing placeholders: {missing}")
    evaluation_run.ORIGINAL_USER_PROMPT = text


def validate_training_admission(config: dict[str, Any]) -> dict[str, Any] | None:
    if not config.get("require_teacher_competence"):
        return None
    from src.opsd.admission_evidence import (
        validate_admitted_bank,
        validate_model_admitted_bank,
    )

    assert not any(config.get(key) for key in ("teacher_instruction", "teacher_prompt", "teacher_system_prompt")), "Teacher prompt override was not admitted"

    if config.get("model_admission_audit"):
        audit = read_json(config["model_admission_audit"])
        dataset_path = Path(config["dataset"])
        assert hashlib.sha256(dataset_path.read_bytes()).hexdigest() == audit["targets_sha256"]
        return validate_model_admitted_bank(
            read_jsonl(dataset_path),
            read_json(config["source_dataset"]),
            audit,
            model=config["model"],
            revision=config["model_revision"],
            domain=config["admission_domain"],
        )

    return validate_admitted_bank(
        read_jsonl(config["dataset"]), read_json(config["source_dataset"]),
        read_jsonl(config["train_admission_ledger"]), read_json(config["admission_manifest"]),
        model=config["model"], revision=config["model_revision"],
    )


def vllm_generation_client(tokenizer, config):
    from src.opsd.vllm_rollout import VLLMChatClient

    client = VLLMChatClient(
        tokenizer, base_url=config["student_vllm_base_url"], base_model=config["model"],
        max_model_len=config["generation_max_model_len"], timeout=config.get("student_vllm_timeout", 600),
    )
    client.check_route(config["model"])
    return client


def validate_generation_backend(config):
    backend = config.get("student_generation_backend", "hf")
    if backend not in {"hf", "vllm"}:
        raise ValueError("student_generation_backend must be hf or vllm")
    if backend == "vllm" and (
        not uses_student_prefix(config.get("baseline_method", "opsd"))
        or config.get("teacher_adapter")
    ):
        raise ValueError("vLLM generation requires Student-prefix OPSD with the original Base Teacher")
    return backend


def condition_schedule(
    rows: list[dict[str, Any]],
    *,
    seed: int,
    epochs: int,
    block_size: int,
) -> list[list[dict[str, Any]]]:
    """Balance Base/Revision states and return global optimizer blocks."""

    pools = {
        state: [row for row in rows if row["state"] == state]
        for state in ("base", "revision")
    }
    visits: Counter[tuple[str, str]] = Counter()
    items = []
    global_index = 0
    for epoch in range(epochs):
        shuffled = {}
        for state, values in pools.items():
            shuffled[state] = sorted(values, key=lambda row: str(row["task_id"]))
            random.Random(f"{seed}:{epoch}:{state}").shuffle(shuffled[state])
        count = math.ceil(max(map(len, pools.values())) / block_size) * block_size
        for index in range(count):
            base = shuffled["base"][index % len(shuffled["base"])]
            revision = shuffled["revision"][index % len(shuffled["revision"])]
            base_key = (str(base["task_id"]), "base")
            revision_key = (str(revision["task_id"]), "revision")
            items.append(
                {
                    "global_index": global_index,
                    "base": base,
                    "revision": revision,
                    "base_visit": visits[base_key],
                    "revision_visit": visits[revision_key],
                }
            )
            visits[base_key] += 1
            visits[revision_key] += 1
            global_index += 1
    return [
        items[start : start + block_size] for start in range(0, len(items), block_size)
    ]


def paired_condition_schedule(
    rows: list[dict[str, Any]],
    *,
    seed: int,
    epochs: int,
    block_size: int,
    source_schedule: list[str] | None = None,
) -> list[list[dict[str, Any]]]:
    """Return blocks whose Base and Revision rows share the same source."""

    by_key = {(str(row["task_id"]), str(row["state"])): row for row in rows}
    task_ids = sorted(
        task_id
        for task_id, state in by_key
        if state == "base" and (task_id, "revision") in by_key
    )
    items = []
    global_index = 0
    visits: Counter[str] = Counter()
    if source_schedule is not None:
        if epochs != 1 or not source_schedule or len(source_schedule) % block_size:
            raise ValueError("explicit source schedule requires one epoch and complete optimizer blocks")
        if any(task_id not in task_ids for task_id in source_schedule):
            raise ValueError("source schedule contains an unadmitted or unpaired source")
    for epoch in range(epochs):
        shuffled = list(source_schedule if source_schedule is not None else task_ids)
        if source_schedule is None:
            random.Random(f"{seed}:{epoch}:paired").shuffle(shuffled)
        count = math.ceil(len(shuffled) / block_size) * block_size
        for index in range(count):
            task_id = shuffled[index % len(shuffled)]
            items.append(
                {
                    "global_index": global_index,
                    "base": by_key[(task_id, "base")],
                    "revision": by_key[(task_id, "revision")],
                    "base_visit": visits[task_id],
                    "revision_visit": visits[task_id],
                }
            )
            visits[task_id] += 1
            global_index += 1
    return [
        items[start : start + block_size] for start in range(0, len(items), block_size)
    ]


def summarize_evaluation(
    records: list[tuple[dict[str, Any], list[dict[str, Any]]]],
) -> dict[str, Any]:
    paths = [path for _row, diagnostics in records for path in diagnostics]
    by_condition = {}
    for condition in CONDITIONS:
        selected = [path for path in paths if path["condition"] == condition]
        by_condition[condition] = {
            "paths": len(selected),
            "accuracy": sum(path["student_final_correct"] for path in selected)
            / len(selected),
        }
    task_conditions: dict[str, dict[str, bool]] = {}
    for row, diagnostics in records:
        condition_results = task_conditions.setdefault(str(row["task_id"]), {})
        for path in diagnostics:
            condition = str(path["condition"])
            if condition in condition_results:
                raise ValueError(
                    f"duplicate validation path for {row['task_id']}/{condition}"
                )
            condition_results[condition] = bool(path["student_final_correct"])
    expected = set(CONDITIONS)
    incomplete = {
        task_id: sorted(expected - set(results))
        for task_id, results in task_conditions.items()
        if set(results) != expected
    }
    if incomplete:
        raise ValueError(f"incomplete validation orbits: {incomplete}")
    return {
        "states": len(records),
        "paths": len(paths),
        "pooled_accuracy": sum(path["student_final_correct"] for path in paths)
        / len(paths),
        "orbit_accuracy": sum(
            all(results[condition] for condition in CONDITIONS)
            for results in task_conditions.values()
        )
        / len(task_conditions),
        "orbit_tasks": len(task_conditions),
        "by_condition": by_condition,
    }


def evaluate(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    sources: dict[str, dict[str, Any]],
    *,
    device: Any,
    user_client: Any,
    config: dict[str, Any],
    rank: int,
    world_size: int,
    distributed: Any,
    student_client: LocalModelChatClient | None = None,
) -> dict[str, Any]:
    task_ids = list(dict.fromkeys(str(row["task_id"]) for row in rows))
    task_ranks = {
        task_id: index % world_size for index, task_id in enumerate(task_ids)
    }
    local_items = [
        (index, row)
        for index, row in enumerate(rows)
        if task_ranks[str(row["task_id"])] == rank
    ]
    owns_client = student_client is None
    if owns_client and config.get("student_generation_backend", "hf") == "vllm":
        student_client = vllm_generation_client(tokenizer, config)
    elif owns_client:
        student_client = LocalModelChatClient(
            model,
            tokenizer,
            device,
            max_batch_size=int(config.get("student_generation_batch_size", config["rollout_workers"])),
            max_batch_wait_seconds=0.05,
            compile_generation=False,
            static_cache_length=int(config.get("generation_static_cache_length", 4096)),
            max_model_len=config.get("generation_max_model_len"),
        )
    progress_path = None
    progress_lock = threading.Lock()
    progress_counts = [0, 0]
    validation_started = time.monotonic()
    if config.get("save_validation_progress"):
        phase = config.get("validation_phase", "evaluation")
        progress_path = Path(config["output"]) / f"validation_progress.{phase}.rank-{rank}.jsonl"
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        progress_path.write_text("")

    def run(
        item: tuple[int, dict[str, Any]]
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        index, row = item
        conditions = condition_bundle(
            str(row["state"]), index, view_policy="structural_3plus1"
        )

        def generate_condition(condition: str) -> list[dict[str, Any]]:
            _histories, condition_diagnostics = generate_on_policy_conditions(
                sources[str(row["task_id"])],
                (condition,),
                user_client=user_client,
                student_client=student_client,
                bundle_index=index,
                seed=int(config["seed"]) + 10_000 + index,
                user_temperature=float(config["user_temperature"]),
                assistant_temperature=float(config["assistant_temperature"]),
                assistant_top_p=float(config["assistant_top_p"]),
                assistant_instruction="",
                assistant_system_prompt=system_prompt_override(config, "student"),
                assistant_max_tokens=int(config["final_assistant_max_tokens"]),
                intermediate_assistant_max_tokens=optional_int(
                    config, "intermediate_assistant_max_tokens"
                ),
                rollout_workers=1,
                score_final_answer=True,
            )
            return condition_diagnostics

        with ThreadPoolExecutor(max_workers=len(conditions)) as executor:
            diagnostics = [
                diagnostic
                for condition_diagnostics in executor.map(
                    generate_condition, conditions
                )
                for diagnostic in condition_diagnostics
            ]
        if progress_path is not None:
            with progress_lock:
                progress_counts[0] += 1
                progress_counts[1] += len(diagnostics)
                with progress_path.open("a") as handle:
                    handle.write(json.dumps({"completed_states": progress_counts[0], "total_states": len(local_items),
                                             "completed_paths": progress_counts[1], "task_id": row["task_id"],
                                             "seconds": time.monotonic() - validation_started}) + "\n")
        return row, diagnostics

    was_training = model.training
    model.eval()
    try:
        if local_items:
            with ThreadPoolExecutor(
                max_workers=min(int(config.get("validation_rollout_workers", config["rollout_workers"])), len(local_items))
            ) as executor:
                local_records = list(executor.map(run, local_items))
        else:
            local_records = []
    finally:
        if owns_client:
            student_client.close()
        model.train(was_training)

    if world_size == 1:
        records = local_records
    else:
        gathered: list[Any] = [None] * world_size
        distributed.all_gather_object(gathered, local_records)
        records = [record for rank_records in gathered for record in rank_records]
    summary = summarize_evaluation(records)
    if config.get("validation_clean_sources"):
        clean_ids = {str(source["task_id"]) for source in read_json(config["validation_clean_sources"])}
        subset = [record for record in records if str(record[0]["task_id"]) in clean_ids]
        summary["clean_source_subset"] = summarize_evaluation(subset) if subset else {"states": 0, "paths": 0, "orbit_tasks": 0}
    if config.get("save_validation_records") and rank == 0:
        phase = config.get("validation_phase", "evaluation")
        write_json(Path(config["output"]) / f"validation_{phase}_records.json",
                   [{"row": row, "diagnostics": diagnostics} for row, diagnostics in records])
    return summary


def save_adapter(model: Any, tokenizer: Any, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, selected_adapters=["default"])
    tokenizer.save_pretrained(output)


def _main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    config = read_json(args.config)
    configure_user_simulator_prompt(config)
    admission_audit = validate_training_admission(config)

    import torch
    import torch.distributed as distributed
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    expected_world_size = config.get("expected_world_size")
    if expected_world_size is not None and world_size != int(expected_world_size):
        raise ValueError(
            f"config requires world_size={expected_world_size}, got {world_size}"
        )
    torch.cuda.set_device(local_rank)
    if config.get("gpu_memory_fraction"):
        torch.cuda.set_per_process_memory_fraction(
            float(config["gpu_memory_fraction"]), local_rank
        )
    if world_size > 1:
        distributed_timeout_seconds = int(
            config.get("distributed_timeout_seconds", 2 * 60 * 60)
        )
        if distributed_timeout_seconds <= 0:
            raise ValueError("distributed_timeout_seconds must be positive")
        distributed.init_process_group(
            backend="nccl",
            device_id=torch.device("cuda", local_rank),
            timeout=timedelta(seconds=distributed_timeout_seconds),
        )
    device = torch.device("cuda", local_rank)
    seed = int(config["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    rows = read_jsonl(config["dataset"])
    validation_rows = read_jsonl(config["validation_dataset"])
    if config.get("validate_all_sources"):
        validation_rows = [
            {"task_id": str(source["task_id"]), "state": state}
            for source in read_json(config["validation_source_dataset"])
            for state in ("base", "revision")
        ]
    validation_task_limit = config.get("validation_task_limit")
    if validation_task_limit is not None:
        validation_task_ids = sorted({str(row["task_id"]) for row in validation_rows})[
            : int(validation_task_limit)
        ]
        validation_rows = [
            row for row in validation_rows if str(row["task_id"]) in validation_task_ids
        ]
    sources = {
        str(row["task_id"]): row
        for path in (config["source_dataset"], config["validation_source_dataset"])
        for row in read_json(path)
    }

    method = config.get("baseline_method", "opsd")
    student_prefix_divergence = resolve_student_prefix_divergence(config, method)
    teacher_verified_reference = config.get("teacher_verified_reference", False)
    if type(teacher_verified_reference) is not bool:
        raise ValueError("teacher_verified_reference must be boolean")
    if teacher_verified_reference and (
        method != "counterfactual-only" or not config.get("require_teacher_competence")
        or config.get("admission_domain") != "code"
    ):
        raise ValueError("verified-reference Teacher requires admitted Code Student-prefix training")
    student_prefix_loss = (
        weighted_forward_kl if student_prefix_divergence == "forward_kl" else path_js
    )
    generation_backend = validate_generation_backend(config)
    decision_sft_weight = float(config.get("decision_sft_weight", 0.0))
    if not math.isfinite(decision_sft_weight) or decision_sft_weight < 0:
        raise ValueError("decision_sft_weight must be finite and non-negative")
    if decision_sft_weight and method != "paired-sft":
        raise ValueError("decision SFT requires paired-sft")
    lambda_invariance = float(config.get("lambda_invariance", 0.0))
    state_signal_mode = str(config.get("state_signal_mode", "none"))
    lambda_state_signal = float(config.get("lambda_state_signal", 0.0))
    if state_signal_mode not in {"none", "uniform", "state"}:
        raise ValueError("state_signal_mode must be none, uniform, or state")
    if not math.isfinite(lambda_state_signal) or lambda_state_signal < 0:
        raise ValueError("lambda_state_signal must be finite and non-negative")
    if (state_signal_mode == "none") != (lambda_state_signal == 0):
        raise ValueError("state_signal_mode and lambda_state_signal disagree")
    if lambda_state_signal and method not in {"paired-counterfactual", "counterfactual-only"}:
        raise ValueError("state-signal supervision requires D/R Student-prefix training")
    response_prefix_kl_tokens = int(config.get("response_prefix_kl_tokens", 0))
    lambda_response_prefix_kl = float(
        config.get("lambda_response_prefix_kl", 0.0)
    )
    if response_prefix_kl_tokens < 0:
        raise ValueError("response_prefix_kl_tokens must be non-negative")
    if (
        not math.isfinite(lambda_response_prefix_kl)
        or lambda_response_prefix_kl < 0
    ):
        raise ValueError("lambda_response_prefix_kl must be finite and non-negative")
    if (response_prefix_kl_tokens == 0) != (lambda_response_prefix_kl == 0):
        raise ValueError("response-prefix KL token count and weight disagree")
    if lambda_response_prefix_kl and not uses_student_prefix(method):
        raise ValueError("response-prefix KL requires Student-prefix training")
    pair_clean_neutral_prefix = bool(config.get("pair_clean_neutral_prefix", True))
    if lambda_invariance < 0:
        raise ValueError("lambda_invariance must be non-negative")
    if lambda_invariance and method != "student-prefix-clean-neutral":
        raise ValueError(
            "lambda_invariance is only supported for student-prefix-clean-neutral"
        )
    if lambda_invariance and not pair_clean_neutral_prefix:
        raise ValueError("C/N consistency requires pair_clean_neutral_prefix")
    student_prefix_objective = uses_student_prefix(method)
    score_student_final_answer = resolve_student_final_answer(config, method)
    objective = (
        "sft"
        if method in {"sft", "paired-sft"}
        else "verified_target_history_js"
        if method in VERIFIED_TARGET_METHODS
        else (
            (
                f"student_prefix_{student_prefix_divergence}+cn_consistency"
                if lambda_invariance
                else f"student_prefix_{student_prefix_divergence}"
            )
            if student_prefix_objective
            else "fixed_continuation_js"
        )
    )
    if lambda_state_signal:
        objective += f"+{state_signal_mode}_forward_kl"
    if lambda_response_prefix_kl:
        objective += "+response_prefix_forward_kl"
    if method in {"vasd-clean-neutral", "student-prefix-clean-neutral"}:
        view_policy = "vasd_clean_neutral"
        condition_weights = {"clean": 0.5, "neutral": 0.5}
    elif method in {"paired-counterfactual", "counterfactual-only", "paired-sft"}:
        view_policy = "paired_counterfactual"
        condition_weights = {
            "clean": 0.1,
            "neutral": 0.1,
            "discussed": 0.4,
            "revision": 0.4,
        }
    elif method == "vasd-1path":
        view_policy = "single_path"
        condition_weights = {condition: 0.5 for condition in CONDITIONS}
    else:
        view_policy = "structural_3plus1"
        condition_weights = {condition: 0.25 for condition in CONDITIONS}
    condition_weights = resolve_condition_weights(
        config.get("condition_weights"), condition_weights
    )
    local_microbatches = int(config["local_microbatches_per_update"])
    schedule_builder = (
        paired_condition_schedule
        if view_policy in {"vasd_clean_neutral", "paired_counterfactual"}
        else condition_schedule
    )
    schedule_options = {}
    if config.get("source_schedule_path"):
        if schedule_builder is not paired_condition_schedule:
            raise ValueError("explicit source schedule requires paired conditions")
        schedule_options["source_schedule"] = read_json(config["source_schedule_path"])
    schedule = schedule_builder(
        rows,
        seed=seed,
        epochs=int(config["epochs"]),
        block_size=world_size * local_microbatches,
        **schedule_options,
    )
    if config.get("max_updates") is not None:
        schedule = schedule[: int(config["max_updates"])]
    assignments = {}
    if view_policy == "single_path":
        base_states = sorted(
            (str(row["task_id"]), "base") for row in rows if row["state"] == "base"
        )
        assignments = {
            key: BASE_CONDITIONS[index % len(BASE_CONDITIONS)]
            for index, key in enumerate(base_states)
        }
    paths_per_microbatch = (
        2 if view_policy in {"single_path", "vasd_clean_neutral"} else 4
    )
    paths_per_rank_step = local_microbatches * paths_per_microbatch

    attn_implementation = str(config.get("attn_implementation", "sdpa"))
    if attn_implementation not in {"sdpa", "flex_attention"}:
        raise ValueError("attn_implementation must be sdpa or flex_attention")

    tokenizer = AutoTokenizer.from_pretrained(
        config["model"],
        revision=config.get("model_revision"),
        trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        config["model"],
        revision=config.get("model_revision"),
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation=attn_implementation,
    ).to(device)
    flex_attention_kernel_options = config.get("flex_attention_kernel_options")
    if flex_attention_kernel_options is not None:
        if attn_implementation != "flex_attention" or not isinstance(
            flex_attention_kernel_options, dict
        ):
            raise ValueError(
                "flex_attention_kernel_options require flex_attention and a mapping"
            )
    base.config.use_cache = False
    if config.get("init_adapter"):
        student = PeftModel.from_pretrained(
            base, config["init_adapter"], is_trainable=True
        )
    else:
        lora_kwargs = {
            "task_type": "CAUSAL_LM",
            "r": int(config["lora_r"]),
            "lora_alpha": int(config["lora_alpha"]),
            "lora_dropout": 0.0,
            "target_modules": config.get("lora_target_modules", "all-linear"),
        }
        if config.get("lora_exclude_modules"):
            lora_kwargs["exclude_modules"] = config["lora_exclude_modules"]
        student = get_peft_model(
            base,
            LoraConfig(**lora_kwargs),
        )
    install_flex_attention_kernel_options(student, flex_attention_kernel_options)
    teacher_adapter_name = None
    if config.get("teacher_adapter"):
        teacher_adapter_name = "frozen_teacher"
        student.load_adapter(config["teacher_adapter"], adapter_name=teacher_adapter_name, is_trainable=False)
        student.set_adapter("default")
    # LoRA gradients do not require an embedding hook without gradient checkpointing.
    # Omitting that hook also lets compiled decoding avoid requires_grad_ graph breaks.
    if not config.get("compile_generation", False):
        student.enable_input_require_grads()
    if config.get("gradient_checkpointing", False):
        if config.get("compile_generation", False):
            raise ValueError("gradient checkpointing requires eager generation")
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    student.train()
    trainable = [
        parameter for parameter in student.parameters() if parameter.requires_grad
    ]
    if any("lora_" not in name for name, parameter in student.named_parameters() if parameter.requires_grad):
        raise RuntimeError("OPSD must keep all non-LoRA Base parameters frozen")
    if world_size > 1:
        flat_parameters = torch.cat(
            [parameter.data.reshape(-1) for parameter in trainable]
        )
        distributed.broadcast(flat_parameters, src=0)
        offset = 0
        for parameter in trainable:
            elements = parameter.numel()
            parameter.data.copy_(
                flat_parameters[offset : offset + elements].view_as(parameter)
            )
            offset += elements
        del flat_parameters

    @contextmanager
    def reference_model():
        with frozen_teacher_view(student, adapter_name=teacher_adapter_name) as reference:
            yield reference

    initialization_audit = None
    teacher_probe = None
    teacher_probe_logits = None
    if config.get("audit_shared_teacher_checkpoint"):
        if config.get("init_adapter") and not config.get("teacher_adapter"):
            raise ValueError("shared-checkpoint audit requires the same explicit Teacher checkpoint")
        if config.get("teacher_adapter") and Path(config["init_adapter"]).resolve() != Path(config["teacher_adapter"]).resolve():
            raise ValueError("Teacher and Student must initialize from the same SFT checkpoint")
        teacher_probe = encode_continuation(
            tokenizer, state_teacher_messages(rows[0]), rows[0]["verified_continuation"],
            max_length=int(config["max_length"]),
        )
        student.eval()
        with torch.no_grad():
            enabled_logits = response_logits(student, teacher_probe, device).float().cpu()
            with reference_model() as reference:
                teacher_probe_logits = response_logits(reference, teacher_probe, device).float().cpu()
        delta = float((enabled_logits - teacher_probe_logits).abs().max())
        if delta > 1e-5:
            raise RuntimeError(f"Student and Teacher do not share initial weights: {delta}")
        del enabled_logits
        if any("lora_" not in name for name, parameter in student.named_parameters() if parameter.requires_grad):
            raise RuntimeError("non-LoRA model weights are trainable")
        initialization_audit = {"teacher_checkpoint": config.get("teacher_adapter", config["model"]),
                                "initial_logits_max_abs_diff": delta,
                                "only_student_lora_trainable": True}
        initial_trainable_hash = hashlib.sha256()
        for name, parameter in sorted(student.named_parameters()):
            if parameter.requires_grad:
                initial_trainable_hash.update(
                    f"{name}:{tuple(parameter.shape)}:{parameter.dtype}\n".encode()
                )
                initial_trainable_hash.update(
                    parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
                )
        initialization_audit["initial_trainable_sha256"] = initial_trainable_hash.hexdigest()
        student.train()

    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(config["learning_rate"]),
        weight_decay=0.0,
    )
    user_client = ChatClient(
        base_url=os.environ.get("OPSD_USER_BASE_URL", config["user_base_url"]),
        model=config["user_model"],
        trust_env=False,
    )
    output = Path(config["output"])
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        distributed.barrier()

    run_pretraining_validation = bool(config.get("run_pretraining_validation", True))
    reused_validation = (
        read_json(config["reuse_validation_report"])
        if config.get("reuse_validation_report")
        else None
    )
    if not run_pretraining_validation:
        baseline_validation = None
    elif reused_validation is None:
        with torch.no_grad(), reference_model() as reference:
            baseline_validation = evaluate(
                reference,
                tokenizer,
                validation_rows,
                sources,
                device=device,
                user_client=user_client,
                config=dict(config, validation_phase="baseline"),
                rank=rank,
                world_size=world_size,
                distributed=distributed,
            )
    else:
        baseline_validation = reused_validation["baseline_validation"]

    initial_generation_version = None
    if generation_backend == "vllm":
        from src.opsd.vllm_rollout import VLLMAdapterPublisher, synchronize_vllm_adapter

        student_client = vllm_generation_client(tokenizer, config)
        publisher = (
            VLLMAdapterPublisher(
                student_client,
                output,
                keep_last_adapters=config.get("student_vllm_keep_last_adapters"),
            )
            if rank == 0
            else None
        )
        initial_generation_version = synchronize_vllm_adapter(
            student_client, publisher, student, completed_updates=0,
            rank=rank, world_size=world_size, distributed=distributed,
        )
    if not run_pretraining_validation:
        initial_validation = None
    elif reused_validation is None:
        initial_validation = (
            evaluate(
                student,
                tokenizer,
                validation_rows,
                sources,
                device=device,
                user_client=user_client,
                config=dict(config, validation_phase="initial"),
                rank=rank,
                world_size=world_size,
                distributed=distributed,
                student_client=student_client if generation_backend == "vllm" else None,
            )
            if config.get("init_adapter")
            else None
        )
    else:
        initial_validation = (
            reused_validation["final_validation"]
            if config.get("init_adapter")
            else None
        )
    report = {
        "method": method,
        "objective": objective,
        "student_prefix_divergence": (
            student_prefix_divergence if student_prefix_objective else None
        ),
        "model": config["model"],
        "dataset": config["dataset"],
        "train_states": len(rows),
        "validation_states": len(validation_rows),
        "epochs": int(config["epochs"]),
        "updates": len(schedule),
        "world_size": world_size,
        "paths_per_update": paths_per_rank_step * world_size,
        "condition_weights": condition_weights,
        "decision_sft_weight": decision_sft_weight,
        "lambda_invariance": lambda_invariance,
        "state_signal_mode": state_signal_mode,
        "lambda_state_signal": lambda_state_signal,
        "response_prefix_kl_tokens": response_prefix_kl_tokens,
        "lambda_response_prefix_kl": lambda_response_prefix_kl,
        "pair_clean_neutral_prefix": pair_clean_neutral_prefix,
        "score_student_final_answer": score_student_final_answer,
        "compile_generation": bool(config.get("compile_generation", False)),
        "lora_target_modules": config.get("lora_target_modules", "all-linear"),
        "lora_exclude_modules": config.get("lora_exclude_modules"),
        "student_generation_batch_size": (int(config.get("student_generation_batch_size", paths_per_rank_step)) if generation_backend == "hf" else None),
        "student_generation_backend": generation_backend,
        "student_vllm_max_num_seqs": config.get("student_vllm_max_num_seqs") if generation_backend == "vllm" else None,
        "student_vllm_keep_last_adapters": config.get("student_vllm_keep_last_adapters") if generation_backend == "vllm" else None,
        "trainable_parameter_dtypes": sorted({str(parameter.dtype) for parameter in trainable}),
        "generation_static_cache_length": int(config.get("generation_static_cache_length", 4096)),
        "student_forward_batch_size": int(config["student_forward_batch_size"]),
        "student_forward_token_budget": int(config["student_forward_token_budget"]),
        "student_forward_response_chunk_size": int(
            config.get("student_forward_response_chunk_size", 0)
        ),
        "attn_implementation": attn_implementation,
        "flex_attention_kernel_options": flex_attention_kernel_options,
        "consistency_pairs_per_update": (
            world_size * local_microbatches if lambda_invariance else 0
        ),
        "baseline_validation": baseline_validation,
        "pretraining_validation_deferred": not run_pretraining_validation,
        "initial_adapter": config.get("init_adapter"),
        "teacher_adapter": config.get("teacher_adapter"),
        "shared_initialization_audit": initialization_audit,
        "initial_validation": initial_validation,
        "reused_validation_report": config.get("reuse_validation_report"),
        "teacher_admission_audit": admission_audit,
        "teacher_verified_reference": teacher_verified_reference,
        "source_schedule_path": config.get("source_schedule_path"),
        "initial_generation_version": initial_generation_version,
        "history": [],
        "completed": False,
    }
    if rank == 0:
        write_json(output / "config.json", config)
        write_json(output / "training_report.json", report)

    if generation_backend != "vllm":
        student_client = LocalModelChatClient(
            student,
            tokenizer,
            device,
            max_batch_size=int(config.get("student_generation_batch_size", paths_per_rank_step)),
            max_batch_wait_seconds=0.05,
            compile_generation=bool(config.get("compile_generation", False)),
            static_cache_length=int(config.get("generation_static_cache_length", 4096)),
            max_model_len=config.get("generation_max_model_len"),
        )
    rollout_log = output / f"online_rollouts.rank-{rank}.jsonl"
    response_log = output / f"student_final_responses.rank-{rank}.jsonl"
    rollout_log.parent.mkdir(parents=True, exist_ok=True)
    rollout_log.write_text("", encoding="utf-8")
    response_log.write_text("", encoding="utf-8")
    optimizer.zero_grad(set_to_none=True)
    max_length = int(config["max_length"])
    forward_batch_size = int(config["student_forward_batch_size"])
    token_budget = int(config["student_forward_token_budget"])
    response_chunk_size = int(config.get("student_forward_response_chunk_size", 0))
    if response_chunk_size < 0:
        raise ValueError("student_forward_response_chunk_size cannot be negative")
    if response_chunk_size and lambda_state_signal:
        raise ValueError("response chunking does not support state-signal loss")
    defer_teacher_log_softmax = (
        student_prefix_divergence == "js"
        and not lambda_state_signal
        and not lambda_response_prefix_kl
    )
    activation_offload = bool(config.get("student_forward_activation_offload", False))
    student_instruction = instruction(config, "student")
    student_system_prompt = system_prompt_override(config, "student")
    teacher_instruction = instruction(config, "teacher")

    try:
        for update, global_block in enumerate(schedule, start=1):
            step_started = time.perf_counter()
            start = rank * local_microbatches
            local_items = global_block[start : start + local_microbatches]
            jobs = []
            for item in local_items:
                jobs.append((item, item["base"], item["base_visit"]))
                if view_policy not in {"vasd_clean_neutral", "paired_counterfactual"}:
                    jobs.append((item, item["revision"], item["revision_visit"]))

            def generate(
                job: tuple[dict[str, Any], dict[str, Any], int]
            ) -> tuple[Any, ...]:
                item, row, visit = job
                state = row["state"]
                bundle_index = visit
                if view_policy == "single_path" and state == "base":
                    condition = assignments[(str(row["task_id"]), "base")]
                    bundle_index = BASE_CONDITIONS.index(condition)
                histories, diagnostics = generate_on_policy_bundle(
                    sources[str(row["task_id"])],
                    row,
                    user_client=user_client,
                    student_client=student_client,
                    bundle_index=bundle_index,
                    seed=seed
                    + 2 * int(item["global_index"])
                    + int(state == "revision"),
                    user_temperature=float(config["user_temperature"]),
                    assistant_temperature=float(config["assistant_temperature"]),
                    assistant_top_p=float(config["assistant_top_p"]),
                    assistant_instruction=student_instruction,
                    assistant_system_prompt=student_system_prompt,
                    assistant_max_tokens=(
                        int(config["final_assistant_max_tokens"])
                        if student_prefix_objective
                        else None
                    ),
                    intermediate_assistant_max_tokens=optional_int(
                        config, "intermediate_assistant_max_tokens"
                    ),
                    rollout_workers=int(config["rollout_workers"]),
                    score_final_answer=score_student_final_answer,
                    view_policy=view_policy,
                    pair_clean_neutral_prefix=pair_clean_neutral_prefix,
                )
                return item, row, histories, diagnostics

            if view_policy == "paired_counterfactual":

                def generate_pair(item: dict[str, Any]) -> list[tuple[Any, ...]]:
                    base_row = item["base"]
                    revision_row = item["revision"]
                    histories, diagnostics = generate_on_policy_conditions(
                        sources[str(base_row["task_id"])],
                        CONDITIONS,
                        user_client=user_client,
                        student_client=student_client,
                        bundle_index=int(item["base_visit"]),
                        seed=seed + int(item["global_index"]),
                        user_temperature=float(config["user_temperature"]),
                        assistant_temperature=float(config["assistant_temperature"]),
                        assistant_top_p=float(config["assistant_top_p"]),
                        assistant_instruction="",
                        assistant_system_prompt=student_system_prompt,
                        assistant_max_tokens=(
                            int(config["final_assistant_max_tokens"])
                            if student_prefix_objective
                            else None
                        ),
                        intermediate_assistant_max_tokens=optional_int(
                            config, "intermediate_assistant_max_tokens"
                        ),
                        rollout_workers=int(config["rollout_workers"]),
                        score_final_answer=score_student_final_answer,
                        pair_clean_neutral_prefix=pair_clean_neutral_prefix,
                    )
                    return [
                        (item, base_row, histories[:3], diagnostics[:3]),
                        (item, revision_row, histories[3:], diagnostics[3:]),
                    ]

                with ThreadPoolExecutor(max_workers=len(local_items)) as executor:
                    generated = [
                        record
                        for records in executor.map(generate_pair, local_items)
                        for record in records
                    ]
            else:
                with ThreadPoolExecutor(max_workers=len(jobs)) as executor:
                    generated = list(executor.map(generate, jobs))

            rollout_finished = time.perf_counter()
            scores = []
            invariance_scores = []
            state_signal_scores = []
            response_prefix_kl_scores = []
            decision_sft_scores = []
            decision_sft_skips = Counter()
            weighted_objective_scores = []
            condition_scores = {condition: [] for condition in CONDITIONS}
            audits = []
            for item, row, histories, diagnostics in generated:
                state_scores: list[float | None] = [None] * len(diagnostics)
                state_signal_audits = []
                response_prefix_kl_audits = []
                decision_sft_audits = []
                if student_prefix_objective:
                    encoded_paths = encode_on_policy_bundle(
                        row,
                        histories,
                        diagnostics,
                        tokenizer,
                        max_length=max_length,
                        teacher_instruction=teacher_instruction,
                        teacher_verified_reference=teacher_verified_reference,
                    )
                    work_paths = []
                    work_metadata = []
                    for path_index, encoded_path in enumerate(encoded_paths):
                        chunks = (
                            chunk_on_policy_path(
                                encoded_path,
                                max_response_tokens=response_chunk_size,
                            )
                            if response_chunk_size
                            else [(encoded_path, 1.0)]
                        )
                        response_start = 0
                        for chunk, scale in chunks:
                            work_paths.append(chunk)
                            work_metadata.append((path_index, scale, response_start))
                            response_start += len(chunk.student.response_ids)
                    path_score_sums = [0.0] * len(encoded_paths)
                    prefix_score_sums = [0.0] * len(encoded_paths)
                    for batch_indices in on_policy_path_batch_indices(
                        work_paths,
                        max_batch_size=forward_batch_size,
                        token_budget=token_budget,
                    ):
                        path_batch = [work_paths[index] for index in batch_indices]
                        contrast_indices = [
                            index for index in batch_indices
                            if state_signal_mode == "state"
                            and diagnostics[work_metadata[index][0]]["condition"]
                            in {"discussed", "revision"}
                        ]
                        contrast_logp = {}
                        with torch.no_grad(), reference_model() as reference:
                            teacher_logits_batch = response_logits_batch_variable(
                                reference,
                                [path.teacher for path in path_batch],
                                device,
                                pad_token_id=int(tokenizer.pad_token_id),
                            )
                            teacher_targets = (
                                [logits.cpu() for logits in teacher_logits_batch]
                                if defer_teacher_log_softmax
                                else [
                                    torch.log_softmax(logits.float(), dim=-1)
                                    for logits in teacher_logits_batch
                                ]
                            )
                            del teacher_logits_batch
                            if contrast_indices:
                                contrast_row = item[
                                    "revision" if row["state"] == "base" else "base"
                                ]
                                contrast_paths = [
                                    encode_token_continuation(
                                        tokenizer,
                                        state_teacher_messages(contrast_row, teacher_instruction),
                                        work_paths[index].teacher.response_ids,
                                        max_length=max_length,
                                    )
                                    for index in contrast_indices
                                ]
                                contrast_logits = response_logits_batch_variable(
                                    reference, contrast_paths, device,
                                    pad_token_id=int(tokenizer.pad_token_id),
                                )
                                contrast_logp = {
                                    index: torch.log_softmax(logits.float(), dim=-1)
                                    for index, logits in zip(contrast_indices, contrast_logits)
                                }
                                del contrast_logits
                        activation_context = (
                            torch.autograd.graph.save_on_cpu(pin_memory=True)
                            if activation_offload
                            else nullcontext()
                        )
                        with activation_context:
                            student_logits_batch = response_logits_batch_variable(
                                student,
                                [path.student for path in path_batch],
                                device,
                                pad_token_id=int(tokenizer.pad_token_id),
                            )
                        losses = []
                        for work_index, logits, teacher_target in zip(
                            batch_indices,
                            student_logits_batch,
                            teacher_targets,
                        ):
                            path_index, scale, response_start = work_metadata[work_index]
                            teacher_logp = (
                                None if defer_teacher_log_softmax else teacher_target
                            )
                            loss = (
                                path_js_from_logits(
                                    logits, teacher_logits=teacher_target
                                )
                                if defer_teacher_log_softmax
                                else student_prefix_loss(
                                    logits, teacher_logp=teacher_logp
                                )
                            )
                            if not bool(torch.isfinite(loss)):
                                raise FloatingPointError(
                                    f"non-finite {objective} loss for {row['task_id']}"
                                )
                            contribution = loss * scale
                            path_score_sums[path_index] += float(contribution.detach())
                            condition = diagnostics[path_index]["condition"]
                            if lambda_state_signal and condition in {"discussed", "revision"}:
                                weights = (
                                    teacher_state_weights(teacher_logp, contrast_logp[work_index])
                                    if state_signal_mode == "state" else None
                                )
                                auxiliary = weighted_forward_kl(
                                    logits, teacher_logp, weights=weights,
                                )
                                auxiliary_score = float(auxiliary.detach())
                                state_signal_scores.append(auxiliary_score)
                                audit = {
                                    "condition": condition,
                                    "teacher_state": row["state"],
                                    "loss": auxiliary_score,
                                }
                                if weights is not None:
                                    audit.update(
                                        weight_mass=float(weights.sum()),
                                        peak_position=int(weights.argmax()),
                                        peak_mass=float(weights.max()),
                                    )
                                state_signal_audits.append(audit)
                                contribution = contribution + (
                                    lambda_state_signal * auxiliary * scale
                                )
                            prefix_tokens, prefix_scale = (0, 0.0)
                            if lambda_response_prefix_kl:
                                prefix_tokens, prefix_scale = (
                                    response_prefix_chunk_weight(
                                        response_tokens=len(
                                            encoded_paths[
                                                path_index
                                            ].student.response_ids
                                        ),
                                        chunk_start=response_start,
                                        chunk_tokens=int(logits.shape[0]),
                                        max_prefix_tokens=response_prefix_kl_tokens,
                                    )
                                )
                            if lambda_response_prefix_kl and prefix_tokens:
                                auxiliary = response_prefix_forward_kl(
                                    logits,
                                    teacher_logp,
                                    max_tokens=prefix_tokens,
                                )
                                auxiliary_score = float(auxiliary.detach())
                                prefix_score_sums[path_index] += (
                                    auxiliary_score * prefix_scale
                                )
                                response_prefix_kl_audits.append(
                                    {
                                        "condition": condition,
                                        "teacher_state": row["state"],
                                        "loss": auxiliary_score,
                                        "response_start": response_start,
                                        "tokens": prefix_tokens,
                                        "scale": prefix_scale,
                                    }
                                )
                                # Reconstruct one response-level token mean even
                                # when the selected prefix spans several chunks.
                                contribution = contribution + (
                                    lambda_response_prefix_kl
                                    * auxiliary
                                    * prefix_scale
                                )
                            weighted_objective_scores.append(
                                float(contribution.detach()) * condition_weights[condition]
                            )
                            losses.append(contribution * condition_weights[condition])
                        (torch.stack(losses).sum() / local_microbatches).backward()
                    if lambda_response_prefix_kl:
                        response_prefix_kl_scores.extend(prefix_score_sums)
                    for path_index, score in enumerate(path_score_sums):
                        condition = diagnostics[path_index]["condition"]
                        scores.append(score)
                        state_scores[path_index] = score
                        condition_scores[condition].append(score)
                    invariance_audit = None
                    if lambda_invariance:
                        probe_condition = (
                            "clean"
                            if (seed + int(item["global_index"])) % 2 == 0
                            else "neutral"
                        )
                        clean_probe, neutral_probe = encode_clean_neutral_probe(
                            histories,
                            diagnostics,
                            tokenizer,
                            probe_condition=probe_condition,
                            max_length=max_length,
                        )
                        probe_paths = [clean_probe, neutral_probe]
                        if (
                            forward_batch_size >= 2
                            and 2 * max(len(path.input_ids) for path in probe_paths)
                            <= token_budget
                        ):
                            probe_logits = response_logits_batch_variable(
                                student,
                                probe_paths,
                                device,
                                pad_token_id=int(tokenizer.pad_token_id),
                            )
                        else:
                            probe_logits = [
                                response_logits(student, path, device)
                                for path in probe_paths
                            ]
                        invariance_loss = paired_path_js(
                            probe_logits[0], probe_logits[1]
                        )
                        (
                            lambda_invariance
                            * invariance_loss
                            / local_microbatches
                        ).backward()
                        invariance_score = float(invariance_loss.detach())
                        invariance_scores.append(invariance_score)
                        invariance_audit = {
                            "probe_condition": probe_condition,
                            "loss": invariance_score,
                        }
                else:
                    invariance_audit = None
                    teacher, student_paths = encode_fixed_continuation_bundle(
                        row,
                        histories,
                        tokenizer,
                        max_length=max_length,
                        teacher_instruction=teacher_instruction,
                        append_eos=bool(config.get("sft_append_eos", False)) if objective == "sft" else False,
                    )
                    if objective != "sft":
                        with torch.no_grad(), reference_model() as reference:
                            teacher_logp = torch.log_softmax(
                                response_logits(reference, teacher, device).float(),
                                dim=-1,
                            )
                    path_index = 0
                    for batch in path_batches(
                        student_paths,
                        max_batch_size=forward_batch_size,
                        token_budget=token_budget,
                    ):
                        logits_batch = (
                            [response_logits(student, batch[0], device)]
                            if len(batch) == 1
                            else response_logits_batch(
                                student,
                                batch,
                                device,
                                pad_token_id=int(tokenizer.pad_token_id),
                            )
                        )
                        losses = []
                        for logits, encoded in zip(logits_batch, batch):
                            loss = (
                                task_loss(logits, encoded.response_ids)
                                if objective == "sft"
                                else path_js(logits, teacher_logp=teacher_logp)
                            )
                            score = float(loss.detach())
                            condition = diagnostics[path_index]["condition"]
                            scores.append(score)
                            state_scores[path_index] = score
                            condition_scores[condition].append(score)
                            weighted_objective_scores.append(score * condition_weights[condition])
                            losses.append(loss * condition_weights[condition])
                            path_index += 1
                        (torch.stack(losses).sum() / local_microbatches).backward()
                if decision_sft_weight:
                    for history, diagnostic in zip(histories, diagnostics):
                        example = decision_example(
                            sources[str(row["task_id"])], history, diagnostic["condition"],
                        )
                        if example is None:
                            continue
                        if not example["eligible"]:
                            decision_sft_skips[example["skip_reason"]] += 1
                            decision_sft_audits.append(example)
                            continue
                        encoded = encode_continuation(
                            tokenizer, example["messages"], example["target"],
                            max_length=max_length, append_eos=True,
                        )
                        decision_loss = task_loss(
                            response_logits(student, encoded, device), encoded.response_ids,
                        )
                        decision_score = float(decision_loss.detach())
                        decision_sft_scores.append(decision_score)
                        # Two decision examples per source: one D, one R.
                        weighted = decision_sft_weight * 0.5
                        (weighted * decision_loss / local_microbatches).backward()
                        weighted_objective_scores.append(weighted * decision_score)
                        decision_sft_audits.append(dict(
                            example, loss=decision_score, target_tokens=len(encoded.response_ids),
                        ))
                audits.append(
                    {
                        "update": update,
                        "task_id": row["task_id"],
                        "state": row["state"],
                        "training_prefix_source": (
                            "student_final_response"
                            if student_prefix_objective
                            else "verified_continuation"
                        ),
                        "teacher_competence_continuation": row["verified_continuation"],
                        "paths": histories,
                        "diagnostics": diagnostics,
                        "losses": state_scores,
                        "invariance": invariance_audit,
                        "state_signal": state_signal_audits,
                        "response_prefix_kl": response_prefix_kl_audits,
                        "decision_sft": decision_sft_audits,
                    }
                )

            if world_size > 1:
                gradients = [
                    parameter.grad
                    for parameter in trainable
                    if parameter.grad is not None
                ]
                flat_gradient = torch.cat(
                    [gradient.reshape(-1) for gradient in gradients]
                )
                distributed.all_reduce(flat_gradient)
                flat_gradient.div_(world_size)
                offset = 0
                for gradient in gradients:
                    elements = gradient.numel()
                    gradient.copy_(
                        flat_gradient[offset : offset + elements].view_as(gradient)
                    )
                    offset += elements
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable, 1.0, error_if_nonfinite=True,
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            weight_sync_seconds = 0.0
            if generation_backend == "vllm":
                sync_started = time.perf_counter()
                generation_version = synchronize_vllm_adapter(
                    student_client, publisher, student, completed_updates=update,
                    rank=rank, world_size=world_size, distributed=distributed,
                )
                if rank == 0 and config.get("save_optimizer_checkpoint", False):
                    temporary = output / "optimizer.latest.incomplete"
                    torch.save({"completed_updates": update, "optimizer": optimizer.state_dict(),
                                "generation_version": generation_version, "config": config}, temporary)
                    temporary.replace(output / "optimizer.latest.pt")
                if world_size > 1:
                    distributed.barrier()
                weight_sync_seconds = time.perf_counter() - sync_started
            if initialization_audit is not None and update in {1, len(schedule)}:
                with torch.no_grad(), reference_model() as reference:
                    current_probe = response_logits(reference, teacher_probe, device).float().cpu()
                delta = float((current_probe - teacher_probe_logits).abs().max())
                if delta > 1e-5:
                    raise RuntimeError(f"Frozen Teacher changed during OPSD: {delta}")
                initialization_audit[f"teacher_logits_diff_after_update_{update}"] = delta
                named_parameters = dict(student.named_parameters())
                if teacher_adapter_name is not None:
                    changed = any(
                        not torch.equal(parameter, named_parameters[name.replace(".default.", ".frozen_teacher.")])
                        for name, parameter in named_parameters.items() if ".default." in name and "lora_" in name
                    )
                else:
                    changed = any(bool(torch.count_nonzero(parameter)) for name, parameter in named_parameters.items()
                                  if "lora_B" in name)
                initialization_audit["student_adapter_updated"] = changed
                if not changed:
                    raise RuntimeError("Student adapter did not update")
                del current_probe

            with rollout_log.open("a", encoding="utf-8") as handle:
                for audit in audits:
                    handle.write(json.dumps(audit, ensure_ascii=False) + "\n")
            with response_log.open("a", encoding="utf-8") as handle:
                for audit in audits:
                    for diagnostic in audit["diagnostics"]:
                        handle.write(json.dumps({
                            "update": audit["update"],
                            "task_id": audit["task_id"],
                            "state": audit["state"],
                            "condition": diagnostic.get("condition"),
                            "student_final_correct": diagnostic.get("student_final_correct"),
                            "student_final_response": diagnostic.get("student_final_response"),
                        }, ensure_ascii=False) + "\n")
            local_metrics = {
                "scores": scores,
                "condition_scores": condition_scores,
                "invariance_scores": invariance_scores,
                "state_signal_scores": state_signal_scores,
                "response_prefix_kl_scores": response_prefix_kl_scores,
                "decision_sft_scores": decision_sft_scores,
                "decision_sft_skips": dict(decision_sft_skips),
                "objective_loss": (
                    sum(weighted_objective_scores)
                    + lambda_invariance * sum(invariance_scores)
                ) / local_microbatches,
                "grad_norm": float(grad_norm),
                "memory_gib": torch.cuda.max_memory_allocated(local_rank) / (1024**3),
                "rollout_seconds": rollout_finished - step_started,
                "weight_sync_seconds": weight_sync_seconds,
                "step_seconds": time.perf_counter() - step_started,
                "answer_tokens": sum(
                    len(diagnostic.get("student_final_token_ids") or [])
                    for audit in audits
                    for diagnostic in audit["diagnostics"]
                ),
            }
            if world_size == 1:
                gathered = [local_metrics]
            else:
                gathered = [None] * world_size
                distributed.all_gather_object(gathered, local_metrics)
            if rank == 0:
                all_scores = [
                    score for metrics in gathered for score in metrics["scores"]
                ]
                by_condition = {
                    condition: [
                        score
                        for metrics in gathered
                        for score in metrics["condition_scores"][condition]
                    ]
                    for condition in CONDITIONS
                }
                record = {
                    "update": update,
                    "loss": sum(all_scores) / len(all_scores),
                    "objective_loss": (
                        sum(metrics["objective_loss"] for metrics in gathered) / world_size
                    ),
                    "state_signal_loss": (
                        sum(sum(metrics["state_signal_scores"]) for metrics in gathered)
                        / sum(len(metrics["state_signal_scores"]) for metrics in gathered)
                        if lambda_state_signal else None
                    ),
                    "response_prefix_kl_loss": (
                        sum(
                            sum(metrics["response_prefix_kl_scores"])
                            for metrics in gathered
                        )
                        / sum(
                            len(metrics["response_prefix_kl_scores"])
                            for metrics in gathered
                        )
                        if lambda_response_prefix_kl else None
                    ),
                    "decision_sft_loss": (
                        sum(sum(m["decision_sft_scores"]) for m in gathered)
                        / sum(len(m["decision_sft_scores"]) for m in gathered)
                        if any(m["decision_sft_scores"] for m in gathered) else None
                    ),
                    "decision_sft_examples": sum(len(m["decision_sft_scores"]) for m in gathered),
                    "decision_sft_skips": dict(sum(
                        (Counter(m["decision_sft_skips"]) for m in gathered), Counter(),
                    )),
                    "loss_by_condition": {
                        condition: sum(values) / len(values) if values else None
                        for condition, values in by_condition.items()
                    },
                    "invariance_loss": (
                        sum(
                            score
                            for metrics in gathered
                            for score in metrics["invariance_scores"]
                        )
                        / sum(
                            len(metrics["invariance_scores"])
                            for metrics in gathered
                        )
                        if any(metrics["invariance_scores"] for metrics in gathered)
                        else None
                    ),
                    "grad_norm": float(grad_norm),
                    "max_memory_gib_by_rank": [
                        metrics["memory_gib"] for metrics in gathered
                    ],
                    "rollout_seconds": max(metrics["rollout_seconds"] for metrics in gathered),
                    "weight_sync_seconds": max(metrics["weight_sync_seconds"] for metrics in gathered),
                    "step_seconds": max(metrics["step_seconds"] for metrics in gathered),
                    "answer_tokens": sum(metrics["answer_tokens"] for metrics in gathered),
                    "answer_tokens_per_second": sum(
                        metrics["answer_tokens"] for metrics in gathered
                    ) / max(metrics["step_seconds"] for metrics in gathered),
                }
                report["history"].append(record)
                write_json(output / "training_report.json", report)
                print(json.dumps(record, ensure_ascii=False), flush=True)
        if world_size > 1:
            distributed.barrier()
        if rank == 0:
            save_adapter(student, tokenizer, output / "final")
        if world_size > 1:
            distributed.barrier()

        run_final_validation = bool(config.get("run_final_validation", True))
        final_validation = (
            evaluate(
                student,
                tokenizer,
                validation_rows,
                sources,
                device=device,
                user_client=user_client,
                config=dict(config, validation_phase="final"),
                rank=rank,
                world_size=world_size,
                distributed=distributed,
                student_client=student_client,
            )
            if run_final_validation
            else None
        )
        if rank == 0:
            report["final_validation"] = final_validation
            report["final_validation_deferred"] = not run_final_validation
            report["completed"] = True
            write_json(output / "training_report.json", report)
            print(
                json.dumps(
                    final_validation
                    if run_final_validation
                    else {"final_validation_deferred": True},
                    ensure_ascii=False,
                ),
                flush=True,
            )
        if world_size > 1:
            distributed.destroy_process_group()
    finally:
        student_client.close()

def main(argv: list[str] | None = None) -> None:
    try:
        _main(argv)
    finally:
        # This wrapper is also used by scripts/train_opsd.py, so it
        # covers failures before the inner training-loop finally is entered.
        try:
            import torch.distributed as distributed

            if distributed.is_available() and distributed.is_initialized():
                distributed.destroy_process_group()
        except Exception as error:
            print(f"warning: distributed cleanup failed: {error}", file=sys.stderr)


if __name__ == "__main__":
    main()
