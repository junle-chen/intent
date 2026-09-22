"""Evaluate a trained adapter and paired Base with the current paper protocol."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from datetime import datetime, timezone
import urllib.request

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=False)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()





def evaluation_run_names(config, models):
    return list(models)


def configured_rollout_seed(config):
    """Return the explicit evaluation trajectory seed, preserving seed 0 by default."""

    value = config.get("rollout_seed", 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("rollout_seed must be a non-negative integer")
    return value


def configured_user_simulator_prompt(config, runtime_root):
    """Bind the configured User prompt to the prompt imported by the evaluator."""

    configured = ROOT / config["user_simulator_prompt"]
    runtime = runtime_root / "prompts/user_agent.txt"
    require(configured.is_file(), f"configured User prompt is missing: {configured}")
    require(runtime.is_file(), f"runtime User prompt is missing: {runtime}")
    require(
        digest(configured) == digest(runtime),
        "configured User prompt differs from the runtime evaluator prompt",
    )
    return configured, runtime


def evaluation_quality(rows):
    """Expose non-fatal protocol fallbacks and truncation in every run summary."""

    diagnostics = Counter()
    fallback_reasons = Counter()
    termination_reasons = Counter()
    for row in rows:
        termination_reasons[str(row.get("termination_reason"))] += 1
        used_fallback = False
        any_length = False
        final_length = False
        user_context_truncated = False
        assistant_context_truncated = False
        final_context_truncated = False
        for turn in row.get("turns", []):
            user_call = turn.get("user_call") or {}
            assistant_call = turn.get("assistant_call") or {}
            if user_call.get("fallback_reason"):
                used_fallback = True
                fallback_reasons[str(user_call["fallback_reason"]).split(":", 1)[0]] += 1
            user_context_truncated |= bool(user_call.get("context_history_truncated"))
            assistant_context_truncated |= bool(
                assistant_call.get("context_history_truncated")
            )
            is_length = assistant_call.get("finish_reason") == "length"
            any_length |= is_length
            final_length |= is_length and bool(assistant_call.get("final_answer_turn"))
            final_context_truncated |= bool(
                assistant_call.get("context_history_truncated")
                and assistant_call.get("final_answer_turn")
            )
        diagnostics["fallback_trajectories"] += used_fallback
        diagnostics["assistant_length_trajectories"] += any_length
        diagnostics["final_answer_length_trajectories"] += final_length
        diagnostics["user_context_truncated_trajectories"] += user_context_truncated
        diagnostics["assistant_context_truncated_trajectories"] += assistant_context_truncated
        diagnostics["final_context_truncated_trajectories"] += final_context_truncated
    return {
        **dict(diagnostics),
        "fallback_reason_types": dict(fallback_reasons),
        "termination_reasons": dict(termination_reasons),
    }


def validate_complete_trajectory(name, row):
    """Reject structurally incomplete main-table paths before aggregation."""

    key = f"{name}/{row.get('task_id')}/{row.get('condition')}"
    require(row.get("completed") is True, f"{key} is incomplete")
    for field in ("information_complete", "event_completed", "finalization_completed"):
        require(row.get(field) is True, f"{key} has {field}=false")
    require(row.get("failure_type") != "runtime_error", f"{key} has a runtime error")
    state = row.get("compiled_state") or {}
    require(state.get("status") == "active", f"{key} has inactive compiled state")
    expected_decision = {
        "clean": None,
        "neutral": None,
        "discussed": "rejected",
        "revision": "accepted",
    }.get(row.get("condition"))
    require(
        row.get("condition") in {"clean", "neutral", "discussed", "revision"},
        f"{key} has unsupported main-table condition",
    )
    require(
        state.get("last_decision") == expected_decision,
        f"{key} has the wrong compiled decision",
    )
    messages = row.get("messages") or []
    require(
        bool(messages)
        and messages[-1].get("role") == "assistant"
        and messages[-1].get("content") == row.get("final_response"),
        f"{key} final response is not bound to the saved conversation",
    )
    turns = row.get("turns") or []
    final_call = (turns[-1].get("assistant_call") or {}) if turns else {}
    require(final_call.get("final_answer_turn") is True, f"{key} lacks a final-answer call")


def freeze(config, config_path):
    """Bind a new evaluation to current source/data and the selected adapter."""
    require(not config.get("include_main_table_base", False),
            "historical result reuse is not supported; evaluate a paired Base run")
    output = ROOT / config["run_root"]
    dataset = ROOT / config["dataset"]
    domain = config["domain"]
    sources = [row for row in read(dataset) if row["task"] == domain]
    require(len(sources) == config["expected_sources"], f"unexpected {domain} source count")
    canonical = [row for row in read(ROOT / "data/evaluation/dataset.json")
                 if row["task"] == domain]
    require(sources == canonical,
            f"{domain} sources differ from the canonical release")
    prompt, _ = configured_user_simulator_prompt(config, ROOT)
    adapter = ROOT / config["adapter"]
    require((adapter / "adapter_model.safetensors").is_file(), "trained adapter is missing")
    files = [config_path, Path(__file__), dataset, prompt, *ROOT.glob("*.py")]
    for folder in ("src", "tasks", "util"):
        files.extend((ROOT / folder).rglob("*.py"))
    files.extend((ROOT / "prompts").rglob("*.txt"))
    files.extend(adapter.glob("*"))
    hashes = {str(path.relative_to(ROOT)): digest(path)
              for path in sorted(set(files)) if path.is_file()}
    path = output / "input_hashes.json"
    if path.exists():
        require(read(path) == hashes, "frozen evaluation inputs changed")
    else:
        write(path, hashes)
    return output, ROOT, ROOT, dataset, sources


def make_services(config, output):
    serving = config.get("serving", {})
    for role in ["assistant", "user"]:
        model = config["base_model"] if role == "assistant" else config["user_model"]
        revision = config["model_revision"] if role == "assistant" else config["user_revision"]
        max_num_seqs = config.get(
            f"{role}_max_num_seqs",
            serving.get(f"{role}_max_num_seqs", serving.get("max_num_seqs", 64)),
        )
        max_num_batched_tokens = config.get(
            f"{role}_max_num_batched_tokens",
            serving.get(f"{role}_max_num_batched_tokens", serving.get("max_num_batched_tokens", 65536)),
        )
        # Load inside the service too: an existing tmux server may have an older environment.
        bootstrap = (
            "from dotenv import load_dotenv; "
            "load_dotenv('.env', override=False); "
            "import runpy; runpy.run_module('vllm.entrypoints.cli.main', run_name='__main__')"
        )
        command = [config["serving_python"], "-c", bootstrap, "serve", model,
                   "--revision", revision, "--tokenizer-revision", revision,
                   "--served-model-name", model, "--host", "127.0.0.1",
                   "--port", str(config[f"{role}_port"]), "--gpu-memory-utilization", str(serving.get("gpu_memory_utilization", .92)),
                   "--max-model-len", str(serving.get("max_model_len", 32768)), "--max-num-batched-tokens",
                   str(max_num_batched_tokens),
                   "--max-num-seqs", str(max_num_seqs),
                   "--seed", "0", "--generation-config", "vllm",
                   "--enable-prefix-caching", "--enable-chunked-prefill",
                   "--disable-uvicorn-access-log"]
        if config.get("serve_default_chat_template_kwargs", True):
            command += [
                "--default-chat-template-kwargs",
                '{"enable_thinking":false}',
            ]
        if role == "assistant":
            if config.get("assistant_language_model_only"):
                command += ["--language-model-only"]
            command += ["--enable-lora", "--max-lora-rank", "16", "--lora-modules",
                        f'{config["adapter_model"]}={ROOT / config["adapter"]}']
        if config.get("serving_invariant"):
            command.remove("--enable-prefix-caching")
            command += ["--dtype", "bfloat16", "--attention-backend", "FLASH_ATTN", "--enforce-eager",
                        "--no-async-scheduling", "--no-enable-prefix-caching"]
        text = "#!/usr/bin/env bash\nset -euo pipefail\n"
        text += f"cd {shlex.quote(str(ROOT))}\n"
        text += f"export CUDA_VISIBLE_DEVICES={shlex.quote(config[f'{role}_gpu'])}\n"
        text += "export PYTHONDONTWRITEBYTECODE=1\n"
        if config.get("huggingface_home"):
            text += f"export HF_HOME={shlex.quote(config['huggingface_home'])}\n"
            text += f"export HF_HUB_CACHE={shlex.quote(config['huggingface_hub_cache'])}\n"
            text += f"export HUGGINGFACE_HUB_CACHE={shlex.quote(config['huggingface_hub_cache'])}\n"
            text += f"export TRANSFORMERS_CACHE={shlex.quote(config['huggingface_hub_cache'])}\n"
            if config.get("huggingface_offline", True):
                text += "export HF_HUB_OFFLINE=1\n"
        if config.get("serving_invariant"):
            text += "export VLLM_BATCH_INVARIANT=1\n"
        text += "exec " + shlex.join(command) + "\n"
        (output / f"serve_{role}.sh").write_text(text)


def probe(config, output):
    result = {}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for role in ["assistant", "user"]:
        url = f'http://127.0.0.1:{config[f"{role}_port"]}/v1'
        with opener.open(url + "/models", timeout=30) as response:
            models = json.load(response)["data"]
        expected = [config["base_model"], config["adapter_model"]] if role == "assistant" else [config["user_model"]]
        require(
            set(expected) <= {m["id"] for m in models},
            f"{role} service does not expose the expected model identities",
        )
        if role == "assistant":
            adapter = next(m for m in models if m["id"] == config["adapter_model"])
            require(
                Path(adapter["root"]).resolve() == (ROOT / config["adapter"]).resolve(),
                "served adapter path differs from the frozen evaluation adapter",
            )
            require(
                adapter["parent"] == config["base_model"],
                "served adapter base model differs from the frozen model",
            )
        result[role] = {"models": models, "probes": []}
        probe_models = expected
        if role == "assistant" and not config.get("evaluate_base", True):
            probe_models = [config["adapter_model"]]
        for model in probe_models:
            body = {"model": model, "messages": [{"role": "user", "content": "Reply with the word ready."}],
                    "temperature": 0, "max_tokens": 16, "seed": 0,
                    "chat_template_kwargs": {"enable_thinking": False}}
            request = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
            with opener.open(request, timeout=120) as response:
                answer = json.load(response)
            require(
                answer["choices"][0]["message"]["content"],
                f"{role}/{model} service probe returned an empty response",
            )
            result[role]["probes"].append(answer)
    write(output / "service_probe.json", result)


def evaluate(config, phase, output, reference, snapshot, dataset, sources):
    phase_root = output / phase
    phase_root.mkdir(exist_ok=True)
    selected = sources[:1] if phase == "smoke" else sources
    expected = {(r["task_id"], c) for r in selected for c in config["conditions"]}
    runtime_root = ROOT
    prompt, runtime_prompt = configured_user_simulator_prompt(config, runtime_root)
    python_paths = [str(runtime_root)]
    if os.environ.get("PYTHONPATH"):
        python_paths.append(os.environ["PYTHONPATH"])
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(python_paths),
        PYTHONDONTWRITEBYTECODE="1",
    )
    candidate_name = config.get("candidate_name", "opsd4")
    models = {candidate_name: config["adapter_model"]}
    if config.get("evaluate_base", True):
        models = {"base": config["base_model"], **models}
    user_url = f'http://127.0.0.1:{config["user_port"]}'
    assistant_url = f'http://127.0.0.1:{config["assistant_port"]}'

    def launch(job):
        name, model, condition = job
        checkpoint = phase_root / name / f"{condition}.jsonl"
        checkpoint.parent.mkdir(exist_ok=True)
        runtime = f'{config["base_model"]}@{config["model_revision"]}'
        if name == candidate_name:
            runtime += "+" + config.get("adapter_identity", "actions-joint4") + "@" + digest(
                ROOT / config["adapter"] / "adapter_model.safetensors")
        command = [config["evaluation_python"], "-m", "src.evaluation.run",
                   "--dataset", str(dataset), "--domains", config.get("domain", "actions"), "--conditions", condition,
                   "--output", str(checkpoint), "--keep-checkpoint",
                   "--log-root", str(phase_root / "log" / name),
                   "--result-root", str(phase_root / "aggregate" / name), "--log-timestamp", "current",
                   "--user-base-url", user_url, "--user-model", config["user_model"],
                   "--user-runtime", f'{config["user_model"]}@{config["user_revision"]}',
                   "--assistant-base-url", assistant_url, "--assistant-model", model,
                   "--assistant-runtime", runtime, "--source-turn-policy", "simulated",
                   "--trajectory-policy", "event_post_natural", "--generation-cache-scope", "trajectory",
                   "--workers", str(config["workers_per_condition"]),
                   "--rollout-seed", str(configured_rollout_seed(config)),
                   "--user-temperature", "0.3",
                   "--assistant-temperature", "0", "--assistant-top-p", "1",
                   "--assistant-max-tokens", "4096", "--disable-env-proxy"]
        if phase == "smoke":
            command += ["--task-ids", sources[0]["task_id"]]
        write(checkpoint.with_suffix(".command.json"), {"cwd": str(snapshot), "argv": command})
        print(f"START {phase}/{name}/{condition}", flush=True)
        with checkpoint.with_suffix(".log").open("a") as log:
            subprocess.run(command, cwd=runtime_root, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f"DONE {phase}/{name}/{condition}", flush=True)

    jobs = [(name, model, c) for name, model in models.items() for c in config["conditions"]]
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        list(pool.map(launch, jobs))
    summary = {
        "phase": phase,
        "completed": True,
        "sources": len(selected),
        "user_simulator_prompt": str(prompt.relative_to(ROOT)),
        "user_simulator_prompt_sha256": digest(prompt),
        "runtime_user_simulator_prompt": str(runtime_prompt),
        "runtime_user_simulator_prompt_sha256": digest(runtime_prompt),
        "runs": {},
    }
    manifest_reference = None
    if config.get("evaluate_base", True):
        manifest_reference = read(
            phase_root / "base" / "clean.manifest.json"
        )
    else:
        manifest_reference = read(
            phase_root / candidate_name / "clean.manifest.json"
        )
    for name in evaluation_run_names(config, models):
        combined = []
        manifests = []
        for condition in config["conditions"]:
            path = phase_root / name / f"{condition}.jsonl"
            combined += [r for r in rows(path) if (r["task_id"], r["condition"]) in expected]
            manifests.append(read(path.with_suffix(".manifest.json")))
        keys = [(r["task_id"], r["condition"]) for r in combined]
        require(
            len(keys) == len(expected) and set(keys) == expected,
            f"{name} trajectory coverage differs from the expected cohort",
        )
        for r in combined:
            validate_complete_trajectory(name, r)
            for turn in r["turns"]:
                call = turn.get("assistant_call")
                if call:
                    require(
                        call["temperature"] == 0 and call["top_p"] == 1,
                        f"{name}/{r['task_id']} used non-deterministic Assistant sampling",
                    )
        dataset_sha256 = digest(dataset)
        for manifest in manifests:
            for key in ["protocol", "user_model", "user_runtime", "source_turn_policy",
                        "user_temperature", "assistant_temperature", "assistant_top_p", "user_max_tokens",
                        "assistant_max_tokens", "intermediate_assistant_max_tokens", "rollout_seed", "assistant_prompt"]:
                require(
                    manifest.get(key) == manifest_reference.get(key),
                    f"{name} manifest differs on {key}",
                )
            require(manifest.get("dataset_sha256") == dataset_sha256,
                    f"{name} manifest dataset content differs")
        combined_path = phase_root / f"{name}.jsonl"
        combined_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in combined))
        write(combined_path.with_suffix(".manifest.json"), dict(manifests[0], conditions=config["conditions"],
                                                               sources=len(selected), expected_jobs=len(combined)))
        counts = {}
        for condition in config["conditions"]:
            part = [r for r in combined if r["condition"] == condition]
            correct = sum(r["verifier"]["correct"] for r in part)
            counts[condition] = {"correct": correct, "paths": len(part), "accuracy": correct / len(part)}
        summary["runs"][name] = {"correct": sum(r["verifier"]["correct"] for r in combined),
                                  "paths": len(combined), "by_condition": counts,
                                  "failure_types": dict(Counter(r["failure_type"] for r in combined)),
                                  "evaluation_quality": evaluation_quality(combined)}
    if phase == "formal":
        reference_names = []
        if config.get("evaluate_base", True):
            reference_names.append("base")
        for reference_name in reference_names:
            command = [config["evaluation_python"], "-m", "src.evaluation.compare",
                       "--reference", reference_name, "--source-dataset", str(dataset),
                       "--output", str(phase_root / f"vs_{reference_name}.json")]
            for name in summary["runs"]:
                command += ["--run", f"{name}={phase_root / (name + '.jsonl')}"]
            with (phase_root / f"compare_{reference_name}.log").open("w") as log:
                subprocess.run(command, cwd=runtime_root, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    write(phase_root / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="evaluation.json from intent_opsd.py render")
    parser.add_argument("--phase", choices=["prepare", "probe", "smoke", "formal", "all"], required=True)
    args = parser.parse_args()
    config_path = ROOT / args.config
    config = read(config_path)
    output, reference, snapshot, dataset, sources = freeze(config, config_path)
    if args.phase == "prepare":
        make_services(config, output)
        write(output / "config.json", config)
        return
    write(output / "status.json", {"phase": args.phase, "state": "running", "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        probe(config, output)
        phases = ["smoke", "formal"] if args.phase == "all" else [args.phase]
        for phase in phases:
            if phase != "probe":
                write(output / "status.json", {"phase": phase, "state": "running"})
                evaluate(config, phase, output, reference, snapshot, dataset, sources)
                freeze(config, config_path)
        write(output / "status.json", {"phase": args.phase, "state": "completed", "finished_at": datetime.now(timezone.utc).isoformat()})
    except Exception as error:
        write(output / "status.json", {"phase": args.phase, "state": "failed", "error": str(error)})
        raise


if __name__ == "__main__":
    main()
