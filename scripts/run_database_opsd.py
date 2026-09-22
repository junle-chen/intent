"""Freeze, train, and evaluate Database Intent-OPSD with the current implementation."""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
import math
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import json


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.evaluate_opsd import read, rows, digest as sha, write
CONDITIONS = ["clean", "neutral", "discussed", "revision"]
ADMISSION_ASSET_KEYS = ("admission_manifest", "train_admission_ledger", "validation_admission_ledger",
                        "validation_admitted_sources", "validation_clean_sources", "preparation_report",
                        "train_admission_report", "validation_admission_report")


def verify_frozen(output, *, databases=False):
    manifests = ["snapshot_hashes.json"]
    if databases:
        manifests.append("database_hashes.json")
    for manifest in manifests:
        for name, expected in read(output / manifest).items():
            if sha(output / "snapshot" / name) != expected:
                raise RuntimeError(f"Frozen experiment input changed: {name}")


def run(argv, *, cwd, log, env=None):
    print("RUN " + shlex.join(argv), flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as handle:
        subprocess.run(argv, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)


def state(output, phase, status="running", **extra):
    write(output / "status.json", {"phase": phase, "state": status, **extra})


def planned_updates(config, snapshot):
    count = len(read(snapshot / config["source_dataset"]))
    return math.ceil(count / 4) * int(config["epochs"])


def validate_config(config):
    method = config["baseline_method"]
    assert not any(config.get(k) for k in ("teacher_adapter", "lambda_state_signal", "decision_sft_weight"))
    if method == "counterfactual-only":
        assert config["condition_weights"] == dict.fromkeys(CONDITIONS, .25)
        assert not any(config.get(k) for k in ("init_adapter", "lambda_invariance", "pair_clean_neutral_prefix"))
    elif method == "student-prefix-clean-neutral":
        assert config["condition_weights"] == {"clean": .5, "neutral": .5}
        assert config["lambda_invariance"] == .1 and config["pair_clean_neutral_prefix"]
        assert not config.get("init_adapter")
    elif method == "paired-counterfactual":
        assert config["condition_weights"] == dict(zip(CONDITIONS, (.1, .1, .4, .4)))
        assert config.get("init_adapter") and not config["lambda_invariance"]
        assert not config["pair_clean_neutral_prefix"]
    else:
        raise ValueError(f"Unsupported Database training method: {method}")
    assert config["max_length"] == config["generation_max_model_len"] == 32768
    assert config["intermediate_assistant_max_tokens"] == config["final_assistant_max_tokens"] == 4096
    assert config["assistant_temperature"] == 0 and config["assistant_top_p"] == 1
    assert config["expected_world_size"] * config["local_microbatches_per_update"] == 4
    assert len(config["train_gpus"].split(",")) == config["expected_world_size"]
    if config.get("require_teacher_competence"):
        assert not any(config.get(key) for key in ("teacher_instruction", "teacher_prompt", "teacher_system_prompt")), "Teacher prompt override was not admitted"


def prepare(config, config_path, output):
    validate_config(config)
    snapshot = output / "snapshot"
    frozen_markers = [
        output / "snapshot_hashes.json",
        output / "database_hashes.json",
        output / "preparation_audit.json",
    ]
    if all(path.exists() for path in frozen_markers):
        assert read(output / "config.json") == config, "Frozen configuration changed"
        verify_frozen(output, databases=True)
        return snapshot
    assert not (output / "train/training_report.json").exists(), "Use a fresh output for frozen training"
    inherited = {}
    files = [*ROOT.glob("*.py"), config_path, Path(__file__),
             ROOT / "scripts/train_opsd.py", ROOT / "scripts/evaluate_opsd.py"]
    for folder in ("src", "tasks", "util"):
        files.extend((ROOT / folder).rglob("*.py"))
    files.extend((ROOT / "prompts").rglob("*.txt"))
    files.extend(ROOT / name for name in config.get("extra_snapshot_files", []))
    for path in sorted(set(files)):
        relative = path.relative_to(ROOT)
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        inherited[str(relative)] = sha(path)
    data_keys = ["dataset", "validation_dataset", "source_dataset", "validation_source_dataset"]
    if config.get("require_teacher_competence"):
        data_keys.extend(ADMISSION_ASSET_KEYS)
    data_keys.extend(key for key in ("student_vllm_service_script", "student_vllm_service_provenance") if config.get(key))
    for key in data_keys:
        target = snapshot / config[key]
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()
        shutil.copy2(ROOT / config[key], target)
    sources = {split: read(snapshot / config[key]) for split, key in
               (("train", "source_dataset"), ("validation", "validation_source_dataset"))}
    sources["test"] = [r for r in read(ROOT / config["evaluation_dataset"]) if r["task"] == "database"]
    canonical = [r for r in read(ROOT / "data/evaluation/dataset.json") if r["task"] == "database"]
    assert sources["test"] == canonical
    assert [len(sources[s]) for s in ("validation", "test")] == [50, 107]
    assert len(sources["train"]) > 0
    if not config.get("require_teacher_competence"):
        assert len(sources["train"]) == 500
    ids = {s: {r["task_id"] for r in data} for s, data in sources.items()}
    assert not (ids["train"] & ids["validation"] or ids["train"] & ids["test"] or ids["validation"] & ids["test"])
    write(snapshot / "data/evaluation/by_domain/database.json", sources["test"])
    spider = snapshot / "data/spider"
    if spider.exists() or spider.is_symlink():
        assert spider.is_symlink() and spider.resolve() == (ROOT / "data/spider").resolve()
    else:
        spider.symlink_to(ROOT / "data/spider", target_is_directory=True)
    dbs = {r["db_id"] for data in sources.values() for r in data}
    db_paths = [p for db in sorted(dbs) for p in (snapshot / "data/spider/databases" / db).iterdir()
                if p.is_file() and ".sqlite" in p.name]
    for split, key in (("train", "dataset"), ("validation", "validation_dataset")):
        bank = rows(snapshot / config[key])
        expected = {(r["task_id"], r["state"]) for r in bank}
        bank_sources = sources[split]
        if config.get("require_teacher_competence") and split == "validation":
            bank_sources = read(snapshot / config["validation_admitted_sources"])
        assert expected == {(r["task_id"], s) for r in bank_sources for s in ("base", "revision")}
        assert len(bank) == len(expected)
        if config.get("require_teacher_competence"):
            from src.opsd.admission_evidence import validate_admitted_bank
            manifest = read(snapshot / config["admission_manifest"])
            for path, expected_hash in manifest["input_hashes"].items():
                # Relocated evidence is selected by its original digest. It is
                # checked as bytes, never imported as the training runtime.
                relocated = config.get("admission_input_files", {}).get(expected_hash)
                evidence = ROOT / relocated if relocated else Path(path)
                assert sha(evidence) == expected_hash, f"Admission input changed: {path}"
            admission = validate_admitted_bank(bank, bank_sources,
                rows(snapshot / config[f"{split}_admission_ledger"]), manifest,
                model=config["model"], revision=config["model_revision"])
            report = read(snapshot / config[f"{split}_admission_report"])
            assert admission["sources"] == report["admitted_sources"] and report["fallback_count"] == 0
            write(output / f"{split}_teacher_admission_audit.json", admission)
    write(output / "config.json", config)
    write(output / "main_table_runtime_hashes.json", inherited)
    write(output / "snapshot_hashes.json", {str(p.relative_to(snapshot)): sha(p)
                                             for p in sorted(snapshot.rglob("*")) if p.is_file()})
    write(output / "database_hashes.json", {str(p.relative_to(snapshot)): sha(p) for p in db_paths})
    db_sets = {s: {r["db_id"] for r in data} for s, data in sources.items()}
    write(output / "preparation_audit.json", {
        "sources": {s: len(data) for s, data in sources.items()}, "effective_sources_per_update": 4,
        "paths_per_update": 4 * len(config["condition_weights"]), "planned_updates": planned_updates(config, snapshot), "test_paths_per_model": 428,
        "padded_source_visits_per_epoch": 4 * math.ceil(len(sources["train"]) / 4) - len(sources["train"]),
        "main_table_user_prompt_sha256": sha(snapshot / "prompts/user_agent.txt"),
        "main_table_evaluator_sha256": sha(snapshot / "src/evaluation/run.py"),
        "train_validation_shared_databases": sorted(db_sets["train"] & db_sets["validation"]),
        "test_shared_databases": sorted(db_sets["test"] & (db_sets["train"] | db_sets["validation"])),
        "data_note": ("Reviewed multi-turn pairs admitted only after real Teacher success in both states; full validation and clean subset reported separately."
                      if config.get("require_teacher_competence") else
                      "Original OPSD 500-source bank preserved, not v3 single-turn SFT data; prior semantic issues remain."),
    })
    state(output, "prepared", "ready")
    return snapshot


def stage_config(config, output, *, smoke=False):
    current = dict(config, output=str(output / ("smoke" if smoke else "train")))
    if smoke:
        current.update(validation_task_limit=1, max_updates=int(config.get("smoke_max_updates", 1)))
    return current


def train(config, output, snapshot, *, smoke):
    current = stage_config(config, output, smoke=smoke)
    stage = Path(current["output"])
    path = stage / "config.json"
    if path.exists():
        assert read(path) == current, "Stage configuration changed"
    write(path, current)
    if current.get("init_adapter"):
        checkpoint = Path(current["init_adapter"])
        expected = read(checkpoint.parent / "checkpoint_hashes.json")
        assert all(sha(checkpoint / name) == value for name, value in expected.items())
        initial_record = stage / "initial_checkpoint_hashes.json"
        if initial_record.exists():
            assert read(initial_record) == expected, "Initial checkpoint changed"
        write(initial_record, expected)
    report = stage / "training_report.json"
    if report.exists():
        assert read(report).get("completed"), "Training is incomplete; this entrypoint does not resume automatically"
    else:
        verify_frozen(output)
        state(output, "smoke" if smoke else "train")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=config["train_gpus"], PYTHONPATH=str(snapshot),
                   PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false",
                   PYTORCH_ALLOC_CONF="expandable_segments:True", NCCL_IB_DISABLE="1")
        run([config["training_python"], "-m", "torch.distributed.run", "--standalone",
             f'--nproc-per-node={config["expected_world_size"]}', str(snapshot / "scripts/train_opsd.py"),
             "--config", str(path)], cwd=snapshot, log=stage / "train.log", env=env)
    data = read(report)
    assert data["completed"] and len(data["history"]) == data["updates"] == (int(config.get("smoke_max_updates", 1)) if smoke else planned_updates(config, snapshot))
    expected_objective = "student_prefix_js+cn_consistency" if config["lambda_invariance"] else "student_prefix_js"
    assert data["objective"] == expected_objective
    assert data["paths_per_update"] == 4 * len(config["condition_weights"])
    assert all(math.isfinite(h["loss"]) and math.isfinite(h["grad_norm"]) for h in data["history"])
    write(stage / "checkpoint_hashes.json", {p.name: sha(p) for p in (stage / "final").iterdir() if p.is_file()})




def api(url, resource, payload=None):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(url + resource, data=None if payload is None else json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    with opener.open(request, timeout=60) as response:
        body = response.read()
        return json.loads(body) if body else {"healthy": True}


def check_execution(config, output):
    assert socket.gethostname().split(".")[0] == config["execution_host"]
    routes = api(config["user_base_url"], "/v1/models")
    user = next(r for r in routes["data"] if r["id"] == config["user_model"])
    assert user["max_model_len"] == 32768
    response = api(config["user_base_url"], "/v1/chat/completions", {
        "model": config["user_model"], "messages": [{"role": "user", "content": "Reply ready."}],
        "temperature": 0, "top_p": 1, "max_tokens": 16, "seed": 0,
        "chat_template_kwargs": {"enable_thinking": False}})
    write(output / "user_probe.json", {"routes": routes, "response": response})
    if config.get("student_generation_backend") == "vllm":
        student_routes = api(config["student_vllm_base_url"], "/v1/models")
        assert any(row["id"] == config["model"] and row["max_model_len"] == 32768 for row in student_routes["data"])
        write(output / "student_service_probe.json", student_routes)
    for gpu in config["train_gpus"].split(","):
        free = int(subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-gpu=memory.free",
                                           "--format=csv,noheader,nounits"], text=True))
        required = int(config.get("minimum_train_free_mib", 76000))
        assert free >= required, f"GPU {gpu} has only {free} MiB free (requires {required})"


def evaluate(config, output, snapshot):
    spec = importlib.util.spec_from_file_location("intent_adapter_evaluation", ROOT / "scripts/evaluate_opsd.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = ROOT
    eval_config = {
        "run_root": str(output / "evaluation"), "dataset": config["evaluation_dataset"],
        "domain": "database", "expected_sources": 107, "evaluate_base": True,
        "include_main_table_base": bool(config.get("include_main_table_base", True)),
        "use_active_runtime": bool(config.get("use_active_runtime", False)),
        "adapter": str(output / "train/final"), "adapter_identity": "database-main-table-trained",
        "base_model": config["model"], "model_revision": config["model_revision"],
        "adapter_model": config["evaluation_model"], "user_model": config["user_model"],
        "user_revision": config["user_revision"],
        "user_simulator_prompt": config["user_simulator_prompt"],
        "conditions": CONDITIONS, "workers_per_condition": 16,
        "assistant_gpu": config["evaluation_gpu"], "user_gpu": config["user_gpu"],
        "assistant_port": config["evaluation_port"], "user_port": config["user_port"],
        "evaluation_python": config["evaluation_python"],
        "serving_python": config["serving_python"],
        "serving": config.get("serving", {}),
        "serving_invariant": bool(config.get("serving_invariant", False)),
        "assistant_max_num_seqs": int(config.get("evaluation_max_num_seqs", 64)),
        "assistant_max_num_batched_tokens": int(config.get("evaluation_max_num_batched_tokens", 65536)),
        "assistant_language_model_only": bool(config.get("assistant_language_model_only", False)),
        "huggingface_home": config["huggingface_home"],
        "huggingface_hub_cache": config["huggingface_hub_cache"],
        "huggingface_offline": bool(config.get("huggingface_offline", True)),
    }
    reuse_student_service = bool(config.get("evaluation_reuse_student_vllm"))
    if reuse_student_service:
        eval_config.update(assistant_port=config["student_vllm_port"], assistant_gpu=config["student_vllm_gpu"],
                           assistant_service_host=config["student_vllm_host"], reuse_student_service=True)
    path = output / "evaluation_config.json"
    write(path, eval_config)
    folder, reference, evaluator, dataset, sources = module.freeze(eval_config, path)
    if reuse_student_service:
        url = config["student_vllm_base_url"]
        models = api(url, "/v1/models")["data"]
        existing = next((row for row in models if row["id"] == config["evaluation_model"]), None)
        adapter_path = str((output / "train/final").resolve())
        if existing is None:
            # The vLLM management endpoint returns a plain-text success body.
            import httpx
            with httpx.Client(base_url=url, timeout=120, trust_env=False) as client:
                response = client.post("/v1/load_lora_adapter", json={"lora_name": config["evaluation_model"], "lora_path": adapter_path})
                response.raise_for_status()
        else:
            assert Path(existing["root"]).resolve() == Path(adapter_path)
        shutil.copy2(snapshot / config["student_vllm_service_script"], folder / "serve_assistant.sh")
        shutil.copy2(snapshot / config["student_vllm_service_provenance"], folder / "assistant_service_provenance.json")
        module.probe(eval_config, folder)
        write(output / "evaluation_checkpoint_hashes.json", read(output / "train/checkpoint_hashes.json"))
        for phase in ("smoke", "formal"):
            state(output, "evaluate_" + phase)
            module.evaluate(eval_config, phase, folder, reference, evaluator, dataset, sources)
            module.freeze(eval_config, path)
        write(output / "service_health.json", {"health": api(url, "/health"), "models": api(url, "/v1/models")})
        return
    module.make_services(eval_config, folder)
    script = folder / "serve_assistant.sh"
    service = config["evaluation_session"]
    exists = subprocess.run(["tmux", "has-session", "-t", service], capture_output=True).returncode == 0
    url = f'http://127.0.0.1:{config["evaluation_port"]}'
    created_service = False
    if not exists:
        with socket.socket() as sock:
            assert sock.connect_ex(("127.0.0.1", config["evaluation_port"])) != 0, "Evaluation port occupied"
        command = f'exec bash {shlex.quote(str(folder / "serve_assistant.sh"))} > {shlex.quote(str(folder / "service.log"))} 2>&1'
        subprocess.run(["tmux", "new-session", "-d", "-s", service, command], check=True)
        created_service = True
    try:
        for _ in range(300):
            try:
                api(url, "/health")
                break
            except OSError:
                assert subprocess.run(["tmux", "has-session", "-t", service], capture_output=True).returncode == 0
                time.sleep(2)
        else:
            raise RuntimeError(f"Evaluation service {service} did not become healthy")
        module.probe(eval_config, folder)
        write(output / "evaluation_checkpoint_hashes.json", read(output / "train/checkpoint_hashes.json"))
        for phase in ("smoke", "formal"):
            state(output, "evaluate_" + phase)
            module.evaluate(eval_config, phase, folder, reference, evaluator, dataset, sources)
            module.freeze(eval_config, path)
        write(output / "service_health.json", {"health": api(url, "/health"), "models": api(url, "/v1/models")})
    finally:
        if created_service and config.get("stop_evaluation_service_on_completion"):
            subprocess.run(["tmux", "kill-session", "-t", service], check=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="database.json from intent_opsd.py render")
    parser.add_argument("--phase", choices=("prepare", "all", "evaluate"), default="all")
    args = parser.parse_args()
    path = (ROOT / args.config).resolve()
    config = read(path)
    output = ROOT / config["output"]
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".pipeline.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        snapshot = prepare(config, path, output)
        if args.phase == "prepare":
            return
        try:
            if args.phase == "all":
                check_execution(config, output)
                train(config, output, snapshot, smoke=True)
                train(config, output, snapshot, smoke=False)
            assert read(output / "train/training_report.json")["completed"]
            evaluate(config, output, snapshot)
            verify_frozen(output, databases=True)
            state(output, "complete", "completed")
        except Exception as error:
            old = read(output / "status.json") if (output / "status.json").exists() else {}
            state(output, old.get("phase", args.phase), "failed", error=repr(error))
            raise


if __name__ == "__main__":
    main()
