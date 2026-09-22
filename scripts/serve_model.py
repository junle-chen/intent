"""Serve the User Simulator, admission Teacher or LoRA-enabled Student."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DEFAULT_SPEC, load_spec, serving_settings
from scripts.intent_opsd import MODEL_ALIASES, parse_gpus, resolve


def service_command(args, spec):
    settings = serving_settings(spec, args.role)
    if args.role == "user":
        model = spec["user"]
    else:
        if not args.model:
            raise ValueError("--model is required for a Teacher or Student")
        model = spec["models"][MODEL_ALIASES.get(args.model, args.model)]
    max_length = settings.get("max_model_len", 32768)
    memory = (args.gpu_memory_utilization if args.gpu_memory_utilization is not None
              else settings.get("gpu_memory_utilization", .9))
    if args.role == "student":
        if not args.domain:
            raise ValueError("--domain is required for a Student")
        _, domain = resolve(spec, args.model, args.domain)
        max_length = domain["max_length"]
    command = [
        args.python or spec["runtimes"]["serving_python"],
        "-m", "vllm.entrypoints.openai.api_server",
        "--model", model["model"], "--revision", model["revision"],
        "--tokenizer-revision", model["revision"], "--served-model-name", model["model"],
        "--host", "127.0.0.1", "--port", str(args.port),
        "--tensor-parallel-size", str(len(parse_gpus(args.gpus))),
        "--max-model-len", str(max_length), "--gpu-memory-utilization", str(memory),
        "--seed", "0", "--generation-config", "vllm",
        "--default-chat-template-kwargs", '{"enable_thinking":false}',
        "--disable-uvicorn-access-log",
    ]
    if args.role == "user" or model.get("assistant_language_model_only"):
        command.append("--language-model-only")
    if args.role == "student":
        command += ["--enable-lora", "--max-lora-rank", str(spec["training"]["lora_r"]),
                    "--max-num-seqs", str(domain.get("student_vllm_max_num_seqs", settings.get("max_num_seqs", 128))),
                    "--max-num-batched-tokens", str(settings.get("max_num_batched_tokens", 65536)),
                    "--enable-prefix-caching", "--enable-chunked-prefill"]
    return model, command


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", default=str(DEFAULT_SPEC))
    parser.add_argument("--role", choices=("user", "teacher", "student"), required=True)
    parser.add_argument("--domain", choices=("math", "code", "database", "actions"))
    parser.add_argument("--model", help="model key from the shared config; required for teacher")
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--output-root", help="optional directory for service provenance (needed for Database Teacher admission)")
    parser.add_argument("--python")
    parser.add_argument("--gpu-memory-utilization", type=float, help="override the configured serving memory fraction")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    spec = load_spec(args.spec)
    model, command = service_command(args, spec)
    if args.dry_run:
        print(json.dumps({"command": command}, indent=2))
        return
    runtime = spec["runtimes"]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": args.gpus,
           "HF_HOME": runtime["huggingface_home"], "HF_HUB_CACHE": runtime["huggingface_hub_cache"],
           "HF_HUB_OFFLINE": "1" if runtime.get("huggingface_offline") else "0"}
    if args.role == "student":
        env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
    output = ROOT / args.output_root if args.output_root else None
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(command, cwd=ROOT, env=env)
    try:
        if output is not None:
            stat = (Path("/proc") / str(process.pid) / "stat").read_text()
            provenance = {"model": model["model"], "revision": model["revision"],
                "tokenizer_revision": model["revision"], "port": args.port, "pid": process.pid,
                "process_start_ticks": stat.rsplit(")", 1)[1].split()[19], "command": command}
            (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        raise SystemExit(process.wait())
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait()


if __name__ == "__main__":
    main()
