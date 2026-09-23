"""Run the paper's single-turn, multi-turn, and depth evaluation panels."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DEFAULT_SPEC, load_spec
from scripts.intent_opsd import write_once


def build_commands(args: argparse.Namespace, spec: dict) -> list[list[str]]:
    evaluation = spec["evaluation"]
    python = args.python or spec["runtimes"]["evaluation_python"]
    output = ROOT / args.output_root
    domains = ["--domains", *args.domains] if args.domains else []
    api_mode = getattr(args, "api_mode", None)
    user_api_mode = getattr(args, "user_api_mode", None)
    if args.mode == "single":
        return [[
            python, "-m", "src.evaluation.single_turn", "--base-url", args.base_url,
            "--model", args.model, "--dataset", dataset, "--output", str(output / f"{name}.jsonl"),
            "--workers", str(args.workers), "--max-tokens", str(evaluation["single_max_tokens"]),
            *domains, *(["--api-mode", api_mode] if api_mode else []),
        ] for name, dataset in evaluation["single_inputs"].items()]

    def multi(name, conditions, *, panel=None, cohort=False):
        command = [
            python, "-m", "src.evaluation.run", "--dataset", evaluation["dataset"],
            "--assistant-base-url", args.base_url, "--assistant-model", args.model,
            "--user-base-url", args.user_base_url,
            "--user-model", args.user_model or spec["user"]["model"],
            "--conditions", *conditions, "--source-turn-policy", evaluation["source_turn_policy"],
            "--trajectory-policy", ("neutral_suffix_post_natural" if panel == "neutral_suffix"
                                    else evaluation["trajectory_policy"]),
            "--generation-cache-scope", evaluation["generation_cache_scope"],
            "--rollout-seed", str(evaluation["rollout_seed"]),
            "--user-temperature", str(evaluation["user_temperature"]),
            "--assistant-temperature", str(evaluation["assistant_temperature"]),
            "--assistant-top-p", str(evaluation["assistant_top_p"]),
            "--assistant-max-tokens", str(evaluation["assistant_max_tokens"]),
            "--workers", str(args.workers), "--output", str(output / name / "full.jsonl"),
            "--log-root", str(output / name / "logs"),
            "--result-root", str(output / name / "summary"), "--keep-checkpoint", *domains,
        ]
        if api_mode:
            command += ["--assistant-api-mode", api_mode]
        if user_api_mode:
            command += ["--user-api-mode", user_api_mode]
        if cohort:
            command += ["--task-id-file", evaluation["accumulation_task_ids"]]
        if panel:
            command += ["--high-k-data", evaluation["high_k_data"], "--panel", panel,
                        "--ks", "1", "2", "3", "4"]
        if args.limit is not None:
            command += ["--limit", str(args.limit)]
        return command

    if args.mode == "multi":
        return [multi("multi", evaluation["conditions"])]
    if args.mode == "accumulation":
        return [multi("k0", ["clean"], cohort=True),
                multi("k1-4", ["neutral", "discussed"], panel="version", cohort=True)]
    return [multi("k0", ["discussed", "revision"]),
            multi("k1-4", ["discussed", "revision"], panel="neutral_suffix")]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", default=str(DEFAULT_SPEC))
    parser.add_argument("--mode", choices=("single", "multi", "accumulation", "persistence"), required=True)
    parser.add_argument("--model", required=True, help="Assistant model name served at --base-url")
    parser.add_argument("--api-mode", choices=("vllm", "openai", "openai_reasoning"),
                        help="request format for the evaluated model (default: local vLLM)")
    parser.add_argument("--base-url", default=os.environ.get("INTENT_BASE_URL") or None,
                        help="service root without /v1 (default: INTENT_BASE_URL)")
    parser.add_argument("--user-base-url", default=os.environ.get("INTENT_USER_BASE_URL") or "http://127.0.0.1:8040")
    parser.add_argument("--user-model")
    parser.add_argument("--user-api-mode", choices=("vllm", "openai", "openai_reasoning"),
                        help="request format for the User Simulator (default: local vLLM)")
    parser.add_argument("--domains", nargs="+", choices=("actions", "code", "database", "math"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="multi-turn smoke-test source count")
    parser.add_argument("--output-root", required=True, help="use a separate runs/ directory per model and panel")
    parser.add_argument("--python")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.base_url:
        parser.error("set INTENT_BASE_URL in .env or pass --base-url")
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    if args.mode == "single" and args.limit is not None:
        parser.error("single-turn evaluation does not support --limit")
    spec = load_spec(args.spec)
    commands = build_commands(args, spec)
    spec_path = ROOT / args.spec
    manifest = {"mode": args.mode, "commands": commands,
                "spec_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest()}
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return
    write_once(ROOT / args.output_root / "commands.json", manifest)
    for command in commands:
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
