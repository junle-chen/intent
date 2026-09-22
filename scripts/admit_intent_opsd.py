#!/usr/bin/env python3
"""Build Intent-OPSD Teacher admission banks for Actions, Math, and Code."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.chat import ChatClient
from src.core import score_response, system_prompt
from src.opsd.objective import state_teacher_messages
from src.opsd.task_views import render_effective_task
from tasks.actions.task_actions import TaskActions
from tasks.code.task_code import TaskCode
from util.io import read_json, read_jsonl, stable_seed, write_json, write_jsonl


PROTOCOL = "model-specific-teacher-generation-v1"
DOMAINS = ("actions", "math", "code")
STATES = ("base", "revision")


def expected_answer(source: dict[str, Any], state: str) -> Any:
    return source["answer"] if state == "base" else source["conditions"][0]["answer"]


def code_teacher_view(source: dict[str, Any], state: str) -> str:
    view = TaskCode().populate_fully_specific_prompt(source).rstrip()
    if state == "base":
        return view
    transform = source["conditions"][0]["answer"].get("revision_transform") or {}
    if transform.get("type") != "rename_entry_point":
        raise ValueError(f"{source['task_id']}: expected an entry-point rename")
    old_name = str(transform["old_name"])
    new_name = str(transform["new_name"])
    scope = str(source["metadata"]["func_scope"])
    if scope == "solution_method":
        instruction = (
            f"Accepted requirement change: implement `Solution.{new_name}` "
            f"instead of `Solution.{old_name}`."
        )
    elif scope == "module_function":
        instruction = (
            f"Accepted requirement change: implement `{new_name}` instead of "
            f"`{old_name}` as the top-level function."
        )
    else:
        raise ValueError(f"{source['task_id']}: unknown callable scope {scope!r}")
    return view + "\n\n" + instruction


def actions_teacher_view(source: dict[str, Any], state: str) -> str:
    task = TaskActions()
    question = str(source["fully_specified_question"][0][0]["content"])
    if state == "revision":
        revision = source["conditions"][0].get("revision")
        if not isinstance(revision, list) or not revision:
            raise ValueError(f"{source['task_id']}: missing revision proposal")
        proposal = str(revision[0].get("shard", "")).strip()
        if not proposal:
            raise ValueError(f"{source['task_id']}: empty revision proposal")
        question += "\n\nAccepted requirement change: " + proposal
    return task.fully_specified_prompt.replace("[[QUESTION]]", question).replace(
        "[[FUNCTIONS]]", str(source["function"])
    )


def teacher_view(source: dict[str, Any], state: str) -> str:
    domain = str(source["task"])
    if domain == "actions":
        return actions_teacher_view(source, state)
    if domain == "math":
        return render_effective_task(source, state)
    if domain == "code":
        return code_teacher_view(source, state)
    raise ValueError(f"unsupported admission domain: {domain}")


def teacher_row(source: dict[str, Any], state: str) -> dict[str, Any]:
    return {
        "task_id": str(source["task_id"]),
        "task": str(source["task"]),
        "state": state,
        "teacher_system": system_prompt(source),
        "teacher_view": teacher_view(source, state),
    }


def generate_state_row(
    source: dict[str, Any],
    state: str,
    *,
    client: ChatClient,
    model_revision: str,
    seed: int,
    max_tokens: int,
    samples: int,
    attempts: int,
) -> dict[str, Any] | None:
    row = teacher_row(source, state)
    retained: str | None = None
    generated = 0
    finish_reasons: Counter[str] = Counter()
    for attempt in range(attempts):
        candidates, usage = client.generate_many(
            state_teacher_messages(row),
            max_tokens=max_tokens,
            samples=samples,
            temperature=0.7,
            top_p=0.9,
            seed=stable_seed(seed, row["task_id"], state, attempt),
        )
        generated += len(candidates)
        finish_reasons.update(str(reason) for reason in usage["finish_reasons"])
        correct = [
            candidate.strip()
            for candidate, reason in zip(candidates, usage["finish_reasons"])
            if reason == "stop"
            and candidate.strip()
            and score_response(
                source, expected_answer(source, state), candidate.strip()
            )["correct"]
        ]
        if correct:
            retained = min(correct, key=len)
            break
    if retained is None:
        return None
    row.update(
        verified_continuation=retained,
        teacher_provenance={
            "protocol": PROTOCOL,
            "model": client.model,
            "model_revision": model_revision,
            "answer_visible": False,
            "target_source": "teacher_generation",
            "generated_candidates": generated,
            "finish_reasons": dict(sorted(finish_reasons.items())),
        },
    )
    return row


def generate_source_rows(
    source: dict[str, Any],
    *,
    client: ChatClient,
    model_revision: str,
    seed: int,
    max_tokens: int,
    samples: int,
    attempts: int,
) -> tuple[list[dict[str, Any]], str | None]:
    rows = []
    for state in STATES:
        row = generate_state_row(
            source,
            state,
            client=client,
            model_revision=model_revision,
            seed=seed,
            max_tokens=max_tokens,
            samples=samples,
            attempts=attempts,
        )
        if row is None:
            return [], f"no verifier-correct Teacher generation for {state}"
        rows.append(row)
    return rows, None


def audit(
    dataset_path: str | Path,
    targets_path: str | Path,
    *,
    domain: str,
    model: str,
    model_revision: str,
) -> dict[str, Any]:
    dataset_path = Path(dataset_path)
    targets_path = Path(targets_path)
    sources = {str(row["task_id"]): row for row in read_json(dataset_path)}
    targets = read_jsonl(targets_path)
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    failures = []
    for row in targets:
        task_id = str(row.get("task_id"))
        state = str(row.get("state"))
        by_id[task_id].append(row)
        source = sources.get(task_id)
        if source is None:
            failures.append(f"{task_id}: target has no source")
            continue
        if row.get("task") != domain or state not in STATES:
            failures.append(f"{task_id}: invalid task/state")
            continue
        continuation = str(row.get("verified_continuation", ""))
        if not score_response(source, expected_answer(source, state), continuation)[
            "correct"
        ]:
            failures.append(f"{task_id}/{state}: verifier rejected continuation")
        if row.get("teacher_system") != system_prompt(source):
            failures.append(f"{task_id}/{state}: teacher system differs")
        if row.get("teacher_view") != teacher_view(source, state):
            failures.append(f"{task_id}/{state}: teacher view differs")
        provenance = row.get("teacher_provenance", {})
        expected = {
            "protocol": PROTOCOL,
            "model": model,
            "model_revision": model_revision,
            "answer_visible": False,
            "target_source": "teacher_generation",
        }
        if any(provenance.get(key) != value for key, value in expected.items()):
            failures.append(f"{task_id}/{state}: invalid Teacher provenance")
        if int(provenance.get("generated_candidates", 0)) < 1:
            failures.append(f"{task_id}/{state}: no generated candidates recorded")
        finish_reasons = provenance.get("finish_reasons", {})
        if int(finish_reasons.get("stop", 0)) < 1:
            failures.append(f"{task_id}/{state}: no normal stop generation recorded")
    for task_id, rows in by_id.items():
        if Counter(str(row.get("state")) for row in rows) != Counter(STATES):
            failures.append(f"{task_id}: incomplete or duplicate state pair")
    complete_pairs = sum(
        Counter(str(row.get("state")) for row in rows) == Counter(STATES)
        for rows in by_id.values()
    )
    return {
        "protocol": "model-specific-teacher-generation-audit-v1",
        "passed": not failures and bool(targets),
        "dataset": str(dataset_path),
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "targets": str(targets_path),
        "targets_sha256": hashlib.sha256(targets_path.read_bytes()).hexdigest(),
        "source_records": len(sources),
        "target_records": len(targets),
        "normal_stop_records": sum(
            int(row.get("teacher_provenance", {}).get("finish_reasons", {}).get("stop", 0))
            >= 1
            for row in targets
        ),
        "complete_pairs": complete_pairs,
        "filtered_source_records": len(sources) - complete_pairs,
        "domain": domain,
        "model": model,
        "model_revision": model_revision,
        "failures": failures,
    }


def reusable(
    rows: list[dict[str, Any]], *, model: str, model_revision: str
) -> bool:
    return (
        len(rows) == 2
        and {str(row.get("state")) for row in rows} == set(STATES)
        and all(
            row.get("teacher_provenance", {}).get("protocol") == PROTOCOL
            and row.get("teacher_provenance", {}).get("model") == model
            and row.get("teacher_provenance", {}).get("model_revision")
            == model_revision
            and int(
                row.get("teacher_provenance", {})
                .get("finish_reasons", {})
                .get("stop", 0)
            )
            >= 1
            for row in rows
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=DOMAINS, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--audit-output", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--attempts", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    sources = read_json(dataset_path)
    if args.limit is not None:
        sources = sources[: args.limit]
    if not sources or any(str(source.get("task")) != args.domain for source in sources):
        raise ValueError("dataset is empty or contains the wrong domain")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    source_ids = {str(source["task_id"]) for source in sources}
    previous_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if output.exists():
        for row in read_jsonl(output):
            previous_by_id[str(row["task_id"])].append(row)
    completed = {
        (task_id, str(row["state"])): row
        for task_id, rows in previous_by_id.items()
        if task_id in source_ids
        and reusable(rows, model=args.model, model_revision=args.model_revision)
        for row in rows
    }
    write_jsonl(output, [completed[key] for key in sorted(completed)])
    complete_ids = {task_id for task_id, _state in completed}
    client = ChatClient(
        base_url=args.base_url,
        model=args.model,
        timeout=1800,
        max_retries=3,
        trust_env=False,
    )
    requests = [
        source for source in sources if str(source["task_id"]) not in complete_ids
    ]

    def generate(source: dict[str, Any]) -> tuple[str, list[dict[str, Any]], str | None]:
        rows, error = generate_source_rows(
            source,
            client=client,
            model_revision=args.model_revision,
            seed=args.seed,
            max_tokens=args.max_tokens,
            samples=args.samples,
            attempts=args.attempts,
        )
        return str(source["task_id"]), rows, error

    skipped = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for task_id, generated, error in executor.map(generate, requests):
            if error:
                skipped.append({"task_id": task_id, "reason": error})
            else:
                for row in generated:
                    completed[(task_id, str(row["state"]))] = row
                write_jsonl(output, [completed[key] for key in sorted(completed)])
            print(
                json.dumps(
                    {
                        "admitted_sources": len(completed) // 2,
                        "processed_sources": len(completed) // 2 + len(skipped),
                        "expected_sources": len(sources),
                        "task_id": task_id,
                        "admitted": error is None,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    report = {
        "protocol": PROTOCOL,
        "dataset": str(dataset_path),
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "domain": args.domain,
        "model": args.model,
        "model_revision": args.model_revision,
        "source_records": len(sources),
        "retained_source_records": len(completed) // 2,
        "target_records": len(completed),
        "sampling": {
            "temperature": 0.7,
            "top_p": 0.9,
            "max_tokens": args.max_tokens,
            "samples": args.samples,
            "attempts": args.attempts,
            "seed": args.seed,
        },
        "skipped": skipped,
    }
    write_json(output.with_suffix(".report.json"), report)
    audit_report = audit(
        dataset_path,
        output,
        domain=args.domain,
        model=args.model,
        model_revision=args.model_revision,
    )
    write_json(args.audit_output, audit_report)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    print(json.dumps(audit_report, ensure_ascii=False), flush=True)
    if not audit_report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
