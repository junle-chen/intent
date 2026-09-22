from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.core import DOMAIN_MAX_TOKENS
from util.io import read_jsonl, write_json


ADOPTION_STATUSES = ("current", "stale", "mixed", "missing")


def _task_score(values: list[dict[str, Any]]) -> dict[str, Any]:
    runtime_errors = sum(item.get("failure_type") == "runtime_error" for item in values)

    successes = sum(bool(item.get("verifier", {}).get("correct")) for item in values)
    return {
        "metric": "accuracy",
        "value": successes / len(values) if values else None,
        "scored_n": len(values),
        "successes": successes,
        "runtime_errors": runtime_errors,
    }


def _state_adoption(values: list[dict[str, Any]]) -> dict[str, Any]:
    counts: Counter[str] = Counter(
        str((item.get("adoption") or {}).get("target_status", "unmeasurable"))
        for item in values
    )
    measurable = sum(counts[status] for status in ADOPTION_STATUSES)
    total = len(values)
    return {
        "current": counts["current"],
        "stale": counts["stale"],
        "mixed": counts["mixed"],
        "missing": counts["missing"],
        "unmeasurable": total - measurable,
        "coverage": measurable / total if total else None,
        # Missing and mixed answers remain failures.  Excluding them would make
        # a model look better simply by omitting the disputed state.
        "current_rate": counts["current"] / measurable if measurable else None,
        # Preserve the existing error-rate fields for result consumers.
        "slot_error_rate": (
            (measurable - counts["current"]) / measurable if measurable else None
        ),
        # Reported apart because deletions conflate "did not do the task" with
        # "used the superseded value", and only the latter speaks to state
        # tracking.  Splitting SER by error type is standard practice.
        "substitution_rate": (counts["stale"] / measurable if measurable else None),
    }


def _used_runtime_fallback(row: dict[str, Any]) -> bool:
    return any(
        isinstance(turn.get("user_call"), dict)
        and bool(turn["user_call"].get("fallback_reason"))
        for turn in row.get("turns", [])
        if isinstance(turn, dict)
    )


def _assistant_was_truncated(row: dict[str, Any], *, final_only: bool) -> bool:
    return any(
        isinstance(turn.get("assistant_call"), dict)
        and turn["assistant_call"].get("finish_reason") == "length"
        and (not final_only or bool(turn["assistant_call"].get("final_answer_turn")))
        for turn in row.get("turns", [])
        if isinstance(turn, dict)
    )


def _context_was_truncated(
    row: dict[str, Any], *, role: str, final_only: bool = False
) -> bool:
    call_name = f"{role}_call"
    return any(
        isinstance(turn.get(call_name), dict)
        and bool(turn[call_name].get("context_history_truncated"))
        and (not final_only or bool(turn[call_name].get("final_answer_turn")))
        for turn in row.get("turns", [])
        if isinstance(turn, dict)
    )


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cells: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if str(row["task"]) not in DOMAIN_MAX_TOKENS:
            raise ValueError(f"unsupported evaluation task: {row['task']}")
        cells[(str(row["task"]), str(row["condition"]), int(row.get("k", 0)))].append(
            row
        )

    task_scores = []
    state_adoption = []
    for (task, condition, k), values in sorted(cells.items()):
        key = {"task": task, "condition": condition, "k": k, "n": len(values)}
        task_scores.append({**key, **_task_score(values)})
        state_adoption.append({**key, **_state_adoption(values)})

    fallback_trajectories = sum(_used_runtime_fallback(row) for row in rows)
    runtime_errors = sum(row.get("failure_type") == "runtime_error" for row in rows)
    completed = sum(bool(row.get("completed")) for row in rows)
    truncated_trajectories = sum(
        _assistant_was_truncated(row, final_only=False) for row in rows
    )
    final_truncated_trajectories = sum(
        _assistant_was_truncated(row, final_only=True) for row in rows
    )
    user_context_truncated = sum(
        _context_was_truncated(row, role="user") for row in rows
    )
    assistant_context_truncated = sum(
        _context_was_truncated(row, role="assistant") for row in rows
    )
    final_context_truncated = sum(
        _context_was_truncated(row, role="assistant", final_only=True) for row in rows
    )
    return {
        "rows": len(rows),
        "task_scores": task_scores,
        "state_adoption": state_adoption,
        "diagnostics": {
            "completed": completed,
            "runtime_errors": runtime_errors,
            "fallback_trajectories": fallback_trajectories,
            "fallback_rate": (fallback_trajectories / len(rows) if rows else None),
            "truncation": {
                "any_turn": truncated_trajectories,
                "final_answer": final_truncated_trajectories,
                "user_context": user_context_truncated,
                "assistant_context": assistant_context_truncated,
                "final_answer_context": final_context_truncated,
            },
            "termination_reasons": dict(
                Counter(str(row.get("termination_reason")) for row in rows)
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("--output")
    args = parser.parse_args()
    rows = read_jsonl(args.input)
    report = summarize(rows)
    manifest_path = Path(args.input).with_suffix(".manifest.json")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        keys = [
            (
                str(row.get("task_id")),
                str(row.get("panel") or "k1"),
                str(row.get("condition")),
                int(row.get("k", 0)),
            )
            for row in rows
        ]
        report["coverage"] = {
            "expected": int(manifest["expected_jobs"]),
            "observed": len(rows),
            "unique": len(set(keys)),
            "complete": (
                len(rows) == int(manifest["expected_jobs"])
                and len(set(keys)) == len(rows)
            ),
        }
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
