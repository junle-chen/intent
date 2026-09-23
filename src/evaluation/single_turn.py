"""Evaluate matched single-turn task-state views."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.chat import ChatClient
from src.core import DOMAINS, score_response
from src.code_transforms import (
    ENTRY_POINT_REVISION_TRANSFORM_TYPE,
    WRAPPER_REVISION_TRANSFORM_TYPE,
)
from util.io import read_json, write_json, write_jsonl
from tasks import get_task


def messages(row):
    task = get_task(row["task"])
    prompt = row.get("single_turn_prompt") or task.populate_fully_specific_prompt(row)
    return [
        {"role": "system", "content": task.generate_system_prompt(row)},
        {"role": "user", "content": prompt},
    ]


def hydrate_control_rows(control_rows, original_rows, *, expected_state):
    """Resolve controls to matched canonical/Base answers and strict interfaces."""

    if expected_state not in {"base", "revision"}:
        raise ValueError(f"unsupported control expected_state: {expected_state}")

    original_by_id = {row["task_id"]: row for row in original_rows}
    if len(original_by_id) != len(original_rows):
        raise ValueError("duplicate task_id in canonical source rows")

    hydrated = []
    for control in control_rows:
        task_id = control["task_id"]
        if task_id not in original_by_id:
            raise ValueError(f"control row has unknown task_id: {task_id}")
        source = original_by_id[task_id]
        if control.get("task") != source.get("task"):
            raise ValueError(f"control task mismatch for {task_id}")
        conditions = source.get("conditions")
        if not isinstance(conditions, list) or len(conditions) != 1:
            raise ValueError(f"canonical source must have one event: {task_id}")
        event = conditions[0]
        if "answer" not in event:
            raise ValueError(f"canonical event has no revised answer: {task_id}")
        revised_answer = event["answer"]

        answer = revised_answer if expected_state == "revision" else source["answer"]
        alternative_answer = (
            source["answer"] if expected_state == "revision" else revised_answer
        )
        materialized = {**source, **control, "answer": answer}
        materialized["single_turn_expected_state"] = expected_state
        materialized["single_turn_alternative_answer"] = alternative_answer

        # Entry-point revisions require a strict interface because the legacy
        # evaluator otherwise convenience-renames an ignored withdrawal into a
        # pass. Output-contract revisions leave the entry point unchanged and
        # are separated by their transformed expected outputs instead.
        if source.get("task") == "code":
            transform = (
                revised_answer.get("revision_transform")
                if isinstance(revised_answer, dict)
                else None
            )
            if not isinstance(transform, dict):
                raise ValueError(
                    f"Code canonical event has no revision transform: {task_id}"
                )
            transform_type = transform.get("type")
            if transform_type == ENTRY_POINT_REVISION_TRANSFORM_TYPE:
                old_name = str(transform.get("old_name", ""))
                new_name = str(transform.get("new_name", ""))
                metadata = dict(materialized.get("metadata") or {})
                if metadata.get("func_name") != old_name or not new_name:
                    raise ValueError(
                        f"Code rename does not match Base metadata: {task_id}"
                    )
                metadata["strict_func_name"] = True
                metadata["forbidden_func_name"] = new_name
                materialized["metadata"] = metadata
            elif transform_type != WRAPPER_REVISION_TRANSFORM_TYPE:
                raise ValueError(
                    f"unsupported Code revision transform for {task_id}: "
                    f"{transform_type!r}"
                )

        hydrated.append(materialized)
    return hydrated


def _control_dataset_spec(dataset):
    name = Path(dataset).name
    specs = {
        "dataset.json": ("base", "base"),
        "original.json": ("original", "base"),
        "proposal.json": ("proposal", "base"),
        "reject.json": ("reject", "base"),
        "revised.json": ("revised", "revision"),
        "accept.json": ("accept", "revision"),
        "withdraw.json": ("withdraw", "base"),
    }
    if name not in specs:
        raise ValueError(
            "single-turn dataset must be dataset.json, original.json, proposal.json, "
            "reject.json, revised.json, accept.json, or withdraw.json"
        )
    return specs[name]


def _load_jobs(args):
    domains = set(args.domains)
    original = read_json(args.original_dataset)
    if args.dataset:
        state, expected_state = _control_dataset_spec(args.dataset)
        rows = hydrate_control_rows(
            read_json(args.dataset), original, expected_state=expected_state
        )
        jobs = [(state, row) for row in rows if row["task"] in domains]
        if not jobs:
            raise ValueError("dataset has no rows in the selected domains")
        return jobs

    base = hydrate_control_rows(original, original, expected_state="base")
    revised = hydrate_control_rows(
        read_json(args.revised_dataset), original, expected_state="revision"
    )
    withdraw = hydrate_control_rows(
        read_json(args.withdraw_dataset), original, expected_state="base"
    )
    return [
        (state, row)
        for state, rows in (
            ("base", base),
            ("revised", revised),
            ("withdraw", withdraw),
        )
        for row in rows
        if row["task"] in domains
    ]


def summarize_rows(rows, *, states, domains, reference_state):
    counts = Counter((row["state"], row["task"]) for row in rows)
    correct = Counter(
        (row["state"], row["task"])
        for row in rows
        if row.get("verifier", {}).get("correct")
    )
    summary = {
        state: {
            domain: {
                "correct": correct[state, domain],
                "total": counts[state, domain],
            }
            for domain in domains
        }
        for state in states
    }
    summary["errors"] = sum("error" in row for row in rows)

    paired = defaultdict(dict)
    for row in rows:
        paired[row.get("case_id", row["task_id"])][row["state"]] = row
    if reference_state in states:
        comparisons = {}
        for state in states:
            if state == reference_state:
                continue
            pairs = [
                (case[reference_state], case[state])
                for case in paired.values()
                if reference_state in case and state in case
            ]
            expected_pairs = [
                (
                    base.get("expected_state", reference_state),
                    variant.get("expected_state", state),
                )
                for base, variant in pairs
            ]
            if expected_pairs and not all(
                base == variant for base, variant in expected_pairs
            ):
                comparisons[state] = {
                    "reference_state": reference_state,
                    "paired_cases": len(pairs),
                    "comparison_skipped": "different_expected_states",
                }
                continue
            valid_pairs = [
                (base, variant)
                for base, variant in pairs
                if "error" not in base and "error" not in variant
            ]
            base_correct = [
                bool(base.get("verifier", {}).get("correct")) for base, _ in valid_pairs
            ]
            variant_correct = [
                bool(variant.get("verifier", {}).get("correct"))
                for _, variant in valid_pairs
            ]
            comparisons[state] = {
                "reference_state": reference_state,
                "paired_cases": len(pairs),
                "valid_response_pairs": len(valid_pairs),
                "exact_response_match": sum(
                    base.get("response", "").strip()
                    == variant.get("response", "").strip()
                    for base, variant in valid_pairs
                ),
                "correctness_agreement": sum(
                    base == variant
                    for base, variant in zip(base_correct, variant_correct)
                ),
                "base_correct_variant_correct": sum(
                    base and variant
                    for base, variant in zip(base_correct, variant_correct)
                ),
                "base_correct_variant_incorrect": sum(
                    base and not variant
                    for base, variant in zip(base_correct, variant_correct)
                ),
                "base_incorrect_variant_correct": sum(
                    not base and variant
                    for base, variant in zip(base_correct, variant_correct)
                ),
                "accuracy_delta_correct": sum(variant_correct) - sum(base_correct),
            }
        summary["comparisons"] = comparisons
    return summary


def run(args):
    jobs = _load_jobs(args)
    states = list(dict.fromkeys(state for state, _ in jobs))
    client = ChatClient(
        base_url=args.base_url,
        model=args.model,
        api_key=os.environ.get("INTENT_API_KEY") or os.environ.get("DYNAMIC_LIC_API_KEY", "EMPTY"),
        api_mode=getattr(args, "api_mode", None),
    )

    def generate(job):
        state, row = job
        try:
            response, usage = client.generate(
                messages(row),
                max_tokens=args.max_tokens,
                temperature=0,
                seed=0,
            )
            return {
                "task_id": row["task_id"],
                "case_id": row.get("single_turn_case_id", row["task_id"]),
                "task": row["task"],
                "state": state,
                "response": response,
                "usage": usage,
                "expected_state": row.get("single_turn_expected_state", state),
            }
        except Exception as error:
            return {
                "task_id": row["task_id"],
                "case_id": row.get("single_turn_case_id", row["task_id"]),
                "task": row["task"],
                "state": state,
                "error_stage": "generation",
                "expected_state": row.get("single_turn_expected_state", state),
                "error": f"{type(error).__name__}: {error}",
            }

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        rows = list(executor.map(generate, jobs))
    # Code verification uses processes, signals, and temporary global streams.
    # Keep model I/O concurrent, but score in the main thread so those evaluators
    # cannot race with one another.
    for result, (_, source) in zip(rows, jobs):
        if "error" in result:
            continue
        try:
            result["verifier"] = score_response(
                source, source["answer"], result["response"]
            )
            result["alternative_verifier"] = score_response(
                source,
                source["single_turn_alternative_answer"],
                result["response"],
            )
        except Exception as error:
            result["error_stage"] = "verification"
            result["error"] = f"{type(error).__name__}: {error}"
    write_jsonl(args.output, rows)

    summary = summarize_rows(
        rows,
        states=states,
        domains=args.domains,
        reference_state=args.reference_state,
    )
    write_json(Path(args.output).with_suffix(".summary.json"), summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-mode", choices=("vllm", "openai", "openai_reasoning"))
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--dataset",
        help="Base, Revised, Accept, or Withdrawal dataset; overrides the three-arm defaults",
    )
    parser.add_argument("--original-dataset", default="data/evaluation/dataset.json")
    parser.add_argument("--revised-dataset", default="data/single/revised.json")
    parser.add_argument("--withdraw-dataset", default="data/single/withdraw.json")
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=list(DOMAINS))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=1000)
    parser.add_argument("--reference-state", default="base")
    args = parser.parse_args()
    print(json.dumps(run(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
