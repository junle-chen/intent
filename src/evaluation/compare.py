from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.core import DOMAIN_MAX_TOKENS
from util.io import read_json, read_jsonl, write_json


ADOPTION_MEASURABLE_STATUSES = {"current", "stale", "mixed", "missing"}
PLUGIN_METRIC_ID = re.compile(r"[a-z][a-z0-9_]*\Z")
MANIFEST_MATCH_FIELDS = (
    "protocol",
    "conditions",
    "user_model",
    "user_runtime",
    "source_turn_policy",
    "user_generation_enabled",
    "trajectory_policy",
    "generation_cache_scope",
    "user_temperature",
    "assistant_temperature",
    "assistant_top_p",
    "user_max_tokens",
    "assistant_max_tokens",
    "intermediate_assistant_max_tokens",
    "max_assistant_turns",
    "rollout_seed",
    "high_k_data",
    "panel",
    "ks",
)
CONTENT_IDENTITY_FIELDS = (
    "dataset_sha256",
    "user_prompt_sha256",
    "assistant_prompt_sha256",
    "assistant_system_prompt_sha256",
    "scoring_runtime_sha256",
)
TREATMENT_IDENTITY_FIELDS = (
    "assistant_model",
    "assistant_runtime",
    "final_assistant_model",
    "final_assistant_runtime",
)
def _trajectory_key(row: dict[str, Any]) -> tuple[str, str, str, str, int]:
    return (
        str(row["task_id"]),
        str(row["task"]),
        str(row.get("panel") or "k1"),
        str(row["condition"]),
        int(row.get("k", 0)),
    )


def _validate_rows(name: str, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"run is empty: {name}")
    keys = [_trajectory_key(row) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError(f"run contains duplicate trajectory keys: {name}")
    tasks_by_source: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if str(row["task"]) not in DOMAIN_MAX_TOKENS:
            raise ValueError(f"unsupported evaluation task: {row['task']}")
        tasks_by_source[str(row["task_id"])].add(str(row["task"]))
        if not row.get("completed") or row.get("failure_type") == "runtime_error":
            raise ValueError(f"run contains incomplete/runtime-error rows: {name}")
        for field in ("information_complete", "event_completed", "finalization_completed"):
            if field in row and row[field] is not True:
                raise ValueError(f"run contains rows with {field}=false: {name}")
        verifier = row.get("verifier")
        if not isinstance(verifier, dict):
            raise ValueError(f"run row lacks verifier output: {name}")
        if not isinstance(verifier.get("correct"), bool):
            raise ValueError(f"binary task row lacks verifier.correct: {name}")
    ambiguous_sources = sorted(
        source for source, tasks in tasks_by_source.items() if len(tasks) != 1
    )
    if ambiguous_sources:
        raise ValueError(
            f"run maps a source to multiple tasks: {name}: {ambiguous_sources[:5]}"
        )


def _row_protocol_match(
    reference: str,
    candidate: str,
    reference_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Require saved trajectory protocol fields to agree key by key."""

    left = {_trajectory_key(row): row for row in reference_rows}
    right = {_trajectory_key(row): row for row in candidate_rows}
    fields = (
        "source_turn_policy",
        "trajectory_policy",
        "rollout_seed",
        "condition_path",
        "source_shard_order",
    )
    mismatches = []
    for key in sorted(left):
        for field in fields:
            if left[key].get(field) != right[key].get(field):
                mismatches.append({"key": list(key), "field": field})
                if len(mismatches) == 20:
                    break
        if len(mismatches) == 20:
            break
    if mismatches:
        raise ValueError(
            f"row-level evaluation protocol differs for {reference}-vs-{candidate}: "
            f"{mismatches[:5]}"
        )
    return {"matched": True, "fields": list(fields), "paths": len(left)}


def _trajectory_pairing(
    reference_rows: list[dict[str, Any]], candidate_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Describe prompt pairing without requiring model-native histories to match."""

    left = {_trajectory_key(row): row for row in reference_rows}
    right = {_trajectory_key(row): row for row in candidate_rows}
    counts = defaultdict(int)
    for key in left:
        reference_row = left[key]
        candidate_row = right[key]
        reference_users = [
            message.get("content")
            for message in reference_row.get("messages", [])
            if message.get("role") == "user"
        ]
        candidate_users = [
            message.get("content")
            for message in candidate_row.get("messages", [])
            if message.get("role") == "user"
        ]
        counts["same_user_turns"] += reference_users == candidate_users
        counts["same_revealed_shard_order"] += (
            reference_row.get("revealed_shards") == candidate_row.get("revealed_shards")
        )
        counts["same_turn_count"] += len(reference_row.get("turns", [])) == len(
            candidate_row.get("turns", [])
        )
        counts["same_final_model_input"] += reference_row.get("messages", [])[:-1] == (
            candidate_row.get("messages", [])[:-1]
        )
        counts["same_compiled_state"] += reference_row.get("compiled_state") == (
            candidate_row.get("compiled_state")
        )
    total = len(left)
    return {
        "paths": total,
        **{
            name: {"count": counts[name], "rate": counts[name] / total}
            for name in (
                "same_user_turns",
                "same_revealed_shard_order",
                "same_turn_count",
                "same_final_model_input",
                "same_compiled_state",
            )
        },
        "interpretation": (
            "Model-native end-to-end trajectories share tasks and protocol but are "
            "not necessarily exact prompt pairs."
        ),
    }


def _manifest_path(path: str | Path) -> Path:
    return Path(path).with_suffix(".manifest.json")


def _load_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = _manifest_path(path)
    if not manifest_path.exists():
        raise ValueError(f"run manifest is missing: {manifest_path}")
    return read_json(manifest_path)


def _valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def _file_sha256(path: Path) -> str:
    import hashlib

    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _nearest_input_hashes(result_path: Path) -> tuple[Path, dict[str, str]] | None:
    result_path = result_path.resolve()
    for directory in (result_path.parent, *result_path.parents):
        candidate = directory / "input_hashes.json"
        if candidate.is_file():
            values = read_json(candidate)
            if isinstance(values, dict) and all(
                isinstance(key, str) and _valid_sha256(value)
                for key, value in values.items()
            ):
                return candidate, values
    return None


def _unique_bound_hash(
    hashes: Mapping[str, str], *, basename: str | None = None, suffix: str | None = None
) -> str | None:
    values = {
        value
        for name, value in hashes.items()
        if (basename is not None and Path(name).name == basename)
        or (suffix is not None and name.endswith(suffix))
    }
    return next(iter(values)) if len(values) == 1 else None


def _enrich_manifest_identity(
    result_path: str | Path, manifest: Mapping[str, Any]
) -> dict[str, Any]:
    """Recover content identities for legacy manifests from frozen sidecars."""

    result = dict(manifest)
    evidence: dict[str, str] = {}
    manifest_path = _manifest_path(result_path).resolve()
    sidecar = _nearest_input_hashes(Path(result_path))
    sidecar_path, hashes = sidecar if sidecar is not None else (None, {})

    if not _valid_sha256(result.get("dataset_sha256")):
        declared = Path(str(result.get("dataset") or ""))
        candidates = [declared] if declared.is_absolute() else [manifest_path.parent / declared]
        available = next((path for path in candidates if path.is_file()), None)
        if available is not None:
            result["dataset_sha256"] = _file_sha256(available)
            evidence["dataset_sha256"] = f"content:{available}"
        elif declared.name:
            value = _unique_bound_hash(hashes, basename=declared.name)
            if value is not None:
                result["dataset_sha256"] = value
                evidence["dataset_sha256"] = f"input_hashes:{sidecar_path}"

    if not _valid_sha256(result.get("user_prompt_sha256")):
        value = _unique_bound_hash(hashes, suffix="prompts/user_agent.txt")
        if value is not None:
            result["user_prompt_sha256"] = value
            evidence["user_prompt_sha256"] = f"input_hashes:{sidecar_path}"

    result["_content_identity_evidence"] = evidence
    return result


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _normalize_metric_requirements(
    value: Mapping[str, Mapping[str, Sequence[str]]] | None,
    *,
    tasks: set[str],
) -> dict[str, dict[str, tuple[str, ...]]] | None:
    if value is None:
        return None
    if set(value) != tasks:
        raise ValueError(
            "metric_requirements tasks differ from run tasks: "
            f"missing={sorted(tasks - set(value))}, extra={sorted(set(value) - tasks)}"
        )
    return {
        task: {
            "required": tuple(value[task].get("required", ())),
            "optional": tuple(value[task].get("optional", ())),
        }
        for task in sorted(tasks)
    }


def _validate_manifests(
    reference: str,
    manifests: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    expected = manifests[reference]
    mismatches: list[str] = []
    unverified: dict[str, list[str]] = defaultdict(list)
    for name, manifest in manifests.items():
        if name == reference:
            continue
        for field in MANIFEST_MATCH_FIELDS:
            if manifest.get(field) != expected.get(field):
                mismatches.append(
                    f"{name}.{field}: {manifest.get(field)!r} != {expected.get(field)!r}"
                )
        for field in CONTENT_IDENTITY_FIELDS:
            expected_value = expected.get(field)
            actual_value = manifest.get(field)
            if expected_value is None or actual_value is None:
                unverified[field].append(name)
            elif expected_value != actual_value:
                mismatches.append(
                    f"{name}.{field}: {actual_value!r} != {expected_value!r}"
                )
        for identity_field, path_field in (
            ("dataset_sha256", "dataset"),
            ("assistant_prompt_sha256", "assistant_prompt"),
            ("assistant_system_prompt_sha256", "assistant_system_prompt"),
        ):
            if (
                expected.get(identity_field) is None
                or manifest.get(identity_field) is None
            ) and manifest.get(path_field) != expected.get(path_field):
                mismatches.append(
                    f"{name}.{path_field}: {manifest.get(path_field)!r} != "
                    f"{expected.get(path_field)!r} (no content hash evidence)"
                )
    if mismatches:
        raise ValueError("incompatible run manifests: " + "; ".join(mismatches))
    return {
        "matched_fields": {
            field: expected.get(field) for field in MANIFEST_MATCH_FIELDS
        },
        "content_identity": {
            field: expected.get(field) for field in CONTENT_IDENTITY_FIELDS
        },
        "content_identity_evidence": {
            name: manifest.get("_content_identity_evidence", {})
            for name, manifest in manifests.items()
        },
        "unverified_content_identity": {
            field: sorted({reference, *names})
            for field, names in unverified.items()
        },
        "provenance_paths": {
            "dataset": {name: manifest.get("dataset") for name, manifest in manifests.items()},
            "assistant_prompt": {
                name: manifest.get("assistant_prompt") for name, manifest in manifests.items()
            },
            "assistant_system_prompt": {
                name: manifest.get("assistant_system_prompt") for name, manifest in manifests.items()
            },
        },
        "treatment_identity_fields": list(TREATMENT_IDENTITY_FIELDS),
        "treatments": {
            name: {
                field: manifest.get(field) for field in TREATMENT_IDENTITY_FIELDS
            }
            for name, manifest in manifests.items()
        },
        "final_assistant_enabled": bool(expected.get("final_assistant_model")),
    }


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _bootstrap_interval(
    reference: list[float],
    candidate: list[float],
    *,
    samples: int,
    seed: str,
) -> list[float]:
    if samples <= 0:
        raise ValueError("bootstrap_samples must be positive")
    if len(reference) != len(candidate) or not reference:
        raise ValueError("paired bootstrap needs equal non-empty samples")
    rng = random.Random(seed)
    n = len(reference)
    deltas = []
    for _ in range(samples):
        total = 0.0
        for _ in range(n):
            index = rng.randrange(n)
            total += candidate[index] - reference[index]
        deltas.append(total / n)
    return [_quantile(deltas, 0.025), _quantile(deltas, 0.975)]


def _exact_mcnemar(reference: list[float], candidate: list[float]) -> dict[str, Any]:
    gains = sum(
        left == 0.0 and right == 1.0 for left, right in zip(reference, candidate)
    )
    losses = sum(
        left == 1.0 and right == 0.0 for left, right in zip(reference, candidate)
    )
    discordant = gains + losses
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(
            math.comb(discordant, index) for index in range(min(gains, losses) + 1)
        ) / (2**discordant)
        p_value = min(1.0, 2.0 * tail)
    return {
        "candidate_gains": gains,
        "candidate_losses": losses,
        "discordant": discordant,
        "two_sided_exact_p": p_value,
    }


def _compare_metric(
    *,
    name: str,
    reference: dict[str, float],
    candidate: dict[str, float],
    universe: set[str],
    binary: bool,
    components: list[str],
    bootstrap_samples: int,
    bootstrap_seed: int,
    seed_scope: str,
) -> dict[str, Any]:
    unexpected_reference = set(reference) - universe
    unexpected_candidate = set(candidate) - universe
    if unexpected_reference or unexpected_candidate:
        raise ValueError(
            f"metric contains sources outside its universe: {name}; "
            f"reference={sorted(unexpected_reference)[:5]}, "
            f"candidate={sorted(unexpected_candidate)[:5]}"
        )
    reference_sources = set(reference)
    candidate_sources = set(candidate)
    common = sorted(reference_sources & candidate_sources)
    left = [reference[source] for source in common]
    right = [candidate[source] for source in common]
    marginal_left = sum(reference.values()) / len(reference) if reference else None
    marginal_right = sum(candidate.values()) / len(candidate) if candidate else None
    paired_left = sum(left) / len(left) if left else None
    paired_right = sum(right) / len(right) if right else None
    total_sources = len(universe)
    both = len(reference_sources & candidate_sources)
    reference_only = len(reference_sources - candidate_sources)
    candidate_only = len(candidate_sources - reference_sources)
    neither = len(universe - reference_sources - candidate_sources)
    report: dict[str, Any] = {
        "metric": name,
        "components": components,
        "unit": "source",
        "paired_n": len(common),
        "reference_coverage": len(reference) / total_sources,
        "candidate_coverage": len(candidate) / total_sources,
        "coverage_transition": {
            "both": both,
            "reference_only": reference_only,
            "candidate_only": candidate_only,
            "neither": neither,
        },
        "reference": marginal_left,
        "candidate": marginal_right,
        "paired_reference": paired_left,
        "paired_candidate": paired_right,
        "estimand": ("candidate_minus_reference_among_sources_observed_in_both_runs"),
        "candidate_minus_reference": (
            paired_right - paired_left
            if paired_left is not None and paired_right is not None
            else None
        ),
        "paired_bootstrap_95ci": (
            _bootstrap_interval(
                left,
                right,
                samples=bootstrap_samples,
                seed=f"{bootstrap_seed}:{seed_scope}:{name}",
            )
            if common
            else None
        ),
    }
    if binary:
        report["mcnemar"] = _exact_mcnemar(left, right) if common else None
    return report


def _coverage_view(metric: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "paired_n": metric["paired_n"],
        "reference_coverage": metric["reference_coverage"],
        "candidate_coverage": metric["candidate_coverage"],
        "coverage_transition": metric["coverage_transition"],
    }


def _metric_completeness(
    metrics: Sequence[Mapping[str, Any]],
    *,
    sources: int,
    requirements: Mapping[str, Sequence[str]],
    label: str,
) -> dict[str, Any]:
    """Separate hard task completeness from optional metric measurability."""

    by_name = {str(metric["metric"]): metric for metric in metrics}
    required_names = tuple(requirements["required"])
    optional_names = tuple(requirements["optional"])
    missing_required = sorted(set(required_names) - set(by_name))
    if missing_required:
        raise ValueError(
            f"required task metrics are missing for {label}: {missing_required}"
        )

    expected_transition = {
        "both": sources,
        "reference_only": 0,
        "candidate_only": 0,
        "neither": 0,
    }
    required_reports: dict[str, Any] = {}
    incomplete: list[str] = []
    for name in required_names:
        metric = by_name[name]
        complete = (
            metric["paired_n"] == sources
            and math.isclose(metric["reference_coverage"], 1.0)
            and math.isclose(metric["candidate_coverage"], 1.0)
            and metric["coverage_transition"] == expected_transition
        )
        if not complete:
            incomplete.append(name)
        required_reports[name] = {
            "status": "complete" if complete else "incomplete",
            **_coverage_view(metric),
        }
    if incomplete:
        raise ValueError(
            f"required task metric coverage is incomplete for {label}: "
            f"{sorted(incomplete)}"
        )

    optional_reports: dict[str, Any] = {}
    for name in optional_names:
        metric = by_name.get(name)
        if metric is None:
            optional_reports[name] = {
                "status": "not_reported",
                "measurable": False,
            }
            continue
        measurable = metric["paired_n"] > 0
        optional_reports[name] = {
            "status": "measurable" if measurable else "not_applicable",
            "measurable": measurable,
            **_coverage_view(metric),
        }

    return {
        "task_pair_complete": True,
        "required_task_metrics": required_reports,
        "optional_metrics": optional_reports,
    }


def _task_outcome(row: dict[str, Any]) -> float:
    verifier = row["verifier"]
    return float(bool(verifier["correct"]))


def _by_source(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["task_id"])].append(row)
    return grouped


def _plugin_metric_maps(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, tuple[dict[str, float], bool | None, list[str]]]:
    """Expand row-level verifier plugins into source-paired metric maps.

    A measurable plugin entry is ``{"value": ..., "binary": bool}`` (with
    optional ``status: "measurable"``).  An inapplicable entry is
    ``{"status": "not_applicable"}``; it declares the metric without adding
    that source to its estimand.
    """

    values: dict[tuple[str, str, int], dict[str, float]] = defaultdict(dict)
    declarations: dict[tuple[str, str, int], set[bool]] = defaultdict(set)
    seen: set[tuple[str, str, int]] = set()
    for row in rows:
        verifier = row["verifier"]
        raw_metrics = verifier.get("metrics")
        if raw_metrics is None:
            continue
        if not isinstance(raw_metrics, Mapping):
            raise ValueError(f"verifier.metrics must be an object: {row['task_id']}")
        condition = str(row["condition"])
        k = int(row.get("k", 0))
        source = str(row["task_id"])
        for metric_id, raw_entry in raw_metrics.items():
            if not isinstance(metric_id, str) or not PLUGIN_METRIC_ID.fullmatch(
                metric_id
            ):
                raise ValueError(
                    f"invalid verifier metric id for {source}: {metric_id!r}"
                )
            if not isinstance(raw_entry, Mapping):
                raise ValueError(
                    f"verifier.metrics.{metric_id} must be an object: {source}"
                )
            status = raw_entry.get("status", "measurable")
            if status not in {"measurable", "not_applicable"}:
                raise ValueError(
                    f"unknown verifier metric status for {source}/{metric_id}: "
                    f"{status!r}"
                )
            key = (metric_id, condition, k)
            seen.add(key)
            if status == "not_applicable":
                if "value" in raw_entry or "binary" in raw_entry:
                    raise ValueError(
                        f"not_applicable verifier metric must not carry a value "
                        f"or binary declaration: {source}/{metric_id}"
                    )
                reason = raw_entry.get("reason")
                if reason is not None and (
                    not isinstance(reason, str) or not reason.strip()
                ):
                    raise ValueError(
                        f"verifier metric N/A reason must be a non-empty string: "
                        f"{source}/{metric_id}"
                    )
                continue
            if "value" not in raw_entry or "binary" not in raw_entry:
                raise ValueError(
                    f"measurable verifier metric requires value and binary: "
                    f"{source}/{metric_id}"
                )
            binary = raw_entry["binary"]
            if not isinstance(binary, bool):
                raise ValueError(
                    f"verifier.metrics.{metric_id}.binary must be boolean: {source}"
                )
            raw_value = raw_entry["value"]
            if binary:
                if isinstance(raw_value, bool):
                    value = float(raw_value)
                elif _finite_number(raw_value) and float(raw_value) in {0.0, 1.0}:
                    value = float(raw_value)
                else:
                    raise ValueError(
                        f"binary verifier metric value must be 0, 1, or bool: "
                        f"{source}/{metric_id}"
                    )
            else:
                if not _finite_number(raw_value):
                    raise ValueError(
                        f"continuous verifier metric value must be finite: "
                        f"{source}/{metric_id}"
                    )
                value = float(raw_value)
            declarations[key].add(binary)
            values[key][source] = value

    metrics: dict[str, tuple[dict[str, float], bool | None, list[str]]] = {}
    for metric_id, condition, k in sorted(seen):
        key = (metric_id, condition, k)
        kinds = declarations[key]
        if len(kinds) > 1:
            raise ValueError(
                f"verifier metric binary declaration differs within "
                f"{condition}/k{k}: {metric_id}"
            )
        binary = next(iter(kinds)) if kinds else None
        component = f"{condition}/k{k}"
        metrics[f"task_metric/{metric_id}/{condition}/k{k}"] = (
            values[key],
            binary,
            [component],
        )
    return metrics


def _metric_maps(
    rows: list[dict[str, Any]],
    *,
    task: str,
    source_ids: set[str] | None = None,
) -> dict[str, tuple[dict[str, float], bool | None, list[str]]]:
    selected = [
        row
        for row in rows
        if str(row["task"]) == task
        and (source_ids is None or str(row["task_id"]) in source_ids)
    ]
    grouped = _by_source(selected)
    metrics: dict[str, tuple[dict[str, float], bool | None, list[str]]] = {}

    pooled = {
        source: sum(_task_outcome(row) for row in values) / len(values)
        for source, values in grouped.items()
    }
    cells = sorted({(str(row["condition"]), int(row.get("k", 0))) for row in selected})
    metrics["task_score/pooled"] = (
        pooled,
        False,
        [f"{condition}/k{k}" for condition, k in cells],
    )
    for condition, k in cells:
        values = {
            str(row["task_id"]): _task_outcome(row)
            for row in selected
            if str(row["condition"]) == condition and int(row.get("k", 0)) == k
        }
        component = f"{condition}/k{k}"
        metrics[f"task_score/{condition}/k{k}"] = (
            values,
            True,
            [component],
        )

        adoption = {}
        for row in selected:
            if str(row["condition"]) != condition or int(row.get("k", 0)) != k:
                continue
            status = str((row.get("adoption") or {}).get("target_status", ""))
            if status in ADOPTION_MEASURABLE_STATUSES:
                adoption[str(row["task_id"])] = float(status == "current")
        metrics[f"state_adoption_current/{condition}/k{k}"] = (
            adoption,
            True,
            [component],
        )

    available_cells = set(cells)
    ks = sorted({k for condition, k in cells if condition != "clean"})
    joint_definitions = (
        (
            "all_conditions_correct",
            lambda k: (
                ("clean", 0),
                ("neutral", k),
                ("discussed", k),
                ("revision", k),
            ),
        ),
        (
            "base_state_clean_neutral_discussed",
            lambda k: (("clean", 0), ("neutral", k), ("discussed", k)),
        ),
        (
            "discussed_revision",
            lambda k: (("discussed", k), ("revision", k)),
        ),
    )
    for k in ks:
        for metric_name, required_for_k in joint_definitions:
            required = tuple(required_for_k(k))
            if not set(required) <= available_cells:
                continue
            values: dict[str, float] = {}
            for source, source_rows in grouped.items():
                rows_by_cell = {
                    (str(row["condition"]), int(row.get("k", 0))): row
                    for row in source_rows
                }
                if not set(required) <= set(rows_by_cell):
                    continue
                values[source] = float(
                    all(
                        bool(rows_by_cell[cell]["verifier"]["correct"])
                        for cell in required
                    )
                )
            metrics[f"joint/{metric_name}/k{k}"] = (
                values,
                True,
                [f"{condition}/k{cell_k}" for condition, cell_k in required],
            )
    plugin_metrics = _plugin_metric_maps(selected)
    overlap = set(metrics) & set(plugin_metrics)
    if overlap:
        raise ValueError(
            f"plugin metric names collide with built-ins: {sorted(overlap)}"
        )
    metrics.update(plugin_metrics)
    return metrics


def compare(
    runs: dict[str, list[dict[str, Any]]],
    *,
    reference: str,
    manifests: dict[str, dict[str, Any]] | None = None,
    source_strata: dict[str, str] | None = None,
    metric_requirements: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
    bootstrap_samples: int = 10_000,
    bootstrap_seed: int = 20_260_825,
) -> dict[str, Any]:
    if reference not in runs:
        raise ValueError(f"unknown reference run: {reference}")
    if len(runs) < 2:
        raise ValueError("comparison needs at least two runs")
    for name, rows in runs.items():
        _validate_rows(name, rows)
    expected_keys = {_trajectory_key(row) for row in runs[reference]}
    for name, rows in runs.items():
        keys = {_trajectory_key(row) for row in rows}
        if keys != expected_keys:
            missing = len(expected_keys - keys)
            extra = len(keys - expected_keys)
            raise ValueError(
                f"trajectory coverage differs for {name}: missing={missing}, extra={extra}"
            )

    compatibility = None
    if manifests is not None:
        if set(manifests) != set(runs):
            raise ValueError("manifest names must match run names")
        compatibility = _validate_manifests(reference, manifests)

    tasks = sorted({str(row["task"]) for row in runs[reference]})
    normalized_requirements = _normalize_metric_requirements(
        metric_requirements, tasks=set(tasks)
    )
    comparisons = []
    for candidate in sorted(name for name in runs if name != reference):
        row_protocol = _row_protocol_match(
            reference, candidate, runs[reference], runs[candidate]
        )
        trajectory_pairing = _trajectory_pairing(runs[reference], runs[candidate])
        task_reports = []
        for task in tasks:
            sources = {
                str(row["task_id"])
                for row in runs[reference]
                if str(row["task"]) == task
            }

            def metric_reports(
                selected_sources: set[str], *, scope: str
            ) -> list[dict[str, Any]]:
                reference_maps = _metric_maps(
                    runs[reference], task=task, source_ids=selected_sources
                )
                candidate_maps = _metric_maps(
                    runs[candidate], task=task, source_ids=selected_sources
                )
                reference_names = set(reference_maps)
                candidate_names = set(candidate_maps)
                if normalized_requirements is None:
                    if reference_names != candidate_names:
                        raise ValueError(
                            f"metric coverage differs for {candidate}/{task}/{scope}"
                        )
                else:
                    requirements = normalized_requirements[task]
                    missing_required = sorted(
                        set(requirements["required"])
                        - (reference_names & candidate_names)
                    )
                    if missing_required:
                        raise ValueError(
                            f"required task metrics are missing for "
                            f"{candidate}/{task}/{scope}: {missing_required}"
                        )
                    one_sided = reference_names ^ candidate_names
                    unexpected_one_sided = one_sided - set(requirements["optional"])
                    if unexpected_one_sided:
                        raise ValueError(
                            f"undeclared one-sided metric coverage for "
                            f"{candidate}/{task}/{scope}: "
                            f"{sorted(unexpected_one_sided)}"
                        )
                metrics = []
                metric_names = [
                    *reference_maps,
                    *sorted(candidate_names - reference_names),
                ]
                for metric_name in metric_names:
                    left_definition = reference_maps.get(metric_name)
                    right_definition = candidate_maps.get(metric_name)
                    present_definition = left_definition or right_definition
                    if present_definition is None:
                        raise AssertionError("metric union contains no definition")
                    _, fallback_binary, fallback_components = present_definition
                    left, left_binary, left_components = (
                        left_definition
                        if left_definition is not None
                        else ({}, fallback_binary, fallback_components)
                    )
                    right, right_binary, right_components = (
                        right_definition
                        if right_definition is not None
                        else ({}, fallback_binary, fallback_components)
                    )
                    if left_components != right_components or (
                        left_binary is not None
                        and right_binary is not None
                        and left_binary != right_binary
                    ):
                        raise ValueError(
                            f"metric definition differs: "
                            f"{candidate}/{task}/{scope}/{metric_name}"
                        )
                    binary = (
                        left_binary
                        if left_binary is not None
                        else right_binary if right_binary is not None else False
                    )
                    metrics.append(
                        _compare_metric(
                            name=metric_name,
                            reference=left,
                            candidate=right,
                            universe=selected_sources,
                            binary=binary,
                            components=left_components,
                            bootstrap_samples=bootstrap_samples,
                            bootstrap_seed=bootstrap_seed,
                            seed_scope=(f"{reference}:{candidate}:{task}:{scope}"),
                        )
                    )
                return metrics

            all_metrics = metric_reports(sources, scope="all")
            task_report: dict[str, Any] = {
                "task": task,
                "sources": len(sources),
                "metrics": all_metrics,
            }
            if normalized_requirements is not None:
                task_report["metric_completeness"] = _metric_completeness(
                    all_metrics,
                    sources=len(sources),
                    requirements=normalized_requirements[task],
                    label=f"{reference}-vs-{candidate}/{task}",
                )
            if source_strata is not None:
                missing_strata = sorted(sources - set(source_strata))
                if missing_strata:
                    raise ValueError(
                        f"source strata missing for {task}: {missing_strata[:5]}"
                    )
                by_stratum = []
                for stratum in sorted({source_strata[source] for source in sources}):
                    stratum_sources = {
                        source for source in sources if source_strata[source] == stratum
                    }
                    by_stratum.append(
                        {
                            "stratum": stratum,
                            "sources": len(stratum_sources),
                            "metrics": metric_reports(
                                stratum_sources, scope=f"stratum:{stratum}"
                            ),
                        }
                    )
                task_report["by_stratum"] = by_stratum
            task_reports.append(task_report)
        comparisons.append(
            {
                "reference": reference,
                "candidate": candidate,
                "row_protocol_match": row_protocol,
                "trajectory_pairing": trajectory_pairing,
                "by_task": task_reports,
            }
        )

    report = {
        "protocol": "intent-source-paired-comparison",
        "reference": reference,
        "runs": sorted(runs),
        "bootstrap": {
            "unit": "source",
            "samples": bootstrap_samples,
            "seed": bootstrap_seed,
            "interval": "percentile_95",
        },
        "inference": {
            "multiplicity": (
                "confidence intervals and p-values are unadjusted across "
                "metrics, candidates, and strata"
            ),
            "small_strata": (
                "small-stratum estimates are descriptive unless the stratum "
                "and contrast were pre-specified"
            ),
            "missing_metric_values": (
                "run means are marginal over observed sources; paired deltas, "
                "bootstrap intervals, and McNemar tests use sources observed "
                "in both runs"
            ),
        },
        "manifest_match": compatibility,
        "comparisons": comparisons,
    }
    if normalized_requirements is not None:
        report["metric_requirements"] = {
            task: {
                role: list(names)
                for role, names in normalized_requirements[task].items()
            }
            for task in tasks
        }
    return report


def compare_paths(
    paths: dict[str, str | Path],
    *,
    reference: str,
    source_dataset: str | Path | None = None,
    metric_requirements: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
    bootstrap_samples: int = 10_000,
    bootstrap_seed: int = 20_260_825,
) -> dict[str, Any]:
    if reference not in paths:
        raise ValueError(f"unknown reference run: {reference}")
    rows: dict[str, list[dict[str, Any]]] = {}
    manifests: dict[str, dict[str, Any]] = {}
    for name, path in paths.items():
        rows[name] = read_jsonl(path)
        manifests[name] = _enrich_manifest_identity(path, _load_manifest(path))

    dataset_origin = "explicit"
    if source_dataset is None:
        dataset_origin = "reference_manifest"
        declared = Path(str(manifests[reference]["dataset"]))
        candidates = [declared]
        if not declared.is_absolute():
            candidates.append(_manifest_path(paths[reference]).parent / declared)
        source_dataset_path = next(
            (candidate for candidate in candidates if candidate.exists()), None
        )
        if source_dataset_path is None:
            raise ValueError(
                "source dataset declared by the reference manifest is unavailable; "
                "pass --source-dataset explicitly"
            )
    else:
        source_dataset_path = Path(source_dataset)
    source_dataset_path = source_dataset_path.resolve()
    source_rows = read_json(source_dataset_path)

    source_strata: dict[str, str] = {}
    source_tasks: dict[str, str] = {}
    for row in source_rows:
        if not isinstance(row, dict):
            raise ValueError("stratification dataset rows must be objects")
        task_id = str(row.get("task_id") or "").strip()
        task = str(row.get("task") or "").strip()
        if not task_id or not task:
            raise ValueError("stratification source lacks task_id or task")
        conditions = row.get("conditions")
        if not isinstance(conditions, list) or not conditions:
            raise ValueError(f"source lacks conditions for stratification: {task_id}")
        event_types = set()
        for condition in conditions:
            if not isinstance(condition, dict):
                raise ValueError(
                    f"source has non-object condition for stratification: {task_id}"
                )
            event_type = condition.get("event_type") or condition.get("type")
            if not isinstance(event_type, str) or not event_type.strip():
                raise ValueError(
                    f"source lacks event_type for stratification: {task_id}"
                )
            event_types.add(event_type.strip())
        if task_id in source_strata:
            raise ValueError(f"duplicate source in stratification dataset: {task_id}")
        source_strata[task_id] = "+".join(sorted(event_types))
        source_tasks[task_id] = task
    for run_name, run_rows in rows.items():
        for row in run_rows:
            task_id = str(row["task_id"])
            if task_id not in source_tasks:
                raise ValueError(
                    f"run source is absent from stratification dataset: "
                    f"{run_name}/{task_id}"
                )
            if str(row["task"]) != source_tasks[task_id]:
                raise ValueError(
                    f"run task differs from stratification dataset: "
                    f"{run_name}/{task_id}: {row['task']!r} != "
                    f"{source_tasks[task_id]!r}"
                )
    report = compare(
        rows,
        reference=reference,
        manifests=manifests,
        source_strata=source_strata,
        metric_requirements=metric_requirements,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
    )
    report["artifacts"] = {
        name: {
            "result": str(path),
            "manifest": str(_manifest_path(path)),
        }
        for name, path in paths.items()
    }
    report["stratification"] = {
        "source_dataset": str(source_dataset_path),
        "source_dataset_origin": dataset_origin,
        "field": "conditions[].event_type|type",
    }
    return report


def _run_argument(value: str) -> tuple[str, str]:
    name, separator, path = value.partition("=")
    if not separator or not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError("run must have the form NAME=PATH")
    return name.strip(), path.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True, type=_run_argument)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20_260_825)
    parser.add_argument("--source-dataset")
    parser.add_argument(
        "--metric-config",
        help=(
            "JSON object keyed by task with required and optional metric-name " "arrays"
        ),
    )
    parser.add_argument("--output")
    args = parser.parse_args()
    paths = dict(args.run)
    if len(paths) != len(args.run):
        raise ValueError("run names must be unique")
    metric_requirements = None
    if args.metric_config:
        metric_config_path = Path(args.metric_config)
        metric_requirements = read_json(metric_config_path)
    report = compare_paths(
        paths,
        reference=args.reference,
        source_dataset=args.source_dataset,
        metric_requirements=metric_requirements,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    if args.metric_config:
        report["metric_config"] = str(Path(args.metric_config).resolve())
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
