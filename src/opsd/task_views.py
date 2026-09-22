"""Answer-free task views shared by Teacher admission and OPSD targets."""

from __future__ import annotations

import re
from typing import Any


SUPPORTED_EVENT_TYPES = {"atomic_field_revision", "math_result_goal_revision"}
PROPOSAL_WITH_DECISION = re.compile(
    r"(?P<content>.+[.!?])\s+(?P<decision>[^.!?]+\?)\s*$",
    flags=re.DOTALL,
)


def _event(source: dict[str, Any]) -> dict[str, Any]:
    conditions = source.get("conditions")
    if not isinstance(conditions, list) or len(conditions) != 1:
        raise ValueError(f'{source.get("task_id")} must have exactly one event')
    event = conditions[0]
    event_type = str(event.get("type", ""))
    if event_type not in SUPPORTED_EVENT_TYPES:
        raise ValueError(
            f'{source.get("task_id")} has unsupported Math event {event_type!r}'
        )
    return event


def _source_shards(source: dict[str, Any]) -> list[dict[str, Any]]:
    shards = source.get("shards")
    if not isinstance(shards, list) or len(shards) < 2:
        raise ValueError(f'{source.get("task_id")} must have at least two shards')
    normalized = []
    seen_ids = set()
    for shard in shards:
        shard_id = shard.get("shard_id")
        text = str(shard.get("shard", "")).strip()
        if shard_id in seen_ids or not text:
            raise ValueError(f'{source.get("task_id")} has invalid source shards')
        seen_ids.add(shard_id)
        normalized.append({"shard_id": shard_id, "shard": text})
    return normalized


def proposal_content(event: dict[str, Any]) -> str:
    revision = event.get("revision")
    if not isinstance(revision, list) or len(revision) != 2:
        raise ValueError("revision event must contain proposal and acceptance turns")
    proposal = str(revision[0].get("shard", "")).strip()
    match = PROPOSAL_WITH_DECISION.fullmatch(proposal)
    content = match.group("content").strip() if match is not None else ""
    if not content or content == proposal:
        raise ValueError(f"cannot isolate accepted proposal content: {proposal!r}")
    return content


def render_effective_task(source: dict[str, Any], state: str) -> str:
    """Render the final effective Math task as one natural-language user turn."""

    shards = _source_shards(source)
    event = _event(source)
    parts = [dict(shard) for shard in shards]
    if state == "revision":
        proposal = proposal_content(event)
        if event["type"] == "math_result_goal_revision":
            parts.append({"shard_id": None, "shard": proposal})
        else:
            anchor = event.get("source_shard_id")
            for part in parts:
                if part["shard_id"] == anchor:
                    part["shard"] = proposal
                    break
            else:
                raise ValueError(
                    f"revision anchor is absent from source shards: {anchor!r}"
                )
    elif state != "base":
        raise ValueError(f"unsupported effective-task state: {state!r}")

    rendered = []
    for index, part in enumerate(parts):
        text = str(part["shard"]).strip()
        text = text[0].upper() + text[1:]
        if text[-1] not in ".!?":
            question = bool(
                index == 0
                and re.match(
                    r"(?:how|what|when|where|which|who|why|is|are|do|does|can)\b",
                    text,
                    flags=re.IGNORECASE,
                )
            )
            text += "?" if question else "."
        rendered.append(text)
    return "\n\n".join(rendered)
