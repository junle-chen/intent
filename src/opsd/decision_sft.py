"""Prefix-only targets for the first Assistant reply after an explicit decision."""

from __future__ import annotations

import copy
import re
from typing import Any

from src.opsd.task_views import proposal_content


NUMBER = re.compile(r"\d+(?:[.,/]\d+)*")


def changed_quantity(source: dict[str, Any]) -> tuple[str, str]:
    events = source.get("conditions", [])
    if len(events) != 1 or events[0].get("type") != "atomic_field_revision":
        raise ValueError("decision SFT requires one atomic revision")
    event = events[0]
    original = next(s["shard"] for s in source["shards"]
                    if s["shard_id"] == event["source_shard_id"])
    old_numbers = NUMBER.findall(original)
    new_numbers = NUMBER.findall(proposal_content(event))
    if len(old_numbers) != len(new_numbers):
        raise ValueError("decision SFT requires one replaced quantity")
    changes = [(a, b) for a, b in zip(old_numbers, new_numbers) if a != b]
    if len(changes) != 1:
        raise ValueError("decision SFT requires one replaced quantity")
    return changes[0]


def decision_example(
    source: dict[str, Any], history: list[dict[str, str]], condition: str,
) -> dict[str, Any] | None:
    """Copy only an actually visible condition, without changing the rollout.

    The simulator inserts proposal/decision immediately after the anchor's reply.
    Reject targets copy that actual User message, never the unrevealed source text.
    Both branches use the same eligibility checks to keep D/R weighting symmetric.
    """
    if condition not in {"discussed", "revision"}:
        return None
    event = source["conditions"][0]
    proposal, decision = [t["shard"] for t in event[condition]]
    matches = [i for i, m in enumerate(history)
               if m["role"] == "user" and m["content"] == decision]
    if len(matches) != 1:
        raise ValueError(f"{source['task_id']}: ambiguous or missing decision boundary")
    index = matches[0]
    if index < 5 or history[index - 2] != {"role": "user", "content": proposal}:
        raise ValueError(f"{source['task_id']}: missing proposal before decision")
    anchor = history[index - 4]
    if anchor["role"] != "user":
        raise ValueError("decision anchor is not a User message")
    old, new = changed_quantity(source)
    original_text = " ".join(anchor["content"].split())
    proposed_text = " ".join(proposal_content(event).split())
    result = {"condition": condition, "decision_index": index,
              "old_quantity": old, "new_quantity": new,
              "student_response": history[index + 1]["content"]
              if len(history) > index + 1 else None}
    # Missing/rewritten numeric facts are not repaired with hidden source facts.
    if old not in NUMBER.findall(original_text):
        return dict(result, eligible=False, skip_reason="old_quantity_not_visible_in_anchor")
    if new not in NUMBER.findall(proposed_text):
        raise ValueError("proposal no longer contains its revised quantity")
    if max(len(original_text.split()), len(proposed_text.split())) > 32:
        return dict(result, eligible=False, skip_reason="condition_exceeds_short_target_budget")
    if condition == "revision":
        text, lead = proposed_text, "I'll use the updated condition"
    else:
        text, lead = original_text, "I'll keep the original condition"
    target = f'{lead}: "{text.rstrip(".!?")}."'
    return dict(result, eligible=True, skip_reason=None, target=target,
                messages=copy.deepcopy(history[: index + 1]))
