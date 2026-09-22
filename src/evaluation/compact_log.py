"""Build a minimal, review-oriented view of evaluation trajectories."""

from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from util.io import read_jsonl, write_jsonl


DEFAULT_LOG_ROOT = Path("log")


def _path_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return cleaned or "unknown"


def log_timestamp(now: datetime | None = None) -> str:
    """Return the timestamp used in human-facing conversation log names."""

    return (now or datetime.now()).strftime("%m%d_%H%M")


def conversation_log_path(
    model: str,
    condition: str,
    *,
    log_root: str | Path = DEFAULT_LOG_ROOT,
    timestamp: str | None = None,
) -> Path:
    """Build ``log/{model}/{condition}_{time}.jsonl`` safely."""

    return (
        Path(log_root)
        / _path_component(model)
        / f"{_path_component(condition)}_{timestamp or log_timestamp()}.jsonl"
    )


def compact_output_path(output: str | Path) -> Path:
    """Return the default companion path for a rich evaluation JSONL file."""

    path = Path(output)
    if path.suffix:
        return path.with_name(f"{path.stem}.compact{path.suffix}")
    return path.with_name(f"{path.name}.compact.jsonl")


def _conversation_turns(messages: Any) -> list[dict[str, str | None]]:
    turns: list[dict[str, str | None]] = []
    pending_user: str | None = None
    if not isinstance(messages, list):
        return turns

    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if role == "user":
            if pending_user is not None:
                turns.append({"user": pending_user, "assistant": None})
            pending_user = str(content)
        elif role == "assistant" and pending_user is not None:
            turns.append({"user": pending_user, "assistant": str(content)})
            pending_user = None

    if pending_user is not None:
        turns.append({"user": pending_user, "assistant": None})
    return turns


def _stored_ground_truth(result: dict[str, Any]) -> Any:
    compiled_state = result.get("compiled_state")
    if isinstance(compiled_state, dict) and "active_answer" in compiled_state:
        return compiled_state["active_answer"]
    return result.get("ground_truth")


def compact_trajectory(
    result: dict[str, Any], *, ground_truth: Any = None
) -> dict[str, Any]:
    """Keep task identity, the user/assistant dialogue, and the effective oracle."""

    effective_ground_truth = (
        _stored_ground_truth(result) if ground_truth is None else ground_truth
    )
    return {
        "task_id": result.get("task_id"),
        "domain": result.get("task", result.get("domain")),
        "conversation": _conversation_turns(result.get("messages")),
        "ground_truth": effective_ground_truth,
    }


def write_compact_log(
    input_path: str | Path, output_path: str | Path | None = None
) -> Path:
    """Convert an existing rich result JSONL into its compact companion view."""

    source = Path(input_path)
    destination = Path(output_path) if output_path else compact_output_path(source)
    if source.resolve() == destination.resolve():
        raise ValueError("compact output must differ from the rich result path")
    rows = read_jsonl(source)
    write_jsonl(destination, (compact_trajectory(row) for row in rows))
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    destination = write_compact_log(args.input, args.output)
    print(destination)


if __name__ == "__main__":
    main()
