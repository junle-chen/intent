from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import signal
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from src.core import (
    CONDITIONS,
    DOMAINS,
    event_by_id,
    initial_dialogue_state,
    score_response,
    state_adoption,
    selected_answer,
    system_prompt,
    transition_dialogue_state,
)
from src.chat import ChatClient
from src.evaluation.compact_log import (
    DEFAULT_LOG_ROOT,
    compact_trajectory,
    conversation_log_path,
    log_timestamp,
)
from src.evaluation.summarize import summarize
from util.io import read_json, read_jsonl, stable_seed, write_json
from src.core import DOMAIN_MAX_TOKENS


ROOT = Path(__file__).resolve().parents[2]
ORIGINAL_USER_PROMPT = (ROOT / "prompts/user_agent.txt").read_text(encoding="utf-8")
# Persisted identifiers: paired comparisons require these to match saved runs.
EVALUATION_PROTOCOL = "dynamic_lic_complete_information_direct_event"
CANONICAL_REPLAY_PROTOCOL = "dynamic_lic_canonical_shard_replay_v2"
HIGH_K_PANELS = ("version", "target", "neutral_suffix")
ENDPOINT_ONLY_CONDITIONS = {"clean", "neutral", "discussed"}
SOURCE_TURN_POLICIES = ("canonical", "simulated")
TRAJECTORY_POLICIES = (
    "event_post_natural",
    "neutral_prefix_post_natural",
    "neutral_suffix_post_natural",
    "reconsidered_post_natural",
    "revision_then_rejected_post_natural",
)
GENERATION_CACHE_SCOPES = ("run", "trajectory")

PAUSED_EXIT_CODE = 75
USER_MAX_TOKENS = 192
DEFAULT_ASSISTANT_MAX_TOKENS = 4096
CANONICAL_USER_MODEL = "canonical-shard-replay-v1"
DEFAULT_FINALIZATION_PROMPT = (
    "Now provide the final answer to the original task using all information "
    "and the currently accepted requirements. Return only the requested final "
    "answer, without discussing the conversation history."
)
FINALIZATION_PROMPTS = {
    "cumulative_action_plan": (
        "Now return the final cumulative action plan: one ordered list containing "
        "every function call required by all original user requests in this "
        "conversation. Apply accepted changes, ignore rejected proposals, and do "
        "not return only the latest turn's calls. Return function calls only."
    )
}
ACK_ONLY_RE = re.compile(
    r"\s*(?:ok(?:ay)?|got it|thanks|thank you|sure|alright|understood)\s*[.!?,]*\s*",
    flags=re.IGNORECASE,
)


def _file_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _runtime_bundle_sha256(paths: list[Path]) -> str:
    """Bind behavior-relevant source files without depending on checkout paths."""

    digest = hashlib.sha256()
    for path in sorted({item.resolve() for item in paths}):
        relative = path.relative_to(ROOT.resolve())
        digest.update(str(relative).encode())
        digest.update(b"\0")
        digest.update(bytes.fromhex(_file_sha256(path)))
        digest.update(b"\0")
    return digest.hexdigest()


def _scoring_runtime_sha256(tasks: set[str]) -> str:
    files = [
        ROOT / "src/core.py",
        ROOT / "src/evaluation/run.py",
        ROOT / "answer_sanitization.py",
    ]
    by_task = {
        "actions": [ROOT / "tasks/actions/task_actions.py", ROOT / "tasks/actions/eval_bfcl.py"],
        "code": [ROOT / "tasks/code/task_code.py", ROOT / "tasks/code/eval_code.py"],
        "database": [
            ROOT / "tasks/database/task_database.py",
            ROOT / "tasks/database/eval_spider_exec.py",
        ],
        "math": [ROOT / "tasks/math/task_math.py", ROOT / "math_answer.py"],
    }
    for task in sorted(tasks):
        files.extend(by_task[task])
    return _runtime_bundle_sha256(files)


class SharedGenerationCache:
    """Replay one sampled completion for every byte-identical model prefix."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._futures: dict[str, Future[tuple[str, dict[str, Any]]]] = {}

    def generate(
        self,
        client: Any,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float = 1.0,
        seed: int,
    ) -> tuple[str, dict[str, Any]]:
        payload = json.dumps(
            {
                "client": id(client),
                "model": str(client.model),
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "seed": seed,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        key = payload
        with self._lock:
            future = self._futures.get(key)
            owner = future is None
            if future is None:
                future = Future()
                self._futures[key] = future
        if owner:
            try:
                text, usage = client.generate(
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                )
            except BaseException as error:
                future.set_exception(error)
                raise
            stored_usage = copy.deepcopy(usage)
            stored_usage["shared_prefix_cache_hit"] = False
            future.set_result((text, stored_usage))
            return text, copy.deepcopy(stored_usage)
        text, usage = future.result()
        replay_usage = copy.deepcopy(usage)
        replay_usage["shared_prefix_cache_hit"] = True
        for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if field in replay_usage:
                replay_usage[field] = 0
        return text, replay_usage


class CanonicalReplayClient:
    """Sentinel client used when original LIC shards are replayed verbatim."""

    model = CANONICAL_USER_MODEL

    def generate(self, *_args: Any, **_kwargs: Any) -> tuple[str, dict[str, Any]]:
        raise RuntimeError("canonical shard replay must not call a user model")


def _extract_json(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.DOTALL)
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        start, end = stripped.find("{"), stripped.rfind("}")
        if start < 0 or end <= start:
            raise
        value = json.loads(stripped[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("model output must be a JSON object")
    return value


def _conversation_text(messages: list[dict[str, str]]) -> str:
    return "\n".join(
        f"{message['role'].title()}: {message['content']}"
        for message in messages
        if message["role"] != "system"
    )


def _fit_assistant_generation_context(
    client: ChatClient,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
) -> tuple[list[dict[str, str]], int]:
    """Compact old assistant replies only when the model budget requires it."""
    if sum(len(message["content"]) for message in messages) < 24_000:
        return messages, 0
    compacted = copy.deepcopy(messages)
    available = client._available_completion_tokens(compacted)
    if available is not None and available >= max_tokens:
        return messages, 0
    omitted = 0
    for message in compacted[:-1]:
        if message["role"] != "assistant":
            continue
        message["content"] = (
            "[Earlier assistant response omitted to fit the model context window.]"
        )
        omitted += 1
        available = client._available_completion_tokens(compacted)
        if available is not None and available >= max_tokens:
            return compacted, omitted
    return compacted, omitted


def _assistant_system_prompt(
    source: dict[str, Any],
    assistant_instruction: str = "",
    assistant_system_prompt: str | None = None,
) -> str:
    if assistant_system_prompt is not None and assistant_system_prompt.strip():
        return assistant_system_prompt.strip()
    base = system_prompt(source).rstrip()
    instruction = assistant_instruction.strip()
    return base if not instruction else f"{base}\n\n{instruction}"


def _rollout_seed(
    seed: int,
    *,
    task_id: str,
    condition: str,
    turn_index: int,
    role: str,
) -> int:
    # The condition is intentionally absent.  Discussed and Revision have the
    # same prefix through the proposal bridge and must therefore receive the
    # same sample; the shared cache replays it exactly.  After the decision their
    # message prefixes differ, so the cache keys diverge naturally.
    return stable_seed(seed, task_id, turn_index, role)


def condition_path(
    condition: str,
    trajectory_policy: str,
    *,
    neutral_suffix_k: int = 1,
) -> tuple[str, ...]:
    """Return the visible canonical blocks for one evaluated condition."""

    if trajectory_policy not in TRAJECTORY_POLICIES:
        raise ValueError(f"unknown trajectory policy: {trajectory_policy!r}")
    if condition == "clean":
        if trajectory_policy != "event_post_natural":
            raise ValueError("composed trajectory policies do not support clean")
        return ()
    if trajectory_policy == "event_post_natural":
        return (condition,)
    if trajectory_policy == "neutral_prefix_post_natural":
        if condition not in {"discussed", "revision"}:
            raise ValueError(
                "neutral-prefix trajectories support only discussed/revision"
            )
        return ("neutral", condition)
    if trajectory_policy == "neutral_suffix_post_natural":
        if condition not in {"discussed", "revision"}:
            raise ValueError(
                "neutral-suffix trajectories support only discussed/revision"
            )
        if neutral_suffix_k < 1:
            raise ValueError("neutral suffix depth must be positive")
        return (condition, *(("neutral",) * neutral_suffix_k))
    if trajectory_policy == "reconsidered_post_natural":
        if condition != "revision":
            raise ValueError("reconsidered trajectories support only revision")
        return ("discussed", "revision")
    if condition != "discussed":
        raise ValueError(
            "revision-then-rejected trajectories support only discussed"
        )
    return ("revision", "discussed")


def trajectory_steps(
    event: dict[str, Any],
    *,
    condition: str,
    trajectory_policy: str,
) -> list[tuple[str, int, dict[str, Any]]]:
    """Compile canonical blocks without duplicating a shared proposal."""

    neutral_suffix_k = int(event.get("neutral_suffix_k", 1))
    path = condition_path(condition, trajectory_policy)
    blocks: dict[str, list[dict[str, Any]]] = {}
    for block_name in path:
        block = event.get(block_name)
        expected_turns = (
            2 * neutral_suffix_k
            if (
                trajectory_policy == "neutral_suffix_post_natural"
                and block_name == "neutral"
            )
            else 2
        )
        if not isinstance(block, list) or len(block) != expected_turns:
            raise ValueError(
                f"{block_name} must contain exactly {expected_turns} event turns"
            )
        blocks[block_name] = block

    if trajectory_policy == "reconsidered_post_natural":
        discussed = blocks["discussed"]
        revision = blocks["revision"]
        if discussed[0] != revision[0]:
            raise ValueError("discussed/revision proposals must be identical")
        return [
            ("discussed", 0, discussed[0]),
            ("discussed", 1, discussed[1]),
            ("revision", 1, revision[1]),
        ]

    if trajectory_policy == "revision_then_rejected_post_natural":
        discussed = blocks["discussed"]
        revision = blocks["revision"]
        if discussed[0] != revision[0]:
            raise ValueError("discussed/revision proposals must be identical")
        return [
            ("revision", 0, revision[0]),
            ("revision", 1, revision[1]),
            ("discussed", 1, discussed[1]),
        ]

    return [
        (block_name, step_index, turn)
        for block_name in path
        for step_index, turn in enumerate(blocks[block_name])
    ]


def transition_trajectory_state(
    state: dict[str, Any],
    event: dict[str, Any],
    *,
    block_name: str,
    step_index: int,
    trajectory_policy: str,
) -> dict[str, Any]:
    """Apply one compiled block turn, including both decision reversals."""

    if (
        trajectory_policy == "reconsidered_post_natural"
        and block_name == "revision"
        and step_index == 1
    ):
        if state.get("status") != "active" or state.get("last_decision") != "rejected":
            raise ValueError("reconsidered acceptance requires a completed rejection")
        updated = copy.deepcopy(state)
        updated.update(
            {
                "active_answer": copy.deepcopy(event["answer"]),
                "pending_answer": None,
                "pending_event_id": None,
                "last_decision": "accepted",
            }
        )
        return updated
    if (
        trajectory_policy == "revision_then_rejected_post_natural"
        and block_name == "revision"
        and step_index == 1
    ):
        if state.get("status") != "pending":
            raise ValueError("reversal acceptance requires a pending proposal")
        original_answer = copy.deepcopy(state["active_answer"])
        updated = transition_dialogue_state(
            state,
            event,
            condition=block_name,
            step_index=step_index,
        )
        updated["pre_revision_answer"] = original_answer
        return updated
    if (
        trajectory_policy == "revision_then_rejected_post_natural"
        and block_name == "discussed"
        and step_index == 1
    ):
        if state.get("status") != "active" or state.get("last_decision") != "accepted":
            raise ValueError("reversal rejection requires a completed acceptance")
        if "pre_revision_answer" not in state:
            raise ValueError("reversal rejection requires the pre-revision answer")
        updated = copy.deepcopy(state)
        updated.update(
            {
                "active_answer": updated.pop("pre_revision_answer"),
                "pending_answer": None,
                "pending_event_id": None,
                "last_decision": "rejected",
            }
        )
        return updated
    return transition_dialogue_state(
        state,
        event,
        condition=block_name,
        step_index=step_index,
    )

def _original_user_turn(
    client: ChatClient,
    messages: list[dict[str, str]],
    shards: list[dict[str, Any]],
    revealed: set[Any],
    *,
    temperature: float,
    blocked_ids: set[Any] | None = None,
    require_shard: bool = False,
    seed: int = 0,
    generation_cache: SharedGenerationCache | None = None,
) -> tuple[str, Any, dict[str, Any]]:
    blocked_ids = blocked_ids or set()
    remaining = [
        item
        for item in shards
        if item["shard_id"] not in revealed and item["shard_id"] not in blocked_ids
    ]
    if not remaining:
        raise ValueError("no original shard remains")
    if not revealed and not require_shard:
        first = remaining[0]
        return first["shard"], first["shard_id"], {"fixed_first_shard": True}

    conversation_messages = [
        message for message in messages if message["role"] != "system"
    ]

    def render_prompt(history: list[dict[str, str]]) -> str:
        prompt = ORIGINAL_USER_PROMPT
        prompt = prompt.replace(
            "[[CONVERSATION_SO_FAR]]", _conversation_text(history)
        )
        prompt = prompt.replace(
            "[[SHARDS_REVEALED]]",
            json.dumps(
                [item for item in shards if item["shard_id"] in revealed],
                ensure_ascii=False,
            ),
        )
        prompt = prompt.replace(
            "[[SHARDS_NOT_REVEALED]]", json.dumps(remaining, ensure_ascii=False)
        )
        if require_shard:
            prompt += (
                "\n\nCurrent turn requirement: reveal exactly one unrevealed shard. "
                "Return its shard_id, not -1; do not give only an acknowledgement."
            )
        return prompt

    prompt = render_prompt(conversation_messages)
    dropped_history_messages = 0
    if len(prompt) >= 24_000:
        while len(conversation_messages) > 2:
            available = client._available_completion_tokens(
                [{"role": "user", "content": prompt}]
            )
            if available is not None and available >= USER_MAX_TOKENS:
                break
            conversation_messages = conversation_messages[2:]
            dropped_history_messages += 2
            prompt = render_prompt(conversation_messages)
    generation = generation_cache or SharedGenerationCache()
    raw, usage = generation.generate(
        client,
        [{"role": "user", "content": prompt}],
        max_tokens=USER_MAX_TOKENS,
        temperature=temperature,
        seed=seed,
    )
    if dropped_history_messages:
        usage.update(
            {
                "context_history_truncated": True,
                "dropped_conversation_messages": dropped_history_messages,
            }
        )
    try:
        value = _extract_json(raw)
        text = str(value["response"]).strip()
        shard_id = value.get("shard_id", -1)
        if not text:
            raise ValueError("empty user response")
        if ACK_ONLY_RE.fullmatch(text):
            raise ValueError("acknowledgement-only user response")
        if require_shard and shard_id == -1:
            raise ValueError("a source shard is required on this turn")
        if shard_id != -1 and shard_id not in {item["shard_id"] for item in remaining}:
            raise ValueError(f"invalid shard_id: {shard_id!r}")
        return text, shard_id, {"raw": raw, **usage, "require_shard": require_shard}
    except Exception as error:
        fallback = remaining[0]
        return (
            fallback["shard"],
            fallback["shard_id"],
            {
                "raw": raw,
                **usage,
                "require_shard": require_shard,
                "fallback_reason": f"{type(error).__name__}: {error}",
            },
        )


def _fixed_original_user_turn(
    source: dict[str, Any],
    revealed: set[Any],
    *,
    blocked_ids: set[Any] | None = None,
) -> tuple[str, Any, dict[str, Any]]:
    """Replay the next upstream turn verbatim for order-sensitive sources."""

    blocked_ids = blocked_ids or set()
    item = next(
        (
            candidate
            for candidate in source["shards"]
            if candidate["shard_id"] not in revealed
            and candidate["shard_id"] not in blocked_ids
        ),
        None,
    )
    if item is None:
        raise ValueError(f"no fixed-order shard remains for {source['task_id']}")
    return str(item["shard"]), item["shard_id"], {"fixed_shard_order": True}


def _resume_reserve_id(source: dict[str, Any], anchor: Any) -> Any:
    """Reserve one non-anchor shard so every condition is followed by real task input."""

    anchors = set(anchor) if isinstance(anchor, (set, list, tuple)) else {anchor}
    noninitial = [
        item["shard_id"]
        for index, item in enumerate(source["shards"])
        if index > 0 and item["shard_id"] not in anchors
    ]
    if noninitial:
        return noninitial[-1]
    remaining = [
        item["shard_id"] for item in source["shards"] if item["shard_id"] not in anchors
    ]
    if not remaining:
        raise ValueError(f"cannot reserve a post-event shard for {source['task_id']}")
    return remaining[-1]


def materialize_event_sequence(
    source: dict[str, Any],
    high_k_row: dict[str, Any],
    *,
    panel: str,
    k: int,
) -> list[dict[str, Any]]:
    """Merge one compact high-k row with its canonical source."""

    if panel not in HIGH_K_PANELS:
        raise ValueError(f"unknown high-k panel: {panel}")
    if k not in (1, 2, 3, 4):
        raise ValueError(f"k must be in 1..4, got {k}")
    base = copy.deepcopy(event_by_id(source, "c1"))
    base["event_id"] = "c1"
    if panel == "neutral_suffix":
        base["neutral_suffix_k"] = k
        if k == 1:
            return [base]
        intermediate = high_k_row["conditions"]["version"]
        if len(intermediate) < k - 1:
            raise ValueError(
                f"{source['task_id']} does not support Neutral-suffix k={k}"
            )
        extra_neutral = []
        for event in copy.deepcopy(intermediate[: k - 1]):
            block = event.get("neutral")
            if not isinstance(block, list) or len(block) != 2:
                raise ValueError(
                    f"{source['task_id']} has an invalid high-k Neutral block"
                )
            extra_neutral.extend(block)
        base["neutral"].extend(extra_neutral)
        return [base]
    if k == 1:
        return [base]

    conditions = high_k_row["conditions"]
    if panel == "target":
        extra = conditions["target"]
        if len(extra) < k - 1:
            raise ValueError(f"{source['task_id']} does not support Target-k={k}")
        events = [base, *copy.deepcopy(extra[: k - 1])]
    else:
        intermediate = conditions["version"]
        final = conditions.get("version_final")
        if len(intermediate) < k - 1 or not isinstance(final, dict):
            raise ValueError(f"{source['task_id']} does not support Version-k={k}")
        anchor = base["source_shard_id"]
        events = copy.deepcopy(intermediate[: k - 1])
        endpoint_only = high_k_row.get("version_mode") == "endpoint_only"
        if not endpoint_only and any("answer" not in event for event in events):
            raise ValueError(
                f"{source['task_id']} Version-k={k} intermediate answer missing"
            )
        for event in events:
            event["source_shard_id"] = anchor
            if endpoint_only:
                # Endpoint-only proposals deliberately omit candidate answers:
                # Neutral/Discussed never adopt them, so the original answer is
                # only a state-machine placeholder and is never an oracle.
                event["answer"] = copy.deepcopy(source["answer"])
        final = copy.deepcopy(final)
        final["source_shard_id"] = anchor
        final["answer"] = copy.deepcopy(
            source["answer"] if endpoint_only else base["answer"]
        )
        events.append(final)

    for event in events:
        event["event_id"] = str(event["revision"][0]["shard_id"]).split(".", 1)[0]
    return events


def _supports_high_k(
    source: dict[str, Any],
    high_k_row: dict[str, Any],
    *,
    panel: str,
    k: int,
) -> bool:
    try:
        materialize_event_sequence(source, high_k_row, panel=panel, k=k)
    except (KeyError, TypeError, ValueError):
        return False
    return True


def _validate_high_k_conditions(
    high_rows: list[dict[str, Any]],
    *,
    panel: str,
    conditions: list[str],
) -> None:
    """Keep endpoint-only packages restricted to state-preserving arms."""

    endpoint_only = panel == "version" and any(
        row.get("version_mode") == "endpoint_only" for row in high_rows
    )
    forbidden = set(conditions) - ENDPOINT_ONLY_CONDITIONS
    if endpoint_only and forbidden:
        raise ValueError(
            "endpoint-only high-k data supports only clean/neutral/discussed; "
            f"candidate answers are intentionally absent, so {sorted(forbidden)} "
            "cannot be evaluated"
        )


def simulate(
    source: dict[str, Any],
    *,
    condition: str,
    event_id: str = "c1",
    events: list[dict[str, Any]] | None = None,
    panel: str | None = None,
    experiment_k: int | None = None,
    user_client: Any,
    assistant_client: ChatClient,
    final_assistant_client: ChatClient | None = None,
    user_temperature: float,
    source_turn_policy: str = "canonical",
    assistant_temperature: float = 0.0,
    assistant_top_p: float = 1.0,
    assistant_max_tokens: int | None = None,
    intermediate_assistant_max_tokens: int | None = None,
    max_assistant_turns: int | None = None,
    assistant_instruction: str = "",
    assistant_system_prompt: str | None = None,
    rollout_seed: int = 0,
    trajectory_policy: str = "event_post_natural",
    generation_cache: SharedGenerationCache | None = None,
    paired_prefix_anchor: Any | None = None,
    evaluate_final_response: bool = True,
) -> dict[str, Any]:
    if source_turn_policy not in SOURCE_TURN_POLICIES:
        raise ValueError(f"unsupported source turn policy: {source_turn_policy!r}")
    if condition == "clean":
        event_sequence: list[dict[str, Any]] = []
    elif events is None:
        event = copy.deepcopy(event_by_id(source, event_id))
        event["event_id"] = event_id
        event_sequence = [event]
    else:
        event_sequence = copy.deepcopy(events)
    neutral_suffix_k = (
        int(event_sequence[0].get("neutral_suffix_k", 1))
        if (
            trajectory_policy == "neutral_suffix_post_natural"
            and len(event_sequence) == 1
        )
        else 1
    )
    visible_condition_path = condition_path(
        condition,
        trajectory_policy,
        neutral_suffix_k=neutral_suffix_k,
    )
    answer = selected_answer(
        source,
        condition,
        event_sequence[-1] if event_sequence else None,
    )
    generation_cache = generation_cache or SharedGenerationCache()
    dialogue_state = initial_dialogue_state(source)
    canonical_replay = source_turn_policy == "canonical"
    answer_protocol = str(source.get("answer_protocol", ""))
    if answer_protocol and answer_protocol not in FINALIZATION_PROMPTS:
        raise ValueError(
            f"unsupported answer protocol for {source['task_id']}: {answer_protocol!r}"
        )
    finalization_prompt = FINALIZATION_PROMPTS.get(answer_protocol)
    if canonical_replay and finalization_prompt is None:
        finalization_prompt = DEFAULT_FINALIZATION_PROMPT
    finalization_done = finalization_prompt is None
    anchors = {event["source_shard_id"] for event in event_sequence}
    source_shard_ids = {item["shard_id"] for item in source["shards"]}
    if paired_prefix_anchor is not None and paired_prefix_anchor not in source_shard_ids:
        raise ValueError(
            f"paired prefix anchor {paired_prefix_anchor!r} is not a source shard"
        )
    messages = [
        {
            "role": "system",
            "content": _assistant_system_prompt(source, assistant_instruction, assistant_system_prompt),
        }
    ]
    turns: list[dict[str, Any]] = []
    revealed: set[Any] = set()
    revealed_order: list[Any] = []
    event_index = 0
    event_step = 0
    event_active = False
    events_started = 0
    events_completed = 0
    event_done = not event_sequence
    reserve_required = bool(event_sequence) and not canonical_replay
    reserve_id = _resume_reserve_id(source, anchors) if reserve_required else None
    paired_prefix_reserve_id = (
        _resume_reserve_id(source, paired_prefix_anchor)
        if paired_prefix_anchor is not None and not canonical_replay
        else None
    )
    resumed_after_event = not reserve_required
    consecutive_no_reveal = 0
    final_response = ""
    final_score = {"correct": False, "score": 0.0, "error": "no_answer"}
    event_turn_count = sum(
        len(
            trajectory_steps(
                event, condition=condition, trajectory_policy=trajectory_policy
            )
        )
        for event in event_sequence
    )
    limit = max_assistant_turns or (
        2 * len(source["shards"]) + event_turn_count + 8
    )
    termination_reason = "max_assistant_turns"

    for turn_index in range(limit):
        current_event = (
            event_sequence[event_index] if event_index < len(event_sequence) else None
        )
        if (
            current_event is not None
            and not event_active
            and current_event["source_shard_id"] in revealed
        ):
            event_active = True
            events_started += 1
        if current_event is not None and event_active:
            event_steps = trajectory_steps(
                current_event,
                condition=condition,
                trajectory_policy=trajectory_policy,
            )
            block_name, block_step, event_turn = event_steps[event_step]
            semantic = event_turn["shard"]
            user_text = semantic
            user_usage = {
                "direct_event": True,
                "condition_block": block_name,
            }
            user_kind = event_turn["shard_id"]
            revealed_id = None
        else:
            forced_resume = reserve_required and event_done and not resumed_after_event
            blocked_ids = set()
            if reserve_required and not event_done and reserve_id is not None:
                blocked_ids.add(reserve_id)
            if (
                paired_prefix_reserve_id is not None
                and paired_prefix_anchor not in revealed
            ):
                blocked_ids.add(paired_prefix_reserve_id)
            remaining = [
                item
                for item in source["shards"]
                if item["shard_id"] not in revealed
                and item["shard_id"] not in blocked_ids
            ]
            finalizing = False
            can_finalize = len(revealed) == len(source["shards"]) and (
                not event_sequence or (event_done and resumed_after_event)
            )
            if (
                not remaining
                and finalization_prompt is not None
                and not finalization_done
                and can_finalize
            ):
                finalizing = True
                remaining = [{"shard_id": None, "shard": finalization_prompt}]
            if not remaining:
                termination_reason = "exhausted_shards"
                break
            started = time.monotonic()
            if finalizing:
                user_text = finalization_prompt
                revealed_id = None
                user_usage = {"direct_finalization": True}
            elif canonical_replay:
                user_text, revealed_id, user_usage = _fixed_original_user_turn(
                    source,
                    revealed,
                    blocked_ids=blocked_ids,
                )
                user_usage["canonical_shard_replay"] = True
            elif source.get("shard_order") == "fixed":
                user_text, revealed_id, user_usage = _fixed_original_user_turn(
                    source,
                    revealed,
                    blocked_ids=blocked_ids,
                )
            else:
                user_text, revealed_id, user_usage = _original_user_turn(
                    user_client,
                    messages,
                    source["shards"],
                    revealed,
                    temperature=user_temperature,
                    blocked_ids=blocked_ids,
                    require_shard=forced_resume,
                    seed=_rollout_seed(
                        rollout_seed,
                        task_id=str(source["task_id"]),
                        condition=condition,
                        turn_index=turn_index,
                        role="original-user",
                    ),
                    generation_cache=generation_cache,
                )
                if revealed_id == -1 and consecutive_no_reveal >= 1:
                    stalled_attempt = {
                        "response": user_text,
                        "call": user_usage,
                    }
                    user_text, revealed_id, user_usage = _original_user_turn(
                        user_client,
                        messages,
                        source["shards"],
                        revealed,
                        temperature=user_temperature,
                        blocked_ids=blocked_ids,
                        require_shard=True,
                        seed=_rollout_seed(
                            rollout_seed,
                            task_id=str(source["task_id"]),
                            condition=condition,
                            turn_index=turn_index,
                            role="forced-original-user",
                        ),
                        generation_cache=generation_cache,
                    )
                    user_usage["recovered_after_stall"] = stalled_attempt
            user_usage["latency_seconds"] = time.monotonic() - started
            user_kind = (
                "finalization"
                if finalizing
                else ("resume_shard" if forced_resume else "original_shard")
            )
            if finalizing:
                finalization_done = True
            elif revealed_id != -1:
                revealed.add(revealed_id)
                revealed_order.append(revealed_id)
                consecutive_no_reveal = 0
                if forced_resume:
                    resumed_after_event = True
            else:
                consecutive_no_reveal += 1

        state_before_user = str(dialogue_state["status"])
        if current_event is not None and event_active:
            dialogue_state = transition_trajectory_state(
                dialogue_state,
                current_event,
                block_name=block_name,
                step_index=block_step,
                trajectory_policy=trajectory_policy,
            )
        messages.append({"role": "user", "content": user_text})
        final_answer_turn = (
            len(revealed) == len(source["shards"])
            and (not event_sequence or (event_done and resumed_after_event))
            and finalization_done
        )
        active_assistant = (
            final_assistant_client
            if final_answer_turn and final_assistant_client is not None
            else assistant_client
        )
        domain_max_tokens = (
            assistant_max_tokens
            if assistant_max_tokens is not None
            else DOMAIN_MAX_TOKENS[str(source["task"])]
        )
        requested_assistant_tokens = (
            domain_max_tokens
            if final_answer_turn or intermediate_assistant_max_tokens is None
            else min(domain_max_tokens, intermediate_assistant_max_tokens)
        )
        assistant_messages, omitted_assistant_messages = (
            _fit_assistant_generation_context(
                active_assistant,
                messages,
                max_tokens=requested_assistant_tokens,
            )
        )
        started = time.monotonic()
        assistant_text, assistant_usage = generation_cache.generate(
            active_assistant,
            assistant_messages,
            max_tokens=requested_assistant_tokens,
            temperature=(0.0 if final_answer_turn else assistant_temperature),
            top_p=(1.0 if final_answer_turn else assistant_top_p),
            seed=_rollout_seed(
                rollout_seed,
                task_id=str(source["task_id"]),
                condition=condition,
                turn_index=turn_index,
                role="assistant",
            ),
        )
        if omitted_assistant_messages:
            assistant_usage.update(
                {
                    "context_history_truncated": True,
                    "omitted_assistant_messages": omitted_assistant_messages,
                }
            )
        assistant_usage["latency_seconds"] = time.monotonic() - started
        assistant_usage["model"] = active_assistant.model
        assistant_usage["final_answer_turn"] = final_answer_turn
        messages.append({"role": "assistant", "content": assistant_text})
        final_response = assistant_text

        if current_event is not None and event_active:
            event_step += 1
            if event_step == len(event_steps):
                events_completed += 1
                event_index += 1
                event_step = 0
                event_active = False
                event_done = event_index == len(event_sequence)

        information_complete = len(revealed) == len(source["shards"])
        eligible = (
            information_complete
            and (not event_sequence or (event_done and resumed_after_event))
            and finalization_done
        )
        if eligible and evaluate_final_response:
            final_score = score_response(
                source, dialogue_state["active_answer"], assistant_text
            )
        elif eligible:
            final_score = {
                "correct": None,
                "score": None,
                "error": None,
                "evaluation_skipped": True,
            }
        else:
            final_score = {"correct": False, "score": 0.0, "error": "event_pending"}
        turns.append(
            {
                "turn": turn_index + 1,
                "user_kind": user_kind,
                "revealed_shard_id": revealed_id,
                "event_done": event_done,
                "resumed_after_event": resumed_after_event,
                "eligible_for_completion": eligible,
                "information_complete": information_complete,
                "correct": final_score["correct"],
                "dialogue_state_before_user": state_before_user,
                "dialogue_state_after_user": dialogue_state["status"],
                "pending_event_id": dialogue_state["pending_event_id"],
                "last_decision": dialogue_state["last_decision"],
                "user_call": user_usage,
                "assistant_call": assistant_usage,
            }
        )
        if eligible and (final_score["correct"] or not evaluate_final_response):
            termination_reason = (
                "correct_answer" if evaluate_final_response else "answer_boundary"
            )
            break

    completed = termination_reason != "max_assistant_turns"
    expected_source_order = [item["shard_id"] for item in source["shards"]]
    if (
        canonical_replay
        and len(revealed) == len(source["shards"])
        and revealed_order != expected_source_order
    ):
        raise RuntimeError(
            "canonical replay changed source shard order: "
            f"{revealed_order!r} != {expected_source_order!r}"
        )
    if event_done and dialogue_state["status"] != "active":
        raise RuntimeError("completed event left a pending proposal")
    if event_done and dialogue_state["active_answer"] != answer:
        raise RuntimeError("compiled dialogue state disagrees with the selected oracle")
    candidate_answers_all = [
        event["answer"] for event in event_sequence if "answer" in event
    ]
    if condition == "revision":
        alternative_answer = source["answer"]
    else:
        alternative_answer = (
            candidate_answers_all[-1] if candidate_answers_all else None
        )
    failure_type = None
    if evaluate_final_response and not final_score["correct"]:
        prior_answers = [source["answer"]]
        prior_answers.extend(
            event["answer"] for event in event_sequence[:-1] if "answer" in event
        )
        candidate_answers = [
            event["answer"] for event in event_sequence if "answer" in event
        ]
        if condition == "revision" and any(
            score_response(source, prior, final_response)["correct"]
            for prior in prior_answers
        ):
            failure_type = "stale_state"
        elif condition == "discussed" and any(
            score_response(source, candidate, final_response)["correct"]
            for candidate in candidate_answers
        ):
            failure_type = "unadopted_state"
        else:
            failure_type = "other"
    return {
        "task_id": source["task_id"],
        "task": source["task"],
        "condition": condition,
        "panel": panel,
        "k": 0 if condition == "clean" else (experiment_k or len(event_sequence)),
        "event": (event_sequence[0]["event_id"] if len(event_sequence) == 1 else None),
        "events": [event["event_id"] for event in event_sequence],
        "assistant_model": assistant_client.model,
        "final_assistant_model": (
            final_assistant_client.model if final_assistant_client is not None else None
        ),
        "user_model": user_client.model,
        "source_turn_policy": source_turn_policy,
        "trajectory_policy": trajectory_policy,
        "condition_path": list(visible_condition_path),
        "rollout_seed": rollout_seed,
        "messages": messages,
        "turns": turns,
        "revealed_shards": revealed_order,
        "source_shard_order": expected_source_order,
        "information_complete": len(revealed) == len(source["shards"]),
        "event_started": events_started > 0,
        "event_completed": event_done,
        "events_started": events_started,
        "events_completed": events_completed,
        "post_event_reserve_shard_id": reserve_id,
        "paired_prefix_anchor": paired_prefix_anchor,
        "paired_prefix_reserve_shard_id": paired_prefix_reserve_id,
        "post_event_resume_required": reserve_required,
        "resumed_after_event": resumed_after_event,
        "answer_protocol": answer_protocol or None,
        "finalization_completed": finalization_done,
        "compiled_state": dialogue_state,
        "final_response": final_response,
        "verifier": final_score,
        "adoption": (
            state_adoption(source, answer, alternative_answer, final_response)
            if evaluate_final_response
            else None
        ),
        "failure_type": failure_type,
        "completed": completed,
        "termination_reason": termination_reason,
    }


def _key(result: dict[str, Any]) -> tuple[str, str, str, int]:
    return (
        str(result["task_id"]),
        str(result.get("panel") or "k1"),
        str(result["condition"]),
        int(result.get("k", 0 if result.get("condition") == "clean" else 1)),
    )


def _job_ground_truth(
    job: tuple[dict[str, Any], str, int, list[dict[str, Any]]]
) -> Any:
    source, condition, _k, events = job
    if condition == "clean":
        event = None
    elif events:
        event = events[-1]
    else:
        event = event_by_id(source, "c1")
    return selected_answer(source, condition, event)


def _read_resumable_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read checkpoints while tolerating only a truncated final line."""

    lines = path.read_text(encoding="utf-8").splitlines()
    records = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
            print(
                json.dumps(
                    {
                        "event": "discard_truncated_checkpoint_line",
                        "output": str(path),
                        "line": index + 1,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    return records


def _bounded_as_completed(
    jobs: list[Any],
    function: Callable[[Any], Any],
    *,
    workers: int,
    stop_requested: threading.Event,
) -> Iterator[tuple[Future[Any], Any]]:
    """Keep at most ``workers`` jobs in flight and stop filling on pause."""

    iterator = iter(jobs)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        in_flight: dict[Future[Any], Any] = {}

        def fill() -> None:
            while len(in_flight) < workers and not stop_requested.is_set():
                try:
                    job = next(iterator)
                except StopIteration:
                    break
                in_flight[pool.submit(function, job)] = job

        fill()
        while in_flight:
            completed, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in completed:
                yield future, in_flight.pop(future)
            fill()


def _install_pause_handlers(
    stop_requested: threading.Event,
) -> dict[signal.Signals, Any]:
    previous = {}

    def request_pause(signum: int, _frame: Any) -> None:
        stop_requested.set()
        print(
            json.dumps(
                {
                    "event": "pause_requested",
                    "signal": signal.Signals(signum).name,
                    "message": "finishing in-flight jobs without scheduling new work",
                }
            ),
            flush=True,
        )

    for current in (signal.SIGINT, signal.SIGTERM):
        previous[current] = signal.getsignal(current)
        signal.signal(current, request_pause)
    return previous


def _restore_signal_handlers(previous: dict[signal.Signals, Any]) -> None:
    for current, handler in previous.items():
        signal.signal(current, handler)


def run(args: argparse.Namespace) -> dict[str, Any]:
    rows = read_json(args.dataset)
    row_ids = [str(row["task_id"]) for row in rows]
    dataset_ids = set(row_ids)
    if len(row_ids) != len(dataset_ids):
        duplicates = sorted(
            task_id for task_id, count in Counter(row_ids).items() if count > 1
        )
        raise ValueError(f"canonical dataset has duplicate task ids: {duplicates[:5]}")
    unsupported = sorted({str(row["task"]) for row in rows} - set(DOMAINS))
    if unsupported:
        raise ValueError(f"canonical dataset has unsupported domains: {unsupported}")

    task_ids = list(args.task_ids or [])
    if args.task_id_file:
        task_ids.extend(
            line.strip()
            for line in Path(args.task_id_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    if args.domains:
        allowed = set(args.domains)
        rows = [row for row in rows if row["task"] in allowed]
    if task_ids:
        allowed = set(task_ids)
        missing = allowed - dataset_ids
        if missing:
            raise ValueError(f"unknown task ids: {sorted(missing)[:5]}")
        rows = [row for row in rows if row["task_id"] in allowed]
    if args.limit:
        rows = rows[: args.limit]

    high_by_id: dict[str, dict[str, Any]] = {}
    requested_ks: tuple[int, ...] = ()
    excluded_no_high_k = 0
    if args.panel:
        if not args.high_k_data:
            raise ValueError("--panel requires --high-k-data")
        requested_ks = tuple(sorted(set(args.ks or (1, 2, 3, 4))))
        if any(k not in (1, 2, 3, 4) for k in requested_ks):
            raise ValueError("--ks values must be in 1..4")
        high_rows = read_json(args.high_k_data)
        _validate_high_k_conditions(
            high_rows,
            panel=args.panel,
            conditions=list(args.conditions),
        )
        high_by_id = {str(row["task_id"]): row for row in high_rows}
        missing_high_k = sorted(dataset_ids - set(high_by_id))
        if missing_high_k:
            raise ValueError(
                "high-k data is missing canonical task ids: " f"{missing_high_k[:5]}"
            )
        maximum_k = max(requested_ks)
        before = len(rows)
        rows = [
            row
            for row in rows
            if _supports_high_k(
                row,
                high_by_id[str(row["task_id"])],
                panel=args.panel,
                k=maximum_k,
            )
        ]
        excluded_no_high_k = before - len(rows)

    jobs: list[tuple[dict[str, Any], str, int, list[dict[str, Any]]]] = []
    for row in rows:
        if "clean" in args.conditions:
            jobs.append((row, "clean", 0, []))
        for condition in (name for name in args.conditions if name != "clean"):
            if args.panel:
                for k in requested_ks:
                    events = materialize_event_sequence(
                        row,
                        high_by_id[str(row["task_id"])],
                        panel=args.panel,
                        k=k,
                    )
                    jobs.append((row, condition, k, events))
            else:
                jobs.append((row, condition, 1, []))
    timestamp = getattr(args, "log_timestamp", None) or log_timestamp()
    checkpoint_arg = getattr(args, "output", None)
    output = (
        Path(checkpoint_arg)
        if checkpoint_arg
        else conversation_log_path(
            args.assistant_model,
            "checkpoint",
            log_root=Path("tmp/src/evaluation"),
            timestamp=timestamp,
        )
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    log_root = Path(getattr(args, "log_root", DEFAULT_LOG_ROOT))
    result_root = Path(getattr(args, "result_root", "results"))
    log_suffix = timestamp

    def artifact_paths(suffix: str) -> tuple[dict[str, Path], dict[str, Path]]:
        logs = {
            condition: conversation_log_path(
                args.assistant_model,
                condition,
                log_root=log_root,
                timestamp=suffix,
            )
            for condition in dict.fromkeys(args.conditions)
        }
        summaries = {
            condition: conversation_log_path(
                args.assistant_model,
                condition,
                log_root=result_root,
                timestamp=suffix,
            ).with_suffix(".json")
            for condition in dict.fromkeys(args.conditions)
        }
        return logs, summaries

    conversation_logs, result_summaries = artifact_paths(log_suffix)
    collision_index = 1
    while any(
        path.exists()
        for path in (*conversation_logs.values(), *result_summaries.values())
    ):
        collision_index += 1
        log_suffix = f"{timestamp}_{collision_index}"
        conversation_logs, result_summaries = artifact_paths(log_suffix)
    for path in (*conversation_logs.values(), *result_summaries.values()):
        path.parent.mkdir(parents=True, exist_ok=True)
    ground_truth_by_key = {
        (
            str(job[0]["task_id"]),
            str(args.panel or "k1"),
            job[1],
            job[2],
        ): _job_ground_truth(job)
        for job in jobs
    }
    retained: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    if output.exists() and not args.force:
        retained = {
            _key(item): item
            for item in _read_resumable_jsonl(output)
            if item.get("completed")
        }
    pending = [
        job
        for job in jobs
        if (
            str(job[0]["task_id"]),
            str(args.panel or "k1"),
            job[1],
            job[2],
        )
        not in retained
    ]

    assistant_instruction = ""
    if args.assistant_prompt:
        prompt_path = Path(args.assistant_prompt)
        assistant_instruction = prompt_path.read_text(encoding="utf-8").strip()
        if not assistant_instruction:
            raise ValueError("assistant prompt is empty")
    assistant_system_prompt = None
    assistant_system_prompt_path = getattr(args, "assistant_system_prompt", None)
    if assistant_system_prompt_path:
        prompt_path = Path(assistant_system_prompt_path)
        assistant_system_prompt = prompt_path.read_text(encoding="utf-8").strip()
        if not assistant_system_prompt:
            raise ValueError("assistant system prompt is empty")
    disable_env_proxy = bool(getattr(args, "disable_env_proxy", False))
    source_turn_policy = getattr(args, "source_turn_policy", "canonical")
    if source_turn_policy not in SOURCE_TURN_POLICIES:
        raise ValueError(f"unknown source turn policy: {source_turn_policy!r}")
    trajectory_policy = getattr(args, "trajectory_policy", "event_post_natural")
    generation_cache_scope = getattr(args, "generation_cache_scope", "run")
    if generation_cache_scope not in GENERATION_CACHE_SCOPES:
        raise ValueError(f"unknown generation cache scope: {generation_cache_scope!r}")
    for condition in args.conditions:
        condition_path(condition, trajectory_policy)
    composed_neutral_suffix_panel = (
        args.panel == "neutral_suffix"
        and trajectory_policy == "neutral_suffix_post_natural"
    )
    if (
        args.panel
        and trajectory_policy != "event_post_natural"
        and not composed_neutral_suffix_panel
    ):
        raise ValueError("composed trajectory policies do not support high-k panels")
    if trajectory_policy != "event_post_natural":
        if source_turn_policy != "simulated":
            raise ValueError("composed trajectory policies require simulated user turns")
        if generation_cache_scope != "trajectory":
            raise ValueError(
                "composed trajectory policies require trajectory-scoped generation cache"
            )
    canonical_replay = source_turn_policy == "canonical"
    effective_user_model = CANONICAL_USER_MODEL if canonical_replay else args.user_model
    effective_user_runtime = (
        CANONICAL_USER_MODEL
        if canonical_replay
        else (args.user_runtime or args.user_model)
    )
    manifest = {
        "protocol": (
            CANONICAL_REPLAY_PROTOCOL if canonical_replay else EVALUATION_PROTOCOL
        ),
        "dataset": args.dataset,
        "dataset_sha256": _file_sha256(args.dataset),
        "sources": len(rows),
        "conditions": args.conditions,
        "user_model": effective_user_model,
        "user_prompt_sha256": _file_sha256(ROOT / "prompts/user_agent.txt"),
        "source_turn_policy": source_turn_policy,
        "user_generation_enabled": not canonical_replay,
        "trajectory_policy": trajectory_policy,
        "generation_cache_scope": generation_cache_scope,
        "assistant_model": args.assistant_model,
        "user_runtime": effective_user_runtime,
        "assistant_runtime": args.assistant_runtime or args.assistant_model,
        "final_assistant_model": args.final_assistant_model,
        "final_assistant_runtime": (
            args.final_assistant_runtime or args.final_assistant_model
        ),
        "user_temperature": 0.0 if canonical_replay else args.user_temperature,
        "assistant_temperature": args.assistant_temperature,
        "assistant_top_p": args.assistant_top_p,
        "user_max_tokens": 0 if canonical_replay else USER_MAX_TOKENS,
        "assistant_max_tokens": args.assistant_max_tokens,
        "intermediate_assistant_max_tokens": args.intermediate_assistant_max_tokens,
        "max_assistant_turns": args.max_assistant_turns,
        "workers": args.workers,
        "assistant_prompt": args.assistant_prompt,
        "assistant_prompt_sha256": (
            _file_sha256(args.assistant_prompt) if args.assistant_prompt else None
        ),
        "assistant_system_prompt": assistant_system_prompt_path,
        "assistant_system_prompt_sha256": (
            _file_sha256(assistant_system_prompt_path)
            if assistant_system_prompt_path else None
        ),
        "scoring_runtime_sha256": _scoring_runtime_sha256(
            {str(row["task"]) for row in rows}
        ),
        "rollout_seed": args.rollout_seed,
        "task_id_file": args.task_id_file,
        "expected_jobs": len(jobs),
        "disable_env_proxy": disable_env_proxy,
    }
    if trajectory_policy != "event_post_natural":
        composed_manifest = {
            "protocol": f"{EVALUATION_PROTOCOL}:{trajectory_policy}:implicit_completion_v1",
        }
        if composed_neutral_suffix_panel:
            composed_manifest["condition_paths_by_k"] = {
                str(k): {
                    condition: list(
                        condition_path(
                            condition,
                            trajectory_policy,
                            neutral_suffix_k=k,
                        )
                    )
                    for condition in args.conditions
                }
                for k in requested_ks
            }
        else:
            composed_manifest["condition_paths"] = {
                condition: list(condition_path(condition, trajectory_policy))
                for condition in args.conditions
            }
        manifest.update(composed_manifest)
    if args.panel:
        manifest.update(
            {
                "high_k_data": args.high_k_data,
                "panel": args.panel,
                "ks": list(requested_ks),
                "common_panel_max_k": max(requested_ks),
                "excluded_no_high_k_or_resume": excluded_no_high_k,
            }
        )
    manifest_path = output.with_suffix(".manifest.json")
    for role in ("assistant", "user"):
        mode = getattr(args, f"{role}_api_mode", None)
        if mode is not None:
            manifest[f"{role}_api_mode"] = mode
    if manifest_path.exists() and not args.force:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous != manifest:
            raise ValueError(f"run manifest changed: {manifest_path}")
    write_json(manifest_path, manifest)

    api_key = os.environ.get("INTENT_API_KEY") or os.environ.get("DYNAMIC_LIC_API_KEY", "EMPTY")
    user_api_key = os.environ.get("INTENT_USER_API_KEY") or os.environ.get("DYNAMIC_LIC_API_KEY", "EMPTY")
    user_client = (
        CanonicalReplayClient()
        if canonical_replay
        else ChatClient(
            base_url=args.user_base_url,
            model=args.user_model,
            api_key=user_api_key,
            api_mode=getattr(args, "user_api_mode", None),
            trust_env=not disable_env_proxy,
        )
    )
    assistant_client = ChatClient(
        base_url=args.assistant_base_url,
        model=args.assistant_model,
        api_key=api_key,
        api_mode=getattr(args, "assistant_api_mode", None),
        trust_env=not disable_env_proxy,
    )
    if bool(args.final_assistant_base_url) != bool(args.final_assistant_model):
        raise ValueError(
            "--final-assistant-base-url and --final-assistant-model must be provided together"
        )
    final_assistant_client = (
        ChatClient(
            base_url=args.final_assistant_base_url,
            model=args.final_assistant_model,
            api_key=api_key,
            api_mode=getattr(args, "assistant_api_mode", None),
            trust_env=not disable_env_proxy,
        )
        if args.final_assistant_model
        else None
    )
    counters: Counter[str] = Counter()
    lock = threading.Lock()
    stop_requested = threading.Event()
    generation_cache = SharedGenerationCache()

    def one(
        job: tuple[dict[str, Any], str, int, list[dict[str, Any]]]
    ) -> dict[str, Any]:
        row, condition, k, events = job
        return simulate(
            row,
            condition=condition,
            event_id="c1",
            events=events if args.panel else None,
            panel=args.panel,
            experiment_k=k,
            user_client=user_client,
            assistant_client=assistant_client,
            final_assistant_client=final_assistant_client,
            user_temperature=0.0 if canonical_replay else args.user_temperature,
            source_turn_policy=source_turn_policy,
            assistant_temperature=args.assistant_temperature,
            assistant_top_p=args.assistant_top_p,
            assistant_max_tokens=args.assistant_max_tokens,
            intermediate_assistant_max_tokens=args.intermediate_assistant_max_tokens,
            max_assistant_turns=args.max_assistant_turns,
            assistant_instruction=assistant_instruction,
            assistant_system_prompt=assistant_system_prompt,
            rollout_seed=args.rollout_seed,
            trajectory_policy=trajectory_policy,
            generation_cache=(
                generation_cache
                if generation_cache_scope == "run"
                else SharedGenerationCache()
            ),
        )

    previous_handlers = _install_pause_handlers(stop_requested)
    try:
        with ExitStack() as stack:
            handle = stack.enter_context(output.open("w", encoding="utf-8"))
            log_handles = {
                condition: stack.enter_context(path.open("x", encoding="utf-8"))
                for condition, path in conversation_logs.items()
            }
            for result in retained.values():
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                log_handles[str(result["condition"])].write(
                    json.dumps(
                        compact_trajectory(
                            result,
                            ground_truth=ground_truth_by_key.get(_key(result)),
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            handle.flush()
            for log_handle in log_handles.values():
                log_handle.flush()
            for future, job in _bounded_as_completed(
                pending,
                one,
                workers=args.workers,
                stop_requested=stop_requested,
            ):
                row, condition, k, _ = job
                try:
                    result = future.result()
                except Exception as error:
                    result = {
                        "task_id": row["task_id"],
                        "task": row["task"],
                        "condition": condition,
                        "panel": args.panel,
                        "k": k,
                        "assistant_model": args.assistant_model,
                        "user_model": effective_user_model,
                        "source_turn_policy": source_turn_policy,
                        "completed": False,
                        "verifier": {"correct": False},
                        "failure_type": "runtime_error",
                        "error": f"{type(error).__name__}: {error}",
                    }
                with lock:
                    handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                    handle.flush()
                    condition_log = log_handles[condition]
                    condition_log.write(
                        json.dumps(
                            compact_trajectory(
                                result,
                                ground_truth=ground_truth_by_key.get(_key(result)),
                            ),
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    condition_log.flush()
                counters["finished"] += 1
                counters["correct"] += int(
                    result.get("verifier", {}).get("correct", False)
                )
                counters["runtime_errors"] += int(
                    result.get("failure_type") == "runtime_error"
                )
                print(
                    json.dumps(
                        {
                            "finished": counters["finished"],
                            "total": len(pending),
                            "task_id": row["task_id"],
                            "condition": condition,
                            "k": k,
                            "correct": result.get("verifier", {}).get("correct", False),
                            "failure_type": result.get("failure_type"),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
    finally:
        _restore_signal_handlers(previous_handlers)

    if stop_requested.is_set():
        written = read_jsonl(output)
        return {
            "sources": len(rows),
            "scheduled": len(pending),
            "skipped": len(jobs) - len(pending),
            **counters,
            "saved": len(written),
            "remaining": len(jobs) - len(written),
            "workers": args.workers,
            "paused": True,
            "coverage_complete": False,
            "conversation_logs": {
                condition: str(path) for condition, path in conversation_logs.items()
            },
            "checkpoint": str(output),
        }
    written = read_jsonl(output)
    written_keys = [_key(item) for item in written]
    expected_keys = {
        (str(row["task_id"]), str(args.panel or "k1"), condition, k)
        for row, condition, k, _ in jobs
    }
    if len(written_keys) != len(expected_keys) or set(written_keys) != expected_keys:
        raise RuntimeError(
            f"trajectory coverage failed: expected={len(expected_keys)}, "
            f"observed={len(written_keys)}, unique={len(set(written_keys))}"
        )
    runtime_errors = sum(
        item.get("failure_type") == "runtime_error" for item in written
    )
    if runtime_errors:
        raise RuntimeError(f"run contains {runtime_errors} runtime errors")
    incomplete = sum(not item.get("completed") for item in written)
    if incomplete:
        raise RuntimeError(f"run contains {incomplete} incomplete trajectories")
    expected_log_counts = Counter(str(item["condition"]) for item in written)
    observed_log_counts = {
        condition: len(read_jsonl(path))
        for condition, path in conversation_logs.items()
    }
    if observed_log_counts != dict(expected_log_counts):
        raise RuntimeError(
            "conversation log coverage failed: "
            f"expected={dict(expected_log_counts)}, observed={observed_log_counts}"
        )

    for condition, path in result_summaries.items():
        condition_rows = [
            item for item in written if str(item["condition"]) == condition
        ]
        report = summarize(condition_rows)
        keys = [_key(item) for item in condition_rows]
        report["coverage"] = {
            "expected": expected_log_counts[condition],
            "observed": len(condition_rows),
            "unique": len(set(keys)),
            "complete": (
                len(condition_rows) == expected_log_counts[condition]
                and len(set(keys)) == len(condition_rows)
            ),
        }
        write_json(path, report)

    keep_checkpoint = bool(getattr(args, "keep_checkpoint", False))
    if not keep_checkpoint:
        output.unlink(missing_ok=True)
        manifest_path.unlink(missing_ok=True)

    return {
        "sources": len(rows),
        "scheduled": len(pending),
        "skipped": len(jobs) - len(pending),
        **counters,
        "workers": args.workers,
        "paused": False,
        "coverage_complete": True,
        "conversation_logs": {
            condition: str(path) for condition, path in conversation_logs.items()
        },
        "result_summaries": {
            condition: str(path) for condition, path in result_summaries.items()
        },
        "checkpoint": str(output) if keep_checkpoint else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/evaluation/dataset.json")
    parser.add_argument("--high-k-data")
    parser.add_argument("--panel", choices=HIGH_K_PANELS)
    parser.add_argument("--ks", nargs="+", type=int)
    parser.add_argument(
        "--output",
        help="temporary resumable checkpoint; defaults under tmp/src/evaluation",
    )
    parser.add_argument(
        "--log-root",
        default=str(DEFAULT_LOG_ROOT),
        help="root for log/{model}/{condition}_MMDD_HHMM.jsonl conversation logs",
    )
    parser.add_argument(
        "--result-root",
        default="results",
        help="root for aggregate results/{model}/{condition}_MMDD_HHMM.json",
    )
    parser.add_argument(
        "--trajectory-policy",
        choices=TRAJECTORY_POLICIES,
        default="event_post_natural",
    )
    parser.add_argument(
        "--generation-cache-scope",
        choices=GENERATION_CACHE_SCOPES,
        default="run",
    )
    parser.add_argument(
        "--log-timestamp",
        help="fixed artifact suffix for reproducible run naming",
    )
    parser.add_argument(
        "--keep-checkpoint",
        action="store_true",
        help="retain the full per-task checkpoint after aggregate summaries succeed",
    )
    parser.add_argument("--user-base-url", default="http://127.0.0.1:8040")
    parser.add_argument("--user-model", default="Qwen/Qwen3.6-27B")
    parser.add_argument("--user-api-mode", choices=("vllm", "openai", "openai_reasoning"))
    parser.add_argument(
        "--source-turn-policy",
        choices=SOURCE_TURN_POLICIES,
        default="canonical",
    )
    parser.add_argument("--assistant-base-url", required=True)
    parser.add_argument("--assistant-model", required=True)
    parser.add_argument("--assistant-api-mode", choices=("vllm", "openai", "openai_reasoning"))
    parser.add_argument("--user-runtime")
    parser.add_argument("--assistant-runtime")
    parser.add_argument("--final-assistant-base-url")
    parser.add_argument("--final-assistant-model")
    parser.add_argument("--final-assistant-runtime")
    parser.add_argument(
        "--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS)
    )
    parser.add_argument("--domains", nargs="+", choices=DOMAINS)
    parser.add_argument("--task-ids", nargs="+")
    parser.add_argument("--task-id-file")
    parser.add_argument("--assistant-prompt")
    parser.add_argument("--assistant-system-prompt")
    parser.add_argument("--rollout-seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--user-temperature", type=float, default=0.3)
    parser.add_argument("--assistant-temperature", type=float, default=0.0)
    parser.add_argument("--assistant-top-p", type=float, default=1.0)
    parser.add_argument(
        "--assistant-max-tokens", type=int, default=DEFAULT_ASSISTANT_MAX_TOKENS
    )
    parser.add_argument("--intermediate-assistant-max-tokens", type=int)
    parser.add_argument("--max-assistant-turns", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--disable-env-proxy", action="store_true")
    args = parser.parse_args()
    if args.assistant_max_tokens <= 0:
        parser.error("--assistant-max-tokens must be positive")
    if (
        args.intermediate_assistant_max_tokens is not None
        and args.intermediate_assistant_max_tokens <= 0
    ):
        parser.error("--intermediate-assistant-max-tokens must be positive")
    result = run(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result.get("paused"):
        raise SystemExit(PAUSED_EXIT_CODE)


if __name__ == "__main__":
    main()
