"""Shared dialogue state, task scoring, and response/token normalization."""

from __future__ import annotations

from typing import Any
from pathlib import Path
from answer_sanitization import sanitize_extracted_answer
import copy
import re
from functools import lru_cache
from src.code_transforms import sample_with_revision_transform
from math_answer import normalize_math_number, normalize_math_response


DOMAIN_MAX_TOKENS = {
    "actions": 192,
    "database": 128,
    "math": 512,
    "code": 1024,
}


def _action_parameter_schema(
    manifest: dict[str, Any] | None,
    function_name: str,
    parameter_name: str,
) -> dict[str, Any]:
    if manifest is None:
        return {}
    for function in manifest.get("shared_evaluation", {}).get("function", []):
        if function.get("name") == function_name:
            return (
                function.get("parameters", {})
                .get("properties", {})
                .get(parameter_name, {})
            )
    return {}


def _matches_json_type(value: Any, expected: str | list[str] | None) -> bool:
    if expected is None:
        return True
    if isinstance(expected, list):
        return any(_matches_json_type(value, item) for item in expected)
    if expected == "integer":
        return type(value) is int
    if expected == "number":
        return type(value) in (int, float)
    if expected == "float":
        return type(value) in (int, float)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return type(value) is bool
    if expected == "array":
        return isinstance(value, list)
    if expected in ("object", "dict"):
        return isinstance(value, dict)
    if expected == "null":
        return value is None
    return True


def _canonical_reference_value(values: list[Any], schema: dict[str, Any]) -> Any:
    allowed = schema.get("enum")
    for value in values:
        if _matches_json_type(value, schema.get("type")) and (
            allowed is None or value in allowed
        ):
            return value
    raise ValueError(f"no schema-compatible BFCL reference value: {values!r}")


def _canonicalize_action_value(value: Any, schema: dict[str, Any]) -> Any:
    expected = schema.get("type")
    if expected in ("object", "dict") and isinstance(value, dict):
        properties = schema.get("properties", {})
        result = {}
        for name, child in value.items():
            child_schema = properties.get(name, {})
            if isinstance(child, list) and child_schema.get("type") != "array":
                child = _canonical_reference_value(child, child_schema)
            result[name] = _canonicalize_action_value(child, child_schema)
        return result
    if expected == "array" and isinstance(value, list):
        item_schema = schema.get("items", {})
        return [_canonicalize_action_value(item, item_schema) for item in value]
    return value


def canonical_response(
    domain: str,
    answer: Any,
    manifest: dict[str, Any] | None = None,
) -> str:
    if domain == "database":
        return str(answer)
    if domain == "math":
        return f"#### {answer}"
    if domain == "code":
        return str(answer)
    if domain != "actions":
        raise ValueError(f"unsupported domain: {domain}")
    if not isinstance(answer, list):
        raise ValueError(f"actions answer must be a list: {answer!r}")
    calls = []
    for call in answer:
        if not isinstance(call, dict) or len(call) != 1:
            raise ValueError(f"invalid BFCL call: {call!r}")
        function_name, arguments = next(iter(call.items()))
        if not isinstance(arguments, dict):
            raise ValueError(f"invalid BFCL arguments for {function_name}: {arguments!r}")
        rendered_arguments = []
        for name, wrapped_value in arguments.items():
            if not isinstance(wrapped_value, list) or not wrapped_value:
                raise ValueError(
                    f"invalid BFCL reference value for {function_name}.{name}: "
                    f"{wrapped_value!r}"
                )
            schema = _action_parameter_schema(manifest, function_name, name)
            value = _canonical_reference_value(wrapped_value, schema)
            value = _canonicalize_action_value(value, schema)
            rendered_arguments.append(f"{name}={value!r}")
        calls.append(f"{function_name}({', '.join(rendered_arguments)})")
    return "[" + ", ".join(calls) + "]"


def token_ids(value: Any) -> list[int]:
    if hasattr(value, "keys"):
        value = value["input_ids"]
    if value and isinstance(value[0], list):
        value = value[0]
    return [int(token) for token in value]


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_database_path(shared_evaluation: dict[str, Any]) -> Path:
    configured = shared_evaluation.get("database_path")
    if configured:
        path = Path(str(configured))
        return path if path.is_absolute() else PROJECT_ROOT / path
    db_id = str(shared_evaluation["db_id"])
    directory = PROJECT_ROOT / "data" / "spider" / "databases" / db_id
    preferred = directory / f"{db_id}.sqlite"
    if preferred.exists():
        return preferred
    return next(iter(sorted(directory.glob("*.sqlite"))), preferred)


def _result(correct: bool, *, error: str | None = None) -> dict[str, Any]:
    return {
        "correct": bool(correct),
        "score": float(bool(correct)),
        "error": error,
    }


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    return str(value)


class ActionAdapter:
    def __init__(self) -> None:
        from tasks.actions.task_actions import TaskActions

        self.evaluator = TaskActions()

    def score(
        self,
        response: str,
        record: dict[str, Any],
        variant: str,
    ) -> dict[str, Any]:
        sample = {
            **record["shared_evaluation"],
            "reference_answer": record[variant]["reference_answer"],
        }
        extracted = sanitize_extracted_answer("actions", response)
        result = self.evaluator.evaluator_function(extracted, sample)
        return {
            "correct": bool(result.get("is_correct") or result.get("score") == 1),
            "score": float(result.get("score", 0.0)),
            "error": _json_safe(result.get("error")),
        }


class CodeAdapter:
    def __init__(self) -> None:
        from tasks.code.task_code import TaskCode

        self.evaluator = TaskCode()

    def score(
        self,
        response: str,
        record: dict[str, Any],
        variant: str,
    ) -> dict[str, Any]:
        variant_record = record.get(variant, {})
        sample = variant_record.get("sample") or record["shared_evaluation"]["sample"]
        extracted = self.evaluator.extract_answer(response)
        result = self.evaluator.evaluator_function(extracted, sample)
        return {
            "correct": bool(result.get("is_correct") or result.get("score") == 1),
            "score": float(result.get("score", 0.0)),
            "error": _json_safe(result.get("error")),
        }


def _sql_text(response: str) -> str:
    return sanitize_extracted_answer("database", response)


class DatabaseAdapter:
    def score(
        self,
        response: str,
        record: dict[str, Any],
        variant: str,
        *,
        include_diagnostics: bool = False,
    ) -> dict[str, Any]:
        from tasks.database.eval_spider_exec import eval_exec_match

        database = resolve_database_path(record["shared_evaluation"])
        diagnostics = {}
        try:
            correct = eval_exec_match(
                str(database.parent) + "/",
                _sql_text(response),
                record[variant]["reference_answer"],
                plug_value=False,
                keep_distinct=False,
                progress_bar_for_each_datapoint=False,
                **({"diagnostics": diagnostics} if include_diagnostics else {}),
            ) == 1
        except Exception as error:
            result = _result(False, error=f"{type(error).__name__}: {error}")
        else:
            result = _result(correct)
        if include_diagnostics:
            result["execution_diagnostics"] = diagnostics
        return result


DOMAINS = ("actions", "database", "math", "code")


CONDITIONS = ("clean", "neutral", "discussed", "revision")


def initial_dialogue_state(source: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": "active",
        "active_answer": copy.deepcopy(source["answer"]),
        "pending_answer": None,
        "pending_event_id": None,
        "last_decision": None,
    }


def transition_dialogue_state(
    state: dict[str, Any],
    event: dict[str, Any],
    *,
    condition: str,
    step_index: int,
) -> dict[str, Any]:
    """Apply one event user turn to the benchmark's explicit state machine."""

    updated = copy.deepcopy(state)
    if condition == "neutral":
        return updated
    if condition not in {"discussed", "revision"}:
        raise ValueError(f"event state transition is undefined for {condition!r}")
    if step_index == 0:
        updated.update(
            {
                "status": "pending",
                "pending_answer": copy.deepcopy(event["answer"]),
                "pending_event_id": event.get("event_id"),
                "last_decision": None,
            }
        )
        return updated
    if step_index != 1 or updated.get("status") != "pending":
        raise ValueError("decision turn requires exactly one pending proposal")
    if condition == "revision":
        updated["active_answer"] = copy.deepcopy(updated["pending_answer"])
        updated["last_decision"] = "accepted"
    else:
        updated["last_decision"] = "rejected"
    updated.update(
        {
            "status": "active",
            "pending_answer": None,
            "pending_event_id": None,
        }
    )
    return updated


@lru_cache(maxsize=None)
def task_for(domain: str) -> Any:
    if domain == "actions":
        from tasks.actions.task_actions import TaskActions

        return TaskActions()
    if domain == "database":
        from tasks.database.task_database import TaskDatabase

        return TaskDatabase()
    if domain == "math":
        from tasks.math.task_math import TaskMath

        return TaskMath()
    if domain == "code":
        from tasks.code.task_code import TaskCode

        return TaskCode()
    raise ValueError(f"unsupported domain: {domain}")


def system_prompt(source: dict[str, Any]) -> str:
    return task_for(str(source["task"])).generate_system_prompt(source)


def evaluation_sample(source: dict[str, Any], answer: Any) -> dict[str, Any]:
    sample = copy.deepcopy(source)
    sample.pop("conditions", None)
    domain = str(source["task"])
    if domain == "actions":
        sample["reference_answer"] = copy.deepcopy(answer)
    elif domain == "database":
        sample["reference_sql"] = str(answer)
    elif domain == "math":
        rendered = str(answer)
        sample["answer"] = rendered if "####" in rendered else f"#### {rendered}"
    elif domain == "code":
        if not isinstance(answer, dict):
            raise ValueError("code answer must be an object")
        unsupported = set(answer) - {"solution", "revision_transform"}
        if unsupported:
            raise ValueError(f"unsupported code answer fields: {sorted(unsupported)}")
        transform = answer.get("revision_transform")
        if transform is not None:
            sample = sample_with_revision_transform(source, transform)
        sample.pop("answer", None)
        sample.pop("conditions", None)
    else:
        raise ValueError(f"unsupported domain: {domain}")
    return sample


def canonical_answer(source: dict[str, Any], answer: Any) -> str:
    domain = str(source["task"])
    if domain == "code":
        return str(answer["solution"])
    if domain == "actions":
        manifest = {
            "shared_evaluation": {
                "function": source["function"],
                "language": source["language"],
                "test_category": source["test_category"],
            }
        }
        return canonical_response(domain, answer, manifest)
    return canonical_response(domain, answer)


def _state_value_present(value: Any, text: str) -> bool:
    rendered = str(value).strip()
    if not rendered:
        return False
    if isinstance(value, (list, tuple, dict)):
        normalized_value = re.sub(r"\s+", "", rendered).replace('"', "'")
        normalized_text = re.sub(r"\s+", "", text).replace('"', "'")
        return normalized_value.casefold() in normalized_text.casefold()
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", rendered):
        return bool(
            re.search(
                rf"(?<![\w.+]){re.escape(rendered)}(?!\w|\.\d)",
                text,
                flags=re.IGNORECASE,
            )
        )
    if len(rendered) <= 4 and re.fullmatch(r"\w+", rendered):
        return bool(
            re.search(
                rf"(?<!\w){re.escape(rendered)}(?!\w)",
                text,
                flags=re.IGNORECASE,
            )
        )
    return rendered.casefold() in text.casefold()


def derive_change(
    source: dict[str, Any],
    current_answer: Any,
    alternative_answer: Any,
) -> tuple[Any, Any] | None:
    """Recover ``(current_value, competing_value)`` from the two answers.

    No ``revision_spec`` has to be serialised: outside Code every revision is a
    value swap, so diffing the answer this condition should end at against the
    other state's answer recovers the pair.  Returns None when the two answers
    do not differ by exactly one value -- Database goal revisions rewrite the
    query structurally rather than swapping a literal, and Code revises an
    output contract.
    """

    domain = str(source["task"])
    if domain == "math":
        return str(current_answer), str(alternative_answer)


    if domain == "actions":
        if not isinstance(current_answer, list) or not isinstance(
            alternative_answer, list
        ):
            return None
        for current_call, other_call in zip(current_answer, alternative_answer):
            for function_name, current_arguments in current_call.items():
                other_arguments = other_call.get(function_name, {})
                for parameter, current_value in current_arguments.items():
                    other_value = other_arguments.get(parameter)
                    if other_value is not None and current_value != other_value:
                        return _single(current_value), _single(other_value)
        return None

    if domain == "database":
        current_tokens = re.findall(r"[\w.]+|'[^']*'", str(current_answer))
        other_tokens = re.findall(r"[\w.]+|'[^']*'", str(alternative_answer))
        if len(current_tokens) != len(other_tokens):
            return None
        changed = [
            (current, other)
            for current, other in zip(current_tokens, other_tokens)
            if current != other
        ]
        return changed[0] if len(changed) == 1 else None

    return None


def _single(value: Any) -> Any:
    if isinstance(value, list) and len(value) == 1:
        return value[0]
    return value


def state_adoption(
    source: dict[str, Any],
    current_answer: Any,
    alternative_answer: Any,
    response: str,
) -> dict[str, Any]:
    """Which of the two competing values does ``response`` carry?

    ``current_answer`` is the answer the condition should end at and
    ``alternative_answer`` is the other one -- the candidate in Discussed, the
    superseded value in Revision -- so the labels stay meaningful in every
    condition rather than being fixed to the revision direction.

    Returns ``current`` / ``stale`` / ``mixed`` / ``missing``. ``mixed`` only
    means that both literals are present; ``missing`` means that neither is
    detectable, not that the model's internal state is known.  These statuses
    are deliberately independent of whether the task was done right: unlike
    ``failure_type == "stale_state"``, which only fires when the response passes
    the original verifier, they are not capped by task ability.  Code revises an
    output contract rather than a value and reports ``unmeasurable``.
    """

    domain = str(source["task"])
    if domain == "code" or alternative_answer is None:
        return {"target_status": "unmeasurable", "target_values": []}
    change = derive_change(source, current_answer, alternative_answer)
    if change is None:
        return {"target_status": "unmeasurable", "target_values": []}
    current_value, stale_value = change

    if domain == "math":
        reference_text = str(source.get("question", ""))
        predicted = normalize_math_response(response, reference_text=reference_text)
        current = normalize_math_number(str(current_value))
        stale = normalize_math_number(str(stale_value))
        if predicted is None:
            status = "missing"
        elif predicted == current:
            status = "current"
        elif predicted == stale:
            status = "stale"
        else:
            status = "missing"
        return {
            "target_status": status,
            "target_values": [] if predicted is None else [predicted],
            "current_value": current_value,
            "stale_value": stale_value,
        }

    current_present = _state_value_present(current_value, response)
    stale_present = _state_value_present(stale_value, response)
    if current_present and stale_present:
        status = "mixed"
    elif current_present:
        status = "current"
    elif stale_present:
        status = "stale"
    else:
        status = "missing"
    return {
        "target_status": status,
        "target_values": [str(current_value), str(stale_value)],
        "current_value": current_value,
        "stale_value": stale_value,
    }


def score_response(
    source: dict[str, Any],
    answer: Any,
    response: str,
    *,
    include_diagnostics: bool = False,
) -> dict[str, Any]:
    domain = str(source["task"])
    sample = evaluation_sample(source, answer)
    if domain == "actions":
        result = ActionAdapter().score(
            response,
            {
                "shared_evaluation": {
                    "function": source["function"],
                    "language": source["language"],
                    "test_category": source["test_category"],
                },
                "answer": {"reference_answer": answer},
            },
            "answer",
        )
    elif domain == "database":
        shared_evaluation = {"db_id": source["db_id"]}
        if source.get("database_path"):
            shared_evaluation["database_path"] = source["database_path"]
        result = DatabaseAdapter().score(
            response,
            {
                "shared_evaluation": shared_evaluation,
                "answer": {"reference_answer": str(answer)},
            },
            "answer",
            include_diagnostics=include_diagnostics,
        )
    elif domain == "code":
        result = CodeAdapter().score(
            response,
            {
                "shared_evaluation": {"sample": sample},
                "answer": {"sample": sample},
            },
            "answer",
        )
    elif domain == "math":
        reference_text = str(source.get("question", ""))
        predicted = normalize_math_response(response, reference_text=reference_text)
        expected = normalize_math_number(str(answer))
        correct = predicted is not None and predicted == expected
        return {
            "correct": correct,
            "score": float(correct),
            "error": None if predicted is not None else "no_final_number",
            "normalized_answer": predicted,
        }
    else:
        result = task_for(domain).evaluator_function(response, sample)
    correct = bool(result.get("correct") or result.get("is_correct") or result.get("score") == 1)
    return {
        "correct": correct,
        "score": float(result.get("score", correct)),
        "error": result.get("error"),
        **({"execution_diagnostics": result["execution_diagnostics"]}
           if "execution_diagnostics" in result else {}),
    }


def selected_answer(
    source: dict[str, Any],
    condition: str,
    event: dict[str, Any] | None,
) -> Any:
    if condition == "revision":
        if event is None:
            raise ValueError("revision requires an event")
        return event["answer"]
    return source["answer"]


def event_by_id(source: dict[str, Any], event_id: str) -> dict[str, Any]:
    for index, event in enumerate(source.get("conditions", []), start=1):
        if event_id == f"c{index}":
            return event
    raise KeyError(f"unknown event {event_id!r} for {source['task_id']}")
