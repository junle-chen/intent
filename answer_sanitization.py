"""Extract task answers from model responses before verifier scoring."""

from __future__ import annotations

import re


def _strip_reasoning_prefix(answer: str) -> str:
    if "</think>" in answer:
        return answer.rsplit("</think>", 1)[-1].strip()
    return answer.strip()


def _balanced_spans(text: str, opener: str, closer: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = None
    depth = 0
    quote = None
    escaped = False
    for index, char in enumerate(text):
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if depth > 0 and char in ("'", '"'):
            quote = char
        elif char == opener:
            if depth == 0:
                start = index
            depth += 1
        elif char == closer and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                spans.append((start, index + 1))
                start = None
    return spans


def _action_answer(answer: str) -> str:
    for start, end in reversed(_balanced_spans(answer, "[", "]")):
        candidate = answer[start:end].strip()
        if "(" in candidate and ")" in candidate:
            return "[" + candidate[1:-1].strip() + "]"
    return answer.strip()


def _database_answer(answer: str) -> str:
    fenced = re.findall(
        r"```(?:sql)?\s*(.*?)```", answer, flags=re.IGNORECASE | re.DOTALL
    )
    if fenced:
        return fenced[-1].strip()
    sql = re.search(r"\b(WITH|SELECT)\b[\s\S]*?(?:;|$)", answer, flags=re.IGNORECASE)
    if sql:
        return sql.group(0).strip().rstrip(";")
    return answer.strip()


def sanitize_extracted_answer(task_name: str, answer: str) -> str:
    answer = _strip_reasoning_prefix(answer)
    if task_name == "actions":
        return _action_answer(answer)
    if task_name.startswith("database"):
        return _database_answer(answer)
    return answer
