"""Deterministic final-number extraction shared by Math evaluators."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation


_DECIMAL_PATTERN = r"-?\$?\s*\d[\d,]*(?:\.\d+)?"
_NUMBER_PATTERN = rf"{_DECIMAL_PATTERN}(?:\s*/\s*{_DECIMAL_PATTERN})?"


def _prepare_math_text(text: str) -> str:
    """Normalize common display-only LaTeX without changing the answer value."""

    value = text.replace("−", "-").replace(r"\$", "$")
    value = re.sub(r"(?<!\d)–(?=\d)", "-", value)
    value = re.sub(r"(?<=\d)\{,\}(?=\d)", ",", value)
    value = re.sub(r"(?<=\d)\\,(?=\d)", "", value)
    def mixed_fraction(match: re.Match) -> str:
        whole, numerator, denominator = map(int, match.groups())
        sign = -1 if match[1].startswith("-") else 1
        return f"{whole * denominator + sign * numerator}/{denominator}"
    value = re.sub(
        r"(?<![\w.])(-?\d+)\s*\\(?:d?frac)\s*\{(\d+)\}\s*\{(\d+)\}",
        mixed_fraction, value,
    )
    value = re.sub(
        r"(?<![\w./])(-?\d+)[ \t]+(?:and[ \t]+)?(\d+)[ \t]*/[ \t]*(\d+)(?![\w/])",
        mixed_fraction, value,
    )
    value = re.sub(
        rf"\\(?:d?frac)\s*\{{({_DECIMAL_PATTERN})\}}\s*\{{({_DECIMAL_PATTERN})\}}",
        r"\1/\2",
        value,
    )
    for _ in range(3):
        unwrapped = re.sub(
            r"\\(?:text|mathrm|operatorname)\s*\{([^{}]*)\}",
            r"\1",
            value,
        )
        if unwrapped == value:
            break
        value = unwrapped
    return value


def _boxed_contents(text: str) -> list[str]:
    """Return balanced ``\\boxed{...}`` bodies, including nested LaTeX braces."""

    contents: list[str] = []
    for match in re.finditer(r"\\boxed\s*\{", text):
        depth = 1
        start = match.end()
        for index in range(start, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    contents.append(text[start:index])
                    break
    return contents


def _mixed_duration_minutes(text: str) -> str | None:
    matches = list(
        re.finditer(
            r"(-?\d+(?:\.\d+)?)\s*hours?\s*(?:and\s*)?"
            r"(\d+(?:\.\d+)?)\s*minutes?",
            text,
            flags=re.IGNORECASE,
        )
    )
    if not matches:
        return None
    match = matches[-1]
    value = Decimal(match.group(1)) * 60 + Decimal(match.group(2))
    return normalize_math_number(str(value))


def _last_pattern_number(text: str, pattern: str) -> str | None:
    matches = re.findall(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    if not matches:
        return None
    value = matches[-1]
    if isinstance(value, tuple):
        value = next((part for part in value if part), "")
    return str(value).strip()


def _final_answer_section(text: str) -> str | None:
    markers = list(
        re.finditer(
            r"(?:to[ \t]+recap[ \t]+(?:the[ \t]+)?)?final[ \t]+answer"
            r"(?:[ \t]*\([^\n)]*\)|[ \t]+to[ \t]+your[ \t]+question)?[ \t]*:?",
            text,
            flags=re.IGNORECASE,
        )
    )
    markers = [m for m in markers if not re.search(
        r"\bnot\s+(?:(?:the|a)\s+)?$", text[max(0, m.start()-20):m.start()], re.I
    )]
    if not markers:
        return None
    section = text[markers[-1].end() :]
    section = re.split(
        r"(?im)^[ \t]*(?:#{1,6}[ \t]+|\**[ \t]*(?:check|verification)\b)",
        section,
        maxsplit=1,
    )[0]
    return section


def _asserted_duration(text: str) -> tuple[bool, str | None]:
    """Read a duration result, without treating later entity counts as answers."""
    plain = text.replace("**", "").replace("__", "")
    units = r"(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?)"
    results = list(re.finditer(
        rf"\b(?:lasts?|takes?)\s+(?:[A-Za-z']+\s+){{0,3}}"
        rf"(?P<number>{_NUMBER_PATTERN})\s*(?P<unit>{units})\b",
        plain, flags=re.IGNORECASE,
    ))
    if not results:
        return False, None
    # Multiple alternatives or mixed units require interpretation, not a guess.
    durations = [*results, *re.finditer(
        rf"\b(?:or|and|otherwise)\s+(?P<number>{_NUMBER_PATTERN})\s*(?P<unit>{units})\b",
        plain, flags=re.IGNORECASE,
    )]
    quantities = {
        (normalize_math_number(m["number"]), m["unit"].lower().rstrip("s"))
        for m in durations
    }
    if len(quantities) != 1 or re.search(r"\b(?:at least|at most|between)\b", plain, re.I):
        return True, None
    return True, results[-1]["number"].strip()


def extract_math_answer(text: str) -> str | None:
    """Extract an asserted final number instead of trailing contextual counts."""

    value = _prepare_math_text(text.rsplit("</think>", 1)[-1]).strip()
    if not value:
        return None
    answer = _last_pattern_number(
        value, rf"(?m)^[ \t]*####[ \t]+({_NUMBER_PATTERN})[ \t]*$"
    )
    if answer is not None:
        return answer

    final_section = _final_answer_section(value)
    boxed = _boxed_contents(final_section if final_section is not None else value)
    if boxed:
        scalar = boxed[-1].rsplit("=", 1)[-1].strip().lstrip("+")
        if re.search(r"[+*<>]|\\sqrt|\d\s*[xyz]\b", scalar):
            return None
        if re.search(r"\bor\b", scalar, re.I) and len(re.findall(_NUMBER_PATTERN, scalar)) > 1:
            return None
        numbers = re.findall(_NUMBER_PATTERN, scalar)
        if numbers:
            return numbers[-1].strip()

    if final_section is not None:
        if re.search(r"\b(?:cannot|can't)\s+(?:be determined|give a single|determine)\b", final_section, re.I):
            return None
        matched, duration = _asserted_duration(final_section)
        if matched:
            return duration
        paragraphs = [p for p in re.split(r"\n\s*\n", final_section)
                      if re.findall(_NUMBER_PATTERN, p)]
        answer_paragraph = paragraphs[0] if paragraphs else final_section
        # A labelled total outranks the constituent amounts in a result list.
        total_lines = [line for line in final_section.splitlines()
                       if re.search(r"^[ \t>*-]*\**(?:grand[ \t]+)?total\b[^\n]*:", line, re.I)]
        if total_lines:
            numbers = re.findall(_NUMBER_PATTERN, total_lines[-1].split(":", 1)[1])
            if len(numbers) == 1:
                return numbers[0].strip()
        plain_paragraph = answer_paragraph.replace("**", "")
        result_clauses = re.findall(
            rf"\b(?:receives?|pays?|paid|costs?|spent|saves?|refund of)\s+({_NUMBER_PATTERN})"
            rf"|\bis\s+({_NUMBER_PATTERN})\s+(?:cheaper|less|more)\b",
            plain_paragraph, re.I,
        )
        result_values = {next(v for v in values if v).strip() for values in result_clauses}
        bold_numbers = {n.strip() for span in re.findall(r"\*\*([^*]+)\*\*", answer_paragraph)
                        for n in re.findall(_NUMBER_PATTERN, span)}
        if len(result_values) == 1 and result_values.issubset(bold_numbers):
            return result_values.pop()
        if (re.match(r"^[\W_]*(?:yes|no)\b", answer_paragraph, re.I)
                and len(re.findall(_NUMBER_PATTERN, answer_paragraph)) > 1):
            return None
        for span in re.findall(r"\*\*([^*]+)\*\*", answer_paragraph):
            numbers = re.findall(_NUMBER_PATTERN, span)
            if len(numbers) == 1:
                return numbers[0].strip()
            if numbers:
                break
        lines = [line.strip() for line in final_section.splitlines() if line.strip()]
        if lines and re.match(r"^[-*]\s+", lines[0]):
            numbers = re.findall(_NUMBER_PATTERN, lines[0])
            if numbers:
                return numbers[0].strip()
        numbers = re.findall(_NUMBER_PATTERN, final_section)
        if numbers:
            return numbers[-1].strip()

    answer_clauses = re.findall(
        r"(?:the[ \t]+)?(?:final[ \t]+)?answer[ \t]*(?:is|=|:)[ \t]*([^\n]*)",
        value,
        flags=re.IGNORECASE,
    )
    if answer_clauses:
        matched, duration = _asserted_duration(answer_clauses[-1])
        if matched:
            return duration
        numbers = re.findall(_NUMBER_PATTERN, answer_clauses[-1])
        if numbers:
            return numbers[-1].strip()

    abstains = re.search(
        r"(?:do not have|don't have|can(?:not|'t) provide|unable to|"
        r"please provide|without (?:specific|more|additional)|"
        r"need more (?:information|details))",
        value,
        flags=re.IGNORECASE,
    )
    asserted_conclusion = re.search(
        rf"(?:therefore|thus|so)[^\n]*{_NUMBER_PATTERN}",
        value,
        flags=re.IGNORECASE,
    )
    if abstains and not asserted_conclusion:
        return None

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", value) if part.strip()]
    if paragraphs:
        conclusion = paragraphs[-1]
        matched, duration = _asserted_duration(conclusion)
        if matched:
            return duration
        for span in reversed(re.findall(r"\*\*([^*]+)\*\*", conclusion[-500:], flags=re.DOTALL)):
            numbers = re.findall(_NUMBER_PATTERN, span)
            if numbers:
                return numbers[-1].strip()
        matches = list(re.finditer(_NUMBER_PATTERN, conclusion))
        if matches:
            non_hyphenated = [
                match
                for match in matches
                if not conclusion[match.end() :].lstrip().startswith("-")
            ]
            return (non_hyphenated or matches)[-1].group(0).strip()

    asserted = re.findall(
        r"(?:^|(?<=[.!?\n]))\s*(?:so|therefore|thus)[,:]?\s*([^\n]+)",
        value,
        flags=re.IGNORECASE,
    )
    if asserted:
        clause = asserted[-1]
        if "=" in clause:
            clause = clause.rsplit("=", 1)[-1]
        else:
            copulas = list(
                re.finditer(r"\b(?:is|equals)\b", clause, flags=re.IGNORECASE)
            )
            if copulas:
                clause = clause[copulas[-1].end() :]
        numbers = re.findall(_NUMBER_PATTERN, clause)
        if numbers:
            return numbers[0].strip()

    numbers = re.findall(_NUMBER_PATTERN, value)
    return numbers[-1].strip() if numbers else None


def normalize_math_number(value: str | None) -> str | None:
    """Canonicalize an extracted decimal without lossy character stripping."""

    if value is None:
        return None
    cleaned = _prepare_math_text(value).replace(",", "").replace("$", "").strip()
    try:
        if "/" in cleaned:
            numerator, denominator = cleaned.split("/", 1)
            divisor = Decimal(denominator.strip())
            if not divisor.is_finite() or divisor == 0:
                return None
            number = Decimal(numerator.strip()) / divisor
        else:
            number = Decimal(cleaned)
    except InvalidOperation:
        return None
    if not number.is_finite():
        return None
    if number == 0:
        return "0"
    return format(number.normalize(), "f")


def normalize_math_response(text: str, *, reference_text: str | None = None) -> str | None:
    """Normalize a response, including explicit hour/minute equivalence when relevant."""

    prepared = _prepare_math_text(text)
    if reference_text and re.search(r"\bminutes?\b", reference_text, flags=re.IGNORECASE):
        boxed = _boxed_contents(prepared)
        sections = boxed[-1:] if boxed else []
        final_section = _final_answer_section(prepared)
        if final_section is not None:
            sections.append(final_section)
        paragraphs = [
            part.strip()
            for part in re.split(r"\n\s*\n", prepared)
            if part.strip()
        ]
        if paragraphs:
            sections.append(paragraphs[-1])
        for section in sections:
            mixed = _mixed_duration_minutes(section)
            if mixed is not None:
                return mixed
    return normalize_math_number(extract_math_answer(prepared))
