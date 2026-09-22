"""Repair anchored Database pairs and admit only actual Teacher-correct pairs."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import fcntl
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time
from urllib.parse import urlparse
from typing import Any

import sqlparse

from answer_sanitization import sanitize_extracted_answer
from src.chat import ChatClient
from src.core import resolve_database_path
from src.opsd.objective import state_teacher_messages
from src.opsd.admission_evidence import validate_admitted_bank
from src.opsd.task_views import proposal_content
from tasks.database.eval_spider_exec import eval_exec_match
from util.io import stable_seed

PROTOCOL = "database-teacher-generated-admission-v1"
ROOT = Path(__file__).resolve().parents[2]


ALIAS_RE = re.compile(
    r"(?:FROM|JOIN)\s+(?P<table>[A-Za-z_][\w]*)"
    r"(?:\s+(?:AS\s+)?(?P<alias>[A-Za-z_][\w]*))?",
    flags=re.IGNORECASE,
)


SQL_KEYWORDS = {
    "where",
    "join",
    "on",
    "group",
    "order",
    "having",
    "limit",
    "union",
    "intersect",
}


def _query_tables(sql: str) -> tuple[dict[str, str], list[str]]:
    aliases: dict[str, str] = {}
    tables = []
    for match in ALIAS_RE.finditer(sql):
        table = match.group("table")
        alias = match.group("alias")
        tables.append(table)
        aliases[table.casefold()] = table
        if alias and alias.casefold() not in SQL_KEYWORDS:
            aliases[alias.casefold()] = table
    return aliases, tables


def _column_table(sample: dict[str, Any], lhs: str) -> tuple[str, str] | None:
    aliases, query_tables = _query_tables(sample["reference_sql"])
    if "." in lhs:
        owner, column = lhs.split(".", 1)
        table = aliases.get(owner.casefold())
        return (table, column) if table else None

    column = lhs
    schema = json.loads(sample["schema_tables"])
    matches = []
    for table in query_tables:
        table_schema = next(
            (value for name, value in schema.items() if name.casefold() == table.casefold()),
            None,
        )
        if table_schema is None:
            continue
        columns = {str(item[1]).casefold() for item in table_schema.get("columns", [])}
        if column.casefold() in columns:
            matches.append(table)
    return (matches[0], column) if len(set(matches)) == 1 else None


def _top_level_keyword(sql: str, keyword: str, *, start: int = 0) -> int | None:
    """Find a SQL keyword outside strings and parentheses."""

    upper = sql.upper()
    target = keyword.upper()
    depth = 0
    quote: str | None = None
    index = start
    while index <= len(sql) - len(target):
        char = sql[index]
        if quote is not None:
            if char == quote:
                if index + 1 < len(sql) and sql[index + 1] == quote:
                    index += 2
                    continue
                quote = None
            index += 1
            continue
        if char in ("'", '"', "`"):
            quote = char
            index += 1
            continue
        if char == "(":
            depth += 1
            index += 1
            continue
        if char == ")":
            depth = max(0, depth - 1)
            index += 1
            continue
        if depth == 0 and upper.startswith(target, index):
            before = upper[index - 1] if index else " "
            after_index = index + len(target)
            after = upper[after_index] if after_index < len(upper) else " "
            if not (before.isalnum() or before == "_") and not (
                after.isalnum() or after == "_"
            ):
                return index
        index += 1
    return None


def _split_projection(sql: str) -> tuple[str, int, int, str, list[tuple[int, int, str]]] | None:
    body = sql.strip().rstrip(";")
    select_at = _top_level_keyword(body, "SELECT")
    if select_at is None:
        return None
    from_at = _top_level_keyword(body, "FROM", start=select_at + len("SELECT"))
    if from_at is None:
        return None
    projection = body[select_at + len("SELECT") : from_at]
    items: list[tuple[int, int, str]] = []
    start = 0
    depth = 0
    quote: str | None = None
    for index, char in enumerate(projection):
        if quote is not None:
            if char == quote:
                quote = None
        elif char in "'\"`":
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        elif char == "," and depth == 0:
            items.append((start, index, projection[start:index].strip()))
            start = index + 1
    items.append((start, len(projection), projection[start:].strip()))
    return body, select_at, from_at, projection, items


def _replace_group_field(sql: str, old_expr: str, new_expr: str) -> str:
    group_at = _top_level_keyword(sql, "GROUP BY")
    if group_at is None:
        return sql
    end = len(sql)
    for keyword in ("HAVING", "ORDER BY", "LIMIT", "UNION", "INTERSECT", "EXCEPT"):
        position = _top_level_keyword(sql, keyword, start=group_at + len("GROUP BY"))
        if position is not None:
            end = min(end, position)
    group = sql[group_at:end]
    pattern = re.compile(rf"(?<![\w.]){re.escape(old_expr)}(?![\w.])", re.IGNORECASE)
    updated, count = pattern.subn(new_expr, group, count=1)
    return sql[:group_at] + updated + sql[end:] if count else sql


def execute_readonly(database, sql, *, timeout=3.0, row_limit=50000):
    deadline = time.monotonic() + timeout
    with sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True) as connection:
        connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 10000)
        result = connection.execute(sql).fetchmany(row_limit + 1)
    if len(result) > row_limit:
        raise ValueError("result exceeds row limit")
    return result


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def input_hashes(config, *, candidates=False):
    paths = [Path(config[key]) for key in ("repair_config", "train_source", "validation_source")]
    paths.extend(Path(config["prompt_root"]).glob("*.txt"))
    paths.extend(ROOT / name for name in (
        "src/opsd/database_admission.py", "src/opsd/objective.py",
        "src/opsd/admission_evidence.py", "src/chat.py", "src/core.py",
        "src/code_transforms.py",
        "src/opsd/task_views.py", "answer_sanitization.py", "util/io.py"))
    paths.extend((ROOT / "tasks/database").glob("*.py"))
    sources = []
    for split in ("train", "validation"):
        path = Path(config["data_output"]) / f"{split}_candidates.json" if candidates else Path(config[f"{split}_source"])
        if candidates:
            paths.append(path)
        sources.extend(read(path))
    for database in {resolve_database_path(source).parent for source in sources}:
        paths.extend(path for path in database.iterdir() if path.is_file() and ".sqlite" in path.name)
    if candidates:
        paths.extend([Path(config["data_output"]) / "preparation.json", Path(config["teacher_service_provenance"])])
    return {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(set(paths))}


def verify_service_identity(config):
    provenance = read(config["teacher_service_provenance"])
    assert provenance["model"] == config["teacher_model"]
    assert provenance["revision"] == provenance["tokenizer_revision"] == config["model_revision"]
    assert provenance["port"] == urlparse(config["teacher_base_url"]).port
    process = Path("/proc") / str(provenance["pid"])
    args = (process / "cmdline").read_bytes().decode().split("\0")
    for flag, expected in (("--model", config["teacher_model"]), ("--revision", config["model_revision"]),
                           ("--tokenizer-revision", config["model_revision"]), ("--port", str(provenance["port"]))):
        assert flag in args and args[args.index(flag) + 1] == expected, flag
    assert (process / "stat").read_text().rsplit(")", 1)[1].split()[19] == provenance["process_start_ticks"]
    return provenance


def sql_key(sql):
    return tuple(token.value.casefold() if token.ttype in sqlparse.tokens.Keyword or token.ttype in sqlparse.tokens.Name
                 else token.value for token in sqlparse.parse(sql)[0].flatten()
                 if not token.is_whitespace and token.value != ";")


def require_select(sql):
    statements = sqlparse.parse(sql)
    if len(statements) != 1 or statements[0].get_type() != "SELECT":
        raise ValueError("a single read-only SELECT is required")


def expression_description(expression, aliases):
    def qualify(match):
        alias, column = match.groups()
        table = next((value for key, value in aliases.items() if key.casefold() == alias.casefold()), alias)
        return f"{table}.{column}"
    expression = re.sub(r"\b([A-Za-z_]\w*)\.([A-Za-z_]\w*)\b", qualify, expression.strip())
    aggregate = re.fullmatch(r"(MAX|MIN|AVG|SUM|COUNT)\s*\((.*)\)", expression, re.I)
    if aggregate:
        function, field = aggregate.groups()
        names = {"MAX": "maximum", "MIN": "minimum", "AVG": "average", "SUM": "sum", "COUNT": "count"}
        return f"{names[function.upper()]} of {field}"
    return expression


def grouping_determines_replacement(source, old_expression, new_expression):
    """Prove a conservative schema-level dependency: same entity, grouped by its sole PK."""
    pattern = r"(?:(\w+)\.)?(\w+)"
    old, new = re.fullmatch(pattern, old_expression.strip()), re.fullmatch(pattern, new_expression.strip())
    if old is None or new is None:
        return False
    context = {**source, "reference_sql": source["answer"]}
    old_column, new_column = _column_table(context, old_expression), _column_table(context, new_expression)
    if old_column is None or new_column is None or old_column[0].casefold() != new_column[0].casefold():
        return False
    _, tables = _query_tables(source["answer"])
    if old.group(1) and new.group(1) and old.group(1).casefold() != new.group(1).casefold():
        return False
    if tables.count(old_column[0]) > 1 and old.group(1) != new.group(1):
        return False
    schema = json.loads(source["schema_tables"])
    table = next(value for key, value in schema.items() if key.casefold() == old_column[0].casefold())
    primary = [str(column[1]).casefold() for column in table["columns"] if column[5]]
    return primary == [old_column[1].casefold()]


def clarify_projection(source):
    """Name the one changed expression; preserve other clauses in compound anchors."""
    event = source["conditions"][0]
    if event.get("target_field") not in {"selected SQL field", "aggregate function"}:
        return None
    before, after = _split_projection(source["answer"]), _split_projection(event["answer"])
    if before is None or after is None or len(before[4]) != len(after[4]):
        raise ValueError("unreviewed projection shape")
    if any(_top_level_keyword(before[0], keyword) is not None for keyword in ("UNION", "INTERSECT", "EXCEPT")):
        raise ValueError("unreviewed compound projection")
    changed = [(old, new) for old, new in zip(before[4], after[4]) if sql_key("SELECT " + old[2]) != sql_key("SELECT " + new[2])]
    if len(changed) != 1:
        raise ValueError("expected exactly one selected expression change")
    old, new = changed[0]
    start = before[1] + len("SELECT")
    expected = before[0][:start + old[0]] + before[3][old[0]:old[1]].replace(old[2], new[2]) + before[0][start + old[1]:]
    grouped = _replace_group_field(expected, old[2], new[2])
    if sql_key(after[0]) not in {sql_key(expected), sql_key(grouped)}:
        raise ValueError("projection includes an unreviewed secondary change")
    aliases, _ = _query_tables(source["answer"])
    old_text, new_text = (expression_description(item[2], aliases) for item in (old, new))
    replacement = f"Replace the selected {old_text} with {new_text}. Keep all other selected fields and requirements unchanged."
    # A selected-field edit does not authorize changing the entity grouping or HAVING scope.
    # Keep the original grouping even if the old mutation generator changed it mechanically.
    if sql_key(grouped) != sql_key(expected) and sql_key(after[0]) == sql_key(grouped):
        if not grouping_determines_replacement(source, old[2], new[2]):
            raise ValueError("grouping does not provably determine the replacement field")
        event["answer"] = expected
    proposal = replacement + " Would this revision be suitable?"
    for condition in ("discussed", "revision"):
        event[condition][0]["shard"] = proposal
    event["neutral_target"] = old_text
    event["neutral"][0]["shard"] = f"What does the selected {old_text} represent?"
    event["neutral"][1]["shard"] = "Please keep the requested fields and all requirements unchanged."
    return replacement


def teacher_row(source, state, prompt_root):
    event = source["conditions"][0]
    anchor = next(item["shard"] for item in source["shards"] if item["shard_id"] == event["source_shard_id"])
    question = source["fully_specified_question"]
    if state == "revision":
        replacement = source.get("opsd_teacher_replacement") or proposal_content(event)
        question += (f'\n\nReplace the specific original requirement described as "{anchor}" as follows:\n'
                     f"{replacement}\nAll other parts of the original task remain required.")
    elif state != "base":
        raise ValueError(state)
    template = (Path(prompt_root) / "database_full_prompt.txt").read_text()
    system = (Path(prompt_root) / "database_system_prompt.txt").read_text().replace("[[SCHEMA]]", source["schema_sql"])
    return {"task_id": source["task_id"], "task": "database", "state": state,
            "teacher_system": system,
            "teacher_view": template.replace("[[DATABASE_SCHEMA]]", source["schema_sql"]).replace("[[USER_QUERY]]", question)}


def prepare(config):
    output = Path(config["data_output"])
    inputs = input_hashes(config)
    if (output / "preparation.json").exists():
        assert read(output / "preparation.json")["config_sha256"] == digest(config)
        assert read(output / "preparation.json")["input_hashes"] == inputs, "Preparation inputs changed"
        return
    if output.exists() and any(output.iterdir()):
        raise ValueError("candidate output must be empty")
    review = read(config["repair_config"])
    excluded, repairs, clarified = [], [], []
    counts = {}
    for split in ("train", "validation"):
        path = Path(config[f"{split}_source"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == review["input_sha256"][str(path)]
        original = read(path)
        candidates, full = [], []
        for original_source in original:
            source = deepcopy(original_source)
            short_id = source["task_id"].rsplit(":", 1)[1]
            event = source["conditions"][0]
            correction = review["paired_sql_corrections"].get(short_id)
            if correction:
                assert source["answer"] == correction["base_before"]
                assert event["answer"] == correction["revision_before"]
                source["answer"], event["answer"] = correction["base_after"], correction["revision_after"]
                repairs.append({"task_id": source["task_id"], "split": split, **correction})
            full.append(source)
            reason = review["exclude"].get(short_id)
            if reason:
                excluded.append({"task_id": source["task_id"], "split": split, "reason": reason})
                continue
            try:
                if event.get("single_turn_only") or event["source_shard_id"] not in {s["shard_id"] for s in source["shards"]}:
                    raise ValueError("missing genuine multi-turn anchor")
                assert event["discussed"][0]["shard"] == event["revision"][0]["shard"]
                previous_revision = event["answer"]
                replacement = clarify_projection(source)
                if replacement:
                    source["opsd_teacher_replacement"] = replacement
                    clarified.append({"task_id": source["task_id"], "replacement": replacement,
                                      "revision_before": previous_revision, "revision_after": event["answer"]})
                database = resolve_database_path(source)
                for sql in (source["answer"], event["answer"]):
                    require_select(sql)
                base_result = execute_readonly(database, source["answer"])
                revision_result = execute_readonly(database, event["answer"])
                if not base_result or not revision_result:
                    raise ValueError("empty result needs a separate semantic review")
                ordered = any(_top_level_keyword(sql, "ORDER BY") is not None for sql in (source["answer"], event["answer"]))
                equal = base_result == revision_result if ordered else Counter(base_result) == Counter(revision_result)
                if equal:
                    raise ValueError("no execution witness distinguishing the two states")
                for state in ("base", "revision"):
                    row = teacher_row(source, state, config["prompt_root"])
                    assert source["answer"] not in row["teacher_view"] and event["answer"] not in row["teacher_view"]
            except (ValueError, AssertionError) as error:
                excluded.append({"task_id": source["task_id"], "split": split, "reason": str(error)})
                continue
            candidates.append(source)
        write(output / f"{split}_candidates.json", candidates)
        write(output / f"{split}_full.json", full)
        counts[split] = {"original": len(original), "candidates": len(candidates)}
    assert input_hashes(config) == inputs, "Inputs changed during preparation"
    write(output / "preparation.json", {"protocol": PROTOCOL, "config_sha256": digest(config), "input_hashes": inputs,
                                       "counts": counts, "paired_repairs": repairs,
                                       "clarified_proposals": clarified, "excluded": excluded})


def verify_generated_sql(source, answer, response):
    predicted = sanitize_extracted_answer("database", response)
    database = resolve_database_path(source)
    # A missing/broken database or invalid gold is an infrastructure/data failure, not Teacher incompetence.
    require_select(answer)
    execute_readonly(database, answer)
    try:
        require_select(predicted)
        # Compile/schema-check without a second full execution under a shorter timeout.
        # The execution verifier owns the actual prediction timeout and comparison.
        execute_readonly(database, "EXPLAIN QUERY PLAN " + predicted)
    except (ValueError, sqlite3.Error) as error:
        if isinstance(error, sqlite3.Error) and any(text in str(error).lower() for text in
                ("locked", "unable to open", "disk", "malformed", "readonly", "interrupted")):
            raise
        return {"correct": False, "predicted_sql": predicted, "error": f"{type(error).__name__}: {error}",
                "keep_distinct": True, "plug_value": False}
    correct = eval_exec_match(str(database.parent) + "/", predicted, answer,
                              plug_value=False, keep_distinct=True,
                              progress_bar_for_each_datapoint=False) == 1
    return {"correct": correct, "predicted_sql": predicted, "keep_distinct": True, "plug_value": False}


def generation_request(source, state, config):
    row = teacher_row(source, state, config["prompt_root"])
    request = {"messages": state_teacher_messages(row),
               "seed": stable_seed(config["seed"], source["task_id"], state, "teacher_admission"),
               "max_tokens": 4096, "temperature": 0, "top_p": 1}
    return row, request


def admit(config):
    output = Path(config["data_output"])
    assert read(output / "preparation.json")["config_sha256"] == digest(config)
    assert read(output / "preparation.json")["input_hashes"] == input_hashes(config)
    service = verify_service_identity(config)
    inputs = input_hashes(config, candidates=True)
    signature = digest({"config": config, "inputs": inputs})
    manifest = output / "admission_manifest.json"
    if manifest.exists():
        assert read(manifest)["signature"] == signature, "Admission inputs changed; use a fresh data version"
    else:
        write(manifest, {"protocol": PROTOCOL, "signature": signature, "input_hashes": inputs, "service": service})
    client = ChatClient(base_url=config["teacher_base_url"], model=config["teacher_model"], trust_env=False)
    for split in ("train", "validation"):
        sources = read(output / f"{split}_candidates.json")
        source_map = {source["task_id"]: source for source in sources}
        ledger_path = output / f"{split}_teacher_generations.jsonl"
        completed = {}
        if ledger_path.exists():
            for line in ledger_path.read_text().splitlines():
                record = json.loads(line)
                assert record["input_signature"] == signature
                source = source_map[record["task_id"]]
                assert record["source_sha256"] == digest(source)
                row, request = generation_request(source, record["state"], config)
                assert all(record[key] == value for key, value in row.items())
                assert record["request_sha256"] == digest(request)
                assert record["response_sha256"] == hashlib.sha256(record["response"].encode()).hexdigest()
                answer = source["answer"] if record["state"] == "base" else source["conditions"][0]["answer"]
                assert record["verification"] == verify_generated_sql(source, answer, record["response"])
                assert (record["task_id"], record["state"]) not in completed, "Duplicate ledger entry"
                completed[(record["task_id"], record["state"])] = record
        jobs = [(source, state) for source in sources for state in ("base", "revision")
                if (source["task_id"], state) not in completed]

        def generate(job):
            source, state = job
            row, request = generation_request(source, state, config)
            receipt_path = output / "generation_receipts" / split / (digest((source["task_id"], state)) + ".json")
            if receipt_path.exists():
                receipt = read(receipt_path)
                assert receipt["input_signature"] == signature and receipt["request_sha256"] == digest(request)
                assert receipt["source_sha256"] == digest(source)
                response, usage = receipt["response"], receipt["usage"]
                assert receipt["response_sha256"] == hashlib.sha256(response.encode()).hexdigest()
            else:
                response, usage = client.generate(**request)
                write(receipt_path, {**row, "input_signature": signature, "source_sha256": digest(source),
                                     "request_sha256": digest(request), "response": response, "usage": usage,
                                     "response_sha256": hashlib.sha256(response.encode()).hexdigest()})
            answer = source["answer"] if state == "base" else source["conditions"][0]["answer"]
            return {**row, "input_signature": signature, "source_sha256": digest(source), "response": response, "usage": usage,
                    "request_sha256": digest(request),
                    "response_sha256": hashlib.sha256(response.encode()).hexdigest(),
                    "verification": verify_generated_sql(source, answer, response)}

        with ThreadPoolExecutor(max_workers=config["admission_workers"]) as pool:
            for record in pool.map(generate, jobs):
                with ledger_path.open("a") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                completed[(record["task_id"], record["state"])] = record
                if len(completed) % 20 == 0:
                    print(json.dumps({"split": split, "teacher_states_completed": len(completed), "total": 2 * len(sources)}), flush=True)
        assert input_hashes(config, candidates=True) == inputs, "Inputs changed during Teacher admission"
        assert verify_service_identity(config) == service, "Teacher service instance changed"
        accepted, bank = [], []
        for source in sources:
            records = [completed[(source["task_id"], state)] for state in ("base", "revision")]
            if not all(r["verification"]["correct"] and r["usage"]["finish_reason"] == "stop" for r in records):
                continue
            accepted.append(source)
            for record in records:
                bank.append({k: record[k] for k in ("task_id", "task", "state", "teacher_system", "teacher_view")} | {
                    "verified_continuation": record["response"],
                    "teacher_provenance": {"protocol": PROTOCOL, "target_source": "teacher_generation", "answer_visible": False,
                                           "model": config["teacher_model"], "model_revision": config["model_revision"],
                                           "input_signature": signature,
                                           "request_sha256": record["request_sha256"], "response_sha256": record["response_sha256"],
                                           "verification": record["verification"]}})
        write(output / f"{split}_admitted_sources.json", accepted)
        (output / f"{split}_targets.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in bank))
        write(output / f"{split}_admission.json", {"protocol": PROTOCOL, "candidate_sources": len(sources), "generated_states": len(completed),
                                                "admitted_sources": len(accepted), "admitted_rows": len(bank),
                                                "state_correct": dict(Counter(r["state"] for r in completed.values() if r["verification"]["correct"])),
                                                "fallback_count": 0})
        print(json.dumps({"split": split, "candidate_sources": len(sources), "admitted_sources": len(accepted)}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--phase", choices=("prepare", "admit"), required=True)
    args = parser.parse_args()
    config = read(args.config)
    lock_path = Path(config["data_output"]).with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (prepare if args.phase == "prepare" else admit)(config)


if __name__ == "__main__":
    main()
