"""Validate frozen admission evidence without importing dataset construction.

Shared by admission checks and training; validates generated targets and rejects
unadmitted view overrides.
"""
import hashlib
import json
from collections import Counter, defaultdict

from src.opsd.objective import state_teacher_messages

PROTOCOL = "database-teacher-generated-admission-v1"
MODEL_PROTOCOL = "model-specific-teacher-generation-v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def validate_admitted_bank(bank, sources, ledger, manifest, *, model, revision):
    """Fail closed before training if an alleged competence bank lacks generation evidence."""
    assert manifest["protocol"] == PROTOCOL
    assert manifest["service"]["model"] == model and manifest["service"]["revision"] == revision
    source_map = {source["task_id"]: source for source in sources}
    assert len(source_map) == len(sources), "Duplicate admitted sources"
    generated = {(row["task_id"], row["state"]): row for row in ledger}
    assert len(generated) == len(ledger), "Duplicate generation records"
    keys = set()
    for row in bank:
        assert not row.get("teacher_view_by_condition"), "Teacher condition view was not admitted"
        key = row["task_id"], row["state"]
        assert key not in keys and key[1] in {"base", "revision"}
        keys.add(key)
        evidence = generated[key]
        provenance = row["teacher_provenance"]
        assert provenance["protocol"] == PROTOCOL and provenance["target_source"] == "teacher_generation"
        assert provenance["model"] == model and provenance["model_revision"] == revision
        assert provenance["input_signature"] == evidence["input_signature"] == manifest["signature"]
        assert evidence["source_sha256"] == digest(source_map[key[0]])
        assert row["verified_continuation"] == evidence["response"]
        assert provenance["response_sha256"] == evidence["response_sha256"] == hashlib.sha256(evidence["response"].encode()).hexdigest()
        assert all(row[field] == evidence[field] for field in ("teacher_system", "teacher_view"))
        usage = evidence["usage"]
        request = {"messages": state_teacher_messages(row), "seed": usage["seed"], "max_tokens": 4096, "temperature": 0, "top_p": 1}
        assert provenance["request_sha256"] == evidence["request_sha256"] == digest(request)
        assert usage["temperature"] == 0 and usage["top_p"] == 1 and usage["finish_reason"] == "stop"
        verification = provenance["verification"]
        assert verification == evidence["verification"] and verification["correct"] is True
        assert verification["keep_distinct"] is True and verification["plug_value"] is False
    ids = {key[0] for key in keys}
    assert ids == set(source_map), "Bank does not cover every admitted source"
    assert keys == {(task_id, state) for task_id in ids for state in ("base", "revision")}, "Incomplete Teacher pair"
    return {"sources": len(ids), "rows": len(bank), "teacher_generation_only": True, "input_signature": manifest["signature"]}


def validate_model_admitted_bank(bank, sources, audit, *, model, revision, domain):
    """Validate a Math/Code model-specific bank and its completed offline audit."""
    assert audit["protocol"] == "model-specific-teacher-generation-audit-v1"
    assert audit["passed"] is True
    assert audit["domain"] == domain
    assert audit["model"] == model and audit["model_revision"] == revision
    source_ids = {str(source["task_id"]) for source in sources}
    assert len(source_ids) == len(sources), "Duplicate source IDs"
    grouped = defaultdict(list)
    for row in bank:
        assert not row.get("teacher_view_by_condition"), "Teacher condition view was not admitted"
        task_id = str(row["task_id"])
        state = str(row["state"])
        assert task_id in source_ids and row["task"] == domain
        assert state in {"base", "revision"}
        assert str(row.get("verified_continuation", "")).strip()
        provenance = row["teacher_provenance"]
        assert provenance["protocol"] == MODEL_PROTOCOL
        assert provenance["target_source"] == "teacher_generation"
        assert provenance["answer_visible"] is False
        assert provenance["model"] == model and provenance["model_revision"] == revision
        assert int(provenance["generated_candidates"]) >= 1
        assert int(provenance.get("finish_reasons", {}).get("stop", 0)) >= 1
        grouped[task_id].append(state)
    assert grouped, "Teacher admission bank is empty"
    assert all(Counter(states) == Counter({"base": 1, "revision": 1}) for states in grouped.values())
    assert audit["target_records"] == len(bank) == 2 * len(grouped)
    assert audit["complete_pairs"] == len(grouped)
    assert audit["source_records"] == len(sources)
    assert audit["filtered_source_records"] == len(sources) - len(grouped)
    return {
        "sources": len(grouped),
        "rows": len(bank),
        "teacher_generation_only": True,
        "audit_sha256": digest(audit),
    }
