"""Code answer and callable-interface transforms shared by evaluators."""
from __future__ import annotations

import ast
import base64
import copy
import json
import pickle
import zlib
from dataclasses import dataclass
from typing import Any


WRAPPER_REVISION_TRANSFORM_TYPE = "wrap_expected_output"


ENTRY_POINT_REVISION_TRANSFORM_TYPE = "rename_entry_point"


@dataclass(frozen=True)
class WrapperSpec:
    mode: str
    key: str
    value: str


WRAPPERS = (
    WrapperSpec(
        "result_object",
        "result",
        'an object with key "result" and the result as its value',
    ),
    WrapperSpec(
        "answer_object",
        "answer",
        'an object with key "answer" and the result as its value',
    ),
    WrapperSpec(
        "output_object",
        "output",
        'an object with key "output" and the result as its value',
    ),
    WrapperSpec(
        "value_object",
        "value",
        'an object with key "value" and the result as its value',
    ),
)


def sample_with_wrapper(sample: dict[str, Any], mode: str) -> dict[str, Any]:
    spec = next(item for item in WRAPPERS if item.mode == mode)
    updated = copy.deepcopy(sample)
    for field in ("public_test_cases", "private_test_cases"):
        if field not in updated:
            continue
        raw = str(updated[field])
        try:
            cases = json.loads(raw)
            encoded = False
        except json.JSONDecodeError:
            cases = json.loads(
                pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8"))))
            )
            encoded = True
        for case in cases:
            case["output"] = json.dumps(
                {spec.key: json.loads(case["output"])}, ensure_ascii=False
            )
        rendered = json.dumps(cases, ensure_ascii=False)
        updated[field] = (
            base64.b64encode(zlib.compress(pickle.dumps(rendered))).decode("utf-8")
            if encoded
            else rendered
        )
    return updated


def solution_with_entry_point(
    solution: str, old_name: str, new_name: str
) -> str:
    """Rename the required function and any recursive references."""

    tree = ast.parse(solution)

    class Rename(ast.NodeTransformer):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
            if node.name == old_name:
                node.name = new_name
            return self.generic_visit(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
            if node.name == old_name:
                node.name = new_name
            return self.generic_visit(node)

        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id == old_name:
                node.id = new_name
            return node

        def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
            node = self.generic_visit(node)
            if (
                node.attr == old_name
                and isinstance(node.value, ast.Name)
                and node.value.id in {"self", "cls"}
            ):
                node.attr = new_name
            return node

    updated = Rename().visit(tree)
    ast.fix_missing_locations(updated)
    return ast.unparse(updated) + "\n"


def sample_with_revision_transform(
    sample: dict[str, Any], transform: dict[str, Any]
) -> dict[str, Any]:
    transform_type = transform.get("type")
    if transform_type == WRAPPER_REVISION_TRANSFORM_TYPE:
        return sample_with_wrapper(sample, str(transform["mode"]))
    if transform_type == ENTRY_POINT_REVISION_TRANSFORM_TYPE:
        updated = copy.deepcopy(sample)
        metadata = updated["metadata"]
        old_name = str(transform["old_name"])
        if metadata.get("func_name") != old_name:
            raise ValueError("entry-point rename does not match source metadata")
        metadata["func_name"] = str(transform["new_name"])
        metadata["strict_func_name"] = True
        metadata["forbidden_func_name"] = old_name
        return updated
    raise ValueError(f"unknown code revision transform: {transform_type!r}")
