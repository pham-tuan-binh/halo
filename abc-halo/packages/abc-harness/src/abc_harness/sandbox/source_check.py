"""Static checks and the attribute-guard rewrite applied to cell source."""

from __future__ import annotations

import ast
from typing import Any

from .guard import (
    ALLOWED_MODULES,
    BLOCKED_ATTRS,
    BLOCKED_NAMES,
    GUARD_PREFIX,
    blocked_name_reason,
    module_allowed,
)


class SandboxViolation(Exception):
    """Rejection of a cell before it runs."""

    def __init__(self, message: str, lineno: int | None = None):
        self.lineno = lineno
        super().__init__(message)


def _is_dunder(name: str) -> bool:
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


class _Transformer(ast.NodeTransformer):
    """Route attribute loads through `__sb_getattr__` and stores through `__sb_target__`."""

    def __init__(self) -> None:
        self._classes: list[str] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> Any:
        self._classes.append(node.name)
        self.generic_visit(node)
        self._classes.pop()
        return node

    def _attr_name(self, attr: str) -> str:
        # Apply CPython's name mangling here, so `self.__x` in a class body is checked
        # under the name it will actually have (`_Class__x`).
        if not (attr.startswith("__") and not attr.endswith("__") and self._classes):
            return attr
        owner = self._classes[-1].lstrip("_")
        return f"_{owner}{attr}" if owner else attr

    def visit_Attribute(self, node: ast.Attribute) -> Any:
        self.generic_visit(node)
        name = self._attr_name(node.attr)
        if isinstance(node.ctx, ast.Load):
            new = ast.Call(
                func=ast.Name(id="__sb_getattr__", ctx=ast.Load()),
                args=[node.value, ast.Constant(value=name)],
                keywords=[],
            )
            return ast.copy_location(new, node)
        node.value = ast.copy_location(
            ast.Call(
                func=ast.Name(id="__sb_target__", ctx=ast.Load()),
                args=[node.value, ast.Constant(value=name)],
                keywords=[],
            ),
            node.value,
        )
        node.attr = name
        return node


def _allowed_list() -> str:
    return ", ".join(sorted(ALLOWED_MODULES))


def _check_import_from(node: ast.ImportFrom, ln: int | None) -> None:
    if node.level:
        raise SandboxViolation("relative imports are not allowed", ln)
    module = node.module or ""
    if not module_allowed(module):
        raise SandboxViolation(
            f"import from {module!r} is not allowed; allowed modules: {_allowed_list()}", ln
        )
    for a in node.names:
        if a.name == "*":
            raise SandboxViolation("star imports are not allowed", ln)
        if a.name.startswith("_"):
            raise SandboxViolation(f"importing private name {a.name!r} is not allowed", ln)
        reason = blocked_name_reason(module, a.name)
        full = f"{module}.{a.name}"
        if reason or not module_allowed(full):
            why = f": {reason}" if reason else ""
            raise SandboxViolation(f"'from {module} import {a.name}' is not allowed{why}", ln)


def _check(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        ln = getattr(node, "lineno", None)
        if isinstance(node, ast.Import):
            for a in node.names:
                if not module_allowed(a.name):
                    raise SandboxViolation(
                        f"import of {a.name!r} is not allowed; allowed modules: {_allowed_list()}",
                        ln,
                    )
        elif isinstance(node, ast.ImportFrom):
            _check_import_from(node, ln)
        elif isinstance(node, ast.Name):
            if node.id in BLOCKED_NAMES or node.id.startswith(GUARD_PREFIX):
                raise SandboxViolation(f"name {node.id!r} is not allowed in the robot sandbox", ln)
        elif isinstance(node, ast.Attribute):
            if not isinstance(node.ctx, ast.Load) and _is_dunder(node.attr):
                raise SandboxViolation(
                    f"assigning or deleting attribute {node.attr!r} is not allowed", ln
                )
            if node.attr in BLOCKED_ATTRS:
                raise SandboxViolation(
                    f"attribute {node.attr!r} is not accessible in the robot sandbox", ln
                )
        elif isinstance(node, ast.MatchClass):
            for k in node.kwd_attrs:
                if k.startswith("_"):
                    raise SandboxViolation(f"pattern attribute {k!r} is not allowed", ln)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in BLOCKED_NAMES or node.name.startswith(GUARD_PREFIX):
                raise SandboxViolation(f"name {node.name!r} is not allowed", ln)
        elif isinstance(node, ast.arg):
            if node.arg in BLOCKED_NAMES or node.arg.startswith(GUARD_PREFIX):
                raise SandboxViolation(f"name {node.arg!r} is not allowed", ln)


def check_and_transform(tree: ast.Module) -> ast.Module:
    """Raise `SandboxViolation` or return the tree with every attribute load guarded."""
    _check(tree)
    tree = _Transformer().visit(tree)
    ast.fix_missing_locations(tree)
    return tree


# Tracebacks shown to the model print the bare class name for builtins-module classes.
SandboxViolation.__module__ = "builtins"
