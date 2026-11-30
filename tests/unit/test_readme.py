"""The README's code blocks only use names, attributes and keywords the package has.

The blocks are not executed (the examples carry execution). Names bound from a
kerrax call are tracked in README order across blocks: a class call gives that
class, a function or method gives its return annotation. Attribute reads and
method keywords on those names are then checked against the class.
"""

import ast
import dataclasses
import inspect
import re
import typing
from pathlib import Path

import pytest

import kerrax as kx

README = Path(__file__).resolve().parents[2] / "README.md"
BLOCKS = re.findall(
    r"```python\n(.*?)```", README.read_text(encoding="utf-8"), re.DOTALL
)
N_BLOCKS = 8  # a block lost from the README is noticed here


def _resolve(node):
    """The kerrax object a dotted call target names, or ``None``."""
    chain = []
    while isinstance(node, ast.Attribute):
        chain.append(node.attr)
        node = node.value
    if not (isinstance(node, ast.Name) and node.id == "kx"):
        return None
    obj = kx
    for name in reversed(chain):
        assert hasattr(obj, name), f"kerrax has no attribute {name!r}"
        obj = getattr(obj, name)
    return obj


def _return_class(func):
    """The kerrax class a callable returns (annotation), or ``None``."""
    try:
        hints = typing.get_type_hints(func, localns=vars(kx))
    except Exception:  # noqa: BLE001  an unresolvable annotation is skipped
        return None
    ret = hints.get("return")
    if inspect.isclass(ret) and ret.__module__.startswith("kerrax"):
        return ret
    return None


def _has_member(cls, name):
    if hasattr(cls, name):
        return True
    return name in {f.name for f in dataclasses.fields(cls)}


class _Checker(ast.NodeVisitor):
    """Walks a block in source order with the names bound so far."""

    def __init__(self, bound):
        self.bound = bound  # name -> kerrax class, shared across blocks

    def _class_of(self, node):
        """The tracked kerrax class of an expression, or ``None``."""
        if isinstance(node, ast.Name):
            return self.bound.get(node.id)
        if not isinstance(node, ast.Call):
            return None
        target = _resolve(node.func)
        if target is not None:
            if inspect.isclass(target):
                return target if target.__module__.startswith("kerrax") else None
            return _return_class(target)
        func = node.func
        if isinstance(func, ast.Attribute):
            owner = self._class_of(func.value)
            if owner is not None and hasattr(owner, func.attr):
                return _return_class(getattr(owner, func.attr))
        return None

    def visit_Assign(self, node):
        self.visit(node.value)
        cls = self._class_of(node.value)
        for target in node.targets:
            if isinstance(target, ast.Name):
                if cls is None:
                    self.bound.pop(target.id, None)
                else:
                    self.bound[target.id] = cls
            else:
                self.visit(target)

    def visit_Attribute(self, node):
        _resolve(node)
        owner = self._class_of(node.value)
        if owner is not None:
            assert _has_member(owner, node.attr), (
                f"{owner.__name__} has no attribute {node.attr!r}"
            )
        self.generic_visit(node)

    def visit_Call(self, node):
        target = _resolve(node.func)
        if target is not None:
            self._check_keywords(target, node)
        elif isinstance(node.func, ast.Attribute):
            owner = self._class_of(node.func.value)
            if owner is not None and hasattr(owner, node.func.attr):
                self._check_keywords(getattr(owner, node.func.attr), node)
                if node.func.attr == "replace":
                    fields = {f.name for f in dataclasses.fields(owner)}
                    for keyword in node.keywords:
                        assert keyword.arg in fields, (
                            f"{owner.__name__} has no field {keyword.arg!r}"
                        )
        self.generic_visit(node)

    @staticmethod
    def _check_keywords(target, node):
        parameters = inspect.signature(target).parameters
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
            return  # e.g. replace(**changes): the fields are checked by the class
        for keyword in node.keywords:
            assert keyword.arg in parameters, (
                f"{getattr(target, '__qualname__', target)} has no keyword "
                f"{keyword.arg!r}"
            )


def _check(blocks):
    bound = {}
    for block in blocks:
        _Checker(bound).visit(ast.parse(block))


def test_readme_has_python_blocks():
    assert len(BLOCKS) == N_BLOCKS


def test_readme_blocks_use_existing_names_attributes_and_keywords():
    _check(BLOCKS)


def test_checker_catches_bad_attributes_keywords_and_fields():
    with pytest.raises(AssertionError, match="no attribute 'bogus'"):
        _check(["s = kx.steady_state(g, r, grid, pump=p)\ns.bogus"])
    with pytest.raises(AssertionError, match="no keyword 'bogus'"):
        _check(["q = kx.Pump.from_normalised(r, g, bogus=1)"])
    with pytest.raises(AssertionError, match="no field 'bogus'"):
        _check(["p = kx.Pump(power=1.0, detuning=0.0)\nq = p.replace(bogus=1)"])
