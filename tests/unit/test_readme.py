"""The README's code blocks only use names and keywords the package has."""

import ast
import inspect
import re
from pathlib import Path

import pytest

import kerrax as kx

README = Path(__file__).resolve().parents[2] / "README.md"
BLOCKS = re.findall(
    r"```python\n(.*?)```", README.read_text(encoding="utf-8"), re.DOTALL
)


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


def test_readme_has_python_blocks():
    assert len(BLOCKS) >= 3


@pytest.mark.parametrize("block", BLOCKS)
def test_readme_block_uses_existing_names_and_keywords(block):
    tree = ast.parse(block)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            _resolve(node)
        if isinstance(node, ast.Call):
            target = _resolve(node.func)
            if target is None:
                continue
            parameters = inspect.signature(target).parameters
            for keyword in node.keywords:
                assert keyword.arg in parameters, (
                    f"{target.__qualname__} has no keyword {keyword.arg!r}"
                )
