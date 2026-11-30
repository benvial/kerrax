r"""The conventions page of the docs carries the equations of ``kerrax.conventions``.

``docs/conventions.md`` is a Markdown copy of the module docstring (``$...$`` and
``$$...$$`` for ``:math:`...``` and ``.. math::``). The test compares the two
lists of equations, in order and with all whitespace removed (a docstring wraps
a formula over lines, the page does not), so an equation edited in one place and
not the other fails here instead of drifting.
"""

import re
import textwrap
from pathlib import Path

from kerrax import conventions

PAGE = Path(__file__).resolve().parents[2] / "docs" / "conventions.md"


def _squash(formula: str) -> str:
    return re.sub(r"\s+", "", formula)


def docstring_equations(doc: str) -> list[str]:
    """Display and inline formulas of a Sphinx docstring, in reading order."""
    lines = textwrap.dedent(doc).splitlines()
    marked, i = [], 0
    while i < len(lines):
        if lines[i].strip() != ".. math::":
            marked.append(lines[i])
            i += 1
            continue
        # The indented run after the directive is one display formula; fence it
        # with NUL so the inline pattern never sees it and the order is kept.
        i += 1
        block = []
        while i < len(lines) and (not lines[i].strip() or lines[i].startswith(" ")):
            block.append(lines[i])
            i += 1
        marked.append("\x00" + "\n".join(block) + "\x00")
    found = re.finditer(r"\x00(.+?)\x00|:math:`([^`]+)`", "\n".join(marked), re.DOTALL)
    return [_squash(m.group(1) or m.group(2)) for m in found]


def page_equations(page: str) -> list[str]:
    """Display and inline formulas of the Markdown page, in reading order."""
    found = re.finditer(r"\$\$(.+?)\$\$|\$([^$]+)\$", page, re.DOTALL)
    return [_squash(m.group(1) or m.group(2)) for m in found]


def test_extractors_agree_on_a_small_example():
    doc = (
        "Text :math:`a+b` and\n\n.. math::\n\n    c=\\frac{d}\n    {e}\n\n"
        "then :math:`f`."
    )
    page = "Text $a+b$ and\n\n$$\nc=\\frac{d}{e}\n$$\n\nthen $f$."
    expected = ["a+b", "c=\\frac{d}{e}", "f"]
    assert docstring_equations(doc) == expected
    assert page_equations(page) == expected


def test_conventions_page_has_the_docstring_equations():
    ours = docstring_equations(conventions.__doc__)
    # The page opens with a summary of its own before the first numbered
    # section; the sections are the copy.
    sections = PAGE.read_text(encoding="utf-8").split("\n## ", 1)[1]
    theirs = page_equations(sections)
    assert len(ours) > 50  # the extractor found the formulas
    for k, (a, b) in enumerate(zip(ours, theirs, strict=False)):
        assert a == b, f"equation {k} differs: docstring {a!r}, page {b!r}"
    assert len(ours) == len(theirs), "the docstring and the page differ in count"
