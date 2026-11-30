r"""The code of each how-to page runs, and prints what the page says it prints.

One test per page of ``docs/howto``: the fenced ``python`` blocks are executed in
order in one namespace (as a reader pasting them top to bottom), from the
repository root so that ``tests/data`` paths resolve. Whatever the blocks print
must equal the page's fenced ``text`` blocks, so a number quoted on a page cannot
drift from the code that produces it. Numbers are printed with few significant
digits (at most five), far above the platform differences of the last bits.
"""

import contextlib
import io
import os
import re
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HOWTO = ROOT / "docs" / "howto"
PAGES = [
    "dispersion-table",
    "two-photon-absorption",
    "raman-model",
    "from-gfem",
    "coupled-mode",
    "continuation",
    "grid-and-accuracy",
]
WORD_BUDGET = 800
TITLE_BUDGET = 35


def _blocks(text: str, language: str) -> list[str]:
    return re.findall(rf"```{language}\n(.*?)```", text, re.DOTALL)


def _prose_words(text: str) -> int:
    """Words outside fenced blocks, display maths and the comment line."""
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = re.sub(r"\$\$.*?\$\$", "", text, flags=re.DOTALL)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    return len(text.split())


def run_page(name: str) -> tuple[str, str]:
    """Execute the python blocks of a page; return (printed, expected) text."""
    text = (HOWTO / f"{name}.md").read_text(encoding="utf-8")
    code = _blocks(text, "python")
    assert code, f"{name}.md has no python block"
    namespace: dict = {"__name__": f"docs_howto_{name}"}
    out = io.StringIO()
    cwd = Path.cwd()
    os.chdir(ROOT)
    try:
        with contextlib.redirect_stdout(out), warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)  # a page may not warn
            for block in code:
                exec(compile(block, f"{name}.md", "exec"), namespace)  # noqa: S102
    finally:
        os.chdir(cwd)
    expected = "".join(_blocks(text, "text"))
    return out.getvalue().strip(), expected.strip()


@pytest.mark.parametrize("name", PAGES)
def test_page_code_runs_and_prints_what_the_page_says(name):
    printed, expected = run_page(name)
    assert printed == expected


@pytest.mark.parametrize("name", PAGES)
def test_page_is_a_how_to_within_budget(name):
    text = (HOWTO / f"{name}.md").read_text(encoding="utf-8")
    assert text.startswith("# ")
    assert len(text.splitlines()[0]) - 2 <= TITLE_BUDGET
    assert "<!-- type: how-to -->" in text
    assert _prose_words(text) <= WORD_BUDGET
    for private in ("ADR", ".scratch", "DESIGN.md", "kerrax._"):
        assert private not in text
    assert "3e8" not in text
