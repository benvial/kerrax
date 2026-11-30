r"""Every copy of the docs palette matches the tokens of ``docs/_static/kerrax.css``.

The palette lives in the stylesheet, two matplotlib style files, the figure
recolour tables and two scripts under ``tools/``. A hex edited in one place and
not the others would recolour only some figures, so this test reads each copy as
text (regex for CSS and style files, ``ast`` for Python constants) and compares
it with the stylesheet. The Python files are never imported: they need
matplotlib, which the test group does not install.
"""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CSS = ROOT / "docs" / "_static" / "kerrax.css"
HOME_CSS = ROOT / "docs" / "_static" / "kerrax-home.css"
STYLES = ROOT / "docs" / "_mpl"
FIGURES_EXT = ROOT / "docs" / "_ext" / "kerrax_figures.py"
TOOLS = ROOT / "tools"

# Style-file key -> the CSS token its colour must equal.
STYLE_KEYS = {
    "text.color": "ink",
    "axes.labelcolor": "muted",
    "axes.edgecolor": "ink",
    "grid.color": "hair",
    "xtick.color": "muted",
    "ytick.color": "muted",
}
# The colour cycle: the trace, then ink, muted and hair.
CYCLE_TOKENS = ["accent", "ink", "muted", "hair"]
# THEMES entry of tools/_figures.py -> CSS token.
THEME_KEYS = {"ink": "ink", "muted": "muted", "hair": "hair", "trace": "accent"}

HEX = r"#[0-9a-fA-F]{6}"


def _tokens(block: str) -> dict[str, str]:
    return {k: v.lower() for k, v in re.findall(rf"--([\w-]+):\s*({HEX})\b", block)}


def _css_block(text: str, selector: str) -> str:
    match = re.search(
        rf"^{re.escape(selector)}\s*\{{(.*?)\}}", text, re.MULTILINE | re.DOTALL
    )
    assert match, f"no `{selector}` block"
    return match.group(1)


def _css_themes() -> dict[str, dict[str, str]]:
    text = CSS.read_text(encoding="utf-8")
    return {
        "light": _tokens(_css_block(text, ":root, html.light")),
        "dark": _tokens(_css_block(text, "html.dark")),
    }


def _style(name: str) -> dict[str, str]:
    """``key: value`` lines of a style file, comment lines dropped."""
    out = {}
    for line in (STYLES / name).read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("#") or ":" not in line:
            continue
        key, value = (s.strip() for s in line.split(":", 1))
        out[key] = value
    return out


def _assignment(path: Path, name: str) -> ast.expr:
    """The value node of the module-level ``name = ...`` (also in a tuple target)."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if not isinstance(node, ast.Assign):
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id == name:
            return node.value
        if isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple):
            for t, v in zip(target.elts, node.value.elts, strict=True):
                if isinstance(t, ast.Name) and t.id == name:
                    return v
    msg = f"{path.name} has no assignment to {name}"
    raise AssertionError(msg)


def _literal(path: Path, name: str):
    return ast.literal_eval(_assignment(path, name))


def _theme_entry(path: Path, theme: str) -> dict[str, str]:
    """Literal entries of ``THEMES[theme]``; a ``**spread`` entry is skipped."""
    themes = _assignment(path, "THEMES")
    assert isinstance(themes, ast.Dict)
    for key, value in zip(themes.keys, themes.values, strict=True):
        if ast.literal_eval(key) == theme:
            assert isinstance(value, ast.Dict)
            return {
                ast.literal_eval(k): ast.literal_eval(v)
                for k, v in zip(value.keys, value.values, strict=True)
                if k is not None
            }
    msg = f"{path.name} THEMES has no {theme}"
    raise AssertionError(msg)


def _compare(where: str, copy: dict[str, str], expected: dict[str, str]) -> None:
    """Fail naming every entry of ``copy`` that differs from its CSS token."""
    wrong = [
        f"{where} {key}: "
        + ("missing" if copy.get(key) is None else f"{copy[key]} != {want}")
        for key, want in expected.items()
        if copy.get(key) is None or copy[key].lower() != want
    ]
    assert not wrong, "; ".join(wrong)


@pytest.fixture(scope="module")
def css() -> dict[str, dict[str, str]]:
    return _css_themes()


@pytest.mark.parametrize(
    ("theme", "name"),
    [("light", "kerrax.mplstyle"), ("dark", "kerrax-dark.mplstyle")],
)
def test_mplstyle_matches_css(css, theme, name):
    tok = css[theme]
    style = _style(name)
    # Style files write hex without "#" (a "#" starts a comment there).
    copy = {k: "#" + style[k] for k in STYLE_KEYS}
    _compare(name, copy, {k: tok[t] for k, t in STYLE_KEYS.items()})
    cycle = [
        "#" + c.lower()
        for c in re.findall(r"'([0-9a-fA-F]{6})'", style["axes.prop_cycle"])
    ]
    assert cycle == [tok[t] for t in CYCLE_TOKENS], f"{name} axes.prop_cycle"


def test_figure_recolour_tables_match_css(css):
    light, dark = css["light"], css["dark"]
    # Light colour -> its dark counterpart; "#ffffff" is white a tutorial may hard-code.
    assert _literal(FIGURES_EXT, "TOKENS") == {
        "#ffffff": dark["ground"],
        light["ground"]: dark["ground"],
        light["panel"]: dark["panel"],
        light["mesh"]: dark["mesh"],
        light["accent-soft"]: dark["accent-soft"],
    }, "kerrax_figures.TOKENS"
    # color="k" and color="gray" map to the dark ink and muted.
    assert _literal(FIGURES_EXT, "PLAIN") == {
        "#000000": dark["ink"],
        "#808080": dark["muted"],
    }, "kerrax_figures.PLAIN"
    assert _literal(FIGURES_EXT, "RAMPS") == {
        "kerrax_ramp": (light["ground"], light["accent"]),
        "kerrax_ramp_dark": (dark["ground"], dark["accent"]),
    }, "kerrax_figures.RAMPS"


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_tools_themes_match_css(css, theme):
    tok = css[theme]
    base = _theme_entry(TOOLS / "_figures.py", theme)
    _compare(
        f"_figures.THEMES[{theme}]",
        base,
        {k: tok[t] for k, t in THEME_KEYS.items()},
    )
    front = _theme_entry(TOOLS / "front_page_data.py", theme)
    _compare(f"front_page_data.THEMES[{theme}]", front, {"ground": tok["ground"]})


def test_night_group_matches_css(css):
    dark = css["dark"]
    front = TOOLS / "front_page_data.py"
    # The night ground is the dark button ink, laser the dark button ground.
    _compare(
        "front_page_data.py",
        {n: _literal(front, n) for n in ("NIGHT", "LASER", "LASER_LIT")},
        {
            "NIGHT": dark["accent-ink"],
            "LASER": dark["accent-fill"],
            "LASER_LIT": dark["accent"],
        },
    )
    _compare(
        "og_card.py",
        {n: _literal(TOOLS / "og_card.py", n) for n in ("NIGHT", "ON_NIGHT")},
        {"NIGHT": dark["accent-ink"], "ON_NIGHT": dark["ink"]},
    )
    home = _tokens(_css_block(HOME_CSS.read_text(encoding="utf-8"), ".kerrax-home"))
    _compare(
        "kerrax-home.css",
        home,
        {
            "night": dark["accent-ink"],
            "laser-lit": dark["accent"],
            "on-night": dark["ink"],
        },
    )
    # --on-night-2 is found nowhere else: it only has to stay a hex colour.
    assert "on-night-2" in home, "kerrax-home.css --on-night-2"
