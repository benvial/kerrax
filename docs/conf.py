"""Sphinx configuration for the kerrax docs site.

Build with ``just docs`` (or ``uv run --python 3.13 --group site sphinx-build
docs docs/_build/html``). The build executes no code but this file's imports:
the front page's images and hero numbers are committed files under
``_static/front/``.
"""

import ast
import hashlib
import html
import json
import os
import re
import sys
import textwrap
import tomllib
from pathlib import Path

from latex2mathml.converter import convert as latex_to_mathml
from packaging.specifiers import SpecifierSet
from packaging.version import Version
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer
from sphinx.errors import ConfigError

DOCS = Path(__file__).resolve().parent

# kerrax is imported by the build (its version); JAX on CPU keeps it from
# probing for CUDA.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import kerrax  # noqa: E402

project = "kerrax"
html_title = "kerrax"
version = release = kerrax.__version__

# The repository and the published site.
REPO_URL = "https://github.com/benvial/kerrax"
html_baseurl = "https://bvial.info/kerrax/"

extensions = [
    "myst_nb",  # also loads myst_parser for the .md pages
    "sphinx.ext.napoleon",
]

# Maintainers' local notes directories that may sit in a working copy; they are
# not part of the site.
exclude_patterns = [
    "_build",
    "**.ipynb_checkpoints",
    "jupyter_execute",
    "adr",
    "agents",
]

# --- MyST ---------------------------------------------------------------------
myst_enable_extensions = ["colon_fence", "dollarmath", "deflist", "substitution"]
myst_heading_anchors = 3  # "#section" links to h1-h3 headings
nb_execution_mode = "off"  # no notebook is executed by the build
nb_merge_streams = True  # one output box per cell, not one per print()
nb_output_stderr = "warn"  # stray stderr is a warning, so -W fails on it

# --- Figure pipeline ------------------------------------------------------------
# `just notebooks` executes the tutorials in place with IPYTHONDIR=docs/_ipython,
# whose startup file applies the kerrax matplotlib style (docs/_mpl) and gives
# every figure a text/html light/dark pair next to its plain image/png
# (docs/_ext/kerrax_figures.py). MyST-NB's HTML priority puts text/html before
# image/png, so the site shows the pair and Jupyter or GitHub the plain PNG.
# --- end figure pipeline --------------------------------------------------------

# --- Docstrings: kerrax uses Google style ---------------------------------------
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_rtype = False
napoleon_use_ivar = True  # "Attributes:" as :ivar: fields

# --- Theme: the kerrax "Trace" world on Shibuya -----------------------------------
# Every visual rule is carried by one of: these settings, the template
# overrides in _templates/ (the partials and components, plus layout/default.html
# and searchbox.html for search below; each Shibuya 2026.7.12 original sits in
# _templates/upstream/, so an upgrade check is a diff), _static/kerrax.css (icons
# from _static/kerrax-icons.css) or _static/kerrax.js. The front page adds its own
# layout, _templates/layout/kerrax-home.html, with _static/kerrax-home.css.
extensions += [
    "sphinx_copybutton",  # the worded "copy" button on code blocks
    "sphinxext.opengraph",
]

html_theme = "shibuya"
templates_path = ["_templates"]
html_static_path = ["_static"]
html_css_files = ["kerrax-icons.css", "kerrax.css"]
html_js_files = [("kerrax.js", {"defer": "defer"})]
html_favicon = "_static/logo/favicon.svg"  # switches colours with the OS theme
html_permalinks_icon = "#"
html_theme_options = {
    "accent_color": "green",  # nearest Radix scale; kerrax.css pins --accent-*
    "color_mode": "auto",  # light is home; dark follows the OS until the switch is used
    "light_logo": "_static/logo/kerrax-lockup-light.svg",
    "dark_logo": "_static/logo/kerrax-lockup-dark.svg",
    "nav_links": [
        {"title": "Get started", "url": "get-started"},
        {"title": "Tutorials", "url": "tutorials/supercontinuum"},
        {"title": "How-to", "url": "howto/dispersion-table"},
        {"title": "Theory", "url": "conventions"},
        {"title": "Validation", "url": "validation/dudley"},
        {"title": "API", "url": "api/index"},
    ],
    "nav_links_align": "right",
    "github_url": REPO_URL,
    "show_ai_links": False,  # no "Open in ChatGPT / Claude" menu
    "ethical_ads_publisher": "",  # no EthicalAds div (the default is "readthedocs")
    "globaltoc_expand_depth": 1,
    "toctree_maxdepth": 2,
}
# Only the on-page TOC: drops repo-stats, edit-this-page and the ad slots.
html_sidebars = {"**": ["sidebars/localtoc.html"]}
html_context = {
    # The footer's Project group (partials/site-foot.html): (title, docname).
    "kerrax_project_links": [
        ("Glossary", "glossary"),
        ("Release notes", "project/release-notes"),
        ("Licence", "project/licence"),
        ("Contributing", "project/contributing"),
    ],
}
html_show_sphinx = False
html_show_copyright = False
html_show_sourcelink = False

copybutton_exclude = ".linenos, .gp, .go"  # never copy prompts or output
copybutton_selector = "div.highlight pre"

# Open Graph: one static social card. Per-page generated cards are off: they put
# the Sphinx logo on the card and warn on an SVG logo, which fails -W.
ogp_image = "_static/logo/kerrax-og.png"
ogp_image_alt = "kerrax: differentiable nonlinear optics in JAX"
ogp_social_cards = {"enable": False}
ogp_custom_meta_tags = ['<meta name="twitter:card" content="summary_large_image">']
ogp_site_url = html_baseurl

# --- Search: Pagefind, with Sphinx's search page as the fallback ------------------
# Pagefind runs on the built HTML after sphinx-build,
#   uv run --python 3.13 --group site python -m pagefind --site docs/_build/html
# and two template overrides carry it: layout/default.html marks the article
# data-pagefind-body, so only page content is indexed; searchbox.html opens
# Pagefind's Component UI modal and keeps the form to Sphinx's search.html,
# which stays built for exact API names and for builds without the Pagefind
# step. _ext/kerrax_search.py keeps the permalink "#" out of result titles
# (_ext is put on sys.path in the API block below).
extensions += ["kerrax_search"]

# --- API reference: sphinx-autoapi and docs/_ext/kerrax_api.py -------------------
# One page per public module under api/, each public name documented once on
# its home page; kerrax_api.py resolves the kerrax.X and module spellings.
sys.path.insert(0, str(DOCS / "_ext"))
extensions += ["autoapi.extension", "sphinx.ext.intersphinx", "kerrax_api"]
exclude_patterns += ["_autoapi_templates"]

autoapi_type = "python"
autoapi_dirs = ["../src/kerrax"]
autoapi_root = "api"
autoapi_add_toctree_entry = False  # own toctree in api/index.md (workflow order)
autoapi_keep_files = True  # docs/api/kerrax/ is generated and git-ignored
autoapi_template_dir = "_autoapi_templates"  # package.rst: no Submodules toctree
autoapi_own_page_level = "module"  # one page per public module
autoapi_options = [
    "members",
    "undoc-members",
    "show-inheritance",
    "show-module-summary",
    "imported-members",  # names defined in private modules (_waveguide, _grid)
]  # no "private-members", no "special-members": every _* module stays hidden
autoapi_member_order = "groupwise"
autoapi_python_class_content = "class"
autodoc_typehints = "description"  # signatures show names; types go to fields
python_use_unqualified_type_names = True
add_module_names = False  # "propagate(...)" on the kerrax page
python_display_short_literal_types = True

default_role = "py:obj"  # single-backtick names in docstrings become links
# Every unresolved cross-reference is a warning; the build runs -n -W.
nitpicky = True
nitpick_ignore = [
    # JAX and NumPy document ArrayLike as data (a type alias), so a class
    # reference misses.
    ("py:class", "jax.typing.ArrayLike"),
    ("py:class", "numpy.typing.ArrayLike"),
    ("py:class", "ArrayLike"),
    # The private base of EvolutionResult and SteadyState (shown as "Bases:"):
    # not exported, and their docstrings describe the shared line observables.
    ("py:obj", "kerrax._observables.LineObservables"),
]
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
    "jax": ("https://docs.jax.dev/en/latest", None),
}

# --- Front page: layout/kerrax-home.html (index.md: `layout: kerrax-home`) --------
# Static in the template: the headline, subline, readout strip, lead, row
# labels and the button. From the build: the diagram captions
# (_static/front/front.json, written by the front-page data script; the
# cell names stand in when it is absent) and the code panel (read from the
# soliton-comb example). The numbers front.json also holds are a record of the
# run; the page does not print them.


def _status(version: str) -> str:
    """The version label: "under development towards v0.1" before a release."""
    v = Version(version)
    if v.is_prerelease:
        return f"under development towards v{v.major}.{v.minor}"
    return f"v{v.public}"


def _python_floor(pyproject: Path) -> str:
    """The lowest supported Python, from ``requires-python`` (">=3.12" -> "3.12")."""
    spec = tomllib.loads(pyproject.read_text())["project"]["requires-python"]
    floors = [s.version for s in SpecifierSet(spec) if s.operator == ">="]
    if len(floors) != 1:
        msg = f"front page: cannot read one >= floor from requires-python {spec!r}"
        raise ConfigError(msg)
    return floors[0]


kerrax_status = _status(release)
kerrax_python = _python_floor(DOCS.parent / "pyproject.toml")
myst_substitutions = {"status": kerrax_status, "python": kerrax_python}

# The diagram cells: (row label, ((cell name, fallback caption), ...)).
FRONT_ROWS = (
    (
        "Physics",
        (
            ("comb-spectrum", "Comb spectrum"),
            ("soliton", "Soliton"),
            ("ring", "Ring and bus"),
            ("dispersion", "Integrated dispersion"),
        ),
    ),
    (
        "Gradients",
        (
            ("sensitivity", "Sensitivity"),
            ("detuning-scan", "Detuning scan"),
            ("inverse-design", "Inverse design"),
            ("loss", "Loss"),
        ),
    ),
)


def _caption_html(text: str) -> str:
    """A caption as HTML: the text escaped, each ``$...$`` turned into inline MathML.

    MathML is built here so the front page needs no math script; browsers render
    it natively in the page's own font and colour, in light and dark alike.
    """
    parts = re.split(r"\$([^$]+)\$", text)
    return "".join(
        latex_to_mathml(part) if i % 2 else html.escape(part)
        for i, part in enumerate(parts)
    )


def _front_cells(path: Path) -> list[dict]:
    """The grid rows with their captions; a cell's name stands in for a missing one."""
    captions = {}
    if path.exists():
        captions = json.loads(path.read_text()).get("cells", {})
    return [
        {
            "label": label,
            "cells": [
                {"name": name, "caption": _caption_html(captions.get(name, fallback))}
                for name, fallback in cells
            ],
        }
        for label, cells in FRONT_ROWS
    ]


def _code_panel(script: Path) -> str:
    """The soliton-comb example's solve, highlighted: the ring, grid, pump and state."""
    source = script.read_text()
    lines = source.splitlines()
    main = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name == "main"
    )
    wanted = ("ring", "grid", "pump", "state")  # the solve, without the printing
    segments = [
        "\n".join(lines[node.lineno - 1 : node.end_lineno])
        for node in main.body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) in wanted
    ]
    if len(segments) != len(wanted):
        msg = f"front page: expected assignments to {wanted} in {script.name}"
        raise ConfigError(msg)
    code = textwrap.dedent("\n".join(segments))
    html = highlight(code, PythonLexer(), HtmlFormatter(nowrap=True))
    return f'<div class="highlight"><pre>{html}</pre></div>'


html_context["kerrax_front_cells"] = _front_cells(
    DOCS / "_static" / "front" / "front.json"
)
html_context["kerrax_code_panel"] = _code_panel(
    DOCS.parent / "examples" / "soliton_comb.py"
)
html_context["kerrax_status"] = kerrax_status  # the footer
# The home stylesheet is linked by the layout, not through html_css_files, so Sphinx
# gives it no ?v= checksum; without one, browsers keep a stale copy after a deploy
# (Pages serves it with a 4-hour max-age).
html_context["kerrax_home_css_version"] = hashlib.sha256(
    (DOCS / "_static" / "kerrax-home.css").read_bytes()
).hexdigest()[:8]
# --- end front page ---------------------------------------------------------------
