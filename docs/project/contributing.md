# Contributing

<!-- type: supporting -->

Run `just lint`, `just test` and `just docs` before you open a pull request;
these are what CI runs. [just](https://just.systems) lists every recipe with
`just`, and every recipe runs through [uv](https://docs.astral.sh/uv/).

## Check a change

| Recipe | What it does | Time |
|---|---|---|
| `just lint` | `ruff format --check` and `ruff check --no-fix`, changing nothing | seconds |
| `just format` | formats the code in place | seconds |
| `just ty` | type-checks the package | seconds |
| `just test` | the unit tier (`pytest -m unit`), or the pytest arguments you give | a few minutes |
| `just verify` | the verification tier: convergence, manufactured-solution and gradient tests | about ten minutes |

The unit tier runs on every pull request on Linux, macOS and Windows with
Python 3.12 and 3.13, and once more against the lowest dependency versions the
package declares. The verification tier is too slow for that: CI runs it weekly
and on demand. A numerical tolerance in a test comes with its derivation in a
comment; do not loosen one without it.

## Docs

The site needs Python 3.13 or later (Sphinx does not support 3.12) and the
`site` dependency group; `just docs` selects both.

| Recipe | What it does |
|---|---|
| `just docs` | builds the site into `docs/_build/html` with `sphinx-build -n -W`, then the Pagefind search index; a warning or an unresolved cross-reference fails the build |
| `just serve` | builds, then serves the site at <http://localhost:8000> |

Docstrings are NumPy style with LaTeX formulas in `:math:` roles, in raw
strings; ruff checks them with the rest of the code. Public names are
documented once, on the page of their module, and the API reference is
generated from them.

## Regenerate committed output

The docs build executes nothing. The tutorials' outputs and the figures are
committed, so the pull request that changes the physics also changes them:

| Recipe | Regenerates | Time |
|---|---|---|
| `just notebooks` | the outputs of `docs/tutorials/*.ipynb` in place, as light and dark figure pairs in the kerrax style; `just notebooks supercontinuum` runs one | minutes per notebook |
| `just front-page-data` | the front-page images and `docs/_static/front/front.json` | a few minutes |
| `just validation-figures` | the validation figures and `docs/_static/validation/validation.json` | about ten minutes |

The two figure recipes need the `docs` dependency group, which they select
themselves, and run on the CPU. Rerunning a recipe on unchanged code gives the
same SVG bytes, so a diff in these files is a change in the result.

## Continuous integration

- `ci.yml`: lint and types, the unit tier on the platform matrix, and the
  lowest-dependency job, on every pull request and every push to `main`.
- `docs.yml`: the strict site build on every pull request, with the HTML
  uploaded for review, and the deployment to GitHub Pages on every push to
  `main`.
- `verification.yml`: the verification tier, weekly and on demand.
