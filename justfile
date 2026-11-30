# kerrax maintenance recipes (https://just.systems); `just` lists them.

set shell := ["bash", "-eo", "pipefail", "-c"]

docs_env := "uv run --python 3.13 --group site"

# List the recipes.
default:
    @just --list

# Check the style: formatting and lint, changing nothing.
lint:
    uv run ruff format --check .
    uv run ruff check --no-fix .

# Format the code in place.
format:
    uv run ruff format .

# Type-check the package.
ty:
    uv run ty check

# Run the unit tier, or the pytest arguments given.
[positional-arguments]
test *args:
    if [ "$#" -eq 0 ]; then uv run pytest -m unit -n 4; else uv run pytest "$@"; fi

# Run the verification tier (a few minutes), or the pytest arguments given.
[positional-arguments]
verify *args:
    uv run pytest -m verification "$@"

# Regenerate the front-page images and captions of the docs (committed output).
front-page-data:
    JAX_PLATFORMS=cpu uv run --group docs python tools/front_page_data.py

# Regenerate the validation figures and numbers of the docs (committed output; about ten minutes).
validation-figures:
    JAX_PLATFORMS=cpu uv run --group docs python tools/validation_figures.py

# Re-execute the tutorials in place with the docs IPython profile (kerrax style, light/dark figure pairs): all of docs/tutorials/*.ipynb, or only those named (`just notebooks supercontinuum`).
[positional-arguments]
notebooks *names:
    files=(); for name in "$@"; do files+=("docs/tutorials/$(basename "$name" .ipynb).ipynb"); done; \
    if [ "${#files[@]}" -eq 0 ]; then files=(docs/tutorials/*.ipynb); fi; \
    IPYTHONDIR="{{ justfile_directory() }}/docs/_ipython" JAX_PLATFORMS=cpu \
    {{ docs_env }} jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=1800 --ExecutePreprocessor.record_timing=False \
        "${files[@]}"

# Build the site (strict, then the Pagefind index) into docs/_build/html.
docs:
    {{ docs_env }} sphinx-build -n -W --keep-going docs docs/_build/html
    {{ docs_env }} python -m pagefind --site docs/_build/html

# Build the site, then serve it at http://localhost:8000.
serve: docs
    {{ docs_env }} python -m http.server --directory docs/_build/html 8000
