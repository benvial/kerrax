# kerrax maintenance recipes (https://just.systems); `just` lists them.

set shell := ["bash", "-eo", "pipefail", "-c"]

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
test *args:
    if [ -z "{{ args }}" ]; then uv run pytest -m unit -n 4; else uv run pytest {{ args }}; fi

# Run the verification tier (about ten minutes), or the pytest arguments given.
verify *args:
    uv run pytest -m verification {{ args }}

# Regenerate the front-page images and numbers of the docs (committed output).
front-page-data:
    JAX_PLATFORMS=cpu uv run --group docs python tools/front_page_data.py

