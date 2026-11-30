"""Mark every test by its directory (tests/unit is unit); share compiles under xdist."""

import shutil
import tempfile
from pathlib import Path

import pytest

_TIERS = ("unit", "verification")
_CACHE_KEY = "kerrax_jax_cache"
_CACHE_STASH = pytest.StashKey[str]()


def pytest_configure(config):
    # Under xdist, a module fixture used by tests on several workers is built,
    # and its solves compiled (seconds each, whatever N), once per worker. The
    # workers of one run share JAX's persistent compilation cache in a fresh
    # directory, so a compile done on one worker is loaded by the others; every
    # run starts cold.
    workerinput = getattr(config, "workerinput", None)
    if workerinput is None:
        if getattr(config.option, "dist", "no") != "no":
            config.stash[_CACHE_STASH] = tempfile.mkdtemp(prefix="kerrax-jax-")
    elif workerinput.get(_CACHE_KEY):
        # imported here: only the workers of a distributed run need it
        import jax

        jax.config.update("jax_compilation_cache_dir", workerinput[_CACHE_KEY])


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node):
    node.workerinput[_CACHE_KEY] = node.config.stash.get(_CACHE_STASH, None)


def pytest_unconfigure(config):
    cache = config.stash.get(_CACHE_STASH, None)
    if cache is not None:
        shutil.rmtree(cache, ignore_errors=True)


def pytest_collection_modifyitems(items):
    for item in items:
        for tier in _TIERS:
            if tier in Path(item.fspath).parts:
                item.add_marker(getattr(pytest.mark, tier))
