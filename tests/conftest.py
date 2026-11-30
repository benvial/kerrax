"""Mark every test by its directory (tests/unit is unit); share compiles under xdist."""

import contextlib
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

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


def _scan_lengths(jaxpr):
    """Lengths of every ``scan`` in a jaxpr, nested ones included."""
    lengths = set()
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "scan":
            lengths.add(eqn.params["length"])
        for value in eqn.params.values():
            for item in value if isinstance(value, (list, tuple)) else [value]:
                inner = getattr(item, "jaxpr", item)  # closed jaxprs
                if hasattr(inner, "eqns"):
                    lengths |= _scan_lengths(inner)
    return lengths


@pytest.fixture(scope="session")
def block_replay():
    """Switch the replay between its blocks and one block of :math:`K` slots.

    One block of :math:`K` slots is the flat replay.
    ``single()`` is a context manager; the patch reaches only programs traced after
    it, and jit caches keep the traces made with the other block shape, so ``single()``
    clears them on entry and exit. ``scan_lengths`` traces ``fn`` and returns the
    lengths of its scans, so a test can assert that the patch reached the program:
    one block of :math:`K` slots has a scan of length :math:`K`, the natural blocks
    have none.
    """
    import jax

    from kerrax import _replay

    @contextlib.contextmanager
    def single():
        # inner jits keep the traces they made with the other block shape
        jax.clear_caches()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(_replay, "_block_shape", lambda k: (1, k))
            try:
                yield
            finally:
                jax.clear_caches()

    def scan_lengths(fn, *args):
        return _scan_lengths(jax.make_jaxpr(fn)(*args).jaxpr)

    return SimpleNamespace(single=single, scan_lengths=scan_lengths)


@pytest.fixture(scope="session")
def compiled_temp_bytes():
    """Temp bytes of the compiled ``fn`` on the given abstract arguments, or None."""
    import jax

    def temp_bytes(fn, *specs):
        stats = jax.jit(fn).lower(*specs).compile().memory_analysis()
        return None if stats is None else stats.temp_size_in_bytes

    return temp_bytes
