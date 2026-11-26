"""Mark every test by its directory (tests/unit is unit)."""

from pathlib import Path

import pytest

_TIERS = ("unit", "verification")


def pytest_collection_modifyitems(items):
    for item in items:
        for tier in _TIERS:
            if tier in Path(item.fspath).parts:
                item.add_marker(getattr(pytest.mark, tier))
