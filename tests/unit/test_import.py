import re

import kerrax


def test_version_is_a_release_string():
    assert re.fullmatch(r"\d+\.\d+\.\d+.*", kerrax.__version__)
