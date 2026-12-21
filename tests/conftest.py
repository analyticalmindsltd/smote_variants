"""
Common test configuration.
"""

import importlib.util

import pytest

HAS_TENSORFLOW = importlib.util.find_spec("tensorflow") is not None


def pytest_collection_modifyitems(config, items):  # pylint: disable=unused-argument
    """
    Skipping the tests of the oversamplers requiring the optional tensorflow
    dependency when it is not installed.
    """
    if HAS_TENSORFLOW:
        return

    skip = pytest.mark.skip(reason="tensorflow is not installed")
    for item in items:
        callspec = getattr(item, "callspec", None)
        params = callspec.params.values() if callspec is not None else ()
        if any(getattr(param, "__name__", None) == "DEAGO" for param in params) or (
            "deago" in item.nodeid.lower()
        ):
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def isolated_working_directory(tmp_path, monkeypatch):
    """
    Running each test in its own working directory, as many tests create
    and remove caches with relative paths, which would collide when the
    tests are run in parallel (pytest -n).
    """
    monkeypatch.chdir(tmp_path)
