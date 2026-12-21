"""
Testing the handling of missing optional dependencies.
"""

import sys

import pytest

from smote_variants.oversampling._deago import import_tensorflow
from smote_variants.visualization._visualization import _import_plotting_libraries


def test_tensorflow_missing(monkeypatch):
    """
    Testing the error message when tensorflow is not installed.
    """
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    with pytest.raises(ImportError, match=r"smote_variants\[deep\]"):
        import_tensorflow()


def test_plotting_libraries_missing(monkeypatch):
    """
    Testing the error message when the plotting libraries are not installed.
    """
    monkeypatch.setitem(sys.modules, "seaborn", None)
    with pytest.raises(ImportError, match=r"smote_variants\[visualization\]"):
        _import_plotting_libraries()


def test_lazy_imports():
    """
    Testing that importing the package does not import the heavy optional
    dependencies.
    """
    import subprocess  # pylint: disable=import-outside-toplevel

    code = (
        "import sys, smote_variants; "
        "print(any(m in sys.modules for m in ('tensorflow', 'seaborn', 'matplotlib')))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"
