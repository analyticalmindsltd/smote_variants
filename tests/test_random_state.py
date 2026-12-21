"""
Testing the handling of random states.
"""

import subprocess
import sys

import numpy as np
import pytest

from smote_variants import SMOTE
from smote_variants.datasets import load_illustration_2_class

dataset = load_illustration_2_class()
X, y = dataset["data"], dataset["target"]


def test_generator():
    """
    Testing that numpy Generators are accepted and lead to reproducible
    results, advancing the state of the Generator.
    """
    rng = np.random.default_rng(5)
    X_a, _ = SMOTE(random_state=rng).sample(X, y)
    X_b, _ = SMOTE(random_state=rng).sample(X, y)
    X_c, _ = SMOTE(random_state=np.random.default_rng(5)).sample(X, y)

    np.testing.assert_array_equal(X_a, X_c)
    assert not np.array_equal(X_a, X_b)


def test_numpy_integer_seed():
    """
    Testing that numpy integers are accepted as seeds.
    """
    X_a, _ = SMOTE(random_state=np.int64(5)).sample(X, y)
    X_b, _ = SMOTE(random_state=5).sample(X, y)

    np.testing.assert_array_equal(X_a, X_b)
    assert SMOTE(random_state=np.int64(5)).get_params()["random_state"] == 5


def test_invalid_random_state():
    """
    Testing the rejection of invalid random states.
    """
    with pytest.raises(ValueError):
        SMOTE(random_state="5")


def test_import_does_not_seed_globally():
    """
    Testing that importing the package does not alter the global random state.
    """
    code = (
        "import numpy as np; np.random.seed(1); a = np.random.get_state()[1].copy(); "
        "import smote_variants; "
        "print(bool((a == np.random.get_state()[1]).all()))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "True"
