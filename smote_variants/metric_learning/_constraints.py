"""
Sampling pairwise similarity/dissimilarity constraints from labeled data.
"""

import warnings

import numpy as np
from sklearn.utils import check_random_state

__all__ = ["positive_negative_pairs", "sample_pairs"]


def sample_pairs(
    y: np.ndarray,
    n_constraints: int,
    *,
    same_label: bool,
    random_state: np.random.RandomState,
    max_iter: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sample distinct pairs of indices with equal (or different) labels.

    The pairs are collected into a ``set``, as in the reference
    implementation of the ``metric-learn`` package: the iteration order of a
    set of integer tuples is deterministic, and keeping it makes the learned
    metrics identical to those obtained with ``metric-learn``.

    Args:
        y (np.ndarray): the labels
        n_constraints (int): the number of pairs to sample
        same_label (bool): whether to sample pairs of equal labels
        random_state (np.random.RandomState): the random state
        max_iter (int): the maximum number of sampling rounds

    Returns:
        np.ndarray, np.ndarray: the indices of the first and second elements
    """
    y = np.asarray(y)
    n_samples = len(y)
    pairs: set[tuple[int, int]] = set()
    iteration = 0
    while iteration < max_iter and len(pairs) < n_constraints:
        n_missing = n_constraints - len(pairs)
        for a_idx in random_state.randint(n_samples, size=n_missing):
            if same_label:
                mask = y[a_idx] == y
                mask[a_idx] = False  # avoiding identity pairs
            else:
                mask = y[a_idx] != y
            (b_choices,) = np.where(mask)
            if len(b_choices) > 0:
                pairs.add((a_idx, random_state.choice(b_choices)))
        iteration += 1

    if len(pairs) < n_constraints:
        warnings.warn(
            f"Only generated {len(pairs)} "
            f"{'positive' if same_label else 'negative'} constraints "
            f"(requested {n_constraints})",
            stacklevel=2,
        )

    pairs_array = np.array(list(pairs)[:n_constraints], dtype=int).reshape(-1, 2)
    return pairs_array[:, 0], pairs_array[:, 1]


def positive_negative_pairs(
    y: np.ndarray,
    n_constraints: int,
    *,
    same_length: bool = False,
    random_state=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample positive (equal label) and negative (different label) pairs.

    Args:
        y (np.ndarray): the labels
        n_constraints (int): the number of positive and negative pairs
        same_length (bool): whether to truncate the positive and negative
                            pairs to the same number
        random_state (None/int/np.random.RandomState): the random state

    Returns:
        np.ndarray, np.ndarray, np.ndarray, np.ndarray: the indices of the
            positive pairs (a, b) and the negative pairs (c, d)
    """
    random_state = check_random_state(random_state)
    a, b = sample_pairs(y, n_constraints, same_label=True, random_state=random_state)
    c, d = sample_pairs(y, n_constraints, same_label=False, random_state=random_state)

    if same_length and len(a) != len(c):
        n_pairs = min(len(a), len(c))
        return a[:n_pairs], b[:n_pairs], c[:n_pairs], d[:n_pairs]

    return a, b, c, d
