"""
Common building blocks of the Mahalanobis metric learners.
"""

import numpy as np
from scipy.linalg import pinvh
from sklearn.base import BaseEstimator
from sklearn.datasets import make_spd_matrix
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted

__all__ = [
    "MahalanobisMixin",
    "components_from_metric",
    "initialize_prior",
]


def components_from_metric(metric: np.ndarray) -> np.ndarray:
    """
    Decompose a positive semi-definite metric ``M`` into ``L`` with
    ``M = L.T @ L``.

    Args:
        metric (np.ndarray): a symmetric positive semi-definite matrix

    Returns:
        np.ndarray: the matrix ``L``

    Raises:
        ValueError: if the metric is not symmetric
    """
    metric = np.asarray(metric, dtype=float)
    if not np.allclose(metric, metric.T):
        raise ValueError("The metric must be symmetric.")

    if np.array_equal(metric, np.diag(np.diag(metric))):
        return np.diag(np.sqrt(np.maximum(0.0, np.diag(metric))))

    try:
        return np.linalg.cholesky(metric).T
    except np.linalg.LinAlgError:
        eigval, eigvec = np.linalg.eigh(metric)
        return eigvec.T * np.sqrt(np.maximum(0.0, eigval[:, None]))


def initialize_prior(
    n_features: int,
    prior: str | np.ndarray,
    random_state=None,
    *,
    return_inverse: bool = False,
):
    """
    Initialize the prior Mahalanobis matrix of a metric learner.

    Args:
        n_features (int): the dimensionality
        prior (str/np.ndarray): 'identity', 'random' (a random symmetric
                                positive definite matrix) or an explicit
                                symmetric positive definite matrix
        random_state (None/int/np.random.RandomState): the random state used
                                                       for the 'random' prior
        return_inverse (bool): whether to return the inverse, too

    Returns:
        np.ndarray or (np.ndarray, np.ndarray): the prior (and its inverse)
    """
    if isinstance(prior, np.ndarray):
        matrix = np.asarray(prior, dtype=float)
        if matrix.shape != (n_features, n_features):
            raise ValueError(
                f"The prior must have shape ({n_features}, {n_features}), "
                f"got {matrix.shape}."
            )
        if np.linalg.eigvalsh(matrix).min() <= 0:
            raise np.linalg.LinAlgError("The prior must be strictly positive definite.")
        inverse = pinvh(matrix)
    elif prior == "identity":
        matrix = np.eye(n_features)
        inverse = matrix.copy()
    elif prior == "random":
        matrix = make_spd_matrix(
            n_features, random_state=check_random_state(random_state)
        )
        inverse = pinvh(matrix)
    else:
        raise ValueError(
            f"Unknown prior {prior!r}, use 'identity', 'random' or an array."
        )

    if return_inverse:
        return matrix, inverse
    return matrix


class MahalanobisMixin(BaseEstimator):
    """
    Mixin for metric learners which learn a Mahalanobis matrix
    ``M = L.T @ L``, with ``L`` stored as ``components_``.
    """

    def get_mahalanobis_matrix(self) -> np.ndarray:
        """
        The learned Mahalanobis matrix.

        Returns:
            np.ndarray: the matrix ``M = L.T @ L``
        """
        check_is_fitted(self, "components_")
        return self.components_.T @ self.components_

    def transform(self, X) -> np.ndarray:
        """
        Embed the data into the space where the Euclidean distance equals
        the learned Mahalanobis distance.

        Args:
            X (array-like): the data, shape (n_samples, n_features)

        Returns:
            np.ndarray: the transformed data
        """
        check_is_fitted(self, "components_")
        return np.asarray(X, dtype=float) @ self.components_.T
