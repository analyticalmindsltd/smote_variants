"""
Information Theoretic Metric Learning (ITML).

J. V. Davis, B. Kulis, P. Jain, S. Sra, I. S. Dhillon: Information-theoretic
metric learning, Proceedings of ICML, 2007, pp. 209--216.

The implementation follows the algorithm of the paper and the conventions
(default parameters, constraint sampling) of the ``metric-learn`` package,
which used to provide this functionality to ``smote_variants``.
"""

import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_X_y

from .._typing import RandomStateType
from ._base import MahalanobisMixin, components_from_metric, initialize_prior
from ._constraints import positive_negative_pairs

__all__ = ["ITML"]


class ITML(MahalanobisMixin):
    """
    Supervised Information Theoretic Metric Learning.

    Pairs of samples with equal labels are constrained to have small
    distances, pairs with different labels large distances, while the learned
    Mahalanobis matrix is kept close to the prior in terms of the LogDet
    divergence.

    Attributes:
        components_ (np.ndarray): ``L`` with ``M = L.T @ L``
        bounds_ (np.ndarray): the lower and upper distance bounds used
        n_iter_ (int): the number of iterations performed
    """

    def __init__(
        self,
        gamma: float = 1.0,
        max_iter: int = 1000,
        tol: float = 1e-3,
        n_constraints: int | None = None,
        prior: str | np.ndarray = "identity",
        random_state: RandomStateType = None,
    ) -> None:
        """
        Constructor of the metric learner

        Args:
            gamma (float): the slack trade-off parameter, larger values
                            enforce the constraints more strictly
            max_iter (int): the maximum number of iterations
            tol (float): the convergence tolerance
            n_constraints (int/None): the number of positive and negative
                                        constraints, ``20 * n_classes**2``
                                        if None
            prior (str/np.ndarray): the prior matrix, 'identity', 'random'
                                    or an explicit positive definite matrix
            random_state (None/int/np.random.RandomState): the random state
        """
        self.gamma = gamma
        self.max_iter = max_iter
        self.tol = tol
        self.n_constraints = n_constraints
        self.prior = prior
        self.random_state = random_state

    def fit(self, X, y, bounds=None):
        """
        Fit the metric learner.

        Args:
            X (array-like): the data, shape (n_samples, n_features)
            y (array-like): the labels
            bounds (None/array-like): the lower and upper distance bounds,
                                        the 5th and 95th percentiles of the
                                        pairwise distances if None

        Returns:
            ITML: the fitted object
        """
        X, y = check_X_y(X, y, ensure_min_samples=2, dtype=np.float64)

        n_constraints = self.n_constraints
        if n_constraints is None:
            n_constraints = 20 * len(np.unique(y)) ** 2

        a, b, c, d = positive_negative_pairs(
            y, n_constraints, random_state=self.random_state
        )
        indices = np.vstack((np.column_stack((a, b)), np.column_stack((c, d))))
        pair_labels = np.concatenate(
            [np.ones(len(a), dtype=int), -np.ones(len(c), dtype=int)]
        )

        return self.fit_pairs(X[indices], pair_labels, bounds=bounds)

    def fit_pairs(self, pairs, pair_labels, bounds=None):
        """
        Fit the metric learner to explicit pairwise constraints.

        Args:
            pairs (array-like): the pairs, shape (n_pairs, 2, n_features)
            pair_labels (array-like): 1 for similar, -1 for dissimilar pairs
            bounds (None/array-like): the lower and upper distance bounds

        Returns:
            ITML: the fitted object
        """
        pairs = np.asarray(pairs, dtype=np.float64)
        pair_labels = np.asarray(pair_labels)

        if bounds is None:
            unique_points = np.unique(np.vstack(pairs), axis=0)
            self.bounds_ = np.percentile(pairwise_distances(unique_points), (5, 95))
        else:
            self.bounds_ = np.asarray(bounds, dtype=np.float64).ravel()
            if self.bounds_.size != 2:
                raise ValueError("bounds must contain exactly two elements")
        self.bounds_[self.bounds_ == 0] = 1e-9

        metric = initialize_prior(
            pairs.shape[2], self.prior, check_random_state(self.random_state)
        )

        pos_diffs = pairs[pair_labels == 1, 0, :] - pairs[pair_labels == 1, 1, :]
        neg_diffs = pairs[pair_labels == -1, 0, :] - pairs[pair_labels == -1, 1, :]
        # pairs of identical points carry no information and would lead to
        # division by zero
        pos_diffs = pos_diffs[np.any(pos_diffs != 0, axis=1)]
        neg_diffs = neg_diffs[np.any(neg_diffs != 0, axis=1)]
        n_pos = len(pos_diffs)

        gamma = self.gamma
        gamma_proj = 1.0 if np.isinf(gamma) else gamma / (gamma + 1.0)
        lambdas = np.zeros(n_pos + len(neg_diffs))
        lambdas_old = np.zeros_like(lambdas)
        pos_bhat = np.full(n_pos, self.bounds_[0])
        neg_bhat = np.full(len(neg_diffs), self.bounds_[1])

        iteration = 0
        for iteration in range(self.max_iter):  # noqa: B007
            # Bregman projections to the similarity constraints
            for idx, diff in enumerate(pos_diffs):
                wtw = diff @ metric @ diff
                alpha = min(
                    lambdas[idx], gamma_proj * (1.0 / wtw - 1.0 / pos_bhat[idx])
                )
                lambdas[idx] -= alpha
                beta = alpha / (1.0 - alpha * wtw)
                pos_bhat[idx] = 1.0 / ((1.0 / pos_bhat[idx]) + (alpha / gamma))
                metric_diff = metric @ diff
                metric += np.outer(metric_diff, metric_diff * beta)

            # Bregman projections to the dissimilarity constraints
            for idx, diff in enumerate(neg_diffs):
                wtw = diff @ metric @ diff
                alpha = min(
                    lambdas[idx + n_pos],
                    gamma_proj * (1.0 / neg_bhat[idx] - 1.0 / wtw),
                )
                lambdas[idx + n_pos] -= alpha
                beta = -alpha / (1.0 + alpha * wtw)
                neg_bhat[idx] = 1.0 / ((1.0 / neg_bhat[idx]) - (alpha / gamma))
                metric_diff = metric @ diff
                metric += np.outer(metric_diff, metric_diff * beta)

            normsum = np.linalg.norm(lambdas) + np.linalg.norm(lambdas_old)
            if normsum == 0:
                break
            if np.abs(lambdas_old - lambdas).sum() / normsum < self.tol:
                break
            lambdas_old = lambdas.copy()

        self.n_iter_ = iteration
        self.components_ = components_from_metric(metric)
        return self
