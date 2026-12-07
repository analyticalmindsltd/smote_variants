"""
Least Squared-residual Metric Learning (LSML).

E. Y. Liu, Z. Guo, X. Zhang, V. Jojic, W. Wang: Metric Learning from Relative
Comparisons by Minimizing Squared Residual, Proceedings of ICDM, 2012,
pp. 978--983.

The implementation follows the algorithm of the paper and the conventions
(default parameters, constraint sampling) of the ``metric-learn`` package,
which used to provide this functionality to ``smote_variants``.
"""

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import eigh
from sklearn.utils.validation import check_X_y

from .._typing import RandomStateType
from ._base import MahalanobisMixin, components_from_metric, initialize_prior
from ._constraints import positive_negative_pairs

__all__ = ["LSML"]


class LSML(MahalanobisMixin):
    """
    Supervised Least Squared-residual Metric Learning.

    Relative comparisons ``d(a, b) < d(c, d)`` are sampled with ``a, b``
    having equal and ``c, d`` having different labels. The violations of the
    comparisons are penalized by a squared residual loss, and the learned
    Mahalanobis matrix is regularized towards the prior by the LogDet
    divergence.

    Attributes:
        components_ (np.ndarray): ``L`` with ``M = L.T @ L``
        n_iter_ (int): the number of iterations performed
    """

    def __init__(
        self,
        tol: float = 1e-3,
        max_iter: int = 1000,
        prior: str | np.ndarray = "identity",
        n_constraints: int | None = None,
        weights: ArrayLike | None = None,
        random_state: RandomStateType = None,
    ) -> None:
        """
        Constructor of the metric learner

        Args:
            tol (float): the convergence tolerance on the gradient norm
            max_iter (int): the maximum number of iterations
            prior (str/np.ndarray): the prior matrix, 'identity', 'random'
                                    or an explicit positive definite matrix
            n_constraints (int/None): the number of comparisons,
                                        ``20 * n_classes**2`` if None
            weights (None/array-like): the weights of the comparisons
            random_state (None/int/np.random.RandomState): the random state
        """
        self.tol = tol
        self.max_iter = max_iter
        self.prior = prior
        self.n_constraints = n_constraints
        self.weights = weights
        self.random_state = random_state

    def fit(self, X, y):
        """
        Fit the metric learner.

        Args:
            X (array-like): the data, shape (n_samples, n_features)
            y (array-like): the labels

        Returns:
            LSML: the fitted object
        """
        X, y = check_X_y(X, y, ensure_min_samples=2, dtype=np.float64)

        n_constraints = self.n_constraints
        if n_constraints is None:
            n_constraints = 20 * len(np.unique(y)) ** 2

        indices = np.column_stack(
            positive_negative_pairs(
                y, n_constraints, same_length=True, random_state=self.random_state
            )
        )
        return self.fit_quadruplets(X[indices], weights=self.weights)

    def fit_quadruplets(self, quadruplets, weights=None):
        """
        Fit the metric learner to explicit relative comparisons.

        Args:
            quadruplets (array-like): shape (n_comparisons, 4, n_features),
                                        each row (a, b, c, d) encoding the
                                        comparison d(a, b) < d(c, d)
            weights (None/array-like): the weights of the comparisons

        Returns:
            LSML: the fitted object
        """
        quadruplets = np.asarray(quadruplets, dtype=np.float64)
        diff_ab = quadruplets[:, 0, :] - quadruplets[:, 1, :]
        diff_cd = quadruplets[:, 2, :] - quadruplets[:, 3, :]

        if weights is None:
            self.w_ = np.ones(diff_ab.shape[0])
        else:
            self.w_ = np.array(weights, dtype=np.float64)
        self.w_ /= self.w_.sum()

        metric, prior_inv = initialize_prior(
            quadruplets.shape[2], self.prior, self.random_state, return_inverse=True
        )

        step_sizes = np.logspace(-10, 0, 10)
        best_loss = self._total_loss(metric, diff_ab, diff_cd, prior_inv)

        iteration = 0
        for iteration in range(1, self.max_iter + 1):  # noqa: B007
            grad = self._gradient(metric, diff_ab, diff_cd, prior_inv)
            grad_norm = np.linalg.norm(grad)
            if grad_norm < self.tol:
                break

            best_metric = None
            for step_size in step_sizes:
                candidate = metric - (step_size / grad_norm) * grad
                # projection to the cone of positive definite matrices
                eigval, eigvec = eigh(candidate)
                candidate = eigvec @ (np.maximum(eigval, 1e-8) * eigvec).T
                loss = self._total_loss(candidate, diff_ab, diff_cd, prior_inv)
                if loss < best_loss:
                    best_loss = loss
                    best_metric = candidate

            if best_metric is None:
                break
            metric = best_metric

        self.n_iter_ = iteration
        self.components_ = components_from_metric(metric)
        return self

    def _comparison_loss(self, metric, diff_ab, diff_cd):
        """
        The weighted squared residual loss of the violated comparisons.
        """
        dist_ab = np.sum((diff_ab @ metric) * diff_ab, axis=1)
        dist_cd = np.sum((diff_cd @ metric) * diff_cd, axis=1)
        violations = dist_ab > dist_cd
        return self.w_[violations] @ (
            (np.sqrt(dist_ab[violations]) - np.sqrt(dist_cd[violations])) ** 2
        )

    def _total_loss(self, metric, diff_ab, diff_cd, prior_inv):
        """
        The comparison loss plus the LogDet regularization.
        """
        sign, logdet = np.linalg.slogdet(metric)
        reg_loss = np.sum(metric * prior_inv) - sign * logdet
        return self._comparison_loss(metric, diff_ab, diff_cd) + reg_loss

    def _gradient(self, metric, diff_ab, diff_cd, prior_inv):
        """
        The gradient of the total loss.
        """
        gradient = prior_inv - np.linalg.inv(metric)
        dist_ab = np.sum((diff_ab @ metric) * diff_ab, axis=1)
        dist_cd = np.sum((diff_cd @ metric) * diff_cd, axis=1)
        violations = dist_ab > dist_cd

        for v_ab, d_ab, v_cd, d_cd in zip(
            diff_ab[violations],
            dist_ab[violations],
            diff_cd[violations],
            dist_cd[violations],
            strict=True,
        ):
            gradient += (1 - np.sqrt(d_cd / d_ab)) * np.outer(v_ab, v_ab) + (
                1 - np.sqrt(d_ab / d_cd)
            ) * np.outer(v_cd, v_cd)

        return gradient
