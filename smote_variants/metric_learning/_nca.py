"""
Neighborhood Components Analysis (NCA).

J. Goldberger, G. Hinton, S. Roweis, R. Salakhutdinov: Neighbourhood
Components Analysis, Advances in Neural Information Processing Systems 17,
2005, pp. 513--520.

The implementation follows the algorithm of the paper and the conventions
(default parameters, initialization) of the ``metric-learn`` package,
which used to provide this functionality to ``smote_variants``.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import pairwise_distances
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_X_y

from .._typing import RandomStateType
from ._base import MahalanobisMixin

__all__ = ["NCA"]


class NCA(MahalanobisMixin):
    """
    Neighborhood Components Analysis.

    Learns a linear transformation maximizing the expected leave-one-out
    accuracy of a stochastic nearest neighbor classifier.

    Attributes:
        components_ (np.ndarray): the linear transformation ``L`` with
                                    ``M = L.T @ L``
        n_iter_ (int): the number of loss evaluations
    """

    def __init__(
        self,
        n_components: int | None = None,
        init: str | np.ndarray = "auto",
        max_iter: int = 100,
        tol: float | None = None,
        random_state: RandomStateType = None,
    ) -> None:
        """
        Constructor of the metric learner

        Args:
            n_components (int/None): the dimensionality of the embedding,
                                        the number of features if None
            init (str/np.ndarray): the initial linear transformation, 'auto',
                                    'identity', 'random', 'pca', 'lda' or an
                                    array of shape (n_components, n_features)
            max_iter (int): the maximum number of L-BFGS-B iterations
            tol (float/None): the convergence tolerance of the optimizer
            random_state (None/int/np.random.RandomState): the random state
        """
        self.n_components = n_components
        self.init = init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, X, y):
        """
        Fit the metric learner.

        Args:
            X (array-like): the data, shape (n_samples, n_features)
            y (array-like): the labels

        Returns:
            NCA: the fitted object
        """
        X, y = check_X_y(X, y, ensure_min_samples=2, dtype=np.float64)
        n_features = X.shape[1]

        n_components = self.n_components
        if n_components is None:
            n_components = n_features
        if not 0 < n_components <= n_features:
            raise ValueError(f"n_components must be in [1, {n_features}]")

        transformation = self._initialize(X, y, n_components)
        mask = y[:, np.newaxis] == y[np.newaxis, :]

        self.n_iter_ = 0
        result = minimize(
            fun=self._loss_grad,
            x0=transformation.ravel(),
            args=(X, mask),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": self.max_iter},
            tol=self.tol,
        )

        self.components_ = result.x.reshape(-1, n_features)
        self.n_iter_ = result.nit
        return self

    def _initialize(self, X, y, n_components):
        """
        Initialize the linear transformation.

        Args:
            X (np.ndarray): the data
            y (np.ndarray): the labels
            n_components (int): the dimensionality of the embedding

        Returns:
            np.ndarray: the initial transformation
        """
        random_state = check_random_state(self.random_state)
        n_samples, n_features = X.shape

        if isinstance(self.init, np.ndarray):
            return np.asarray(self.init, dtype=np.float64)

        init = self.init
        if init == "auto":
            n_classes = len(np.unique(y))
            if n_components <= min(n_features, n_classes - 1):
                init = "lda"
            elif n_components < min(n_features, n_samples):
                init = "pca"
            else:
                init = "identity"

        if init == "identity":
            return np.eye(n_components, n_features)
        if init == "random":
            return random_state.randn(n_components, n_features)
        if init == "pca":
            return (
                PCA(n_components=n_components, random_state=random_state)
                .fit(X)
                .components_
            )
        if init == "lda":
            lda = LinearDiscriminantAnalysis(n_components=n_components).fit(X, y)
            return lda.scalings_.T[:n_components]

        raise ValueError(f"Unknown initialization {init!r}")

    def _loss_grad(self, transformation, X, mask):
        """
        The negated NCA objective and its gradient.

        Args:
            transformation (np.ndarray): the flattened transformation
            X (np.ndarray): the data
            mask (np.ndarray): the mask of pairs with equal labels

        Returns:
            float, np.ndarray: the loss and its gradient
        """
        transformation = transformation.reshape(-1, X.shape[1])
        X_embedded = X @ transformation.T

        # the softmax of the negative squared distances
        p_ij = pairwise_distances(X_embedded, squared=True)
        np.fill_diagonal(p_ij, np.inf)
        p_ij = np.exp(-p_ij - logsumexp(-p_ij, axis=1)[:, np.newaxis])

        masked_p_ij = p_ij * mask
        p_i = masked_p_ij.sum(axis=1, keepdims=True)
        loss = p_i.sum()

        weighted_p_ij = masked_p_ij - p_ij * p_i
        weighted_p_ij_sym = weighted_p_ij + weighted_p_ij.T
        np.fill_diagonal(weighted_p_ij_sym, -weighted_p_ij.sum(axis=0))
        gradient = 2 * (X_embedded.T @ weighted_p_ij_sym) @ X

        self.n_iter_ += 1
        return -loss, -gradient.ravel()
