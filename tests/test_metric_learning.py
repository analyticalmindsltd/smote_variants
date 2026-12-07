"""
Testing the metric learning module.
"""

import numpy as np
import pytest

from smote_variants.metric_learning import (
    ITML,
    LSML,
    NCA,
    components_from_metric,
    initialize_prior,
    positive_negative_pairs,
)

X = np.array(
    [[1.764, 0.4, 0.979], [2.241, 1.868, -0.977], [0.95, -0.151, -0.103],
     [0.411, 0.144, 1.454], [0.761, 0.122, 0.444], [0.334, 1.494, -0.205],
     [0.313, -0.854, -2.553], [0.654, 0.864, -0.742], [2.27, -1.454, 0.046],
     [-0.187, 1.533, 1.469], [0.155, 0.378, -0.888], [-1.981, -0.348, 0.156],
     [2.73, 2.702, 1.113], [1.198, 0.451, 0.08], [-0.206, 3.451, 0.99],
     [1.062, 0.247, 2.277], [-0.114, 1.287, 0.605], [1.887, 0.989, 0.319],
     [1.472, 1.928, 1.567], [1.802, 0.866, 1.137], [0.828, 1.14, 0.687],
     [-0.226, 1.677, 1.098], [-0.13, 1.963, 0.593], [1.552, 2.229, 1.629]]
)  # fmt: skip
y = np.repeat([0, 1], 12)

# reference Mahalanobis matrices computed by metric-learn 0.7.0, which the
# implementations replace
REFERENCE = {
    "ITML": (
        ITML(random_state=5),
        [[0.1021281778, 0.0113570478, 0.0076983693],
         [0.0113570478, 0.1514392119, -0.026034769],
         [0.0076983693, -0.026034769, 0.1881479706]],
        1e-6,
    ),
    "ITML_random_prior": (
        ITML(random_state=5, prior="random"),
        [[0.0989056388, 0.0132564919, 0.0047454666],
         [0.0132564919, 0.1539249347, -0.0262746117],
         [0.0047454666, -0.0262746117, 0.1869983269]],
        1e-6,
    ),
    "LSML": (
        LSML(random_state=5),
        [[0.6809564083, 0.0165770344, -0.0305016377],
         [0.0165770344, 0.7133424502, -0.0740834967],
         [-0.0305016377, -0.0740834967, 0.8644189022]],
        1e-6,
    ),
    "NCA": (
        NCA(),
        [[152.3310379291, 125.8966115896, 161.5185545286],
         [125.8966115896, 139.0769002166, 40.4449700785],
         [161.5185545286, 40.4449700785, 418.5727984125]],
        1e-3,
    ),
}  # fmt: skip


@pytest.mark.parametrize("name", REFERENCE)
def test_reference_values(name):
    """
    Testing the equivalence with the metric-learn package.
    """
    estimator, reference, rtol = REFERENCE[name]
    metric = estimator.fit(X, y).get_mahalanobis_matrix()
    np.testing.assert_allclose(metric, reference, rtol=rtol, atol=1e-8)


@pytest.mark.parametrize("estimator", [ITML, LSML, NCA])
def test_metric_properties(estimator):
    """
    Testing that the learned metrics are symmetric positive semi-definite,
    the transformation is consistent and the fitting is reproducible.
    """
    metric = estimator(random_state=3).fit(X, y).get_mahalanobis_matrix()

    assert metric.shape == (3, 3)
    np.testing.assert_allclose(metric, metric.T, atol=1e-10)
    assert np.linalg.eigvalsh(metric).min() >= -1e-10

    fitted = estimator(random_state=3).fit(X, y)
    diff = X[0] - X[1]
    transformed = fitted.transform(X[:2])
    np.testing.assert_allclose(
        np.sum((transformed[0] - transformed[1]) ** 2),
        diff @ fitted.get_mahalanobis_matrix() @ diff,
    )

    np.testing.assert_array_equal(
        metric, estimator(random_state=3).fit(X, y).get_mahalanobis_matrix()
    )


@pytest.mark.filterwarnings("ignore:Only generated")
def test_multiclass():
    """
    Testing the metric learners with more than two classes.
    """
    y_3 = np.arange(len(X)) % 3
    for estimator in [ITML(random_state=1), LSML(random_state=1), NCA()]:
        assert estimator.fit(X, y_3).get_mahalanobis_matrix().shape == (3, 3)


def test_positive_negative_pairs():
    """
    Testing the sampling of the constraints.
    """
    a, b, c, d = positive_negative_pairs(y, 10, random_state=5)

    assert len(a) == len(b) == len(c) == len(d) == 10
    assert np.all(y[a] == y[b])
    assert np.all(a != b)
    assert np.all(y[c] != y[d])
    assert len(set(zip(a, b, strict=True))) == 10

    # not enough distinct positive pairs in a tiny dataset
    with pytest.warns(UserWarning, match="Only generated"):
        a, b, c, d = positive_negative_pairs(
            np.array([0, 0, 1, 1]), 10, same_length=True, random_state=5
        )
    assert len(a) == len(c)

    # a single class yields no negative pairs
    with pytest.warns(UserWarning, match="Only generated 0 negative"):
        _, _, c, d = positive_negative_pairs(np.zeros(5, dtype=int), 3, random_state=5)
    assert len(c) == len(d) == 0


def test_explicit_constraints_and_bounds():
    """
    Testing ITML with explicit pairs and bounds, and LSML with explicit
    quadruplets and weights.
    """
    pairs = np.stack([X[[0, 1]], X[[2, 3]], X[[0, 12]], X[[5, 20]]])
    labels = np.array([1, 1, -1, -1])
    itml = ITML(max_iter=10).fit_pairs(pairs, labels, bounds=[0.5, 2.0])
    np.testing.assert_array_equal(itml.bounds_, [0.5, 2.0])

    with pytest.raises(ValueError):
        ITML().fit_pairs(pairs, labels, bounds=[1.0])

    quadruplets = np.stack([X[[0, 1, 0, 12]], X[[2, 3, 5, 20]]])
    lsml = LSML().fit_quadruplets(quadruplets, weights=[1.0, 3.0])
    np.testing.assert_allclose(lsml.w_, [0.25, 0.75])


def test_prior_and_components():
    """
    Testing the prior initialization and the decomposition of metrics.
    """
    np.testing.assert_array_equal(initialize_prior(2, "identity"), np.eye(2))

    matrix = np.array([[2.0, 0.5], [0.5, 1.0]])
    prior, inverse = initialize_prior(2, matrix, return_inverse=True)
    np.testing.assert_allclose(prior @ inverse, np.eye(2), atol=1e-12)

    with pytest.raises(ValueError):
        initialize_prior(3, matrix)
    with pytest.raises(np.linalg.LinAlgError):
        initialize_prior(2, -matrix)
    with pytest.raises(ValueError):
        initialize_prior(2, "unknown")

    for metric in [matrix, np.diag([4.0, 0.0]), np.array([[1.0, 1.0], [1.0, 1.0]])]:
        components = components_from_metric(metric)
        np.testing.assert_allclose(components.T @ components, metric, atol=1e-12)

    with pytest.raises(ValueError):
        components_from_metric(np.array([[1.0, 2.0], [0.0, 1.0]]))


def test_nca_initializations():
    """
    Testing the initializations of NCA.
    """
    for init, n_components in [
        ("identity", None),
        ("random", None),
        ("pca", 2),
        ("lda", 1),
        ("auto", 2),
        (np.eye(2, 3), 2),
    ]:
        nca = NCA(init=init, n_components=n_components, max_iter=5, random_state=2)
        components = nca.fit(X, y).components_
        assert components.shape == (n_components or 3, 3)

    with pytest.raises(ValueError):
        NCA(init="unknown").fit(X, y)
    with pytest.raises(ValueError):
        NCA(n_components=4).fit(X, y)
