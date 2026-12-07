"""
Mahalanobis metric learning.

Implementations of the metric learning techniques used for the
metric learning driven nearest neighbor queries of the oversamplers:

    * ``ITML``: Information Theoretic Metric Learning,
    * ``LSML``: Least Squared-residual Metric Learning,
    * ``NCA``: Neighborhood Components Analysis.

These replace the dependency on the ``metric-learn`` package, and produce
the same results for the same random states.
"""

from ._base import MahalanobisMixin, components_from_metric, initialize_prior
from ._constraints import positive_negative_pairs, sample_pairs
from ._itml import ITML
from ._lsml import LSML
from ._nca import NCA

__all__ = [
    "ITML",
    "LSML",
    "NCA",
    "MahalanobisMixin",
    "components_from_metric",
    "initialize_prior",
    "positive_negative_pairs",
    "sample_pairs",
]
