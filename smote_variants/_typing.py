"""
Type aliases used in the annotations of the package.
"""

from typing import Any, TypeAlias

import numpy as np

__all__ = ["ClassifierSpec", "OversamplerSpec", "RandomStateType"]

# the accepted initializers of random states
RandomStateType: TypeAlias = (
    int | np.integer | np.random.RandomState | np.random.Generator | None
)

# the specification of an oversampler by (module, class name, parameters)
OversamplerSpec: TypeAlias = tuple[str, str, dict[str, Any]]

# the specification of a classifier by (module, class name, parameters)
ClassifierSpec: TypeAlias = tuple[str, str, dict[str, Any]]
