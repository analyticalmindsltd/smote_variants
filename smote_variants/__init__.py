"""
This module brings together all functionalities.
"""

from ._version import __version__

__author__ = "György Kovács"
__license__ = "MIT"
__email__ = "gyuriofkovacs@gmail.com"

from . import (
    base,
    classifiers,
    config,
    datasets,
    evaluation,
    multiclassoversampling,
    queries,
    visualization,
)
from .multiclassoversampling import *
from .oversampling import *
from .queries import *
