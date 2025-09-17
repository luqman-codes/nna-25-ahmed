"""
nn_approx package
Utilities for function approximation: datasets, metrics, a NumPy MLP, and plotting helpers.
"""

__all__ = ["data", "metrics", "models", "plots"]  # 'plotting' stays as a legacy import

__version__ = "0.1.0"

# Convenience re-exports (handy in notebooks)
from .models import MLPRegressor  # noqa: F401
from .data import make_sine  # noqa: F401

...

