"""
nn_approx package

Utilities for function approximation: datasets, metrics,
a NumPy MLP, and plotting helpers.
"""

__version__ = "0.1.0"

# Public submodules (importable as `nn_approx.data`, etc.)
__all__ = ["data", "metrics", "models", "plots", "utils"]

# Convenience re-exports (so users can import from the top-level if they wish)
from .models import MLPRegressor
from .metrics import mse
from .utils import train_val_test_split

# (Optional) dataset helpers; keep if you want top-level access
# from .data import make_sine, make_surface2d
