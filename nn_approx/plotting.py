"""
Compatibility wrappers for legacy imports.

New code should import from:
    from nn_approx.plots import (
        plot_learning_curve, plot_fit_1d, plot_residual_hist, plot_surface_grid
    )
"""

from __future__ import annotations
import numpy as np

from .plots import (
    plot_learning_curve as plot_learning_curve,
    plot_residual_hist as plot_residual_hist,
    plot_surface_grid as plot_surface_grid,
    plot_fit_1d as _plot_fit_1d,
)

def plot_1d_fit(x_train, y_train, model, x_min=None, x_max=None, n=400, savepath=None):
    """Legacy helper that forwards to plots.plot_fit_1d."""
    if x_min is None:
        x_min = float(np.min(x_train))
    if x_max is None:
        x_max = float(np.max(x_train))

    xs = np.linspace(x_min, x_max, n).reshape(-1, 1)
    y_pred = model.predict(xs)

    # Draw a single curve (we don’t know a ground-truth function here).
    return _plot_fit_1d(
        xs, y_pred, y_pred,
        Xtest=x_train, Ytest=y_train,
        savepath=savepath,
        title="1D Function Approximation",
        show=False,
    )
