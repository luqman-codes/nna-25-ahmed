from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def _ensure_parent(path: Path | str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p

def _resolve_out(out, savepath):
    # Allow both names for backward-compatibility (tests use 'savepath')
    out = savepath if savepath is not None else out
    if out is None:
        raise ValueError("Provide either 'out' or 'savepath'.")
    return _ensure_parent(out)

def plot_learning_curve(loss_history,
                        out: str | Path | None = None, *,
                        savepath: str | Path | None = None,
                        title: str = "Learning Curve",
                        show: bool = True):
    out = _resolve_out(out, savepath)
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(loss_history) + 1), loss_history, label="train loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss (MSE)"); plt.title(title)
    plt.grid(True); plt.legend()
    plt.savefig(out, bbox_inches="tight")
    if show: plt.show()
    plt.close()
    return str(out)   # ← return string

def plot_fit_1d(xs, y_true, y_pred,
                Xtest=None, Ytest=None,
                out: str | Path | None = None, *,
                savepath: str | Path | None = None,
                title: str = "Fit",
                show: bool = True):
    out = _resolve_out(out, savepath)
    plt.figure(figsize=(6, 4))
    plt.plot(xs, y_true, label="true")
    plt.plot(xs, y_pred, label="pred")
    if Xtest is not None and Ytest is not None:
        plt.scatter(Xtest, Ytest, s=12, alpha=0.45, label="test")
    plt.title(title); plt.legend(); plt.grid(True)
    plt.savefig(out, bbox_inches="tight")
    if show: plt.show()
    plt.close()
    return str(out)

def plot_residual_hist(residuals,
                       out: str | Path | None = None, *,
                       savepath: str | Path | None = None,
                       title: str = "Residual Histogram",
                       bins: int = 30,
                       show: bool = True):
    out = _resolve_out(out, savepath)
    plt.figure(figsize=(6, 4))
    plt.hist(np.ravel(residuals), bins=bins)
    plt.title(title); plt.xlabel("y − ŷ"); plt.ylabel("Count")
    plt.savefig(out, bbox_inches="tight")
    if show: plt.show()
    plt.close()
    return str(out)

def plot_surface_grid(GX, GY, Z,
                      out: str | Path | None = None, *,
                      savepath: str | Path | None = None,
                      title: str = "Predicted surface",
                      levels: int = 20,
                      show: bool = True):
    out = _resolve_out(out, savepath)
    plt.figure(figsize=(6, 5))
    im = plt.contourf(GX, GY, Z, levels=levels)
    plt.colorbar(im); plt.title(title)
    plt.savefig(out, bbox_inches="tight")
    if show: plt.show()
    plt.close()
    return str(out)
