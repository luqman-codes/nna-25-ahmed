import numpy as np

def make_sine(n=50, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    X = np.linspace(0.0, 1.0, n).reshape(-1, 1)
    y = np.sin(2*np.pi*X)
    if noise > 0:
        y = y + noise * rng.normal(size=y.shape)
    return X, y
import numpy as np

def make_quadratic(n=200, a=1.0, b=0.0, c=0.0, noise=0.0, seed=None):
    """
    y = a x^2 + b x + c on [0,1]
    Returns X.shape = (n,1), y.shape = (n,1)
    """
    rng = np.random.default_rng(seed)
    X = np.linspace(0.0, 1.0, n).reshape(-1, 1)
    y = a * X**2 + b * X + c
    if noise > 0:
        y = y + noise * rng.normal(size=y.shape)
    return X, y

def make_abs(n=200, noise=0.0, seed=None):
    """
    1D non-smooth: y = |2x-1| on [0,1]
    """
    rng = np.random.default_rng(seed)
    X = np.linspace(0.0, 1.0, n).reshape(-1, 1)
    y = np.abs(2.0 * X - 1.0)
    if noise > 0:
        y = y + noise * rng.normal(size=y.shape)
    return X, y

def make_surface2d(m=40, noise=0.0, seed=None):
    """
    Smooth 2D surface on [0,1]^2:
      z = sin(pi x) * cos(pi y)
    Returns:
      X: (m*m, 2) grid points, Z: (m*m, 1)
    """
    rng = np.random.default_rng(seed)
    xs = np.linspace(0.0, 1.0, m)
    ys = np.linspace(0.0, 1.0, m)
    Xg, Yg = np.meshgrid(xs, ys, indexing="xy")
    Z = np.sin(np.pi * Xg) * np.cos(np.pi * Yg)
    X = np.c_[Xg.ravel(), Yg.ravel()]
    Z = Z.ravel().reshape(-1, 1)
    if noise > 0:
        Z = Z + noise * rng.normal(size=Z.shape)
    return X, Z

