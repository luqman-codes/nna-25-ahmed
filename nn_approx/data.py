import numpy as np

def make_sine(n=50, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    X = np.linspace(0.0, 1.0, n).reshape(-1, 1)
    y = np.sin(2*np.pi*X)
    if noise > 0:
        y = y + noise * rng.normal(size=y.shape)
    return X, y
