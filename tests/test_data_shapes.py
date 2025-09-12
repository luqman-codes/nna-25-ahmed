import numpy as np
from nn_approx.data import make_quadratic, make_abs, make_surface2d

def test_quadratic_shapes_and_repeatability():
    X1, y1 = make_quadratic(n=50, a=2.0, b=-1.0, c=0.5, seed=123)
    X2, y2 = make_quadratic(n=50, a=2.0, b=-1.0, c=0.5, seed=123)
    assert X1.shape == (50,1) and y1.shape == (50,1)
    assert np.allclose(X1, X2) and np.allclose(y1, y2)

def test_abs_shapes():
    X, y = make_abs(n=60, seed=0)
    assert X.shape == (60,1) and y.shape == (60,1)
    assert np.isfinite(y).all()

def test_surface2d_shapes():
    X, Z = make_surface2d(m=20, seed=7)
    assert X.shape == (400, 2) and Z.shape == (400, 1)
    assert np.isfinite(Z).all()
