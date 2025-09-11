import numpy as np
from nn_approx.data import make_sine
from nn_approx.metrics import mse
from nn_approx.models import MLPRegressor

def test_mse_zero():
    y = np.array([[1.0],[0.0]])
    assert mse(y, y) == 0.0

def test_fit_predict_shape():
    X, y = make_sine(n=10, seed=0)
    m = MLPRegressor().fit(X, y)
    yhat = m.predict(X)
    assert yhat.shape == y.shape
