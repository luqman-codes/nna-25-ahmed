import numpy as np
from nn_approx.models import MLPRegressor

def test_forward_shapes():
    X = np.random.randn(10,1); y = np.random.randn(10,1)
    m = MLPRegressor(layers=[1,8,1], activation="tanh", seed=0)
    yhat = m.predict(X)
    assert yhat.shape == y.shape
