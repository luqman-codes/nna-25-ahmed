# tests/test_mlp.py
import numpy as np
from nn_approx.data import make_sine
from nn_approx.metrics import mse
from nn_approx.models import MLPRegressor

def test_loss_decreases_on_training():
    X, y = make_sine(n=80, noise=0.0, seed=0)
    model = MLPRegressor(layers=[1,16,16,1], activation='tanh', seed=0)
    loss0 = mse(y, model.predict(X))
    model.fit(X, y, lr=1e-2, epochs=120, batch_size=32, shuffle=True, verbose=False)
    loss1 = mse(y, model.predict(X))
    assert loss1 < loss0 * 0.7  # at least 30% better

def test_can_fit_sine_reasonably():
    X, y = make_sine(n=120, noise=0.0, seed=1)
    # Wider network + slightly higher lr + more epochs for a stable fit in CI
    model = MLPRegressor(layers=[1, 32, 32, 1], activation="tanh", seed=1)
    model.fit(X, y, lr=3e-2, epochs=500, batch_size=32, shuffle=True, verbose=False)
    yhat = model.predict(X)
    assert mse(y, yhat) < 0.05

