import numpy as np
from nn_approx.data import make_sine
from nn_approx.models import MLPRegressor
from nn_approx.metrics import mse

# 1D sine data (clean)
X, y = make_sine(n=400, noise=0.0, seed=1)

# simple manual split: 70% train, 15% val, 15% test
(trX, trY), (_, _), (teX, teY) = (X[:280], y[:280]), (X[280:340], y[280:340]), (X[340:], y[340:])

# model
m = MLPRegressor(layers=[1, 16, 16, 1], activation="tanh", seed=1)
m.fit(trX, trY, lr=1e-2, epochs=400, batch_size=64, verbose=False)

print("test MSE:", float(mse(teY, m.predict(teX))))
