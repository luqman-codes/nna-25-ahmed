import numpy as np
from nn_approx.models import MLPRegressor

def test_different_activations_train():
    X = np.random.randn(50,1); y = np.sin(X)
    for act in ["tanh","relu","sigmoid"]:
        m = MLPRegressor(layers=[1,8,1], activation=act, seed=1)
        m.fit(X, y, lr=1e-2, epochs=50, batch_size=50, verbose=False)
        assert np.isfinite(m.predict(X)).all()
