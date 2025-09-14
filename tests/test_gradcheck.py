import numpy as np
from nn_approx.models import MLPRegressor

def test_grad_sanity():
    X = np.linspace(-0.5,0.5,5).reshape(-1,1)
    y = np.sin(X)
    m = MLPRegressor(layers=[1,3,1], activation="tanh", seed=0)
    m.fit(X,y,lr=1e-3,epochs=10,batch_size=5,verbose=False)
    assert np.isfinite(m.W[0]).all()
