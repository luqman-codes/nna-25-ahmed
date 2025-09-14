import numpy as np, pytest
from nn_approx.models import MLPRegressor

def test_shape_mismatch_raises():
    X = np.zeros((10,2))
    y = np.zeros((10,1))
    m = MLPRegressor(layers=[1,4,1])
    with pytest.raises(ValueError):
        m.fit(X,y,epochs=1)
