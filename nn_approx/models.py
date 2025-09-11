import numpy as np

class MLPRegressor:
    def __init__(self):
        self.coef_ = None
        self.intercept_ = None

    def fit(self, X, y, **kw):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        A = np.c_[X, np.ones((X.shape[0], 1))]
        w, *_ = np.linalg.lstsq(A, y, rcond=None)
        self.coef_, self.intercept_ = w[:-1], w[-1]
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.coef_ + self.intercept_
