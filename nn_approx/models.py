# nn_approx/models.py
import numpy as np

def _he_scale(fan_in):
    return np.sqrt(2.0 / fan_in)

def _xavier_scale(fan_in):
    return np.sqrt(1.0 / fan_in)

class MLPRegressor:
    """
    NumPy-based MLP for regression.

    Parameters
    ----------
    layers : list[int]  e.g. [1, 16, 16, 1]
    activation : {'tanh','relu'}
    seed : int | None
    l2 : float  # L2 weight decay
    """
    def __init__(self, layers=(1,16,1), activation="tanh", seed=None, l2=0.0):
        self.layers = list(layers)
        assert len(self.layers) >= 2, "layers must include input and output"
        assert activation in {"tanh","relu"}, "activation must be 'tanh' or 'relu'"
        self.activation = activation
        self.l2 = float(l2)
        self.rng = np.random.default_rng(seed)
        self._init_params()

    # ----- init -----
    def _init_params(self):
        self.W, self.b = [], []
        L = len(self.layers)
        for i in range(L - 1):
            fan_in, fan_out = self.layers[i], self.layers[i+1]
            if i < L - 2:  # hidden
                scale = _he_scale(fan_in) if self.activation == "relu" else _xavier_scale(fan_in)
            else:          # output (linear)
                scale = _xavier_scale(fan_in)
            self.W.append(self.rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.b.append(np.zeros(fan_out))

    # ----- activations -----
    def _act(self, z):
        return np.maximum(0.0, z) if self.activation == "relu" else np.tanh(z)

    def _act_grad(self, z):
        if self.activation == "relu":
            return (z > 0).astype(z.dtype)
        a = np.tanh(z)
        return 1.0 - a*a

    # ----- forward -----
    def _forward(self, X):
        A = [X]; Z = []
        a = X
        for i in range(len(self.layers) - 2):
            z = a @ self.W[i] + self.b[i]
            a = self._act(z)
            Z.append(z); A.append(a)
        zL = a @ self.W[-1] + self.b[-1]   # linear output for regression
        Z.append(zL); A.append(zL)
        return Z, A

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        _, A = self._forward(X)
        yhat = A[-1]
        return yhat.reshape((yhat.shape[0], -1))

    # ----- loss -----
    def _loss(self, y_true, y_pred):
        m = y_true.shape[0]
        mse = float(np.mean((y_true - y_pred) ** 2))
        if self.l2 > 0:
            reg = sum(np.sum(W*W) for W in self.W) * (self.l2 / m)
            return mse + float(reg)
        return mse

    # ----- training -----
    def fit(self, X, y, lr=1e-2, epochs=200, batch_size=32, shuffle=True, verbose=False):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(X.shape[0], -1)
        n = X.shape[0]
        self.loss_history_ = []

        for epoch in range(epochs):
            idx = np.arange(n)
            if shuffle:
                self.rng.shuffle(idx)

            for start in range(0, n, batch_size):
                batch = idx[start:start+batch_size]
                Xb, yb = X[batch], y[batch]

                Z, A = self._forward(Xb)
                yhat = A[-1]
                m = yb.shape[0]
                grad = (2.0/m) * (yhat - yb)  # d(MSE)/dyhat

                dW = [None]*len(self.W)
                db = [None]*len(self.b)

                # output layer (linear)
                dW[-1] = A[-2].T @ grad + self.l2*self.W[-1]
                db[-1] = grad.sum(axis=0)

                # hidden layers
                g = grad
                for i in range(len(self.W) - 2, -1, -1):
                    g = (g @ self.W[i+1].T) * self._act_grad(Z[i])
                    dW[i] = A[i].T @ g + self.l2*self.W[i]
                    db[i] = g.sum(axis=0)

                for i in range(len(self.W)):
                    self.W[i] -= lr * dW[i]
                    self.b[i] -= lr * db[i]

            self.loss_history_.append(self._loss(y, self.predict(X)))
            if verbose:
                print(f"epoch {epoch+1}/{epochs} - loss {self.loss_history_[-1]:.6f}")
        return self
