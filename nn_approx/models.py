# nn_approx/models.py
"""
Minimal NumPy MLP for regression with SGD/Adam, L2, validation tracking,
and optional early stopping.

This file is designed to be small, readable, and test-friendly.
"""

from __future__ import annotations

from typing import Iterable, List, Tuple, Optional
import numpy as np


# ----------------------- initializers ---------------------------------------

def _he_scale(fan_in: int) -> float:
    return float(np.sqrt(2.0 / fan_in))


def _xavier_scale(fan_in: int) -> float:
    return float(np.sqrt(1.0 / fan_in))


# ----------------------- model ---------------------------------------------

class MLPRegressor:
    """
    NumPy-based multilayer perceptron for regression.

    Parameters
    ----------
    layers : Iterable[int], default=(1, 16, 1)
        Architecture including input and output sizes, e.g. [1, 16, 16, 1].
    activation : {'tanh','relu','sigmoid'}, default='tanh'
        Activation for hidden layers. Output layer is linear.
    seed : int | None, default=None
        Random seed for reproducibility.
    l2 : float, default=0.0
        L2 weight decay coefficient.

    Attributes
    ----------
    W, b : list[np.ndarray]
        Weight matrices and bias vectors.
    loss_history_ : list[float]
        Training loss per epoch.
    val_loss_history_ : list[float]
        Validation loss per epoch (if val_data supplied in fit()).
    rng : np.random.Generator
        Internal RNG.
    """

    def __init__(
        self,
        layers: Iterable[int] = (1, 16, 1),
        activation: str = "tanh",
        seed: Optional[int] = None,
        l2: float = 0.0,
    ):
        self.layers = list(layers)
        if len(self.layers) < 2:
            raise ValueError("layers must include input and output sizes (len>=2).")
        activation = activation.lower()
        if activation not in {"tanh", "relu", "sigmoid"}:
            raise ValueError("activation must be 'tanh', 'relu' or 'sigmoid'.")
        self.activation = activation
        self.l2 = float(l2)
        if self.l2 < 0:
            raise ValueError("l2 must be >= 0.")
        self.rng = np.random.default_rng(seed)

        self._init_params()
        self.loss_history_: List[float] = []
        self.val_loss_history_: List[float] = []

    # ------------------- parameter init -------------------------------------

    def _init_params(self) -> None:
        self.W: List[np.ndarray] = []
        self.b: List[np.ndarray] = []
        L = len(self.layers)
        for i in range(L - 1):
            fan_in, fan_out = self.layers[i], self.layers[i + 1]
            if fan_in <= 0 or fan_out <= 0:
                raise ValueError("All layer sizes must be positive integers.")
            # hidden layers use He for ReLU, Xavier otherwise; output uses Xavier
            if i < L - 2:
                scale = _he_scale(fan_in) if self.activation == "relu" else _xavier_scale(fan_in)
            else:
                scale = _xavier_scale(fan_in)
            W = self.rng.normal(0.0, scale, size=(fan_in, fan_out))
            b = np.zeros(fan_out, dtype=float)  # 1D biases (broadcast-friendly)
            self.W.append(W)
            self.b.append(b)

    # ------------------- activations ----------------------------------------

    def _act(self, z: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return np.maximum(0.0, z)
        if self.activation == "sigmoid":
            return 1.0 / (1.0 + np.exp(-z))
        return np.tanh(z)  # default tanh

    def _act_grad(self, z: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return (z > 0.0).astype(z.dtype)
        if self.activation == "sigmoid":
            s = 1.0 / (1.0 + np.exp(-z))
            return s * (1.0 - s)
        a = np.tanh(z)
        return 1.0 - a * a

    # ------------------- forward / predict ----------------------------------

    def _forward(self, X: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        A: List[np.ndarray] = [X]
        Z: List[np.ndarray] = []
        a = X
        # hidden layers
        for i in range(len(self.layers) - 2):
            z = a @ self.W[i] + self.b[i]
            a = self._act(z)
            Z.append(z)
            A.append(a)
        # output layer (linear)
        zL = a @ self.W[-1] + self.b[-1]
        Z.append(zL)
        A.append(zL)  # for regression, last activation equals linear output
        return Z, A

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        # validation
        if X.ndim != 2:
            raise ValueError("X must be 2D with shape (n_samples, n_features).")
        if not np.isfinite(X).all():
            raise ValueError("X contains NaN/Inf.")
        if X.shape[1] != self.layers[0]:
            raise ValueError(
                f"X has {X.shape[1]} features, but layers[0]={self.layers[0]}."
            )
        _, A = self._forward(X)
        yhat = A[-1]
        return yhat.reshape((yhat.shape[0], -1))

    # ------------------- loss ------------------------------------------------

    def _loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        m = y_true.shape[0]
        mse = float(np.mean((y_true - y_pred) ** 2))
        if self.l2 > 0.0:
            reg = sum(np.sum(W * W) for W in self.W) * (self.l2 / m)
            return mse + float(reg)
        return mse

    # ------------------- training -------------------------------------------

    def fit(
        self,
        X,
        y,
        lr: float = 1e-2,
        epochs: int = 200,
        batch_size: int = 32,
        shuffle: bool = True,
        verbose: bool = False,
        *,
        optimizer: str = "sgd",                  # 'sgd' or 'adam'
        val_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        early_stop_patience: Optional[int] = None,  # e.g. 20; None disables
        beta1: float = 0.9,                      # Adam β1
        beta2: float = 0.999,                    # Adam β2
        eps: float = 1e-8,                       # Adam ε
    ) -> "MLPRegressor":
        """
        Train the model.

        Notes
        -----
        - Defaults mirror a simple baseline (SGD, no validation, no early stopping).
        - If `val_data` is provided, validation loss is tracked and (optionally)
          early stopping is applied; best weights are restored.
        """
        # ---------- prepare & validate data ----------
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be 2D with shape (n_samples, n_features).")
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        if y.ndim != 2:
            raise ValueError("y must be 2D with shape (n_samples, n_outputs).")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of samples.")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X and y must be finite (no NaN/Inf).")

        if self.layers[0] != X.shape[1] or self.layers[-1] != y.shape[1]:
            raise ValueError(
                f"layers[0] must equal X.shape[1] ({X.shape[1]}) and "
                f"layers[-1] must equal y.shape[1] ({y.shape[1]})."
            )

        if lr <= 0:
            raise ValueError("lr must be > 0.")
        if epochs < 1:
            raise ValueError("epochs must be >= 1.")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")

        n = X.shape[0]
        self.loss_history_ = []
        self.val_loss_history_ = []

        opt = optimizer.lower()
        if opt not in {"sgd", "adam"}:
            raise ValueError("optimizer must be 'sgd' or 'adam'.")

        # ---------- Adam state ----------
        if opt == "adam":
            mW = [np.zeros_like(W) for W in self.W]
            vW = [np.zeros_like(W) for W in self.W]
            mb = [np.zeros_like(b) for b in self.b]
            vb = [np.zeros_like(b) for b in self.b]
            t = 0  # time step

        best_val = np.inf
        best_params = None
        patience_left = early_stop_patience

        # ---------- training loop ----------
        for epoch in range(epochs):
            idx = np.arange(n)
            if shuffle:
                self.rng.shuffle(idx)

            for start in range(0, n, batch_size):
                batch = idx[start:start + batch_size]
                Xb, yb = X[batch], y[batch]

                # forward
                Z, A = self._forward(Xb)
                yhat = A[-1]
                m = yb.shape[0]

                # gradient wrt output (MSE)
                grad = (2.0 / m) * (yhat - yb)

                dW = [None] * len(self.W)
                db = [None] * len(self.b)

                # output layer (linear)
                dW[-1] = A[-2].T @ grad + self.l2 * self.W[-1]
                db[-1] = grad.sum(axis=0)

                # hidden layers
                g = grad
                for i in range(len(self.W) - 2, -1, -1):
                    g = (g @ self.W[i + 1].T) * self._act_grad(Z[i])
                    dW[i] = A[i].T @ g + self.l2 * self.W[i]
                    db[i] = g.sum(axis=0)

                # parameter update
                if opt == "adam":
                    t += 1
                    for i in range(len(self.W)):
                        mW[i] = beta1 * mW[i] + (1.0 - beta1) * dW[i]
                        vW[i] = beta2 * vW[i] + (1.0 - beta2) * (dW[i] * dW[i])
                        mb[i] = beta1 * mb[i] + (1.0 - beta1) * db[i]
                        vb[i] = beta2 * vb[i] + (1.0 - beta2) * (db[i] * db[i])

                        mW_hat = mW[i] / (1.0 - beta1 ** t)
                        vW_hat = vW[i] / (1.0 - beta2 ** t)
                        mb_hat = mb[i] / (1.0 - beta1 ** t)
                        vb_hat = vb[i] / (1.0 - beta2 ** t)

                        self.W[i] -= lr * mW_hat / (np.sqrt(vW_hat) + eps)
                        self.b[i] -= lr * mb_hat / (np.sqrt(vb_hat) + eps)
                else:  # SGD
                    for i in range(len(self.W)):
                        self.W[i] -= lr * dW[i]
                        self.b[i] -= lr * db[i]

            # ---- end epoch: track losses ----
            train_loss = self._loss(y, self.predict(X))
            self.loss_history_.append(train_loss)

            if val_data is not None:
                Xv, yv = val_data
                Xv = np.asarray(Xv, dtype=float)
                yv = np.asarray(yv, dtype=float)
                if yv.ndim == 1:
                    yv = yv.reshape(-1, 1)
                val_loss = float(self._loss(yv, self.predict(Xv)))
                self.val_loss_history_.append(val_loss)

                # early stopping bookkeeping
                if val_loss + 1e-12 < best_val:
                    best_val = val_loss
                    best_params = ([W.copy() for W in self.W], [b.copy() for b in self.b])
                    if early_stop_patience is not None:
                        patience_left = early_stop_patience
                else:
                    if early_stop_patience is not None:
                        patience_left -= 1
                        if patience_left <= 0:
                            if best_params is not None:
                                self.W, self.b = best_params
                            if verbose:
                                print(f"Early stop at epoch {epoch + 1}; best val {best_val:.6g}")
                            return self

            if verbose and (epoch + 1) % max(1, epochs // 10) == 0:
                msg = f"epoch {epoch + 1}/{epochs} - train {train_loss:.6g}"
                if val_data is not None and self.val_loss_history_:
                    msg += f" - val {self.val_loss_history_[-1]:.6g}"
                print(msg)

        # restore best params if we tracked val but never triggered stop
        if best_params is not None and val_data is not None:
            self.W, self.b = best_params
        return self
