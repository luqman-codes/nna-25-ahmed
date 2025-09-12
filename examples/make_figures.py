import numpy as np
from nn_approx.data import make_sine
from nn_approx.models import MLPRegressor
from nn_approx.metrics import mse
from nn_approx.plotting import plot_1d_fit, plot_learning_curve
import matplotlib.pyplot as plt, os

def run_and_save():
    X, y = make_sine(n=400, noise=0.05, seed=0)
    m = MLPRegressor(layers=[1,32,32,1], activation="tanh", seed=0)
    m.fit(X, y, lr=2e-2, epochs=600, batch_size=64, verbose=False)

    # last-train loss for curve (simple demo)
    yhat = m.predict(X)
    losses = [mse(y, yhat)]

    plot_1d_fit(X, y, m, savepath="reports/figures/fit_sine.png")
    plot_learning_curve(losses, savepath="reports/figures/learning_curve.png")

    # residual histogram
    res = (y - yhat).ravel()
    os.makedirs("reports/figures", exist_ok=True)
    plt.figure(); plt.hist(res, bins=30); plt.title("Residual histogram")
    plt.xlabel("y - ŷ"); plt.ylabel("count"); plt.tight_layout()
    plt.savefig("reports/figures/residual_hist.png", dpi=150); plt.close()

if __name__ == "__main__":
    run_and_save()
    print("Saved figures -> reports/figures/")
