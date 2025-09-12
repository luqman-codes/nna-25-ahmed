import numpy as np
import matplotlib.pyplot as plt
import os

def plot_1d_fit(x_train, y_train, model, x_min=None, x_max=None, n=400, savepath=None):
    if x_min is None: x_min = float(np.min(x_train))
    if x_max is None: x_max = float(np.max(x_train))
    xs = np.linspace(x_min, x_max, n).reshape(-1,1)
    ys = model.predict(xs)

    plt.figure()
    plt.scatter(x_train[:,0], y_train[:,0], s=10, label="train")
    plt.plot(xs[:,0], ys[:,0], label="model")
    plt.xlabel("x"); plt.ylabel("y"); plt.title("1D Function Approximation")
    plt.legend(); plt.grid(True); plt.tight_layout()

    if savepath:
        os.makedirs(os.path.dirname(savepath), exist_ok=True)
        plt.savefig(savepath, dpi=150)
    else:
        plt.show()
    plt.close()

def plot_learning_curve(loss_history, savepath=None):
    plt.figure()
    plt.plot(np.arange(1, len(loss_history)+1), loss_history)
    plt.xlabel("epoch"); plt.ylabel("MSE"); plt.title("Learning curve")
    plt.grid(True); plt.tight_layout()

    if savepath:
        os.makedirs(os.path.dirname(savepath), exist_ok=True)
        plt.savefig(savepath, dpi=150)
    else:
        plt.show()
    plt.close()
