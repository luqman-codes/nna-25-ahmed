import os
import matplotlib.pyplot as plt

def plot_learning_curve(loss_history, savepath=None, show=False):
    if savepath is None:
        savepath = os.path.join("reports", "figures", "loss.png")
    os.makedirs(os.path.dirname(savepath), exist_ok=True)

    plt.figure()
    plt.plot(range(1, len(loss_history)+1), loss_history, linewidth=2)
    plt.xlabel("Epoch"); plt.ylabel("Loss (MSE)"); plt.title("Learning Curve")
    plt.grid(True); plt.tight_layout()
    plt.savefig(savepath, dpi=150)
    if show: plt.show()
    plt.close()
    return savepath
