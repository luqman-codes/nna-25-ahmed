from nn_approx.plots import plot_learning_curve
import numpy as np, os

def test_plot_learning_curve_saves_file(tmp_path):
    loss = [float(np.exp(-k/10)) for k in range(50)]
    out = tmp_path / "loss.png"
    path = plot_learning_curve(loss, savepath=str(out), show=False)
    assert os.path.exists(path) and path.endswith(".png")
