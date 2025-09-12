import numpy as np, os, matplotlib.pyplot as plt
from nn_approx.data import make_surface2d
from nn_approx.models import MLPRegressor

X, Z = make_surface2d(m=30, seed=0)
m = MLPRegressor(layers=[2,64,64,1], activation="tanh", seed=0)
m.fit(X, Z, lr=2e-2, epochs=600, batch_size=64, shuffle=True, verbose=False)

xs = ys = np.linspace(0,1,60)
Xg, Yg = np.meshgrid(xs, ys, indexing="xy")
grid = np.c_[Xg.ravel(), Yg.ravel()]
Zhat = m.predict(grid).reshape(Xg.shape)

os.makedirs("reports/figures", exist_ok=True)
plt.figure()
cs = plt.contourf(Xg, Yg, Zhat, levels=20)
plt.colorbar(cs)
plt.title("Predicted surface: sin(pi x) cos(pi y)")
plt.tight_layout()
plt.savefig("reports/figures/surface_pred.png", dpi=150)
plt.close()
