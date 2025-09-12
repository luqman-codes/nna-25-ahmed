from nn_approx.data import make_sine
from nn_approx.models import MLPRegressor
from nn_approx.plots import plot_learning_curve

X, y = make_sine(n=200, seed=0)
m = MLPRegressor(layers=[1,32,32,1], activation="tanh", seed=0)
m.fit(X, y, lr=3e-2, epochs=500, batch_size=32, shuffle=True, verbose=False)

# PNG will be created here:
plot_learning_curve(m.loss_history_, savepath="reports/figures/sine_loss.png")
