# nna-25-ahmed — Neural Network Approximation (Scientific Computing Practical – Part II)

A compact NumPy library to approximate functions with multilayer perceptrons (MLPs).  
The project includes a minimal regressor (`MLPRegressor`), small dataset generators, plotting utilities, unit tests, and a report (Notebook + HTML).  
Figures in the report reproduce 1D and 2D experiments.

---

## Project structure
```
text
.
├── docs/                     # Jupyter report + exported HTML
│   ├── report.ipynb
│   └── report.html
├── nn_approx/                # Library code (install-free, import by package path)
│   ├── __init__.py
│   ├── data.py               # make_sine, make_surface2d
│   ├── metrics.py            # mse
│   ├── models.py             # MLPRegressor (NumPy, backprop + SGD)
│   └── utils.py              # train/val/test split etc.
├── reports/
│   └── figures/              # Generated figures used in the report
├── tests/                    # Unit tests (pytest)
├── tools/                    # Small project audit/check script
├── .gitlab-ci.yml            # CI: tests + build report.html (artifacts)
├── requirements.txt
├── pytest.ini
└── README.md
```

## Quickstart

> Requires Python 3.11.

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\activate
pip install -r requirements.txt
pytest -q
python tools/audit_project.py

```

## Export the report (HTML)
```bash
jupyter nbconvert --to html docs/report.ipynb --output report.html
# written to docs/report.html

```

## Minimal usage
```python
import numpy as np
from nn_approx.data import make_sine
from nn_approx.models import MLPRegressor
from nn_approx.metrics import mse

X, y = make_sine(n=400, noise=0.0, seed=1)
(trX, trY), (_, _), (teX, teY) = (X[:280], y[:280]), (X[280:340], y[280:340]), (X[340:], y[340:])

m = MLPRegressor(layers=[1, 16, 16, 1], activation="tanh", seed=1)
m.fit(trX, trY, lr=1e-2, epochs=400, batch_size=64, verbose=False)
print("test MSE:", float(mse(teY, m.predict(teX))))
```

## Reproducibility
- Fixed seeds (NumPy RNG).
- Exact environment in `requirements.txt` (CI uses Python 3.11).
- CI runs tests and exports `docs/report.html` as an artifact.

## Implemented
- `MLPRegressor` (NumPy), mini-batch SGD, He/Xavier init, optional L2.
- Datasets: 1D sine (clean/noisy), 2D surface.
- Plots: learning curves, fits, residuals, and 2D contour.
- Tests: shapes, activations, MLP training, plotting smoke tests.

## Regenerate figures
Run the notebook cells (figures save to `reports/figures/`) or:
```bash
jupyter nbconvert --to html docs/report.ipynb --output report.html
```

## References (see report for full details)
- B. Liu, Y. Liang (2021) *Optimal function approximation with ReLU neural networks*. Neurocomputing 435.
- D. Fokina, I. Oseledets (2023) *Growing axons…*. RJSNAMM 38.

## AI tools disclosure
AI assistance was used only to scaffold README/report wording and structure.
All library code, tests, experiments, and figures were implemented and verified by the author; results reproduced locally and in CI.
