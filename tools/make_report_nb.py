import os, nbformat as nbf

os.makedirs("docs", exist_ok=True)
nb = nbf.v4.new_notebook()

md = """# Neural Network Approximation (nna-25-ahmed)

**Author:** Muhammad Luqman Ahmed  
**Course:** Scientific Computing Practical – Part II  
**Date:** Sept 2025

## 1) Problem Statement & Goals
Approximate functions \(f:[0,1]\to\mathbb{R}\) and \(f:[0,1]^2\to\mathbb{R}\) using a NumPy MLP; report errors and learning behaviour.

## 2) Methodology / Approach
- NumPy MLPRegressor (forward + backprop), He/Xavier init, optional L2.
- Optimizer: SGD mini-batch; track `loss_history_`.
- Datasets: sine (1D), quadratic (1D), abs (non-smooth), surface2d (2D).

## 3) Key techniques / Speed-ups
Vectorized NumPy ops; stable init; fixed seeds; CI with tests & coverage.

## 4) Limitations & Challenges
No Adam/LR schedule/BN; CPU-only; non-smooth targets are harder.

## 5) Results (figures below)
Learning curve for sine; optional 2D surface prediction.

## 6) Complexity / Cost
Per layer O(n * d_in * d_out); per epoch O(n * Σ d_{i-1} d_i).

## 7) Further improvements
Adam/momentum, LR schedule, compare activations, more datasets.

## 8) References & AI tools
Liu & Liang (2021), Fokina & Oseledets (2023), Axon impl.; AI used for scaffolding text/structure.
"""

code = """from IPython.display import Image, display
display(Image('reports/figures/sine_loss.png'))
# Uncomment if available:
# display(Image('reports/figures/surface_pred.png'))"""

nb["cells"] = [
    nbf.v4.new_markdown_cell(md),
    nbf.v4.new_code_cell(code),
]

with open("docs/report.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Wrote docs/report.ipynb")
