# nn-approx-25-ahmed
Neural Network Approximation — Scientific Computing Practical (Part II)

## Overview
A compact NumPy library for function approximation with multilayer perceptrons (MLPs).  
Includes a minimal regressor, small dataset generators, plotting utilities, and unit tests.  
The report (Jupyter Notebook + HTML) reproduces all figures for 1D/2D experiments.

## Features
- NumPy MLP (`MLPRegressor`) with backprop + mini-batch SGD, He/Xavier init, optional L2
- Datasets: 1D sine (clean/noisy), 2D smooth surface
- Metrics & plots (learning curves, fits, residuals)
- Unit tests with `pytest`
- Reproducible report in `docs/`

## Repo structure
