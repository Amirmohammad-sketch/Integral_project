# Numerical Integration Web App

A Flask app that computes definite integrals with three classical methods and
plots the function together with the geometric shapes that were summed.

- **Rectangle (midpoint) rule**
- **Trapezoidal rule**
- **Simpson's rule** (requires even `n`)

The function is typed as a string (e.g. `sin(x)`, `x^2 + 2x`, `ln(x)`,
`exp(-x^2)`, `3sin(x)`). It is parsed with **SymPy** (never `eval`) and
lambdified to a NumPy-vectorized callable.

## Requirements

- Python 3.8+
- `flask`
- `numpy`
- `sympy`

## Install

```bash
pip install flask numpy sympy