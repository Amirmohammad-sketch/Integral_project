"""Simpson's rule (1/3 rule); requires an even n."""
import numpy as np


def _check_even_n(n):
    if n < 2:
        raise ValueError("Simpson's rule requires n >= 2 (and even).")
    if n % 2 != 0:
        raise ValueError("Simpson's rule requires an even number of subintervals (n must be even).")


def integrate(f, a, b, n):
    _check_even_n(n)
    h = (b - a) / n
    xs = np.linspace(a, b, n + 1)
    ys = np.asarray(f(xs), dtype=float)
    odd_sum = np.sum(ys[1:-1:2])
    even_sum = np.sum(ys[2:-1:2])
    return float((h / 3.0) * (ys[0] + 4.0 * odd_sum + 2.0 * even_sum + ys[-1]))


def _lagrange_quad(x0, y0, x1, y1, x2, y2):
    """Return the quadratic through the three points (Lagrange form)."""
    def q(x):
        return (
            y0 * (x - x1) * (x - x2) / ((x0 - x1) * (x0 - x2))
            + y1 * (x - x0) * (x - x2) / ((x1 - x0) * (x1 - x2))
            + y2 * (x - x0) * (x - x1) / ((x2 - x0) * (x2 - x1))
        )
    return q


def sample_shapes(f, a, b, n):
    _check_even_n(n)
    h = (b - a) / n
    xs = np.linspace(a, b, n + 1)
    ys = np.asarray(f(xs), dtype=float)
    panels = []
    for i in range(0, n, 2):
        x0, x1, x2 = float(xs[i]), float(xs[i + 1]), float(xs[i + 2])
        y0, y1, y2 = float(ys[i]), float(ys[i + 1]), float(ys[i + 2])
        q = _lagrange_quad(x0, y0, x1, y1, x2, y2)
        xx = np.linspace(x0, x2, 20)
        yy = q(xx)
        panels.append({
            "x": [float(v) for v in xx],
            "y": [float(v) for v in yy],
        })
    return panels