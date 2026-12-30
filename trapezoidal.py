"""Trapezoidal rule."""
import numpy as np


def integrate(f, a, b, n):
    if n < 1:
        raise ValueError("n باید دست‌کم 1 باشد.")
    h = (b - a) / n
    xs = np.linspace(a, b, n + 1)
    ys = np.asarray(f(xs), dtype=float)
    total = 0.5 * ys[0] + np.sum(ys[1:-1]) + 0.5 * ys[-1]
    return float(h * total)


def sample_shapes(f, a, b, n):
    if n < 1:
        raise ValueError("n باید دست‌کم 1 باشد.")
    h = (b - a) / n
    xs = np.linspace(a, b, n + 1)
    ys = np.asarray(f(xs), dtype=float)
    shapes = []
    for i in range(n):
        shapes.append([
            [float(xs[i]), 0.0],
            [float(xs[i]), float(ys[i])],
            [float(xs[i + 1]), float(ys[i + 1])],
            [float(xs[i + 1]), 0.0],
        ])
    return shapes