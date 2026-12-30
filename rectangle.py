"""Midpoint rectangle rule."""
import numpy as np


def integrate(f, a, b, n):
    if n < 1:
        raise ValueError("n باید دست‌کم 1 باشد.")
    h = (b - a) / n
    midpoints = a + (np.arange(n) + 0.5) * h
    ys = np.asarray(f(midpoints), dtype=float)
    return float(h * np.sum(ys))


def sample_shapes(f, a, b, n):
    if n < 1:
        raise ValueError("n باید دست‌کم 1 باشد.")
    h = (b - a) / n
    midpoints = a + (np.arange(n) + 0.5) * h
    ys = np.asarray(f(midpoints), dtype=float)
    shapes = []
    for i in range(n):
        shapes.append({
            "x": float(midpoints[i]),
            "y0": 0.0,
            "w": float(h),
            "h": float(ys[i]),
        })
    return shapes