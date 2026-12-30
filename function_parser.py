"""Parse a user-supplied function string into a numpy-vectorized callable.

Also exposes parse_bound() for parsing the a/b integration bounds, which
accept numbers, 'pi', 'e', and simple expressions built from them.
"""
import math

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
)

_X = sp.Symbol("x")

_LOCAL_DICT = {
    "x": _X,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "log": sp.log,
    "log10": lambda arg: sp.log(arg, 10),
    "exp": sp.exp,
    "sqrt": sp.sqrt,
    "abs": sp.Abs,
    "pi": sp.pi,
    "e": sp.E,
}

_BOUND_LOCAL = {"pi": sp.pi, "e": sp.E}

_TRANSFORMS = standard_transformations + (implicit_multiplication_application,)


def parse_function(func_str):
    """Return a numpy-vectorized callable f(xs) for the given string."""
    if not isinstance(func_str, str) or not func_str.strip():
        raise ValueError("رشتهٔ تابع خالی است.")

    s = func_str.strip().replace("^", "**").replace("ln", "log")

    try:
        expr = parse_expr(s, local_dict=_LOCAL_DICT, transformations=_TRANSFORMS)
    except Exception as e:
        raise ValueError(f"تابع '{func_str}' تجزیه نشد: {e}")

    unknown = expr.free_symbols - {_X}
    if unknown:
        names = ", ".join(sorted(str(sym) for sym in unknown))
        raise ValueError(f"نماد ناشناخته در عبارت: {names}")

    try:
        raw_f = sp.lambdify(_X, expr, modules=["numpy", {"Abs": np.abs}])
    except Exception as e:
        raise ValueError(f"تابع کامپایل نشد: {e}")

    def f(xs):
        xs_arr = np.asarray(xs, dtype=float)
        out = raw_f(xs_arr)
        arr = np.asarray(out)
        if np.iscomplexobj(arr):
            return np.full(xs_arr.shape, np.nan)
        if arr.ndim == 0:
            return np.full(xs_arr.shape, float(arr))
        return arr.astype(float)

    return f


def parse_bound(value, name="bound"):
    """Parse an integration bound. Accepts numbers, pi, e, and expressions."""
    if isinstance(value, bool):
        raise ValueError(f"{name} باید عدد، pi یا e باشد.")
    if isinstance(value, (int, float)):
        val = float(value)
    else:
        if value is None:
            raise ValueError(f"{name} خالی است.")
        s = str(value).strip()
        if not s:
            raise ValueError(f"{name} خالی است.")

        try:
            val = float(s)
        except ValueError:
            try:
                expr = parse_expr(
                    s.replace("^", "**"),
                    local_dict=_BOUND_LOCAL,
                    transformations=_TRANSFORMS,
                )
            except Exception as ex:
                raise ValueError(f"{name} تجزیه نشد: {ex}")

            unknown = expr.free_symbols
            if unknown:
                names = ", ".join(sorted(str(u) for u in unknown))
                raise ValueError(f"{name} حاوی نماد ناشناخته: {names}")

            try:
                val = float(expr.evalf())
            except Exception:
                raise ValueError(f"{name} ارزیابی نشد.")

    if not math.isfinite(val):
        raise ValueError(f"{name} باید متناهی باشد.")
    return val