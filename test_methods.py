"""Standalone tests for the numerical integration modules (no Flask)."""
import math
import numpy as np

from function_parser import parse_function, parse_bound
import rectangle
import trapezoidal
import simpsons


def approx(x, expected, tol):
    return abs(x - expected) <= tol


def test_sin():
    f = parse_function("sin(x)")
    a, b, n = 0.0, math.pi, 10
    r = rectangle.integrate(f, a, b, n)
    t = trapezoidal.integrate(f, a, b, n)
    s = simpsons.integrate(f, a, b, n)
    print(f"[sin] rect={r:.6f} trap={t:.6f} simp={s:.6f}")
    assert approx(r, 2.0, 0.02), f"rectangle: {r}"
    assert approx(t, 2.0, 0.02), f"trapezoidal: {t}"
    assert approx(s, 2.0, 0.001), f"simpson: {s}"


def test_x2():
    f = parse_function("x^2")
    a, b, n = 0.0, 3.0, 20
    r = rectangle.integrate(f, a, b, n)
    t = trapezoidal.integrate(f, a, b, n)
    s = simpsons.integrate(f, a, b, n)
    print(f"[x^2] rect={r:.6f} trap={t:.6f} simp={s:.6f}")
    assert approx(r, 9.0, 0.05), f"rectangle: {r}"
    assert approx(t, 9.0, 0.05), f"trapezoidal: {t}"
    assert approx(s, 9.0, 0.001), f"simpson: {s}"


def test_reciprocal():
    f = parse_function("1/x")
    a, b, n = 1.0, 2.0, 100
    r = rectangle.integrate(f, a, b, n)
    t = trapezoidal.integrate(f, a, b, n)
    s = simpsons.integrate(f, a, b, n)
    exact = math.log(2)
    print(f"[1/x] rect={r:.6f} trap={t:.6f} simp={s:.6f} exact={exact:.6f}")
    assert approx(r, exact, 0.001)
    assert approx(t, exact, 0.001)
    assert approx(s, exact, 0.0001)


def test_parser():
    cases = [
        ("2x", 3.0, 6.0),
        ("3sin(x)", math.pi / 2, 3.0),
        ("x^2 + 2x", 2.0, 8.0),
        ("ln(x)", math.e, 1.0),
        ("log(x)", math.e, 1.0),
        ("log10(x)", 100.0, 2.0),
        ("exp(-x^2)", 0.0, 1.0),
        ("sqrt(x)", 4.0, 2.0),
        ("abs(x)", -3.0, 3.0),
        ("-x", 2.0, -2.0),
        ("x(x+1)", 2.0, 6.0),
    ]
    for expr, x, expected in cases:
        f = parse_function(expr)
        val = float(f(np.array([x], dtype=float))[0])
        assert approx(val, expected, 1e-6), f"{expr} at {x}: {val} != {expected}"
    print("[parser] ok")


def test_parse_bound():
    cases = [
        (0, 0.0),
        (3.5, 3.5),
        (-2, -2.0),
        ("0", 0.0),
        ("1.5", 1.5),
        ("-3", -3.0),
        ("pi", math.pi),
        ("2pi", 2 * math.pi),
        ("pi/2", math.pi / 2),
        ("-pi/2", -math.pi / 2),
        ("1 + pi", 1 + math.pi),
        ("e", math.e),
        ("e^2", math.e ** 2),
        ("2e", 2 * math.e),
        ("2e3", 2000.0),      # scientific notation -> float branch
        ("1.5e-2", 0.015),
    ]
    for inp, expected in cases:
        val = parse_bound(inp, "a")
        assert approx(val, expected, 1e-9), f"{inp!r}: {val} != {expected}"

    # Bad inputs
    for bad in ["", None, "abc", "pi + foo", "1/0", "sqrt(-1)"]:
        try:
            parse_bound(bad, "a")
            raise AssertionError(f"{bad!r} should have raised")
        except ValueError:
            pass
    print("[parse_bound] ok")


def test_shapes():
    f = parse_function("sin(x)")
    a, b, n = 0.0, math.pi, 10

    rect_shapes = rectangle.sample_shapes(f, a, b, n)
    assert len(rect_shapes) == n
    for s in rect_shapes:
        assert set(s.keys()) == {"x", "y0", "w", "h"}

    trap_shapes = trapezoidal.sample_shapes(f, a, b, n)
    assert len(trap_shapes) == n
    for poly in trap_shapes:
        assert isinstance(poly, list) and len(poly) == 4
        for pt in poly:
            assert len(pt) == 2

    simp_shapes = simpsons.sample_shapes(f, a, b, n)
    assert len(simp_shapes) == n // 2
    for p in simp_shapes:
        assert "x" in p and "y" in p
        assert len(p["x"]) == 20 and len(p["y"]) == 20
    print("[shapes] ok")


def test_bad_inputs():
    try:
        parse_function("")
        raise AssertionError("empty string should raise")
    except ValueError:
        pass

    try:
        parse_function("x +* 2")
        raise AssertionError("invalid syntax should raise")
    except ValueError:
        pass

    try:
        parse_function("foo(x)")
        raise AssertionError("unknown symbol should raise")
    except ValueError:
        pass

    f = parse_function("x")
    try:
        simpsons.integrate(f, 0.0, 1.0, 3)
        raise AssertionError("Simpson's integrate should reject odd n")
    except ValueError:
        pass
    try:
        simpsons.sample_shapes(f, 0.0, 1.0, 3)
        raise AssertionError("Simpson's sample_shapes should reject odd n")
    except ValueError:
        pass

    for mod in (rectangle, trapezoidal):
        try:
            mod.integrate(f, 0.0, 1.0, 0)
            raise AssertionError(f"{mod.__name__} should reject n=0")
        except ValueError:
            pass

    print("[bad inputs] ok")


if __name__ == "__main__":
    test_sin()
    test_x2()
    test_reciprocal()
    test_parser()
    test_parse_bound()
    test_shapes()
    test_bad_inputs()
    print("\nAll tests passed.")