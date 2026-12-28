"""Flask server: GET / renders the page; POST /integrate computes & samples."""
import numpy as np
from flask import Flask, render_template, request, jsonify

from function_parser import parse_function, parse_bound
import rectangle
import trapezoidal
import simpsons

app = Flask(__name__)

METHODS = {
    "rectangle": rectangle,
    "trapezoidal": trapezoidal,
    "simpsons": simpsons,
}


# ---------------------------------------------------------------------------
# Bug A fix — validation that catches asymptotes, not just non-finite values
# ---------------------------------------------------------------------------
def validate_function(f, a, b, extra_points=None):
    """
    Validate that f is finite and well-behaved over [a, b].

    An asymptote (tan near pi/2, 1/x near 0, ...) does not show up as inf/nan
    in float — it shows up as a very large but finite number, OR (more commonly)
    as two adjacent grid points with opposite signs and large magnitudes that
    straddle the pole.  We check for all three signals:

      1. non-finite value anywhere on the grid
      2. |y| > 1e6 anywhere on the grid
      3. opposite-sign consecutive pair, both magnitudes > max(10*median, 100)

    We validate on the dense 500-point grid AND on the method's integration
    points (midpoints for rectangle, endpoints for trapezoidal/simpsons) so a
    single integration point that lands exactly on a pole is caught too.
    """
    grids = [np.linspace(a, b, 500)]
    if extra_points is not None and len(extra_points) > 0:
        grids.append(np.asarray(extra_points, dtype=float))

    for xs in grids:
        xs = np.asarray(xs, dtype=float)
        try:
            ys = np.asarray(f(xs), dtype=float)
        except Exception as e:
            raise ValueError(f"function evaluation failed: {e}")

        if ys.size == 0:
            continue

        # 1. non-finite
        finite_mask = np.isfinite(ys)
        if not np.all(finite_mask):
            bad = xs[~finite_mask][0]
            raise ValueError(f"function is not finite near x = {bad:.4f}")

        # 2. absurdly large
        if np.max(np.abs(ys)) > 1e6:
            bad = xs[np.argmax(np.abs(ys))]
            raise ValueError(
                f"function appears to have an asymptote near x = {bad:.4f}"
            )

        # 3. opposite-sign spike (grid straddles a pole)
        med = np.median(np.abs(ys[finite_mask]))
        threshold = max(10.0 * med, 100.0)
        for i in range(len(ys) - 1):
            yi, yi1 = ys[i], ys[i + 1]
            if yi * yi1 < 0 and abs(yi) > threshold and abs(yi1) > threshold:
                x_mid = 0.5 * (xs[i] + xs[i + 1])
                raise ValueError(
                    f"function appears to have an asymptote near x = {x_mid:.4f}"
                )


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/integrate", methods=["POST"])
def integrate_route():
    try:
        data = request.get_json(silent=True) or {}

        # ---- method ----
        method = str(data.get("method", "")).strip().lower()
        if method not in METHODS:
            return jsonify({
                "error": f"Unknown method '{method}'. "
                         f"Choose one of: {', '.join(METHODS)}."
            }), 400

        # ---- a, b (accept numbers, pi, e, and expressions) ----
        try:
            a = parse_bound(data.get("a"), "a")
            b = parse_bound(data.get("b"), "b")
        except ValueError as e:
            return jsonify({"error": str(e)}), 400

        # ---- n ----
        try:
            n = int(float(data.get("n")))
        except (TypeError, ValueError):
            return jsonify({"error": "n must be a positive integer."}), 400

        if a >= b:
            return jsonify({"error": "a must be strictly less than b."}), 400
        if n < 1:
            return jsonify({"error": "n must be >= 1."}), 400
        if n > 100000:
            return jsonify({"error": "n is too large (max 100000)."}), 400
        if method == "simpsons" and n % 2 != 0:
            return jsonify({"error": "Simpson's rule requires an even n."}), 400

        # ---- parse function ----
        func_str = str(data.get("function", ""))
        try:
            f = parse_function(func_str)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        except Exception as e:
            return jsonify({"error": f"Could not parse function: {e}"}), 400

        # ---- Bug A: validate f over [a, b] ----
        if method == "rectangle":
            h = (b - a) / n
            method_points = a + (np.arange(n) + 0.5) * h
        else:
            method_points = np.linspace(a, b, n + 1)

        try:
            validate_function(f, a, b, extra_points=method_points)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400

        # ---- compute integral + shapes ----
        module = METHODS[method]
        try:
            result = module.integrate(f, a, b, n)
            shapes = module.sample_shapes(f, a, b, n)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        except Exception as e:
            return jsonify({"error": f"Integration failed: {e}"}), 400

        if not np.isfinite(result):
            return jsonify({"error": "Computed integral is not finite."}), 400

        # ---- Bug B: dense curve with spike-clipping for the plot ----
        curve_x = np.linspace(a, b, 500)
        try:
            curve_y = np.asarray(f(curve_x), dtype=float)
        except Exception as e:
            return jsonify({"error": f"Function evaluation failed: {e}"}), 400

        finite_mask = np.isfinite(curve_y)
        if np.any(finite_mask):
            med = np.median(np.abs(curve_y[finite_mask]))
            clip = max(10.0 * med, 10.0)
            curve_y = np.where(np.abs(curve_y) > clip, np.nan, curve_y)

        curve = {
            "x": [float(v) for v in curve_x],
            "y": [None if not np.isfinite(v) else float(v) for v in curve_y],
        }

        return jsonify({
            "result": float(result),
            "curve": curve,
            "shapes": shapes,
            "method": method,
        })

    except Exception as e:
        return jsonify({"error": f"Unexpected error: {e}"}), 400


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)