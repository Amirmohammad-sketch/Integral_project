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


def validate_function(f, a, b, extra_points=None):
    """Validate that f is finite and well-behaved over [a, b]."""
    grids = [np.linspace(a, b, 500)]
    if extra_points is not None and len(extra_points) > 0:
        grids.append(np.asarray(extra_points, dtype=float))

    for xs in grids:
        xs = np.asarray(xs, dtype=float)
        try:
            ys = np.asarray(f(xs), dtype=float)
        except Exception as e:
            raise ValueError(f"ارزیابی تابع ناموفق بود: {e}")

        if ys.size == 0:
            continue

        finite_mask = np.isfinite(ys)
        if not np.all(finite_mask):
            bad = xs[~finite_mask][0]
            raise ValueError(f"تابع نزدیک x = {bad:.4f} تعریف نشده است.")

        if np.max(np.abs(ys)) > 1e6:
            bad = xs[np.argmax(np.abs(ys))]
            raise ValueError(f"تابع نزدیک x = {bad:.4f} مجانب دارد.")

        med = np.median(np.abs(ys[finite_mask]))
        threshold = max(10.0 * med, 100.0)
        for i in range(len(ys) - 1):
            yi, yi1 = ys[i], ys[i + 1]
            if yi * yi1 < 0 and abs(yi) > threshold and abs(yi1) > threshold:
                x_mid = 0.5 * (xs[i] + xs[i + 1])
                raise ValueError(f"تابع نزدیک x = {x_mid:.4f} مجانب دارد.")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/integrate", methods=["POST"])
def integrate_route():
    try:
        data = request.get_json(silent=True) or {}

        method = str(data.get("method", "")).strip().lower()
        if method not in METHODS:
            return jsonify({
                "error": f"روش نامعتبر '{method}'. "
                         f"یکی از این‌ها را انتخاب کنید: {', '.join(METHODS)}."
            }), 400

        try:
            a = parse_bound(data.get("a"), "a")
            b = parse_bound(data.get("b"), "b")
        except ValueError as e:
            return jsonify({"error": str(e)}), 400

        try:
            n = int(float(data.get("n")))
        except (TypeError, ValueError):
            return jsonify({"error": "n باید یک عدد صحیح مثبت باشد."}), 400

        if a >= b:
            return jsonify({"error": "a باید کوچک‌تر از b باشد."}), 400
        if n < 1:
            return jsonify({"error": "n باید دست‌کم 1 باشد."}), 400
        if n > 100000:
            return jsonify({"error": "n بیش از حد بزرگ است (بیشینه 100000)."}), 400
        if method == "simpsons" and n % 2 != 0:
            return jsonify({"error": "قاعدهٔ سیمپسون به n زوج نیاز دارد."}), 400

        func_str = str(data.get("function", ""))
        try:
            f = parse_function(func_str)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        except Exception as e:
            return jsonify({"error": f"تابع تجزیه نشد: {e}"}), 400

        if method == "rectangle":
            h = (b - a) / n
            method_points = a + (np.arange(n) + 0.5) * h
        else:
            method_points = np.linspace(a, b, n + 1)

        try:
            validate_function(f, a, b, extra_points=method_points)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400

        module = METHODS[method]
        try:
            result = module.integrate(f, a, b, n)
            shapes = module.sample_shapes(f, a, b, n)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        except Exception as e:
            return jsonify({"error": f"انتگرال‌گیری ناموفق بود: {e}"}), 400

        if not np.isfinite(result):
            return jsonify({"error": "انتگرال محاسبه‌شده متناهی نیست."}), 400

                # ---- Bug B (v2): dense curve with a LOCAL spike detector ----
        # Non-finite values stay NaN.  A finite y_i is treated as a spike if
        #     |y_i| > 8 * max(local_median, 1e-12)
        # where local_median is the median of |y_j| over j in [i-4, i+4],
        # j != i, restricted to finite samples.  Smooth steep functions such
        # as exp(x) on [-3, 3] have |y_i| / local_median ~ 1 and are left
        # untouched; genuine pole spikes (tan near pi/2, 1/x near 0) have
        # ratios well above 8 and are clipped.  The global median is never
        # used here.
        curve_x = np.linspace(a, b, 500)
        try:
            curve_y = np.asarray(f(curve_x), dtype=float)
        except Exception as e:
            return jsonify({"error": f"ارزیابی تابع ناموفق بود: {e}"}), 400

        curve_y = np.asarray(curve_y, dtype=float)
        n_pts = curve_y.shape[0]
        local_nan = ~np.isfinite(curve_y)
        abs_y_orig = np.where(local_nan, 0.0, np.abs(curve_y))
        spike_mask = np.zeros(n_pts, dtype=bool)
        for i in range(n_pts):
            if local_nan[i]:
                continue
            lo = max(0, i - 4)
            hi = min(n_pts, i + 5)
            neighbor_vals = []
            for j in range(lo, hi):
                if j == i or local_nan[j]:
                    continue
                neighbor_vals.append(abs_y_orig[j])
            if not neighbor_vals:
                continue
            m_i = float(np.median(neighbor_vals))
            if abs_y_orig[i] > 8.0 * max(m_i, 1e-12):
                spike_mask[i] = True
        curve_y = np.where(spike_mask, np.nan, curve_y)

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
        return jsonify({"error": f"خطای نامنتظره: {e}"}), 400

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)