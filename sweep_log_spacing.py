"""
Sweep log_spacing for LibhankelSesansTransform and report FFTLog error
vs brute-force reference for each .ses file.

Run with:
    PYTHONPATH=/home/letizia/sasmodels /home/letizia/libhankel/.venv/bin/python sweep_log_spacing.py
"""
import sys, types
import numpy as np

sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))

from sasmodels import sesans
from sasmodels.test_sesans import (
    MEASUREMENTS, SKIP_REASON,
    make_calculator, reference_polarisation, relative_error,
)

if SKIP_REASON:
    print("cannot run:", SKIP_REASON)
    sys.exit(1)

SPACINGS = [1.003, 1.01, 1.03, 1.05, 1.1, 1.2]

# Reference errors with the current 1.003 spacing (target to match)
print("Sweeping log_spacing for LibhankelSesansTransform with FFTLog\n")

files = [m.filename for m in MEASUREMENTS]
col_w = 12

header = "%-32s" % "file" + "".join(" %*s" % (col_w, s) for s in SPACINGS)
print(header)
print("-" * len(header))

for measurement in MEASUREMENTS:
    reference = reference_polarisation(measurement)
    row_vals = []
    for spacing in SPACINGS:
        cls = types.new_class(
            "Lh_fftlog_%.3f" % spacing,
            (sesans.LibhankelSesansTransform,),
            {},
            lambda ns, s=spacing: ns.update(strategy_name="FFTLog", strategy_params={}, log_spacing=s),
        )
        try:
            calc = make_calculator(measurement, cls)
            P = calc(**measurement.pars)
            err = relative_error(P, reference)
            row_vals.append("%.2e" % err)
        except Exception as e:
            row_vals.append("failed")
    print("%-32s" % measurement.filename + "".join(" %*s" % (col_w, v) for v in row_vals))
