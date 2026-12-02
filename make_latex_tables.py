"""
Generate coloured LaTeX tables matching the Excel colour scale.

Run with:
    /home/letizia/libhankel/.venv/bin/python make_latex_tables.py

Prints two LaTeX table environments (timing + accuracy) to stdout.
"""

import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))

import openpyxl

XLSX = "sesans_comparison.xlsx"

GREEN  = (0x63, 0xBE, 0x7B)
YELLOW = (0xFF, 0xEB, 0x84)
RED    = (0xF8, 0x69, 0x6B)

SHORT_NAMES = {
    "sphere.ses":               r"\texttt{sphere.ses}",
    "spheres2micron.ses":       r"\texttt{spheres2micron.ses}",
    "core_shell.ses":           r"\texttt{core\_shell.ses}",
    "se008724_01.ses":          r"\texttt{se008724\_01.ses}",
    "se008731_01_40pcorr.ses":  r"\texttt{se008731\_01\_40pcorr.ses}",
}


def lerp(lo, hi, t):
    return tuple(int(lo[i] + t * (hi[i] - lo[i])) for i in range(3))


def value_to_colour(v, mn, mx):
    if mx == mn:
        return lerp(GREEN, RED, 0.5)
    t = (v - mn) / (mx - mn)
    if t <= 0.5:
        return lerp(GREEN, YELLOW, t * 2)
    else:
        return lerp(YELLOW, RED, (t - 0.5) * 2)


def hex_colour(rgb):
    return "%02X%02X%02X" % rgb


def load_excel(path):
    wb = openpyxl.load_workbook(path)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))

    sections = {}
    i = 0
    while i < len(rows):
        row = rows[i]
        if row[0] == "file":
            headers = list(row[1:])
            data = []
            i += 1
            while i < len(rows) and rows[i][0] not in (None, "file", "Time per call (ms)", "Error vs brute-force reference"):
                r = rows[i]
                if r[0] is not None:
                    data.append((r[0], list(r[1:])))
                i += 1
            for k in range(i - len(data) - 2, -1, -1):
                if rows[k][0] is not None and rows[k][0] != "file":
                    sections[rows[k][0]] = (headers, data)
                    break
        else:
            i += 1
    return sections


def make_table(title, headers, data, fmt_fn, caption, label):
    n_cols = len(headers)
    col_spec = "l" + "r" * n_cols

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{" + caption + "}")
    lines.append(r"\label{" + label + "}")
    lines.append(r"\begin{tabular}{" + col_spec + "}")
    lines.append(r"\toprule")
    lines.append("File & " + " & ".join(r"\textbf{" + h + "}" for h in headers) + r" \\")
    lines.append(r"\midrule")

    for filename, vals in data:
        finite = [v for v in vals if v is not None]
        mn, mx = min(finite), max(finite)
        cells = []
        for v in vals:
            if v is None:
                cells.append(r"\textit{n/a}")
            else:
                colour = hex_colour(value_to_colour(v, mn, mx))
                cells.append(r"\cellcolor[HTML]{" + colour + "}" + fmt_fn(v))
        row_name = SHORT_NAMES.get(filename, r"\texttt{" + filename.replace("_", r"\_") + "}")
        lines.append(row_name + " & " + " & ".join(cells) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def fmt_time(v):
    return f"{v:.1f}"


def fmt_err(v):
    s = f"{v:.1e}"
    mant_s, exp_s = s.split("e")
    mant = float(mant_s)
    exp = int(exp_s)
    # Rounding can push mantissa to 10.0; renormalise.
    if abs(mant) >= 10:
        mant /= 10
        exp += 1
    return r"$%.1f{\times}10^{%d}$" % (mant, exp)


def main():
    sections = load_excel(XLSX)

    timing_headers, timing_data = sections["Time per call (ms)"]
    error_headers,  error_data  = sections["Error vs brute-force reference"]

    print(make_table(
        "Time per call (ms)",
        timing_headers, timing_data, fmt_time,
        caption=r"Time per call (ms), median of 5 repeats. Colour: green $=$ fastest, red $=$ slowest (per row).",
        label="tab:runtime",
    ))
    print()
    print(make_table(
        "Error vs brute-force reference",
        error_headers, error_data, fmt_err,
        caption=r"Error relative to brute-force trapezoid reference, as a fraction of $\max|P|$. Colour: green $=$ most accurate, red $=$ least accurate (per row).",
        label="tab:accuracy",
    ))


if __name__ == "__main__":
    main()
