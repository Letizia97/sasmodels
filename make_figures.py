"""
Generate accuracy.png and runtime.png for report_sasmodels.tex.

Reads sesans_comparison.xlsx produced by make_comparison_excel.py and
writes two grouped-bar figures into the current directory.

Run with:
    /home/letizia/libhankel/.venv/bin/python make_figures.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import openpyxl

XLSX = "sesans_comparison.xlsx"
METHODS = ["dense grid", "DHT filter", "LH-Ooura", "LH-FFT"]
COLORS  = ["#4878CF", "#6ACC65", "#D65F5F", "#B47CC7"]

SHORT_NAMES = {
    "sphere.ses":               "sphere",
    "spheres2micron.ses":       "sphere\n2µm",
    "core_shell.ses":           "core\nshell",
    "se008724_01.ses":          "se008724",
    "se008731_01_40pcorr.ses":  "se008731",
}


def load_excel(path):
    wb = openpyxl.load_workbook(path)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))

    # Find header rows (rows whose first cell equals "file")
    sections = {}
    i = 0
    while i < len(rows):
        row = rows[i]
        if row[0] == "file":
            headers = list(row)
            methods = headers[1:]
            data = {}
            i += 1
            while i < len(rows) and rows[i][0] not in (None, "file", "Time per call (ms)", "Error vs brute-force reference"):
                r = rows[i]
                if r[0] is not None:
                    data[r[0]] = {m: r[j+1] for j, m in enumerate(methods)}
                i += 1
            # Determine section by looking backwards for the title row
            for k in range(i - len(data) - 2, -1, -1):
                if rows[k][0] is not None and rows[k][0] != "file":
                    sections[rows[k][0]] = (methods, data)
                    break
        else:
            i += 1
    return sections


def make_bar_figure(sections, title_key, files, ylabel, log_scale, outfile):
    methods_in_data, data = sections[title_key]

    files_ordered = [f for f in files if f in data]
    x = np.arange(len(files_ordered))
    n = len(METHODS)
    width = 0.18
    offsets = np.linspace(-(n-1)/2, (n-1)/2, n) * width

    fig, ax = plt.subplots(figsize=(9, 4.5))

    for ci, (method, color) in enumerate(zip(METHODS, COLORS)):
        vals = []
        for f in files_ordered:
            v = data[f].get(method)
            vals.append(v if v is not None else np.nan)
        bars = ax.bar(x + offsets[ci], vals, width, label=method,
                      color=color, alpha=0.85, edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_NAMES.get(f, f) for f in files_ordered], fontsize=9)
    ax.set_ylabel(ylabel, fontsize=10)
    if log_scale:
        ax.set_yscale("log")
    ax.legend(fontsize=9, framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(outfile, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {outfile}")


def main():
    sections = load_excel(XLSX)
    files = list(next(iter(sections.values()))[1].keys())

    make_bar_figure(
        sections,
        title_key="Error vs brute-force reference",
        files=files,
        ylabel="Error (fraction of max|P|)",
        log_scale=True,
        outfile="accuracy.png",
    )
    make_bar_figure(
        sections,
        title_key="Time per call (ms)",
        files=files,
        ylabel="Time per call (ms)",
        log_scale=True,
        outfile="runtime.png",
    )


if __name__ == "__main__":
    main()
