"""Generate V2 Fig 4: Inverse-amplitude response scaling of dephasing qubit (IEEE STIX)."""

import csv
import math
import shutil
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

KIT_DIR = Path(r"<LOCAL_WORKSPACE_REDACTED>")
sys.path.insert(0, str(KIT_DIR))
import q1_figure_kit as qk  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parents[2]
SRC_CSV = PAPER_DIR / "experiments" / "qubit_sharpness_sweep.csv"
OUT_DIR = Path(__file__).resolve().parent
LOCAL_CSV = OUT_DIR / "plot_data.csv"
shutil.copy2(SRC_CSV, LOCAL_CSV)

rows = list(csv.DictReader(LOCAL_CSV.open("r", encoding="utf-8")))
U_vals = np.array([float(r["U"]) for r in rows])
delta_vals = np.array([float(r["delta"]) for r in rows])
E_vals = np.array([float(r["E_U"]) for r in rows])
ratio_vals = np.array([float(r["E_over_delta"]) for r in rows])

preset = qk.apply_style("ieee_journal", base_font=9.8, title_font=10.2, tick_font=9.2, legend_font=9.0)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(preset["width_2col"], 3.15), constrained_layout=True)

# Panel (a): Log-log error E(U) vs leading asymptotic law theta / (2U)
ax1.loglog(U_vals, E_vals, marker="o", linestyle="-", color=qk.OI["blue"], label=r"Recorded response error $E(U)$")
ax1.loglog(U_vals, 0.5 * delta_vals, linestyle="--", color=qk.OI["orange"], label=r"Leading law $\delta/2 = \theta/(2U)$")
qk.style_axes(ax1, grid="both")
ax1.set_xlim(1.6, 320.0)
ax1.set_ylim(2.2e-3, 6.0e-1)
ax1.set_xlabel(r"Amplitude cap $U$")
ax1.set_ylabel(r"Absolute response error $E(U)$")
ax1.set_title(r"(a) Exact $O(U^{-1})$ Decay ($\theta = \pi/2$)")
ax1.legend(loc="lower left")

qk.ortho_callout(
    ax1,
    r"Exact $1/U$ asymptote" + "\n" + r"($E = 0.00313$ at $U=250$)",
    xy=(250.0, E_vals[-1]),
    xytext=(55.0, 0.095),
    color=qk.OI["blue"],
    mode="vh",
    fontsize=9.0,
)

# Panel (b): Normalized ratio E(U)/delta approaching exact limit 1/2
ax2.semilogx(U_vals, ratio_vals, marker="s", linestyle="-", color=qk.OI["green"], label=r"Normalized ratio $E(U)/\delta$")
ax2.axhline(0.5, linestyle="--", color=qk.OI["orange"], linewidth=1.65, label=r"Analytic limit $\kappa = 1/2$")
qk.style_axes(ax2, grid="major")
ax2.set_xlim(1.6, 320.0)
ax2.set_ylim(0.37, 0.525)
ax2.set_xlabel(r"Amplitude cap $U$")
ax2.set_ylabel(r"Normalized error $E(U)/\delta$")
ax2.set_title(r"(b) Convergence to $\mathrm{Tr}[\sigma_y\mathcal{K}_{\pi/2}(\rho_0)] = 1/2$")
ax2.legend(loc="lower right")

qk.ortho_callout(
    ax2,
    r"$0.498898$ at $U=250$" + "\n" + r"($99.78\%$ of $1/2$)",
    xy=(250.0, ratio_vals[-1]),
    xytext=(34.0, 0.435),
    color=qk.OI["green"],
    mode="vh",
    fontsize=9.0,
)

qk.export_figure(
    fig,
    OUT_DIR,
    "fig4",
    overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig4.pdf",
    source_csvs=[LOCAL_CSV],
    preset="ieee_journal",
    dpi=600,
    notes="V2 Fig 4 inverse-amplitude sharpness scaling from frozen Table 3",
)
print("Generated fig4 cleanly.")
