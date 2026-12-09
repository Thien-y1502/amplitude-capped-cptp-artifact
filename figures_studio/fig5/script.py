"""Generate V2 Fig 5 (NEW): U*DeltaR normalization and convergence-bound summary from frozen Tables 2-3."""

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
u_E = np.array([float(r["U_times_E"]) for r in rows])
u_spec = np.array([float(r["U_times_spec_diff"]) for r in rows])
spec_obs = np.array([float(r["spec_diff"]) for r in rows])
thm2_bnd = np.array([float(r["thm2_spec_bound"]) for r in rows])

theta_half = math.pi / 4.0  # theta / 2 = pi / 4 = 0.78539816

preset = qk.apply_style("ieee_journal", base_font=9.8, title_font=10.2, tick_font=9.2, legend_font=8.6)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(preset["width_2col"], 3.75))
fig.subplots_adjust(wspace=0.28, top=0.71, bottom=0.16, left=0.09, right=0.985)

# Panel (a): U-normalized response U*E(U) and superoperator spectral norm U*||Phi_U - Phi_inf||_2
ax1.semilogx(U_vals, u_E, marker="o", linestyle="-", color=qk.OI["blue"], label=r"$U \cdot E(U)$ (response)")
ax1.semilogx(U_vals, u_spec, marker="s", linestyle="-.", color=qk.OI["green"], label=r"$U \cdot \|\Phi_U - \Phi_\infty\|_2$")
ax1.axhline(theta_half, linestyle="--", color=qk.OI["orange"], linewidth=1.6, label=r"Asymptote $\theta/2 = \pi/4$")
qk.style_axes(ax1, grid="major")
ax1.set_xlim(1.6, 320.0)
ax1.set_ylim(0.55, 1.15)
ax1.set_xlabel(r"Amplitude cap $U$")
ax1.set_ylabel(r"$U$-normalized discrepancy")
ax1.set_title(r"(a) $U \cdot \Delta\mathscr{R}$ and Superoperator Scaling")
qk.place_panel_top_legend(ax1, ncol=2, fontsize=8.5, pad=6.0, columnspacing=0.55)

qk.add_clean_lateral_callout(
    ax1,
    xy=(250.0, u_E[-1]),
    xytext=(195.0, 0.65),
    text=r"Observable limit $\pi/4$" + "\n" + r"($0.7837$ at $U=250$)",
    color=qk.OI["blue"],
    side="left",
    shrinkB=5.5,
    fontsize=8.6,
    bold=False,
)

# Panel (b): Recorded Theorem 2 upper bound vs observed channel discrepancy (plus Table 2 signature slack)
ax2.loglog(U_vals, thm2_bnd, marker="^", linestyle="--", color=qk.OI["orange"], label=r"Thm. 2 bound $2D\|\mathcal{L}\|_2 e^{B}$")
ax2.loglog(U_vals, spec_obs, marker="s", linestyle="-", color=qk.OI["blue"], label=r"Observed $\|\Phi_U - \Phi_\infty\|_2$")
ax2.scatter([1.0], [5.444682718], marker="D", s=44, color=qk.OI["purple"], zorder=6, label=r"4-factor sig. bound ($U=1$)")
ax2.scatter([1.0], [0.1383791913], marker="P", s=48, color=qk.OI["slate"], zorder=6, label=r"4-factor sig. obs. ($U=1$)")

qk.style_axes(ax2, grid="both")
ax2.set_xlim(0.75, 340.0)
ax2.set_ylim(1.8e-3, 450.0)
ax2.set_xlabel(r"Amplitude cap $U$")
ax2.set_ylabel(r"Bound vs. observed discrepancy")
ax2.set_title(r"(b) Analytic Upper Bounds vs. Recorded Checks")
qk.place_panel_top_legend(ax2, ncol=2, fontsize=8.5, pad=6.0, columnspacing=0.50, handletextpad=0.25)

qk.add_clean_lateral_callout(
    ax2,
    xy=(250.0, thm2_bnd[-1]),
    xytext=(210.0, 75.0),
    text=r"$44.2\times$ bound-to-obs" + "\n" + r"gap at $U=250$",
    color=qk.OI["orange"],
    side="left",
    shrinkB=5.5,
    fontsize=8.6,
    bold=False,
)

qk.export_figure(
    fig,
    OUT_DIR,
    "fig5",
    overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig5.pdf",
    source_csvs=[LOCAL_CSV],
    preset="ieee_journal",
    dpi=600,
    notes="V2 Fig 5 (NEW) convergence bounds and U*DeltaR normalization from frozen Tables 2-3",
)
print("Generated fig5 cleanly.")
