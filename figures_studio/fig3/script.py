"""Generate V2 Fig 3: Canonical four-factor duration reallocation (IEEE STIX)."""

import csv
import shutil
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

KIT_DIR = Path(r"<LOCAL_WORKSPACE_REDACTED>")
sys.path.insert(0, str(KIT_DIR))
import q1_figure_kit as qk  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parents[2]
SRC_CSV = PAPER_DIR / "experiments" / "four_factor_allocation.csv"
OUT_DIR = Path(__file__).resolve().parent
LOCAL_CSV = OUT_DIR / "plot_data.csv"
shutil.copy2(SRC_CSV, LOCAL_CSV)

rows = list(csv.DictReader(LOCAL_CSV.open("r", encoding="utf-8")))
idx = np.array([int(r["j"]) for r in rows], dtype=float)
tau = np.array([float(r["tau_j"]) for r in rows], dtype=float)
ell = np.array([float(r["ell_j"]) for r in rows], dtype=float)
s_star = np.array([float(r["s_star_j"]) for r in rows], dtype=float)

preset = qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.6)
fig, ax = plt.subplots(figsize=(4.42, 3.35))
fig.subplots_adjust(top=0.80, bottom=0.19, left=0.14, right=0.98)

bw = 0.25
ax.bar(idx - bw, tau, width=bw, color=qk.OI["blue"], edgecolor="#1E293B", linewidth=0.6, label=r"Orig. $\tau_j$")
ax.bar(idx, ell, width=bw, color=qk.OI["orange"], edgecolor="#1E293B", linewidth=0.6, hatch="///", label=r"Bound $\ell_j = |\xi_j|/U$")
ax.bar(idx + bw, s_star, width=bw, color=qk.OI["green"], edgecolor="#1E293B", linewidth=0.6, label=r"Alloc. $s_j^\star$")

qk.style_axes(ax, grid="major")
ax.set_xticks(idx)
ax.set_xticklabels([r"$j=1$" + "\n(drift)", r"$j=2$" + "\n(surplus)", r"$j=3$" + "\n(deficient)", r"$j=4$" + "\n(ideal kick)"])
ax.set_xlim(0.45, 4.55)
ax.set_ylim(0.0, 0.74)
ax.set_xlabel(r"Chronological factor index $j$ ($h=1$, $U=1$, $V_c=0.80$)")
ax.set_ylabel(r"Normalized factor duration")
ax.set_title(r"Minimum-$\ell_1$ Duration Reallocation ($\mathcal{J}_U^\star = 2D = 0.90$)")
qk.place_top_legend(fig, ncol=3, fontsize=8.5, columnspacing=0.65, handlelength=1.4, handletextpad=0.3)

qk.add_clean_lateral_callout(
    ax,
    xy=(1.25, 0.154),
    xytext=(1.75, 0.61),
    text=r"Donates $-0.346$" + "\n" + r"from slack $R=0.65$",
    color=qk.OI["blue"],
    side="right",
    ha="center",
    shrinkB=5.5,
    fontsize=8.6,
    bold=False,
)
qk.add_clean_lateral_callout(
    ax,
    xy=(4.25, 0.350),
    xytext=(3.95, 0.62),
    text=r"Lifted $0 \to 0.350$" + "\n" + r"(deficit $D = 0.45$)",
    color=qk.OI["orange"],
    side="right",
    ha="center",
    shrinkB=5.5,
    fontsize=8.6,
    bold=False,
)

qk.export_figure(
    fig,
    OUT_DIR,
    "fig3",
    overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig3.pdf",
    source_csvs=[LOCAL_CSV],
    preset="ieee_journal",
    dpi=600,
    notes="V2 Fig 3 canonical four-factor allocation from frozen Table 2",
)
print("Generated fig3 cleanly.")
