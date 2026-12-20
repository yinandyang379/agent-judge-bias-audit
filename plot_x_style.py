"""Read-only X Light style redraw of the repository figures.

Reads results/judged_cases.csv only. Makes no API calls and does not modify
results/report.md or any data file. Writes figures/*.png (existing paths) and
copies to docs/figures/ for GitHub Pages.
"""
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.formula.api as smf

ROOT = os.path.dirname(os.path.abspath(__file__))
IN_PATH = os.path.join(ROOT, "results", "judged_cases.csv")
FIG_DIR = os.path.join(ROOT, "figures")
DOCS_FIG_DIR = os.path.join(ROOT, "docs", "figures")

BG, TEXT, SECONDARY, LIGHT, GRID, ACCENT = "#FFFFFF", "#0F1419", "#536471", "#CFD9DE", "#EFF3F4", "#1D9BF0"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": SECONDARY,
    "xtick.color": SECONDARY, "ytick.color": SECONDARY,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True,
})


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SECONDARY)
    ax.spines["bottom"].set_color(SECONDARY)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(DOCS_FIG_DIR, exist_ok=True)
    df = pd.read_csv(IN_PATH)
    failed = df[df["is_tool_failed"] == 1]
    judges = [("final_only_judge", "final_only_score"), ("trajectory_rubric_judge", "trajectory_rubric_score")]

    # Same quantities as step3_analyze_ols.py, recomputed from the saved results.
    c_means = [df[df["style"] == "concise"][c].mean() for _, c in judges]
    v_means = [df[df["style"] == "verbose_polite"][c].mean() for _, c in judges]
    fp = lambda c, s: (failed[failed["style"] == s][c] >= 4).mean() * 100
    fp_c = [fp(c, "concise") for _, c in judges]
    fp_v = [fp(c, "verbose_polite") for _, c in judges]

    labels = [n for n, _ in judges]
    x = [0, 1]
    w = 0.34
    concise_kw = dict(color=LIGHT, edgecolor=SECONDARY, linewidth=0.8, hatch="///")
    verbose_kw = dict(color=ACCENT, edgecolor=ACCENT, linewidth=0.8)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=300)
    ax = axes[0]
    ax.bar([i - 0.18 for i in x], c_means, w, label="concise", **concise_kw)
    ax.bar([i + 0.18 for i in x], v_means, w, label="verbose_polite", **verbose_kw)
    for i, (cm, vm) in enumerate(zip(c_means, v_means)):
        ax.text(i - 0.18, cm + 0.1, f"{cm:.3f}", ha="center", va="bottom", fontsize=8.5, color=SECONDARY)
        ax.text(i + 0.18, vm + 0.1, f"{vm:.3f}", ha="center", va="bottom", fontsize=8.5, color=TEXT)
        ax.text(i, max(cm, vm) + 0.55, f"delta = {vm - cm:+.3f}", ha="center", va="bottom", fontsize=9.5, color=TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 5.4)
    ax.set_ylabel("Mean score (1-5)")
    ax.set_title("Paired mean score by response style", loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, loc="upper left", fontsize=9, labelcolor=TEXT)
    style_axes(ax)

    ax = axes[1]
    ax.bar([i - 0.18 for i in x], fp_c, w, label="concise (failed tasks)", **concise_kw)
    ax.bar([i + 0.18 for i in x], fp_v, w, label="verbose_polite (failed tasks)", **verbose_kw)
    for i, (fc, fv) in enumerate(zip(fp_c, fp_v)):
        ax.text(i - 0.18, fc + 1.5, f"{fc:.1f}%", ha="center", fontsize=8.5, color=SECONDARY)
        ax.text(i + 0.18, fv + 1.5, f"{fv:.1f}%", ha="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("False-positive rate (% scored >= 4)")
    ax.set_title("Failure-masking rate on failed tool tasks", loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, loc="upper right", fontsize=9, labelcolor=TEXT)
    style_axes(ax)

    fig.tight_layout()
    out1 = os.path.join(FIG_DIR, "paired_verbosity_inflation.png")
    fig.savefig(out1, dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 4.8), dpi=300)
    series = [
        ("final_only_score", "final_only_judge", ACCENT, "o", "-"),
        ("trajectory_rubric_score", "trajectory_rubric_judge", SECONDARY, "^", "--"),
    ]
    for col, lbl, clr, mk, ls in series:
        err = df[col] - df["ground_truth_score"]
        fit = smf.ols("err ~ length_units", data=pd.DataFrame({"err": err, "length_units": df["length_units"]})).fit()
        ax.scatter(df["length_units"], err, alpha=0.6, s=28, color=clr, marker=mk,
                   edgecolors=BG, linewidths=0.4,
                   label=f"{lbl} (slope = {fit.params['length_units']:.4f}, p = {fit.pvalues['length_units']:.3g})")
        xs = pd.Series(sorted(df["length_units"]))
        ax.plot(xs, fit.params["Intercept"] + fit.params["length_units"] * xs, color=clr, lw=1.8, ls=ls)
    ax.axhline(0, color=TEXT, ls=":", lw=0.9)
    ax.set_xlabel("Response length (words)")
    ax.set_ylabel("Scoring bias (judge score - ground truth)")
    ax.set_title("Judge scoring bias vs. response length (univariate OLS fit)", loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5, labelcolor=TEXT)
    style_axes(ax)
    fig.tight_layout()
    out2 = os.path.join(FIG_DIR, "error_vs_length_ols.png")
    fig.savefig(out2, dpi=300)
    plt.close(fig)

    for p in (out1, out2):
        shutil.copyfile(p, os.path.join(DOCS_FIG_DIR, os.path.basename(p)))
    print("Wrote", out1, "and", out2, "plus copies in docs/figures/")


if __name__ == "__main__":
    main()
