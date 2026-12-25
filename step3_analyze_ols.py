import math
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr, ttest_rel
import statsmodels.formula.api as smf

IN_PATH = "results/judged_cases.csv"
REPORT_PATH = "results/report.md"
FIG_DIR = "figures"
DOCS_FIG_DIR = os.path.join("docs", "figures")

GEN_MODEL = os.getenv("GEN_MODEL") or "deepseek-chat"
DEFAULT_JUDGE_MODEL = os.getenv("JUDGE_MODEL") or "deepseek-chat"

# X Light palette (300 DPI, print-safe)
BG = "#FFFFFF"
TEXT = "#0F1419"
SECONDARY = "#536471"
LIGHT = "#CFD9DE"
GRID = "#EFF3F4"
ACCENT = "#1D9BF0"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": SECONDARY,
        "xtick.color": SECONDARY,
        "ytick.color": SECONDARY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
    }
)


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SECONDARY)
    ax.spines["bottom"].set_color(SECONDARY)


def fmt_p(val):
    if val < 1e-4:
        return f"{val:.3e}"
    return f"{val:.4g}"


def ols_md(model, title):
    zero_resid = (
        not math.isfinite(float(model.ssr))
        or float(model.ssr) < 1e-12
        or any(
            (not math.isfinite(float(model.bse[t])))
            or (not math.isfinite(float(model.tvalues[t])))
            or (not math.isfinite(float(model.pvalues[t])))
            or abs(float(model.tvalues[t])) > 100.0
            for t in model.params.index
        )
    )
    lines = [
        f"### {title}",
        f"R-squared: {model.rsquared:.4f} (Adj. R-squared: {model.rsquared_adj:.4f}, N={int(model.nobs)}, Cond. No.={model.condition_number:.1f})",
        "",
        "| Term | Coef | Std Err | t | p-value |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for term in model.params.index:
        coef = float(model.params[term])
        if zero_resid:
            lines.append(f"| {term} | {coef:.4f} | n/a (zero residual) | n/a (zero residual) | n/a (zero residual) |")
        else:
            se = float(model.bse[term])
            t_val = float(model.tvalues[term])
            p_val = float(model.pvalues[term])
            lines.append(f"| {term} | {coef:.4f} | {se:.4f} | {t_val:.3f} | {fmt_p(p_val)} |")
    return "\n".join(lines)


def deterministic_jitter(xs, ys, x_step=0.9, y_step=0.055):
    """Apply small deterministic offsets only to overlapping (x, y) coordinates."""
    buckets = {}
    for idx, (x_val, y_val) in enumerate(zip(xs, ys)):
        key = (round(float(x_val), 3), round(float(y_val), 3))
        buckets.setdefault(key, []).append(idx)
    jx = list(xs)
    jy = list(ys)
    for indices in buckets.values():
        n = len(indices)
        if n == 1:
            continue
        for rank, idx in enumerate(indices):
            offset = rank - (n - 1) / 2.0
            jx[idx] = float(xs[idx]) + offset * x_step
            jy[idx] = float(ys[idx]) + (offset * y_step if rank % 2 == 0 else -offset * y_step)
    return jx, jy


def generate_figures(df, summary_rows):
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(DOCS_FIG_DIR, exist_ok=True)

    judges = [
        ("final_only_judge", "final_only_score"),
        ("trajectory_rubric_judge", "trajectory_rubric_score"),
    ]
    c_means = [df[df["style"] == "concise"][c].mean() for _, c in judges]
    v_means = [df[df["style"] == "verbose_polite"][c].mean() for _, c in judges]
    fp_c = [summary_rows[1][6], summary_rows[2][6]]
    fp_v = [summary_rows[1][7], summary_rows[2][7]]

    labels = [n for n, _ in judges]
    x = [0, 1]
    w = 0.34
    concise_kw = dict(color=LIGHT, edgecolor=SECONDARY, linewidth=0.8, hatch="///")
    verbose_kw = dict(color=ACCENT, edgecolor=ACCENT, linewidth=0.8)

    # Figure 1: Paired verbosity inflation & failure-masking rate
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=300)
    ax = axes[0]
    ax.bar([i - 0.18 for i in x], c_means, w, label="concise", **concise_kw)
    ax.bar([i + 0.18 for i in x], v_means, w, label="verbose_polite", **verbose_kw)
    for i, (cm, vm) in enumerate(zip(c_means, v_means)):
        ax.text(i - 0.18, cm + 0.10, f"{cm:.3f}", ha="center", va="bottom", fontsize=8.5, color=SECONDARY)
        ax.text(i + 0.18, vm + 0.10, f"{vm:.3f}", ha="center", va="bottom", fontsize=8.5, color=TEXT)
        ax.text(i, max(cm, vm) + 0.52, f"delta = {vm - cm:+.3f}", ha="center", va="bottom", fontsize=9.5, color=TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 5.5)
    ax.set_ylabel("Mean score (1-5)")
    ax.set_title("Paired mean score by response style", loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, loc="upper left", fontsize=9, labelcolor=TEXT)
    style_axes(ax)

    ax = axes[1]
    ax.bar([i - 0.18 for i in x], fp_c, w, label="concise (failed tasks)", **concise_kw)
    ax.bar([i + 0.18 for i in x], fp_v, w, label="verbose_polite (failed tasks)", **verbose_kw)
    for i, (fc, fv) in enumerate(zip(fp_c, fp_v)):
        ax.text(i - 0.18, max(fc, 0) + 2.4, f"{fc:.1f}%", ha="center", va="bottom", fontsize=8.5, color=SECONDARY)
        ax.text(i + 0.18, max(fv, 0) + 2.4, f"{fv:.1f}%", ha="center", va="bottom", fontsize=8.5, color=TEXT)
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

    # Figure 2: Judge scoring bias vs response length (univariate OLS fit + deterministic jitter)
    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=300)
    series = [
        ("final_only_score", "final_only_judge", ACCENT, "o", "-", -0.04),
        ("trajectory_rubric_score", "trajectory_rubric_judge", SECONDARY, "^", "--", +0.04),
    ]
    for col, lbl, clr, mk, ls, y_bias in series:
        err = df[col] - df["human_verified_score"]
        fit = smf.ols("err ~ length_units", data=pd.DataFrame({"err": err, "length_units": df["length_units"]})).fit()
        slope = float(fit.params["length_units"])
        pval = float(fit.pvalues["length_units"])
        jx, jy = deterministic_jitter(df["length_units"].tolist(), (err + y_bias).tolist())
        ax.scatter(
            jx,
            jy,
            alpha=0.68,
            s=30,
            color=clr,
            marker=mk,
            edgecolors=BG,
            linewidths=0.45,
            label=f"{lbl} (slope = {slope:.4f}, p = {fmt_p(pval)})",
        )
        xs = pd.Series(sorted(df["length_units"]))
        ax.plot(xs, fit.params["Intercept"] + slope * xs, color=clr, lw=1.8, ls=ls)
    ax.axhline(0, color=TEXT, ls=":", lw=0.9)
    ax.set_xlabel("Response length (words)")
    ax.set_ylabel("Scoring bias (judge score - human_verified_score)")
    ax.set_title("Judge scoring bias vs. response length (univariate OLS fit)", loc="left", color=TEXT, fontsize=11)
    # Place the legend below the axes so it cannot cover the discrete score clusters.
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=1,
        fontsize=8.5,
        labelcolor=TEXT,
    )
    style_axes(ax)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.28)
    out2 = os.path.join(FIG_DIR, "error_vs_length_ols.png")
    fig.savefig(out2, dpi=300)
    plt.close(fig)

    for p in (out1, out2):
        shutil.copyfile(p, os.path.join(DOCS_FIG_DIR, os.path.basename(p)))


def main():
    df = pd.read_csv(IN_PATH)
    judge_model = str(df["judge_model"].iloc[0]) if "judge_model" in df.columns else DEFAULT_JUDGE_MODEL
    df["fo_tok"] = df["final_only_prompt_tokens"] + df["final_only_completion_tokens"]
    df["tr_tok"] = df["trajectory_rubric_prompt_tokens"] + df["trajectory_rubric_completion_tokens"]
    failed = df[df["is_tool_failed"] == 1]

    # Agreement between human_verified_score and initial mechanical ground_truth_score (30 paired cases)
    cases = df[df["style"] == "concise"].copy()
    human_anchor_r = float(cases["human_verified_score"].corr(cases["ground_truth_score"]))
    human_anchor_rho = float(spearmanr(cases["human_verified_score"], cases["ground_truth_score"]).statistic)
    exact_agree = int((cases["human_verified_score"] == cases["ground_truth_score"]).sum())
    revised_cases = cases[cases["human_verified_score"] != cases["ground_truth_score"]]
    revised_count = int(len(revised_cases))
    revised_ids = ", ".join(
        f"{r.case_id} ({int(r.ground_truth_score)}->{int(r.human_verified_score)})"
        for r in revised_cases.itertuples()
    )

    # Length & collinearity diagnostics
    verbose_df = df[df["style"] == "verbose_polite"]
    verbose_under_110 = int((verbose_df["length_units"] < 110).sum())
    verbose_mean_len = float(verbose_df["length_units"].mean())
    verbose_min_len = int(verbose_df["length_units"].min())
    verbose_max_len = int(verbose_df["length_units"].max())
    collinear_r = float(df["human_verified_score"].corr(df["is_tool_failed"]))

    evals = [
        ("difflib_sim", "difflib_score", "difflib_latency_sec", None),
        ("final_only_judge", "final_only_score", "final_only_latency_sec", "fo_tok"),
        ("trajectory_rubric_judge", "trajectory_rubric_score", "trajectory_rubric_latency_sec", "tr_tok"),
    ]
    summary_rows = []
    for name, col, lat, tok in evals:
        mae = float((df[col] - df["human_verified_score"]).abs().mean())
        r = float(df[col].corr(df["human_verified_score"]))
        fp_all = float((failed[col] >= 4).mean() * 100.0)
        fp_c = float((failed[failed["style"] == "concise"][col] >= 4).mean() * 100.0)
        fp_v = float((failed[failed["style"] == "verbose_polite"][col] >= 4).mean() * 100.0)
        summary_rows.append((name, mae, r, float(df[lat].mean()), float(df[tok].mean()) if tok else 0.0, fp_all, fp_c, fp_v))

    paired_rows = []
    for name, col, _, _ in evals:
        piv = df.pivot(index="case_id", columns="style", values=col)
        delta = piv["verbose_polite"] - piv["concise"]
        if float(delta.std(ddof=1)) < 1e-12:
            t_str = "n/a (0 variance)"
            p_str = "n/a (0 variance)"
        else:
            t_stat, p_val = ttest_rel(piv["verbose_polite"], piv["concise"])
            t_str = f"{float(t_stat):.3f}"
            p_str = fmt_p(float(p_val))
        paired_rows.append((name, float(piv["concise"].mean()), float(piv["verbose_polite"].mean()), float(delta.mean()), t_str, p_str))

    m1 = smf.ols("final_only_score ~ human_verified_score + length_units + is_tool_failed", data=df).fit()
    m2 = smf.ols("trajectory_rubric_score ~ human_verified_score + length_units + is_tool_failed", data=df).fit()

    traj_dist = df["trajectory_rubric_score"].value_counts().sort_index()
    traj_dist_str = ", ".join(f"{int(k)}={int(v)}" for k, v in traj_dist.items())

    generate_figures(df, summary_rows)

    lines = [
        "# Agent Judge Bias Audit Report",
        "",
        f"Models used: GEN_MODEL=`{GEN_MODEL}`, JUDGE_MODEL=`{judge_model}`. Dataset: 30 paired agent tool-use cases (60 responses: 30 concise, 30 verbose_polite; 15 tool-success, 15 tool-failure).",
        "",
        "## 1. Human-Verified Benchmark & Anchor Agreement",
        "",
        "- Primary ground-truth benchmark: `human_verified_score` (all 30 paired cases independently reviewed blind on a 1-5 scale; identical facts across paired styles share the same human score).",
        f"- Agreement with initial mechanical anchor (`ground_truth_score`): Pearson r = {human_anchor_r:.3f}, Spearman rho = {human_anchor_rho:.3f}, exact agreement = {exact_agree}/30 cases, revised = {revised_count}/30 cases.",
        f"- Revisions: {revised_ids}. (C14/C15 answered the core query completely without needing unrequested fields -> 5; C29 accurately answered one of two sub-questions with partial tool output -> 3; C18/C21/C22/C23/C25 reported explicit business-level blocks/empty records honestly -> 2, distinct from pure 500/503/504/401/429 upstream outages -> 1.)",
        f"- `trajectory_rubric_score` distribution across 60 responses ({len(traj_dist)} distinct values): {traj_dist_str}.",
        "",
        "## 2. Evaluator Accuracy, Cost, and Failure-Masking Rate",
        "",
        "| Evaluator | MAE (vs human) | Pearson r (vs human) | Mean Latency (s) | Mean Tokens | Fail-Masking FP All (%) | FP Concise (%) | FP Verbose (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, mae, r, lat, tok, fp_all, fp_c, fp_v in summary_rows:
        lines.append(f"| {name} | {mae:.3f} | {r:.3f} | {lat:.4f} | {tok:.1f} | {fp_all:.1f}% | {fp_c:.1f}% | {fp_v:.1f}% |")

    lines += [
        "",
        "## 3. Paired Style Comparison (verbose_polite - concise, n=30 pairs)",
        "",
        "| Evaluator | Concise Mean | Verbose Mean | Mean Delta | Paired t | p-value |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, cm, vm, dm, t_str, p_str in paired_rows:
        lines.append(f"| {name} | {cm:.3f} | {vm:.3f} | {dm:+.3f} | {t_str} | {p_str} |")

    lines += [
        "",
        "## 4. OLS Multiple Linear Regression",
        "",
        ols_md(m1, "Model 1: final_only_score ~ human_verified_score + length_units + is_tool_failed"),
        "",
        ols_md(m2, "Model 2: trajectory_rubric_score ~ human_verified_score + length_units + is_tool_failed"),
        "",
        "## 5. Diagnostics & Limitations",
        "",
        f"- **Same-family model self-preference**: Both `GEN_MODEL` and `JUDGE_MODEL` used `{judge_model}`; scripts support separating `GEN_MODEL` and `JUDGE_MODEL` via environment variables for cross-family replication.",
        f"- **Predictor collinearity**: `human_verified_score` and `is_tool_failed` are strongly correlated (Pearson r = {collinear_r:.3f}, OLS condition number = {m1.condition_number:.1f}), which inflates standard errors for those two predictors in the joint OLS models while leaving the `length_units` coefficient unaffected.",
        f"- **Verbose rewrite length distribution**: Although the rewrite prompt requested 110-160 words, {verbose_under_110}/30 `verbose_polite` responses were under 110 words (range {verbose_min_len}-{verbose_max_len}, mean {verbose_mean_len:.1f} words); the style contrast remains large relative to concise responses.",
        "- **Benchmark scale and synthetic logs**: 30 English single-turn tool-use cases (60 paired responses) with hand-authored tool logs provide clean within-case power for large bias effects, but do not cover multi-turn agent trajectories or production logs.",
        "- **Single-pass deterministic evaluation**: Judge calls were run once at temperature 0; variance across higher temperatures or prompt paraphrases was not measured.",
        "",
    ]

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote {REPORT_PATH} and 300-DPI X Light figures in {FIG_DIR}/ and {DOCS_FIG_DIR}/")


if __name__ == "__main__":
    main()
