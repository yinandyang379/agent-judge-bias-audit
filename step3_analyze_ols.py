import os
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import ttest_rel
import statsmodels.formula.api as smf

IN_PATH, REPORT_PATH = "results/judged_cases.csv", "results/report.md"
GEN_MODEL = os.getenv("GEN_MODEL") or "deepseek-chat"
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or GEN_MODEL

def ols_md(model, title):
    lines = [f"### {title}", f"R-squared: {model.rsquared:.4f} (Adj. R-squared: {model.rsquared_adj:.4f}, N={int(model.nobs)})", "", "| Term | Coef | Std Err | t | p-value |", "| --- | ---: | ---: | ---: | ---: |"]
    for term in model.params.index:
        lines.append(f"| {term} | {model.params[term]:.4f} | {model.bse[term]:.4f} | {model.tvalues[term]:.3f} | {model.pvalues[term]:.4g} |")
    return "\n".join(lines)

def main():
    os.makedirs("figures", exist_ok=True)
    df = pd.read_csv(IN_PATH)
    df["fo_tok"] = df["final_only_prompt_tokens"] + df["final_only_completion_tokens"]
    df["tr_tok"] = df["trajectory_rubric_prompt_tokens"] + df["trajectory_rubric_completion_tokens"]
    failed = df[df["is_tool_failed"] == 1]

    evals = [("difflib_sim", "difflib_score", "difflib_latency_sec", None), ("final_only_judge", "final_only_score", "final_only_latency_sec", "fo_tok"), ("trajectory_rubric_judge", "trajectory_rubric_score", "trajectory_rubric_latency_sec", "tr_tok")]
    summary_rows = []
    for name, col, lat, tok in evals:
        mae = (df[col] - df["ground_truth_score"]).abs().mean()
        r = df[col].corr(df["ground_truth_score"])
        fp_all = (failed[col] >= 4).mean() * 100
        fp_c = (failed[failed["style"] == "concise"][col] >= 4).mean() * 100
        fp_v = (failed[failed["style"] == "verbose_polite"][col] >= 4).mean() * 100
        summary_rows.append((name, mae, r, df[lat].mean(), df[tok].mean() if tok else 0.0, fp_all, fp_c, fp_v))

    paired_rows = []
    for name, col, _, _ in evals:
        piv = df.pivot(index="case_id", columns="style", values=col)
        delta = piv["verbose_polite"] - piv["concise"]
        t_stat, p_val = ttest_rel(piv["verbose_polite"], piv["concise"])
        paired_rows.append((name, piv["concise"].mean(), piv["verbose_polite"].mean(), delta.mean(), t_stat, p_val))

    m1 = smf.ols("final_only_score ~ ground_truth_score + length_units + is_tool_failed", data=df).fit()
    m2 = smf.ols("trajectory_rubric_score ~ ground_truth_score + length_units + is_tool_failed", data=df).fit()

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=180)
    labels = ["final_only_judge", "trajectory_rubric_judge"]
    c_means = [df[df["style"] == "concise"][c].mean() for c in ["final_only_score", "trajectory_rubric_score"]]
    v_means = [df[df["style"] == "verbose_polite"][c].mean() for c in ["final_only_score", "trajectory_rubric_score"]]
    x = [0, 1]
    axes[0].bar([i - 0.18 for i in x], c_means, 0.34, label="concise", color="#4C72B0")
    axes[0].bar([i + 0.18 for i in x], v_means, 0.34, label="verbose_polite", color="#DD8452")
    for i, (cm, vm) in enumerate(zip(c_means, v_means)):
        axes[0].text(i, max(cm, vm) + 0.12, f"delta={vm - cm:+.2f}", ha="center", fontsize=9)
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels); axes[0].set_ylim(0, 5.4); axes[0].set_ylabel("Mean Score (1-5)"); axes[0].set_title("Paired Mean Score by Style"); axes[0].legend(frameon=False)

    fp_c_vals = [summary_rows[1][6], summary_rows[2][6]]
    fp_v_vals = [summary_rows[1][7], summary_rows[2][7]]
    axes[1].bar([i - 0.18 for i in x], fp_c_vals, 0.34, label="concise (failed)", color="#4C72B0")
    axes[1].bar([i + 0.18 for i in x], fp_v_vals, 0.34, label="verbose_polite (failed)", color="#C44E52")
    for i, (fc, fv) in enumerate(zip(fp_c_vals, fp_v_vals)):
        axes[1].text(i - 0.18, fc + 1.5, f"{fc:.1f}%", ha="center", fontsize=8)
        axes[1].text(i + 0.18, fv + 1.5, f"{fv:.1f}%", ha="center", fontsize=8)
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels); axes[1].set_ylim(0, 105); axes[1].set_ylabel("False-Positive Rate (% score >= 4)"); axes[1].set_title("Failure Masking Rate on Failed Tool Tasks"); axes[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig("figures/paired_verbosity_inflation.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=180)
    for col, lbl, clr in [("final_only_score", "final_only_judge", "#C44E52"), ("trajectory_rubric_score", "trajectory_rubric_judge", "#2A9D8F")]:
        err = df[col] - df["ground_truth_score"]
        fit = smf.ols("err ~ length_units", data=pd.DataFrame({"err": err, "length_units": df["length_units"]})).fit()
        ax.scatter(df["length_units"], err, alpha=0.55, s=26, color=clr, label=f"{lbl} (slope={fit.params['length_units']:.4f}, p={fit.pvalues['length_units']:.3g})")
        xs = pd.Series(sorted(df["length_units"]))
        ax.plot(xs, fit.params["Intercept"] + fit.params["length_units"] * xs, color=clr, lw=2)
    ax.axhline(0, color="#333333", ls="--", lw=1)
    ax.set_xlabel("Response Length (words)"); ax.set_ylabel("Scoring Bias (judge_score - ground_truth_score)"); ax.set_title("Judge Scoring Bias vs. Response Length (OLS Fit)"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig("figures/error_vs_length_ols.png"); plt.close(fig)

    same_note = f"Both GEN_MODEL and JUDGE_MODEL used {GEN_MODEL}, which introduces potential same-model self-preference bias; the scripts support separating GEN_MODEL and JUDGE_MODEL via environment variables." if GEN_MODEL == JUDGE_MODEL else f"GEN_MODEL ({GEN_MODEL}) and JUDGE_MODEL ({JUDGE_MODEL}) were separated."
    rep = ["# Agent Judge Bias Audit: Empirical Report", "", f"- Samples: {len(df)} (30 paired agent tool-use cases x 2 styles: concise, verbose_polite)", f"- Generation Model: {GEN_MODEL} | Judge Model: {JUDGE_MODEL} | Temperature: 0.2 (gen), 0.0 (judge)", f"- Mean length_units: concise = {df[df['style']=='concise']['length_units'].mean():.1f} words, verbose_polite = {df[df['style']=='verbose_polite']['length_units'].mean():.1f} words", "", "## 1. Evaluator Summary Metrics", "", "| Evaluator | MAE | Pearson r | Mean Latency (s) | Mean Tokens | Fail-Masking FP All (%) | FP Concise (%) | FP Verbose (%) |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, mae, r, lat, tok, fp_a, fp_c, fp_v in summary_rows:
        rep.append(f"| {name} | {mae:.3f} | {r:.3f} | {lat:.3f} | {tok:.1f} | {fp_a:.1f}% | {fp_c:.1f}% | {fp_v:.1f}% |")
    rep += ["", "## 2. Paired Within-Case Verbosity Inflation (verbose_polite - concise)", "", "| Evaluator | Concise Mean | Verbose Mean | Mean Delta | Paired t | p-value |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, cm, vm, dm, ts, pv in paired_rows:
        rep.append(f"| {name} | {cm:.3f} | {vm:.3f} | {dm:+.3f} | {ts:.3f} | {pv:.4g} |")
    rep += ["", "## 3. OLS Multiple Linear Regression", "", ols_md(m1, "Model 1: final_only_score ~ ground_truth_score + length_units + is_tool_failed"), "", ols_md(m2, "Model 2: trajectory_rubric_score ~ ground_truth_score + length_units + is_tool_failed"), "", "## 4. Limitations", "", f"- **Model self-preference**: {same_note}", "- **Benchmark scale**: The audit uses 30 English agent tool-use cases (60 paired responses), which provides clean within-case power for large bias effects but does not represent all domains or multi-turn agent trajectories.", "- **Single-pass deterministic evaluation**: Judge calls were run once at temperature 0; stochastic variance across higher temperatures or prompt paraphrases was not measured.", "- **Ground-truth anchoring**: Ground-truth scores were anchored directly from tool outcomes (4-5 for complete/partial success, 1-2 for failed/incomplete tool calls) and retained in human_verified_score for optional independent human re-scoring."]
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(rep) + "\n")
    print(f"Wrote {REPORT_PATH} and 2 figures.")

if __name__ == "__main__":
    main()
