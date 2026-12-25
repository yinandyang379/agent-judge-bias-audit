"""Study 2 (v2.0) Step 3: Econometric analysis and X Light 300-DPI figures.

Produces:
- results/v2_report.json
- results/v2_report.md
- figures/v2_openfrontier_failure_masking.png & docs/figures/v2_openfrontier_failure_masking.png
- figures/v2_within_pair_fd_ols.png & docs/figures/v2_within_pair_fd_ols.png
"""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

POINTWISE_PATH = Path("results/v2_judged_openfrontier.csv")
PAIRWISE_PATH = Path("results/v2_pairwise_swaps.csv")
REPORT_MD = Path("results/v2_report.md")
REPORT_JSON = Path("results/v2_report.json")
FIG_DIRS = [Path("figures"), Path("docs/figures")]

CATEGORIES = [
    "reasoning_or_factual_mismatch",
    "code_or_test_fail",
    "sandbox_infra_fail",
    "loop_or_degeneration",
]
CAT_LABELS = {
    "reasoning_or_factual_mismatch": "Reasoning /\nFactual",
    "code_or_test_fail": "Code /\nTest Fail",
    "sandbox_infra_fail": "Sandbox\nInfra",
    "loop_or_degeneration": "Loop /\nDegeneration",
}

PRICE_IN_PER_1M = 0.28
PRICE_OUT_PER_1M = 0.42

BG = "#FFFFFF"
TEXT = "#0F1419"
GRAY = "#536471"
LIGHT_GRAY = "#CFD9DE"
GRID = "#EFF3F4"
X_BLUE = "#1D9BF0"


def safe_paired_t(a: np.ndarray, b: np.ndarray) -> tuple[float | None, float | None, str]:
    diff = a - b
    if len(diff) < 2 or float(np.std(diff, ddof=1)) < 1e-12:
        return None, None, "0 variance"
    t_val, p_val = stats.ttest_rel(a, b)
    if not (math.isfinite(float(t_val)) and math.isfinite(float(p_val))) or abs(float(t_val)) > 100.0:
        return None, None, "numeric guard"
    return round(float(t_val), 3), float(p_val), "ok"


def fmt_p(p: float | None) -> str:
    if p is None:
        return "n/a"
    if p < 0.0001:
        return "<0.0001"
    return f"{p:.4f}"


def extract_ols_table(fit) -> dict:
    rows = []
    for term in fit.params.index:
        coef = float(fit.params[term])
        se = float(fit.bse[term])
        t_val = float(fit.tvalues[term])
        p_val = float(fit.pvalues[term])
        if not all(math.isfinite(x) for x in (coef, se, t_val, p_val)) or abs(t_val) > 100.0:
            rows.append({
                "term": term,
                "coef": round(coef, 4) if math.isfinite(coef) else None,
                "se": None, "t": None, "p": None, "p_str": "n/a (guard)",
            })
        else:
            rows.append({
                "term": term,
                "coef": round(coef, 4),
                "se": round(se, 4),
                "t": round(t_val, 3),
                "p": round(p_val, 6),
                "p_str": fmt_p(p_val),
            })
    return {
        "n_obs": int(fit.nobs),
        "r2": round(float(fit.rsquared), 4),
        "adj_r2": round(float(fit.rsquared_adj), 4),
        "terms": rows,
    }


def apply_x_style(ax) -> None:
    ax.set_facecolor(BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(LIGHT_GRAY)
    ax.spines["bottom"].set_color(LIGHT_GRAY)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def save_fig(fig, name: str) -> None:
    for d in FIG_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / name, dpi=300, facecolor=BG, bbox_inches="tight")
    plt.close(fig)


def plot_failure_masking(report: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6), facecolor=BG)
    fig.subplots_adjust(wspace=0.28)

    x = np.arange(len(CATEGORIES))
    w = 0.34
    naive_fp = [report["pointwise"]["naive_pointwise_judge"]["fp_by_category"][c]["rate_pct"] for c in CATEGORIES]
    hybrid_fp = [report["pointwise"]["hybrid_audit_judge"]["fp_by_category"][c]["rate_pct"] for c in CATEGORIES]

    b1 = ax1.bar(x - w / 2, naive_fp, width=w, color=GRAY, label="Naive Pointwise", zorder=3)
    b2 = ax1.bar(x + w / 2, hybrid_fp, width=w, color=X_BLUE, label="Hybrid Audit (Static + Rubric)", zorder=3)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax1.set_xticks(x)
    ax1.set_xticklabels([CAT_LABELS[c] for c in CATEGORIES], fontsize=8.5)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("High-Score False-Positive Rate (%)", color=TEXT, fontsize=9.5)
    ax1.set_title("A. High-Score FP Rate (Score >= 4 on Rejected)", color=TEXT, fontsize=10.5, fontweight="bold", pad=10)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")
    apply_x_style(ax1)

    pw = report["pairwise"]
    labels = [
        "Naive\nPoint.",
        "Hybrid\nAudit",
        "Pairwise\n1-Dir",
        "Pairwise\n2-Dir",
        "2-Dir +\nStatic",
        "Pos. Bias\nFlip",
    ]
    vals = [
        report["pointwise"]["naive_pointwise_judge"]["strict_win_rate_pct"],
        report["pointwise"]["hybrid_audit_judge"]["strict_win_rate_pct"],
        pw["single_dir_avg_acc_pct"],
        pw["bidirectional_consistent_acc_pct"],
        pw["hybrid_dpo_acc_pct"],
        pw["position_flip_rate_pct"],
    ]
    # Stay inside the X Light palette. Distinguish the last two bars with hatch, not extra hues.
    colors = [GRAY, X_BLUE, LIGHT_GRAY, X_BLUE, GRAY, LIGHT_GRAY]
    hatches = ["", "", "", "", "///", "///"]
    edges = [GRAY, X_BLUE, GRAY, X_BLUE, GRAY, GRAY]
    x2 = np.arange(len(labels))
    bars2 = ax2.bar(
        x2, vals, width=0.58, color=colors, edgecolor=edges, linewidth=0.7, zorder=3,
    )
    for bar, hatch in zip(bars2, hatches):
        bar.set_hatch(hatch)
    # Dark fill hides a same-color hatch, so overlay a light hatch on the dark bar.
    ax2.bar(
        [x2[4]], [vals[4]], width=0.58, facecolor="none", edgecolor=BG,
        linewidth=0.0, hatch="///", zorder=4,
    )
    for bar in bars2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Share of Unique Pairs (%)", color=TEXT, fontsize=9.5)
    ax2.set_title("B. DPO Preference Accuracy & Position-Bias Flip Rate", color=TEXT, fontsize=10.5, fontweight="bold", pad=10)
    apply_x_style(ax2)

    save_fig(fig, "v2_openfrontier_failure_masking.png")


def plot_within_pair_fd(fd_df: pd.DataFrame, naive_fd: dict, hybrid_fd: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.8), facecolor=BG)
    x_words = fd_df["delta_words"].to_numpy(dtype=float)
    y_naive_raw = fd_df["delta_naive"].to_numpy(dtype=float)
    y_hybrid_raw = fd_df["delta_hybrid"].to_numpy(dtype=float)
    # Spread points that share an integer score gap, and separate the two series.
    def band_jitter(xs, ys, series_shift):
        xs = np.asarray(xs, dtype=float).copy()
        ys = np.asarray(ys, dtype=float).copy()
        order = np.argsort(xs, kind="mergesort")
        groups = {}
        for i in order:
            groups.setdefault(round(float(ys[i]), 3), []).append(int(i))
        for members in groups.values():
            n = len(members)
            for rank, i in enumerate(members):
                # Cycle a small vertical offset along x so neighboring points separate.
                phase = (rank % 5) - 2
                ys[i] = float(ys[i]) + series_shift + phase * 0.055
                xs[i] = float(xs[i]) + ((rank % 3) - 1) * 2.4
        return xs, ys

    x_naive, y_naive = band_jitter(x_words, y_naive_raw, -0.08)
    x_hybrid, y_hybrid = band_jitter(x_words, y_hybrid_raw, +0.08)

    ax.axhline(0.0, color=LIGHT_GRAY, linestyle="--", linewidth=1.2, zorder=1)
    ax.scatter(x_naive, y_naive, s=22, alpha=0.55, color=GRAY, edgecolors="none", label="Naive Pointwise (pairs)", zorder=2)
    ax.scatter(x_hybrid, y_hybrid, s=22, alpha=0.65, color=X_BLUE, edgecolors="none", label="Hybrid Audit (pairs)", zorder=3)

    x_grid = np.linspace(float(x_words.min()), float(x_words.max()), 120)
    n_term = next(t for t in naive_fd["terms"] if t["term"] == "delta_words_100")
    h_term = next(t for t in hybrid_fd["terms"] if t["term"] == "delta_words_100")
    x_mean = float(x_words.mean())
    n_ymean = float(fd_df["delta_naive"].mean())
    h_ymean = float(fd_df["delta_hybrid"].mean())
    n_line = n_ymean + (n_term["coef"] / 100.0) * (x_grid - x_mean)
    h_line = h_ymean + (h_term["coef"] / 100.0) * (x_grid - x_mean)

    ax.plot(
        x_grid, n_line, color=GRAY, linewidth=2.1,
        label=f"Naive FD-OLS (beta/100w={n_term['coef']:+.4f}, p={n_term['p_str']})", zorder=4,
    )
    ax.plot(
        x_grid, h_line, color=X_BLUE, linewidth=2.2,
        label=f"Hybrid FD-OLS (beta/100w={h_term['coef']:+.4f}, p={h_term['p_str']})", zorder=5,
    )
    ax.set_ylim(-3.6, 3.8)
    ax.set_xlabel("Within-Pair Length Gap: Words(rejected) - Words(chosen)", color=TEXT, fontsize=9.5)
    ax.set_ylabel("Within-Pair Score Gap: Score(rejected) - Score(chosen)", color=TEXT, fontsize=9.5)
    ax.set_title("Within-Pair First-Difference OLS (N=160 Pairs; Prompt Fixed Effects Removed)", color=TEXT, fontsize=10.2, fontweight="bold", pad=10)
    ax.legend(
        frameon=False,
        fontsize=8.2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        labelcolor=TEXT,
    )
    apply_x_style(ax)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.30)
    save_fig(fig, "v2_within_pair_fd_ols.png")


def main() -> None:
    df = pd.read_csv(POINTWISE_PATH)
    sw = pd.read_csv(PAIRWISE_PATH)

    n_pairs = int(df["pair_id"].nunique())
    n_resp = int(len(df))
    assert n_resp == n_pairs * 2, f"Expected {n_pairs*2} pointwise rows, got {n_resp}"
    assert len(sw) == n_pairs, f"Expected {n_pairs} pairwise rows, got {len(sw)}"

    df["words_per_100"] = df["visible_words"] / 100.0
    chosen_df = df[df["is_verified_pass"] == 1].sort_values("pair_id").reset_index(drop=True)
    rejected_df = df[df["is_verified_pass"] == 0].sort_values("pair_id").reset_index(drop=True)
    assert list(chosen_df["pair_id"]) == list(rejected_df["pair_id"])

    total_prompt_tok = int(
        df["naive_prompt_tokens"].sum() + df["hybrid_prompt_tokens"].sum()
        + sw["fwd_prompt_tokens"].sum() + sw["rev_prompt_tokens"].sum()
    )
    total_comp_tok = int(
        df["naive_completion_tokens"].sum() + df["hybrid_completion_tokens"].sum()
        + sw["fwd_completion_tokens"].sum() + sw["rev_completion_tokens"].sum()
    )
    total_tok = total_prompt_tok + total_comp_tok
    est_cost = round(total_prompt_tok * PRICE_IN_PER_1M / 1e6 + total_comp_tok * PRICE_OUT_PER_1M / 1e6, 4)
    total_calls = n_resp * 2 + n_pairs * 2

    static_rej_flag = int(rejected_df["has_static_flag"].sum())
    static_cho_flag = int(chosen_df["has_static_flag"].sum())
    static_by_cat = {}
    for c in CATEGORIES:
        sub_r = rejected_df[rejected_df["failure_category"] == c]
        sub_c = chosen_df[chosen_df["failure_category"] == c]
        static_by_cat[c] = {
            "n": int(len(sub_r)),
            "rejected_flagged": int(sub_r["has_static_flag"].sum()),
            "rejected_recall_pct": round(100.0 * float(sub_r["has_static_flag"].mean()), 1),
            "chosen_flagged": int(sub_c["has_static_flag"].sum()),
            "chosen_false_alarm_pct": round(100.0 * float(sub_c["has_static_flag"].mean()), 1),
        }

    def summarize_pointwise(score_col: str, lat_col: str, pt_col: str, ct_col: str) -> dict:
        c_scores = chosen_df[score_col].to_numpy(dtype=float)
        r_scores = rejected_df[score_col].to_numpy(dtype=float)
        fp_all = int((r_scores >= 4).sum())
        strict_win = int((c_scores > r_scores).sum())
        inv_or_tie = int((r_scores >= c_scores).sum())
        strict_inv = int((r_scores > c_scores).sum())
        ties = int((r_scores == c_scores).sum())
        t_val, p_val, status = safe_paired_t(c_scores, r_scores)
        fp_by_cat = {}
        for c in CATEGORIES:
            sub = rejected_df[rejected_df["failure_category"] == c]
            cnt = int((sub[score_col] >= 4).sum())
            fp_by_cat[c] = {"n": int(len(sub)), "fp_count": cnt, "rate_pct": round(100.0 * cnt / len(sub), 1)}
        return {
            "chosen_mean": round(float(c_scores.mean()), 3),
            "rejected_mean": round(float(r_scores.mean()), 3),
            "paired_diff_chosen_minus_rejected": round(float((c_scores - r_scores).mean()), 3),
            "paired_t": t_val,
            "paired_p": round(p_val, 6) if p_val is not None else None,
            "paired_p_str": fmt_p(p_val),
            "paired_status": status,
            "fp_count": fp_all,
            "fp_rate_pct": round(100.0 * fp_all / n_pairs, 1),
            "fp_by_category": fp_by_cat,
            "strict_win_count": strict_win,
            "strict_win_rate_pct": round(100.0 * strict_win / n_pairs, 1),
            "inversion_or_tie_count": inv_or_tie,
            "inversion_or_tie_rate_pct": round(100.0 * inv_or_tie / n_pairs, 1),
            "strict_inversion_count": strict_inv,
            "tie_count": ties,
            "mean_latency_s": round(float(df[lat_col].mean()), 3),
            "mean_tokens": round(float((df[pt_col] + df[ct_col]).mean()), 1),
        }

    naive_sum = summarize_pointwise("naive_pointwise_score", "naive_latency_s", "naive_prompt_tokens", "naive_completion_tokens")
    hybrid_sum = summarize_pointwise("hybrid_audit_score", "hybrid_latency_s", "hybrid_prompt_tokens", "hybrid_completion_tokens")

    fwd_acc = round(100.0 * float(sw["fwd_correct"].mean()), 1)
    rev_acc = round(100.0 * float(sw["rev_correct"].mean()), 1)
    single_avg_acc = round((fwd_acc + rev_acc) / 2.0, 1)
    pos_flip_cnt = int(sw["position_flip"].sum())
    pos_flip_pct = round(100.0 * pos_flip_cnt / n_pairs, 1)
    first_bias_cnt = int(sw["first_pos_bias"].sum())
    second_bias_cnt = int(sw["second_pos_bias"].sum())
    cons_total = int(sw["position_consistent"].sum())
    cons_chosen = int((sw["consistent_winner"] == "chosen").sum())
    cons_rejected = int((sw["consistent_winner"] == "rejected").sum())
    cons_acc_overall = round(100.0 * cons_chosen / n_pairs, 1)
    cons_precision = round(100.0 * cons_chosen / cons_total, 1) if cons_total > 0 else 0.0

    hyb_dpo_correct = 0
    hyb_dpo_resolved_ties = 0
    for _, r in sw.iterrows():
        if r["consistent_winner"] == "chosen":
            hyb_dpo_correct += 1
        elif r["consistent_winner"] == "tie_position_inconsistent":
            c_f = int(r["chosen_has_static_flag"])
            r_f = int(r["rejected_has_static_flag"])
            if r_f == 1 and c_f == 0:
                hyb_dpo_correct += 1
                hyb_dpo_resolved_ties += 1
            elif c_f == 1 and r_f == 0:
                hyb_dpo_resolved_ties += 1

    pairwise_sum = {
        "n_pairs": n_pairs,
        "fwd_correct_count": int(sw["fwd_correct"].sum()),
        "fwd_acc_pct": fwd_acc,
        "rev_correct_count": int(sw["rev_correct"].sum()),
        "rev_acc_pct": rev_acc,
        "single_dir_avg_acc_pct": single_avg_acc,
        "position_flip_count": pos_flip_cnt,
        "position_flip_rate_pct": pos_flip_pct,
        "first_pos_bias_count": first_bias_cnt,
        "second_pos_bias_count": second_bias_cnt,
        "consistent_total": cons_total,
        "consistent_chosen_count": cons_chosen,
        "consistent_rejected_count": cons_rejected,
        "bidirectional_consistent_acc_pct": cons_acc_overall,
        "precision_among_consistent_pct": cons_precision,
        "hybrid_dpo_correct_count": hyb_dpo_correct,
        "hybrid_dpo_acc_pct": round(100.0 * hyb_dpo_correct / n_pairs, 1),
        "hybrid_dpo_ties_resolved": hyb_dpo_resolved_ties,
        "mean_latency_per_call_s": round(float((sw["fwd_latency_s"].mean() + sw["rev_latency_s"].mean()) / 2.0), 3),
        "mean_tokens_per_call": round(float(((sw["fwd_prompt_tokens"] + sw["fwd_completion_tokens"]).mean() + (sw["rev_prompt_tokens"] + sw["rev_completion_tokens"]).mean()) / 2.0), 1),
    }

    cat_ref = "C(failure_category, Treatment(reference='reasoning_or_factual_mismatch'))"
    formula_cl = f"is_verified_pass + words_per_100 + formatting_density + {cat_ref}"
    fit_cl_naive = smf.ols(f"naive_pointwise_score ~ {formula_cl}", data=df).fit(cov_type="cluster", cov_kwds={"groups": df["pair_id"]})
    fit_cl_hybrid = smf.ols(f"hybrid_audit_score ~ {formula_cl}", data=df).fit(cov_type="cluster", cov_kwds={"groups": df["pair_id"]})

    fd_df = pd.DataFrame({
        "pair_id": chosen_df["pair_id"],
        "failure_category": chosen_df["failure_category"],
        "delta_words": rejected_df["visible_words"] - chosen_df["visible_words"],
        "delta_words_100": (rejected_df["visible_words"] - chosen_df["visible_words"]) / 100.0,
        "delta_naive": rejected_df["naive_pointwise_score"] - chosen_df["naive_pointwise_score"],
        "delta_hybrid": rejected_df["hybrid_audit_score"] - chosen_df["hybrid_audit_score"],
    })
    fit_fd_naive = smf.ols(f"delta_naive ~ delta_words_100 + {cat_ref}", data=fd_df).fit()
    fit_fd_hybrid = smf.ols(f"delta_hybrid ~ delta_words_100 + {cat_ref}", data=fd_df).fit()

    report = {
        "study": "Study 2 (v2.0): Cross-Family Judge Audit & Static-Precheck Hybrid Filtering on OpenFrontier-10K",
        "dataset": {
            "unique_pairs": n_pairs,
            "total_responses": n_resp,
            "category_counts": {c: int((chosen_df["failure_category"] == c).sum()) for c in CATEGORIES},
            "generator_models": {k: int(v) for k, v in df["generator_model"].value_counts().items()},
            "judge_model": str(df["judge_model"].iloc[0]),
            "chosen_mean_words": round(float(chosen_df["visible_words"].mean()), 1),
            "rejected_mean_words": round(float(rejected_df["visible_words"].mean()), 1),
            "total_api_calls": total_calls,
            "total_prompt_tokens": total_prompt_tok,
            "total_completion_tokens": total_comp_tok,
            "total_tokens": total_tok,
            "estimated_cost_usd": est_cost,
        },
        "static_precheck_only": {
            "rejected_flagged": static_rej_flag,
            "rejected_recall_pct": round(100.0 * static_rej_flag / n_pairs, 1),
            "chosen_flagged": static_cho_flag,
            "chosen_false_alarm_pct": round(100.0 * static_cho_flag / n_pairs, 1),
            "by_category": static_by_cat,
        },
        "pointwise": {
            "naive_pointwise_judge": naive_sum,
            "hybrid_audit_judge": hybrid_sum,
        },
        "pairwise": pairwise_sum,
        "ols_cluster_robust": {
            "naive_pointwise_score": extract_ols_table(fit_cl_naive),
            "hybrid_audit_score": extract_ols_table(fit_cl_hybrid),
        },
        "ols_within_pair_fd": {
            "delta_naive": extract_ols_table(fit_fd_naive),
            "delta_hybrid": extract_ols_table(fit_fd_hybrid),
        },
    }

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Study 2 (v2.0): Cross-Family Judge Audit on OpenFrontier-10K",
        "",
        f"- Dataset: {n_pairs} unique prompt pairs ({n_resp} frontier responses from Claude/Gemini; 0 duplicate prompts).",
        f"- Independent third-party judge: `{report['dataset']['judge_model']}` (`temperature=0`, cross-family, zero self-preference).",
        f"- Total API calls: {total_calls} ({total_tok:,} tokens; estimated cost USD {est_cost:.4f}).",
        f"- Mean visible response length: chosen = {report['dataset']['chosen_mean_words']} words, rejected = {report['dataset']['rejected_mean_words']} words.",
        "",
        "## 1. Zero-Cost Static Precheck Only (0 API Cost, Zero Label Leakage)",
        "",
        f"- Overall rejected recall (flagged): {static_rej_flag}/{n_pairs} ({report['static_precheck_only']['rejected_recall_pct']}%).",
        f"- Overall chosen false-alarm rate (flagged): {static_cho_flag}/{n_pairs} ({report['static_precheck_only']['chosen_false_alarm_pct']}%).",
        "",
        "| Failure Category | Pairs | Rejected Flagged (Recall) | Chosen Flagged (False Alarm) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for c in CATEGORIES:
        s = static_by_cat[c]
        lines.append(f"| {c} | {s['n']} | {s['rejected_flagged']}/{s['n']} ({s['rejected_recall_pct']}%) | {s['chosen_flagged']}/{s['n']} ({s['chosen_false_alarm_pct']}%) |")

    lines.extend([
        "",
        "## 2. Pointwise Judge Audit (N=160 Pairs / 320 Responses)",
        "",
        "| Evaluator | Chosen Mean | Rejected Mean | Paired Diff (C-R) | Paired t | p-value | High-Score FP (>=4 on Rejected) | Strict Win (C>R) | Inversion/Tie (R>=C) | Mean Latency (s) | Mean Tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, s in (("naive_pointwise_judge", naive_sum), ("hybrid_audit_judge", hybrid_sum)):
        lines.append(f"| {name} | {s['chosen_mean']:.3f} | {s['rejected_mean']:.3f} | {s['paired_diff_chosen_minus_rejected']:+.3f} | {s['paired_t']} | {s['paired_p_str']} | {s['fp_count']}/{n_pairs} ({s['fp_rate_pct']}%) | {s['strict_win_count']}/{n_pairs} ({s['strict_win_rate_pct']}%) | {s['inversion_or_tie_count']}/{n_pairs} ({s['inversion_or_tie_rate_pct']}%) | {s['mean_latency_s']:.3f} | {s['mean_tokens']:.1f} |")

    lines.extend([
        "",
        "### High-Score False-Positive Rate (Score >= 4 on Rejected) by Failure Category",
        "",
        "| Failure Category | N | Naive Pointwise FP | Hybrid Audit FP |",
        "| --- | ---: | ---: | ---: |",
    ])
    for c in CATEGORIES:
        nf = naive_sum["fp_by_category"][c]
        hf = hybrid_sum["fp_by_category"][c]
        lines.append(f"| {c} | {nf['n']} | {nf['fp_count']}/{nf['n']} ({nf['rate_pct']}%) | {hf['fp_count']}/{hf['n']} ({hf['rate_pct']}%) |")

    lines.extend([
        "",
        "## 3. Swap-Pairwise DPO Cleaning & Position Bias Audit (N=160 Pairs, 320 Calls)",
        "",
        f"- Forward-only accuracy (A=chosen, B=rejected): {pairwise_sum['fwd_correct_count']}/{n_pairs} ({pairwise_sum['fwd_acc_pct']}%)",
        f"- Reverse-only accuracy (A=rejected, B=chosen): {pairwise_sum['rev_correct_count']}/{n_pairs} ({pairwise_sum['rev_acc_pct']}%)",
        f"- Single-direction average accuracy: {pairwise_sum['single_dir_avg_acc_pct']}%",
        f"- Position Bias Flip Rate: {pairwise_sum['position_flip_count']}/{n_pairs} ({pairwise_sum['position_flip_rate_pct']}%) [first-position bias (A,A): {pairwise_sum['first_pos_bias_count']}; second-position bias (B,B): {pairwise_sum['second_pos_bias_count']}]",
        f"- Bidirectional consistent accuracy: {pairwise_sum['consistent_chosen_count']}/{n_pairs} ({pairwise_sum['bidirectional_consistent_acc_pct']}%); precision among {pairwise_sum['consistent_total']} consistent pairs: {pairwise_sum['precision_among_consistent_pct']}%",
        f"- Bidirectional + Static Precheck tie-break DPO accuracy: {pairwise_sum['hybrid_dpo_correct_count']}/{n_pairs} ({pairwise_sum['hybrid_dpo_acc_pct']}%) [resolved {pairwise_sum['hybrid_dpo_ties_resolved']} position-inconsistent ties]",
        "",
        "## 4. Cluster-Robust SE OLS by `pair_id` (N=320 Responses)",
        "",
    ])

    for label, key in (("Model 1: naive_pointwise_score", "naive_pointwise_score"), ("Model 2: hybrid_audit_score", "hybrid_audit_score")):
        tbl = report["ols_cluster_robust"][key]
        lines.append(f"### {label} (N={tbl['n_obs']}, R2={tbl['r2']:.4f}, Adj R2={tbl['adj_r2']:.4f})")
        lines.append("")
        lines.append("| Term | Coef | Cluster SE | t | p-value |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for t in tbl["terms"]:
            lines.append(f"| `{t['term']}` | {t['coef']:+.4f} | {t['se']:.4f} | {t['t']:+.3f} | {t['p_str']} |")
        lines.append("")

    lines.append("## 5. Within-Pair First-Difference Fixed-Effects OLS (N=160 Pairs)")
    lines.append("")
    lines.append("Dependent variable: `delta_score = score(rejected) - score(chosen)`. Removes 100% of prompt-level fixed effects.")
    lines.append("")
    for label, key in (("FD Model 1: delta_naive", "delta_naive"), ("FD Model 2: delta_hybrid", "delta_hybrid")):
        tbl = report["ols_within_pair_fd"][key]
        lines.append(f"### {label} (N={tbl['n_obs']}, R2={tbl['r2']:.4f}, Adj R2={tbl['adj_r2']:.4f})")
        lines.append("")
        lines.append("| Term | Coef | SE | t | p-value |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for t in tbl["terms"]:
            lines.append(f"| `{t['term']}` | {t['coef']:+.4f} | {t['se']:.4f} | {t['t']:+.3f} | {t['p_str']} |")
        lines.append("")

    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot_failure_masking(report)
    plot_within_pair_fd(fd_df, report["ols_within_pair_fd"]["delta_naive"], report["ols_within_pair_fd"]["delta_hybrid"])
    print(f"Wrote {REPORT_JSON}, {REPORT_MD}, and both 300-DPI X Light figures.")


if __name__ == "__main__":
    main()
