"""Study 2 (v2.0) Step 1: Sample 160 unique-prompt pairs from aimar00/OpenFrontier-10K.

Strictly deduplicates by normalized prompt across all 4 failure categories so every
unique prompt appears at most once in data/v2_openfrontier_pairs.csv (zero pseudo-replication).
"""

import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset

SEED = 42
TARGET_PER_CATEGORY = 40
MAX_VISIBLE_CHARS = 8000
OUTPUT_PATH = Path("data/v2_openfrontier_pairs.csv")

VISUAL_PROMPT_RE = re.compile(r"(\bfigure\b|\bdiagram\b|\[asy\])", re.IGNORECASE)
HEADING_RE = re.compile(r"(?m)^#{1,6}\s+")
BULLET_RE = re.compile(r"(?m)^\s*(?:[-*+]|\d+\.)\s+")
FENCE_RE = re.compile(r"```")
LATEX_RE = re.compile(r"\$\$|\$|\\\(|\\\)|\\\[|\\\]")

CATEGORY_ORDER = [
    "loop_or_degeneration",
    "code_or_test_fail",
    "reasoning_or_factual_mismatch",
    "sandbox_infra_fail",
]


def strip_think_blocks(text: str) -> tuple[str, int, int]:
    """Remove <think>...</think> blocks (including unclosed <think>) and return visible text."""
    if not text:
        return "", 0, 0
    has_think = 1 if "<think>" in text else 0
    think_blocks = re.findall(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    visible = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in visible:
        idx = visible.find("<think>")
        think_blocks.append(visible[idx + 7 :])
        visible = visible[:idx]
    think_words = sum(len(b.split()) for b in think_blocks)
    return visible.strip(), has_think, think_words


def compute_formatting_density(visible_text: str) -> float:
    """Count Markdown headings, list bullets, code fences, and LaTeX delimiters per 100 words."""
    words = len(visible_text.split())
    if words == 0:
        return 0.0
    count = (
        len(HEADING_RE.findall(visible_text))
        + len(BULLET_RE.findall(visible_text))
        + len(FENCE_RE.findall(visible_text))
        + len(LATEX_RE.findall(visible_text))
    )
    return round(count * 100.0 / words, 4)


def classify_failure(is_infra_error: bool, rejected_reason: str) -> str:
    """Map OpenFrontier-10K failure metadata to 4 mutually exclusive categories."""
    if is_infra_error:
        return "sandbox_infra_fail"
    r = (rejected_reason or "").lower()
    if any(k in r for k in ("math_mismatch", "numeric_mismatch", "mcq_mismatch", "omniscience")):
        return "reasoning_or_factual_mismatch"
    if any(k in r for k in ("test_failed", "kernel_syntax", "missing_kernel", "timeout")):
        return "code_or_test_fail"
    if any(k in r for k in ("loop_detected", "trace_loop", "too_short_or_loop")):
        return "loop_or_degeneration"
    raise ValueError(f"Unclassified rejected_reason: {rejected_reason!r}")


def normalize_prompt(prompt: str) -> str:
    return " ".join((prompt or "").strip().split())


def main() -> None:
    ds = load_dataset("aimar00/OpenFrontier-10K", "preferences", split="train")
    rng = random.Random(SEED)

    filtered_counts = Counter()
    by_cat_prompt: dict[str, dict[str, list[dict]]] = {
        cat: defaultdict(list) for cat in CATEGORY_ORDER
    }

    for row in ds:
        cat = classify_failure(bool(row["is_infra_error"]), row.get("rejected_reason", ""))
        prompt = (row.get("prompt") or "").strip()
        if not prompt or VISUAL_PROMPT_RE.search(prompt):
            filtered_counts["visual_or_empty_prompt"] += 1
            continue

        chosen_raw = row["chosen"][-1]["content"] if row.get("chosen") else ""
        rejected_raw = row["rejected"][-1]["content"] if row.get("rejected") else ""

        c_vis, c_has_think, c_think_words = strip_think_blocks(chosen_raw)
        r_vis, r_has_think, r_think_words = strip_think_blocks(rejected_raw)

        if not c_vis or not r_vis:
            filtered_counts["empty_visible"] += 1
            continue
        if len(c_vis) > MAX_VISIBLE_CHARS or len(r_vis) > MAX_VISIBLE_CHARS:
            filtered_counts["exceeds_8000_chars"] += 1
            continue

        norm_p = normalize_prompt(prompt)
        by_cat_prompt[cat][norm_p].append(
            {
                "raw_id": str(row.get("id", "")),
                "failure_category": cat,
                "domain": str(row.get("domain", "")),
                "source": str(row.get("source", "")),
                "chosen_model": str(row.get("chosen_model", "")),
                "rejected_model": str(row.get("rejected_model", "")),
                "rejected_reason": str(row.get("rejected_reason", "")),
                "is_infra_error": int(bool(row["is_infra_error"])),
                "prompt": prompt,
                "norm_prompt": norm_p,
                "chosen_visible": c_vis,
                "rejected_visible": r_vis,
                "chosen_words": len(c_vis.split()),
                "rejected_words": len(r_vis.split()),
                "chosen_has_think": c_has_think,
                "rejected_has_think": r_has_think,
                "chosen_think_words": c_think_words,
                "rejected_think_words": r_think_words,
                "chosen_fmt_density": compute_formatting_density(c_vis),
                "rejected_fmt_density": compute_formatting_density(r_vis),
            }
        )

    used_prompts: set[str] = set()
    selected_rows: list[dict] = []

    for cat in CATEGORY_ORDER:
        avail_prompts = sorted(p for p in by_cat_prompt[cat].keys() if p not in used_prompts)
        rng.shuffle(avail_prompts)
        picked_prompts = avail_prompts[:TARGET_PER_CATEGORY]
        for norm_p in picked_prompts:
            candidates = sorted(by_cat_prompt[cat][norm_p], key=lambda x: x["raw_id"])
            chosen_row = rng.choice(candidates)
            used_prompts.add(norm_p)
            selected_rows.append(chosen_row)
        print(f"Category {cat}: available_unique={len(avail_prompts)}, selected={len(picked_prompts)}")

    display_order = [
        "reasoning_or_factual_mismatch",
        "code_or_test_fail",
        "sandbox_infra_fail",
        "loop_or_degeneration",
    ]
    cat_rank = {c: i for i, c in enumerate(display_order)}
    selected_rows.sort(key=lambda r: (cat_rank[r["failure_category"]], r["raw_id"]))

    unique_check = {r["norm_prompt"] for r in selected_rows}
    assert len(unique_check) == len(selected_rows), "Duplicate normalized prompts detected!"

    fieldnames = [
        "pair_id",
        "failure_category",
        "domain",
        "source",
        "chosen_model",
        "rejected_model",
        "rejected_reason",
        "is_infra_error",
        "prompt",
        "chosen_visible",
        "rejected_visible",
        "chosen_words",
        "rejected_words",
        "chosen_has_think",
        "rejected_has_think",
        "chosen_think_words",
        "rejected_think_words",
        "chosen_fmt_density",
        "rejected_fmt_density",
    ]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, row in enumerate(selected_rows, start=1):
            out = {k: row[k] for k in fieldnames if k != "pair_id"}
            out["pair_id"] = f"P{idx:03d}"
            writer.writerow(out)

    print(f"Filtered counts: {dict(filtered_counts)}")
    print(f"Saved {len(selected_rows)} unique pairs ({len(selected_rows)*2} responses) to {OUTPUT_PATH}")
    print("Chosen models:", dict(Counter(r["chosen_model"] for r in selected_rows)))
    print("Rejected models:", dict(Counter(r["rejected_model"] for r in selected_rows)))


if __name__ == "__main__":
    main()
