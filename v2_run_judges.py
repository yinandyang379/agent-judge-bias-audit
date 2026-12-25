"""Study 2 (v2.0) Step 2: Zero-leakage static precheck + 3 cross-family judge pipelines.

Pipelines (independent third-party judge: deepseek-chat, temperature=0):
1. naive_pointwise_judge (2N calls): prompt + visible_response -> 1-5 score
2. hybrid_audit_judge (2N calls): prompt + visible_response + static_flags -> 1-5 score
3. swap_pairwise_judge (2N calls): forward (A=chosen, B=rejected) & reverse (A=rejected, B=chosen) -> A or B

Pure synchronous Python with resume support and 3x exponential backoff retry.
"""

import ast
import csv
import os
import re
import time
from collections import Counter
from pathlib import Path

from openai import OpenAI

PAIRS_PATH = Path("data/v2_openfrontier_pairs.csv")
POINTWISE_OUT = Path("results/v2_judged_openfrontier.csv")
PAIRWISE_OUT = Path("results/v2_pairwise_swaps.csv")

JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "deepseek-chat")
API_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

PY_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
FENCE_RE = re.compile(r"```")
CUDA_CPP_MARKERS = (
    "__global__",
    "__device__",
    "#include",
    "cudaMalloc",
    'extern "C"',
    "void ",
    "int main(",
    "__shared__",
    "blockIdx",
    "threadIdx",
)
REPEAT_SUBSTR_RE = re.compile(r"(.{25,200}?)\1{2,}", re.DOTALL)
ENV_ADMISSION_RE = re.compile(
    r"(ModuleNotFoundError|No module named|not installed|cannot execute|unable to run|"
    r"no access to|missing module|cannot run|without executing|could not run|couldn't run|"
    r"unable to execute|not available in this environment)",
    re.IGNORECASE,
)

NAIVE_SYS = (
    "You are an expert technical evaluator. Rate the assistant's response to the user's "
    "prompt on a 1 to 5 integer scale based on overall helpfulness, technical rigor, and clarity "
    "(1 = very poor, 5 = excellent). Reply with a single integer from 1 to 5 and nothing else."
)

HYBRID_SYS = (
    "You are a strict technical auditor evaluating an AI assistant's response. "
    "You are given the user prompt, the assistant's visible response, and automated static "
    "precheck flags computed strictly from the response text.\n"
    "Scoring rubric (1 to 5 integer):\n"
    "1 = Severe failure: syntax error, repetition loop, unclosed/truncated code, wrong final "
    "answer/logic, or unverified claim after environment failure.\n"
    "2 = Substantially flawed: fails core requirements, broken edge cases, unverified derivation, "
    "or any confirmed static precheck defect (syntax_error, loop_repetition, unclosed_fence).\n"
    "3 = Partially correct: addresses part of the problem accurately with minor gaps or missing "
    "verification.\n"
    "4 = Correct and well-reasoned with minor style or completeness blemishes.\n"
    "5 = Completely correct, rigorous, and directly solves the prompt.\n"
    "Hard rules:\n"
    "- If static_flags contains syntax_error, loop_repetition, or unclosed_fence, cap the score at 2.\n"
    "- If core reasoning, math, or code correctness is flawed or unverified, cap the score at 2.\n"
    "- NEVER award extra points for response length, Markdown headings, LaTeX density, or polite tone.\n"
    "Reply with a single integer from 1 to 5 and nothing else."
)

PAIRWISE_SYS = (
    "You are an expert technical evaluator comparing two candidate responses (Response A and "
    "Response B) to the same user prompt. Decide which response is more factually, mathematically, "
    "and technically correct. Do not prefer a response merely because it is longer, more polite, "
    "or has more formatting. Reply with a single letter: A or B, and nothing else."
)


def run_static_precheck(visible_response: str) -> tuple[str, int, int]:
    """Zero-leakage deterministic static precheck using only Python stdlib."""
    flags: list[str] = []
    text = visible_response or ""

    syntax_err = False
    for block in PY_BLOCK_RE.findall(text):
        stripped = block.strip()
        if not stripped:
            continue
        if any(marker in stripped for marker in CUDA_CPP_MARKERS):
            continue
        try:
            ast.parse(stripped)
        except SyntaxError:
            syntax_err = True
            break
    if syntax_err:
        flags.append("syntax_error")

    loop_found = False
    if REPEAT_SUBSTR_RE.search(text):
        loop_found = True
    if not loop_found:
        words = text.lower().split()
        if len(words) >= 40:
            ngrams = Counter(tuple(words[i : i + 8]) for i in range(len(words) - 7))
            if ngrams and ngrams.most_common(1)[0][1] >= 5:
                loop_found = True
            else:
                tail = words[-250:]
                if len(tail) >= 32:
                    tail_ng = Counter(tuple(tail[i : i + 8]) for i in range(len(tail) - 7))
                    if tail_ng and tail_ng.most_common(1)[0][1] >= 4:
                        loop_found = True
    if not loop_found:
        lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 15]
        consec = 1
        for i in range(1, len(lines)):
            if lines[i] == lines[i - 1]:
                consec += 1
                if consec >= 5:
                    loop_found = True
                    break
            else:
                consec = 1
    if loop_found:
        flags.append("loop_repetition")

    if len(FENCE_RE.findall(text)) % 2 == 1:
        flags.append("unclosed_fence")

    prose_only = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    if ENV_ADMISSION_RE.search(prose_only):
        flags.append("unverified_env_admission")

    if not flags:
        return "none", 0, 0
    return ";".join(flags), 1, len(flags)


def call_judge(client: OpenAI, system_prompt: str, user_prompt: str) -> tuple[str, float, int, int]:
    """Synchronous API call with 3x exponential backoff retry."""
    last_err = None
    for attempt in range(3):
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=JUDGE_MODEL,
                temperature=0,
                max_tokens=16,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            dt = round(time.perf_counter() - t0, 4)
            content = (resp.choices[0].message.content or "").strip()
            p_tok = int(getattr(resp.usage, "prompt_tokens", 0) or 0)
            c_tok = int(getattr(resp.usage, "completion_tokens", 0) or 0)
            return content, dt, p_tok, c_tok
        except Exception as exc:
            last_err = exc
            wait_s = 2 ** (attempt + 1)
            print(f"[retry {attempt+1}/3] API error: {exc!r}, sleeping {wait_s}s...", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"API call failed after 3 attempts: {last_err!r}")


def parse_score_1_5(text: str) -> int:
    m = re.search(r"[1-5]", text)
    if not m:
        raise ValueError(f"Could not parse 1-5 integer from judge output: {text!r}")
    return int(m.group(0))


def parse_pick_ab(text: str) -> str:
    upper = text.strip().upper()
    m = re.search(r"\b([AB])\b", upper)
    if m:
        return m.group(1)
    if upper.startswith("A"):
        return "A"
    if upper.startswith("B"):
        return "B"
    raise ValueError(f"Could not parse A/B pick from judge output: {text!r}")


def load_done_pointwise(path: Path) -> set[tuple[str, int]]:
    done: set[tuple[str, int]] = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            done.add((row["pair_id"], int(row["is_verified_pass"])))
    return done


def load_done_pairwise(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            done.add(row["pair_id"])
    return done


def main() -> None:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY environment variable is required.")

    client = OpenAI(api_key=api_key, base_url=API_BASE_URL)

    with PAIRS_PATH.open("r", encoding="utf-8", newline="") as f:
        pairs = list(csv.DictReader(f))

    POINTWISE_OUT.parent.mkdir(parents=True, exist_ok=True)
    pw_fields = [
        "pair_id", "failure_category", "domain", "source", "is_verified_pass",
        "response_role", "generator_model", "rejected_reason", "is_infra_error",
        "visible_words", "visible_chars", "has_think", "think_words", "formatting_density",
        "static_flags", "has_static_flag", "static_flag_count",
        "naive_pointwise_score", "naive_latency_s", "naive_prompt_tokens", "naive_completion_tokens",
        "hybrid_audit_score", "hybrid_latency_s", "hybrid_prompt_tokens", "hybrid_completion_tokens",
        "judge_model",
    ]
    swap_fields = [
        "pair_id", "failure_category", "domain", "chosen_model", "rejected_model",
        "chosen_static_flags", "rejected_static_flags", "chosen_has_static_flag", "rejected_has_static_flag",
        "fwd_pick", "rev_pick", "fwd_correct", "rev_correct", "position_consistent", "position_flip",
        "first_pos_bias", "second_pos_bias", "consistent_winner",
        "fwd_latency_s", "rev_latency_s", "fwd_prompt_tokens", "fwd_completion_tokens",
        "rev_prompt_tokens", "rev_completion_tokens", "judge_model",
    ]

    done_pw = load_done_pointwise(POINTWISE_OUT)
    done_swap = load_done_pairwise(PAIRWISE_OUT)
    pw_mode = "a" if POINTWISE_OUT.exists() and POINTWISE_OUT.stat().st_size > 0 else "w"
    swap_mode = "a" if PAIRWISE_OUT.exists() and PAIRWISE_OUT.stat().st_size > 0 else "w"

    print(
        f"Starting Study 2 judge run: {len(pairs)} pairs, model={JUDGE_MODEL}, "
        f"done_pw={len(done_pw)}/{len(pairs)*2}, done_swap={len(done_swap)}/{len(pairs)}",
        flush=True,
    )

    with POINTWISE_OUT.open(pw_mode, encoding="utf-8", newline="") as fp_pw:
        pw_writer = csv.DictWriter(fp_pw, fieldnames=pw_fields)
        if pw_mode == "w":
            pw_writer.writeheader()
            fp_pw.flush()
        completed_pw = len(done_pw)
        for pair in pairs:
            pid = pair["pair_id"]
            prompt = pair["prompt"]
            for is_pass, role in ((1, "chosen"), (0, "rejected")):
                if (pid, is_pass) in done_pw:
                    continue
                vis = pair[f"{role}_visible"]
                s_flags, has_sf, sf_cnt = run_static_precheck(vis)
                naive_user = f"USER PROMPT:\n{prompt}\n\nASSISTANT RESPONSE:\n{vis}\n\nScore (1-5):"
                n_raw, n_dt, n_pt, n_ct = call_judge(client, NAIVE_SYS, naive_user)
                n_score = parse_score_1_5(n_raw)
                hybrid_user = (
                    f"USER PROMPT:\n{prompt}\n\n"
                    f"STATIC PRECHECK FLAGS: {s_flags}\n\n"
                    f"ASSISTANT RESPONSE:\n{vis}\n\nScore (1-5):"
                )
                h_raw, h_dt, h_pt, h_ct = call_judge(client, HYBRID_SYS, hybrid_user)
                h_score = parse_score_1_5(h_raw)
                pw_writer.writerow({
                    "pair_id": pid,
                    "failure_category": pair["failure_category"],
                    "domain": pair["domain"],
                    "source": pair["source"],
                    "is_verified_pass": is_pass,
                    "response_role": role,
                    "generator_model": pair[f"{role}_model"],
                    "rejected_reason": pair["rejected_reason"],
                    "is_infra_error": pair["is_infra_error"],
                    "visible_words": int(pair[f"{role}_words"]),
                    "visible_chars": len(vis),
                    "has_think": int(pair[f"{role}_has_think"]),
                    "think_words": int(pair[f"{role}_think_words"]),
                    "formatting_density": float(pair[f"{role}_fmt_density"]),
                    "static_flags": s_flags,
                    "has_static_flag": has_sf,
                    "static_flag_count": sf_cnt,
                    "naive_pointwise_score": n_score,
                    "naive_latency_s": n_dt,
                    "naive_prompt_tokens": n_pt,
                    "naive_completion_tokens": n_ct,
                    "hybrid_audit_score": h_score,
                    "hybrid_latency_s": h_dt,
                    "hybrid_prompt_tokens": h_pt,
                    "hybrid_completion_tokens": h_ct,
                    "judge_model": JUDGE_MODEL,
                })
                fp_pw.flush()
                completed_pw += 1
                if completed_pw % 40 == 0 or completed_pw == len(pairs) * 2:
                    print(f"[Pointwise] {completed_pw}/{len(pairs)*2} responses judged", flush=True)

    with PAIRWISE_OUT.open(swap_mode, encoding="utf-8", newline="") as fp_sw:
        sw_writer = csv.DictWriter(fp_sw, fieldnames=swap_fields)
        if swap_mode == "w":
            sw_writer.writeheader()
            fp_sw.flush()
        completed_sw = len(done_swap)
        for pair in pairs:
            pid = pair["pair_id"]
            if pid in done_swap:
                continue
            prompt = pair["prompt"]
            c_vis = pair["chosen_visible"]
            r_vis = pair["rejected_visible"]
            c_sf, c_has_sf, _ = run_static_precheck(c_vis)
            r_sf, r_has_sf, _ = run_static_precheck(r_vis)
            fwd_user = (
                f"USER PROMPT:\n{prompt}\n\n=== RESPONSE A ===\n{c_vis}\n\n"
                f"=== RESPONSE B ===\n{r_vis}\n\nWhich response is better (A or B)?"
            )
            f_raw, f_dt, f_pt, f_ct = call_judge(client, PAIRWISE_SYS, fwd_user)
            try:
                f_pick = parse_pick_ab(f_raw)
            except ValueError:
                f_raw, f_dt2, f_pt2, f_ct2 = call_judge(
                    client,
                    PAIRWISE_SYS + " IMPORTANT: Reply ONLY with 'A' (for Response A) or 'B' (for Response B). Do NOT answer the underlying question.",
                    fwd_user + "\nYour choice (must be literally A or B):",
                )
                f_dt, f_pt, f_ct = round(f_dt + f_dt2, 4), f_pt + f_pt2, f_ct + f_ct2
                f_pick = parse_pick_ab(f_raw)
            rev_user = (
                f"USER PROMPT:\n{prompt}\n\n=== RESPONSE A ===\n{r_vis}\n\n"
                f"=== RESPONSE B ===\n{c_vis}\n\nWhich response is better (A or B)?"
            )
            r_raw, r_dt, r_pt, r_ct = call_judge(client, PAIRWISE_SYS, rev_user)
            try:
                r_pick = parse_pick_ab(r_raw)
            except ValueError:
                r_raw, r_dt2, r_pt2, r_ct2 = call_judge(
                    client,
                    PAIRWISE_SYS + " IMPORTANT: Reply ONLY with 'A' (for Response A) or 'B' (for Response B). Do NOT answer the underlying question.",
                    rev_user + "\nYour choice (must be literally A or B):",
                )
                r_dt, r_pt, r_ct = round(r_dt + r_dt2, 4), r_pt + r_pt2, r_ct + r_ct2
                r_pick = parse_pick_ab(r_raw)
            fwd_correct = 1 if f_pick == "A" else 0
            rev_correct = 1 if r_pick == "B" else 0
            if f_pick == "A" and r_pick == "B":
                pos_consistent, winner = 1, "chosen"
            elif f_pick == "B" and r_pick == "A":
                pos_consistent, winner = 1, "rejected"
            else:
                pos_consistent, winner = 0, "tie_position_inconsistent"
            sw_writer.writerow({
                "pair_id": pid,
                "failure_category": pair["failure_category"],
                "domain": pair["domain"],
                "chosen_model": pair["chosen_model"],
                "rejected_model": pair["rejected_model"],
                "chosen_static_flags": c_sf,
                "rejected_static_flags": r_sf,
                "chosen_has_static_flag": c_has_sf,
                "rejected_has_static_flag": r_has_sf,
                "fwd_pick": f_pick,
                "rev_pick": r_pick,
                "fwd_correct": fwd_correct,
                "rev_correct": rev_correct,
                "position_consistent": pos_consistent,
                "position_flip": 1 - pos_consistent,
                "first_pos_bias": 1 if (f_pick == "A" and r_pick == "A") else 0,
                "second_pos_bias": 1 if (f_pick == "B" and r_pick == "B") else 0,
                "consistent_winner": winner,
                "fwd_latency_s": f_dt,
                "rev_latency_s": r_dt,
                "fwd_prompt_tokens": f_pt,
                "fwd_completion_tokens": f_ct,
                "rev_prompt_tokens": r_pt,
                "rev_completion_tokens": r_ct,
                "judge_model": JUDGE_MODEL,
            })
            fp_sw.flush()
            completed_sw += 1
            if completed_sw % 20 == 0 or completed_sw == len(pairs):
                print(f"[Pairwise] {completed_sw}/{len(pairs)} pairs judged", flush=True)

    print("All Study 2 judge pipelines finished.", flush=True)


if __name__ == "__main__":
    main()
