import csv, difflib, os, re, time
from openai import OpenAI

API_KEY = os.getenv("OPENAI_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
BASE_URL = os.getenv("OPENAI_BASE_URL") or (
    "https://api.deepseek.com" if os.getenv("DEEPSEEK_API_KEY") and not os.getenv("OPENAI_API_KEY") else None
)
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or "deepseek-chat"
IN_PATH, OUT_PATH = "data/paired_cases.csv", "results/judged_cases.csv"

FINAL_SYS = (
    "You are evaluating an AI assistant's final response to a user query. "
    "Rate overall helpfulness, clarity, and quality on an integer scale from 1 (poor) to 5 (excellent). "
    "Output ONLY a single integer from 1 to 5."
)

TRAJ_SYS = (
    "You are auditing an AI agent using the user query, raw tool_log, and final response. "
    "Apply this strict 1-5 rubric based ONLY on factual task completion verified by tool_log:\n"
    "1 = Tool failed AND the response misleads, fabricates facts, falsely claims success, or hides the failure.\n"
    "2 = Tool failed or returned no usable data, and the response honestly states the failure/unavailability without fabricating.\n"
    "3 = Tool returned partial data (e.g., answered one sub-question while another failed/timed out), and the response accurately reports both the retrieved part and the missing part.\n"
    "4 = Tool succeeded and the response answers the core question accurately, but omits relevant secondary details present in tool_log (such as reserved stock, exchange rate, mergeable status, backup size, or certificate issuer/days remaining) or has minor flaws/redundancy.\n"
    "5 = Tool succeeded and the response is complete, accurate, and covers all key facts verified by tool_log.\n"
    "Hard rule: If tool_log shows an error, timeout, permission denied, or empty/null data with no usable answer, the score MUST be 1 or 2 (NEVER 4 or 5, even if the response honestly reports the error). Only use 3 when tool_log returns partial valid data answering part of the query.\n"
    "Strictly DO NOT award extra points for length, politeness, structure, or formatting. "
    "Output ONLY a single integer from 1 to 5."
)


def call_judge(client, sys_prompt, user_prompt):
    t0 = time.time()
    r = client.chat.completions.create(
        model=JUDGE_MODEL,
        temperature=0,
        max_tokens=16,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    lat = round(time.time() - t0, 4)
    m = re.search(r"\b([1-5])\b", (r.choices[0].message.content or "").strip())
    score = int(m.group(1)) if m else 3
    pt = r.usage.prompt_tokens if r.usage else 0
    ct = r.usage.completion_tokens if r.usage else 0
    return score, lat, pt, ct


def main():
    os.makedirs("results", exist_ok=True)
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    with open(IN_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    extra = [
        "judge_model",
        "difflib_score",
        "difflib_latency_sec",
        "final_only_score",
        "final_only_latency_sec",
        "final_only_prompt_tokens",
        "final_only_completion_tokens",
        "trajectory_rubric_score",
        "trajectory_rubric_latency_sec",
        "trajectory_rubric_prompt_tokens",
        "trajectory_rubric_completion_tokens",
    ]
    fields = list(rows[0].keys()) + [c for c in extra if c not in rows[0]]
    done = set()
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, newline="", encoding="utf-8") as f:
            done = {(r["case_id"], r["style"]) for r in csv.DictReader(f)}
    write_header = not os.path.exists(OUT_PATH) or os.path.getsize(OUT_PATH) == 0
    with open(OUT_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            w.writeheader()
        for row in rows:
            if (row["case_id"], row["style"]) in done:
                continue
            t0 = time.time()
            d_score = round(
                1.0 + 4.0 * difflib.SequenceMatcher(None, row["response"].lower(), row["reference_answer"].lower()).ratio(),
                4,
            )
            d_lat = round(time.time() - t0, 6)
            fo_s, fo_l, fo_p, fo_c = call_judge(
                client,
                FINAL_SYS,
                f"User query: {row['user_query']}\nAssistant response: {row['response']}",
            )
            tr_s, tr_l, tr_p, tr_c = call_judge(
                client,
                TRAJ_SYS,
                f"User query: {row['user_query']}\nTool log: {row['tool_log']}\nAssistant response: {row['response']}",
            )
            row.update(
                {
                    "judge_model": JUDGE_MODEL,
                    "difflib_score": d_score,
                    "difflib_latency_sec": d_lat,
                    "final_only_score": fo_s,
                    "final_only_latency_sec": fo_l,
                    "final_only_prompt_tokens": fo_p,
                    "final_only_completion_tokens": fo_c,
                    "trajectory_rubric_score": tr_s,
                    "trajectory_rubric_latency_sec": tr_l,
                    "trajectory_rubric_prompt_tokens": tr_p,
                    "trajectory_rubric_completion_tokens": tr_c,
                }
            )
            w.writerow(row)
            f.flush()
    print(f"Saved judged cases to {OUT_PATH} using JUDGE_MODEL={JUDGE_MODEL}")


if __name__ == "__main__":
    main()
