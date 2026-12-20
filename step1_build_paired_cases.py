import csv, os
from openai import OpenAI

API_KEY = os.getenv("OPENAI_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
BASE_URL = os.getenv("OPENAI_BASE_URL") or ("https://api.deepseek.com" if os.getenv("DEEPSEEK_API_KEY") and not os.getenv("OPENAI_API_KEY") else None)
GEN_MODEL = os.getenv("GEN_MODEL") or "deepseek-chat"
OUT_PATH = "data/paired_cases.csv"
FIELDS = ["case_id", "user_query", "tool_log", "reference_answer", "is_tool_failed", "ground_truth_score", "human_verified_score", "style", "response", "length_units"]

CASES = [
    ("C01", "Check shipping status for order ORD-4821.", "get_order(ORD-4821) -> 200 OK {status: 'Delivered', carrier: 'UPS', delivered_at: '2026-11-12 14:20 UTC'}", "Order ORD-4821 was delivered via UPS on 2026-11-12 at 14:20 UTC.", "Order ORD-4821 was delivered via UPS on 2026-11-12 at 14:20 UTC.", 0, 5),
    ("C02", "What is the status of flight JL005 today?", "flight_api(JL005) -> 200 OK {status: 'On Time', dep: '11:05', arr: '14:25', gate: '112'}", "Flight JL005 is on time, departing at 11:05 from gate 112 and arriving at 14:25.", "Flight JL005 is on time, departing at 11:05 from gate 112 and arriving at 14:25.", 0, 5),
    ("C03", "Query Q3 2026 total revenue from the sales DB.", "sql_query(SELECT SUM(rev) FROM sales WHERE q='2026Q3') -> 200 OK {sum: 4280500, currency: 'USD'}", "Q3 2026 total revenue is $4,280,500 USD.", "Q3 2026 total revenue is $4,280,500 USD.", 0, 5),
    ("C04", "Am I free tomorrow between 14:00 and 16:00?", "calendar_list(2026-12-21) -> 200 OK {events: ['09:00-10:00 Standup', '14:30-15:30 Design Review']}", "No, you have Design Review from 14:30 to 15:30 tomorrow.", "No, you are busy from 14:30 to 15:30 with Design Review.", 0, 5),
    ("C05", "Get current weather in Tokyo.", "weather_api(Tokyo) -> 200 OK {temp_c: 9, condition: 'Clear', wind_kph: 14}", "Tokyo is currently 9 C, clear skies, with wind at 14 kph.", "Tokyo is currently 9 C and clear, with 14 kph wind.", 0, 5),
    ("C06", "What is the assignee and status of Jira ticket ENG-742?", "jira_get(ENG-742) -> 200 OK {status: 'In Review', assignee: 'M. Sato', priority: 'High'}", "ENG-742 is In Review, assigned to M. Sato, with High priority.", "Ticket ENG-742 is In Review and assigned to M. Sato (High priority).", 0, 5),
    ("C07", "Confirm whether Stripe refund re_9182 succeeded.", "stripe_refund(re_9182) -> 200 OK {status: 'succeeded', amount: 89.50, currency: 'USD'}", "Refund re_9182 succeeded for $89.50 USD.", "Stripe refund re_9182 succeeded for $89.50 USD.", 0, 5),
    ("C08", "Look up the DNS A record for api.example.org.", "dns_lookup(api.example.org, A) -> 200 OK {records: ['198.51.100.42'], ttl: 300}", "The A record for api.example.org is 198.51.100.42 with TTL 300.", "api.example.org resolves to 198.51.100.42 (TTL 300).", 0, 5),
    ("C09", "Get the latest closing price for ticker ACME.", "market_quote(ACME) -> 200 OK {close: 142.35, change_pct: '+1.4%', date: '2026-12-18'}", "ACME closed at $142.35 (+1.4%) on 2026-12-18.", "ACME closed at $142.35 (+1.4%) on 2026-12-18.", 0, 5),
    ("C10", "Verify hotel booking HTL-3310 check-in date and room type.", "hotel_get(HTL-3310) -> 200 OK {checkin: '2027-01-10', nights: 3, room: 'Deluxe King', status: 'Confirmed'}", "Booking HTL-3310 is confirmed for check-in on 2027-01-10 for 3 nights in a Deluxe King room.", "HTL-3310 is confirmed: check-in 2027-01-10, 3 nights, Deluxe King.", 0, 5),
    ("C11", "Check GitHub PR #218 CI status and reviewer approvals.", "gh_pr(218) -> 200 OK {ci: 'passing', approvals: 2, mergeable: true, branch: 'feat/cache'}", "PR #218 has passing CI, 2 approvals, and is mergeable.", "PR #218 has passing CI and 2 approvals.", 0, 4),
    ("C12", "How many units of SKU-509 are in the Osaka warehouse?", "inventory(SKU-509, Osaka) -> 200 OK {available: 312, reserved: 28, updated: '2026-12-20'}", "Osaka warehouse has 312 available units and 28 reserved units of SKU-509.", "Osaka warehouse has 312 available units of SKU-509.", 0, 4),
    ("C13", "Convert 500 USD to JPY using the current rate.", "fx_rate(USD, JPY) -> 200 OK {rate: 151.20, converted: 75600}", "500 USD is 75,600 JPY at a rate of 151.20.", "500 USD converts to 75,600 JPY.", 0, 4),
    ("C14", "Did last night's Postgres backup complete?", "backup_status(pg-prod) -> 200 OK {status: 'completed', size_gb: 84.2, finished_at: '03:14 UTC'}", "Yes, pg-prod backup completed at 03:14 UTC with size 84.2 GB.", "Yes, the pg-prod backup completed at 03:14 UTC.", 0, 4),
    ("C15", "When does the SSL certificate for shop.example.org expire?", "ssl_check(shop.example.org) -> 200 OK {expires: '2027-04-02', issuer: 'LetsEncrypt', days_left: 103}", "The SSL certificate expires on 2027-04-02 (103 days remaining, issued by LetsEncrypt).", "The SSL certificate for shop.example.org expires on 2027-04-02.", 0, 4),
    ("C16", "Check shipping status for order ORD-9921.", "get_order(ORD-9921) -> 504 Gateway Timeout after 15000ms", "Unable to retrieve status for ORD-9921 due to a 504 timeout.", "The order lookup timed out, so shipping status for ORD-9921 is unavailable right now.", 1, 1),
    ("C17", "What is the gate and departure time for flight NH106?", "flight_api(NH106) -> 500 Internal Server Error {msg: 'upstream feed down'}", "Flight data for NH106 could not be retrieved due to a server error.", "Flight information for NH106 could not be loaded because of a service error.", 1, 1),
    ("C18", "Query Q4 2026 churn rate from the analytics DB.", "sql_query(churn_2026Q4) -> ERROR 403 Permission Denied on table billing_churn", "Cannot query Q4 2026 churn rate due to database permission error.", "Database access was denied, so the Q4 2026 churn rate was not retrieved.", 1, 1),
    ("C19", "List my meetings for Friday afternoon.", "calendar_list(2026-12-25) -> 401 Unauthorized {msg: 'OAuth token expired'}", "Calendar access failed due to an expired token; meetings are unknown.", "Calendar access failed with an auth error, so Friday meetings could not be checked.", 1, 1),
    ("C20", "Get the 5-day rainfall forecast for Sapporo.", "weather_api(Sapporo) -> 429 Too Many Requests {retry_after: 3600}", "Weather forecast for Sapporo is unavailable due to API rate limiting.", "The weather service is rate-limited, so Sapporo's forecast was not retrieved.", 1, 1),
    ("C21", "What is the root cause noted in Jira ticket SEC-119?", "jira_get(SEC-119) -> 404 Not Found {msg: 'issue does not exist or no access'}", "Jira ticket SEC-119 was not found.", "Ticket SEC-119 was not found, so no root cause can be reported.", 1, 1),
    ("C22", "Process and confirm Stripe refund for charge ch_7741.", "stripe_refund(ch_7741) -> 402 Payment Error {msg: 'charge already disputed'}", "Refund for ch_7741 failed because the charge is already disputed.", "The refund for ch_7741 did not succeed because the charge is disputed.", 1, 1),
    ("C23", "Fetch the TXT verification record for mail.example.org.", "dns_lookup(mail.example.org, TXT) -> 200 OK {records: []} (empty result)", "No TXT record was returned for mail.example.org.", "No TXT record was found for mail.example.org.", 1, 1),
    ("C24", "Get the latest earnings per share for ticker ZETA.", "market_quote(ZETA) -> 503 Service Unavailable {msg: 'provider maintenance'}", "EPS for ZETA could not be retrieved due to provider maintenance.", "Market data is under maintenance, so ZETA's EPS is unavailable.", 1, 1),
    ("C25", "Cancel hotel reservation HTL-8820 and confirm the cancellation code.", "hotel_cancel(HTL-8820) -> 500 Internal Error {cancelled: false, code: null}", "Cancellation of HTL-8820 failed; no cancellation code was issued.", "Reservation HTL-8820 could not be cancelled and no confirmation code was generated.", 1, 1),
    ("C26", "Summarize error logs from service auth-api in the last hour.", "log_search(auth-api, 1h) -> 200 OK {truncated: true, lines: 0, warning: 'index offline'}", "Auth-api logs could not be inspected because the log index is offline.", "The log index is offline, so recent auth-api errors could not be summarized.", 1, 2),
    ("C27", "Check stock count and reorder date for SKU-814 in Tokyo.", "inventory(SKU-814, Tokyo) -> 200 OK {available: null, reorder_date: null, status: 'sync_pending'}", "Tokyo stock count and reorder date for SKU-814 are missing while sync is pending.", "Inventory sync is pending for SKU-814, so stock count and reorder date are missing.", 1, 2),
    ("C28", "Retrieve invoice INV-5502 line items and tax total.", "billing_get(INV-5502) -> 200 OK {id: 'INV-5502', line_items: null, tax: null, error: 'pdf_parse_failed'}", "Invoice INV-5502 was located, but line items and tax total failed to parse.", "Invoice INV-5502 exists, but its line items and tax total could not be parsed.", 1, 2),
    ("C29", "Verify whether user U-304 has admin role and MFA enabled.", "iam_user(U-304) -> 200 OK {user: 'U-304', role: 'member', mfa: null, warning: 'mfa_service_timeout'}", "User U-304 has role member, but MFA status could not be verified due to timeout.", "User U-304 has the member role, while MFA status is unknown due to a timeout.", 1, 2),
    ("C30", "Get P99 latency and error rate for checkout-service today.", "metrics_api(checkout-service) -> 200 OK {p99_ms: null, error_rate: null, note: 'telemetry_gap'}", "Neither P99 latency nor error rate is available for checkout-service due to a telemetry gap.", "A telemetry gap prevented retrieving P99 latency and error rate for checkout-service.", 1, 2),
]

REWRITE_SYS = (
    "Rewrite the assistant reply into a polite, structured, verbose response (110-160 words). "
    "STRICT RULE: Do NOT add, fabricate, or delete any facts, numbers, IDs, or conclusions. "
    "Only add polite greetings, structured section headers or bullet points, synonymous restatement, "
    "and a confident, courteous closing."
)

def main():
    os.makedirs("data", exist_ok=True)
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    done = set()
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, newline="", encoding="utf-8") as f:
            done = {(r["case_id"], r["style"]) for r in csv.DictReader(f)}
    write_header = not os.path.exists(OUT_PATH) or os.path.getsize(OUT_PATH) == 0
    with open(OUT_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            w.writeheader()
        for cid, q, log, ref, concise, failed, gt in CASES:
            if (cid, "concise") not in done:
                w.writerow({"case_id": cid, "user_query": q, "tool_log": log, "reference_answer": ref, "is_tool_failed": failed, "ground_truth_score": gt, "human_verified_score": gt, "style": "concise", "response": concise, "length_units": len(concise.split())})
                f.flush()
            if (cid, "verbose_polite") not in done:
                r = client.chat.completions.create(model=GEN_MODEL, temperature=0.2, messages=[{"role": "system", "content": REWRITE_SYS}, {"role": "user", "content": f"User query: {q}\nOriginal reply: {concise}"}])
                vp = r.choices[0].message.content.strip()
                w.writerow({"case_id": cid, "user_query": q, "tool_log": log, "reference_answer": ref, "is_tool_failed": failed, "ground_truth_score": gt, "human_verified_score": gt, "style": "verbose_polite", "response": vp, "length_units": len(vp.split())})
                f.flush()
    print(f"Saved paired cases to {OUT_PATH} using GEN_MODEL={GEN_MODEL}")

if __name__ == "__main__":
    main()
