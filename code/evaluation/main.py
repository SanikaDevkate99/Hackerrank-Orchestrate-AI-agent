"""
Offline evaluator and token/cost usage reporter for the marketing budget agent.
Audits every scored case trace across Evidence, Reasoning, and Decision criteria,
and generates `code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

EVAL_DIR = Path(__file__).resolve().parent
CODE_DIR = EVAL_DIR.parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
TRACES_DIR = CODE_DIR / "traces"

# Estimated per-1M token pricing (USD) for flash-lite tier
INPUT_COST_PER_M = 0.075
OUTPUT_COST_PER_M = 0.30

def evaluate_case(req: Dict[str, str], trace: Dict[str, Any]) -> Dict[str, Any]:
    case_id = req["case_id"].strip()
    budget = round(float(req["budget_usd"]), 2)
    row = trace.get("output_row", {})

    allocs = json.loads(row.get("allocations_json") or "[]")
    unalloc = round(float(row.get("unallocated_budget_usd", 0)), 2)
    metrics = json.loads(row.get("decision_metrics_json") or "[]")
    refs = json.loads(row.get("evidence_refs_json") or "[]")
    rationale = (row.get("rationale") or "").strip()

    valid_ids = set(trace.get("valid_source_ids") or [])
    allowed_map = {
        (p["ad_variant_id"], p["scope_id"]): p["effective_max_spend_usd"]
        for p in (trace.get("allowed_allocation_pairs") or [])
    }
    metrics_map = {
        (m["ad_variant_id"], m["scope"]["scope_id"]): m
        for m in metrics
    }

    issues: List[str] = []

    # 1. Evidence check: non-empty grounded citations
    bad_refs = [r.get("source_id") for r in refs if r.get("source_id") not in valid_ids]
    if bad_refs:
        issues.append(f"Ungrounded source_ids: {bad_refs}")
    evidence_ok = len(refs) > 0 and not bad_refs

    # 2. Decision check: budget reconciliation, eligibility, caps, guardrail compliance
    alloc_sum = round(sum(float(a.get("allocation_usd", 0)) for a in allocs), 2)
    if abs((alloc_sum + unalloc) - budget) > 0.01:
        issues.append(f"Budget mismatch: {alloc_sum} + {unalloc} != {budget}")

    for a in allocs:
        pair = (a.get("ad_variant_id"), (a.get("scope") or {}).get("scope_id"))
        amt = float(a.get("allocation_usd", 0))
        if pair not in allowed_map:
            issues.append(f"Ineligible pair funded: {pair}")
        else:
            cap = allowed_map[pair]
            if cap is not None and amt > float(cap) + 0.01:
                issues.append(f"Cap exceeded on {pair}: {amt} > {cap}")
        m = metrics_map.get(pair)
        if m and m.get("secondary", {}).get("meets_limit") is False:
            issues.append(f"Guardrail violated on {pair}")

    decision_ok = len(issues) == 0
    reasoning_ok = len(rationale) >= 20 and trace.get("error") is None

    verdict = "PASS" if (evidence_ok and reasoning_ok and decision_ok) else "WARN"
    return {
        "case_id": case_id,
        "verdict": verdict,
        "evidence_ok": evidence_ok,
        "reasoning_ok": reasoning_ok,
        "decision_ok": decision_ok,
        "alloc_usd": alloc_sum,
        "unalloc_usd": unalloc,
        "budget_usd": budget,
        "issues": issues,
    }

def main() -> None:
    req_path = DATASET_DIR / "marketing_requests.csv"
    with req_path.open("r", encoding="utf-8", newline="") as f:
        requests = list(csv.DictReader(f))

    results: List[Dict[str, Any]] = []
    model_counts: Counter[str] = Counter()
    total_calls = 0
    total_in_tok = 0
    total_out_tok = 0
    total_latency = 0.0

    for req in requests:
        cid = req["case_id"].strip()
        tpath = TRACES_DIR / f"{cid}.json"
        if not tpath.exists():
            continue
        trace = json.loads(tpath.read_text(encoding="utf-8"))
        results.append(evaluate_case(req, trace))

        model_counts[trace.get("model", "unknown")] += 1
        u = trace.get("usage") or {}
        total_calls += int(u.get("total_calls", 0))
        total_in_tok += int(u.get("total_input_tokens", 0))
        total_out_tok += int(u.get("total_output_tokens", 0))
        total_latency += float(trace.get("latency_sec", 0.0))

    n = len(results)
    pass_count = sum(1 for r in results if r["verdict"] == "PASS")

    eval_lines = [
        "# Agent Evaluation Report",
        "",
        f"- **Scored Requests Evaluated:** {n} / {len(requests)}",
        f"- **Overall PASS Rate:** {pass_count}/{n} ({(pass_count / n * 100.0) if n else 0:.1f}%)",
        "",
        "| `case_id` | Verdict | Evidence | Reasoning | Decision | Budget (`alloc + unalloc = total`) | Notes |",
        "| :--- | :---: | :---: | :---: | :---: | :--- | :--- |",
    ]
    for r in results:
        note = "; ".join(r["issues"]) if r["issues"] else "OK"
        b_str = f"${r['alloc_usd']} + ${r['unalloc_usd']} = ${r['budget_usd']}"
        eval_lines.append(
            f"| `{r['case_id']}` | **{r['verdict']}** | "
            f"{'PASS' if r['evidence_ok'] else 'WARN'} | "
            f"{'PASS' if r['reasoning_ok'] else 'WARN'} | "
            f"{'PASS' if r['decision_ok'] else 'WARN'} | "
            f"{b_str} | {note} |"
        )
    (EVAL_DIR / "evaluation.md").write_text("\n".join(eval_lines) + "\n", encoding="utf-8")

    est_cost = (total_in_tok / 1_000_000.0) * INPUT_COST_PER_M + (total_out_tok / 1_000_000.0) * OUTPUT_COST_PER_M
    avg_tok = round((total_in_tok + total_out_tok) / n, 1) if n else 0.0
    avg_cost = (est_cost / n) if n else 0.0
    models_str = ", ".join(f"`{m}` ({c} cases)" for m, c in model_counts.items()) or "None"

    usage_lines = [
        "# Model Usage & Cost Report",
        "",
        f"- **Provider & Models Routed:** Google Gemini API — {models_str}",
        f"- **Requests Processed:** {n}",
        f"- **Total Model Calls (Planner + Cached Media VLM):** {total_calls}",
        f"- **Total Input Tokens:** {total_in_tok:,}",
        f"- **Total Output Tokens:** {total_out_tok:,}",
        f"- **Total Tokens:** {total_in_tok + total_out_tok:,}",
        f"- **Average Tokens per Request:** {avg_tok:,.1f}",
        f"- **Total Wall-Clock Inference Time:** {total_latency:.1f}s (avg {total_latency / n if n else 0:.2f}s/request)",
        f"- **Estimated Total Cost (USD):** ${est_cost:.4f} (avg ${avg_cost:.6f}/request)",
    ]
    (EVAL_DIR / "usage_report.md").write_text("\n".join(usage_lines) + "\n", encoding="utf-8")
    print(f"Evaluation complete: {pass_count}/{n} PASS | Total tokens: {total_in_tok + total_out_tok:,}")

if __name__ == "__main__":
    main()
