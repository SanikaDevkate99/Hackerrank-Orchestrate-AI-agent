"""
Core decision agent with:
1. Task & Fallback Model Routing (`gemini-3.5-flash-lite` -> `gemini-3.5-flash`)
2. Bounded Retry Limits + Circuit Breaker to prevent infinite API loops
3. Deterministic Budget, Eligibility, Spend-Cap, and Citation Guardrails
4. Human-in-the-Loop Holdbacks (`unallocated_budget_usd`) for pending/risky variants
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from google import genai
from google.genai import types

from media_inspector import inspect_media_file
from retrieval import retrieve_case_evidence

REPO_ROOT = Path(__file__).resolve().parent.parent
TRACES_DIR = Path(__file__).resolve().parent / "traces"

# Ordered model routing chain (primary fast model -> fallback model)
MODEL_CHAIN = ["gemini-3.5-flash-lite", "gemini-3.5-flash"]
MAX_ATTEMPTS_PER_MODEL = 3
CIRCUIT_BREAKER_THRESHOLD = 3

# Simple in-memory circuit breaker state across batch runs
_CIRCUIT_FAILURES: Dict[str, int] = {m: 0 for m in MODEL_CHAIN}

load_dotenv(REPO_ROOT / ".env")

SYSTEM_PROMPT = """You are a senior media-buying and experimentation analyst at a performance marketing agency.
Given a client's budget request and strictly point-in-time (`<= as_of`) verified evidence, output a JSON plan.

CRITICAL RULES:
1. ELIGIBILITY & CAPS: Only allocate budget to `(ad_variant_id, scope_id)` pairs listed in `allowed_allocation_pairs`. Never exceed `effective_max_spend_usd` for any pair, and never exceed total `budget_usd`. Note: a single scope may also have `scope_max_spend_usd` across all ads in that scope.
2. GUARDRAIL PROTECTION: Respect `secondary_metric` (`secondary_operator` `secondary_limit_pct`).
   - Fund variants in `client_decision_metrics` whose `primary.status` is `confirmed` AND `secondary.status` is `confirmed` AND `secondary.meets_limit == true`, up to their `effective_max_spend_usd` and remaining `budget_usd` (prioritizing best primary objective).
   - Do NOT fund a variant whose confirmed secondary metric violates the limit (`meets_limit == false`).
   - Do NOT fund a variant whose required secondary or primary metric is `pending` or `unavailable` unless a completed A/B test in `ab_tests` directly proves it meets the limit.
3. UNALLOCATED BUDGET (HUMAN-IN-THE-LOOP HOLDBACK): Leave unsupported or cap-constrained budget unallocated (`unallocated_budget_usd = budget_usd - sum(allocations)`). Never force-spend on unproven or violating variants.
4. CREATIVE RECOMMENDATIONS: Only include `creative_recommendations_json` when evidence (ad copy, CTA, visual/video inspection, or `video_segment_metrics`) reveals a specific, actionable improvement. Cite exact timestamps (e.g., `00:03-00:04`), copy lines, or visual details in `reference`, and include `reason` and `source_id` (`video-segment_*` or `ad_*`). Otherwise return `[]`.
5. COMPARISONS (`comparisons_json`):
   - For completed A/B tests (`ab_tests` reported by `as_of`), emit `status: "analyzed"`, real `comparison_id`, `arms` (list of strings), `varied` (list of strings), `held_fixed` (list of strings), and `finding` summarizing both arms' primary/secondary results and limits.
   - When evidence is inconclusive or a creative/placement test is needed next, emit `status: "proposed"`, `comparison_id: null`, `arms`, `varied`, `held_fixed`, and a clear `decision_rule`. If the question specifies test prices, also include `estimated_cost_usd`, `available_for_test_usd` (budget left after rollout allocations), and `fits_budget` (boolean), plus `fits_deadline` ONLY if a test result deadline is given.
   - If neither applies, return `[]`.
6. CITATIONS (`evidence_refs_json`): Every object must have `source_id` (chosen ONLY from `valid_source_ids`) and `detail` explaining what that record supports.
7. RATIONALE (`rationale`): Concise, plain-text explanation covering the objective, secondary limit, why winners were funded, why any budget was left unallocated, and what would change the plan.

Return ONLY a valid JSON object with keys:
- `allocations_json`: list of `{"ad_variant_id": str, "scope": {"scope_id": str}, "allocation_usd": number}`
- `creative_recommendations_json`: list of objects
- `comparisons_json`: list of objects
- `evidence_refs_json`: list of `{"source_id": str, "detail": str}`
- `rationale`: string
"""

def _extract_json(text: str) -> Dict[str, Any]:
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)

def _should_inspect_media(evidence: Dict[str, Any]) -> bool:
    q = (evidence["request"].get("question") or "").lower()
    if evidence.get("video_segments"):
        return True
    creative_keywords = ("creative", "video", "image", "copy", "cta", "visual", "hook", "open", "edit", "test")
    if any(k in q for k in creative_keywords):
        return True
    return len(evidence.get("ads", [])) <= 4

def _apply_guardrails(
    raw_plan: Dict[str, Any],
    evidence: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[str]]:
    """Enforce eligibility, scope/ad caps, exact budget reconciliation, and valid source_ids."""
    notes: List[str] = []
    budget = round(float(evidence["request"]["budget_usd"]), 2)
    allowed_map: Dict[Tuple[str, str], Optional[float]] = {
        (p["ad_variant_id"], p["scope_id"]): p["effective_max_spend_usd"]
        for p in evidence["allowed_allocation_pairs"]
    }
    scope_cap_map: Dict[str, Optional[float]] = {
        s["scope_id"]: (float(s["max_spend_usd"]) if s.get("max_spend_usd") is not None else None)
        for s in evidence["scopes"]["eligible_scopes"]
    }
    metrics_map: Dict[Tuple[str, str], Dict[str, Any]] = {
        (m["ad_variant_id"], m["scope"]["scope_id"]): m
        for m in evidence["decision_metrics"]
    }

    clean_allocs: List[Dict[str, Any]] = []
    remaining_budget = budget
    spent_by_scope: Dict[str, float] = {}
    seen_pairs = set()

    for item in raw_plan.get("allocations_json") or []:
        if not isinstance(item, dict):
            continue
        ad_id = str(item.get("ad_variant_id") or "").strip()
        scope_obj = item.get("scope") if isinstance(item.get("scope"), dict) else {}
        scope_id = str(scope_obj.get("scope_id") or "").strip()
        try:
            amt = round(float(item.get("allocation_usd", 0)), 2)
        except (TypeError, ValueError):
            amt = 0.0

        if amt <= 0 or (ad_id, scope_id) in seen_pairs:
            continue
        if (ad_id, scope_id) not in allowed_map:
            notes.append(f"Rejected ineligible pair ({ad_id}, {scope_id})")
            continue

        metric_row = metrics_map.get((ad_id, scope_id))
        if metric_row and metric_row.get("secondary", {}).get("meets_limit") is False:
            notes.append(f"Rejected secondary-limit violation ({ad_id}, {scope_id})")
            continue

        pair_cap = allowed_map[(ad_id, scope_id)]
        if pair_cap is not None and amt > pair_cap:
            notes.append(f"Clipped ({ad_id}, {scope_id}) from {amt} to pair cap {pair_cap}")
            amt = round(float(pair_cap), 2)

        s_cap = scope_cap_map.get(scope_id)
        if s_cap is not None:
            rem_scope = round(s_cap - spent_by_scope.get(scope_id, 0.0), 2)
            if amt > rem_scope:
                notes.append(f"Clipped ({ad_id}, {scope_id}) from {amt} to remaining scope cap {rem_scope}")
                amt = max(0.0, rem_scope)

        if amt > remaining_budget:
            notes.append(f"Clipped ({ad_id}, {scope_id}) from {amt} to remaining budget {remaining_budget}")
            amt = round(remaining_budget, 2)
        if amt <= 0:
            continue

        seen_pairs.add((ad_id, scope_id))
        spent_by_scope[scope_id] = round(spent_by_scope.get(scope_id, 0.0) + amt, 2)
        remaining_budget = round(remaining_budget - amt, 2)
        clean_allocs.append(
            {
                "ad_variant_id": ad_id,
                "scope": {"scope_id": scope_id},
                "allocation_usd": int(amt) if amt.is_integer() else amt,
            }
        )

    unallocated = round(budget - sum(float(a["allocation_usd"]) for a in clean_allocs), 2)
    if unallocated < 0:
        unallocated = 0.0
    unallocated_val: Any = int(unallocated) if unallocated.is_integer() else unallocated

    clean_decision_metrics = [
        {k: v for k, v in m.items() if not k.startswith("_")}
        for m in evidence["decision_metrics"]
    ]

    valid_ids = set(evidence["valid_source_ids"])
    clean_refs: List[Dict[str, str]] = []
    for ref in raw_plan.get("evidence_refs_json") or []:
        if not isinstance(ref, dict):
            continue
        sid = str(ref.get("source_id") or "").strip()
        detail = str(ref.get("detail") or "").strip()
        if sid in valid_ids and detail:
            clean_refs.append({"source_id": sid, "detail": detail})
        elif sid:
            notes.append(f"Dropped ungrounded source_id: {sid}")

    clean_creatives = raw_plan.get("creative_recommendations_json")
    if not isinstance(clean_creatives, list):
        clean_creatives = []

    clean_comparisons = raw_plan.get("comparisons_json")
    if not isinstance(clean_comparisons, list):
        clean_comparisons = []

    rationale = str(raw_plan.get("rationale") or "").strip()
    if not rationale:
        rationale = "Allocated budget only to eligible variants meeting the secondary limit; held remaining funds unallocated."

    row = {
        "case_id": evidence["request"]["case_id"],
        "allocations_json": json.dumps(clean_allocs, separators=(",", ":"), ensure_ascii=False),
        "unallocated_budget_usd": unallocated_val,
        "decision_metrics_json": json.dumps(clean_decision_metrics, separators=(",", ":"), ensure_ascii=False),
        "creative_recommendations_json": json.dumps(clean_creatives, separators=(",", ":"), ensure_ascii=False),
        "comparisons_json": json.dumps(clean_comparisons, separators=(",", ":"), ensure_ascii=False),
        "evidence_refs_json": json.dumps(clean_refs, separators=(",", ":"), ensure_ascii=False),
        "rationale": " ".join(rationale.split()),
    }
    return row, notes

def _call_with_model_routing(
    client: genai.Client,
    user_prompt: str,
) -> Tuple[Dict[str, Any], str, int, int, int, Optional[str]]:
    """
    Bounded retry + circuit breaker + fallback model routing across `MODEL_CHAIN`.
    Returns `(parsed_json, model_used, calls, in_tokens, out_tokens, last_error)`.
    """
    total_calls = 0
    in_tok = 0
    out_tok = 0
    last_error: Optional[str] = None

    ordered_models = sorted(
        MODEL_CHAIN,
        key=lambda m: 1 if _CIRCUIT_FAILURES.get(m, 0) >= CIRCUIT_BREAKER_THRESHOLD else 0,
    )

    for model_name in ordered_models:
        for attempt in range(MAX_ATTEMPTS_PER_MODEL):
            try:
                total_calls += 1
                resp = client.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        response_mime_type="application/json",
                        temperature=0.1,
                    ),
                )
                usage = getattr(resp, "usage_metadata", None)
                in_tok += int(getattr(usage, "prompt_token_count", 0) or 0)
                out_tok += int(getattr(usage, "candidates_token_count", 0) or 0)
                parsed = _extract_json(resp.text or "{}")
                _CIRCUIT_FAILURES[model_name] = 0
                return parsed, model_name, total_calls, in_tok, out_tok, None
            except Exception as exc:
                last_error = f"[{model_name} attempt {attempt + 1}] {exc}"
                _CIRCUIT_FAILURES[model_name] = _CIRCUIT_FAILURES.get(model_name, 0) + 1
                if _CIRCUIT_FAILURES[model_name] >= CIRCUIT_BREAKER_THRESHOLD:
                    break
                time.sleep(min(15, 2 ** (attempt + 1)))

    return {}, ordered_models[-1], total_calls, in_tok, out_tok, last_error

def solve_request(request: Dict[str, Any], force_refresh: bool = False) -> Dict[str, Any]:
    """Run full retrieval + multimodal inspection + routed Gemini synthesis + guardrails."""
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    case_id = request["case_id"].strip()
    trace_path = TRACES_DIR / f"{case_id}.json"

    if trace_path.exists() and not force_refresh:
        cached = json.loads(trace_path.read_text(encoding="utf-8"))
        if "output_row" in cached:
            return cached

    t0 = time.time()
    evidence = retrieve_case_evidence(request)

    media_notes: Dict[str, str] = {}
    media_in_tok = 0
    media_out_tok = 0
    media_calls = 0

    if _should_inspect_media(evidence):
        for ad in evidence["ads"]:
            mpath = (ad.get("media_path") or "").strip()
            if mpath:
                summary, in_t, out_t = inspect_media_file(mpath, model_name=MODEL_CHAIN[0])
                if summary:
                    media_notes[ad["ad_id"]] = summary
                if in_t > 0 or out_t > 0:
                    media_calls += 1
                    media_in_tok += in_t
                    media_out_tok += out_t

    client_scope_ids = {s["scope_id"] for s in evidence["scopes"]["all_client_scopes"]}
    client_metrics = [
        m for m in evidence["decision_metrics"]
        if m["scope"]["scope_id"] in client_scope_ids
    ]
    peer_metrics = [
        m for m in evidence["decision_metrics"]
        if m["scope"]["scope_id"] not in client_scope_ids
    ]

    prompt_payload = {
        "request": evidence["request"],
        "campaign_brief": evidence["campaign_brief"],
        "eligible_scopes": evidence["scopes"]["eligible_scopes"],
        "ineligible_scopes": evidence["scopes"]["ineligible_scopes"],
        "allowed_allocation_pairs": evidence["allowed_allocation_pairs"],
        "ads": evidence["ads"],
        "media_inspection_notes": media_notes,
        "client_decision_metrics": client_metrics,
        "peer_benchmark_metrics": peer_metrics,
        "ab_tests": evidence["ab_tests"],
        "video_segments": evidence["video_segments"],
        "valid_source_ids": evidence["valid_source_ids"],
    }

    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    user_prompt = (
        "Analyze this marketing budget request and verified point-in-time evidence, "
        "then output the JSON decision plan.\n\n"
        + json.dumps(prompt_payload, ensure_ascii=False)
    )

    raw_plan, model_used, plan_calls, plan_in_tok, plan_out_tok, error_msg = _call_with_model_routing(
        client, user_prompt
    )
    output_row, guardrail_notes = _apply_guardrails(raw_plan, evidence)
    elapsed_sec = round(time.time() - t0, 3)

    trace_record = {
        "case_id": case_id,
        "campaign_id": request["campaign_id"],
        "as_of": request["as_of"],
        "model": model_used,
        "latency_sec": elapsed_sec,
        "usage": {
            "planner_calls": plan_calls,
            "planner_input_tokens": plan_in_tok,
            "planner_output_tokens": plan_out_tok,
            "media_calls": media_calls,
            "media_input_tokens": media_in_tok,
            "media_output_tokens": media_out_tok,
            "total_calls": plan_calls + media_calls,
            "total_input_tokens": plan_in_tok + media_in_tok,
            "total_output_tokens": plan_out_tok + media_out_tok,
        },
        "guardrail_notes": guardrail_notes,
        "error": error_msg,
        "valid_source_ids": evidence["valid_source_ids"],
        "allowed_allocation_pairs": evidence["allowed_allocation_pairs"],
        "output_row": output_row,
    }
    trace_path.write_text(json.dumps(trace_record, indent=2, ensure_ascii=False), encoding="utf-8")
    return trace_record

