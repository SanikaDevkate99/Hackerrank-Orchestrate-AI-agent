"""
Point-in-time deterministic retrieval and metric calculation engine.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = REPO_ROOT / "dataset"


def _connect(db_name: str) -> sqlite3.Connection:
    conn = sqlite3.connect(DATASET_DIR / db_name)
    conn.row_factory = sqlite3.Row
    return conn


def _to_float(val: Any) -> Optional[float]:
    if val is None or str(val).strip() == "":
        return None
    return float(val)


def _eval_operator(value: Optional[float], operator: str, limit: Optional[float]) -> Optional[bool]:
    if value is None or limit is None:
        return None
    op = operator.strip()
    if op == "<=":
        return value <= limit
    if op == "<":
        return value < limit
    if op == ">=":
        return value >= limit
    if op == ">":
        return value > limit
    if op == "==":
        return value == limit
    return None


def get_campaign_brief(campaign_id: str) -> str:
    brief_path = DATASET_DIR / "campaign_briefs" / f"{campaign_id}.md"
    return brief_path.read_text(encoding="utf-8") if brief_path.exists() else ""


def get_case_scopes(case_id: str) -> Dict[str, List[Dict[str, Any]]]:
    with _connect("case_scopes.sqlite") as conn:
        client_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
                (case_id,),
            ).fetchall()
        ]
        peer_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM case_scopes WHERE case_id IS NULL ORDER BY scope_id"
            ).fetchall()
        ]
    return {
        "all_client_scopes": client_rows,
        "eligible_scopes": [r for r in client_rows if r.get("eligible") == 1],
        "ineligible_scopes": [r for r in client_rows if r.get("eligible") == 0],
        "peer_scopes": peer_rows,
    }


def get_ads_for_campaign(campaign_id: str) -> Dict[str, Dict[str, Any]]:
    with _connect("ads.sqlite") as conn:
        rows = conn.execute(
            "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
            (campaign_id,),
        ).fetchall()
    return {r["ad_id"]: dict(r) for r in rows}


def get_ad_limits(scope_ids: List[str], as_of: str) -> List[Dict[str, Any]]:
    if not scope_ids:
        return []
    placeholders = ",".join("?" for _ in scope_ids)
    query = f"""
        SELECT * FROM ad_limits
        WHERE scope_id IN ({placeholders})
          AND effective_on <= ? AND reported_on <= ?
        ORDER BY limit_id
    """
    with _connect("ad_limits.sqlite") as conn:
        rows = conn.execute(query, (*scope_ids, as_of, as_of)).fetchall()
    return [dict(r) for r in rows]


def get_deliveries(scope_ids: List[str], as_of: str) -> List[Dict[str, Any]]:
    if not scope_ids:
        return []
    placeholders = ",".join("?" for _ in scope_ids)
    query = f"""
        SELECT * FROM delivery_report
        WHERE scope_id IN ({placeholders}) AND delivery_date <= ?
        ORDER BY delivery_date, delivery_id
    """
    with _connect("delivery_report.sqlite") as conn:
        rows = conn.execute(query, (*scope_ids, as_of)).fetchall()
    return [dict(r) for r in rows]


def get_outcome_reports(delivery_ids: List[str], as_of: str) -> List[Dict[str, Any]]:
    if not delivery_ids:
        return []
    placeholders = ",".join("?" for _ in delivery_ids)
    query = f"""
        SELECT * FROM outcome_reports
        WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
        ORDER BY delivery_id, event, reported_on, report_id
    """
    with _connect("outcome_reports.sqlite") as conn:
        rows = [dict(r) for r in conn.execute(query, (*delivery_ids, as_of)).fetchall()]
    for r in rows:
        settles_on = r.get("settles_on")
        r["is_settled_by_cutoff"] = not (
            r.get("count") is None or (settles_on is not None and settles_on > as_of)
        )
    return rows


def get_secondary_reports(delivery_ids: List[str], as_of: str) -> List[Dict[str, Any]]:
    if not delivery_ids:
        return []
    placeholders = ",".join("?" for _ in delivery_ids)
    query = f"""
        SELECT * FROM secondary_reports
        WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
        ORDER BY delivery_id, metric, reported_on, report_id
    """
    with _connect("secondary_reports.sqlite") as conn:
        rows = [dict(r) for r in conn.execute(query, (*delivery_ids, as_of)).fetchall()]
    for r in rows:
        settles_on = r.get("settles_on")
        r["is_settled_by_cutoff"] = not (
            r.get("numerator") is None
            or r.get("denominator") is None
            or (settles_on is not None and settles_on > as_of)
        )
    return rows


def get_ab_tests(delivery_ids: List[str], as_of: str) -> List[Dict[str, Any]]:
    if not delivery_ids:
        return []
    placeholders = ",".join("?" for _ in delivery_ids)
    query = f"""
        SELECT * FROM ab_tests
        WHERE reported_on <= ?
          AND comparison_id IN (
              SELECT DISTINCT comparison_id FROM ab_tests
              WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
          )
        ORDER BY comparison_id, arm_id, delivery_id
    """
    with _connect("ab_tests.sqlite") as conn:
        rows = conn.execute(query, (as_of, *delivery_ids, as_of)).fetchall()
    return [dict(r) for r in rows]


def get_video_segments(delivery_ids: List[str], as_of: str) -> List[Dict[str, Any]]:
    if not delivery_ids:
        return []
    placeholders = ",".join("?" for _ in delivery_ids)
    query = f"""
        SELECT * FROM video_segment_metrics
        WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
        ORDER BY delivery_id, segment_start_ms
    """
    with _connect("video_segment_metrics.sqlite") as conn:
        rows = conn.execute(query, (*delivery_ids, as_of)).fetchall()
    return [dict(r) for r in rows]


def compute_effective_caps(
    eligible_scopes: List[Dict[str, Any]],
    ads: Dict[str, Dict[str, Any]],
    ad_limits: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    limits_by_pair: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for lim in ad_limits:
        limits_by_pair.setdefault((lim["ad_id"], lim["scope_id"]), []).append(lim)

    campaign_ads = [a for a in ads.values() if a.get("ad_source") == "campaign"]
    allowed_pairs: List[Dict[str, Any]] = []

    for scope in eligible_scopes:
        scope_id = scope["scope_id"]
        scope_cap = _to_float(scope.get("max_spend_usd"))
        for ad in campaign_ads:
            ad_id = ad["ad_id"]
            pair_limits = limits_by_pair.get((ad_id, scope_id), [])
            ad_cap: Optional[float] = None
            limit_refs: List[str] = []
            for lim in pair_limits:
                limit_refs.append(lim["limit_id"])
                val = _to_float(lim.get("max_spend_usd"))
                if val is not None:
                    ad_cap = val if ad_cap is None else min(ad_cap, val)

            caps = [c for c in (scope_cap, ad_cap) if c is not None]
            effective_cap = min(caps) if caps else None
            if effective_cap is not None and effective_cap <= 0:
                continue

            allowed_pairs.append(
                {
                    "ad_variant_id": ad_id,
                    "scope_id": scope_id,
                    "scope_max_spend_usd": scope_cap,
                    "ad_max_spend_usd": ad_cap,
                    "effective_max_spend_usd": effective_cap,
                    "limit_source_ids": limit_refs,
                }
            )
    return allowed_pairs


def build_decision_metrics(
    request: Dict[str, Any],
    deliveries: List[Dict[str, Any]],
    outcome_reports: List[Dict[str, Any]],
    secondary_reports: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    objective = request["objective"].strip()
    success_event = request["success_event"].strip()
    outcome_value = _to_float(request.get("outcome_value_usd"))
    incentive_cost = _to_float(request.get("incentive_cost_usd")) or 0.0
    sec_metric = request["secondary_metric"].strip()
    sec_op = request["secondary_operator"].strip()
    sec_limit = _to_float(request.get("secondary_limit_pct"))

    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for d in deliveries:
        grouped.setdefault((d["ad_id"], d["scope_id"]), []).append(d)

    outcomes_by_deliv: Dict[str, Dict[str, Any]] = {}
    for o in outcome_reports:
        if o["event"] == success_event:
            outcomes_by_deliv[o["delivery_id"]] = o

    sec_by_deliv: Dict[str, Dict[str, Any]] = {}
    for s in secondary_reports:
        if s["metric"] == sec_metric:
            sec_by_deliv[s["delivery_id"]] = s

    results: List[Dict[str, Any]] = []
    for (ad_id, scope_id), d_list in sorted(grouped.items()):
        total_spend = round(sum(float(d["spend_usd"]) for d in d_list), 2)
        deliv_ids = [d["delivery_id"] for d in d_list]

        matched_outcomes = [outcomes_by_deliv[did] for did in deliv_ids if did in outcomes_by_deliv]
        has_pending_out = any(not o["is_settled_by_cutoff"] for o in matched_outcomes)
        settled_out = [o for o in matched_outcomes if o["is_settled_by_cutoff"] and o["count"] is not None]

        if not matched_outcomes:
            primary_status = "unavailable"
            qual_outcomes: Optional[int] = None
        elif has_pending_out and not settled_out:
            primary_status = "pending"
            qual_outcomes = None
        else:
            primary_status = "partial_window" if has_pending_out else "confirmed"
            qual_outcomes = sum(int(o["count"]) for o in settled_out)

        if objective == "cost_per_outcome":
            primary_unit = "USD"
            primary_val: Optional[float] = (
                round(total_spend / qual_outcomes, 2)
                if qual_outcomes is not None and qual_outcomes > 0
                else None
            )
        elif objective == "max_confirmed_outcomes":
            primary_unit = "count"
            primary_val = qual_outcomes
        elif objective == "net_value":
            primary_unit = "USD"
            primary_val = (
                round(qual_outcomes * (outcome_value - incentive_cost) - total_spend, 2)
                if qual_outcomes is not None and outcome_value is not None
                else None
            )
        else:
            primary_unit = "USD"
            primary_val = None

        matched_sec = [sec_by_deliv[did] for did in deliv_ids if did in sec_by_deliv]
        has_pending_sec = any(not s["is_settled_by_cutoff"] for s in matched_sec)
        settled_sec = [
            s for s in matched_sec
            if s["is_settled_by_cutoff"] and s["numerator"] is not None and s["denominator"] is not None
        ]

        sec_num: Optional[int] = None
        sec_den: Optional[int] = None
        if not matched_sec:
            sec_status = "unavailable"
            sec_val: Optional[float] = None
        elif has_pending_sec and not settled_sec:
            sec_status = "pending"
            sec_val = None
        else:
            sec_num = sum(int(s["numerator"]) for s in settled_sec)
            sec_den = sum(int(s["denominator"]) for s in settled_sec)
            if sec_den == 0:
                sec_status = "unavailable"
                sec_val = None
            else:
                sec_status = "partial_window" if has_pending_sec else "confirmed"
                sec_val = round((sec_num / sec_den) * 100.0, 2)

        meets_limit = _eval_operator(sec_val, sec_op, sec_limit) if sec_status == "confirmed" else None
        secondary_obj: Dict[str, Any] = {
            "name": sec_metric,
            "unit": "percent",
            "value": sec_val,
            "status": sec_status,
            "limit": sec_limit,
            "operator": sec_op,
            "meets_limit": meets_limit,
        }
        if sec_num is not None and sec_den is not None:
            secondary_obj["numerator"] = sec_num
            secondary_obj["denominator"] = sec_den

        results.append(
            {
                "ad_variant_id": ad_id,
                "scope": {"scope_id": scope_id},
                "spend_usd": total_spend,
                "qualifying_outcomes": qual_outcomes,
                "primary": {
                    "name": objective,
                    "unit": primary_unit,
                    "value": primary_val,
                    "status": primary_status,
                },
                "secondary": secondary_obj,
                "_source_ids": {
                    "delivery_ids": deliv_ids,
                    "outcome_report_ids": [o["report_id"] for o in matched_outcomes],
                    "secondary_report_ids": [s["report_id"] for s in matched_sec],
                },
            }
        )
    return results


def retrieve_case_evidence(request: Dict[str, Any]) -> Dict[str, Any]:
    case_id = request["case_id"].strip()
    campaign_id = request["campaign_id"].strip()
    as_of = request["as_of"].strip()

    brief_text = get_campaign_brief(campaign_id)
    scopes_info = get_case_scopes(case_id)
    ads_map = get_ads_for_campaign(campaign_id)

    client_scope_ids = [s["scope_id"] for s in scopes_info["all_client_scopes"]]
    peer_scope_ids = [s["scope_id"] for s in scopes_info["peer_scopes"]]
    deliveries = get_deliveries(client_scope_ids + peer_scope_ids, as_of)

    campaign_ad_ids = set(ads_map.keys())
    client_set = set(client_scope_ids)
    deliveries = [
        d for d in deliveries
        if d["scope_id"] in client_set or d["ad_id"] in campaign_ad_ids
    ]

    delivery_ids = [d["delivery_id"] for d in deliveries]
    outcome_reports = get_outcome_reports(delivery_ids, as_of)
    secondary_reports = get_secondary_reports(delivery_ids, as_of)
    ab_tests = get_ab_tests(delivery_ids, as_of)
    video_segments = get_video_segments(delivery_ids, as_of)

    allowed_pairs = compute_effective_caps(scopes_info["eligible_scopes"], ads_map, get_ad_limits(client_scope_ids, as_of))
    decision_metrics = build_decision_metrics(request, deliveries, outcome_reports, secondary_reports)

    valid_source_ids = {case_id, campaign_id}
    valid_source_ids.update(s["scope_id"] for s in scopes_info["all_client_scopes"])
    valid_source_ids.update(s["scope_id"] for s in scopes_info["peer_scopes"])
    valid_source_ids.update(ads_map.keys())
    valid_source_ids.update(d["delivery_id"] for d in deliveries)
    valid_source_ids.update(o["report_id"] for o in outcome_reports)
    valid_source_ids.update(s["report_id"] for s in secondary_reports)
    valid_source_ids.update(t["comparison_id"] for t in ab_tests)
    valid_source_ids.update(v["segment_report_id"] for v in video_segments)

    return {
        "request": request,
        "campaign_brief": brief_text,
        "scopes": scopes_info,
        "ads": list(ads_map.values()),
        "allowed_allocation_pairs": allowed_pairs,
        "deliveries": deliveries,
        "outcome_reports": outcome_reports,
        "secondary_reports": secondary_reports,
        "decision_metrics": decision_metrics,
        "ab_tests": ab_tests,
        "video_segments": video_segments,
        "valid_source_ids": sorted(valid_source_ids),
    }
