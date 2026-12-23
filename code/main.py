"""
Main CLI entrypoint for running the marketing budget allocation agent.
Supports `--mode sample` (37 sample requests) and `--mode scored` (500 scored requests),
writing compact UTF-8 LF `output.csv` with incremental trace checkpointing.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict, List

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import solve_request

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

def run_batch(
    input_csv: Path,
    output_csv: Path,
    sleep_sec: float = 0.5,
    force_refresh: bool = False,
    limit: int = 0,
) -> None:
    with input_csv.open("r", encoding="utf-8", newline="") as f:
        requests: List[Dict[str, str]] = list(csv.DictReader(f))

    if limit > 0:
        requests = requests[:limit]

    total = len(requests)
    rows_out: List[Dict[str, object]] = []
    t_start = time.time()

    for idx, req in enumerate(requests, start=1):
        case_id = req["case_id"].strip()
        trace_file = CODE_DIR / "traces" / f"{case_id}.json"
        was_cached = trace_file.exists() and not force_refresh

        trace = solve_request(req, force_refresh=force_refresh)
        rows_out.append(trace["output_row"])

        elapsed = round(time.time() - t_start, 1)
        status = "CACHED" if was_cached else f"{trace['model']} ({trace['latency_sec']}s)"
        if idx % 10 == 0 or idx == 1 or idx == total:
            print(f"[{idx}/{total}] {case_id} -> {status} | unalloc={trace['output_row']['unallocated_budget_usd']} | elapsed={elapsed}s")

        if not was_cached and sleep_sec > 0 and idx < total:
            time.sleep(sleep_sec)

    with output_csv.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows_out:
            writer.writerow(row)

    print(f"\nCompleted {len(rows_out)} rows -> {output_csv}")

def main() -> None:
    parser = argparse.ArgumentParser(description="Run HackerRank Orchestrate Marketing Agent")
    parser.add_argument("--mode", choices=["sample", "scored"], default="scored")
    parser.add_argument("--sleep", type=float, default=0.6, help="Seconds to pause between fresh API calls")
    parser.add_argument("--force", action="store_true", help="Re-run even if cached trace exists")
    parser.add_argument("--limit", type=int, default=0, help="Optional max rows to process")
    args = parser.parse_args()

    if args.mode == "sample":
        in_path = DATASET_DIR / "sample_marketing_requests.csv"
        out_path = REPO_ROOT / "sample_predictions.csv"
    else:
        in_path = DATASET_DIR / "marketing_requests.csv"
        out_path = REPO_ROOT / "output.csv"

    run_batch(in_path, out_path, sleep_sec=args.sleep, force_refresh=args.force, limit=args.limit)

if __name__ == "__main__":
    main()
