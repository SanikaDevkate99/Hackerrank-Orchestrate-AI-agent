# Marketing Campaign Budget Allocation Agent

## Architecture Overview
1. **Point-in-Time Retrieval (`code/retrieval.py`):** Queries all 8 SQLite databases and campaign briefs strictly up to each request's `as_of` cutoff date, detects unsettled/pending observation windows, computes effective spend caps across `case_scopes` and `ad_limits`, and calculates primary/secondary metrics deterministically.
2. **Cached Multimodal Creative Inspector (`code/media_inspector.py`):** Uses Gemini Vision/Video to inspect `.jpg` and `.mp4` ad creatives (extracting visual elements, text overlays, CTAs, and video scene timestamps) with persistent JSON caching (`code/media_cache.json`).
3. **Routed Decision & Guardrail Agent (`code/agent.py`):** Combines bounded retries, a circuit breaker, and fallback model routing (`gemini-3.5-flash-lite` -> `gemini-2.5-flash-lite`) with deterministic post-processing guardrails that enforce scope eligibility, spend caps, exact budget reconciliation (`allocated + unallocated == budget_usd`), and grounded `source_id` citations.
4. **Offline Evaluator (`code/evaluation/main.py`):** Audits all 500 scored traces across Evidence, Reasoning, and Decision rules, generating `code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`.

## Setup & Run Instructions
```bash
pip install -r code/requirements.txt
export GEMINI_API_KEY="your_api_key_here"
python code/main.py --mode scored --sleep 0.5
python code/evaluation/main.py
```
