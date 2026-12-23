"""
Multimodal creative inspector using Gemini 2.5 Flash with persistent JSON caching.
Analyzes `.jpg` images and `.mp4` videos under `dataset/media/` once and caches
structured visual/audio/CTA summaries so per-request inference stays fast and token-efficient.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Tuple

from dotenv import load_dotenv
from google import genai
from google.genai import types

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = REPO_ROOT / "dataset"
CACHE_PATH = Path(__file__).resolve().parent / "media_cache.json"

load_dotenv(REPO_ROOT / ".env")


def _load_cache() -> Dict[str, Any]:
    if CACHE_PATH.exists():
        try:
            return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_cache(cache: Dict[str, Any]) -> None:
    CACHE_PATH.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


def inspect_media_file(
    rel_media_path: str,
    model_name: str = "gemini-3.5-flash-lite",
) -> Tuple[str, int, int]:
    """
    Inspect a single image or video file relative to `dataset/`.
    Returns `(summary_text, prompt_tokens, output_tokens)`.
    """
    rel_clean = (rel_media_path or "").strip().lstrip("/")
    if not rel_clean:
        return "", 0, 0

    cache = _load_cache()
    if rel_clean in cache:
        return cache[rel_clean]["summary"], 0, 0

    full_path = DATASET_DIR / rel_clean
    if not full_path.exists():
        full_path = DATASET_DIR / "media" / rel_clean
    if not full_path.exists():
        return f"Media file missing: {rel_clean}", 0, 0

    ext = full_path.suffix.lower()
    mime = "video/mp4" if ext == ".mp4" else "image/jpeg"
    media_bytes = full_path.read_bytes()

    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    prompt = (
        "Inspect this ad creative concisely for a marketing budget review. "
        "Describe: (1) main visual subject, scene, and people/product shown; "
        "(2) exact on-screen text, headline, offer, or CTA overlays; "
        "(3) for video, timestamped sequence of scenes (e.g., 00:00-00:03, 00:03-00:06) "
        "and where the product/CTA appears; (4) any clarity, mismatch, or drop-off risk. "
        "Keep under 120 words, factual only."
    )

    for attempt in range(4):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=[
                    types.Part.from_bytes(data=media_bytes, mime_type=mime),
                    prompt,
                ],
                config=types.GenerateContentConfig(temperature=0.1, max_output_tokens=220),
            )
            summary = (resp.text or "").strip()
            usage = getattr(resp, "usage_metadata", None)
            in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
            cache[rel_clean] = {"summary": summary, "model": model_name}
            _save_cache(cache)
            return summary, in_tok, out_tok
        except Exception as exc:
            if attempt == 3:
                return f"Media inspection unavailable ({exc})", 0, 0
            time.sleep(2 ** (attempt + 1))
    return "", 0, 0
