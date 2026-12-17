"""Minimal Gemini REST client with retry/backoff for free-tier rate limits."""
import json
import re
import time

import requests

from .config import settings

URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class LLMError(RuntimeError):
    pass


def generate(prompt: str, system: str | None = None, json_mode: bool = False,
             temperature: float = 0.2, max_retries: int = 4) -> str:
    if not settings.gemini_api_key:
        raise LLMError("GEMINI_API_KEY is not set (see .env.example)")

    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature},
    }
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    if json_mode:
        body["generationConfig"]["responseMimeType"] = "application/json"

    for attempt in range(max_retries + 1):
        try:
            r = requests.post(URL.format(model=settings.gemini_model),
                              headers={"x-goog-api-key": settings.gemini_api_key},
                              json=body, timeout=120)
        except requests.RequestException as e:
            if attempt < max_retries:
                time.sleep(2 * 2 ** attempt)
                continue
            raise LLMError(f"Network error calling Gemini: {e}") from e
        if r.status_code in (429, 500, 503) and attempt < max_retries:
            wait = _retry_delay(r) or 4 * 2 ** attempt
            time.sleep(min(wait, 60))
            continue
        if r.status_code != 200:
            raise LLMError(f"Gemini {r.status_code}: {r.text[:300]}")
        parts = ((r.json().get("candidates") or [{}])[0].get("content") or {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))
    raise LLMError("Gemini rate limit: retries exhausted")


def generate_json(prompt: str, system: str | None = None, temperature: float = 0.2):
    text = generate(prompt, system=system, json_mode=True, temperature=temperature)
    text = re.sub(r"^```(?:json)?|```$", "", text.strip()).strip()
    return json.loads(text)


def _retry_delay(resp) -> float | None:
    try:
        for d in resp.json()["error"].get("details", []):
            if "retryDelay" in d:
                return float(str(d["retryDelay"]).rstrip("s"))
    except Exception:
        return None
    return None
