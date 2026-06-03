import time
import logging
from typing import Optional, Dict, Any
from .gemini_client import generate_content
from .config import settings

logger = logging.getLogger(__name__)

# Simple in-memory TTL cache. For production replace with Redis or DB-backed cache.
_cache: Dict[str, Dict[str, Any]] = {}
# TTL in seconds (default 24 hours)
SUMMARY_TTL = int(getattr(settings, "SUMMARY_TTL_SECONDS", 60 * 60 * 24))

def _cache_get(email_id: str) -> Optional[Dict[str, Any]]:
    entry = _cache.get(email_id)
    if not entry:
        return None
    if time.time() - entry.get("ts", 0) > entry.get("ttl", SUMMARY_TTL):
        del _cache[email_id]
        return None
    return entry

def _cache_set(email_id: str, summary: str, source: str = "gemini", ttl: int = SUMMARY_TTL):
    _cache[email_id] = {"summary": summary, "source": source, "ts": time.time(), "ttl": ttl}

def fallback_summary(text: str) -> str:
    """Local lightweight fallback summary: 2 sentences or 200 chars."""
    if not text:
        return ""
    cleaned = " ".join(text.split())
    sentences = cleaned.match if hasattr(cleaned, "match") else None
    # naive sentence split
    import re
    sents = re.findall(r'[^.!?]+[.!?]?', cleaned)
    if sents and len(sents) >= 2:
        return (sents[0].strip() + " " + sents[1].strip()).strip()
    if sents and len(sents) == 1:
        return sents[0].strip()[:500]
    return cleaned[:200].strip() + ("..." if len(cleaned) > 200 else "")

async def generate_short_summary_for_email(db, email_ctx, email_id: str) -> Dict[str, Any]:
    """
    Main service that returns a summary for an email context object.
    email_ctx is expected to have attributes: subject, sender, body
    Returns:
      {"summary": "...", "source": "gemini|fallback|cache", "retry_after": secs_or_none}
    """
    # Check cache first
    cached = _cache_get(email_id)
    if cached:
        logger.debug("Summary cache hit for %s", email_id)
        return {"summary": cached["summary"], "source": cached["source"], "cached": True}

    # Compose prompt (short summary 2-3 lines)
    subj = getattr(email_ctx, "subject", "") or ""
    sender = getattr(email_ctx, "sender", "") or ""
    body = getattr(email_ctx, "body", "") or ""

    prompt = f"Summarize in 2-3 lines in simple language. SUBJECT: {subj}\nSENDER: {sender}\nBODY: {body}"

    # Call Gemini (synchronous wrapper)
    result = generate_content(prompt, model_name="gemini-2.5-flash")

    if result["success"]:
        text = result["text"].strip()
        # store in cache
        _cache_set(email_id, text, source="gemini")
        return {"summary": text, "source": "gemini", "cached": False}
    else:
        # Gemini failed. Check retry_after
        retry_after = result.get("retry_after")
        raw_err = result.get("raw", "")
        logger.warning("Gemini failed for %s (retry_after=%s) raw: %s", email_id, retry_after, raw_err[:400])

        # Provide fallback summary
        fallback = fallback_summary(body or (subj or ""))
        if fallback:
            # Cache fallback but mark source
            _cache_set(email_id, fallback, source="fallback")
            return {"summary": fallback, "source": "fallback", "retry_after": retry_after}
        else:
            return {"summary": "", "source": "error", "error": "No content to summarize", "retry_after": retry_after}