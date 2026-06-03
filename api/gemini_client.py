import re
import logging
import google.generativeai as genai
from .config import settings

logger = logging.getLogger(__name__)

# Configure generative AI on import (safe to call repeatedly)
def _configure():
    try:
        genai.configure(api_key=settings.gemini_api_key)
    except Exception as e:
        logger.warning("Could not configure Gemini client: %s", e)

_configure()

def generate_content(prompt: str, model_name: str = "gemini-2.5-flash", **kwargs):
    """
    Calls Gemini to generate content.

    Returns:
      {
        "success": True, "text": "...", "model": model_name
      }
    or
      {
        "success": False, "error": "message", "raw": "<raw exception text>", "retry_after": seconds_or_none
      }
    """
    try:
        model = genai.GenerativeModel(model_name)
        res = model.generate_content(prompt, **kwargs)
        text = (res.text if hasattr(res, "text") else str(res)).strip()
        return {"success": True, "text": text, "model": model_name}
    except Exception as e:
        raw = str(e)
        logger.exception("Gemini call failed")
        # Try to extract retry seconds from the error message
        retry_after = None
        # common patterns: "Please retry in 16.237402594s" or "retry_delay { seconds: 16 }"
        m = re.search(r"retry(?:\s+in)?[:\s]*([\d.]+)s", raw, re.IGNORECASE)
        if m:
            try:
                retry_after = int(float(m.group(1)))
            except Exception:
                retry_after = None
        else:
            m2 = re.search(r"retry_delay.*?seconds[:\s]*([0-9]+)", raw, re.IGNORECASE)
            if m2:
                try:
                    retry_after = int(m2.group(1))
                except Exception:
                    retry_after = None

        return {"success": False, "error": "Gemini error", "raw": raw, "retry_after": retry_after}