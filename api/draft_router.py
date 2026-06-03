# api/draft_router.py
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import Dict, Any, List, Optional
from .database import get_db
from .config import settings
from .gemini_client import generate_content
from email.mime.text import MIMEText
import base64
from googleapiclient.discovery import build
from . import auth
import json
import html
import re
import logging

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_unified_core(db: Session):
    # Try to reuse main_fixed's core if present, else create a new one
    try:
        from . import main_fixed
        core = getattr(main_fixed.state, "core", None)
        if core:
            return core
    except Exception:
        pass

    # Fallback: create a new UnifiedSystemCore (local import)
    from .unified_system import UnifiedSystemCore
    import google.generativeai as genai
    genai.configure(api_key=settings.gemini_api_key)
    gemini_model = genai.GenerativeModel('gemini-2.5-flash')
    return UnifiedSystemCore(db, gemini_model)


# -------------------------
# Helpers: parse JSON in model output
# -------------------------
def _extract_codefence_content(text: str) -> Optional[str]:
    if not text:
        return None
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return None


def _find_first_json_substring(s: str) -> Optional[str]:
    if not s:
        return None
    for start_char in ('[', '{'):
        start_pos = s.find(start_char)
        if start_pos == -1:
            continue
        stack = []
        for i in range(start_pos, len(s)):
            ch = s[i]
            if ch in ('[', '{'):
                stack.append(ch)
            elif ch in (']', '}'):
                if not stack:
                    break
                stack.pop()
            if not stack:
                return s[start_pos:i+1]
    return None


def _to_html(text: str) -> str:
    if not text:
        return ""
    escaped = html.escape(text)
    paragraphs = [f"<p>{p.strip()}</p>" for p in re.split(r'\n{2,}', escaped) if p.strip()]
    return "\n".join(paragraphs)


def _sanitize_html(html_in: str) -> str:
    return re.sub(r"<\s*script[\s\S]*?>[\s\S]*?<\s*/\s*script\s*>", "", html_in, flags=re.IGNORECASE)


def _cleanup_subject(s: Optional[str]) -> str:
    s = (s or "").strip()
    if not s:
        return ""
    if len(s) > 200:
        s = s[:200].rsplit(' ', 1)[0] + "..."
    return s


def _cleanup_text(t: Optional[str]) -> str:
    t = (t or "").strip()
    t = re.sub(r"^```(?:json)?\s*([\s\S]*?)\s*```$", r"\1", t, flags=re.IGNORECASE)
    return t


def _normalize_draft_obj(raw: Dict[str, Any], subject_hint: str) -> Dict[str, str]:
    subject = raw.get("subject") or raw.get("title") or (f"Re: {subject_hint}" if subject_hint else "Re:")
    body_text = raw.get("body_text") or raw.get("body") or raw.get("text") or ""
    body_html = raw.get("body_html") or _to_html(body_text)
    return {
        "intent": raw.get("intent", "").lower() if raw.get("intent") else "",
        "subject": _cleanup_subject(subject),
        "body_text": _cleanup_text(body_text),
        "body_html": _sanitize_html(body_html)
    }


def _parse_drafts_from_text(text: str, subject_hint: str) -> List[Dict[str, str]]:
    text = (text or "").strip()
    code_content = _extract_codefence_content(text)
    candidate = code_content or text

    # Try direct JSON
    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, list):
            return [_normalize_draft_obj(p, subject_hint) for p in parsed[:2]]
        if isinstance(parsed, dict):
            return [_normalize_draft_obj(parsed, subject_hint)]
    except Exception:
        # try to find first JSON substring
        jstr = _find_first_json_substring(candidate)
        if jstr:
            try:
                parsed = json.loads(jstr)
                if isinstance(parsed, list):
                    return [_normalize_draft_obj(p, subject_hint) for p in parsed[:2]]
                if isinstance(parsed, dict):
                    return [_normalize_draft_obj(parsed, subject_hint)]
            except Exception:
                pass

    # Fallback: heuristics - split paragraphs into 2 variants
    parts = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]
    drafts = []
    if len(parts) >= 2:
        drafts.append({"intent": "accept", **_normalize_draft_obj({"body_text": parts[0]}, subject_hint)})
        drafts.append({"intent": "decline", **_normalize_draft_obj({"body_text": parts[1]}, subject_hint)})
    elif len(parts) == 1:
        p = parts[0]
        # build positive & polite decline variants heuristically
        positive = p
        decline = "Thanks for reaching out. Unfortunately I will not be able to participate at this time. " + (p if len(p) < 300 else p[:300] + "...")
        drafts.append({"intent": "accept", **_normalize_draft_obj({"body_text": positive}, subject_hint)})
        drafts.append({"intent": "decline", **_normalize_draft_obj({"body_text": decline}, subject_hint)})
    else:
        # empty fallback
        drafts = [
            {"intent": "accept", "subject": f"Re: {subject_hint}", "body_text": "Thanks — I accept.", "body_html": _to_html("Thanks — I accept.")},
            {"intent": "decline", "subject": f"Re: {subject_hint}", "body_text": "Thanks for the offer. Unfortunately I must decline at this time.", "body_html": _to_html("Thanks for the offer. Unfortunately I must decline at this time.")}
        ]
    # Ensure exactly two drafts (accept then decline)
    # If model returned labels, try to reorder so accept is first
    accept = None
    decline = None
    for d in drafts:
        if d.get("intent") == "accept" and not accept:
            accept = d
        elif d.get("intent") == "decline" and not decline:
            decline = d
    if not accept and drafts:
        accept = drafts[0]
    if not decline:
        decline = drafts[1] if len(drafts) > 1 else {"intent": "decline", "subject": f"Re: {subject_hint}", "body_text": "Thanks — I must decline.", "body_html": _to_html("Thanks — I must decline.")}
    ordered = [accept, decline]
    # Ensure subject fallback
    for d in ordered:
        if not d.get("subject"):
            d["subject"] = f"Re: {subject_hint}" if subject_hint else "Re:"
    return ordered


# -------------------------
# Endpoint: generate drafts (explicit accept / decline)
# -------------------------
@router.post("/api/email/{email_id}/draft-replies")
async def draft_replies(email_id: str, db: Session = Depends(get_db)):
    core = _get_unified_core(db)
    ctx = core.get_email(email_id)
    if not ctx:
        raise HTTPException(status_code=404, detail="Email not found")

    subj = ctx.subject or ""
    sender = ctx.sender or ""
    body = ctx.body or ""

    # Prompt instructing exact JSON array with intent accept/decline
    prompt = (
        "You are an assistant that writes two reply options: 1) a POSITIVE reply indicating acceptance/agreement, and "
        "2) a POLITELY WORDed DECLINE / refusal. The DECLINE must be firm but courteous and should not insult or be rude. "
        "Return exactly a JSON array (no extra text) with two objects in this order: accept, decline. "
        "Each object must include keys: intent (use 'accept' or 'decline'), subject, body_text (plain text), body_html (minimal HTML). "
        "Keep replies concise (2-5 short paragraphs). Do not include additional commentary outside the JSON.\n\n"
        f"EMAIL SUBJECT: {subj}\nEMAIL SENDER: {sender}\nEMAIL BODY: {body}\n\n"
        "Produce two different tones: 'accept' should acknowledge and accept/agree/confirm next steps; 'decline' should politely refuse and optionally propose alternatives.\n"
    )

    result = generate_content(prompt, model_name="gemini-2.5-flash")
    if result["success"]:
        text = result["text"].strip()
        drafts = _parse_drafts_from_text(text, subj)
        return {"drafts": drafts, "source": "gemini"}
    else:
        retry_after = result.get("retry_after")
        # Fallback simple accept/decline
        base = (body or subj or "Thank you for reaching out.").strip()
        accept_text = "Thank you for the message. I accept and will proceed as suggested."
        decline_text = "Thank you for the message. I appreciate the offer, but I must decline at this time. I hope we can revisit this later."
        drafts = [
            {"intent": "accept", "subject": f"Re: {subj}", "body_text": accept_text, "body_html": _to_html(accept_text)},
            {"intent": "decline", "subject": f"Re: {subj}", "body_text": decline_text, "body_html": _to_html(decline_text)},
        ]
        return {"drafts": drafts, "source": "fallback", "retry_after": retry_after}


# -------------------------
# Endpoint: save chosen draft to Gmail drafts
# -------------------------
@router.post("/api/email/{email_id}/save-draft")
async def save_draft(email_id: str, payload: Dict[str, Any], db: Session = Depends(get_db)):
    core = _get_unified_core(db)
    ctx = core.get_email(email_id)
    if not ctx:
        raise HTTPException(status_code=404, detail="Email not found")

    subject = payload.get("subject", f"Re: {ctx.subject or ''}")
    body_html = payload.get("body_html") or _to_html(payload.get("body_text", ""))
    to = payload.get("to")
    # If no 'to' provided, default to original sender address if present
    sender_email = None
    if ctx.sender:
        m = re.search(r"<([^>]+)>", ctx.sender)
        sender_email = m.group(1) if m else ctx.sender

    if not to:
        to = sender_email or ""

    try:
        creds = auth.get_user_credentials(db, "default.user@example.com")
        service = build("gmail", "v1", credentials=creds)

        message = MIMEText(body_html, "html")
        if to:
            message["to"] = to
        message["subject"] = subject

        raw = base64.urlsafe_b64encode(message.as_bytes()).decode()
        draft = service.users().drafts().create(userId="me", body={"message": {"raw": raw}}).execute()
        return {"status": "success", "draftId": draft.get("id")}
    except Exception as e:
        logger.exception("Failed to save draft to Gmail")
        raise HTTPException(status_code=500, detail=str(e))