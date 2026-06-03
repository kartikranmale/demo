from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import Dict
from .database import get_db
from . import summary_service

router = APIRouter()

# The unified core may be created by main_fixed and held in main_fixed.state.core.
# We attempt to reuse it; if not available we create a new UnifiedSystemCore lazily.
def _get_unified_core(db: Session):
    # lazy import to avoid circular imports
    try:
        from . import main_fixed
        core = getattr(main_fixed.state, "core", None)
        if core:
            return core
    except Exception:
        # ignore import errors, fall back to building a new core
        pass

    # Build a new core - keep imports local to avoid cycles
    from .unified_system import UnifiedSystemCore
    import google.generativeai as genai
    from .config import settings
    genai.configure(api_key=settings.gemini_api_key)
    gemini_model = genai.GenerativeModel('gemini-2.5-flash')
    return UnifiedSystemCore(db, gemini_model)

@router.post("/api/email/{email_id}/short-summary")
async def short_summary(email_id: str, db: Session = Depends(get_db)):
    core = _get_unified_core(db)
    # core.get_email should return the context object used throughout app
    ctx = core.get_email(email_id)
    if not ctx:
        raise HTTPException(status_code=404, detail="Email not found")

    # Delegate to service which handles caching/fallback
    res = await summary_service.generate_short_summary_for_email(db, ctx, email_id)
    # Standardize response form
    if res.get("summary") is not None:
        return {"summary": res.get("summary"), "source": res.get("source"), "retry_after": res.get("retry_after")}
    else:
        # If error
        raise HTTPException(status_code=500, detail=res.get("error", "Unknown error"))