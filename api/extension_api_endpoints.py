"""
Extension-specific API Endpoints
Add these to main_fixed.py
"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import Dict, List, Optional
from datetime import datetime
from api.database import get_db
from api.unified_system import UnifiedSystemCore

router = APIRouter()

# Global state for unified core (same pattern as main_fixed.py)
_unified_core = None

def get_unified_core(db: Session):
    """Get or create unified core instance"""
    global _unified_core
    if _unified_core is None:
        import google.generativeai as genai
        from api.config import settings
        
        genai.configure(api_key=settings.gemini_api_key)
        gemini_model = genai.GenerativeModel('gemini-2.5-flash')
        
        _unified_core = UnifiedSystemCore(db, gemini_model)
    return _unified_core

router = APIRouter()

# ============================================================================
# FEEDBACK & LEARNING
# ============================================================================

@router.post("/api/feedback/record")
async def record_feedback(
    data: Dict,
    db: Session = Depends(get_db)
):
    """
    Record user feedback from extension actions
    (star, archive, important, spam, etc.)
    """
    try:
        core = get_unified_core(db)
        
        email_id = data.get('email_id')
        email_data = data.get('email')
        action = data.get('action')
        labels = data.get('labels', [])
        
        # Record feedback
        await core.record_feedback(email_id, action, labels)
        
        return {
            "status": "success",
            "message": f"Recorded {action} for email {email_id}"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/feedback/apply-label")
async def apply_label(
    data: Dict,
    db: Session = Depends(get_db)
):
    """Apply label to email and record feedback"""
    try:
        core = get_unified_core(db)
        
        email_id = data.get('email_id')
        label = data.get('label')
        
        # Record as feedback
        await core.record_feedback(email_id, 'label', [label])
        
        return {
            "status": "success",
            "label": label
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# EMAIL SUMMARIZATION
# ============================================================================

# @router.post("/api/email/{email_id}/summarize")
# async def summarize_email(
#     email_id: str,
#     db: Session = Depends(get_db)
# ):
#     """Generate email summary"""
#     try:
#         core = get_unified_core(db)
#         context = core.get_email(email_id)
        
#         if not context:
#             raise HTTPException(status_code=404, detail="Email not found")
        
#         # Use enhanced features
#         from api.enhanced_features import EmailSummarizer
#         from api.config import settings
#         import google.generativeai as genai
        
#         genai.configure(api_key=settings.gemini_api_key)
#         model = genai.GenerativeModel('gemini-2.5-flash')
        
#         summarizer = EmailSummarizer(model)
        
#         email_dict = {
#             'subject': context.subject,
#             'body': context.body,
#             'sender': context.sender
#         }
        
#         summary = await summarizer.summarize_email(email_dict)
        
#         return {
#             "one_liner": summary.one_liner,
#             "key_points": summary.key_points,
#             "action_items": summary.action_items,
#             "mentioned_people": summary.mentioned_people,
#             "sentiment": summary.sentiment,
#             "urgency_level": summary.urgency_level,
#             "estimated_read_time": summary.estimated_read_time
#         }
        
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))


# # ============================================================================
# # REPLY SUGGESTIONS
# # ============================================================================

# @router.post("/api/email/{email_id}/suggest-replies")
# async def suggest_replies(
#     email_id: str,
#     num_suggestions: int = 3,
#     db: Session = Depends(get_db)
# ):
#     """Generate smart reply suggestions"""
#     try:
#         core = get_unified_core(db)
#         context = core.get_email(email_id)
        
#         if not context:
#             raise HTTPException(status_code=404, detail="Email not found")
        
#         from api.enhanced_features import SmartReplySuggester
#         from api.config import settings
#         import google.generativeai as genai
        
#         genai.configure(api_key=settings.gemini_api_key)
#         model = genai.GenerativeModel('gemini-2.5-flash')
        
#         suggester = SmartReplySuggester(model)
        
#         email_dict = {
#             'subject': context.subject,
#             'body': context.body,
#             'sender': context.sender
#         }
        
#         suggestions = await suggester.suggest_replies(email_dict, num_suggestions)
        
#         return {
#             "suggestions": suggestions,
#             "count": len(suggestions)
#         }
        
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# SMART SUGGESTIONS
# ============================================================================

@router.get("/api/suggestions/smart")
async def get_smart_suggestions(db: Session = Depends(get_db)):
    """Get smart suggestions based on user behavior"""
    try:
        core = get_unified_core(db)
        
        suggestions = []
        
        # Check for unread high priority
        high_priority_unread = [
            e for e in core.get_all_emails()
            if e.priority_score > 0.7 and 'UNREAD' in e.labels
        ]
        
        if len(high_priority_unread) > 0:
            suggestions.append({
                "type": "action",
                "priority": "high",
                "title": "High Priority Unread",
                "message": f"You have {len(high_priority_unread)} unread high-priority emails",
                "action": "view_high_priority",
                "count": len(high_priority_unread)
            })
        
        # Check for today's deadlines
        today_deadlines = [
            e for e in core.get_all_emails()
            if e.has_deadline and any(d.get('is_today') for d in e.deadlines)
        ]
        
        if len(today_deadlines) > 0:
            suggestions.append({
                "type": "deadline",
                "priority": "urgent",
                "title": "Deadlines Today",
                "message": f"{len(today_deadlines)} deadline{'s' if len(today_deadlines) > 1 else ''} due today",
                "action": "view_deadlines",
                "count": len(today_deadlines)
            })
        
        # Check for potential spam
        potential_spam = [
            e for e in core.get_all_emails()
            if e.is_spam and e.spam_confidence > 0.8 and not e.feedback_given
        ]
        
        if len(potential_spam) > 0:
            suggestions.append({
                "type": "cleanup",
                "priority": "medium",
                "title": "Potential Spam",
                "message": f"{len(potential_spam)} emails might be spam",
                "action": "review_spam",
                "count": len(potential_spam)
            })
        
        # Check for emails needing response
        needs_response = [
            e for e in core.get_all_emails()
            if 'please reply' in e.body.lower() or 'let me know' in e.body.lower()
        ]
        
        if len(needs_response) > 5:
            suggestions.append({
                "type": "action",
                "priority": "medium",
                "title": "Pending Responses",
                "message": f"{len(needs_response)} emails waiting for your response",
                "action": "draft_responses",
                "count": len(needs_response)
            })
        
        return {
            "suggestions": suggestions,
            "count": len(suggestions)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# SYNC
# ============================================================================

@router.post("/api/sync/start")
async def start_sync(db: Session = Depends(get_db)):
    """Start email sync process"""
    try:
        # This would trigger a background sync
        # For now, just return current stats
        core = get_unified_core(db)
        stats = core.get_system_stats()
        
        return {
            "status": "completed",
            "stats": stats,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# ANALYTICS
# ============================================================================

@router.post("/api/analytics/track")
async def track_event(data: Dict):
    """Track extension usage events"""
    try:
        # Store analytics event
        # In production, send to analytics service
        
        event = data.get('event')
        event_data = data.get('data', {})
        timestamp = data.get('timestamp')
        
        print(f"[Analytics] Event: {event} - Data: {event_data}")
        
        return {
            "status": "tracked",
            "event": event
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# BULK OPERATIONS
# ============================================================================

@router.post("/api/bulk/mark-read")
async def bulk_mark_read(
    email_ids: List[str],
    db: Session = Depends(get_db)
):
    """Mark multiple emails as read"""
    try:
        core = get_unified_core(db)
        
        marked = 0
        for email_id in email_ids:
            await core.record_feedback(email_id, 'mark_read')
            marked += 1
        
        return {
            "status": "success",
            "marked": marked
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/bulk/archive")
async def bulk_archive(
    email_ids: List[str],
    db: Session = Depends(get_db)
):
    """Archive multiple emails"""
    try:
        core = get_unified_core(db)
        
        archived = 0
        for email_id in email_ids:
            await core.record_feedback(email_id, 'archive')
            archived += 1
        
        return {
            "status": "success",
            "archived": archived
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/bulk/apply-label")
async def bulk_apply_label(
    data: Dict,
    db: Session = Depends(get_db)
):
    """Apply label to multiple emails"""
    try:
        core = get_unified_core(db)
        
        email_ids = data.get('email_ids', [])
        label = data.get('label')
        
        labeled = 0
        for email_id in email_ids:
            await core.record_feedback(email_id, 'label', [label])
            labeled += 1
        
        return {
            "status": "success",
            "labeled": labeled,
            "label": label
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# EXPORT DATA
# ============================================================================

@router.get("/api/export/deadlines")
async def export_deadlines(db: Session = Depends(get_db)):
    """Export all deadlines as CSV"""
    try:
        from fastapi.responses import StreamingResponse
        import io
        import csv
        
        core = get_unified_core(db)
        
        # Collect all deadlines
        all_deadlines = []
        for email_ctx in core.get_all_emails():
            if email_ctx.has_deadline:
                for deadline in email_ctx.deadlines:
                    all_deadlines.append({
                        'description': deadline['description'],
                        'date': deadline['date'],
                        'time_until': deadline['time_until'],
                        'email_subject': email_ctx.subject,
                        'email_sender': email_ctx.sender
                    })
        
        # Create CSV
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=['description', 'date', 'time_until', 'email_subject', 'email_sender'])
        writer.writeheader()
        writer.writerows(all_deadlines)
        
        output.seek(0)
        
        return StreamingResponse(
            io.BytesIO(output.getvalue().encode()),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=deadlines.csv"}
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Add router to main app
# ============================================================================
# In main_fixed.py, add:
# from api.extension_api_endpoints import router as extension_router
# app.include_router(extension_router)