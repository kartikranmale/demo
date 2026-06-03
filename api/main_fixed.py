"""
main_fixed.py - UNIFIED VERSION
All systems connected through UnifiedSystemCore
"""
import asyncio
import base64
import re
from datetime import datetime
from email.parser import BytesParser
from email import policy
from typing import Optional, List, Dict
import logging

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from googleapiclient.discovery import build
import google.generativeai as genai
from bs4 import BeautifulSoup

from api import models, auth
from api.database import SessionLocal, engine, get_db
from api.config import settings

# Import unified system
from api.unified_system import UnifiedSystemCore
from .extension_api_endpoints import router as extension_router
from .extension_api_endpoints import router as extension_router
from .summary_router import router as summary_router  # <--- new
from .draft_router import router as draft_router

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('synapmail.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Initialize database
models.Base.metadata.create_all(bind=engine)

app = FastAPI(title="SynapMail IQ v6.0 - Unified", version="6.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(extension_router)
app.include_router(summary_router)  # <--- include summary router
app.include_router(draft_router)

# Configure Gemini
genai.configure(api_key=settings.gemini_api_key)
gemini_model = genai.GenerativeModel('gemini-2.5-flash')

# UNIFIED SYSTEM STATE
class SystemState:
    def __init__(self):
        self.core: Optional[UnifiedSystemCore] = None
        self.last_updated: Optional[datetime] = None

state = SystemState()
active_connections: List[WebSocket] = []

def get_unified_core(db: Session) -> UnifiedSystemCore:
    """Get or create unified core"""
    if not state.core:
        logger.info("Initializing Unified System Core")
        state.core = UnifiedSystemCore(db, gemini_model)
    return state.core

# ============================================================================
# EMAIL FETCHING
# ============================================================================

def fetch_latest_emails(service, max_results=50) -> List[dict]:
    """Fetch emails from Gmail"""
    try:
        messages = service.users().messages().list(
            userId="me", labelIds=['INBOX'], maxResults=max_results
        ).execute().get('messages', [])
        
        emails = []
        for m in messages:
            try:
                msg = service.users().messages().get(
                    userId="me", id=m["id"], format='raw'
                ).execute()
                
                raw_b64 = msg['raw']
                raw_bytes = base64.urlsafe_b64decode(raw_b64.encode('utf-8'))
                parsed = BytesParser(policy=policy.default).parsebytes(raw_bytes)
                
                # Get body
                body_content = ""
                html_body = ""
                
                if parsed.is_multipart():
                    for part in parsed.walk():
                        ctype = part.get_content_type()
                        if ctype == 'text/plain':
                            body_content = part.get_content()
                        elif ctype == 'text/html':
                            html_body = part.get_content()
                else:
                    if parsed.get_content_type() == 'text/html':
                        html_body = parsed.get_content()
                    else:
                        body_content = parsed.get_content()
                
                # Clean HTML to plain text
                if html_body and not body_content:
                    soup = BeautifulSoup(html_body, 'html.parser')
                    for script in soup(["script", "style"]):
                        script.decompose()
                    body_content = soup.get_text()
                    body_content = ' '.join(body_content.split())
                
                emails.append({
                    "id": m["id"],
                    "subject": parsed.get("subject", "(No Subject)"),
                    "sender": parsed.get("from", "(Unknown Sender)"),
                    "date": parsed.get("date", ""),
                    "body": body_content or "",
                    "html_body": html_body or f"<pre>{body_content}</pre>",
                    "labels": msg.get('labelIds', []),
                })
            except Exception as e:
                logger.error(f"Error processing email {m['id']}: {e}")
        
        return emails
    except Exception as e:
        logger.error(f"Error fetching emails: {e}")
        return []

# ============================================================================
# WEBSOCKET - UNIFIED PROCESSING
# ============================================================================

@app.websocket("/ws/rank_emails")
async def websocket_rank_emails(websocket: WebSocket, db: Session = Depends(get_db)):
    await websocket.accept()
    active_connections.append(websocket)
    
    try:
        # Get unified core
        core = get_unified_core(db)
        
        await websocket.send_json({"status": "ðŸ” Authenticating..."})
        creds = auth.get_user_credentials(db, "default.user@example.com")
        service = build("gmail", "v1", credentials=creds)

        await websocket.send_json({"status": "ðŸ“§ Fetching emails..."})
        raw_emails = fetch_latest_emails(service, max_results=50)

        await websocket.send_json({"status": "ðŸ§  Processing with unified AI..."})
        
        processed_count = 0
        spam_count = 0
        
        for raw_email in raw_emails:
            # Process through unified system
            context = await core.process_email(raw_email)
            
            # Send update
            if context.is_spam and context.spam_confidence > 0.7:
                spam_count += 1
                await websocket.send_json({
                    "type": "spam_detected",
                    "payload": {
                        "subject": context.subject,
                        "sender": context.sender,
                        "confidence": context.spam_confidence
                    }
                })
            else:
                processed_count += 1
                await websocket.send_json({
                    "type": "email_processed",
                    "payload": {
                        "id": context.email_id,
                        "subject": context.subject,
                        "sender": context.sender,
                        "date": context.date,
                        "body": context.body[:200],
                        "html_body": context.html_body,
                        "final_score": context.priority_score,
                        "labels": context.labels,
                        "user_labels": context.applied_labels,
                        "suggested_labels": context.suggested_labels,
                        "deadlines": context.deadlines,
                        "starred": context.starred,
                        "should_star": context.should_star,
                        "learning_reasoning": context.learning_reasoning,
                        "agent_recommendation": context.agent_recommendation
                    },
                    "progress": processed_count,
                    "total": len(raw_emails)
                })

        state.last_updated = datetime.now()

        # Send completion with stats
        stats = core.get_system_stats()
        await websocket.send_json({
            "status": "âœ… Analysis complete!",
            "type": "complete",
            "summary": {
                "total_emails": processed_count,
                "spam_filtered": spam_count,
                "high_priority": stats['emails']['high_priority'],
                "with_deadlines": stats['emails']['with_deadlines'],
            }
        })

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}", exc_info=True)
        try:
            await websocket.send_json({"status": "error", "message": str(e)})
        except:
            pass
    finally:
        if websocket in active_connections:
            active_connections.remove(websocket)

# ============================================================================
# API ENDPOINTS - UNIFIED
# ============================================================================

@app.get("/api/emails")
async def get_all_emails(db: Session = Depends(get_db)):
    """Get all emails from unified system"""
    core = get_unified_core(db)
    emails = core.get_all_emails()
    
    return {
        "emails": [
            {
                "id": ctx.email_id,
                "subject": ctx.subject,
                "sender": ctx.sender,
                "date": ctx.date,
                "body": ctx.body[:200],
                "final_score": ctx.priority_score,
                "labels": ctx.applied_labels,
                "deadlines": ctx.deadlines,
                "starred": ctx.starred,
                "has_deadline": ctx.has_deadline
            }
            for ctx in emails
        ],
        "total": len(emails)
    }

@app.get("/api/email/{email_id}")
async def get_email_detail(email_id: str, db: Session = Depends(get_db)):
    """Get complete email context"""
    core = get_unified_core(db)
    context = core.get_email(email_id)
    
    if not context:
        raise HTTPException(status_code=404, detail="Email not found")
    
    return {
        "id": context.email_id,
        "subject": context.subject,
        "sender": context.sender,
        "date": context.date,
        "body": context.body,
        "html_body": context.html_body,
        "priority_score": context.priority_score,
        "labels": context.applied_labels,
        "suggested_labels": context.suggested_labels,
        "deadlines": context.deadlines,
        "starred": context.starred,
        "learning_reasoning": context.learning_reasoning,
        "agent_recommendation": context.agent_recommendation,
        "xai_explanation": context.xai_explanation,
        "sender_reputation": {
            "total_emails": context.sender_reputation.total_emails if context.sender_reputation else 0,
            "starred_count": context.sender_reputation.starred_count if context.sender_reputation else 0,
            "spam_count": context.sender_reputation.spam_count if context.sender_reputation else 0,
            "importance_score": context.sender_reputation.importance_score if context.sender_reputation else 0.5
        } if context.sender_reputation else None
    }

@app.post("/api/chat")
async def chat_with_ai(
    query: str, 
    session_id: str = "default", 
    current_email_id: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """
    Chat with AI - RAG has FULL access to all email data
    """
    try:
        core = get_unified_core(db)
        
        logger.info(f"Chat query: {query[:100]}")
        response = await core.query(query, session_id, current_email_id)
        
        return response
        
    except Exception as e:
        logger.error(f"Chat error: {e}", exc_info=True)
        return {
            "answer": f"Sorry, I encountered an error: {str(e)}",
            "intent": "error"
        }

@app.post("/api/agent/analyze")
async def agent_analyze(email_id: str, db: Session = Depends(get_db)):
    """Get agent analysis (already computed in unified system)"""
    core = get_unified_core(db)
    context = core.get_email(email_id)
    
    if not context:
        raise HTTPException(status_code=404, detail="Email not found")
    
    if not context.agent_recommendation:
        raise HTTPException(status_code=500, detail="Agent analysis not available")
    
    return context.agent_recommendation

@app.post("/api/xai/explain")
async def xai_explain(email_id: str, db: Session = Depends(get_db)):
    """Get XAI explanation (already computed in unified system)"""
    core = get_unified_core(db)
    context = core.get_email(email_id)
    
    if not context:
        raise HTTPException(status_code=404, detail="Email not found")
    
    if not context.xai_explanation:
        raise HTTPException(status_code=500, detail="XAI explanation not available")
    
    return {"explanation": context.xai_explanation}

@app.post("/api/feedback/mark-star")
async def mark_as_star(email_id: str, db: Session = Depends(get_db)):
    """Star email and record feedback"""
    core = get_unified_core(db)
    context = core.get_email(email_id)
    
    if not context:
        raise HTTPException(status_code=404, detail="Email not found")
    
    # Toggle star
    context.starred = not context.starred
    
    # Record feedback in unified system
    await core.record_feedback(email_id, 'star' if context.starred else 'unstar')
    
    return {
        "status": "success",
        "starred": context.starred,
        "message": f"{'Starred' if context.starred else 'Unstarred'}!"
    }

@app.post("/api/feedback/mark-spam")
async def mark_as_spam(email_id: str, db: Session = Depends(get_db)):
    """Mark as spam"""
    core = get_unified_core(db)
    
    await core.record_feedback(email_id, 'spam')
    
    # Remove from list
    if email_id in core.emails:
        del core.emails[email_id]
        core.email_list = [e for e in core.email_list if e.email_id != email_id]
    
    return {
        "status": "success",
        "message": "Marked as spam. System learning..."
    }

@app.post("/api/feedback/mark-important")
async def mark_as_important(email_id: str, important: bool, db: Session = Depends(get_db)):
    """Mark as important/not important"""
    core = get_unified_core(db)
    
    action = 'important' if important else 'not_important'
    await core.record_feedback(email_id, action)
    
    return {
        "status": "success",
        "message": f"Marked as {'important' if important else 'not important'}"
    }

@app.get("/api/search")
async def search_emails(
    sender: Optional[str] = None,
    min_priority: Optional[float] = None,
    has_deadline: Optional[bool] = None,
    labels: Optional[str] = None,
    starred: Optional[bool] = None,
    db: Session = Depends(get_db)
):
    """Search emails with filters - uses unified system"""
    core = get_unified_core(db)
    
    filters = {}
    if sender:
        filters['sender'] = sender
    if min_priority is not None:
        filters['min_priority'] = min_priority
    if has_deadline is not None:
        filters['has_deadline'] = has_deadline
    if labels:
        filters['labels'] = labels.split(',')
    if starred is not None:
        filters['starred'] = starred
    
    results = core.search_emails(filters)
    
    return {
        "results": [
            {
                "id": ctx.email_id,
                "subject": ctx.subject,
                "sender": ctx.sender,
                "priority_score": ctx.priority_score,
                "labels": ctx.applied_labels,
                "has_deadline": ctx.has_deadline,
                "starred": ctx.starred
            }
            for ctx in results
        ],
        "count": len(results)
    }

@app.get("/api/learning/stats")
async def get_learning_statistics(db: Session = Depends(get_db)):
    """Get unified system statistics"""
    core = get_unified_core(db)
    stats = core.get_system_stats()
    
    # Get detailed learning stats
    from api.dynamic_learning import SenderReputation, DynamicLabel
    
    # Top spam senders
    top_spam = db.query(SenderReputation).filter(
        SenderReputation.spam_score > 0.5
    ).order_by(SenderReputation.spam_score.desc()).limit(5).all()
    
    # Top starred senders
    top_starred = db.query(SenderReputation).filter(
        SenderReputation.star_likelihood > 0.5
    ).order_by(SenderReputation.star_likelihood.desc()).limit(5).all()
    
    # Most used labels
    labels = db.query(DynamicLabel).order_by(
        DynamicLabel.usage_count.desc()
    ).limit(10).all()
    
    return {
        **stats,
        'top_spam_senders': [
            {'email': s.sender_email, 'score': s.spam_score}
            for s in top_spam
        ],
        'top_starred_senders': [
            {'email': s.sender_email, 'score': s.star_likelihood}
            for s in top_starred
        ],
        'most_used_labels': [
            {'name': l.label_name, 'count': l.usage_count, 'confidence': l.confidence_score}
            for l in labels if l.usage_count > 0
        ]
    }

@app.get("/api/deadlines/today")
async def get_todays_deadlines(db: Session = Depends(get_db)):
    """Get all today's deadlines"""
    core = get_unified_core(db)
    
    emails_with_deadlines = [
        e for e in core.get_all_emails()
        if e.has_deadline and any(d.get('is_today') for d in e.deadlines)
    ]
    
    deadlines = []
    for email_ctx in emails_with_deadlines:
        for deadline in email_ctx.deadlines:
            if deadline.get('is_today'):
                deadlines.append({
                    'description': deadline['description'],
                    'date': deadline['date'],
                    'time_until': deadline['time_until'],
                    'email_id': email_ctx.email_id,
                    'email_subject': email_ctx.subject,
                    'context': deadline.get('context', '')
                })
    
    return {
        "deadlines": deadlines,
        "count": len(deadlines)
    }

@app.get("/api/deadlines/upcoming")
async def get_upcoming_deadlines(days: int = 7, db: Session = Depends(get_db)):
    """Get upcoming deadlines"""
    core = get_unified_core(db)
    
    from datetime import timedelta
    cutoff = datetime.now() + timedelta(days=days)
    
    all_deadlines = []
    for email_ctx in core.get_all_emails():
        if email_ctx.has_deadline:
            for deadline in email_ctx.deadlines:
                deadline_date = datetime.fromisoformat(deadline['date'])
                if deadline_date <= cutoff and not deadline.get('is_past'):
                    all_deadlines.append({
                        'description': deadline['description'],
                        'date': deadline['date'],
                        'time_until': deadline['time_until'],
                        'is_today': deadline.get('is_today', False),
                        'is_this_week': deadline.get('is_this_week', False),
                        'email_id': email_ctx.email_id,
                        'email_subject': email_ctx.subject,
                        'sender': email_ctx.sender
                    })
    
    # Sort by date
    all_deadlines.sort(key=lambda x: x['date'])
    
    return {
        "deadlines": all_deadlines,
        "count": len(all_deadlines)
    }

@app.post("/api/agent/execute")
async def execute_agent_action(
    email_id: str,
    action: str,
    auto_approve: bool = False,
    db: Session = Depends(get_db)
):
    """Execute agent recommended action"""
    core = get_unified_core(db)
    context = core.get_email(email_id)
    
    if not context:
        raise HTTPException(status_code=404, detail="Email not found")
    
    result = {"status": "executed", "action": action}
    
    # Execute action
    if action == "mark_important":
        await core.record_feedback(email_id, 'important')
        result["details"] = "Marked as important"
    
    elif action == "star":
        context.starred = True
        await core.record_feedback(email_id, 'star')
        result["details"] = "Starred email"
    
    elif action == "archive":
        context.archived = True
        result["details"] = "Archived email"
    
    elif action == "mark_important_add_calendar":
        await core.record_feedback(email_id, 'important')
        # Add to calendar
        if context.deadlines and core.calendar_integration:
            from api.deadline_analyzer import Deadline
            for deadline_dict in context.deadlines:
                deadline_obj = Deadline(
                    description=deadline_dict['description'],
                    date=datetime.fromisoformat(deadline_dict['date']),
                    is_past=deadline_dict.get('is_past', False),
                    confidence=deadline_dict.get('confidence', 0.8),
                    source_text=deadline_dict['date'],
                    time_until=deadline_dict['time_until'],
                    is_today=deadline_dict.get('is_today', False),
                    is_this_week=deadline_dict.get('is_this_week', False),
                    context=deadline_dict.get('context', '')
                )
                
                email_data = {
                    'subject': context.subject,
                    'sender': context.sender
                }
                
                core.calendar_integration.create_deadline_event(deadline_obj, email_data)
        
        result["details"] = "Marked important and added to calendar"
    
    elif action == "draft_reply":
        # Generate AI reply
        prompt = f"""Draft a professional reply to this email:

Subject: {context.subject}
From: {context.sender}
Body: {context.body[:500]}

Generate a polite, professional response:"""
        
        response = gemini_model.generate_content(prompt)
        draft = response.text if hasattr(response, 'text') else "Draft generated"
        
        result["details"] = "Draft generated"
        result["artifacts"] = {"draft": draft}
    
    return result

@app.get("/api/health")
async def health_check(db: Session = Depends(get_db)):
    """Unified system health check"""
    core = get_unified_core(db)
    stats = core.get_system_stats()
    
    return {
        "status": "healthy",
        "version": "6.0.0-unified",
        "timestamp": datetime.now().isoformat(),
        "features": {
            "unified_system": True,
            "emails_loaded": stats['emails']['total'],
            "rag_initialized": core.conversational_rag is not None,
            "learning_active": True,
            "deadline_analysis": True,
            "agent_decisions": True,
            "xai_explanations": True
        },
        "stats": stats
    }

@app.get("/api/system/cache-stats")
async def get_cache_stats(db: Session = Depends(get_db)):
    """Get cache statistics"""
    core = get_unified_core(db)
    
    return {
        "cache": {
            "sender_reputations": len(core.cache['sender_reputations']),
            "recent_decisions": len(core.cache['recent_decisions']),
            "label_patterns": len(core.cache['label_patterns'])
        },
        "emails_in_memory": len(core.emails),
        "last_sync": state.last_updated.isoformat() if state.last_updated else None
    }

# Add this new endpoint for quick analysis

@app.post("/api/email/analyze-quick")
async def analyze_email_quick(email: Dict, db: Session = Depends(get_db)):
    """
    Quick email analysis for extension
    Returns priority, deadlines, labels without storing
    """
    try:
        # Import the SenderReputation model
        from api.dynamic_learning import SenderReputation
        
        # Quick learning analysis
        if not state.core:
            core = get_unified_core(db)
        else:
            core = state.core
        
        # Create temporary context
        sender_email = core.learning_engine._extract_email(email.get('sender', ''))
        
        # This query is correct from the last fix, but the result isn't
        # used by predict_email_properties, which is okay.
        sender_rep = db.query(SenderReputation).filter(
            SenderReputation.sender_email == sender_email
        ).first()
        
        # Get predictions
        # --- THIS IS THE FIX ---
        # The method only takes 2 args (self, email), so we only pass 'email'.
        predictions = core.learning_engine.predict_email_properties(email)
        
        # Quick deadline check (no AI if not needed)
        text = f"{email.get('subject', '')} {email.get('body', '')}".lower()
        has_deadline_keywords = any(kw in text for kw in [
            'deadline', 'due', 'submit', 'submission'
        ])
        
        deadlines = []
        if has_deadline_keywords:
            try:
                deadline_results = await core.deadline_analyzer.analyze_email_for_deadlines(email)
                deadlines = [
                    {
                        'description': d.description,
                        'date': d.date.isoformat(),
                        'is_today': d.is_today,
                        'time_until': d.time_until,
                        'context': d.context
                    }
                    for d in deadline_results
                ]
            except:
                pass
        
        # Quick labels
        from api.label_system import AutoLabelSystem
        label_system = AutoLabelSystem(db)
        labels = label_system.auto_apply_labels(email)
        
        # Quick agent decision (rule-based)
        agent_action = 'archive'
        if predictions['importance_score'] > 0.7:
            agent_action = 'mark_important'
        elif has_deadline_keywords:
            agent_action = 'add_to_calendar'
        
        return {
            "priority_score": int(predictions['importance_score'] * 100),
            "is_spam": predictions['is_spam'],
            "should_star": predictions['should_star'],
            "suggested_labels": labels,
            "deadlines": deadlines,
            "has_deadline": len(deadlines) > 0,
            "agent_recommendation": {
                "orchestrator": {
                    "action": agent_action,
                    "confidence": predictions['importance_score']
                }
            }
        }
        
    except Exception as e:
        logger.error(f"Quick analysis error: {e}", exc_info=True)
        return {
            "priority_score": 50,
            "is_spam": False,
            "should_star": False,
            "suggested_labels": [],
            "deadlines": [],
            "has_deadline": False
        }
    
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)