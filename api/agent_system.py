"""
Intelligent Agent - Makes SMART decisions based on context
"""
from typing import Dict, List
from sqlalchemy.orm import Session
from datetime import datetime, timedelta
import re

class IntelligentAgent:
    """
    AI Agent that makes context-aware decisions
    NOT static "Archive" for everything
    """
    
    def __init__(self, db: Session, gemini_model):
        self.db = db
        self.model = gemini_model
    
    async def analyze_and_recommend(self, email: Dict) -> Dict:
        """
        Analyze email and recommend INTELLIGENT action
        """
        # Gather context
        context = self._gather_email_context(email)
        
        # Determine primary action
        primary_action = await self._determine_action(email, context)
        
        # Generate alternatives
        alternatives = self._generate_alternatives(email, context, primary_action)
        
        # Build reasoning
        reasoning = self._build_reasoning(email, context, primary_action)
        
        # Validation check
        validation = self._validate_decision(email, primary_action)
        
        return {
            "orchestrator": {
                "action": primary_action['action'],
                "confidence": primary_action['confidence'],
                "reasoning": reasoning,
                "alternatives": alternatives
            },
            "analyzer": {
                "reasoning": reasoning
            },
            "validation": validation
        }
    
    def _gather_email_context(self, email: Dict) -> Dict:
        """Gather ALL relevant context about this email"""
        from api.dynamic_learning import SenderReputation
        
        sender_email = self._extract_email(email.get('sender', ''))
        sender_rep = self.db.query(SenderReputation).filter(
            SenderReputation.sender_email == sender_email
        ).first()
        
        text = f"{email.get('subject', '')} {email.get('body', '')}".lower()
        
        return {
            'priority_score': email.get('final_score', 0.5),
            'has_deadline': any(kw in text for kw in ['deadline', 'due', 'submit']),
            'is_urgent': any(kw in text for kw in ['urgent', 'asap', 'critical']),
            'is_meeting': any(kw in text for kw in ['meeting', 'call', 'zoom', 'teams']),
            'is_invoice': any(kw in text for kw in ['invoice', 'payment', 'bill']),
            'sender_reputation': sender_rep,
            'is_starred_sender': sender_rep and sender_rep.star_likelihood > 0.5 if sender_rep else False,
            'is_spam_sender': sender_rep and sender_rep.spam_score > 0.7 if sender_rep else False,
            'requires_response': any(phrase in text for phrase in ['please reply', 'let me know', 'confirm', 'rsvp']),
            'is_newsletter': any(kw in text for kw in ['unsubscribe', 'newsletter', 'digest']),
            'email_length': len(email.get('body', '')),
            'has_attachments': email.get('has_attachments', False)
        }
    
    async def _determine_action(self, email: Dict, context: Dict) -> Dict:
        """
        Determine SMART action based on context
        """
        score = context['priority_score']
        
        # RULE 1: Urgent + High Priority â†’ Reply/Star
        if context['is_urgent'] and score > 0.7:
            return {
                'action': 'reply_urgent',
                'confidence': 0.9,
                'reason': 'Urgent email from important sender requires immediate response'
            }
        
        # RULE 2: Has deadline â†’ Mark Important + Calendar
        if context['has_deadline']:
            return {
                'action': 'mark_important_add_calendar',
                'confidence': 0.85,
                'reason': 'Contains deadline - should be tracked'
            }
        
        # RULE 3: Meeting invite â†’ RSVP
        if context['is_meeting'] and context['requires_response']:
            return {
                'action': 'rsvp_meeting',
                'confidence': 0.88,
                'reason': 'Meeting invitation requires RSVP'
            }
        
        # RULE 4: Invoice/Payment â†’ Mark for Action
        if context['is_invoice']:
            return {
                'action': 'mark_for_payment',
                'confidence': 0.82,
                'reason': 'Invoice requires payment processing'
            }
        
        # RULE 5: Newsletter/Low Priority â†’ Archive
        if context['is_newsletter'] or score < 0.3:
            return {
                'action': 'archive',
                'confidence': 0.75,
                'reason': 'Low priority or newsletter - can be archived'
            }
        
        # RULE 6: Known spam sender â†’ Delete
        if context['is_spam_sender']:
            return {
                'action': 'delete_spam',
                'confidence': 0.95,
                'reason': 'Sender has high spam rate - should be deleted'
            }
        
        # RULE 7: Starred sender â†’ Star Email
        if context['is_starred_sender']:
            return {
                'action': 'star',
                'confidence': 0.8,
                'reason': 'You typically star emails from this sender'
            }
        
        # RULE 8: Requires response â†’ Draft Reply
        if context['requires_response'] and score > 0.5:
            return {
                'action': 'draft_reply',
                'confidence': 0.77,
                'reason': 'Requires response - AI can draft a reply'
            }
        
        # RULE 9: Medium priority â†’ Read Later
        if 0.4 <= score <= 0.7:
            return {
                'action': 'read_later',
                'confidence': 0.65,
                'reason': 'Medium priority - schedule for later review'
            }
        
        # DEFAULT: Archive (only if nothing else matches)
        return {
            'action': 'archive',
            'confidence': 0.5,
            'reason': 'No urgent action needed - can be handled later'
        }
    
    def _generate_alternatives(
        self, 
        email: Dict, 
        context: Dict, 
        primary_action: Dict
    ) -> List[Dict]:
        """
        Generate alternative actions with reasoning
        """
        alternatives = []
        score = context['priority_score']
        
        # Always offer these alternatives
        if primary_action['action'] != 'star':
            alternatives.append({
                'action': 'star',
                'reason': 'Save for later reference'
            })
        
        if primary_action['action'] != 'archive':
            alternatives.append({
                'action': 'archive',
                'reason': 'Remove from inbox (can be found in archive)'
            })
        
        if primary_action['action'] != 'mark_important':
            alternatives.append({
                'action': 'mark_important',
                'reason': 'Flag as high priority'
            })
        
        if context['requires_response'] and primary_action['action'] != 'draft_reply':
            alternatives.append({
                'action': 'draft_reply',
                'reason': 'Generate AI-powered response'
            })
        
        if context['has_deadline'] and primary_action['action'] != 'add_to_calendar':
            alternatives.append({
                'action': 'add_to_calendar',
                'reason': 'Track deadline in calendar'
            })
        
        return alternatives[:4]  # Top 4 alternatives
    
    def _build_reasoning(
        self, 
        email: Dict, 
        context: Dict, 
        primary_action: Dict
    ) -> List[str]:
        """
        Build detailed reasoning for decision
        """
        reasoning = []
        
        # Add primary reason
        reasoning.append(primary_action['reason'])
        
        # Add context-based reasoning
        if context['priority_score'] > 0.7:
            reasoning.append(f"High priority score ({context['priority_score']*100:.0f}%)")
        elif context['priority_score'] < 0.3:
            reasoning.append(f"Low priority score ({context['priority_score']*100:.0f}%)")
        
        if context['sender_reputation']:
            rep = context['sender_reputation']
            if rep.total_emails > 10:
                reasoning.append(f"Known sender ({rep.total_emails} previous emails)")
            if rep.starred_count > 0:
                star_rate = rep.starred_count / rep.total_emails
                reasoning.append(f"You star {star_rate*100:.0f}% of their emails")
        
        if context['has_deadline']:
            reasoning.append("Contains important deadline")
        
        if context['is_urgent']:
            reasoning.append("Marked as urgent")
        
        if context['requires_response']:
            reasoning.append("Requires your response")
        
        return reasoning[:5]  # Top 5 reasons
    
    def _validate_decision(self, email: Dict, primary_action: Dict) -> Dict:
        """
        Validate if decision needs human approval
        """
        confidence = primary_action['confidence']
        action = primary_action['action']
        
        # Actions that need human approval
        needs_approval_actions = ['delete_spam', 'draft_reply', 'rsvp_meeting']
        needs_approval = action in needs_approval_actions or confidence < 0.6
        
        warnings = []
        if confidence < 0.6:
            warnings.append("Low confidence - please review")
        
        if action == 'delete_spam':
            warnings.append("Permanent deletion - please confirm")
        
        if action == 'draft_reply':
            warnings.append("AI-generated reply - please review before sending")
        
        return {
            'requires_human_approval': needs_approval,
            'warnings': warnings,
            'confidence_level': 'high' if confidence > 0.8 else 'medium' if confidence > 0.6 else 'low'
        }
    
    def _extract_email(self, sender: str) -> str:
        """Extract email from sender string"""
        match = re.search(r'<(.+?)>', sender)
        return match.group(1) if match else sender