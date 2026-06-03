"""
Dynamic Learning System with Dual Model Support
- Uses BOTH priority and category models
- Returns predictions from both models
"""
import re
import json
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
from dataclasses import dataclass, asdict
import numpy as np
from sqlalchemy.orm import Session
from sqlalchemy import Column, Integer, String, Float, DateTime, Boolean, Text, JSON
from api.database import Base

# ============================================================================
# DATABASE MODELS (Unchanged)
# ============================================================================

class UserFeedback(Base):
    __tablename__ = "user_feedback_learning"
    
    id = Column(Integer, primary_key=True, index=True)
    email_id = Column(String(255), index=True)
    sender = Column(String(255), index=True)
    sender_domain = Column(String(255), index=True)
    subject = Column(Text)
    body_snippet = Column(Text)
    
    marked_as_spam = Column(Boolean, default=False)
    marked_as_starred = Column(Boolean, default=False)
    marked_as_important = Column(Boolean, default=False)
    marked_as_not_important = Column(Boolean, default=False)
    
    user_labels = Column(JSON, default=list)
    timestamp = Column(DateTime, default=datetime.now)
    user_id = Column(Integer, default=1)

class SenderReputation(Base):
    __tablename__ = "sender_reputation"
    
    id = Column(Integer, primary_key=True, index=True)
    sender_email = Column(String(255), unique=True, index=True)
    sender_name = Column(String(255))
    sender_domain = Column(String(255), index=True)
    
    importance_score = Column(Float, default=0.5)
    spam_score = Column(Float, default=0.0)
    star_likelihood = Column(Float, default=0.0)
    
    total_emails = Column(Integer, default=0)
    starred_count = Column(Integer, default=0)
    spam_count = Column(Integer, default=0)
    important_count = Column(Integer, default=0)
    
    avg_response_time = Column(Float, default=0.0)
    last_interaction = Column(DateTime)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)

class DynamicLabel(Base):
    __tablename__ = "dynamic_labels"
    
    id = Column(Integer, primary_key=True, index=True)
    label_name = Column(String(100), unique=True, index=True)
    description = Column(Text)
    
    keyword_patterns = Column(JSON, default=list)
    sender_patterns = Column(JSON, default=list)
    subject_patterns = Column(JSON, default=list)
    
    usage_count = Column(Integer, default=0)
    confidence_score = Column(Float, default=0.5)
    
    created_at = Column(DateTime, default=datetime.now)
    last_used = Column(DateTime, default=datetime.now)
    ai_generated = Column(Boolean, default=True)

class EmailPattern(Base):
    __tablename__ = "email_patterns"
    
    id = Column(Integer, primary_key=True, index=True)
    pattern_type = Column(String(50), index=True)
    
    keywords = Column(JSON, default=list)
    subject_patterns = Column(JSON, default=list)
    body_patterns = Column(JSON, default=list)
    time_patterns = Column(JSON, default=dict)
    
    confidence = Column(Float, default=0.5)
    match_count = Column(Integer, default=0)
    false_positive_count = Column(Integer, default=0)
    
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)

# ============================================================================
# DYNAMIC LEARNING ENGINE WITH DUAL MODELS
# ============================================================================

class DynamicLearningEngine:
    """Self-learning system that uses BOTH priority and category models"""
    
    def __init__(self, db: Session, gemini_model):
        self.db = db
        self.model = gemini_model
        self.cache = {}
        
    # ========================================================================
    # PREDICTION USING DUAL MODELS
    # ========================================================================
    
    def predict_email_properties(self, email_data: Dict) -> Dict:
        """
        Predict email properties using BOTH models
        Returns predictions from priority AND category models
        """
        sender_email = self._extract_email(email_data.get('sender', ''))
        
        sender_rep = self.db.query(SenderReputation).filter(
            SenderReputation.sender_email == sender_email
        ).first()
        
        predictions = {
            'is_spam': False,
            'spam_confidence': 0.0,
            'should_star': False,
            'star_confidence': 0.0,
            'importance_score': 0.5,
            'suggested_labels': [],
            'reasoning': [],
            'priority': {},  # NEW: priority model predictions
            'category': {}   # NEW: category model predictions
        }
        
        # Get ML predictions from BOTH models
        try:
            from api.ml import get_dual_predictions
            ml_preds = get_dual_predictions(
                email_data.get('subject', ''),
                email_data.get('body', ''),
                email_data.get('sender', '')
            )
            
            # Priority predictions
            if ml_preds.get('priority'):
                predictions['priority'] = ml_preds['priority']
                priority_label = ml_preds['priority']['label']
                
                # Map priority label to importance score
                priority_mapping = {'high': 0.85, 'medium': 0.5, 'low': 0.25}
                predictions['importance_score'] = priority_mapping.get(
                    priority_label.lower(), 0.5
                )
                
                predictions['reasoning'].append(
                    f"AI Priority: {priority_label} ({ml_preds['priority']['confidence']*100:.0f}% confidence)"
                )
            
            # Category predictions
            if ml_preds.get('category'):
                predictions['category'] = ml_preds['category']
                predictions['reasoning'].append(
                    f"AI Category: {ml_preds['category']['label']} ({ml_preds['category']['confidence']*100:.0f}% confidence)"
                )
        
        except Exception as e:
            print(f"[ML Prediction] Error: {e}")
        
        # Sender reputation adjustments
        if sender_rep:
            predictions['spam_confidence'] = sender_rep.spam_score or 0.0
            predictions['is_spam'] = (sender_rep.spam_score or 0.0) > 0.7
            predictions['star_confidence'] = sender_rep.star_likelihood or 0.0
            predictions['should_star'] = (sender_rep.star_likelihood or 0.0) > 0.5
            
            # Adjust importance based on reputation
            if sender_rep.importance_score > 0.7:
                predictions['importance_score'] = max(
                    predictions['importance_score'],
                    sender_rep.importance_score
                )
            
            if predictions['spam_confidence'] > 0.7:
                predictions['reasoning'].append(
                    f"Sender has {predictions['spam_confidence']*100:.0f}% spam rate"
                )
            if predictions['star_confidence'] > 0.5:
                predictions['reasoning'].append(
                    f"You star {predictions['star_confidence']*100:.0f}% from this sender"
                )
        
        # Pattern matching
        email_text = email_data.get('subject', '') + ' ' + email_data.get('body', '')
        
        spam_pattern = self.db.query(EmailPattern).filter(
            EmailPattern.pattern_type == 'spam'
        ).first()
        
        if spam_pattern and (spam_pattern.confidence or 0) > 0.6:
            spam_match = self._match_pattern(email_text, spam_pattern)
            if spam_match > 0.7:
                predictions['is_spam'] = True
                predictions['spam_confidence'] = max(predictions['spam_confidence'], spam_match)
                predictions['reasoning'].append(f"Matches spam patterns ({spam_match*100:.0f}%)")
        
        # Suggest labels
        predictions['suggested_labels'] = self._suggest_labels(email_data)
        
        return predictions
    
    # ========================================================================
    # USER FEEDBACK PROCESSING (Unchanged logic, works with both models)
    # ========================================================================
    
    def record_user_feedback(self, email_data: Dict, action: str, labels: List[str] = None):
        """Record user action for learning"""
        feedback = UserFeedback(
            email_id=email_data.get('id'),
            sender=email_data.get('sender'),
            sender_domain=self._extract_domain(email_data.get('sender', '')),
            subject=email_data.get('subject', ''),
            body_snippet=email_data.get('body', '')[:500],
            user_labels=labels or []
        )
        
        if action == 'spam':
            feedback.marked_as_spam = True
        elif action == 'star':
            feedback.marked_as_starred = True
        elif action == 'important':
            feedback.marked_as_important = True
        elif action == 'not_important':
            feedback.marked_as_not_important = True
        
        self.db.add(feedback)
        self.db.commit()
        
        self._update_sender_reputation(email_data, action)
        self._learn_from_feedback(email_data, action, labels)
        
        if labels:
            self._update_dynamic_labels(email_data, labels)
        
        return {"status": "learned", "action": action}
    
    def _update_sender_reputation(self, email_data: Dict, action: str):
        """Update sender reputation based on user action"""
        sender_email = self._extract_email(email_data.get('sender', ''))
        
        sender_rep = self.db.query(SenderReputation).filter(
            SenderReputation.sender_email == sender_email
        ).first()
        
        if not sender_rep:
            sender_rep = SenderReputation(
                sender_email=sender_email,
                sender_name=self._extract_name(email_data.get('sender', '')),
                sender_domain=self._extract_domain(email_data.get('sender', ''))
            )
            self.db.add(sender_rep)
            self.db.flush()
        
        sender_rep.total_emails += 1
        sender_rep.last_interaction = datetime.now()
        
        if action == 'spam':
            sender_rep.spam_count += 1
            sender_rep.spam_score = min(1.0, sender_rep.spam_count / sender_rep.total_emails)
            sender_rep.importance_score *= 0.5
        elif action == 'star':
            sender_rep.starred_count += 1
            sender_rep.star_likelihood = sender_rep.starred_count / sender_rep.total_emails
            sender_rep.importance_score = min(1.0, sender_rep.importance_score + 0.2)
        elif action == 'important':
            sender_rep.important_count += 1
            sender_rep.importance_score = min(1.0, sender_rep.important_count / sender_rep.total_emails)
        elif action == 'not_important':
            sender_rep.importance_score = max(0.0, sender_rep.importance_score - 0.1)
        
        self.db.commit()
    
    def _learn_from_feedback(self, email_data: Dict, action: str, labels: List[str] = None):
        """Learn patterns from user feedback"""
        pattern = self.db.query(EmailPattern).filter(
            EmailPattern.pattern_type == action
        ).first()
        
        if not pattern:
            pattern = EmailPattern(
                pattern_type=action,
                keywords=[],
                subject_patterns=[],
                body_patterns=[],
                time_patterns={},
                match_count=0,
                false_positive_count=0
            )
            self.db.add(pattern)
            self.db.flush()
        
        # Ensure fields are initialized
        if pattern.keywords is None:
            pattern.keywords = []
        if pattern.subject_patterns is None:
            pattern.subject_patterns = []
        if pattern.time_patterns is None:
            pattern.time_patterns = {}
        if pattern.match_count is None:
            pattern.match_count = 0
        if pattern.false_positive_count is None:
            pattern.false_positive_count = 0
        
        # Extract features
        keywords = self._extract_keywords(email_data.get('subject', '') + ' ' + email_data.get('body', ''))
        subject_patterns = self._extract_patterns(email_data.get('subject', ''))
        
        # Update pattern features
        existing_keywords = pattern.keywords or []
        existing_keywords.extend(keywords[:10])
        pattern.keywords = list(set(existing_keywords))[:50]
        
        existing_subject = pattern.subject_patterns or []
        existing_subject.extend(subject_patterns)
        pattern.subject_patterns = list(set(existing_subject))[:30]
        
        # Update time patterns
        time_patterns = pattern.time_patterns or {}
        current_hour = datetime.now().hour
        current_day = datetime.now().strftime('%A')
        
        time_patterns[current_day] = time_patterns.get(current_day, 0) + 1
        time_patterns[f'hour_{current_hour}'] = time_patterns.get(f'hour_{current_hour}', 0) + 1
        pattern.time_patterns = time_patterns
        
        pattern.match_count = (pattern.match_count or 0) + 1
        pattern.confidence = min(1.0, pattern.match_count / (pattern.match_count + pattern.false_positive_count + 1))
        
        self.db.commit()
    
    def _update_dynamic_labels(self, email_data: Dict, labels: List[str]):
        """Update or create dynamic labels"""
        for label_name in labels:
            label = self.db.query(DynamicLabel).filter(
                DynamicLabel.label_name == label_name
            ).first()
            
            if not label:
                label = DynamicLabel(
                    label_name=label_name,
                    description=f"Emails related to {label_name}",
                    ai_generated=True,
                    keyword_patterns=[],
                    sender_patterns=[],
                    usage_count=0
                )
                self.db.add(label)
                self.db.flush()
            
            if label.keyword_patterns is None:
                label.keyword_patterns = []
            if label.sender_patterns is None:
                label.sender_patterns = []
            
            keywords = self._extract_keywords(email_data.get('subject', '') + ' ' + email_data.get('body', ''))
            existing = label.keyword_patterns or []
            existing.extend(keywords[:5])
            label.keyword_patterns = list(set(existing))[:30]
            
            sender_domain = self._extract_domain(email_data.get('sender', ''))
            sender_patterns = label.sender_patterns or []
            if sender_domain not in sender_patterns:
                sender_patterns.append(sender_domain)
            label.sender_patterns = sender_patterns[:20]
            
            label.usage_count = (label.usage_count or 0) + 1
            label.last_used = datetime.now()
            label.confidence_score = min(1.0, label.usage_count / 10)
            
            self.db.commit()
    
    # ========================================================================
    # HELPER METHODS (Unchanged)
    # ========================================================================
    
    def _match_pattern(self, text: str, pattern: EmailPattern) -> float:
        """Calculate how well text matches a learned pattern"""
        text_lower = text.lower()
        matches = 0
        total_features = 0
        
        keywords = pattern.keywords or []
        if keywords:
            for keyword in keywords:
                if keyword and keyword.lower() in text_lower:
                    matches += 1
            total_features += len(keywords)
        
        subject_patterns = pattern.subject_patterns or []
        if subject_patterns:
            for sp in subject_patterns:
                if sp and sp.lower() in text_lower:
                    matches += 2
            total_features += len(subject_patterns) * 2
        
        if total_features == 0:
            return 0.0
        
        return min(1.0, matches / total_features)
    
    def _suggest_labels(self, email_data: Dict) -> List[str]:
        """Suggest labels based on learned patterns"""
        suggested = []
        email_text = email_data.get('subject', '') + ' ' + email_data.get('body', '')
        
        labels = self.db.query(DynamicLabel).filter(
            DynamicLabel.confidence_score > 0.3
        ).all()
        
        for label in labels:
            match_score = 0
            keywords = label.keyword_patterns or []
            
            for keyword in keywords:
                if keyword and keyword.lower() in email_text.lower():
                    match_score += 1
            
            sender_domain = self._extract_domain(email_data.get('sender', ''))
            sender_patterns = label.sender_patterns or []
            if sender_domain in sender_patterns:
                match_score += 2
            
            if match_score >= 2:
                suggested.append(label.label_name)
        
        return suggested[:5]
    
    def _extract_email(self, sender: str) -> str:
        """Extract email from sender string"""
        match = re.search(r'<(.+?)>', sender)
        return match.group(1) if match else sender
    
    def _extract_domain(self, sender: str) -> str:
        """Extract domain from sender"""
        email = self._extract_email(sender)
        return email.split('@')[-1] if '@' in email else 'unknown'
    
    def _extract_name(self, sender: str) -> str:
        """Extract name from sender"""
        if '<' in sender:
            return sender.split('<')[0].strip().replace('"', '')
        return sender.split('@')[0]
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract important keywords"""
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'is', 'are', 'was', 'were'}
        words = re.findall(r'\b\w+\b', text.lower())
        keywords = [w for w in words if len(w) > 3 and w not in stop_words]
        
        freq = defaultdict(int)
        for w in keywords:
            freq[w] += 1
        
        return [w for w, _ in sorted(freq.items(), key=lambda x: x[1], reverse=True)[:10]]
    
    def _extract_patterns(self, text: str) -> List[str]:
        """Extract patterns from text"""
        patterns = []
        words = text.split()
        for i in range(len(words) - 1):
            phrase = ' '.join(words[i:i+2])
            if len(phrase) > 5:
                patterns.append(phrase.lower())
        return patterns[:10]
    
    # ========================================================================
    # STATISTICS (Unchanged)
    # ========================================================================
    
    def get_learning_statistics(self) -> Dict:
        """Get statistics about what the system has learned"""
        stats = {
            'total_feedback': self.db.query(UserFeedback).count(),
            'senders_tracked': self.db.query(SenderReputation).count(),
            'dynamic_labels': self.db.query(DynamicLabel).count(),
            'learned_patterns': self.db.query(EmailPattern).count(),
            'top_spam_senders': [],
            'top_starred_senders': [],
            'most_used_labels': []
        }
        
        spam_senders = self.db.query(SenderReputation).filter(
            SenderReputation.spam_score > 0.5
        ).order_by(SenderReputation.spam_score.desc()).limit(5).all()
        stats['top_spam_senders'] = [
            {'email': s.sender_email, 'score': s.spam_score}
            for s in spam_senders
        ]
        
        star_senders = self.db.query(SenderReputation).filter(
            SenderReputation.star_likelihood > 0.5
        ).order_by(SenderReputation.star_likelihood.desc()).limit(5).all()
        stats['top_starred_senders'] = [
            {'email': s.sender_email, 'score': s.star_likelihood}
            for s in star_senders
        ]
        
        labels = self.db.query(DynamicLabel).order_by(
            DynamicLabel.usage_count.desc()
        ).limit(10).all()
        stats['most_used_labels'] = [
            {'name': l.label_name, 'count': l.usage_count, 'confidence': l.confidence_score}
            for l in labels
        ]
        
        return stats