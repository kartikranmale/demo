"""
Unified System Core - Central Brain with Dual Model Support
NOW: Predicts both priority AND category for each email
"""
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime
from sqlalchemy.orm import Session
import google.generativeai as genai

from api.dynamic_learning import DynamicLearningEngine, SenderReputation, DynamicLabel
from api.deadline_analyzer import SmartDeadlineAnalyzer, CalendarIntegration
from api.rag_system import ConversationalRAG

import time

@dataclass
class EmailContext:
    """Complete context about an email - NOW WITH CATEGORY"""
    # Basic Info
    email_id: str
    subject: str
    sender: str
    sender_email: str
    sender_domain: str
    body: str
    html_body: str
    date: str
    labels: List[str]
    
    # Analysis Results - PRIORITY
    priority_score: float = 0.5
    priority_label: str = "medium"  # NEW: high/medium/low
    priority_confidence: float = 0.5  # NEW: Raw ML confidence
    
    # Analysis Results - CATEGORY (NEW)
    category_label: str = "general"  # NEW: job_alert/business/general/etc
    category_confidence: float = 0.5  # NEW
    category_top_3: List[Dict] = field(default_factory=list)  # NEW: top 3 predictions
    
    # Spam Detection
    is_spam: bool = False
    spam_confidence: float = 0.0
    should_star: bool = False
    star_confidence: float = 0.0
    
    # Learning Data
    sender_reputation: Optional[SenderReputation] = None
    applied_labels: List[str] = field(default_factory=list)
    suggested_labels: List[str] = field(default_factory=list)
    learning_reasoning: List[str] = field(default_factory=list)
    
    # Deadlines
    deadlines: List[Dict] = field(default_factory=list)
    has_deadline: bool = False
    
    # Agent Decision
    agent_recommendation: Optional[Dict] = None
    
    # XAI Explanation
    xai_explanation: Optional[Dict] = None
    
    # User Actions
    starred: bool = False
    archived: bool = False
    replied: bool = False
    feedback_given: bool = False

class UnifiedSystemCore:
    """
    Central brain with DUAL MODEL SUPPORT
    - Priority model: predicts high/medium/low
    - Category model: predicts job_alert/business/general/etc
    """
    
    def __init__(self, db: Session, gemini_model):
        self.db = db
        self.model = gemini_model
        
        # Email storage (central source of truth)
        self.emails: Dict[str, EmailContext] = {}
        self.email_list: List[EmailContext] = []
        
        # Initialize subsystems
        self.learning_engine = DynamicLearningEngine(db, gemini_model)
        self.deadline_analyzer = SmartDeadlineAnalyzer(gemini_model)
        self.calendar_integration: Optional[CalendarIntegration] = None
        self.conversational_rag: Optional[ConversationalRAG] = None
        
        # Check if models are available
        self.has_priority_model = self._check_model_availability("priority")
        self.has_category_model = self._check_model_availability("category")
        
        # Shared cache
        self.cache = {
            'sender_reputations': {},
            'label_patterns': {},
            'recent_decisions': [],
            'deadline_cache': {},
            'agent_cache': {}
        }
        
        self.rate_limit = {
            'last_request_time': 0,
            'min_interval': 0.5,
            'requests_this_minute': 0,
            'minute_start': time.time()
        }
        
        # System stats
        self.stats = {
            'total_emails': 0,
            'spam_filtered': 0,
            'deadlines_found': 0,
            'labels_applied': 0,
            'last_sync': None,
            'ai_calls_saved': 0,
            'categories': {}  # NEW: track category distribution
        }
    
    def _check_model_availability(self, model_type: str) -> bool:
        """Check if a model file exists"""
        import os
        model_path = f"model_store/email_distilbert_{model_type}_90.pth"
        exists = os.path.exists(model_path)
        if exists:
            print(f"✅ {model_type.capitalize()} model found")
        else:
            print(f"⚠️ {model_type.capitalize()} model not found at {model_path}")
        return exists
    
    async def process_email(self, raw_email: Dict) -> EmailContext:
        """
        Process email through ALL systems with DUAL MODELS
        Returns complete EmailContext with priority AND category
        """
        # Step 1: Create email context
        context = self._create_email_context(raw_email)
        
        # Step 2: Learning analysis with DUAL MODELS
        context = await self._analyze_with_learning(context)
        
        # Step 3: Deadline analysis
        context = await self._analyze_deadlines(context)
        
        # Step 4: Auto-apply labels
        context = await self._apply_labels(context)
        
        # Step 5: Agent recommendation
        context = await self._get_agent_recommendation(context)
        
        # Step 6: Generate XAI explanation
        context = await self._generate_xai_explanation(context)
        
        # Step 7: Store in central storage
        self.emails[context.email_id] = context
        self.email_list.append(context)
        
        # Step 8: Update stats
        self._update_stats(context)
        
        # Step 9: Initialize RAG if needed
        if not self.conversational_rag:
            self._initialize_rag()
        
        return context
    
    def _create_email_context(self, raw_email: Dict) -> EmailContext:
        """Create EmailContext from raw email"""
        import re
        
        sender = raw_email.get('sender', '')
        sender_email_match = re.search(r'<(.+?)>', sender)
        sender_email = sender_email_match.group(1) if sender_email_match else sender
        sender_domain = sender_email.split('@')[-1] if '@' in sender_email else 'unknown'
        
        return EmailContext(
            email_id=raw_email.get('id', ''),
            subject=raw_email.get('subject', ''),
            sender=sender,
            sender_email=sender_email,
            sender_domain=sender_domain,
            body=raw_email.get('body', ''),
            html_body=raw_email.get('html_body', ''),
            date=raw_email.get('date', ''),
            labels=raw_email.get('labels', [])
        )
    
    async def _analyze_with_learning(self, context: EmailContext) -> EmailContext:
        """Analyze using learning engine with DUAL MODELS"""
        # Get or load sender reputation
        if context.sender_email not in self.cache['sender_reputations']:
            rep = self.db.query(SenderReputation).filter(
                SenderReputation.sender_email == context.sender_email
            ).first()
            self.cache['sender_reputations'][context.sender_email] = rep
        
        context.sender_reputation = self.cache['sender_reputations'][context.sender_email]
        
        # Get predictions from BOTH models
        email_dict = {
            'id': context.email_id,
            'subject': context.subject,
            'sender': context.sender,
            'body': context.body
        }
        
        predictions = self.learning_engine.predict_email_properties(email_dict)
        
        # Priority data
        context.priority_score = predictions['importance_score']
        context.priority_label = predictions.get('priority', {}).get('label', 'medium')
        # Explicitly capture raw ML confidence
        context.priority_confidence = predictions.get('priority', {}).get('confidence', 0.5)
        
        # Category data (NEW)
        context.category_label = predictions.get('category', {}).get('label', 'general')
        context.category_confidence = predictions.get('category', {}).get('confidence', 0.5)
        context.category_top_3 = predictions.get('category', {}).get('top_3', [])
        
        # Spam detection
        context.is_spam = predictions['is_spam']
        context.spam_confidence = predictions['spam_confidence']
        context.should_star = predictions['should_star']
        context.star_confidence = predictions['star_confidence']
        context.learning_reasoning = predictions['reasoning']
        context.suggested_labels = predictions['suggested_labels']
        
        return context
    
    async def _analyze_deadlines(self, context: EmailContext) -> EmailContext:
        """Analyze deadlines - WITH CACHING"""
        cache_key = f"{context.email_id}_deadlines"
        
        if cache_key in self.cache['deadline_cache']:
            context.deadlines = self.cache['deadline_cache'][cache_key]
            self.stats['ai_calls_saved'] += 1
            return context
        
        text = f"{context.subject} {context.body}".lower()
        has_deadline_keywords = any(kw in text for kw in [
            'deadline', 'due', 'submit', 'submission', 'by ', 'before'
        ])
        
        if not has_deadline_keywords:
            context.deadlines = []
            self.cache['deadline_cache'][cache_key] = []
            return context
        
        self._check_rate_limit()
        
        email_dict = {
            'subject': context.subject,
            'body': context.body,
            'html_body': context.html_body
        }
        
        try:
            deadlines = await self.deadline_analyzer.analyze_email_for_deadlines(email_dict)
            
            context.deadlines = [
                {
                    'description': d.description,
                    'date': d.date.isoformat(),
                    'is_today': d.is_today,
                    'is_this_week': d.is_this_week,
                    'time_until': d.time_until,
                    'is_past': d.is_past,
                    'context': d.context,
                    'confidence': d.confidence
                }
                for d in deadlines
            ]
            
            self.cache['deadline_cache'][cache_key] = context.deadlines
            context.has_deadline = len(deadlines) > 0
            
            if context.has_deadline:
                self.stats['deadlines_found'] += 1
                
        except Exception as e:
            print(f"[Deadline] Error for {context.email_id}: {e}")
            context.deadlines = []
            self.cache['deadline_cache'][cache_key] = []
        
        return context
    
    async def _apply_labels(self, context: EmailContext) -> EmailContext:
        """Auto-apply labels"""
        from api.label_system import AutoLabelSystem
        
        label_system = AutoLabelSystem(self.db)
        
        email_dict = {
            'subject': context.subject,
            'body': context.body,
            'sender': context.sender
        }
        
        applied = label_system.auto_apply_labels(email_dict)
        context.applied_labels = applied
        
        self.stats['labels_applied'] += len(applied)
        
        return context
    
    async def _get_agent_recommendation(self, context: EmailContext) -> EmailContext:
        """Get agent recommendation - WITH CACHING"""
        cache_key = f"{context.email_id}_agent"
        
        if cache_key in self.cache['agent_cache']:
            context.agent_recommendation = self.cache['agent_cache'][cache_key]
            self.stats['ai_calls_saved'] += 1
            return context
        
        from api.agent_system import IntelligentAgent
        
        agent = IntelligentAgent(self.db, self.model)
        
        email_dict = {
            'id': context.email_id,
            'subject': context.subject,
            'sender': context.sender,
            'body': context.body,
            'final_score': context.priority_score,
            'priority_label': context.priority_label,  # NEW
            'category_label': context.category_label,  # NEW
            'has_deadline': context.has_deadline,
            'deadlines': context.deadlines
        }
        
        try:
            recommendation = await agent.analyze_and_recommend(email_dict)
            context.agent_recommendation = recommendation
            
            self.cache['agent_cache'][cache_key] = recommendation
            
            self.cache['recent_decisions'].append({
                'email_id': context.email_id,
                'action': recommendation['orchestrator']['action'],
                'timestamp': datetime.now()
            })
            
            if len(self.cache['recent_decisions']) > 100:
                self.cache['recent_decisions'] = self.cache['recent_decisions'][-100:]
                
        except Exception as e:
            print(f"[Agent] Error: {e}")
            context.agent_recommendation = {
                'orchestrator': {
                    'action': 'archive',
                    'confidence': 0.5,
                    'reasoning': ['Default action'],
                    'alternatives': []
                },
                'analyzer': {'reasoning': []},
                'validation': {'requires_human_approval': False, 'warnings': []}
            }
        
        return context
    
    async def _generate_xai_explanation(self, context: EmailContext) -> EmailContext:
        """Generate XAI explanation"""
        from api.xai_explainability import EnhancedXAI
        
        xai = EnhancedXAI(self.db)
        
        email_dict = {
            'id': context.email_id,
            'subject': context.subject,
            'sender': context.sender,
            'body': context.body,
            'final_score': context.priority_score,
            'priority_label': context.priority_label,  # NEW
            'category_label': context.category_label  # NEW
        }
        
        explanation = xai.explain_email_decision(email_dict)
        context.xai_explanation = explanation
        
        return context
    
    def _update_stats(self, context: EmailContext):
        """Update system stats with category tracking"""
        self.stats['total_emails'] += 1
        
        if context.is_spam:
            self.stats['spam_filtered'] += 1
        
        # Track category distribution (NEW)
        if context.category_label:
            if context.category_label not in self.stats['categories']:
                self.stats['categories'][context.category_label] = 0
            self.stats['categories'][context.category_label] += 1
        
        self.stats['last_sync'] = datetime.now()
    
    def _initialize_rag(self):
        """Initialize RAG with access to all emails"""
        email_list = [
            {
                'id': ctx.email_id,
                'subject': ctx.subject,
                'sender': ctx.sender,
                'body': ctx.body,
                'date': ctx.date,
                'final_score': ctx.priority_score,
                'priority_label': ctx.priority_label,  # NEW
                'category_label': ctx.category_label,  # NEW
                'deadlines': ctx.deadlines,
                'labels': ctx.applied_labels,
                'starred': ctx.starred
            }
            for ctx in self.email_list
        ]
        
        self.conversational_rag = ConversationalRAG(
            self.model,
            self.deadline_analyzer,
            None,
            email_list
        )
    
    # ========================================================================
    # UNIFIED QUERY INTERFACE (Update RAG with category data)
    # ========================================================================
    
    async def query(self, query: str, session_id: str = "default", 
                current_email_id: Optional[str] = None) -> Dict:
        """Unified query interface with category support"""
        if not self.conversational_rag:
            self._initialize_rag()
        
        # Update RAG with latest email data including categories
        email_metadata = []
        
        for ctx in self.email_list:
            email_dict = {
                'id': ctx.email_id,
                'subject': ctx.subject,
                'sender': ctx.sender,
                'body': ctx.body,
                'date': ctx.date,
                'final_score': ctx.priority_score,
                'priority_label': ctx.priority_label,  # NEW
                'category_label': ctx.category_label,  # NEW
                'deadlines': ctx.deadlines,
                'labels': ctx.applied_labels,
                'starred': ctx.starred,
                'has_deadline': ctx.has_deadline
            }
            
            # Safely serialize sender_reputation
            if ctx.sender_reputation:
                try:
                    email_dict['sender_reputation'] = {
                        'total_emails': getattr(ctx.sender_reputation, 'total_emails', 0),
                        'starred_count': getattr(ctx.sender_reputation, 'starred_count', 0),
                        'spam_count': getattr(ctx.sender_reputation, 'spam_count', 0),
                        'importance_score': getattr(ctx.sender_reputation, 'importance_score', 0.5),
                        'spam_score': getattr(ctx.sender_reputation, 'spam_score', 0.0),
                        'star_likelihood': getattr(ctx.sender_reputation, 'star_likelihood', 0.0)
                    }
                except:
                    email_dict['sender_reputation'] = None
            else:
                email_dict['sender_reputation'] = None
            
            email_metadata.append(email_dict)
        
        self.conversational_rag.email_metadata = email_metadata
        response = await self.conversational_rag.chat(query, session_id, current_email_id)
        
        return response
    
    def get_email(self, email_id: str) -> Optional[EmailContext]:
        """Get complete email context"""
        return self.emails.get(email_id)
    
    def get_all_emails(self) -> List[EmailContext]:
        """Get all emails"""
        return self.email_list
    
    def search_emails(self, filters: Dict) -> List[EmailContext]:
        """Search emails with filters - Updated for Priority Ranges, Categories, and Spam"""
        results = self.email_list.copy()
        
        # 1. Spam Filtering (Default: Hide spam unless specifically requested)
        if 'is_spam' in filters:
             results = [e for e in results if e.is_spam == filters['is_spam']]
        else:
             # Default: Exclude spam for general views
             results = [e for e in results if not e.is_spam]
        
        # 2. Priority Range Filtering (High/Medium/Low from Sidebar)
        if 'priority' in filters:
            p_level = filters['priority'].lower()
            if p_level == 'high':
                results = [e for e in results if e.priority_score > 0.7]
            elif p_level == 'medium':
                results = [e for e in results if 0.4 <= e.priority_score <= 0.7]
            elif p_level == 'low':
                results = [e for e in results if e.priority_score < 0.4]

        # 3. Minimum Priority (Legacy/API usage)
        if 'min_priority' in filters:
            results = [e for e in results if e.priority_score >= filters['min_priority']]
        
        # 4. Sender Filtering
        if 'sender' in filters:
            sender_query = filters['sender'].lower()
            results = [e for e in results if sender_query in e.sender.lower()]
        
        # 5. Deadline Filtering
        if 'has_deadline' in filters and filters['has_deadline']:
            results = [e for e in results if e.has_deadline]
        
        # 6. Label Filtering
        if 'labels' in filters:
            required_labels = set(filters['labels'])
            results = [
                e for e in results 
                if required_labels.intersection(set(e.applied_labels))
            ]
        
        # 7. Starred Filtering
        if 'starred' in filters and filters['starred']:
            results = [e for e in results if e.starred]
        
        # 8. Category Filter (NEW)
        if 'category' in filters:
            category_query = filters['category'].lower()
            results = [e for e in results if e.category_label and e.category_label.lower() == category_query]
        
        # 9. Priority Label Filter (Specific ML label)
        if 'priority_label' in filters:
            priority_query = filters['priority_label'].lower()
            results = [e for e in results if e.priority_label and e.priority_label.lower() == priority_query]
        
        return results
    
    async def record_feedback(self, email_id: str, action: str, labels: List[str] = None):
        """Record user feedback and update all systems"""
        context = self.emails.get(email_id)
        if not context:
            return
        
        context.feedback_given = True
        
        if action == 'star':
            context.starred = True
        elif action == 'unstar':
            context.starred = False
        elif action == 'archive':
            context.archived = True
        elif action == 'spam':
            # Mark as spam but DO NOT DELETE from memory
            context.is_spam = True
        elif action == 'not_spam':
            # Unmark spam
            context.is_spam = False
        
        email_dict = {
            'id': context.email_id,
            'subject': context.subject,
            'sender': context.sender,
            'body': context.body
        }
        
        self.learning_engine.record_user_feedback(email_dict, action, labels)
        
        if context.sender_email in self.cache['sender_reputations']:
            del self.cache['sender_reputations'][context.sender_email]
        
        context.sender_reputation = self.db.query(SenderReputation).filter(
            SenderReputation.sender_email == context.sender_email
        ).first()
        
        self.cache['sender_reputations'][context.sender_email] = context.sender_reputation
    
    def get_system_stats(self) -> Dict:
        """Get complete system statistics with category info"""
        return {
            'emails': {
                'total': self.stats['total_emails'],
                'spam_filtered': self.stats['spam_filtered'],
                'with_deadlines': self.stats['deadlines_found'],
                'high_priority': len([e for e in self.email_list if e.priority_score > 0.7]),
                'starred': len([e for e in self.email_list if e.starred]),
                'categories': self.stats['categories']  # NEW
            },
            'learning': {
                'total_feedback': 0,
                'senders_tracked': len(self.cache['sender_reputations']),
                'labels_applied': self.stats['labels_applied']
            },
            'system': {
                'last_sync': self.stats['last_sync'].isoformat() if self.stats['last_sync'] else None,
                'cache_size': {
                    'sender_reputations': len(self.cache['sender_reputations']),
                    'recent_decisions': len(self.cache['recent_decisions'])
                },
                'ai_calls_saved': self.stats['ai_calls_saved']
            }
        }
    
    def _check_rate_limit(self):
        """Check if we can make an AI call (rate limiting)"""
        current_time = time.time()
        
        if current_time - self.rate_limit['minute_start'] > 60:
            self.rate_limit['requests_this_minute'] = 0
            self.rate_limit['minute_start'] = current_time
        
        if self.rate_limit['requests_this_minute'] >= 8:
            wait_time = 60 - (current_time - self.rate_limit['minute_start'])
            if wait_time > 0:
                print(f"⏳ Rate limit: waiting {wait_time:.1f}s...")
                time.sleep(wait_time)
                self.rate_limit['requests_this_minute'] = 0
                self.rate_limit['minute_start'] = time.time()
        
        time_since_last = current_time - self.rate_limit['last_request_time']
        if time_since_last < self.rate_limit['min_interval']:
            time.sleep(self.rate_limit['min_interval'] - time_since_last)
        
        self.rate_limit['last_request_time'] = time.time()
        self.rate_limit['requests_this_minute'] += 1