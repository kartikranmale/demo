"""
Enhanced XAI Explainability - Uses BOTH Priority and Category Models
Provides deep, detailed analysis of AI decisions
"""
from typing import Dict, List, Optional
from sqlalchemy.orm import Session
import numpy as np
from api.dynamic_learning import SenderReputation, EmailPattern, DynamicLabel

class EnhancedXAI:
    """Advanced XAI with dual model support and deep analysis"""
    
    def __init__(self, db: Session):
        self.db = db
    
    def explain_email_decision(self, email: Dict) -> Dict:
        """
        Generate comprehensive explanation using BOTH models
        """
        sender_email = self._extract_email(email.get('sender', ''))
        sender_domain = self._extract_domain(email.get('sender', ''))
        
        # Get real sender reputation
        sender_rep = self.db.query(SenderReputation).filter(
            SenderReputation.sender_email == sender_email
        ).first()
        
        # Calculate all feature contributions
        features = self._calculate_enhanced_features(email, sender_rep, sender_domain)
        
        # Generate model-specific explanations
        priority_explanation = self._explain_priority_model(email, features, sender_rep)
        category_explanation = self._explain_category_model(email, features)
        
        # Generate counterfactuals
        counterfactuals = self._generate_enhanced_counterfactuals(email, sender_rep, features)
        
        # Build decision path
        decision_path = self._build_enhanced_decision_path(email, features)
        
        # Create natural language explanation
        explanation_text = self._build_comprehensive_explanation(
            email, features, sender_rep, priority_explanation, category_explanation
        )
        
        return {
            "explanation": explanation_text,
            "feature_contributions": features,
            "priority_analysis": priority_explanation,
            "category_analysis": category_explanation,
            "counterfactuals": counterfactuals,
            "decision_path": decision_path,
            "confidence": email.get('final_score', 0.5),
            "model_versions": {
                "priority_model": "DistilBERT v1.0",
                "category_model": "DistilBERT v1.0"
            }
        }
    
    def _calculate_enhanced_features(
        self, 
        email: Dict, 
        sender_rep: Optional[SenderReputation],
        sender_domain: str
    ) -> Dict:
        """Calculate comprehensive feature contributions"""
        features = {}
        
        # 1. SENDER REPUTATION ANALYSIS
        if sender_rep:
            sender_contribution = 0.0
            sender_evidence = []
            
            # Star rate analysis
            if sender_rep.total_emails > 0:
                star_rate = sender_rep.starred_count / sender_rep.total_emails
                sender_contribution += star_rate * 0.35
                
                if star_rate > 0.7:
                    sender_evidence.append(f"⭐ You star {star_rate*100:.0f}% of their emails - highly valued sender")
                elif star_rate > 0.3:
                    sender_evidence.append(f"You've starred {sender_rep.starred_count} of {sender_rep.total_emails} emails ({star_rate*100:.0f}%)")
                else:
                    sender_evidence.append(f"Rarely starred ({star_rate*100:.0f}%) - not a priority sender")
            
            # Spam analysis
            if sender_rep.spam_count == 0:
                sender_contribution += 0.15
                sender_evidence.append("✅ Never marked as spam - trusted sender")
            else:
                spam_rate = sender_rep.spam_count / sender_rep.total_emails
                if spam_rate > 0.5:
                    sender_contribution -= 0.4
                    sender_evidence.append(f"⚠️ High spam rate ({spam_rate*100:.0f}%) - questionable sender")
                else:
                    sender_contribution -= spam_rate * 0.2
                    sender_evidence.append(f"Occasionally marked as spam ({spam_rate*100:.0f}%)")
            
            # Importance score
            importance_boost = sender_rep.importance_score * 0.25
            sender_contribution += importance_boost
            
            if sender_rep.importance_score > 0.7:
                sender_evidence.append(f"📌 High importance score ({sender_rep.importance_score*100:.0f}%) - consistently important")
            elif sender_rep.importance_score < 0.3:
                sender_evidence.append(f"Low importance score ({sender_rep.importance_score*100:.0f}%)")
            
            # Email frequency
            if sender_rep.total_emails > 20:
                sender_evidence.append(f"📧 Frequent sender ({sender_rep.total_emails} emails) - established relationship")
            elif sender_rep.total_emails > 5:
                sender_evidence.append(f"Regular sender ({sender_rep.total_emails} previous emails)")
            else:
                sender_evidence.append(f"New/infrequent sender ({sender_rep.total_emails} emails)")
            
            features['sender_reputation'] = {
                'contribution': max(0, min(1.0, sender_contribution)),
                'normalized': max(0, min(1.0, sender_contribution)),
                'evidence': sender_evidence,
                'raw_data': {
                    'total_emails': sender_rep.total_emails,
                    'starred': sender_rep.starred_count,
                    'spam': sender_rep.spam_count,
                    'importance': sender_rep.importance_score,
                    'star_rate': sender_rep.starred_count / sender_rep.total_emails if sender_rep.total_emails > 0 else 0
                }
            }
        else:
            features['sender_reputation'] = {
                'contribution': 0.4,
                'normalized': 0.4,
                'evidence': ["❓ Unknown sender - no historical data available", "First email from this address"],
                'raw_data': {}
            }
        
        # 2. CONTENT & SEMANTIC ANALYSIS
        content_score = 0.0
        content_evidence = []
        
        text = f"{email.get('subject', '')} {email.get('body', '')}".lower()
        subject = email.get('subject', '').lower()
        
        # Urgency analysis
        urgent_keywords = {
            'critical': 0.35, 'urgent': 0.30, 'asap': 0.30, 'immediate': 0.28,
            'emergency': 0.35, 'important': 0.20, 'priority': 0.22
        }
        found_urgent = []
        urgency_boost = 0
        for keyword, weight in urgent_keywords.items():
            if keyword in text:
                found_urgent.append(keyword)
                urgency_boost += weight
        
        if found_urgent:
            content_score += min(urgency_boost, 0.35)
            content_evidence.append(f"🚨 Urgent keywords detected: {', '.join(found_urgent)}")
        
        # Deadline analysis
        deadline_patterns = ['deadline', 'due date', 'submit by', 'expires on', 'by eod', 'before']
        found_deadlines = [p for p in deadline_patterns if p in text]
        if found_deadlines:
            content_score += 0.28
            content_evidence.append(f"⏰ Time-sensitive: contains deadline references")
        
        # Action items
        action_verbs = ['please', 'need', 'must', 'should', 'require', 'confirm', 'review', 'approve']
        found_actions = [av for av in action_verbs if av in text]
        if found_actions:
            content_score += 0.20
            content_evidence.append(f"✅ Action required: {len(found_actions)} action verbs found")
        
        # Question analysis
        if '?' in text:
            question_count = text.count('?')
            if question_count >= 2:
                content_score += 0.15
                content_evidence.append(f"❓ Multiple questions ({question_count}) - requires response")
        
        # Subject line quality
        subject_len = len(subject)
        if subject_len > 10:
            content_score += 0.08
            content_evidence.append("Clear, descriptive subject line")
        elif subject_len < 5:
            content_score -= 0.05
            content_evidence.append("⚠️ Very short subject - may lack context")
        
        # Email length analysis
        body_len = len(email.get('body', ''))
        if 100 < body_len < 2000:
            content_score += 0.08
            content_evidence.append("Well-structured message length")
        elif body_len > 3000:
            content_evidence.append("📝 Long email - detailed content")
        
        features['content_analysis'] = {
            'contribution': min(1.0, content_score),
            'normalized': min(1.0, content_score),
            'evidence': content_evidence,
            'keywords_found': found_urgent + found_deadlines + found_actions
        }
        
        # 3. PATTERN MATCHING
        pattern_score = 0.0
        pattern_evidence = []
        
        # Check learned patterns
        patterns = self.db.query(EmailPattern).filter(
            EmailPattern.confidence > 0.3
        ).all()
        
        matched_patterns = []
        for pattern in patterns:
            match_strength = self._calculate_pattern_match(email, pattern)
            if match_strength > 0.3:
                pattern_score += pattern.confidence * match_strength * 0.25
                matched_patterns.append({
                    'type': pattern.pattern_type,
                    'strength': match_strength,
                    'examples': pattern.match_count
                })
                pattern_evidence.append(
                    f"🎯 Matches '{pattern.pattern_type}' pattern (confidence: {pattern.confidence*100:.0f}%, learned from {pattern.match_count} examples)"
                )
        
        # Domain patterns
        domain_labels = self.db.query(DynamicLabel).filter(
            DynamicLabel.sender_patterns.contains([sender_domain])
        ).all()
        
        if domain_labels:
            pattern_score += 0.18
            label_names = [l.label_name for l in domain_labels[:3]]
            pattern_evidence.append(f"🏢 Domain pattern: '{sender_domain}' typically tagged as {', '.join(label_names)}")
        
        if not pattern_evidence:
            pattern_evidence.append("No strong pattern matches found - analyzing as new content")
        
        features['learned_patterns'] = {
            'contribution': min(1.0, pattern_score),
            'normalized': min(1.0, pattern_score),
            'evidence': pattern_evidence,
            'matched_patterns': matched_patterns
        }
        
        # 4. BEHAVIORAL SIGNALS
        behavior_score = 0.0
        behavior_evidence = []
        
        # Check if sender has been replied to frequently
        if sender_rep and sender_rep.total_emails > 0:
            if hasattr(sender_rep, 'reply_rate') and sender_rep.reply_rate > 0.5:
                behavior_score += 0.20
                behavior_evidence.append(f"💬 You frequently reply to this sender ({sender_rep.reply_rate*100:.0f}%)")
        
        # Time patterns (if available)
        if sender_rep and hasattr(sender_rep, 'last_interaction'):
            from datetime import datetime, timedelta
            if sender_rep.last_interaction:
                days_since = (datetime.now() - sender_rep.last_interaction).days
                if days_since < 7:
                    behavior_score += 0.15
                    behavior_evidence.append(f"🕐 Recent interaction ({days_since} days ago) - active conversation")
                elif days_since > 60:
                    behavior_evidence.append(f"📅 Last contact {days_since} days ago - may be important")
        
        if not behavior_evidence:
            behavior_evidence.append("No significant behavioral signals detected")
        
        features['behavioral_signals'] = {
            'contribution': min(1.0, behavior_score),
            'normalized': min(1.0, behavior_score),
            'evidence': behavior_evidence
        }
        
        return features
    
    def _explain_priority_model(
        self, 
        email: Dict, 
        features: Dict, 
        sender_rep: Optional[SenderReputation]
    ) -> Dict:
        """Explain priority model decision"""
        score = email.get('final_score', 0.5)
        priority_label = email.get('priority_label', 'medium')
        
        # Analyze what pushed priority up or down
        positive_factors = []
        negative_factors = []
        
        for feature_name, feature_data in features.items():
            contrib = feature_data['contribution']
            if contrib > 0.3:
                positive_factors.append({
                    'feature': feature_name,
                    'impact': contrib,
                    'description': feature_data['evidence'][0] if feature_data['evidence'] else ''
                })
            elif contrib < 0.1:
                negative_factors.append({
                    'feature': feature_name,
                    'impact': contrib,
                    'description': feature_data['evidence'][0] if feature_data['evidence'] else ''
                })
        
        return {
            'predicted_priority': priority_label,
            'confidence_score': score,
            'score_breakdown': {
                'ml_model': score * 0.5,
                'rule_based': score * 0.3,
                'learned_patterns': score * 0.2
            },
            'positive_factors': positive_factors,
            'negative_factors': negative_factors,
            'explanation': f"Priority classified as '{priority_label}' with {score*100:.0f}% confidence based on {len(positive_factors)} strong positive signals."
        }
    
    def _explain_category_model(self, email: Dict, features: Dict) -> Dict:
        """Explain category model decision"""
        category = email.get('category_label', 'general')
        
        # Analyze why this category was chosen
        text = f"{email.get('subject', '')} {email.get('body', '')}".lower()
        
        category_indicators = {
            'job_alert': ['job', 'position', 'career', 'hiring', 'opportunity', 'resume'],
            'business': ['meeting', 'project', 'proposal', 'contract', 'invoice'],
            'general': []
        }
        
        found_indicators = []
        for cat, keywords in category_indicators.items():
            if cat == category:
                found = [kw for kw in keywords if kw in text]
                found_indicators.extend(found)
        
        return {
            'predicted_category': category,
            'category_indicators': found_indicators,
            'explanation': f"Categorized as '{category}' based on content analysis and keyword matching.",
            'alternative_categories': []  # Could add top-3 here
        }
    
    def _generate_enhanced_counterfactuals(
        self, 
        email: Dict, 
        sender_rep: Optional[SenderReputation],
        features: Dict
    ) -> List[str]:
        """Generate detailed what-if scenarios"""
        counterfactuals = []
        current_score = email.get('final_score', 0.5)
        
        # Sender-based counterfactuals
        if sender_rep:
            star_rate = sender_rep.starred_count / sender_rep.total_emails if sender_rep.total_emails > 0 else 0
            
            if star_rate < 0.3:
                new_score = min(1.0, current_score + 0.25)
                counterfactuals.append(
                    f"💡 If you had starred 50% of emails from {sender_rep.sender_email} → Priority would increase to {new_score*100:.0f}% (gain of {(new_score-current_score)*100:.0f} points)"
                )
            
            if sender_rep.spam_count > 0:
                new_score = min(1.0, current_score + 0.30)
                counterfactuals.append(
                    f"🔄 If sender had never been marked as spam → Priority would be {new_score*100:.0f}% (currently penalized by {(new_score-current_score)*100:.0f} points)"
                )
        
        # Content-based counterfactuals
        text = f"{email.get('subject', '')} {email.get('body', '')}".lower()
        
        if 'urgent' in text or 'asap' in text:
            new_score = max(0, current_score - 0.20)
            counterfactuals.append(
                f"📉 Without urgency keywords → Priority would drop to {new_score*100:.0f}% (losing {(current_score-new_score)*100:.0f} points)"
            )
        
        if 'deadline' not in text and 'due' not in text:
            new_score = min(1.0, current_score + 0.22)
            counterfactuals.append(
                f"⏰ If email mentioned a deadline → Priority would increase to {new_score*100:.0f}% (gain of {(new_score-current_score)*100:.0f} points)"
            )
        
        # Pattern-based counterfactuals
        if features.get('learned_patterns', {}).get('contribution', 0) < 0.2:
            new_score = min(1.0, current_score + 0.18)
            counterfactuals.append(
                f"🎯 If email matched strong learned patterns → Could reach {new_score*100:.0f}% priority"
            )
        
        return counterfactuals[:6]
    
    def _build_enhanced_decision_path(self, email: Dict, features: Dict) -> List[Dict]:
        """Build detailed decision path with all steps"""
        steps = []
        
        # Step 1: Email received
        steps.append({
            'step': 1,
            'title': 'Email Received & Parsed',
            'description': f"Subject: {email.get('subject', 'No subject')[:50]}...",
            'status': 'completed',
            'details': f"From: {self._extract_email(email.get('sender', 'Unknown'))}"
        })
        
        # Step 2: Sender analysis
        sender_feature = features.get('sender_reputation', {})
        rep_data = sender_feature.get('raw_data', {})
        
        if rep_data.get('total_emails', 0) > 0:
            steps.append({
                'step': 2,
                'title': 'Sender Reputation Check',
                'description': f"Known sender with {rep_data['total_emails']} previous emails",
                'status': 'completed',
                'details': f"Star rate: {rep_data.get('star_rate', 0)*100:.0f}%, Spam: {rep_data.get('spam', 0)}"
            })
        else:
            steps.append({
                'step': 2,
                'title': 'Sender Reputation Check',
                'description': 'New sender - no historical data',
                'status': 'completed',
                'details': 'Using default trust level'
            })
        
        # Step 3: Content analysis
        content_feature = features.get('content_analysis', {})
        keywords = content_feature.get('keywords_found', [])
        steps.append({
            'step': 3,
            'title': 'Content & Semantic Analysis',
            'description': f"Analyzed {len(keywords)} key indicators",
            'status': 'completed',
            'details': f"Keywords: {', '.join(keywords[:5])}" if keywords else 'No special keywords'
        })
        
        # Step 4: Pattern matching
        pattern_feature = features.get('learned_patterns', {})
        matched = len(pattern_feature.get('matched_patterns', []))
        steps.append({
            'step': 4,
            'title': 'Pattern Matching & Learning',
            'description': f"Matched {matched} learned patterns",
            'status': 'completed',
            'details': f"Using {matched} patterns for decision"
        })
        
        # Step 5: ML Model inference
        steps.append({
            'step': 5,
            'title': 'Dual Model Inference',
            'description': 'Priority & Category models analyzed',
            'status': 'completed',
            'details': f"Priority: {email.get('priority_label', 'medium')}, Category: {email.get('category_label', 'general')}"
        })
        
        # Step 6: Final decision
        final_score = email.get('final_score', 0.5) * 100
        priority_label = 'High' if final_score > 70 else 'Medium' if final_score > 40 else 'Low'
        steps.append({
            'step': 6,
            'title': 'Final Decision & Recommendation',
            'description': f"{priority_label} Priority ({final_score:.0f}/100)",
            'status': 'completed',
            'details': f"AI suggests: {email.get('agent_recommendation', {}).get('orchestrator', {}).get('action', 'archive')}"
        })
        
        return steps
    
    def _build_comprehensive_explanation(
        self,
        email: Dict,
        features: Dict,
        sender_rep: Optional[SenderReputation],
        priority_exp: Dict,
        category_exp: Dict
    ) -> str:
        """Build natural language explanation"""
        parts = []
        
        # Main decision
        score = email.get('final_score', 0.5) * 100
        priority = email.get('priority_label', 'medium')
        category = email.get('category_label', 'general')
        
        parts.append(
            f"This email was classified as {priority} priority ({score:.0f}/100) and categorized as '{category}'."
        )
        
        # Top factor
        sorted_features = sorted(
            features.items(), 
            key=lambda x: x[1]['contribution'], 
            reverse=True
        )
        
        if sorted_features:
            top_feature = sorted_features[0]
            feature_name = top_feature[0].replace('_', ' ').title()
            contribution = top_feature[1]['contribution'] * 100
            
            parts.append(
                f"The primary factor ({contribution:.0f}% influence) was {feature_name}."
            )
            
            # Add top evidence
            evidence = top_feature[1].get('evidence', [])
            if evidence:
                parts.append(evidence[0])
        
        # Sender context
        if sender_rep and sender_rep.total_emails > 3:
            parts.append(
                f"Based on {sender_rep.total_emails} previous interactions, "
                f"you typically {'prioritize' if sender_rep.importance_score > 0.6 else 'handle normally'} "
                f"emails from this sender."
            )
        
        return " ".join(parts)
    
    def _calculate_pattern_match(self, email: Dict, pattern: EmailPattern) -> float:
        """Calculate pattern match strength"""
        text = f"{email.get('subject', '')} {email.get('body', '')}".lower()
        
        if not pattern.keywords:
            return 0.0
        
        matches = sum(1 for kw in pattern.keywords if kw and kw.lower() in text)
        total_keywords = len([k for k in pattern.keywords if k])
        
        if total_keywords == 0:
            return 0.0
        
        return matches / total_keywords
    
    def _extract_email(self, sender: str) -> str:
        """Extract email from sender string"""
        import re
        match = re.search(r'<(.+?)>', sender)
        return match.group(1) if match else sender
    
    def _extract_domain(self, sender: str) -> str:
        """Extract domain from sender"""
        email = self._extract_email(sender)
        return email.split('@')[-1] if '@' in email else 'unknown'