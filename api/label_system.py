"""
Fix Label Usage - Auto-apply labels to emails
"""
from datetime import datetime
from typing import List, Dict
from sqlalchemy.orm import Session
from api.dynamic_learning import DynamicLabel, UserFeedback

class AutoLabelSystem:
    """
    Automatically apply labels to emails
    This is why they show 0x - labels exist but aren't being applied!
    """
    
    def __init__(self, db: Session):
        self.db = db
    
    def auto_apply_labels(self, email: Dict) -> List[str]:
        """
        Automatically apply relevant labels to email
        """
        applied_labels = []
        
        # Get all learned labels
        labels = self.db.query(DynamicLabel).filter(
            DynamicLabel.confidence_score > 0.3
        ).all()
        
        email_text = f"{email.get('subject', '')} {email.get('body', '')}".lower()
        sender_domain = self._extract_domain(email.get('sender', ''))
        
        for label in labels:
            match_score = self._calculate_label_match(
                email_text, 
                sender_domain, 
                label
            )
            
            if match_score > 0.6:  # 60% match threshold
                applied_labels.append(label.label_name)
                
                # Update usage count
                label.usage_count += 1
                label.last_used = datetime.now()
        
        self.db.commit()
        
        # Also apply context-based labels
        contextual_labels = self._apply_contextual_labels(email)
        applied_labels.extend(contextual_labels)
        
        return list(set(applied_labels))  # Remove duplicates
    
    def _calculate_label_match(
        self, 
        email_text: str, 
        sender_domain: str, 
        label: DynamicLabel
    ) -> float:
        """
        Calculate how well email matches label
        """
        score = 0.0
        
        # Check keyword patterns
        if label.keyword_patterns:
            keywords = label.keyword_patterns
            matches = sum(1 for kw in keywords if kw.lower() in email_text)
            score += (matches / len(keywords)) * 0.6
        
        # Check sender patterns
        if label.sender_patterns and sender_domain in label.sender_patterns:
            score += 0.4
        
        return min(1.0, score)
    
    def _apply_contextual_labels(self, email: Dict) -> List[str]:
        """
        Apply labels based on email context
        """
        labels = []
        text = f"{email.get('subject', '')} {email.get('body', '')}".lower()
        
        # Internship
        if any(kw in text for kw in ['internship', 'intern position', 'summer intern']):
            labels.append('Internship')
            self._create_label_if_not_exists('Internship', 'Internship opportunities and applications')
        
        # Job Alert
        if any(kw in text for kw in ['job opening', 'job alert', 'career opportunity', 'hiring']):
            labels.append('Job Alert')
            self._create_label_if_not_exists('Job Alert', 'Job postings and career opportunities')
        
        # Recruitment
        if any(kw in text for kw in ['recruitment', 'interview', 'recruiter', 'candidate']):
            labels.append('Recruitment')
            self._create_label_if_not_exists('Recruitment', 'Recruitment and interview related')
        
        # Opportunity
        if any(kw in text for kw in ['opportunity', 'apply now', 'application']):
            labels.append('Opportunity')
            self._create_label_if_not_exists('Opportunity', 'Various opportunities')
        
        # Promotion
        if any(kw in text for kw in ['discount', 'sale', 'offer', 'deal', 'promo']):
            labels.append('Promotion')
            self._create_label_if_not_exists('Promotion', 'Promotional offers and discounts')
        
        # Free Trial
        if any(kw in text for kw in ['free trial', 'try free', 'trial period']):
            labels.append('Free Trial')
            self._create_label_if_not_exists('Free Trial', 'Free trial offers')
        
        # Competition
        if any(kw in text for kw in ['competition', 'contest', 'hackathon', 'challenge']):
            labels.append('Competition wrap-up')
            self._create_label_if_not_exists('Competition wrap-up', 'Competitions and contests')
        
        # Student Deals
        if any(kw in text for kw in ['student discount', 'student offer', 'edu discount']):
            labels.append('Student Deals')
            self._create_label_if_not_exists('Student Deals', 'Student exclusive offers')
        
        # Registration
        if any(kw in text for kw in ['register', 'registration', 'sign up', 'enroll']):
            labels.append('Registration')
            self._create_label_if_not_exists('Registration', 'Registration and enrollment')
        
        # Advice
        if any(kw in text for kw in ['advice', 'tips', 'guide', 'how to']):
            labels.append('Advice')
            self._create_label_if_not_exists('Advice', 'Advice and tips')
        
        return labels
    
    def _create_label_if_not_exists(self, label_name: str, description: str):
        """Create label if it doesn't exist and increment usage"""
        from datetime import datetime
        
        label = self.db.query(DynamicLabel).filter(
            DynamicLabel.label_name == label_name
        ).first()
        
        if not label:
            label = DynamicLabel(
                label_name=label_name,
                description=description,
                ai_generated=False,
                usage_count=1,
                confidence_score=0.7,
                created_at=datetime.now(),
                last_used=datetime.now()
            )
            self.db.add(label)
        else:
            label.usage_count += 1
            label.last_used = datetime.now()
        
        self.db.commit()
    
    def get_label_statistics(self) -> Dict:
        """Get actual label usage statistics"""
        labels = self.db.query(DynamicLabel).all()
        
        stats = {
            'total_labels': len(labels),
            'labels_with_usage': len([l for l in labels if l.usage_count > 0]),
            'most_used': [],
            'never_used': [],
            'total_usage': sum(l.usage_count for l in labels)
        }
        
        # Most used labels
        most_used = sorted(labels, key=lambda l: l.usage_count, reverse=True)[:10]
        stats['most_used'] = [
            {
                'name': l.label_name,
                'count': l.usage_count,
                'confidence': l.confidence_score,
                'last_used': l.last_used.isoformat() if l.last_used else None
            }
            for l in most_used if l.usage_count > 0
        ]
        
        # Never used labels
        never_used = [l for l in labels if l.usage_count == 0]
        stats['never_used'] = [l.label_name for l in never_used]
        
        return stats
    
    def _extract_domain(self, sender: str) -> str:
        """Extract domain from sender"""
        import re
        match = re.search(r'@([\w\.-]+)', sender)
        return match.group(1) if match else 'unknown'