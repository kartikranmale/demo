"""
Fixed Deadline Analyzer - Context-Aware & Query-Specific
- Analyzes plain text (not HTML)
- Semantic understanding using AI
- Returns only relevant deadlines for specific queries
"""
import re
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from dataclasses import dataclass
import dateparser
import google.generativeai as genai
from googleapiclient.discovery import build
from bs4 import BeautifulSoup

@dataclass
class Deadline:
    """Structured deadline information"""
    description: str
    date: datetime
    is_past: bool
    confidence: float
    source_text: str
    time_until: str
    is_today: bool
    is_this_week: bool
    context: str  # NEW: Surrounding text for context

class SmartDeadlineAnalyzer:
    """AI-powered deadline analyzer with semantic understanding"""
    
    def __init__(self, gemini_model):
        self.model = gemini_model
        self.cache = {}
    
    def clean_html_to_text(self, html_body: str) -> str:
        """Convert HTML to clean plain text - NEW METHOD"""
        if not html_body or not isinstance(html_body, str):
            return ""
        
        try:
            # Remove HTML tags using BeautifulSoup
            soup = BeautifulSoup(html_body, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            # Get text
            text = soup.get_text()
            
            # Clean up whitespace
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = ' '.join(chunk for chunk in chunks if chunk)
            
            return text
        except Exception as e:
            print(f"[HTML Cleaning] Error: {e}")
            # Fallback: simple regex
            text = re.sub('<[^<]+?>', '', html_body)
            return re.sub(r'\s+', ' ', text).strip()
    
    async def analyze_email_for_deadlines(
        self, 
        email: Dict, 
        specific_query: Optional[str] = None  # NEW PARAMETER
    ) -> List[Deadline]:
        """
        Analyze email for deadlines with optional query filtering
        
        Args:
            email: Email dictionary
            specific_query: Optional query like "when is N queen assignment due"
        """
        subject = email.get('subject', '')
        
        # CHANGED: Clean HTML body to plain text
        html_body = email.get('html_body', '') or email.get('body', '')
        plain_body = self.clean_html_to_text(html_body)
        
        # Fallback to body if html_body not available
        if not plain_body:
            plain_body = email.get('body', '')
        
        email_text = f"Subject: {subject}\n\n{plain_body}"
        
        # CHANGED: Use AI to extract deadlines with context
        deadlines = await self._ai_extract_deadlines_semantic(
            subject, 
            plain_body,  # Use plain text, not HTML
            specific_query  # Pass query
        )
        
        return deadlines
    
    async def _ai_extract_deadlines_semantic(
        self, 
        subject: str, 
        body: str, 
        specific_query: Optional[str] = None  # NEW PARAMETER
    ) -> List[Deadline]:
        """
        Use AI to semantically extract deadlines - COMPLETELY REWRITTEN
        """
        current_date = datetime.now().strftime('%B %d, %Y')
        
        # CHANGED: Build context-aware prompt based on query type
        if specific_query:
            prompt = f"""Current date: {current_date}

Subject: {subject[:300]}
Body: {body[:2000]}

User Query: "{specific_query}"

Task: Find ONLY the deadline that matches the user's query. Extract:
1. What is due (description matching query keywords)
2. The exact date (parse correctly - "31 oct" means October 31, 2025)
3. Context (the sentence mentioning this deadline)

Return JSON:
{{
    "description": "specific item name from query",
    "date": "YYYY-MM-DD",
    "time": "HH:MM" (if mentioned, else "23:59"),
    "context": "relevant sentence mentioning this deadline",
    "confidence": 0.95
}}

If no matching deadline found, return: {{"found": false}}"""
        else:
            prompt = f"""Current date: {current_date}

Subject: {subject[:300]}
Body: {body[:2000]}

Task: Extract ALL future deadlines/due dates from this email. For each deadline:
1. What is due (assignment name, task, etc.)
2. Exact date (parse correctly - "31 oct" = 2025-10-31, "Nov 15" = 2025-11-15)
3. Context sentence where it was mentioned

Return JSON array:
[{{
    "description": "Assignment Name",
    "date": "YYYY-MM-DD",
    "time": "HH:MM",
    "context": "sentence mentioning it",
    "confidence": 0.9
}}]

Only include FUTURE deadlines (after {current_date}). Empty array if none: []"""
        
        try:
            response = self.model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.1,  # Low temperature for accuracy
                    max_output_tokens=500
                )
            )
            
            text = self._extract_text(response)
            
            # Parse JSON response
            import json
            json_match = re.search(r'\{.*\}|\[.*\]', text, re.DOTALL)
            
            if not json_match:
                return []
            
            data = json.loads(json_match.group())
            
            # CHANGED: Handle single query case
            if isinstance(data, dict):
                if data.get('found') == False:
                    return []
                data = [data]
            
            # Convert to Deadline objects
            deadlines = []
            now = datetime.now()
            
            # In _ai_extract_deadlines_semantic method, around line 150:

            for item in data:
                try:
                    date_str = item.get('date')
                    time_str = item.get('time', '23:59')
                    
                    if not date_str:
                        continue
                    
                    # FIX: Handle missing or invalid time
                    if not time_str or time_str == 'None' or not time_str.strip():
                        time_str = '23:59'
                    
                    # Parse date
                    try:
                        deadline_date = datetime.strptime(
                            f"{date_str} {time_str}", 
                            '%Y-%m-%d %H:%M'
                        )
                    except ValueError:
                        # Try without time
                        deadline_date = datetime.strptime(date_str, '%Y-%m-%d')
                        deadline_date = deadline_date.replace(hour=23, minute=59)
                    
                    # Skip past deadlines (unless today)
                    if deadline_date.date() < now.date():
                        continue
                    
                    # ... rest of code
                    
                    # Calculate time details
                    is_past = deadline_date < now
                    is_today = deadline_date.date() == now.date()
                    is_this_week = deadline_date.date() <= (now + timedelta(days=7)).date()
                    time_until = self._format_time_delta(deadline_date - now)
                    
                    deadlines.append(Deadline(
                        description=item.get('description', 'Deadline'),
                        date=deadline_date,
                        is_past=is_past,
                        confidence=float(item.get('confidence', 0.8)),
                        source_text=date_str,
                        time_until=time_until,
                        is_today=is_today,
                        is_this_week=is_this_week,
                        context=item.get('context', '')[:200]  # NEW FIELD
                    ))
                    
                except Exception as e:
                    print(f"[Deadline Parse] Error parsing deadline: {e}")
                    continue
            
            return sorted(deadlines, key=lambda d: d.date)
            
        except Exception as e:
            print(f"[AI Deadline] Error: {e}")
            return []
    
    def _format_time_delta(self, delta: timedelta) -> str:
        """Format time delta in human-readable form"""
        total_seconds = delta.total_seconds()
        
        if total_seconds < 0:
            return "Overdue"
        
        days = delta.days
        hours = delta.seconds // 3600
        
        if days == 0:
            if hours == 0:
                return "Due today (less than 1 hour)"
            return f"In {hours} hour{'s' if hours > 1 else ''}"
        elif days == 1:
            return "Tomorrow"
        elif days < 7:
            return f"In {days} days"
        elif days < 30:
            weeks = days // 7
            return f"In {weeks} week{'s' if weeks > 1 else ''}"
        else:
            months = days // 30
            return f"In {months} month{'s' if months > 1 else ''}"
    
    def _extract_text(self, response) -> str:
        """Extract text from Gemini response"""
        try:
            if hasattr(response, 'text'):
                return response.text.strip()
            if hasattr(response, 'candidates') and response.candidates:
                parts = response.candidates[0].content.parts
                return ''.join([p.text for p in parts if hasattr(p, 'text')]).strip()
        except:
            pass
        return ""
    
    def query_deadlines_by_timeframe(self, deadlines: List[Deadline], query: str) -> List[Deadline]:
        """Filter deadlines based on query"""
        query_lower = query.lower()
        
        if 'today' in query_lower:
            return [d for d in deadlines if d.is_today]
        elif 'this week' in query_lower or 'week' in query_lower:
            return [d for d in deadlines if d.is_this_week]
        elif 'tomorrow' in query_lower:
            tomorrow = (datetime.now() + timedelta(days=1)).date()
            return [d for d in deadlines if d.date.date() == tomorrow]
        elif 'overdue' in query_lower:
            return [d for d in deadlines if d.is_past]
        else:
            return deadlines

# ============================================================================
# GOOGLE CALENDAR INTEGRATION (Keep existing CalendarIntegration class)
# ============================================================================

class CalendarIntegration:
    """Integrate deadlines with Google Calendar"""
    
    def __init__(self, credentials):
        self.service = build('calendar', 'v3', credentials=credentials)
    
    def create_deadline_event(self, deadline: Deadline, email_data: Dict) -> Dict:
        """Create calendar event for deadline"""
        try:
            event = {
                'summary': deadline.description,
                'description': f"From email: {email_data.get('subject', '')}\nSender: {email_data.get('sender', '')}\n\nContext: {deadline.context}",
                'start': {
                    'dateTime': deadline.date.isoformat(),
                    'timeZone': 'UTC',
                },
                'end': {
                    'dateTime': (deadline.date + timedelta(hours=1)).isoformat(),
                    'timeZone': 'UTC',
                },
                'reminders': {
                    'useDefault': False,
                    'overrides': [
                        {'method': 'email', 'minutes': 24 * 60},
                        {'method': 'popup', 'minutes': 60},
                    ],
                },
            }
            
            created_event = self.service.events().insert(
                calendarId='primary',
                body=event
            ).execute()
            
            return {
                'status': 'success',
                'event_id': created_event.get('id'),
                'link': created_event.get('htmlLink')
            }
        except Exception as e:
            print(f"[Calendar] Error creating event: {e}")
            return {'status': 'error', 'message': str(e)}
    
    def batch_create_deadlines(self, deadlines: List[tuple]) -> List[Dict]:
        """Create multiple deadline events"""
        results = []
        for deadline, email_data in deadlines:
            result = self.create_deadline_event(deadline, email_data)
            results.append({
                'deadline': deadline.description,
                'date': deadline.date.isoformat(),
                **result
            })
        return results
    
    def get_upcoming_calendar_events(self, days: int = 7) -> List[Dict]:
        """Get upcoming events from calendar"""
        try:
            now = datetime.now().isoformat() + 'Z'
            future = (datetime.now() + timedelta(days=days)).isoformat() + 'Z'
            
            events_result = self.service.events().list(
                calendarId='primary',
                timeMin=now,
                timeMax=future,
                singleEvents=True,
                orderBy='startTime'
            ).execute()
            
            events = events_result.get('items', [])
            
            return [{
                'id': event['id'],
                'summary': event.get('summary', 'No title'),
                'start': event['start'].get('dateTime', event['start'].get('date')),
                'link': event.get('htmlLink')
            } for event in events]
        except Exception as e:
            print(f"[Calendar] Error fetching events: {e}")
            return []