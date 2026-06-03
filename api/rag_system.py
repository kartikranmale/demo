"""
ChatGPT-like Conversational RAG System
- Understands natural language queries
- Multi-turn conversations
- Context-aware responses
- General questions + email-specific queries
"""
import re
from datetime import datetime
from typing import Dict, List, Optional
from dataclasses import dataclass
import google.generativeai as genai   

@dataclass
class ConversationContext:
    """Maintain conversation context"""
    messages: List[Dict]
    current_email_id: Optional[str]
    user_preferences: Dict
    session_start: datetime

class ConversationalRAG:
    """ChatGPT-style conversational system for emails"""
    
    def __init__(self, gemini_model, deadline_analyzer, vector_store, email_metadata):
        self.model = gemini_model
        self.deadline_analyzer = deadline_analyzer
        self.vector_store = vector_store
        self.email_metadata = email_metadata
        self.contexts = {}  # session_id -> context
    
    async def chat(self, query: str, session_id: str = "default", 
                   current_email_id: Optional[str] = None) -> Dict:
        """
        Handle any type of query - general questions or email-specific
        Returns conversational response like ChatGPT
        """
        # Get or create conversation context
        if session_id not in self.contexts:
            self.contexts[session_id] = ConversationContext(
                messages=[],
                current_email_id=current_email_id,
                user_preferences={},
                session_start=datetime.now()
            )
        
        context = self.contexts[session_id]
        context.messages.append({"role": "user", "content": query})
        
        # Update current email if provided
        if current_email_id:
            context.current_email_id = current_email_id
        
        # Analyze query intent
        intent = self._analyze_query_intent(query, context)
        
        # Route to appropriate handler
        if intent['type'] == 'general':
            response = await self._handle_general_query(query, context, intent)
        elif intent['type'] == 'email_search':
            response = await self._handle_email_search(query, context, intent)
        elif intent['type'] == 'deadline':
            response = await self._handle_deadline_query(query, context, intent)
        elif intent['type'] == 'count':
            response = await self._handle_count_query(query, context, intent)
        elif intent['type'] == 'summary':
            response = await self._handle_summary_query(query, context, intent)
        elif intent['type'] == 'action':
            response = await self._handle_action_query(query, context, intent)
        else:
            response = await self._handle_conversational(query, context)
        
        # Add to conversation history
        context.messages.append({"role": "assistant", "content": response['answer']})
        
        return response
    
    def _analyze_query_intent(self, query: str, context: ConversationContext) -> Dict:
        """Analyze what the user is asking for"""
        query_lower = query.lower()
        
        intent = {
            'type': 'general',
            'parameters': {},
            'needs_email_data': False
        }
        
        # Deadline queries
        if any(word in query_lower for word in ['deadline', 'due date', 'due by', 'submission']):
            intent['type'] = 'deadline'
            intent['needs_email_data'] = True
            
            # Check timeframe
            if 'today' in query_lower:
                intent['parameters']['timeframe'] = 'today'
            elif 'tomorrow' in query_lower:
                intent['parameters']['timeframe'] = 'tomorrow'
            elif 'this week' in query_lower or 'week' in query_lower:
                intent['parameters']['timeframe'] = 'week'
            else:
                intent['parameters']['timeframe'] = 'all'
        
        # Count/statistics queries
        elif any(phrase in query_lower for phrase in ['how many', 'count', 'number of']):
            intent['type'] = 'count'
            intent['needs_email_data'] = True
            
            # What to count
            if 'priority' in query_lower or 'important' in query_lower:
                intent['parameters']['count_what'] = 'priority'
                
                # Extract threshold
                threshold_match = re.search(r'(?:greater than|above|more than|over)\s+(\d+)', query_lower)
                if threshold_match:
                    intent['parameters']['threshold'] = int(threshold_match.group(1))
            elif 'unread' in query_lower:
                intent['parameters']['count_what'] = 'unread'
            elif 'spam' in query_lower:
                intent['parameters']['count_what'] = 'spam'
            elif 'starred' in query_lower or 'star' in query_lower:
                intent['parameters']['count_what'] = 'starred'
            else:
                intent['parameters']['count_what'] = 'all'
        
        # Summary queries
        elif any(word in query_lower for word in ['summarize', 'summary', 'tldr', 'overview']):
            intent['type'] = 'summary'
            intent['needs_email_data'] = True
        
        # Search queries
        elif any(phrase in query_lower for phrase in ['from', 'sender', 'about', 'regarding', 'related to', 'emails about']):
            intent['type'] = 'email_search'
            intent['needs_email_data'] = True
            
            # Extract search terms
            from_match = re.search(r'from\s+([a-zA-Z\s@.]+?)(?:\s|$|,)', query_lower)
            if from_match:
                intent['parameters']['sender'] = from_match.group(1).strip()
            
            about_match = re.search(r'(?:about|regarding|related to|emails about)\s+([a-zA-Z\s]+?)(?:\s|$|,|\?)', query_lower)
            if about_match:
                intent['parameters']['topic'] = about_match.group(1).strip()
        
        # Action queries
        elif any(word in query_lower for word in ['action', 'task', 'todo', 'need to do']):
            intent['type'] = 'action'
            intent['needs_email_data'] = True
        
        # General questions
        elif '?' in query or any(word in query_lower.split()[:2] for word in ['what', 'how', 'why', 'when', 'who', 'where', 'can', 'should', 'is', 'are']):
            intent['type'] = 'general'
        
        return intent
    
# In api/rag_system.py

    async def _handle_deadline_query(self, query: str, context: ConversationContext, intent: Dict) -> Dict:
        """
        FIXED: Handle deadline queries with specificity
        """
        query_lower = query.lower()
        
        # NEW: Check if query is asking about specific deadline
        specific_patterns = [
            r'when\s+is\s+(?:the\s+)?deadline\s+(?:of|for)\s+(.+?)(?:\?|$)',
            r'what\s+is\s+(?:the\s+)?due\s+date\s+(?:of|for)\s+(.+?)(?:\?|$)',
            r'deadline\s+(?:of|for)\s+(.+?)(?:\?|$)',
            r'when\s+is\s+(.+?)\s+due(?:\?|$)',
        ]
        
        specific_item = None
        for pattern in specific_patterns:
            match = re.search(pattern, query_lower, re.IGNORECASE)
            if match:
                specific_item = match.group(1).strip()
                break
        
        # CHANGED: If specific query, search with context
        if specific_item:
            # Try current email first
            if context.current_email_id:
                email = next(
                    (e for e in self.email_metadata if e['id'] == context.current_email_id), 
                    None
                )
                
                if email:
                    deadlines = await self.deadline_analyzer.analyze_email_for_deadlines(
                        email,
                        specific_query=query  # Pass full query
                    )
                    
                    if deadlines:
                        d = deadlines[0]
                        return {
                            'answer': f"**{d.description}**\n\nDue: **{d.date.strftime('%B %d, %Y at %I:%M %p')}**\n{d.time_until}\n\nContext: _{d.context}_",
                            'deadline': {
                                'description': d.description,
                                'date': d.date.isoformat(),
                                'time_until': d.time_until,
                                'is_today': d.is_today,
                                'email_id': email.get('id')
                            },
                            'intent': 'deadline_specific'
                        }
            
            # Search across ALL emails
            all_deadlines = []
            for email in self.email_metadata:
                deadlines = await self.deadline_analyzer.analyze_email_for_deadlines(
                    email,
                    specific_query=query
                )
                for d in deadlines:
                    all_deadlines.append((d, email))
            
            if all_deadlines:
                # Sort by confidence (most relevant first)
                all_deadlines.sort(key=lambda x: x[0].confidence, reverse=True)
                d, email = all_deadlines[0]
                
                return {
                    'answer': f"**{d.description}**\n\nDue: **{d.date.strftime('%B %d, %Y at %I:%M %p')}**\n{d.time_until}\n\nFrom email: {email.get('subject', 'Unknown')}\n\nContext: _{d.context}_",
                    'deadline': {
                        'description': d.description,
                        'date': d.date.isoformat(),
                        'time_until': d.time_until,
                        'is_today': d.is_today,
                        'email_id': email.get('id')
                    },
                    'intent': 'deadline_specific'
                }
            
            return {
                'answer': f"I couldn't find a deadline for '{specific_item}'. Could you rephrase or check if the email contains this information?",
                'intent': 'deadline_specific'
            }
        
        # --- THIS ENTIRE BLOCK IS THE FIX ---
        
        # EXISTING CODE: General deadline query
        timeframe = intent['parameters'].get('timeframe', 'all')
        all_deadlines = []
        
        for email in self.email_metadata:
            deadlines = await self.deadline_analyzer.analyze_email_for_deadlines(email)
            for d in deadlines:
                # Filter by timeframe
                if timeframe == 'today' and not d.is_today:
                    continue
                elif timeframe == 'tomorrow':
                    from datetime import timedelta
                    tomorrow = (datetime.now() + timedelta(days=1)).date()
                    if d.date.date() != tomorrow:
                        continue
                elif timeframe == 'week' and not d.is_this_week:
                    continue
                
                all_deadlines.append((d, email))
        
        # ** ADDED THIS LOGIC **
        if not all_deadlines:
            return {
                'answer': f"✅ No upcoming deadlines found for '{timeframe}'.",
                'deadlines': [],
                'intent': 'deadline_general'
            }
        
        # Sort by date
        all_deadlines.sort(key=lambda x: x[0].date)
        
        response_text = f"⏰ **Found {len(all_deadlines)} upcoming deadline{'s' if len(all_deadlines) != 1 else ''}**:\n\n"
        
        for i, (d, email) in enumerate(all_deadlines[:10], 1):
            response_text += f"{i}. **{d.description}**\n"
            response_text += f"   - **Due:** {d.date.strftime('%B %d, %Y at %I:%M %p')} ({d.time_until})\n"
            response_text += f"   - **From:** {email.get('subject', 'No subject')}\n\n"
            
        if len(all_deadlines) > 10:
            response_text += f"\n... and {len(all_deadlines) - 10} more."
            
        return {
            'answer': response_text,
            'deadlines': [
                {
                    'description': d.description,
                    'date': d.date.isoformat(),
                    'email_id': email.get('id')
                } for d, email in all_deadlines
            ],
            'intent': 'deadline_general'
        }
        # --- END OF FIX ---
        # ... rest of existing code for general deadline display ...

    async def _handle_count_query(self, query: str, context: ConversationContext, intent: Dict) -> Dict:
        """Handle counting/statistics queries"""
        count_what = intent['parameters'].get('count_what', 'all')
        threshold = intent['parameters'].get('threshold')
        
        if count_what == 'priority':
            # Count emails by priority
            if threshold:
                matching_emails = [
                    e for e in self.email_metadata
                    if (e.get('final_score', 0) * 100) > threshold
                ]
                count = len(matching_emails)
                
                if count == 0:
                    response = f"You have **0 emails** with priority greater than {threshold}%."
                else:
                    response = f"You have **{count} email{'s' if count != 1 else ''}** with priority greater than {threshold}%:\n\n"
                    
                    # Show top 5
                    sorted_emails = sorted(matching_emails, key=lambda x: x.get('final_score', 0), reverse=True)
                    for i, email in enumerate(sorted_emails[:5], 1):
                        priority = int(email.get('final_score', 0) * 100)
                        response += f"{i}. **{email.get('subject', 'No subject')}** ({priority}%)\n"
                        response += f"   From: {email.get('sender', 'Unknown')}\n\n"
                    
                    if count > 5:
                        response += f"\n... and {count - 5} more."
                
                return {
                    'answer': response,
                    'count': count,
                    'matching_emails': [e.get('id') for e in matching_emails],
                    'intent': 'count'
                }
            else:
                # General priority breakdown
                high = len([e for e in self.email_metadata if e.get('final_score', 0) > 0.7])
                medium = len([e for e in self.email_metadata if 0.4 < e.get('final_score', 0) <= 0.7])
                low = len([e for e in self.email_metadata if e.get('final_score', 0) <= 0.4])
                
                response = f"📊 **Priority Breakdown**:\n\n"
                response += f"🔴 High Priority (>70%): **{high} emails**\n"
                response += f"🟡 Medium Priority (40-70%): **{medium} emails**\n"
                response += f"🟢 Low Priority (<40%): **{low} emails**\n"
                
                return {
                    'answer': response,
                    'breakdown': {'high': high, 'medium': medium, 'low': low},
                    'intent': 'count'
                }
        
        elif count_what == 'unread':
            unread = [e for e in self.email_metadata if 'UNREAD' in e.get('labels', [])]
            count = len(unread)
            
            response = f"You have **{count} unread email{'s' if count != 1 else ''}**."
            if count > 0:
                response += " Would you like me to show them?"
            
            return {
                'answer': response,
                'count': count,
                'matching_emails': [e.get('id') for e in unread],
                'intent': 'count'
            }
        
        elif count_what == 'all':
            total = len(self.email_metadata)
            return {
                'answer': f"You have **{total} total emails** in your inbox.",
                'count': total,
                'intent': 'count'
            }
        
        return {
            'answer': f"I found {len(self.email_metadata)} emails matching your criteria.",
            'count': len(self.email_metadata),
            'intent': 'count'
        }
    
    async def _handle_email_search(self, query: str, context: ConversationContext, intent: Dict) -> Dict:
        """Handle email search queries"""
        sender = intent['parameters'].get('sender')
        topic = intent['parameters'].get('topic')
        
        matching_emails = []
        
        if sender:
            matching_emails = [
                e for e in self.email_metadata
                if sender.lower() in e.get('sender', '').lower()
            ]
        elif topic:
            # Semantic search using vector store
            if self.vector_store:
                docs = self.vector_store.similarity_search(topic, k=10)
                email_ids = list(set([doc.metadata.get('email_id') for doc in docs]))
                matching_emails = [e for e in self.email_metadata if e.get('id') in email_ids]
            else:
                # Fallback: keyword search
                matching_emails = [
                    e for e in self.email_metadata
                    if topic.lower() in e.get('subject', '').lower() or
                       topic.lower() in e.get('body', '').lower()
                ]
        
        if not matching_emails:
            search_term = sender or topic or 'your criteria'
            return {
                'answer': f"I couldn't find any emails matching '{search_term}'.",
                'relevant_emails': [],
                'intent': 'email_search'
            }
        
        # Generate response
        search_term = sender or topic
        response = f"📬 **Found {len(matching_emails)} email{'s' if len(matching_emails) != 1 else ''} "
        if sender:
            response += f"from {sender}**:\n\n"
        else:
            response += f"about {topic}**:\n\n"
        
        # Show top 5
        for i, email in enumerate(matching_emails[:5], 1):
            priority = int(email.get('final_score', 0) * 100)
            response += f"{i}. **{email.get('subject', 'No subject')}** ({priority}% priority)\n"
            response += f"   From: {email.get('sender', 'Unknown')}\n"
            response += f"   {email.get('body', '')[:100]}...\n\n"
        
        if len(matching_emails) > 5:
            response += f"\n... and {len(matching_emails) - 5} more."
        
        return {
            'answer': response,
            'relevant_emails': [e.get('id') for e in matching_emails],
            'count': len(matching_emails),
            'intent': 'email_search'
        }
    
    async def _handle_summary_query(self, query: str, context: ConversationContext, intent: Dict) -> Dict:
        """Handle summary requests"""
        # If current email is set, summarize that
        if context.current_email_id:
            email = next((e for e in self.email_metadata if e.get('id') == context.current_email_id), None)
            if email:
                summary = await self._generate_email_summary(email)
                return {
                    'answer': f"**Summary of current email:**\n\n{summary}",
                    'email_id': context.current_email_id,
                    'intent': 'summary'
                }
        
        # Otherwise, summarize recent emails
        recent_emails = sorted(
            self.email_metadata,
            key=lambda x: x.get('final_score', 0),
            reverse=True
        )[:5]
        
        response = "📋 **Summary of your top 5 priority emails:**\n\n"
        for i, email in enumerate(recent_emails, 1):
            summary = await self._generate_email_summary(email)
            response += f"{i}. **{email.get('subject', 'No subject')}**\n"
            response += f"   {summary}\n\n"
        
        return {
            'answer': response,
            'relevant_emails': [e.get('id') for e in recent_emails],
            'intent': 'summary'
        }
    
    async def _handle_action_query(self, query: str, context: ConversationContext, intent: Dict) -> Dict:
        """Handle action item queries"""
        # Extract action items from all emails
        all_actions = []
        
        for email in self.email_metadata[:20]:  # Check recent emails
            actions = await self._extract_action_items(email)
            for action in actions:
                all_actions.append({
                    'action': action.get('task'),
                    'deadline': action.get('deadline'),
                    'priority': action.get('priority'),
                    'email_id': email.get('id'),
                    'email_subject': email.get('subject')
                })
        
        if not all_actions:
            return {
                'answer': "✅ Good news! I didn't find any specific action items in your recent emails.",
                'actions': [],
                'intent': 'action'
            }
        
        response = f"✅ **Found {len(all_actions)} action item{'s' if len(all_actions) != 1 else ''}:**\n\n"
        
        for i, action in enumerate(all_actions[:10], 1):
            response += f"{i}. {action['action']}\n"
            if action['deadline'] != 'TBD':
                response += f"   ⏰ Deadline: {action['deadline']}\n"
            response += f"   📧 From: {action['email_subject']}\n\n"
        
        if len(all_actions) > 10:
            response += f"\n... and {len(all_actions) - 10} more."
        
        return {
            'answer': response,
            'actions': all_actions,
            'intent': 'action'
        }
    
    async def _handle_general_query(self, query: str, context: ConversationContext, intent: Dict) -> Dict:
        """Handle general questions using AI"""
        # Build context from conversation history
        conversation_context = "\n".join([
            f"{msg['role']}: {msg['content']}"
            for msg in context.messages[-6:]  # Last 3 exchanges
        ])
        
        # Build email context if needed
        email_context = ""
        if context.current_email_id:
            email = next((e for e in self.email_metadata if e.get('id') == context.current_email_id), None)
            if email:
                email_context = f"\nCurrent email: {email.get('subject')}\nFrom: {email.get('sender')}\n"
        
        prompt = f"""You are a helpful AI assistant for email management. Answer the user's question naturally and conversationally.

{conversation_context}

{email_context}

User: {query}

Provide a helpful, concise response. If the question is about emails but you need more context, ask for clarification."""

        try:
            response = self.model.generate_content(prompt)
            answer = self._extract_text(response)
            
            return {
                'answer': answer,
                'intent': 'general'
            }
        except:
            return {
                'answer': "I'm having trouble processing that. Could you rephrase your question?",
                'intent': 'general'
            }
    
    async def _handle_conversational(self, query: str, context: ConversationContext) -> Dict:
        """Handle conversational queries"""
        return await self._handle_general_query(query, context, {'type': 'general'})
    
    async def _generate_email_summary(self, email: Dict) -> str:
        """Generate concise summary of email"""
        try:
            prompt = f"""Summarize this email in 1-2 sentences:

Subject: {email.get('subject', '')[:200]}
Body: {email.get('body', '')[:500]}

Summary:"""
            
            response = self.model.generate_content(prompt)
            return self._extract_text(response)
        except:
            return email.get('body', '')[:100] + "..."
    
    async def _extract_action_items(self, email: Dict) -> List[Dict]:
        """Extract action items from email"""
        try:
            prompt = f"""Extract action items from this email:

{email.get('body', '')[:600]}

Return JSON array: [{{"task": "...", "deadline": "...", "priority": "high/medium/low"}}]
If no actions, return: []"""
            
            response = self.model.generate_content(prompt)
            text = self._extract_text(response)
            
            import json
            json_match = re.search(r'\[.*\]', text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except:
            pass
        
        # Fallback: simple extraction
        actions = []
        lines = email.get('body', '').split('\n')
        for line in lines:
            if any(word in line.lower() for word in ['please', 'need to', 'must', 'should', 'action required']):
                actions.append({
                    'task': line.strip()[:100],
                    'deadline': 'TBD',
                    'priority': 'medium'
                })
        
        return actions[:5]
    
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
    
    def clear_context(self, session_id: str):
        """Clear conversation context"""
        if session_id in self.contexts:
            del self.contexts[session_id]

from datetime import timedelta