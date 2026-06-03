# api/schemas.py
from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime

class SettingBase(BaseModel):
    key: str
    value: str

class SettingCreate(SettingBase):
    pass

class Setting(SettingBase):
    id: int
    owner_id: int

    class Config:
        from_attributes = True

class FeedbackCreate(BaseModel):
    email_id: str
    subject: str
    body: str
    sender: str
    is_important: bool

class ExplainRequest(BaseModel):
    text: str
    sender: str

class QueryRequest(BaseModel):
    question: str
    current_email_id: Optional[str] = None

class EmailAction(BaseModel):
    action_type: str  # archive, star, unstar, mark_read, mark_unread, delete

class BulkEmailAction(BaseModel):
    email_ids: List[str]
    action_type: str

class CalendarEventRequest(BaseModel):
    summary: str
    description: str
    start_time: datetime
    end_time: datetime
    email_id: Optional[str] = None