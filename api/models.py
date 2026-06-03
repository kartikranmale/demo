# api/models.py
from sqlalchemy import Column, Integer, String, Text, ForeignKey
from sqlalchemy.orm import relationship
from .database import Base

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    # MODIFIED: Added a length to the String column
    email = Column(String(255), unique=True, index=True, nullable=False)
    # MODIFIED: Use Text for potentially very long encrypted tokens
    encrypted_token = Column(Text, nullable=True)

    settings = relationship("UserSetting", back_populates="owner")
    feedback = relationship("Feedback", back_populates="owner")

class UserSetting(Base):
    __tablename__ = "user_settings"
    id = Column(Integer, primary_key=True, index=True)
    # MODIFIED: Added lengths
    key = Column(String(50), index=True) 
    value = Column(String(255))
    owner_id = Column(Integer, ForeignKey("users.id"))
    
    owner = relationship("User", back_populates="settings")

class Feedback(Base):
    __tablename__ = "feedback"
    id = Column(Integer, primary_key=True, index=True)
    # MODIFIED: Added lengths and used Text for the main body
    email_id_hash = Column(String(64), index=True) 
    text = Column(Text)
    sender_domain = Column(String(255))
    label = Column(String(50)) 
    owner_id = Column(Integer, ForeignKey("users.id"))

    owner = relationship("User", back_populates="feedback")