from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List
from pydantic import BaseModel
from datetime import datetime

from app.core.database import get_db
from app.models.chat import ChatSession, ChatMessage
from app.api.v1.auth import get_current_user
from app.models.user import User

router = APIRouter()

# ========================================== #
#               定义数据返回格式               #
# ========================================== #

class SessionResponse(BaseModel):
    id: int
    title: str
    created_at: datetime
    class Config:
        from_attributes = True

class MessageResponse(BaseModel):
    role: str
    content: str
    class Config:
        from_attributes = True

# ========================================== #
#               历史记录接口逻辑               #
# ========================================== #

@router.get("/sessions", response_model=List[SessionResponse])
def get_sessions(db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    """获取当前登录用户的所有历史会话，按时间倒序排列"""
    sessions = db.query(ChatSession).filter(ChatSession.user_id == current_user.id).order_by(ChatSession.created_at.desc()).all()
    return sessions


@router.get("/sessions/{session_id}/messages", response_model=List[MessageResponse])
def get_session_messages(session_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    """获取某个具体会话里的所有聊天气泡"""
    session = db.query(ChatSession).filter(
        ChatSession.id == session_id, 
        ChatSession.user_id == current_user.id
    ).first()
    
    if not session:
        raise HTTPException(status_code=404, detail="Session not found or permission denied")
    
    messages = db.query(ChatMessage).filter(ChatMessage.session_id == session_id).order_by(ChatMessage.created_at).all()
    return messages


@router.delete("/sessions/{session_id}")
def delete_session(session_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    """删除指定的聊天会话（已添加权限校验）"""
    # 先检查这个对话存不存在，以及是不是当前登录用户的
    session = db.query(ChatSession).filter(
        ChatSession.id == session_id, 
        ChatSession.user_id == current_user.id
    ).first()
    
    if not session:
        raise HTTPException(status_code=404, detail="Session not found or permission denied")
    
    # 确认是本人的记录后，执行删除
    db.query(ChatMessage).filter(ChatMessage.session_id == session_id).delete()
    db.query(ChatSession).filter(ChatSession.id == session_id).delete()
    db.commit()
    return {"success": True}

from fastapi import HTTPException

# ... 其他原有的历史记录代码 ...

@router.delete("/sessions/{session_id}")
def delete_session(
    session_id: int, 
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    # 1. 查找这个会话，并且确保它属于当前登录的用户
    chat_session = db.query(ChatSession).filter(
        ChatSession.id == session_id, 
        ChatSession.user_id == current_user.id
    ).first()
    
    if not chat_session:
        raise HTTPException(status_code=404, detail="找不到该对话记录")
        
    # 2. 从数据库中删除 (SQLAlchemy 通常会通过外键级联删除属于它的 messages)
    db.delete(chat_session)
    db.commit()
    
    return {"message": "删除成功"}