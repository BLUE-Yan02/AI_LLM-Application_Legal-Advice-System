from sqlalchemy.orm import Session
from typing import Optional, List
from app.models.chat import ChatSession, ChatMessage

class ChatHistoryService:
    def __init__(self, db: Session = None):
        self.db = db

    def create_session(self, db: Session, user_id: int, title: str = "新对话") -> ChatSession:
        """创建新会话，并绑定用户 ID"""
        # ⚠️ 关键：必须传入 user_id，否则历史记录搜不到
        db_session = ChatSession(user_id=user_id, title=title)
        db.add(db_session)
        db.commit()
        db.refresh(db_session)
        return db_session

    def get_session(self, db: Session, session_id: int, user_id: int):
        """获取属于特定用户的会话"""
        return db.query(ChatSession).filter(
            ChatSession.id == session_id, 
            ChatSession.user_id == user_id
        ).first()
    
    def get_session_messages(self, db: Session, session_id: int) -> List[ChatMessage]:
        """获取某个具体会话里的所有聊天气泡"""
        return db.query(ChatMessage).filter(
            ChatMessage.session_id == session_id
        ).order_by(ChatMessage.created_at).all()

    def add_message(self, db: Session, session_id: int, role: str, content: str) -> ChatMessage:
        """保存消息"""
        db_message = ChatMessage(
            session_id=session_id,
            role=role,
            content=content
        )
        db.add(db_message)
        db.commit()
        db.refresh(db_message)
        return db_message

    def get_all_sessions(self, db: Session, user_id: int) -> List[ChatSession]:
        """获取用户的所有历史会话"""
        # ⚠️ 修正：使用模型中存在的 created_at 进行排序
        return db.query(ChatSession).filter(
            ChatSession.user_id == user_id
        ).order_by(ChatSession.created_at.desc()).all()