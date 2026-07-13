import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from app.core.database import Base
from app.models.chat import ChatSession, ChatMessage
from app.models.user import User  # 引入 User 模型
from app.services.chat_history import ChatHistoryService


class TestChatHistoryService:
    @pytest.fixture
    def test_db(self):
        # 使用内存数据库进行快速测试
        engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
        TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        Base.metadata.create_all(bind=engine)
        db = TestingSessionLocal()
        
        # ⚠️ 新增：为了满足用户绑定的需求，我们先在测试库里建一个“假用户”
        dummy_user = User(username="test_user", email="test@example.com", hashed_password="123")
        db.add(dummy_user)
        db.commit()
        db.refresh(dummy_user)

        try:
            yield db
        finally:
            db.close()
            Base.metadata.drop_all(bind=engine)

    def test_create_session(self, test_db):
        service = ChatHistoryService(test_db)
        # ⚠️ 修改：必须传入 user_id
        session = service.create_session(test_db, user_id=1)
        assert session is not None
        # ⚠️ 修改：session.session_id 变成了 session.id
        assert session.id is not None
        assert isinstance(session.id, int)

    def test_get_existing_session(self, test_db):
        service = ChatHistoryService(test_db)
        created = service.create_session(test_db, user_id=1)
        # ⚠️ 修改：传入 user_id，并且参数是 id
        retrieved = service.get_session(test_db, session_id=created.id, user_id=1)
        assert retrieved is not None
        assert retrieved.id == created.id

    def test_get_nonexistent_session(self, test_db):
        service = ChatHistoryService(test_db)
        # ⚠️ 修改：改为整数 9999，并传入 user_id
        result = service.get_session(test_db, session_id=9999, user_id=1)
        assert result is None

    def test_add_message(self, test_db):
        service = ChatHistoryService(test_db)
        session = service.create_session(test_db, user_id=1)
        # ⚠️ 修改：传入 session.id
        message = service.add_message(test_db, session.id, "user", "Hello AI")
        assert message is not None
        assert message.session_id == session.id

    def test_add_assistant_message(self, test_db):
        service = ChatHistoryService(test_db)
        session = service.create_session(test_db, user_id=1)
        message = service.add_message(test_db, session.id, "assistant", "Hi!")
        assert message.role == "assistant"

    def test_get_session_messages(self, test_db):
        service = ChatHistoryService(test_db)
        session = service.create_session(test_db, user_id=1)
        service.add_message(test_db, session.id, "user", "Hello")
        service.add_message(test_db, session.id, "assistant", "Hi!")
        messages = service.get_session_messages(test_db, session.id)
        assert len(messages) == 2

    def test_get_all_sessions(self, test_db):
        service = ChatHistoryService(test_db)
        service.create_session(test_db, user_id=1)
        service.create_session(test_db, user_id=1)
        # ⚠️ 修改：查询所有会话时，必须指定是谁的会话
        sessions = service.get_all_sessions(test_db, user_id=1)
        assert len(sessions) == 2

    def test_conversation_flow(self, test_db):
        service = ChatHistoryService(test_db)
        session = service.create_session(test_db, user_id=1)
        service.add_message(test_db, session.id, "user", "What's the weather?")
        service.add_message(test_db, session.id, "assistant", "Sunny!")
        messages = service.get_session_messages(test_db, session.id)
        assert len(messages) == 2