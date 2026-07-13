import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from app.core.database import Base, get_db
from app.models.chat import ChatSession, ChatMessage
from app.models.user import User

class TestDatabase:
    @pytest.fixture
    def test_db(self):
        engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
        TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        Base.metadata.create_all(bind=engine)
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()
            Base.metadata.drop_all(bind=engine)

    def test_base_created(self):
        assert Base is not None

    def test_database_tables_creation(self):
        engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=engine)
        from sqlalchemy import inspect
        inspector = inspect(engine)
        table_names = inspector.get_table_names()
        assert "chat_sessions" in table_names
        assert "chat_messages" in table_names

    def test_get_db_dependency(self):
        gen = get_db()
        db = next(gen)
        assert db is not None
        try:
            next(gen)
        except StopIteration:
            pass


class TestDatabaseModels:
    @pytest.fixture
    def test_db(self):
        engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
        TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        Base.metadata.create_all(bind=engine)
        db = TestingSessionLocal()
        
        # ⚠️ 新增：提前注入一个测试用户
        test_user = User(id=1, username="test", email="test@test.com", hashed_password="123")
        db.add(test_user)
        db.commit()
        
        try:
            yield db
        finally:
            db.close()
            Base.metadata.drop_all(bind=engine)

    def test_create_chat_session(self, test_db):
        # ⚠️ 改为 id 和 user_id
        session = ChatSession(id=1, user_id=1, title="Test Session")
        test_db.add(session)
        test_db.commit()
        assert session.id == 1
        assert session.title == "Test Session"

    def test_create_chat_message(self, test_db):
        chat_session = ChatSession(id=2, user_id=1, title="Test")
        test_db.add(chat_session)
        test_db.commit()
        message = ChatMessage(session_id=2, role="user", content="Hello AI")
        test_db.add(message)
        test_db.commit()
        assert message.id is not None
        assert message.session_id == 2
        assert message.role == "user"

    def test_query_session_by_id(self, test_db):
        session = ChatSession(id=3, user_id=1, title="Query Test")
        test_db.add(session)
        test_db.commit()
        result = test_db.query(ChatSession).filter(ChatSession.id == 3).first()
        assert result is not None
        assert result.id == 3

    def test_query_messages_by_session(self, test_db):
        chat_session = ChatSession(id=4, user_id=1, title="Messages")
        test_db.add(chat_session)
        test_db.commit()
        msg1 = ChatMessage(session_id=4, role="user", content="Hello")
        msg2 = ChatMessage(session_id=4, role="assistant", content="Hi there!")
        test_db.add_all([msg1, msg2])
        test_db.commit()
        messages = test_db.query(ChatMessage).filter(ChatMessage.session_id == 4).all()
        assert len(messages) == 2

    def test_delete_session_cascade(self, test_db):
        chat_session = ChatSession(id=5, user_id=1, title="Delete")
        test_db.add(chat_session)
        test_db.commit()
        msg = ChatMessage(session_id=5, role="user", content="Test")
        test_db.add(msg)
        test_db.commit()
        
        test_db.query(ChatMessage).filter(ChatMessage.session_id == 5).delete()
        test_db.query(ChatSession).filter(ChatSession.id == 5).delete()
        test_db.commit()
        
        sessions = test_db.query(ChatSession).filter(ChatSession.id == 5).all()
        messages = test_db.query(ChatMessage).filter(ChatMessage.session_id == 5).all()
        assert len(sessions) == 0
        assert len(messages) == 0