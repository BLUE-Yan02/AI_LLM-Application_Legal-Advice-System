import pytest
import json
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Create test database - BEFORE any app imports
TEST_DATABASE_URL = "sqlite:///./test.db"
test_engine = create_engine(TEST_DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

from app.core.database import Base, get_db, engine as app_engine
from app.core import database
from app.main import app
from app.models.user import User
from app.api.v1.auth import get_current_user

# Override the app's engine
database.engine = test_engine
database.get_db = get_db

Base.metadata.create_all(bind=test_engine)

# ⚠️ 魔法 1：覆盖数据库依赖
def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()

# ⚠️ 魔法 2：覆盖鉴权依赖，伪造一个已登录用户
def override_get_current_user():
    return User(id=1, username="test_user", email="test@test.com")

app.dependency_overrides[database.get_db] = override_get_db
app.dependency_overrides[get_current_user] = override_get_current_user

# ⚠️ 魔法 3：辅助函数，用来解析服务器流式返回的数据
def extract_session_id_from_stream(response_text):
    for line in response_text.split('\n'):
        if line.startswith('data: '):
            try:
                data = json.loads(line[6:])
                return data.get('session_id')
            except json.JSONDecodeError:
                continue
    return None

class TestAPIEndpoints:
    @pytest.fixture(autouse=True)
    def setup_database(self):
        yield
        with test_engine.begin() as conn:
            for table in reversed(Base.metadata.sorted_tables):
                conn.execute(table.delete())

    @pytest.fixture
    def client(self):
        return TestClient(app)

    def test_chat_endpoint_success(self, client):
        with patch('app.api.v1.chat.TongyiQianwenService') as mock_service:
            mock_instance = Mock()
            mock_instance.stream_generate_response.return_value = ["Hello!"]
            mock_service.return_value = mock_instance
            
            # ⚠️ 修改：路由为 /stream
            response = client.post("/api/v1/chat/stream", json={"message": "Hello"})
            assert response.status_code == 200
            session_id = extract_session_id_from_stream(response.text)
            assert session_id is not None

    def test_chat_endpoint_with_session(self, client):
        with patch('app.api.v1.chat.TongyiQianwenService') as mock_service:
            mock_instance = Mock()
            mock_instance.stream_generate_response.return_value = ["Response"]
            mock_service.return_value = mock_instance
            
            response1 = client.post("/api/v1/chat/stream", json={"message": "Hello"})
            session_id = extract_session_id_from_stream(response1.text)
            
            response2 = client.post(
                "/api/v1/chat/stream",
                json={"message": "Continue", "session_id": session_id}
            )
            assert response2.status_code == 200

    def test_get_sessions(self, client):
        response = client.get("/api/v1/history/sessions")
        assert response.status_code == 200
        assert isinstance(response.json(), list)

    def test_get_session_messages_empty(self, client):
        response = client.get("/api/v1/history/sessions/99999/messages")
        assert response.status_code == 404

    def test_delete_session_success(self, client):
        with patch('app.api.v1.chat.TongyiQianwenService') as mock_service:
            mock_instance = Mock()
            mock_instance.stream_generate_response.return_value = ["Response"]
            mock_service.return_value = mock_instance
            
            create_response = client.post("/api/v1/chat/stream", json={"message": "Test"})
            session_id = extract_session_id_from_stream(create_response.text)
        
        delete_response = client.delete(f"/api/v1/history/sessions/{session_id}")
        assert delete_response.status_code == 200
        assert delete_response.json()["success"] is True

class TestAPIValidation:
    @pytest.fixture(autouse=True)
    def setup_database(self):
        Base.metadata.create_all(bind=test_engine)
        yield
        Base.metadata.drop_all(bind=test_engine)

    @pytest.fixture
    def client(self):
        return TestClient(app)

    def test_chat_missing_message(self, client):
        response = client.post("/api/v1/chat/stream", json={})
        assert response.status_code == 422

    def test_chat_invalid_json(self, client):
        response = client.post(
            "/api/v1/chat/stream",
            content="not valid json",
            headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422

class TestAPIIntegration:
    @pytest.fixture(autouse=True)
    def setup_database(self):
        Base.metadata.drop_all(bind=test_engine)
        Base.metadata.create_all(bind=test_engine)
        yield

    @pytest.fixture
    def client(self):
        return TestClient(app)

    def test_complete_conversation_flow(self, client):
        with patch('app.api.v1.chat.TongyiQianwenService') as mock_service:
            mock_instance = Mock()
            mock_instance.stream_generate_response.return_value = ["Test reply"]
            mock_service.return_value = mock_instance
            
            r1 = client.post("/api/v1/chat/stream", json={"message": "Hi"})
            assert r1.status_code == 200
            session_id = extract_session_id_from_stream(r1.text)
            
            r2 = client.post("/api/v1/chat/stream", json={"message": "How are you?", "session_id": session_id})
            assert r2.status_code == 200
            
            r4 = client.get(f"/api/v1/history/sessions/{session_id}/messages")
            assert r4.status_code == 200
            messages = r4.json()
            assert len(messages) == 4  # 用户2次，AI 2次

    def test_multiple_sessions(self, client):
        with patch('app.api.v1.chat.TongyiQianwenService') as mock_service:
            mock_instance = Mock()
            mock_instance.stream_generate_response.return_value = ["Response"]
            mock_service.return_value = mock_instance
            
            r1 = client.post("/api/v1/chat/stream", json={"message": "Session 1"})
            s1_id = extract_session_id_from_stream(r1.text)
            
            r2 = client.post("/api/v1/chat/stream", json={"message": "Session 2"})
            s2_id = extract_session_id_from_stream(r2.text)
            
            assert s1_id != s2_id
            
            m1 = client.get(f"/api/v1/history/sessions/{s1_id}/messages")
            m2 = client.get(f"/api/v1/history/sessions/{s2_id}/messages")

            assert len(m1.json()) == 2
            assert len(m2.json()) == 2