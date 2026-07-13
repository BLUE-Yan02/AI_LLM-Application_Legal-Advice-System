import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from app.core.database import Base
from app.models.user import User
from app.services.auth import verify_password, get_password_hash, create_access_token, decode_access_token


class TestAuthService:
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

    def test_password_hashing(self):
        password = "testpassword123"
        hashed = get_password_hash(password)
        assert hashed != password
        assert verify_password(password, hashed) is True
        assert verify_password("wrongpassword", hashed) is False

    def test_create_and_decode_token(self):
        token = create_access_token(data={"sub": "testuser"})
        assert token is not None
        payload = decode_access_token(token)
        assert payload is not None
        assert payload.get("sub") == "testuser"

    def test_decode_invalid_token(self):
        payload = decode_access_token("invalid.token.here")
        assert payload is None

    def test_create_user(self, test_db):
        user = User(
            username="testuser",
            email="test@example.com",
            hashed_password=get_password_hash("password123")
        )
        test_db.add(user)
        test_db.commit()
        
        saved_user = test_db.query(User).filter(User.username == "testuser").first()
        assert saved_user is not None
        assert saved_user.email == "test@example.com"
        assert verify_password("password123", saved_user.hashed_password)
