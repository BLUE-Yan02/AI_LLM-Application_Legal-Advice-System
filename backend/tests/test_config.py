import pytest
from app.core.config import Settings


class TestSettings:
    """Test configuration settings"""

    def test_default_values(self):
        """Test default settings values"""
        settings = Settings()
        assert settings.PROJECT_NAME == "AI Chat System"
        assert settings.VERSION == "0.1.0"
        assert settings.API_V1_STR == "/api/v1"

    def test_cors_origins(self):
        """Test CORS origins configuration"""
        settings = Settings()
        assert "http://localhost:8501" in settings.BACKEND_CORS_ORIGINS

    def test_database_url_default(self):
        """Test default database URL"""
        settings = Settings()
        assert settings.DATABASE_URL == "sqlite:///./chat_history.db"

    def test_tongyi_api_url_default(self):
        """Test default Tongyi Qianwen API URL"""
        settings = Settings()
        assert "dashscope.aliyuncs.com" in settings.TONGYI_QIANWEN_API_URL