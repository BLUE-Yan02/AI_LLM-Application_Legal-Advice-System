import logging
import os
from pathlib import Path
from typing import List
import secrets

logger = logging.getLogger(__name__)

def load_env_from_project_root() -> dict:
    env_vars = {}
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    env_file = project_root / ".env"
    
    if env_file.exists():
        logger.info(f"Loading .env from: {env_file}")
        with open(env_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    env_vars[key.strip()] = value.strip()
    return env_vars


env_vars = load_env_from_project_root()

class Settings:
    PROJECT_NAME: str = "AI Chat System"
    VERSION: str = "0.1.0"
    DESCRIPTION: str = "AI Chat System with Tongyi Qianwen API"
    API_V1_STR: str = "/api/v1"
    
    BACKEND_CORS_ORIGINS: List[str] = ["http://localhost:8501", "http://localhost:3000"]
    
    DATABASE_URL: str = "sqlite:///./chat_history.db"
    
    TONGYI_QIANWEN_API_KEY: str = env_vars.get("TONGYI_QIANWEN_API_KEY", "")
    TONGYI_QIANWEN_API_URL: str = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"
    
    # 👇 新增这一行：尝试从 env 中读取，如果没有写，默认使用 qwen-turbo
    LLM_MODEL: str = env_vars.get("LLM_MODEL", "qwen-turbo")
    
    JWT_SECRET_KEY: str = env_vars.get("JWT_SECRET_KEY", secrets.token_urlsafe(32))
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    # RAG / 向量库配置
    VECTOR_STORE_PATH: str = env_vars.get("VECTOR_STORE_PATH", "./legal_vector_db")
    RAG_TOP_K: int = int(env_vars.get("RAG_TOP_K", "5"))
    RAG_ENABLED: bool = env_vars.get("RAG_ENABLED", "true").lower() == "true"

    # YOLO 车辆检测配置
    YOLO_MODEL_PATH: str = env_vars.get("YOLO_MODEL_PATH", "/home/blue/projects/vehicle_dataset/runs/detect/vehicle_runs/exp02_yolo11n_frontline/weights/best.pt")
    YOLO_MODEL_TYPE: str = env_vars.get("YOLO_MODEL_TYPE", "pt")
    UPLOAD_DIR: str = env_vars.get("UPLOAD_DIR", "/home/blue/projects/0410/backend/uploads")

settings = Settings()

logger.info(f"Loaded API Key: {settings.TONGYI_QIANWEN_API_KEY[:10] if settings.TONGYI_QIANWEN_API_KEY else 'NOT LOADED'}...")
# 👇 新增这一行日志：启动时打印当前使用的模型，一目了然
logger.info(f"Loaded LLM Model: {settings.LLM_MODEL}")
logger.info(f"Database URL: {settings.DATABASE_URL}")
logger.info(f"Vector Store Path: {settings.VECTOR_STORE_PATH}")
logger.info(f"RAG Enabled: {settings.RAG_ENABLED}, Top-K: {settings.RAG_TOP_K}")