from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import logging
import os

# === 导入各个路由模块 ===
from app.api.v1.chat import router as chat_router
from app.api.v1.history import router as history_router
from app.api.v1.auth import router as auth_router
from app.api.v1.legal_knowledge import router as legal_knowledge_router
from app.api.v1.legal_analysis import router as legal_analysis_router
from app.api.v1 import legal
from app.api.v1.detection import router as detection_router

from app.core.config import settings
from app.core.database import Base, engine

from app.models.user import User
from app.models.chat import ChatSession, ChatMessage
from app.models.detection import DetectionRecord, VideoTask


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description=settings.DESCRIPTION
)


@app.on_event("startup")
def create_tables():
    """Create database tables on startup"""
    Base.metadata.create_all(bind=engine)

# ========================================== #
# 👇 核心修复：彻底放开 CORS 跨域限制
# ========================================== #
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # 允许所有本地和外网的前端页面访问
    allow_credentials=False,    # 当上面是 ["*"] 时，这里必须是 False
    allow_methods=["*"],        # 允许所有请求方法 (GET, POST 等)
    allow_headers=["*"],        # 允许所有请求头 (特别是 Authorization)
)

# === 注册路由 ===
app.include_router(auth_router, prefix=settings.API_V1_STR + "/auth", tags=["auth"])
app.include_router(chat_router, prefix=settings.API_V1_STR + "/chat", tags=["chat"])
app.include_router(history_router, prefix=settings.API_V1_STR + "/history", tags=["history"])
app.include_router(legal_analysis_router, prefix=settings.API_V1_STR + "/analysis", tags=["analysis"])
app.include_router(legal_knowledge_router, prefix=settings.API_V1_STR + "/legal_knowledge", tags=["legal_knowledge"])
app.include_router(legal.router, prefix=settings.API_V1_STR + "/legal", tags=["Legal Prediction"])
app.include_router(detection_router, prefix=settings.API_V1_STR + "/detection", tags=["detection"])

# 提供静态文件服务（前端页面）
frontend_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "web_frontend")
if os.path.exists(frontend_dir):
    app.mount("/static", StaticFiles(directory=frontend_dir), name="frontend")

@app.get("/")
async def root():
    index_path = os.path.join(frontend_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Welcome to AI Chat System API"}