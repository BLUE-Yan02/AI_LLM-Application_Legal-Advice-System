from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from typing import Optional
from pydantic import BaseModel
import json
import logging

from app.core.database import get_db
from app.models.chat import ChatSession, ChatMessage
from app.services.tongyi_qianwen import TongyiQianwenService
from app.services.vector_store import vector_store
from app.models.user import User
from app.api.v1.auth import get_current_user

router = APIRouter()
ai_service = TongyiQianwenService()
logger = logging.getLogger(__name__)

# 前端传过来的数据格式
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[int] = None
    model: Optional[str] = None  # 👈 接收前端传来的模型名称

@router.post("/stream")
def stream_message(
    request: ChatRequest, 
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user) # ⚠️ 拦截：必须登录
):
    # 1. 判断是继续旧对话还是新建对话
    if request.session_id:
        # 安全校验：只能查到属于当前登录用户的会话
        chat_session = db.query(ChatSession).filter(
            ChatSession.id == request.session_id, 
            ChatSession.user_id == current_user.id
        ).first()
        if not chat_session:
            raise HTTPException(status_code=404, detail="Session not found")
    else:
        # 新建会话时，盖上当前用户的“戳”
        chat_session = ChatSession(title=request.message[:10] + "...", user_id=current_user.id)
        db.add(chat_session)
        db.commit()
        db.refresh(chat_session)

    # 2. 保存用户的消息
    user_msg = ChatMessage(session_id=chat_session.id, role="user", content=request.message)
    db.add(user_msg)
    db.commit()

    # 3. 提取历史对话记录给 AI
    history = db.query(ChatMessage).filter(ChatMessage.session_id == chat_session.id).order_by(ChatMessage.created_at).all()

    # 构建消息列表：先放 system prompt
    system_content = (
        "你是一个专业的中国法律咨询AI助手。你的职责是回答用户的法律问题，提供法律建议和法条引用。\n"
        "回答要求：\n"
        "1. 回答应当准确、严谨，基于中国现行法律法规\n"
        "2. 如果用户的问题涉及具体法律纠纷，建议用户咨询专业律师\n"
        "3. 在回答末尾，用【引用来源】标注你所引用的具体法条编号和名称，格式如：【引用来源】《中华人民共和国民法典》第XXX条\n"
        "4. 如果没有引用具体法条，则无需添加【引用来源】部分"
    )
    messages_for_ai = [
        {"role": "system", "content": system_content}
    ]

    # 3.1 RAG: 检索法律知识库，注入相关上下文
    rag_sources = []
    if vector_store.enabled:
        try:
            rag_results = vector_store.search(request.message)
            if rag_results:
                legal_context = "\n\n".join(
                    f"[{r['metadata'].get('source', '未知来源')}] {r['metadata'].get('title', '')}\n{r['content']}"
                    for r in rag_results
                )
                messages_for_ai.append({
                    "role": "system",
                    "content": (
                        "以下是与你问题相关的法律条文、案例或司法解释，请仔细阅读并据此回答用户问题。\n"
                        "回答时应引用具体法条编号，并注明来源。如果检索到的内容不足以回答，\n"
                        "请基于你的法律知识补充，但需说明哪些是检索内容、哪些是补充知识。\n\n"
                        f"{legal_context}"
                    )
                })
                # 记录引用来源供前端展示
                for r in rag_results:
                    rag_sources.append({
                        "title": r["metadata"].get("title", ""),
                        "source": r["metadata"].get("source", ""),
                        "content": r["content"][:200],
                    })
        except Exception as e:
            logger.warning(f"RAG search failed (non-fatal): {e}")

    # 再追加历史对话
    messages_for_ai += [{"role": msg.role, "content": msg.content} for msg in history]

    # 4. 流式生成器 (自带数据库保存功能)
    def generate():
        full_reply = ""
        try:
            # 告诉前端当前的 session_id，让前端记住它
            initial_data = {"session_id": chat_session.id, "content": ""}
            yield f"data: {json.dumps(initial_data, ensure_ascii=False)}\n\n"

            # 如果有 RAG 引用来源，先发送给前端
            if rag_sources:
                sources_data = {"session_id": chat_session.id, "rag_sources": rag_sources}
                yield f"data: {json.dumps(sources_data, ensure_ascii=False)}\n\n"

            # 👇 核心修复：在这里调用 ai_service，并把 request.model 传给它
            for chunk in ai_service.stream_generate_response(messages_for_ai, model_name=request.model):
                if chunk:
                    full_reply += chunk
                    data = {"session_id": chat_session.id, "content": chunk}
                    yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
        finally:
            # 5. 最后保存 AI 的完整回复
            if full_reply:
                ai_msg = ChatMessage(session_id=chat_session.id, role="assistant", content=full_reply)
                db.add(ai_msg)
                db.commit()

    # 6. 将自定义的 generate() 包装成流式响应返回给前端
    return StreamingResponse(generate(), media_type="text/event-stream")