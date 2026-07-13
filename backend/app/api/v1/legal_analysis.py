"""
法律智能分析 API 路由
包含：判决预测、要素提取、合同审查、法言法语互译
"""

import logging
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.user import User
from app.api.v1.auth import get_current_user
from app.services.legal_analysis import legal_analysis_service

logger = logging.getLogger(__name__)

router = APIRouter()


class PredictionRequest(BaseModel):
    fact: str


class ContractReviewRequest(BaseModel):
    text: str


class TranslationRequest(BaseModel):
    text: str


@router.post("/predict", summary="案情要素提取与判决预测")
def predict_case(
    request: PredictionRequest,
    current_user: User = Depends(get_current_user),
):
    if not request.fact.strip():
        raise HTTPException(status_code=400, detail="案情描述不能为空")
    if len(request.fact) > 5000:
        raise HTTPException(status_code=400, detail="案情描述过长，请限制在5000字以内")

    result = legal_analysis_service.predict_case(request.fact)
    return result


@router.post("/contract-review", summary="智能合同风险审查")
def review_contract(
    request: ContractReviewRequest,
    current_user: User = Depends(get_current_user),
):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="合同文本不能为空")

    result = legal_analysis_service.review_contract(request.text)
    return result


@router.post("/contract-review/upload", summary="上传合同文件进行审查")
async def review_contract_file(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
):
    filename = file.filename.lower()
    content = ""

    if filename.endswith(".pdf"):
        try:
            import pdfplumber
            with pdfplumber.open(file.file) as pdf:
                for page in pdf.pages:
                    content += page.extract_text() or ""
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"PDF解析失败: {e}")
    elif filename.endswith(".docx"):
        try:
            from docx import Document
            doc = Document(file.file)
            content = "\n".join(p.text for p in doc.paragraphs)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"DOCX解析失败: {e}")
    elif filename.endswith(".txt"):
        content = (await file.read()).decode("utf-8")
    else:
        raise HTTPException(status_code=400, detail="不支持的文件格式，请上传 PDF、DOCX 或 TXT 文件")

    if not content.strip():
        raise HTTPException(status_code=400, detail="未能从文件中提取到文本内容")

    result = legal_analysis_service.review_contract(content)
    result["filename"] = file.filename
    return result


@router.post("/translate", summary="法言法语与大白话互译")
def translate_text(
    request: TranslationRequest,
    current_user: User = Depends(get_current_user),
):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="输入文本不能为空")

    result = legal_analysis_service.translate_to_legal(request.text)
    return result


@router.get("/model-status", summary="检查模型加载状态")
def model_status(
    current_user: User = Depends(get_current_user),
):
    return {
        "model_loaded": legal_analysis_service.is_loaded,
        "mode": "deep_learning" if legal_analysis_service.is_loaded else "rule_based",
    }
