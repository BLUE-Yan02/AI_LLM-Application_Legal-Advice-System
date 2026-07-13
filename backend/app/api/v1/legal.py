from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.services.legal_analysis import LegalPredictionService

# 👇 新增：导入调用大模型所需的库 (以 OpenAI 官方 SDK 调用通义千问为例)
from openai import OpenAI
from app.core.config import settings
import logging

logger = logging.getLogger(__name__)
router = APIRouter()

prediction_service = None

class CaseRequest(BaseModel):
    fact: str

# ========================================== #
# 👇 新增：大模型前置处理函数
# ========================================== #
def rewrite_fact_with_llm(raw_fact: str) -> str:
    """调用通义千问大模型，将大白话润色为标准案情描述"""
    try:
        # 这里的初始化配置，请参考你项目中 chat.py 的实际大模型配置方式
        # 如果你环境变量里存的是 DASHCOPE_API_KEY，替换掉下面的 settings.API_KEY 即可
        client = OpenAI(
            api_key=settings.API_KEY, 
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        
        # 💡 精心设计的 Prompt（提示词），迫使模型输出标准文书风格
        prompt = f"""你是一个专业的中国法官。请将以下用户的口语化案情描述，改写为客观、严谨、书面化的法律案情事实描述（类似法院裁判文书的“经审理查明”部分）。
        
        要求：
        1. 剔除情绪化表达，只保留客观事实（时间、地点、人物、动机、手段、结果、涉案金额等）。
        2. 使用规范的刑法术语（例如：将“偷”改为“秘密窃取”，将“打”改为“殴打致人轻伤/重伤”，将“骗”改为“虚构事实隐瞒真相骗取”）。
        3. 浓缩精炼，字数控制在200字以内。
        4. 直接输出改写后的文本，不要包含任何多余的寒暄、解释或“改写如下”之类的废话。
        
        原始口语描述：{raw_fact}"""

        response = client.chat.completions.create(
            model="qwen-max",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1 # 降温，让模型保持极其冷静和客观
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"大模型润色失败: {e}")
        return raw_fact # 兜底策略：如果大模型罢工，就原样退回，用大白话去预测

# ========================================== #
# 改造原本的预测接口
# ========================================== #
@router.post("/predict")
def predict_case(request: CaseRequest):
    global prediction_service
    if prediction_service is None:
        try:
            prediction_service = LegalPredictionService()
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"PyTorch模型加载失败: {str(e)}")
    
    if not request.fact.strip():
        raise HTTPException(status_code=400, detail="案情描述不能为空")
        
    # 🎯 魔法发生的地方：1. 先用大模型润色
    refined_fact = rewrite_fact_with_llm(request.fact)
        
    # 🎯 2. 将纯正的“法言法语”喂给 PyTorch 神经网络
    result = prediction_service.predict(refined_fact)
    
    # 🎯 3. 将润色后的文本一并打包返回给前端，让用户看到 AI 的努力
    result["refined_fact"] = refined_fact
    result["original_fact"] = request.fact
    
    return result