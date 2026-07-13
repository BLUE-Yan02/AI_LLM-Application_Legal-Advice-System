import requests
import json
import logging
from app.core.config import settings

logger = logging.getLogger(__name__)

class TongyiQianwenService:
    def __init__(self):
        self.api_key = settings.TONGYI_QIANWEN_API_KEY
        self.api_url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"
        self.stream_url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"
        logger.info(f"TongyiQianwenService initialized with API key: {self.api_key[:10] if self.api_key else 'EMPTY'}...")
    
    # ========================================== #
    # 👇 核心防御：数据清洗防火墙 (解决 400 报错)
    # ========================================== #
    def _clean_messages(self, raw_messages):
        """清洗历史消息，确保严格遵守大模型 API 的角色交替规范"""
        if not raw_messages:
            return [{"role": "user", "content": "你好"}]
            
        cleaned = []
        last_role = None
        
        for msg in raw_messages:
            role = msg.get("role")
            content = msg.get("content", "").strip()
            
            # 1. 过滤掉空消息
            if not content:
                continue
                
            # 2. 角色合并逻辑
            if role == last_role:
                # 如果当前角色和上一个角色一样，把内容拼接到上一句话里
                cleaned[-1]["content"] += "\n" + content
            else:
                # 角色正常交替，直接加入
                cleaned.append({"role": role, "content": content})
                last_role = role
                
        # 3. 兜底策略：如果清理完之后发现第一条是 assistant，API 会报错，强行改为 user
        if cleaned and cleaned[0]["role"] == "assistant":
            cleaned[0]["role"] = "user"
            
        # 打印出来方便你在终端看是不是清洗成功了
        logger.info(f"Cleaned messages for AI: {[m['role'] for m in cleaned]}")
        return cleaned

    def generate_response(self, messages):
        """
        Generate a response using Tongyi Qianwen API (non-streaming)
        """
        if not self.api_key:
            raise ValueError("Tongyi Qianwen API key not configured")
        
        # 🛡️ 启用清洗机制
        safe_messages = self._clean_messages(messages)
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": settings.LLM_MODEL,
            "input": {
                "messages": safe_messages
            },
            "parameters": {
                "result_format": "message"
            }
        }
        
        try:
            response = requests.post(
                self.api_url,
                headers=headers,
                data=json.dumps(payload)
            )
            response.raise_for_status()
            
            result = response.json()
            if "output" in result and "choices" in result["output"]:
                return result["output"]["choices"][0]["message"]["content"]
            else:
                raise ValueError(f"Unexpected response format: {result}")
        except requests.exceptions.RequestException as e:
            raise Exception(f"API request failed: {str(e)}")
        except (KeyError, IndexError) as e:
            raise Exception(f"Failed to parse API response: {str(e)}")
    
    def stream_generate_response(self, messages, model_name=None):
        """
        Generate a streaming response using Tongyi Qianwen API with SSE
        Yields chunks of text as they arrive
        """
        if not self.api_key:
            raise ValueError("Tongyi Qianwen API key not configured")
        
        current_model = model_name if model_name else settings.LLM_MODEL
        
        # 🛡️ 启用清洗机制
        safe_messages = self._clean_messages(messages)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream"
        }
        
        payload = {
            "model": current_model,
            "input": {
                "messages": safe_messages
            },
            "parameters": {
                "result_format": "message",
                "incremental_output": True
            }
        }
        
        try:
            response = requests.post(
                self.stream_url,
                headers=headers,
                data=json.dumps(payload),
                stream=True,
                timeout=60
            )
            # 如果依然报错 400，把后端的原始报错信息抛出来
            if response.status_code == 400:
                 error_detail = response.text
                 logger.error(f"DashScope 400 Error: {error_detail}")
                 raise Exception(f"API request failed: 400 Client Error - {error_detail}")
                 
            response.raise_for_status()
            
            buffer = ""
            for chunk in response.iter_lines():
                if chunk:
                    line = chunk.decode('utf-8')
                    
                    if not line.strip() or line.startswith(':'):
                        continue
                    
                    if line.startswith('data:'):
                        data_str = line[5:].strip()
                        try:
                            data = json.loads(data_str)
                            
                            if "output" in data and "choices" in data["output"]:
                                choices = data["output"]["choices"]
                                if choices and "message" in choices[0]:
                                    content = choices[0]["message"].get("content", "")
                                    if content:
                                        yield content
                            elif "usage" in data:
                                pass
                        except json.JSONDecodeError:
                            continue
            
            remaining = buffer[self._estimate_buffer_len():]
            if remaining:
                yield remaining
                
        except requests.exceptions.RequestException as e:
            raise Exception(f"API request failed: {str(e)}")
        except Exception as e:
            raise Exception(f"Streaming failed: {str(e)}")
    
    def _estimate_buffer_len(self):
        """Estimate buffer length - simplified version"""
        return 0