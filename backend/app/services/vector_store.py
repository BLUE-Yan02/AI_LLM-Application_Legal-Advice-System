import json
import logging
import os
import pickle
import numpy as np
from typing import List, Dict, Optional
from app.core.config import settings

logger = logging.getLogger(__name__)


def _get_embedding(text: str) -> List[float]:
    """使用通义千问 Embedding API 获取文本向量"""
    import requests
    url = "https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding/text-embedding"
    headers = {
        "Authorization": f"Bearer {settings.TONGYI_QIANWEN_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": "text-embedding-v3",
        "input": {"texts": [text]},
        "parameters": {"text_type": "document"},
    }
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return data["output"]["embeddings"][0]["embedding"]
    except Exception as e:
        logger.error(f"Embedding API failed: {e}")
        raise


def _get_embeddings(texts: List[str]) -> List[List[float]]:
    """批量获取文本向量（每次最多 10 条）"""
    import requests
    url = "https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding/text-embedding"
    headers = {
        "Authorization": f"Bearer {settings.TONGYI_QIANWEN_API_KEY}",
        "Content-Type": "application/json",
    }
    all_embeddings = []
    batch_size = 10
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        payload = {
            "model": "text-embedding-v3",
            "input": {"texts": batch},
            "parameters": {"text_type": "document"},
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            all_embeddings.extend(item["embedding"] for item in data["output"]["embeddings"])
        except Exception as e:
            logger.error(f"Batch embedding API failed at offset {i}: {e}")
            raise
    return all_embeddings


class LegalVectorStore:
    def __init__(self):
        self._enabled = bool(settings.TONGYI_QIANWEN_API_KEY) and settings.RAG_ENABLED
        if not self._enabled:
            reason = "RAG_ENABLED=false" if not settings.RAG_ENABLED else "missing API key"
            logger.info(f"Vector store is disabled ({reason})")
            return

        os.makedirs(settings.VECTOR_STORE_PATH, exist_ok=True)
        self._index_path = os.path.join(settings.VECTOR_STORE_PATH, "index.pkl")
        self._docs_path = os.path.join(settings.VECTOR_STORE_PATH, "documents.pkl")
        self._embeddings: List[np.ndarray] = []
        self._documents: List[Dict] = []
        self._load()
        logger.info(f"Vector store initialized: path={settings.VECTOR_STORE_PATH}, docs={len(self._documents)}")

    def _load(self):
        if os.path.exists(self._docs_path):
            try:
                with open(self._docs_path, "rb") as f:
                    self._documents = pickle.load(f)
                with open(self._index_path, "rb") as f:
                    self._embeddings = pickle.load(f)
                logger.info(f"Loaded {len(self._documents)} documents from disk")
            except Exception as e:
                logger.warning(f"Failed to load vector store from disk: {e}")
                self._embeddings = []
                self._documents = []

    def _save(self):
        with open(self._docs_path, "wb") as f:
            pickle.dump(self._documents, f)
        with open(self._index_path, "wb") as f:
            pickle.dump(self._embeddings, f)

    @property
    def enabled(self) -> bool:
        return self._enabled

    def add_documents(self, documents: List[Dict[str, str]]) -> int:
        if not self._enabled:
            logger.warning("Vector store disabled, cannot add documents")
            return 0

        texts = [d["content"] for d in documents]
        embeddings = _get_embeddings(texts)

        for i, doc in enumerate(documents):
            self._documents.append({
                "id": doc.get("id", f"doc_{len(self._documents)}"),
                "title": doc.get("title", ""),
                "content": doc["content"],
                "source": doc.get("source", ""),
                "category": doc.get("category", ""),
            })
            self._embeddings.append(np.array(embeddings[i], dtype=np.float32))

        self._save()
        logger.info(f"Added {len(documents)} documents to vector store")
        return len(documents)

    def search(self, query: str, top_k: Optional[int] = None) -> List[Dict]:
        if not self._enabled or not self._documents:
            return []

        k = min(top_k or settings.RAG_TOP_K, len(self._documents))
        query_emb = np.array(_get_embedding(query), dtype=np.float32)

        # 余弦相似度计算
        similarities = []
        for doc_emb in self._embeddings:
            sim = np.dot(query_emb, doc_emb) / (
                np.linalg.norm(query_emb) * np.linalg.norm(doc_emb) + 1e-10
            )
            similarities.append(sim)

        top_indices = np.argsort(similarities)[-k:][::-1]

        results = []
        for idx in top_indices:
            results.append({
                "content": self._documents[idx]["content"],
                "metadata": {
                    "title": self._documents[idx]["title"],
                    "source": self._documents[idx]["source"],
                    "category": self._documents[idx]["category"],
                },
                "distance": float(1 - similarities[idx]),
            })
        return results

    def count(self) -> int:
        return len(self._documents)

    def delete_all(self) -> None:
        self._documents = []
        self._embeddings = []
        self._save()
        logger.info("Vector store cleared")


vector_store = LegalVectorStore()
