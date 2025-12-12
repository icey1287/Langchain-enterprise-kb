import os
import requests
from typing import List, Dict, Any, Optional
from langchain_core.language_models.llms import LLM
from langchain_core.language_models.llms import LLMResult
from langchain_core.embeddings import Embeddings

# 环境变量配置
ARK_API_KEY = os.getenv("ARK_API_KEY")
MODEL = os.getenv("MODEL")
EMBEDDER = os.getenv("EMBEDDER")
API_BASE = os.getenv("VULCAN_API_BASE", "https://api.volcengine.com")

# 请求头
HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {ARK_API_KEY}"
}

class VulcanLLM(LLM):
    max_tokens: int = 1024  # 类属性

    @property
    def _llm_type(self) -> str:
        return "vulcan"

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        payload = {
            "model": MODEL,
            "prompt": prompt,
            "max_tokens": self.max_tokens,
        }
        if stop:
            payload["stop"] = stop
        url = f"{API_BASE}/v1/model/generate"
        r = requests.post(url, json=payload, headers=HEADERS, timeout=30)
        r.raise_for_status()
        data = r.json()
        # 提取返回文本
        text = data.get("text") or data.get("result") or ""
        if isinstance(text, list):
            text = "\n".join([t.get("text", "") if isinstance(t, dict) else str(t) for t in text])
        return text

    def _identifying_params(self) -> Dict[str, Any]:
        return {"model": MODEL}

class VulcanEmbeddings(Embeddings):
    """Embeddings wrapper for Vulcan embedding model."""
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        payload = {
            "model": EMBEDDER,
            "input": text,
        }
        url = f"{API_BASE}/v1/embeddings"
        # 补全 embedding 请求逻辑
        r = requests.post(url, json=payload, headers=HEADERS, timeout=30)
        r.raise_for_status()
        data = r.json()
        # 按需调整返回字段（参考火山引擎实际返回结构）
        return data.get("data", [{}])[0].get("embedding", [])