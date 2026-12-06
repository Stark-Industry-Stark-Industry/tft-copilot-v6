"""HTTPS transport for providers accepting Chat Completions JSON schemas."""
from dataclasses import dataclass
import json
import os
from urllib.parse import urlsplit


@dataclass(frozen=True, slots=True)
class StrategyTransport:
    endpoint: str
    model: str

    def __post_init__(self):
        parts = urlsplit(self.endpoint)
        if parts.scheme != "https" or not parts.hostname or parts.username or parts.password or not self.model:
            raise ValueError("an HTTPS strategy endpoint and model are required")

    def __call__(self, context, schema, timeout):
        import httpx
        key = os.environ.get("TFT_LLM_API_KEY")
        if not key:
            raise RuntimeError("strategic API key is not configured")
        content = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "依据本局 JSON 数据给出两句短中文。仅使用已列出的标识，缺失数据不猜测。"},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
            ],
            "response_format": {"type": "json_schema", "json_schema": {"name": "tft_strategy",
                                "strict": True, "schema": schema}},
        }
        try:
            response = httpx.post(self.endpoint, headers={"Authorization": f"Bearer {key}"}, json=content,
                                  timeout=timeout, follow_redirects=False)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, TypeError) as error:
            raise RuntimeError("strategy response unavailable") from error
