import os
from typing import Literal, TypeAlias

from openai import OpenAI

SUPPORTED_PROVIDERS: TypeAlias = Literal[
    "deepseek",
    "modelscope",
    "gemini",
]


class AgentLLM:
    def __init__(
        self,
        model_id: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        provider: SUPPORTED_PROVIDERS = "deepseek",
        temperature: float = 0.7,
        max_tokens: int | None = None,
        timeout: int | None = None,
    ):
        self._provider = provider
        defaule_conf = self._get_short_model_config()

        self._model_id = model_id or defaule_conf.get("model_id")
        self._base_url = base_url or defaule_conf.get("base_url")
        self._api_key = api_key or defaule_conf.get("api_key")
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout = timeout or 60

        self._client = self._create_client()

    def _get_short_model_config(self):
        if not self._provider:
            return None

        if self._provider == "deepseek":
            return {
                "model_id": os.getenv("DEEPSEEK_MODEL_ID") or "deepseek-flash",
                "base_url": os.getenv("DEEPSEEK_API_URL") or "https://api.deepseek.com",
                "api_key": os.getenv("DEEPSEEK_API_KEY"),
            }
        elif self._provider == "modelscope":
            {
                "model_id": os.getenv("MODELSPACE_MODEL_ID") or "deepseek-flash",
                "base_url": os.getenv("MODELSPACE_API_URL")
                or "https://api-inference.modelscope.cn/v1/",
                "api_key": os.getenv("MODELSPACE_API_KEY"),
            }
        else:
            return {
                "model_id": os.getenv("GEMINI_MODEL_ID") or "deepseek-flash",
                "base_url": os.getenv("GEMINI_BASE_URL") or "https://api.deepseek.com",
                "api_key": os.getenv("GEMINI_API_KEY"),
            }

    def _create_client(self):
        return OpenAI(
            api_key=self._api_key, base_url=self._base_url, timeout=self._timeout
        )

    # TODO 设计message类
    def think(self, message: list[dict[str, str]]):
        """调用大模型"""
        print(f"🧠 正在调用 {self._model_id} 模型...")

        try:
            response = self._client.chat.completions.create(
                model=self._model_id,
                messages=message,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                stream=True,
            )
        except Exception as e:
            print(f"❌ 调用LLM API时发生错误: {e}")
            raise

        print("✅ 大语言模型响应成功:")

        for chunk in response:
            content = chunk.choices[0].delta.content or ""
            yield content

    def invoke(self, message: list[dict[str, str]]):
        print(f"🧠 正在调用 {self._model_id} 模型...")
        try:
            response = self._client.chat.completions.create(
                model=self._model_id,
                messages=message,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                stream=False,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"❌ 调用LLM API时发生错误: {e}")
            raise

    def stream_invoke(self, message: list[dict[str, str]]):
        yield from self.think(message)
