import os
from dataclasses import dataclass, field
from typing import Any, Generator, Literal, TypeAlias

from openai import OpenAI

SUPPORTED_PROVIDERS: TypeAlias = Literal[
    "deepseek",
    "modelscope",
    "gemini",
]


@dataclass
class LLMResponse:
    """大模型完整响应。"""

    content: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    role: str = "assistant"
    raw_message: Any = None


@dataclass
class LLMStreamEvent:
    """大模型流式响应事件。"""

    type: Literal["content", "tool_call", "done"]
    content: str | None = None
    tool_call: dict[str, Any] | None = None
    finish_reason: str | None = None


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
                "model_id": os.getenv("DEEPSEEK_MODEL_ID"),
                "base_url": os.getenv("DEEPSEEK_API_URL") or "https://api.deepseek.com",
                "api_key": os.getenv("DEEPSEEK_API_KEY"),
            }
        elif self._provider == "modelscope":
            return {
                "model_id": os.getenv("MODELSPACE_MODEL_ID"),
                "base_url": os.getenv("MODELSPACE_API_URL")
                or "https://api-inference.modelscope.cn/v1/",
                "api_key": os.getenv("MODELSPACE_API_KEY"),
            }
        else:
            return {
                "model_id": os.getenv("GEMINI_MODEL_ID"),
                "base_url": os.getenv("GEMINI_BASE_URL"),
                "api_key": os.getenv("GEMINI_API_KEY"),
            }

    def _create_client(self):
        return OpenAI(
            api_key=self._api_key,
            base_url=self._base_url,
            timeout=self._timeout,
        )

    def _build_response(self, choice) -> LLMResponse:
        """将 SDK 响应转换为统一响应结构。"""

        msg = choice.message

        return LLMResponse(
            content=msg.content,
            tool_calls=[call.model_dump() for call in (msg.tool_calls or [])],
            finish_reason=choice.finish_reason,
            role=msg.role,
            raw_message=msg,
        )

    # TODO 设计 message 类
    def think(
        self,
        message: list[dict[str, Any]],
        **kwargs: Any,
    ) -> Generator[LLMStreamEvent, None, None]:
        """流式调用大模型，支持文本和工具调用。"""

        print(f"🧠 正在调用 {self._model_id} 模型...")

        try:
            response = self._client.chat.completions.create(
                model=self._model_id,
                messages=message,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                stream=True,
                tools=kwargs.get("tools") or None,
                tool_choice=kwargs.get("tool_choice") or "auto",
            )

            # 暂存分片工具调用
            tool_calls: dict[int, dict[str, Any]] = {}

            for chunk in response:
                if not chunk.choices:
                    continue

                choice = chunk.choices[0]
                delta = choice.delta

                # 文本内容
                if delta.content:
                    yield LLMStreamEvent(
                        type="content",
                        content=delta.content,
                    )

                # 工具调用参数聚合
                if delta.tool_calls:
                    for tool_delta in delta.tool_calls:
                        index = tool_delta.index

                        if index not in tool_calls:
                            tool_calls[index] = {
                                "id": "",
                                "type": "function",
                                "function": {
                                    "name": "",
                                    "arguments": "",
                                },
                            }

                        current = tool_calls[index]

                        if tool_delta.id:
                            current["id"] = tool_delta.id

                        if tool_delta.type:
                            current["type"] = tool_delta.type

                        if tool_delta.function:
                            if tool_delta.function.name:
                                current["function"]["name"] += tool_delta.function.name

                            if tool_delta.function.arguments:
                                current["function"]["arguments"] += (
                                    tool_delta.function.arguments
                                )

                # 模型响应结束
                if choice.finish_reason:
                    for tool_call in tool_calls.values():
                        yield LLMStreamEvent(
                            type="tool_call",
                            tool_call=tool_call,
                        )

                    yield LLMStreamEvent(
                        type="done",
                        finish_reason=choice.finish_reason,
                    )

        except Exception as e:
            print(f"❌ 调用LLM API时发生错误: {e}")
            raise

    def invoke(
        self,
        message: list[dict[str, Any]],
        **kwargs: Any,
    ) -> LLMResponse:
        """非流式调用大模型。"""

        print(f"🧠 正在调用 {self._model_id} 模型...")

        try:
            response = self._client.chat.completions.create(
                model=self._model_id,
                messages=message,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                stream=False,
                tools=kwargs.get("tools") or None,
                tool_choice=kwargs.get("tool_choice") or "auto",
            )

            print("✅ 大语言模型响应成功:")

            return self._build_response(response.choices[0])

        except Exception as e:
            print(f"❌ 调用LLM API时发生错误: {e}")
            raise

    def stream_invoke(
        self,
        message: list[dict[str, Any]],
        **kwargs: Any,
    ) -> Generator[LLMStreamEvent, None, None]:
        yield from self.think(message, **kwargs)
