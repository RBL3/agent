import os
from venv import logger

import openai


class LLMClient:
    """
    一个通用的LLM客户端，用于调用任何兼容OpenAI接口的服务。
    """

    def __init__(self, model=None, apiKey=None, baseUrl=None, timeout=None):
        """
        初始化客户端。优先使用传入参数，如果未提供，则从环境变量加载。
        """
        self.model = model or os.getenv("LLM_MODEL_ID")
        apiKey = apiKey or os.getenv("LLM_API_KEY")
        baseUrl = baseUrl or os.getenv("LLM_BASE_URL")
        timeout = timeout or int(os.getenv("LLM_TIMEOUT", 60))

        if not all([self.model, apiKey, baseUrl]):
            raise ValueError("模型ID、API密钥和服务地址必须被提供或在.env文件中定义。")

        self.client = openai.OpenAI(api_key=apiKey, base_url=baseUrl, timeout=timeout)

    def think(self, messages: list[dict[str, str]], temperature: float = 0):
        """
        调用大语言模型进行思考，并返回其响应。
        """
        print(f"🧠 正在调用 {self.model} 模型...")
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                stream=True,
            )

            # 处理流式响应
            print("✅ 大语言模型响应成功:")
            collected_content = []
            for chunk in response:
                if not chunk.choices:
                    continue
                content = chunk.choices[0].delta.content or ""
                print(content, end="", flush=True)
                collected_content.append(content)
            print()  # 在流式输出结束后换行
            return "".join(collected_content)

        except openai.APITimeoutError as e:
            logger.warning("chat.completions 请求超时: %s", e)
            raise
        except openai.APIConnectionError as e:
            logger.warning("chat.completions 连接失败: %s", e.__cause__ or e)
            raise
        except openai.RateLimitError as e:
            logger.warning("chat.completions 触发限流或配额限制: %s", e)
            raise
        except openai.AuthenticationError as e:
            logger.error("chat.completions 鉴权失败: %s", e)
            raise
        except openai.BadRequestError as e:
            logger.error("chat.completions 请求参数错误: %s", e)
            raise
        except openai.APIStatusError as e:
            logger.error(
                "chat.completions 状态异常 [status=%s, request_id=%s]: %s",
                e.status_code,
                e.request_id,
                e,
            )
            raise
        except openai.OpenAIError as e:
            logger.error("OpenAI SDK 调用异常: %s", e)
            raise
