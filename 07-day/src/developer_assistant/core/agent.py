from abc import ABC, abstractmethod

from .llm import AgentLLM


class Agent(ABC):
    """agent"""

    def __init__(self, llm: AgentLLM, system_prompt: str = ""):
        if not llm:
            print("无模型实例")
            raise Exception("无模型实例")

        self._memory = []

    @abstractmethod
    def run(self, input_text: str):
        pass

    def add_message(self, message: dict[str, str]):
        """添加消息到历史记录"""
        self._memory.append(message)

    def clear_history(self):
        """清空历史记录"""
        self._memory.clear()

    def get_history(self) -> list[dict[str, str]]:
        """获取历史记录"""
        return self._memory.copy()
