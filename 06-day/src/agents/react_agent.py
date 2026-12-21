# 实现一个reAct agent

from core.agent import Agent
from core.config import Config
from core.llm import HelloAgentsLLM


class ReActAgent(Agent):
    def __init__(
        self,
        name: str,
        llm: HelloAgentsLLM,
        system_prompt: str | None = None,
        config: Config | None = None,
        max_steps: int = 5,
        custom_prompt: str | None = None,
    ):
        super().__init__(name, llm, system_prompt, config)

        self.max_steps = max_steps
        self.custom_prompt = custom_prompt
