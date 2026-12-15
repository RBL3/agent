from core.agent import Agent
from core.llm import HelloAgentsLLM
from core.message import Message


class MyAgent(Agent):
    def __init__(
        self, name: str, llm: HelloAgentsLLM, system_prompt: str | None = None
    ):
        super().__init__(name, llm, system_prompt)

    def run(self, input_text: str) -> str:
        # 在这里实现你的Agent逻辑
        system_message = Message(content=self.system_prompt, role="system")
        message = Message(content=input_text, role="user")
        self.add_message(message)
        messages = [system_message.to_dict()] + [
            msg.to_dict() for msg in self.get_history()
        ]
        response = self.llm.think(messages)
        for msg in response:
            print(msg)


def main():
    llm = HelloAgentsLLM(provider="deepseek")
    agent = MyAgent(
        name="MyAgent",
        llm=llm,
        system_prompt="你是一个人工客服, 你需要用最简短的话回复我的问题",
    )

    while True:
        user_input = input("User: ")
        if user_input.lower() in ["exit", "quit"]:
            break
        agent.run(user_input)


if __name__ == "__main__":
    main()
