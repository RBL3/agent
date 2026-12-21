# from core import Agent, HelloAgentsLLM, Message


# class MyAgent(Agent):
#     def __init__(
#         self, name: str, llm: HelloAgentsLLM, system_prompt: str | None = None
#     ):
#         super().__init__(name, llm, system_prompt)

#     def run(self, input_text: str) -> str:
#         # 在这里实现你的Agent逻辑
#         system_message = Message(content=self.system_prompt, role="system")
#         message = Message(content=input_text, role="user")
#         self.add_message(message)
#         messages = [system_message.to_dict()] + [
#             msg.to_dict() for msg in self.get_history()
#         ]
#         response = self.llm.think(messages)
#         for msg in response:
#             print(msg)


# def main():
#     llm = HelloAgentsLLM(provider="deepseek")
#     agent = MyAgent(
#         name="MyAgent",
#         llm=llm,
#         system_prompt="你是一个人工客服, 你需要用最简短的话回复我的问题",
#     )

#     while True:
#         user_input = input("User: ")
#         if user_input.lower() in ["exit", "quit"]:
#             break
#         agent.run(user_input)


# if __name__ == "__main__":
#     main()


from agents.simple_agent import SimpleAgent
from core.agent import HelloAgentsLLM
from tools.builtin.search import SearchTool
from tools.registry import ToolRegistry


def main():
    tool_registry = ToolRegistry()

    search_tool = SearchTool()
    tool_registry.register_tool(search_tool)
    llm = HelloAgentsLLM(provider="deepseek")
    basic_agent = SimpleAgent(
        name="SimpleAgent",
        llm=llm,
        system_prompt="你是一个友好的AI助手，请用简洁明了的方式回答问题。",
        tool_registry=tool_registry,  # 允许使用工具
    )
    response1 = basic_agent.run("帮我查询一下复仇者联盟5的票房")
    print(f"基础对话响应: {response1}\n")
    # search_response = search("复仇者联盟5的票房")
    # print(f"搜索工具响应: {search_response}\n")
    # tool = tool_registry.get_tool("search")
    # print(tool)


if __name__ == "__main__":
    main()
