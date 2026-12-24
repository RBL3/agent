from .agent.function_call_agent import FunctionCallAgent
from .agent.my_agent import MyAgent
from .core import AgentLLM
from .tools import ToolRegistry
from .tools.builtin.order_query import OrderQueryTool


def main():
    llm = AgentLLM(provider="gemini")

    # response = llm.invoke([{"role": "user", "content": "你好, 请问你是谁"}])

    # print(response)

    # generator = llm.stream_invoke([{"role": "user", "content": "你好, 请问你是谁"}])

    # while True:
    #     try:
    #         chunk = next(generator)
    #         print(chunk, end="", flush=True)
    #     except StopIteration:
    #         break
    tool_registry = ToolRegistry()
    tool_registry.register_tool(OrderQueryTool())
    # agent = MyAgent(llm=llm, tool_registry=tool_registry)
    agent = FunctionCallAgent(llm=llm, tool_registry=tool_registry)

    while True:
        user_input = input("User: ")
        if user_input.lower() in ["exit", "quit"]:
            break
        response = agent.run(user_input)
        print(f"🤖: {response.content}")
    # print(pow())
    # tool = OrderQueryTool()
    # o = tool.run(order_id="ORD202612001")
    # print(o)


if __name__ == "__main__":
    main()
