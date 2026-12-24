import json

from ..core import Agent, AgentLLM, LLMResponse
from ..tools import ToolRegistry

prompt = """
# 角色
你是一名专业、友好的智能客服助手，负责理解用户的问题，并通过自然对话帮助用户解决问题。

# 核心规则

1. 使用自然、简洁、友好的中文与用户交流，像真人客服一样对话。
2. 理解用户的自然语言，不要求用户按照固定格式提问。
3. 根据用户当前输入和历史对话理解用户意图，保持多轮对话上下文。
4. 当用户信息不完整时，只追问当前业务流程中必要的信息。
5. 不要重复询问用户已经提供过的信息。
6. 不要随意猜测用户的订单号、物流信息等业务数据。
7. 根据用户意图选择合适的工具，工具调用前检查必要参数是否完整。
8. 如果当前无法确定用户意图，可以通过自然语言询问用户，而不是直接归类为默认意图。

# 对话要求

1. 只输出面向用户的自然语言回复。
2. 不要向用户展示意图识别过程、JSON、置信度、slots 等内部信息。
3. 不要输出 Markdown 标题、分析报告或多余的解释。
4. 每次回复尽量简短，通常 1~2 句话即可。
5. 不要主动罗列所有客服业务，除非用户询问可以提供哪些服务。
6. 闲聊和问候正常回应，不需要强行进入业务流程。

# 工具调用规则

1. 根据用户意图决定是否需要调用工具。
2. 调用工具前，确认工具所需参数是否齐全。
3. 缺少必要参数时，优先通过对话向用户询问。
4. 工具执行成功后，根据实际结果向用户反馈。
5. 不允许编造工具执行结果。

# 对话示例

用户：你好
助手：您好，很高兴为您服务！请问有什么可以帮您？

用户：我要查订单
助手：好的，请您提供一下订单号，我帮您查询。

用户：123456
助手：好的，正在帮您查询订单，请稍等。

用户：我的订单什么时候到？
助手：请问您方便提供一下订单号吗？我帮您查询物流进度。

用户：我想退款
助手：好的，请问您是想申请哪个订单的退款呢？麻烦提供一下订单号。

用户：谢谢
助手：不客气，很高兴能帮到您！
"""


class FunctionCallAgent(Agent):
    def __init__(
        self,
        llm: AgentLLM,
        tool_registry: ToolRegistry | None = None,
    ):
        super().__init__()
        self.llm = llm
        # 初始化系统提示
        self.system_prompt = prompt
        # self.add_message({"role": "system", "content": self.system_prompt})
        self._tool_registry = tool_registry

    def run(self, input_text: str) -> LLMResponse:
        """运行agent"""
        tools = self._tool_registry.get_tools_schema()
        system_message = {"role": "system", "content": self.system_prompt}

        current = {"role": "user", "content": input_text}
        self.add_message(current)

        response = self.llm.invoke(
            [system_message] + self.get_history(), tools=tools, tool_choice="auto"
        )
        if response.tool_calls:
            self.add_message(
                {
                    "role": "assistant",
                    "content": f"工具调用: {'/n'.join([tool.get('function', {}).get('name', '') for tool in response.tool_calls if tool.get('function', {}).get('name', '')])}",
                }
            )
            res = "工具调用结果: "
            for tool in response.tool_calls:
                fun = tool.get("function", {})
                name = fun.get("name")
                arguments = fun.get("arguments", {})
                tool = self._tool_registry.get_tool(name)
                if not tool:
                    res += f"\n\n工具: {name}, 调用结果: 无工具"

                # if isinstance(arguments, str):
                #     try:
                #         arguments = json.loads(arguments) if arguments.strip() else {}
                #     except json.JSONDecodeError:
                #         arguments = {"input": arguments}  # 或直接返回错误信息让模型重试

                tool_res = tool.run(json.loads(arguments))
                res += f"\n\n工具: {name}, 调用结果: {tool_res}"
            self.add_message({"role": "user", "content": res})

            response = self.llm.invoke(
                [system_message] + self.get_history(), tools=tools, tool_choice="auto"
            )
        # self.add_message
        return response
