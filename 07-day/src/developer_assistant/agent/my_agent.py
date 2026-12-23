import re

from ..core import Agent, AgentLLM
from ..tools.tool import ToolRegistry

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

# 可调用工具
{tools}
"""


class MyAgent(Agent):
    def __init__(
        self,
        llm: AgentLLM,
        system_prompt: str | None = None,
        tool_registry: ToolRegistry | None = None,
    ):
        super().__init__()
        self.llm = llm
        # 初始化系统提示
        self.system_prompt = system_prompt or prompt.format(tools="无工具")
        # self.add_message({"role": "system", "content": self.system_prompt})
        self._tool_registry = tool_registry

    def _get_enhanced_system_prompt(self) -> str:
        """构建增强的系统提示词，包含工具信息"""
        base_prompt = self.system_prompt or "你是一个有用的AI助手。"

        if not self._tool_registry:
            return base_prompt

        # 获取工具描述
        tools_description = self._tool_registry.get_tools_description()
        print(f"工具描述: {tools_description}")
        if not tools_description or tools_description == "暂无可用工具":
            return base_prompt

        tools_section = "\n\n## 可用工具\n"
        tools_section += "你可以使用以下工具来帮助回答问题：\n"
        tools_section += tools_description + "\n"

        tools_section += "\n## 工具调用格式\n"
        tools_section += "当需要使用工具时，请使用以下格式：\n"
        tools_section += "`[TOOL_CALL:{tool_name}:{parameters}]`\n\n"

        tools_section += "### 参数格式说明\n"
        tools_section += "1. **多个参数**：使用 `key=value` 格式，用逗号分隔\n"
        tools_section += "   示例：`[TOOL_CALL:calculator_multiply:a=12,b=8]`\n"
        tools_section += (
            "   示例：`[TOOL_CALL:filesystem_read_file:path=README.md]`\n\n"
        )
        tools_section += "2. **单个参数**：直接使用 `key=value`\n"
        tools_section += "   示例：`[TOOL_CALL:search:query=Python编程]`\n\n"
        tools_section += "3. **简单查询**：可以直接传入文本\n"
        tools_section += "   示例：`[TOOL_CALL:search:Python编程]`\n\n"

        tools_section += "### 重要提示\n"
        tools_section += "- 参数名必须与工具定义的参数名完全匹配\n"
        tools_section += '- 数字参数直接写数字，不需要引号：`a=12` 而不是 `a="12"`\n'
        tools_section += "- 文件路径等字符串参数直接写：`path=README.md`\n"
        tools_section += (
            "- 工具调用结果会自动插入到对话中，然后你可以基于结果继续回答\n"
        )
        return base_prompt + tools_section

    def run(self, input_text: str) -> str:
        """运行agent"""
        system_prompt = self._get_enhanced_system_prompt()
        current_message = {"role": "user", "content": input_text}
        self.add_message(current_message)
        response = self.llm.invoke(
            [{"role": "system", "content": system_prompt}] + self.get_history()
        )
        print(f"输出: {response}")
        self.add_message({"role": "assistant", "content": response})
        tool_calls = self._parse_tool_calls(response)

        if tool_calls:
            tool_results = []
            for call in tool_calls:
                result = self._execute_tool_call(call["tool_name"], call["parameters"])
                print(f"调用: {result}")
                tool_results.append(result)
                # 从响应中移除工具调用标记
            tool_results_text = "\n\n".join(tool_results)
            print(f"返回结果{tool_results_text}")
            self.add_message(
                {
                    "role": "user",
                    "content": f"工具执行结果：\n{tool_results_text}\n\n请基于这些结果给出完整的回答。",
                }
            )
            response = self.llm.invoke(
                [{"role": "system", "content": system_prompt}] + self.get_history()
            )

        return response

    def _parse_tool_calls(self, text: str) -> list:
        """解析文本中的工具调用"""
        pattern = r"\[TOOL_CALL:([^:]+):([^\]]+)\]"
        matches = re.findall(pattern, text)

        tool_calls = []
        for tool_name, parameters in matches:
            tool_calls.append(
                {
                    "tool_name": tool_name.strip(),
                    "parameters": parameters.strip(),
                    "original": f"[TOOL_CALL:{tool_name}:{parameters}]",
                }
            )

        return tool_calls

    def _execute_tool_call(self, tool_name: str, parameters: str) -> str:
        """执行工具调用"""
        if not self._tool_registry:
            return f"❌ 错误：未配置工具注册表"

        try:
            # 获取Tool对象
            tool = self._tool_registry.get_tool(tool_name)
            if not tool:
                return f"❌ 错误：未找到工具 '{tool_name}'"

            # 智能参数解析
            param_dict = self._parse_tool_parameters(tool_name, parameters)

            # 调用工具
            result = tool.run(param_dict)
            return f"🔧 工具 {tool_name} 执行结果：\n{result}"

        except Exception as e:
            return f"❌ 工具调用失败：{str(e)}"

    def _parse_tool_parameters(self, tool_name: str, parameters: str) -> dict:
        """智能解析工具参数"""
        param_dict = {}
        try:
            if "=" in parameters:
                # 格式: key=value 或 action=search,query=Python
                if "," in parameters:
                    # 多个参数：action=search,query=Python,limit=3
                    pairs = parameters.split(",")
                    for pair in pairs:
                        if "=" in pair:
                            key, value = pair.split("=", 1)
                            param_dict[key.strip()] = value.strip()
                else:
                    # 单个参数：key=value
                    key, value = parameters.split("=", 1)
                    param_dict[key.strip()] = value.strip()

            return param_dict

        except Exception as e:
            print("参数解析失败")
            raise
