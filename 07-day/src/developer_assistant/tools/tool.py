from abc import ABC, abstractmethod
from typing import Any, Callable

from pydantic import BaseModel


class ToolParameter(BaseModel):
    """工具参数定义"""

    name: str
    type: str
    description: str
    required: bool = True


class Tool(ABC):
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    def get_name(self):
        return self.name

    def get_description(self):
        return self.description

    @abstractmethod
    def run(self, parameters: dict[str, Any]) -> Any:
        """执行工具"""
        pass

    @abstractmethod
    def get_parameters(self) -> list[ToolParameter]:
        """获取工具参数定义"""
        pass


class ToolRegistry:
    """注册工具表"""

    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def get_tool(self, name: str) -> Tool | None:
        """获取Tool对象"""
        return self._tools.get(name)

    def register_tool(self, tool: Tool):
        """注册工具"""
        name = tool.get_name()
        self._tools[name] = tool

    def list_tools(self):
        return list(self._tools.keys())

    def execute_tool(self, name: str, input_text: str):
        if name in self._tools:
            tool = self._tools[name]
            tool.run({"input": input_text})

    def get_tools_description(self) -> str:
        """
        获取所有可用工具的格式化描述字符串

        Returns:
            工具描述字符串，用于构建提示词
        """
        descriptions = []

        # Tool对象描述
        for tool in self._tools.values():
            descriptions.append(f"- {tool.name}: {tool.description}")

        return "\n".join(descriptions) if descriptions else "暂无可用工具"
