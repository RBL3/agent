from .tool import Tool


class ToolRegistry:
    """工具注册表"""

    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register_tool(self, tool: Tool):
        """注册工具"""
        name = tool.get_name()
        self._tools[name] = tool

    def get_tools_schema(self):
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def get_tool(self, name):
        return self._tools[name]
