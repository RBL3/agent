from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel


class ToolParameter(BaseModel):
    """工具参数定义"""

    name: str
    type: str
    description: str
    required: bool = True
    items: list[ToolParameter] | None = None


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

    def to_openai_schema(self):

        parameters = self.get_parameters()
        print(f"### {parameters}")

        properties = {}
        required = []

        for param in parameters:
            prop = {"type": param.type, "description": param.description}

            if param.type == "array" and not param.items:
                prop["items"] = self.to_openai_schema(param.items)

            properties[param.name] = prop

            # 收集必需参数
            if param.required:
                required.append(param.name)

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }
