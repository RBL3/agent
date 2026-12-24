import json
from pathlib import Path
from typing import Any

from ..tool import Tool, ToolParameter


class OrderQueryTool(Tool):
    """订单查询工具"""

    def __init__(self):
        super().__init__(
            name="order_query",
            description='查询订单信息工具, 工具参数字段input, 例如: {{"input": "订单号"}}',
        )

    def run(self, parameters: dict[str, Any]):
        expression = parameters.get("input", "")
        try:
            json_file = Path("./src/developer_assistant/data/orders.json")
            with json_file.open("r", encoding="utf-8") as f:
                data = json.load(f)
            for order in data.get("orders", []):
                if order.get("order_id") == expression:
                    return order
        except Exception as e:
            print(f"未找到文件{e}")
            raise

    def get_parameters(self):
        print("@@@")
        return [
            ToolParameter(
                name="input",
                type="string",
                description="要查询的订单号",
                required=True,
            )
        ]
