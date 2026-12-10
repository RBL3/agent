import ast

from llm.llm_client import LLMClient
from planner.prompt import PLANNER_PROMPT_TEMPLATE


class Planner:
    def __init__(self, llm_client: "LLMClient"):
        self.llm_client = llm_client

    def plan(self, question: str) -> str:
        """
        根据用户问题生成一个行动计划。
        """
        # 格式化提示词
        prompt = PLANNER_PROMPT_TEMPLATE.format(question=question)
        messages = [{"role": "user", "content": prompt}]
        print("--- 正在生成计划 ---")
        response_text = self.llm_client.think(messages=messages) or ""

        try:
            # 找到```python和```之间的内容
            plan_str = response_text.split("```python")[1].split("```")[0].strip()
            # 使用ast.literal_eval来安全地执行字符串，将其转换为Python列表
            plan = ast.literal_eval(plan_str)
            return plan if isinstance(plan, list) else []
        except (ValueError, SyntaxError, IndexError) as e:
            print(f"❌ 解析计划时出错: {e}")
            print(f"原始响应: {response_text}")
            return []
        except Exception as e:
            print(f"❌ 解析计划时发生未知错误: {e}")
            return []
