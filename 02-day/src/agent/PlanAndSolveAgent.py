from executor.executor import Executor
from llm.llm_client import LLMClient
from planner.planner import Planner


class PlanAndSolveAgent:
    def __init__(
        self, planner_client: "LLMClient", executor_client: "LLMClient" = None
    ):
        """
        初始化智能体，同时创建规划器和执行器实例。
        """
        self.planner_client = planner_client
        self.executor_client = (
            executor_client or planner_client
        )  # 如果未提供执行器客户端，则使用规划器客户端
        self.planner = Planner(self.planner_client)
        self.executor = Executor(self.executor_client)

    def run(self, question: str):
        """
        运行智能体的完整流程:先规划，后执行。
        """
        print(f"\n--- 开始处理问题 ---\n问题: {question}")

        # 1. 调用规划器生成计划
        plan = self.planner.plan(question)

        # 检查计划是否成功生成
        if not plan:
            print("\n--- 任务终止 --- \n无法生成有效的行动计划。")
            return

        # 2. 调用执行器执行计划
        final_answer = self.executor.execute(question, plan)

        print(f"\n--- 任务完成 ---\n最终答案: {final_answer}")
