from agent.PlanAndSolveAgent import PlanAndSolveAgent
from llm.llm_client import LLMClient


def main():
    gemini = LLMClient(model="gemini-4-hydrogen")
    llm = LLMClient()
    agent = PlanAndSolveAgent(gemini, llm)
    agent.run(
        "一个水果店周一卖出了15个苹果。周二卖出的苹果数量是周一的两倍。周三卖出的数量比周二少了5个。请问这三天总共卖出了多少个苹果？"
    )


if __name__ == "__main__":
    main()
