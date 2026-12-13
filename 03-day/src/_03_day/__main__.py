from llm.llm_client import LLMClient
from ReflectionAgent.ReflectionAgent import ReflectionAgent


def main():
    llm_client = LLMClient()
    agent = ReflectionAgent(llm_client)
    agent.run(
        "编写一个Python程序, 实现一个TODO List应用程序, 允许用户添加、完成、删除和查看任务。"
    )


if __name__ == "__main__":
    main()
