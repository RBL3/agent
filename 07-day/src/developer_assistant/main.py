from .core import AgentLLM


def main():
    # llm = AgentLLM(provider="gemini")

    # response = llm.stream_invoke([{"role": "user", "content": "你好, 请问你是谁"}])

    # print(response)

    # generator = llm.stream_invoke([{"role": "user", "content": "你好, 请问你是谁"}])

    # while True:
    #     try:
    #         chunk = next(generator)
    #         print(chunk, end="", flush=True)
    #     except StopIteration:
    #         break

    pass


if __name__ == "__main__":
    main()
