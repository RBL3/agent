from core.llm import HelloAgentsLLM


def main():
    llm = HelloAgentsLLM(
        provider="gemini",
    )

    print("ModelScope Response:")

    for chunk in llm.think(
        [
            {
                "role": "user",
                "content": "请用中文写一首关于春天的诗。",
            }
        ]
    ):
        print(chunk, end="", flush=True)

    print()


if __name__ == "__main__":
    main()
