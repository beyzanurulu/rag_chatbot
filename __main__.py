import argparse
import asyncio

from . import Chatbot


async def run_once(question: str, user_id: str, chat_id: str) -> None:
    bot = Chatbot()
    async for token in bot.chat(user_id, chat_id, question):
        print(token, end="")
    print()


async def run_interactive(user_id: str, chat_id: str) -> None:
    bot = Chatbot()
    print("Interactive mode. Type 'exit' to quit.\n")
    while True:
        try:
            prompt = input("You: ")
        except EOFError:
            break
        if not prompt or prompt.strip().lower() in {"exit", "quit", "q"}:
            break
        print("Bot: ", end="")
        async for token in bot.chat(user_id, chat_id, prompt):
            print(token, end="")
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG chatbot (Gemini + FAISS)")
    parser.add_argument("--question", type=str, default=None, help="Single question to ask")
    parser.add_argument("--user", type=str, default="u1", help="User ID")
    parser.add_argument("--chat", type=str, default="c1", help="Chat ID")
    args = parser.parse_args()

    if args.question:
        asyncio.run(run_once(args.question, args.user, args.chat))
    else:
        asyncio.run(run_interactive(args.user, args.chat))


if __name__ == "__main__":
    main()


