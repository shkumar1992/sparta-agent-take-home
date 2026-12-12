"""
Minimal REPL for talking to the agent.

    OPENAI_API_KEY=... python -m src.cli

Type /quit to exit. Extend this however you need.
"""

from __future__ import annotations

from src.agent import Agent


def main() -> None:
    agent = Agent()
    print("Type /quit to exit")

    while True:
        try:
            msg = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not msg:
            continue
        if msg == "/quit":
            break
        print(agent.handle(msg))


if __name__ == "__main__":
    main()
