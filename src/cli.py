"""
Minimal REPL for talking to the agent.

    OPENAI_API_KEY=... python -m src.cli

Type /quit to exit. Extend this however you need.
"""

from __future__ import annotations

import argparse

from openai import OpenAIError

from src.agent import Agent


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Look up synthetic settlement prices.")
    parser.add_argument("--offline", action="store_true", help="Run local price lookups with no API calls.")
    args = parser.parse_args(argv)
    try:
        agent = Agent(offline=args.offline)
    except OpenAIError:
        raise SystemExit("Check OPENAI_API_KEY to use the model, or run with --offline.") from None
    if args.offline:
        print("Offline mode. Try “where's brent?” followed by “and a week ago?”")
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
