"""
Minimal REPL for talking to the agent.

    OPENAI_API_KEY=... python -m src.cli

Type /quit to exit. Extend this however you need.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from openai import OpenAI, OpenAIError

from src.agent import GROQ_MODEL, Agent


def groq_agent() -> Agent:
    if os.environ.get("OPENAI_CUSTOM_HEADERS", "").strip():
        # The SDK forwards these headers to custom endpoints too.
        raise SystemExit("Unset OPENAI_CUSTOM_HEADERS for the Groq command to keep those headers private.")
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        key_file = Path.home() / ".config/sparta-market-agent/groq-api-key"
        try:
            key = key_file.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            pass
        except (OSError, UnicodeError):
            raise SystemExit(f"Could not read the Groq key file at {key_file}.") from None
        if not key:
            raise SystemExit(f"Set GROQ_API_KEY or save the key in {key_file}.")
    client = OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1", organization="", project="")
    return Agent(client=client, model=GROQ_MODEL)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Look up synthetic settlements, historical moves, volatility and desk notes.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--offline", action="store_true", help="Run local market-data queries with no API calls.")
    modes.add_argument("--groq", action="store_true", help="Use GroqCloud for natural-language routing.")
    args = parser.parse_args(argv)
    if args.groq:
        agent = groq_agent()
    else:
        try:
            agent = Agent(offline=args.offline)
        except OpenAIError:
            raise SystemExit("Check OPENAI_API_KEY to use the model, or run with --offline.") from None
    if args.offline:
        print("Offline mode. Try “where's Brent?”, “Brent vs WTI today?” or “what’s going on in gasoline?”")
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
