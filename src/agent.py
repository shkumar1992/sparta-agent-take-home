"""
Your agent lives here.

Constraints (see README):
- Use the `openai` package directly. No agent frameworks.
- `market_tools` is the only data source. Don't modify it.

The CLI calls `Agent.handle(message)` and prints the string it returns.
Everything else (structure, extra modules, storage, prompts, the signature itself) is up to you.
"""

from __future__ import annotations

from openai import OpenAI

from src import market_tools  # noqa: F401  (you'll want this)


class Agent:
    def __init__(self, client: OpenAI | None = None) -> None:
        self.client = client or OpenAI()

    def handle(self, message: str) -> str:
        """Take one user message and return the agent's reply."""
        raise NotImplementedError("This is where you come in.")
