"""Conversational settlement price lookup over the desk's market data tools."""

from __future__ import annotations

import json
import os
import re
from datetime import date, timedelta

from openai import APIError, OpenAI
from openai.types.chat import ChatCompletionToolParam

from src import market_tools


GROQ_MODEL = "openai/gpt-oss-20b"


class Agent:
    def __init__(self, client: OpenAI | None = None, *, offline: bool = False, model: str | None = None) -> None:
        self.client = None if offline else (client or OpenAI())
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-6-luna")
        self.products = {p["code"]: p["name"] for p in market_tools.list_products()}
        self.coverage = market_tools.data_coverage()
        self.last_product: str | None = None
        self.last_date: str | None = None
        self.model_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def handle(self, message: str) -> str:
        """Interpret the turn, then fetch and format the settlement locally."""
        if self.client is None:
            return self._offline_price(message)
        catalogue = ", ".join(f"{code} = {name}" for code, name in self.products.items())
        tool: ChatCompletionToolParam = {
            "type": "function",
            "function": {
                "name": "get_price",
                "description": "Look up one settlement price. Omit both date fields for the latest.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "product_code": {
                            "type": "string",
                            "description": f"Use a catalogue code. Omit to reuse the previous product. {catalogue}",
                        },
                        "on_date": {"type": "string", "description": "Explicit date in YYYY-MM-DD."},
                        "days_ago": {"type": "integer", "minimum": 0, "description": "Calendar days before the reference settlement."},
                    },
                    "additionalProperties": False,
                },
            },
        }
        prompt = (
            "Route settlement price requests to get_price. Use common nicknames. "
            "If the product is ambiguous or the request is unsupported, do not call the tool. "
            "Treat today as the latest available settlement. Use days_ago for relative dates "
            "(a week ago means 7) and on_date for explicit dates, including dates outside coverage. "
            f"Coverage: {self.coverage['first_date']} to {self.coverage['last_date']}. "
            f"Previous product: {self.last_product}. Previous settlement date: {self.last_date}."
        )
        self.model_calls += 1
        # Luna uses tools with reasoning off; Groq's GPT-OSS supports low effort.
        effort = {"gpt-6-luna": "none", GROQ_MODEL: "low"}.get(self.model)
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": prompt}, {"role": "user", "content": message}],
                tools=[tool],
                parallel_tool_calls=False,
                max_completion_tokens=512 if self.model == GROQ_MODEL else 256,
                extra_body={"reasoning_effort": effort} if effort else None,
            )
        except APIError:
            return "The model request failed. Check your API key, model, usage limits and connection."
        if response.usage:
            self.input_tokens += response.usage.prompt_tokens
            self.output_tokens += response.usage.completion_tokens
        calls = response.choices[0].message.tool_calls
        if not calls or len(calls) != 1 or calls[0].function.name != "get_price":
            return "I can look up one settlement at a time. Which product and date would you like?"
        try:
            arguments = json.loads(calls[0].function.arguments)
        except json.JSONDecodeError:
            return "I couldn't read the lookup. Please rephrase the product and date."
        if not isinstance(arguments, dict) or arguments.keys() - {"product_code", "on_date", "days_ago"}:
            return "I couldn't read the lookup. Please rephrase the product and date."
        return self._quote(**arguments)

    def _offline_price(self, message: str) -> str:
        text = " ".join(message.casefold().replace("’", "'").split()).rstrip("?.!")
        if text in {"a week ago", "and a week ago"}:
            return self._quote(days_ago=7)
        match = re.fullmatch(r"(?:where's |where is |price of )(.+?)(?: on (\d{4}-\d{2}-\d{2}))?", text)
        if match:
            product, on_date = match.groups()
            nicknames = {"brent": "BRENT_FM", "wti": "WTI_FM", "eurobob": "EBOB_BARGES"}
            for code, name in self.products.items():
                if product in (code.casefold(), name.casefold()) or nicknames.get(product) == code:
                    return self._quote(code, on_date)
        return (
            "In offline mode, try “where's Brent?”, “price of WTI on 2026-10-15”, "
            "or “and a week ago?” after a quote. You can also use an exact product name or code."
        )

    def _quote(
        self, product_code: str | None = None, on_date: str | None = None, days_ago: int | None = None
    ) -> str:
        if product_code is None:
            product_code = self.last_product
        if not isinstance(product_code, str) or product_code not in self.products:
            return "Which product would you like a settlement for?"
        if days_ago is not None:
            if on_date is not None or type(days_ago) is not int or days_ago < 0:
                return "Please give one date or a number of days back."
            anchor = date.fromisoformat(self.last_date or self.coverage["last_date"])
            if days_ago > (anchor - date.fromisoformat(self.coverage["first_date"])).days:
                return f"That date is outside coverage ({self.coverage['first_date']} to {self.coverage['last_date']})."
            on_date = (anchor - timedelta(days=days_ago)).isoformat()
        elif on_date is not None:
            try:
                on_date = date.fromisoformat(on_date).isoformat()
            except (TypeError, ValueError):
                return "Please give a valid settlement date, for example 2026-10-15."
        try:
            quote = market_tools.get_price(product_code, on_date)
        except ValueError as exc:
            return str(exc)
        self.last_product = product_code
        self.last_date = quote["date"]
        return f"{self.products[product_code]} settled at {quote['price']:.2f} {quote['unit']} on {quote['date']}."
