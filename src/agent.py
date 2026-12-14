"""Conversational market data lookups over the desk's internal tools."""

from __future__ import annotations

import json
import os
from datetime import date, timedelta

from openai import APIError, OpenAI
from openai.types.chat import ChatCompletionMessageParam

from src import commentary, history, market_tools
from src.sessions import Conversation, PendingProductChoice
from src.settlement_queries import (
    HISTORY_TOOLS, PRODUCT_FIELDS, SETTLEMENT_TOOLS, parse_shorthand, refers_to_comparison, time_fields,
)


GROQ_MODEL = "openai/gpt-oss-20b"
PRODUCT_ALIASES = {"west texas intermediate": "wti", "jet fuel": "jet"}
COMPARISON_LEGS = ("first leg", "second leg")


class Agent:
    def __init__(self, client: OpenAI | None = None, *, offline: bool = False, model: str | None = None) -> None:
        self.client = None if offline else (client or OpenAI())
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-6-luna")
        self.products = {p["code"]: p for p in market_tools.list_products()}
        self.coverage = market_tools.data_coverage()
        self.restore(Conversation())
        self.model_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def restore(self, context: Conversation) -> None:
        self.last_product = context.last_product
        self.last_benchmark = context.last_benchmark
        self.last_date = context.last_date
        self.last_tool = context.last_tool
        self.last_window = context.last_window
        self._desk_note = context.desk_note
        self._pending_choice = context.pending_choice

    def snapshot(self) -> Conversation:
        return Conversation(
            last_product=self.last_product, last_benchmark=self.last_benchmark,
            last_date=self.last_date, last_tool=self.last_tool, last_window=self.last_window,
            desk_note=self._desk_note, pending_choice=self._pending_choice,
        )

    def handle(self, message: str) -> str:
        """Interpret one turn, then fetch and format the result locally."""
        pending = self._pending_choice
        if pending:
            # A short answer such as "ICE" fills the unresolved leg of the lookup.
            matches = self._matching_products(message.strip().rstrip(".?!"))
            if pending.candidates:
                matches = [code for code in matches if code in pending.candidates]
            if pending.tool == commentary.TOOL_NAME:
                matches = sorted({self.products[code]["vertical"] for code in matches})
            if len(matches) == 1:
                return self._lookup(pending.tool, {**pending.arguments, pending.field: matches[0]})

        note_request = commentary.parse_request(message, self.coverage["last_date"])
        if note_request is not None:
            reference = note_request.get("vertical")
            if self.client is None or reference is None or self._matching_products(reference):
                return self._lookup(commentary.TOOL_NAME, note_request)

        previous_tool = self.last_tool or "get_price"
        lookup = parse_shorthand(message, previous_tool, self.coverage["last_date"])
        if lookup:
            name, arguments = lookup
            if self.client is None or name == commentary.TOOL_NAME:
                return self._lookup(name, arguments)
            if name == "get_price" and arguments.get("product_code") in COMPARISON_LEGS:
                return self._lookup(name, arguments)
            if name == "get_spread" or name in HISTORY_TOOLS:
                # Desk shorthand stays local when its product references match the catalogue.
                legs = [value for field, value in arguments.items() if field in PRODUCT_FIELDS[name]]
                if all(self._matching_products(leg) for leg in legs):
                    return self._lookup(name, arguments)
        if self.client is None:
            return (
                "Try “where's Brent?”, “Brent vs WTI today?”, “is naphtha up or down this week?”, "
                "“Brent vs WTI volatility” or “what’s going on in gasoline?”"
            )

        monday, latest = history.week_to_date(self.coverage["last_date"])
        prompt = (
            "Use get_price for an individual settlement and get_spread for comparisons, diffs or premiums. "
            "Use get_price_move for the direction, size or percentage change of one market over a period. "
            "Use compare_volatility for which of two markets was more volatile or choppier. "
            "Use get_market_commentary for market colour, desk-note summaries and topic questions. "
            "For note follow-ups omit the market and date unless the user supplies them. "
            "Pass two_lines=true for a two-line summary "
            "or topic for the subject to look up in the note. "
            "For 'which one' after a spread, omit both products to reuse that pair. "
            "For the outright price of a comparison leg pass product_code='first leg' or 'second leg'. "
            "This reuses the comparison date unless the user specifies another date. "
            f"For 'this week' use start_date={monday} and end_date={latest}. "
            "For 'since' a month use its first calendar day. Omit history dates to reuse the last range. "
            "Extract the user's words for each market in the order mentioned. The tool resolves their "
            "meaning. Never choose a contract or region for the user. For 'jet diff to gasoil', "
            "pass product_a='jet' and product_b='gasoil'. "
            "For 'compare that with X', omit product_a and pass X as product_b. A date-only follow-up "
            "repeats the last tool with its products omitted. A week ago means days_ago=7. "
            "Use on_date for explicit dates even outside coverage. Today is the last date of coverage. "
            "A new lookup without a date uses the latest settlement. Do not call a tool for unsupported requests. "
            f"Coverage: {self.coverage['first_date']} to {self.coverage['last_date']}. "
            f"Last successful lookup: {self.last_tool or 'none'}. Last historical range: {self.last_window}. "
            f"Primary product: {self.last_product}. Benchmark: {self.last_benchmark}. Settlement date: {self.last_date}."
            f" Current desk note: {self._desk_note['vertical'] if self._desk_note else 'none'}."
        )
        messages: list[ChatCompletionMessageParam] = [{"role": "system", "content": prompt}]
        if pending:
            messages.append({
                "role": "assistant",
                "content": f"I need {pending.field} for {pending.tool} with arguments {json.dumps(pending.arguments)}.",
            })
        messages.append({"role": "user", "content": message})
        self.model_calls += 1
        # Luna uses tools with reasoning off; Groq's GPT-OSS supports low effort.
        effort = {"gpt-6-luna": "none", GROQ_MODEL: "low"}.get(self.model)
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=[*SETTLEMENT_TOOLS, commentary.TOOL],
                parallel_tool_calls=False,
                max_completion_tokens=512 if self.model == GROQ_MODEL else 256,
                extra_body={"reasoning_effort": effort} if effort else None,
            )
        except APIError:
            return "The model request failed. Check your API key, model, usage limits and connection."
        if response.usage:
            self.input_tokens += response.usage.prompt_tokens
            self.output_tokens += response.usage.completion_tokens
        calls = response.choices[0].message.tool_calls if response.choices else None
        if (
            not calls
            or len(calls) != 1
            or calls[0].type != "function"
            or calls[0].function.name not in (*PRODUCT_FIELDS, commentary.TOOL_NAME)
        ):
            return "I can look up settlements, spreads, historical moves, volatility or desk notes. Which market would you like?"
        try:
            arguments = json.loads(calls[0].function.arguments)
        except json.JSONDecodeError:
            return "I couldn't read the lookup. Please rephrase the product and date."
        name = calls[0].function.name
        # The router may expand “the benchmark” to its code and omit the comparison date.
        if (
            name == "get_price" and self.last_benchmark and isinstance(arguments, dict)
            and arguments.get("on_date") is None and arguments.get("days_ago") is None
            and refers_to_comparison(message)
        ):
            arguments["on_date"] = self.last_date
        return self._lookup(name, arguments)

    def _matching_products(self, reference: str | None, comparable_to: str | None = None) -> list[str]:
        if not isinstance(reference, str) or not reference.strip():
            return []
        normalized = reference.casefold().strip()
        normalized = PRODUCT_ALIASES.get(normalized, normalized)
        words = set(normalized.replace("_", " ").split())
        if not words:
            return []
        matches = [
            code for code, p in self.products.items()
            if words.issubset(f"{code.replace('_', ' ')} {p['name']} {p['vertical']}".casefold().split())
        ]
        if comparable_to and len(matches) > 1:
            vertical = self.products[comparable_to]["vertical"]
            peers = [code for code in matches if self.products[code]["vertical"] == vertical]
            if len(peers) == 1:
                return peers
        return matches

    def _select_product(self, tool: str, arguments: dict, field: str, comparable_to: str | None = None) -> str:
        reference = arguments.get(field)
        if reference is None:
            reference = self.last_benchmark if field == "product_b" else self.last_product
        matches = self._matching_products(reference, comparable_to)
        if len(matches) == 1:
            return matches[0]

        self._pending_choice = PendingProductChoice(tool, arguments, field, matches)
        if matches:
            names = " or ".join(self.products[code]["name"] for code in matches)
            raise ValueError(f"Did you mean {names}?")
        if reference is None and field == "product_b" and comparable_to:
            raise ValueError(f"What should I compare {self.products[comparable_to]['name']} with?")
        raise ValueError("Which product did you mean? Please use a catalogue name or code.")

    def _lookup(self, name: str, arguments: dict) -> str:
        if name == commentary.TOOL_NAME:
            return self._commentary(arguments)
        allowed = PRODUCT_FIELDS[name].keys() | time_fields(name).keys()
        if not isinstance(arguments, dict) or arguments.keys() - allowed:
            return "I couldn't read the lookup. Please rephrase the product and date."

        self._pending_choice = None
        benchmark = None
        window = None
        on_date = None
        reuse_product = any(arguments.get(field) is None for field in PRODUCT_FIELDS[name])
        leg = arguments.get("product_code")
        if name == "get_price" and leg in COMPARISON_LEGS:
            if not self.last_benchmark:
                return "Which comparison do you mean? Give me the pair or name the product."
            product_code = self.last_product if leg == "first leg" else self.last_benchmark
            arguments = {**arguments, "product_code": product_code}
            reuse_product = True
        try:
            if name in HISTORY_TOOLS:
                anchor = self.last_date if reuse_product else None
                window = history.history_window(arguments, self.coverage["last_date"], anchor, self.last_window)
            else:
                on_date = self._settlement_date(arguments.get("on_date"), arguments.get("days_ago"))
                if on_date is None and reuse_product:
                    on_date = self.last_date

            if "product_b" in PRODUCT_FIELDS[name]:
                primary = self._select_product(name, arguments, "product_a")
                reuse_primary = arguments.get("product_a") is None
                peer = self.last_benchmark if reuse_primary and self.last_benchmark else primary
                benchmark = self._select_product(name, arguments, "product_b", comparable_to=peer)
                if window:
                    answer, resolved_date = history.compare_volatility(
                        self.products[primary], self.products[benchmark], window
                    )
                else:
                    result = market_tools.get_spread(primary, benchmark, on_date)
                    answer = self._format_spread(result)
                    resolved_date = result["date"]
            else:
                primary = self._select_product(name, arguments, "product_code")
                product = self.products[primary]
                if window:
                    answer, resolved_date = history.price_move(product, window)
                else:
                    result = market_tools.get_price(primary, on_date)
                    resolved_date = result["date"]
                    answer = f"{product['name']} settled at {result['price']:.2f} {result['unit']} on {resolved_date}."
        except ValueError as exc:
            return str(exc)
        self.last_product = primary
        self.last_benchmark = benchmark
        self.last_date = resolved_date
        self.last_tool = name
        self.last_window = window
        self._desk_note = None
        return answer

    def _commentary(self, arguments: dict) -> str:
        if not isinstance(arguments, dict) or arguments.keys() - commentary.FIELDS.keys():
            return "Please rephrase the desk-note request."
        topic = arguments.get("topic")
        two_lines = arguments.get("two_lines", False)
        if type(two_lines) is not bool or (topic is not None and (not isinstance(topic, str) or not topic.strip())):
            return "Please give a topic or ask for a two-line summary."

        note = self._desk_note
        reference = arguments.get("vertical")
        if reference is None and note:
            vertical = note["vertical"]
        else:
            if isinstance(reference, str):
                reference = reference.casefold().strip().removeprefix("the ").removesuffix(" desk")
            matches = self._matching_products(reference)
            verticals = {self.products[code]["vertical"] for code in matches}
            if len(verticals) != 1:
                self._pending_choice = PendingProductChoice(commentary.TOOL_NAME, arguments, "vertical", matches)
                choices = ", ".join(sorted(verticals or {p["vertical"] for p in self.products.values()}))
                return f"Which market's desk note would you like? Choose from {choices}."
            vertical = verticals.pop()

        try:
            on_date = self._settlement_date(arguments.get("on_date"), arguments.get("days_ago"))
            if on_date is None:
                on_date = self.coverage["last_date"]
                if note and (reference is None or topic or two_lines):
                    on_date = note["date"]
            if note is None or (vertical, on_date) != (note["vertical"], note["date"]):
                note = market_tools.get_market_commentary(vertical, on_date)
        except ValueError as exc:
            return str(exc)

        answer = commentary.render(note, topic.strip() if topic else None, two_lines)
        self._desk_note = note
        self.last_tool = commentary.TOOL_NAME
        self.last_date = note["date"]
        self.last_product = None
        self.last_benchmark = None
        self.last_window = None
        self._pending_choice = None
        return answer

    def _format_spread(self, result: dict) -> str:
        primary = self.products[result["product_a"]]["name"]
        benchmark = self.products[result["product_b"]]["name"]
        spread = result["spread"]
        if spread == 0:
            return f"{primary} and {benchmark} settled level on {result['date']} (0.00 {result['unit']} spread)."
        direction = "above" if spread > 0 else "below"
        return f"{primary} settled {abs(spread):.2f} {result['unit']} {direction} {benchmark} on {result['date']}."

    def _settlement_date(self, on_date: str | None, days_ago: int | None) -> str | None:
        if days_ago is not None:
            if on_date is not None or type(days_ago) is not int or days_ago < 0:
                raise ValueError("Please give one date or a number of days back.")
            anchor = date.fromisoformat(self.last_date or self.coverage["last_date"])
            if days_ago > (anchor - date.fromisoformat(self.coverage["first_date"])).days:
                raise ValueError(f"That date is outside coverage ({self.coverage['first_date']} to {self.coverage['last_date']}).")
            return (anchor - timedelta(days=days_ago)).isoformat()
        if on_date is not None:
            try:
                return date.fromisoformat(on_date).isoformat()
            except (TypeError, ValueError) as exc:
                raise ValueError("Please give a valid settlement date, for example 2026-10-15.") from exc
        return None
