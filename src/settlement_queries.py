"""Settlement tool definitions and the shorthand accepted by the CLI."""

import re

from openai.types.chat import ChatCompletionToolParam


PRODUCT_FIELDS = {
    "get_price": {"product_code": "The user's words for the market. Omit to reuse the last primary product."},
    "get_spread": {
        "product_a": "The user's words for the first market. Omit for 'that' or to repeat the first leg.",
        "product_b": "The user's words for the benchmark. Omit to repeat the previous benchmark.",
    },
}
DATE_FIELDS = {
    "on_date": {"type": "string", "description": "An absolute date in YYYY-MM-DD format."},
    "days_ago": {"type": "integer", "minimum": 0, "description": "Calendar days before the reference settlement."},
}


def _settlement_tool(name: str, description: str) -> ChatCompletionToolParam:
    products = {
        field: {"type": "string", "description": help_text}
        for field, help_text in PRODUCT_FIELDS[name].items()
    }
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {**products, **DATE_FIELDS},
                "additionalProperties": False,
            },
        },
    }


SETTLEMENT_TOOLS = [
    _settlement_tool("get_price", "Look up a single product's settlement in its native unit."),
    _settlement_tool("get_spread", "Return product A minus product B after converting both settlements to USD/bbl."),
]


def parse_shorthand(message: str, previous_tool: str, latest_date: str) -> tuple[str, dict] | None:
    text = " ".join(message.casefold().replace("’", "'").split()).rstrip("?.! ")
    if text in {"a week ago", "and a week ago"}:
        return previous_tool, {"days_ago": 7}

    arguments: dict[str, str | int] = {}
    dated = re.search(r" on (\d{4}-\d{2}-\d{2})$", text)
    if dated:
        arguments["on_date"] = dated[1]
        text = text[:dated.start()]
    elif text.endswith(" today"):
        arguments["on_date"] = latest_date
        text = text.removesuffix(" today")
    elif text.endswith(" a week ago"):
        arguments["days_ago"] = 7
        text = text.removesuffix(" a week ago")

    price = re.fullmatch(r"(?:where's|where is|price of) (.+)", text)
    if price:
        return "get_price", {**arguments, "product_code": price[1]}

    if text.startswith("compare "):
        pair = re.fullmatch(r"compare (.+?) (?:with|to|and|against) (.+)", text)
    else:
        pair = re.fullmatch(r"(.+?) (?:vs\.?|versus|diff to) (.+)", text)
    if pair:
        if pair[1] not in {"that", "it"}:
            arguments["product_a"] = pair[1]
        arguments["product_b"] = pair[2]
        return "get_spread", arguments
    return None
