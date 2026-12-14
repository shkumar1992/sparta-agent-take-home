"""Settlement tool definitions and the shorthand accepted by the CLI."""

import re
from calendar import month_abbr, month_name
from datetime import date, timedelta

from openai.types.chat import ChatCompletionToolParam

from src.history import week_to_date


PAIR_FIELDS = {
    "product_a": "The user's words for the first market. Omit for 'that' or to repeat the first leg.",
    "product_b": "The user's words for the benchmark. Omit to repeat the previous benchmark.",
}
PRODUCT_FIELDS = {
    "get_price": {"product_code": "Market name, or 'first leg' / 'second leg' for a previous comparison. Omit to reuse the last primary product and date."},
    "get_price_move": {"product_code": "The market whose settlements should be compared over time."},
    "get_spread": PAIR_FIELDS,
    "compare_volatility": PAIR_FIELDS,
}
DATE_FIELDS = {
    "on_date": {"type": "string", "description": "An absolute date in YYYY-MM-DD format."},
    "days_ago": {"type": "integer", "minimum": 0, "description": "Calendar days before the reference settlement."},
}
HISTORY_TOOLS = {"get_price_move", "compare_volatility"}
RANGE_FIELDS = {
    "start_date": {"type": "string", "description": "Inclusive first date in YYYY-MM-DD format."},
    "end_date": {"type": "string", "description": "Inclusive last date. A start date alone means through latest."},
    "days_ago": {"type": "integer", "minimum": 0, "description": "Shift both ends of the preceding window back by this many days."},
}


def time_fields(name: str) -> dict:
    return RANGE_FIELDS if name in HISTORY_TOOLS else DATE_FIELDS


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
                "properties": {**products, **time_fields(name)},
                "additionalProperties": False,
            },
        },
    }


SETTLEMENT_TOOLS = [
    _settlement_tool("get_price", "Look up a single product's settlement in its native unit."),
    _settlement_tool("get_spread", "Return product A minus product B after converting both settlements to USD/bbl."),
    _settlement_tool("get_price_move", "Calculate direction, native-unit change and percentage change over a date range."),
    _settlement_tool("compare_volatility", "Compare the variability of two markets' daily percentage returns over the same window."),
]


def _split_history_period(text: str, latest: str) -> tuple[str, dict]:
    week = re.search(r" (this|last) week(?=$|[,:])", text)
    if week:
        start, end = week_to_date(latest)
        if week[1] == "last":
            monday = date.fromisoformat(start)
            start = (monday - timedelta(days=7)).isoformat()
            end = (monday - timedelta(days=3)).isoformat()
        return text[:week.start()] + text[week.end():], {"start_date": start, "end_date": end}
    dates = re.fullmatch(r"(.+) from (\d{4}-\d{2}-\d{2}) (?:to|through) (\d{4}-\d{2}-\d{2})", text)
    if dates:
        return dates[1], {"start_date": dates[2], "end_date": dates[3]}
    query, separator, since = text.rpartition(" since ")
    if separator:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", since):
            return query, {"start_date": since}
        end = date.fromisoformat(latest)
        for month in range(1, 13):
            if since in {month_name[month].casefold(), month_abbr[month].casefold()}:
                year = end.year if month <= end.month else end.year - 1
                return query, {"start_date": date(year, month, 1).isoformat()}
    return text, {}


def split_settlement_date(text: str, latest_date: str) -> tuple[str, dict]:
    dated = re.search(r" on (\d{4}-\d{2}-\d{2})$", text)
    if dated:
        return text[:dated.start()], {"on_date": dated[1]}
    if text.endswith(" today"):
        return text.removesuffix(" today"), {"on_date": latest_date}
    if text.endswith(" a week ago"):
        return text.removesuffix(" a week ago"), {"days_ago": 7}
    return text, {}


def refers_to_comparison(message: str) -> bool:
    return bool(re.search(
        r"\b(?:(?:first|second|primary|benchmark) leg|(?:that|this|the|previous|same) (?:comparison|spread|pair|benchmark))\b",
        message, re.I,
    ))


def parse_shorthand(message: str, previous_tool: str, latest_date: str) -> tuple[str, dict] | None:
    text = " ".join(message.casefold().replace("’", "'").split()).rstrip("?.! ")
    if text in {"a week ago", "and a week ago"}:
        return previous_tool, {"days_ago": 7}

    question, period = _split_history_period(text, latest_date)
    if re.search(r"\b(volatility|volatile)\b", question):
        which = r"which (?:one's|(?:one )?(?:is|was)) more volatile"
        if re.fullmatch(which, question):
            return "compare_volatility", period
        markets = re.sub(rf"^(?:{which}[,:]? |(?:compare )?(?:the )?volatility (?:of|between) )", "", question)
        markets = re.sub(r" volatility(?: comparison)?$", "", markets.removeprefix("compare "))
        if markets.endswith(" more volatile") and markets.startswith(("is ", "was ")):
            markets = markets.split(" ", 1)[1].removesuffix(" more volatile")
        pair = re.fullmatch(r"(.+?) (?:vs\.?|versus|and|or|with) (.+)", markets)
        if pair:
            return "compare_volatility", {**period, "product_a": pair[1], "product_b": pair[2]}
        return None
    move = re.fullmatch(r"(?:is )?(.+?) up or down", question)
    if not move:
        move = re.fullmatch(r"(?:how has|how's|how did) (.+?) (?:move|moved)", question)
    if move:
        if move[1] not in {"it", "that"}:
            period["product_code"] = move[1]
        return "get_price_move", period

    text, arguments = split_settlement_date(text, latest_date)
    price = re.fullmatch(r"(?:where's|where is|(?:(?:what was|what is|what's) the )?(?:outright )?price of) (.+)", text)
    if price:
        leg = re.fullmatch(r"(?:the )?((?:first|second) leg)(?: (?:in|of|from) (?:that|the) (?:comparison|spread))?", price[1])
        if leg:
            return "get_price", {**arguments, "product_code": leg[1]}
        if price[1] in {"it", "that"}:
            return "get_price", arguments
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
