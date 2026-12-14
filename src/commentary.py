"""Route desk-note shorthand and produce grounded views of a single note."""

import re
from collections import Counter

from openai.types.chat import ChatCompletionToolParam

from src.settlement_queries import DATE_FIELDS, split_settlement_date


TOOL_NAME = "get_market_commentary"
FIELDS = {
    "vertical": {
        "type": "string",
        "description": "Only the market name. For 'the gasoline desk' pass 'Gasoline'. Omit to use the current note.",
    },
    "two_lines": {"type": "boolean", "description": "Condense the answer to two lines."},
    "topic": {"type": "string", "description": "Optional subject to find in the note, e.g. inventories."},
    **DATE_FIELDS,
}
TOOL: ChatCompletionToolParam = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "Read a dated market desk note, summarise it, or find what it says about a topic.",
        "parameters": {"type": "object", "properties": FIELDS, "additionalProperties": False},
    },
}


def parse_request(message: str, latest_date: str) -> dict | None:
    text = " ".join(message.casefold().replace("’", "'").split()).strip(" .?!")
    text, dates = split_settlement_date(text, latest_date)
    market = re.fullmatch(r"(?:what'?s|what is) going on in (.+)", text)
    if market:
        return {"vertical": market[1], **dates}
    if re.fullmatch(r"summari[sz]e (?:it|that|the (?:desk )?note) in (?:two|2) lines", text):
        return {"two_lines": True, **dates}
    topic = re.fullmatch(r"(?:anything (?:about|on)|does (?:it|the note) mention) (.+?)(?: (?:in|for) (.+))?", text)
    if topic:
        subject, preceding_date = split_settlement_date(topic[1], latest_date)
        # Leave other date expressions to natural-language routing.
        if " on " in subject or (preceding_date and dates):
            return None
        arguments = {"topic": subject, **preceding_date, **dates}
        if topic[2]:
            arguments["vertical"] = topic[2]
        return arguments
    return None


def _list(items: list[str]) -> str:
    if len(items) < 3:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


def _overview(body: str, sentences: list[str]) -> list[str]:
    # The supplied desk notes repeat three kinds of observation in each paragraph.
    # Count each driver once per desk observation, even when a paragraph repeats it.
    observations = re.findall(r"complex was ([\w -]+) on \d{4}-\d{2}-\d{2}, with desks pointing to ([^.]+)\.", body)
    if not observations:
        return sentences[:3]
    moods = list(dict.fromkeys(mood for mood, _ in observations))
    drivers: Counter[str] = Counter()
    for _, causes in observations:
        drivers.update(dict.fromkeys(causes.split(" and ")).keys())
    watches = Counter(re.findall(r"counterparties flagged ([^.]+?) as the key watch item", body))

    if len(moods) == 1:
        tone = f"Desks described trading as {moods[0]}."
    elif "firmer" in moods and "softer" in moods:
        tone = "Desk views were mixed, with some describing firmer trading and others softer."
    else:
        tone = f"Desk descriptions of trading included “{moods[0]}” and “{moods[1]}”."
    main_drivers = _list([name for name, _ in drivers.most_common(3)])
    lines = [tone, f"The most frequently cited drivers included {main_drivers}."]
    if watches:
        watch_items = _list([name for name, _ in watches.most_common(2)])
        lines.append(f"Counterparties flagged {watch_items} for the coming sessions.")
    return lines


def _topic_excerpts(topic: str, sentences: list[str]) -> list[str]:
    inventory_terms = r"inventor(?:y|ies)|stocks?|stockpiles?"
    inventories = re.fullmatch(rf"(?:{inventory_terms})(?: levels?)?", topic, re.I)
    pattern = re.compile(rf"\b(?:{inventory_terms if inventories else re.escape(topic)})\b", re.I)
    matches = [sentence for sentence in sentences if pattern.search(sentence)]
    if inventories and matches:
        # Preserve evidence of both builds and draws when they occur in different passages.
        selected = []
        for direction in (r"\bdraws?\b", r"\bbuilds?\b"):
            example = min((s for s in matches if re.search(direction, s, re.I)), key=len, default=None)
            if example and example not in selected:
                selected.append(example)
        matches = list(dict.fromkeys(selected + matches))
    return matches[:2]


def render(note: dict, topic: str | None, two_lines: bool) -> str:
    source = f"{note['vertical']} desk note, {note['date']}."
    body = re.sub(r"^\s*\[\d+\]\s*", "", note["commentary"], flags=re.M)
    sentences = list(dict.fromkeys(" ".join(s.split()) for s in re.split(r"(?<=[.!?])\s+|\n+", body) if s.strip()))
    if topic:
        lines = _topic_excerpts(topic, sentences) or [f"The note does not mention {topic}."]
    else:
        lines = _overview(body, sentences) or ["The desk note has no text."]
    if two_lines:
        if len(lines) == 1:
            return f"{source}\n{lines[0]}"
        return f"{source} {lines[0]}\n{lines[1]}"
    return f"{source}\n" + "\n".join(lines)
