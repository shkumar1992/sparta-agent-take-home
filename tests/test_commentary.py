from unittest.mock import Mock

from src import market_tools
from src.agent import Agent


def test_desk_note_and_followups_use_one_fetch_and_no_model_calls(monkeypatch):
    fetch = Mock(wraps=market_tools.get_market_commentary)
    monkeypatch.setattr(market_tools, "get_market_commentary", fetch)
    agent = Agent(Mock())

    overview = agent.handle("What’s going on in gasoline?")
    short = agent.handle("summarise it in two lines")
    topic = agent.handle("anything about inventories?")

    assert all("Gasoline desk note, 2026-10-30" in answer for answer in (overview, short, topic))
    assert "refinery outages" in overview and "firmer" in overview and "softer" in overview
    assert len(short.splitlines()) == 2 and all(short.splitlines())
    assert "inventory" not in short and "inventory draws" in topic and "inventory builds" in topic
    assert "does not mention platinum" in agent.handle("anything about platinum?")
    fetch.assert_called_once_with("Gasoline", "2026-10-30")
    assert agent.model_calls == 0


def test_dated_note_switches_and_is_scoped_to_conversation(monkeypatch):
    def note_for(vertical, on_date):
        date = "2026-10-16" if on_date == "2026-10-17" else on_date
        if on_date == "2026-12-01":
            raise ValueError("Outside coverage.")
        return {"vertical": vertical, "date": date, "commentary": f"The {vertical.lower()} desk reported stocks flat on {date}."}

    fetch = Mock(side_effect=note_for)
    monkeypatch.setattr(market_tools, "get_market_commentary", fetch)
    agent = Agent(offline=True)
    assert "Which market" in agent.handle("summarise it in 2 lines")
    assert "Gasoline desk note, 2026-10-16" in agent.handle("what's going on in Eurobob on 2026-10-17?")
    assert "stocks flat on 2026-10-16" in agent.handle("anything about inventories?")
    assert "Gasoline desk note, 2026-10-09" in agent.handle("and a week ago?")
    assert "Outside coverage" in agent.handle("what's going on in crude on 2026-12-01?")
    assert "stocks flat on 2026-10-09" in agent.handle("anything about inventories?")

    assert "Crude desk note, 2026-10-30" in agent.handle("what's going on in Brent?")
    assert "crude desk reported stocks flat" in agent.handle("anything about inventories?")
    assert "Which market" in Agent(offline=True).handle("anything about inventories?")
    assert "settled" in agent.handle("where's Brent?")
    assert "Which market" in agent.handle("anything about inventories?")
    assert fetch.call_count == 4


def test_topic_qualifiers_select_the_market_and_date_before_searching(monkeypatch):
    def note(vertical, on_date):
        return {"vertical": vertical, "date": on_date, "commentary": f"{vertical} stocks fell on {on_date}."}

    fetch = Mock(side_effect=note)
    monkeypatch.setattr(market_tools, "get_market_commentary", fetch)
    agent = Agent(Mock())
    agent.handle("what's going on in gasoline?")
    for question, market, date in [
        ("anything about inventories in crude?", "Crude", "2026-10-30"),
        ("anything about inventories on 2026-10-15?", "Crude", "2026-10-15"),
        ("anything about inventories in gasoline on 2026-10-14?", "Gasoline", "2026-10-14"),
        ("anything about inventory levels in crude?", "Crude", "2026-10-14"),
    ]:
        assert agent.handle(question) == f"{market} desk note, {date}.\n{market} stocks fell on {date}."
        fetch.assert_called_with(market, date)
    assert agent.model_calls == 0
