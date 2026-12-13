from unittest.mock import Mock

from src.agent import Agent
from src import market_tools


def test_weekly_move_and_shift_use_the_data_clock():
    agent = Agent(Mock())
    assert agent.handle("Is naphtha up or down this week?") == (
        "NWE Naphtha CIF Cargoes was down from 643.70 to 624.82 USD/t between "
        "2026-10-26 and 2026-10-30 (-18.88 USD/t, -2.93%)."
    )
    assert agent.handle("and a week ago?").endswith("2026-10-19 and 2026-10-23 (+7.54 USD/t, +1.20%).")
    assert agent.model_calls == 0


def test_range_excludes_earlier_friday_and_failures_preserve_context():
    agent = Agent(offline=True)
    answer = agent.handle("how has ICE gasoil moved from 2026-10-17 to 2026-10-23?")
    assert "2026-10-19 and 2026-10-23" in answer
    assert "needs two settlements" in agent.handle("is Brent up or down from 2026-10-24 to 2026-10-26?")
    assert "start date" in agent.handle("is Brent up or down from 2026-10-23 to 2026-10-17?")
    assert "Coverage" in agent.handle("is Brent up or down since 2026-01-01?")
    assert agent.handle("and a week ago?").startswith("ICE Low Sulphur Gasoil")


def test_weekly_volatility_and_context_after_dated_spread():
    agent = Agent(Mock())
    answer = agent.handle("Was Brent or WTI more volatile this week?")
    assert answer.startswith("Brent Front Month was more volatile from 2026-10-26 to 2026-10-30.")
    assert "1.87% for Brent Front Month and 1.21% for WTI Front Month" in answer
    assert "4 matched daily percentage returns" in answer
    agent.handle("Brent vs WTI on 2026-10-15")
    assert agent.handle("which one's more volatile?").startswith(
        "WTI Front Month was more volatile from 2026-10-12 to 2026-10-15."
    )
    assert agent.model_calls == 0


def test_volatility_needs_two_returns_and_keeps_the_previous_window_on_failure():
    agent = Agent(offline=True)
    agent.handle("is naphtha up or down since September?")
    assert "at least two matched" in agent.handle("Brent vs WTI volatility from 2026-10-29 to 2026-10-30")
    answer = agent.handle("Brent vs WTI volatility")
    assert "2026-09-01 to 2026-10-30" in answer
    assert "tied to two decimal places" in agent.handle("Brent vs Brent volatility")


def test_volatility_compares_only_returns_with_both_endpoints_in_common(monkeypatch):
    def history(code, start, end):
        prices = (
            [(26, 25), (27, 200), (28, 100), (29, 110), (30, 99)]
            if code == "BRENT_FM" else [(26, 220), (28, 100), (29, 100), (30, 100)]
        )
        return [{"date": f"2026-10-{day}", "price": price, "unit": "USD/bbl"} for day, price in prices]

    monkeypatch.setattr(market_tools, "get_price_history", history)
    answer = Agent(offline=True).handle("which was more volatile this week, Brent or WTI?")
    # Only Wed–Thu and Thu–Fri match. Brent's returns are +10% and -10%.
    assert "2026-10-28 to 2026-10-30" in answer
    assert "14.14% for Brent Front Month and 0.00% for WTI Front Month" in answer
    assert "2 matched daily percentage returns" in answer
