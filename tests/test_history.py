from unittest.mock import Mock

from src.agent import Agent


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
