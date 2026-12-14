import os
import subprocess
import sys
from unittest.mock import Mock

import pytest

from src import cli, market_tools
from src.agent import Agent
from src.sessions import Conversation, open_session


def offline_cli(*args, message):
    # EOF after the turn closes this process. Each invocation starts a fresh interpreter.
    return subprocess.run(
        [sys.executable, "-m", "src.cli", "--offline", *args],
        input=message + "\n", text=True, capture_output=True, check=True, timeout=15,
    ).stdout


def test_cli_reopen_isolates_analysts_and_named_conversations():
    args = ("--analyst", "maya", "--session", "desk")
    offline_cli(*args, message="Brent vs WTI volatility from 2026-10-05 to 2026-10-09")
    offline_cli("--analyst", "lee", "--session", "desk", message="is naphtha up or down this week?")
    offline_cli("--analyst", "maya", message="where's Eurobob?")

    reopened = offline_cli(*args, message="and a week ago?")
    assert "Resumed session 'desk' for 'maya'" in reopened
    assert "2026-10-05 to 2026-10-09" in reopened  # previous reply
    assert "2026-09-28 to 2026-10-02" in reopened and "WTI Front Month" in reopened
    assert "Naphtha" not in reopened and "Eurobob" not in reopened

    lee = offline_cli("--analyst", "lee", "--session", "desk", message="and a week ago?")
    assert "NWE Naphtha CIF Cargoes was up" in lee and "2026-10-19 and 2026-10-23" in lee
    assert "Eurobob Oxy Barges settled" in offline_cli("--analyst", "maya", message="and a week ago?")


def test_default_session_commits_clarification_before_the_next_input(monkeypatch, capsys):
    replies = Mock(side_effect=["jet diff to gasoil on 2026-10-17", RuntimeError("interrupted")])
    monkeypatch.setattr("builtins.input", replies)
    with pytest.raises(RuntimeError, match="interrupted"):
        cli.main(["--offline"])
    question = "Did you mean ICE Low Sulphur Gasoil or Singapore Gasoil 10ppm?"
    assert question in capsys.readouterr().out

    monkeypatch.setattr("builtins.input", Mock(side_effect=["Singapore", "/quit"]))
    cli.main(["--offline"])
    transcript = capsys.readouterr().out
    assert question in transcript
    assert "16.54 USD/bbl above Singapore Gasoil 10ppm on 2026-10-16" in transcript


def test_desk_note_survives_provider_change_without_refetch(monkeypatch, capsys):
    fetch = Mock(return_value={
        "vertical": "Gasoline", "date": "2026-10-15",
        "commentary": "Freight eased. Demand held steady. Cargoes traded.\n\nStocks fell by 4%.",
    })
    monkeypatch.setattr(market_tools, "get_market_commentary", fetch)
    monkeypatch.setattr("builtins.input", Mock(side_effect=["what's going on in gasoline on 2026-10-15?", "/quit"]))
    cli.main(["--offline"])
    assert "4%" not in capsys.readouterr().out

    agent = Agent(Mock())
    monkeypatch.setattr(cli, "groq_agent", lambda: agent)
    monkeypatch.setattr("builtins.input", Mock(side_effect=["anything about inventories?", "/quit"]))
    cli.main(["--groq"])
    assert "Gasoline desk note, 2026-10-15.\nStocks fell by 4%." in capsys.readouterr().out
    fetch.assert_called_once_with("Gasoline", "2026-10-15")
    assert agent.model_calls == 0


def test_market_clarification_restores_original_note_topic_and_date(monkeypatch, capsys):
    fetch = Mock(return_value={
        "vertical": "Gasoline", "date": "2026-10-15",
        "commentary": "Freight eased. Demand rose. Cargoes traded. Stocks fell by 4%.",
    })
    monkeypatch.setattr(market_tools, "get_market_commentary", fetch)
    monkeypatch.setattr("builtins.input", Mock(side_effect=["anything about inventories on 2026-10-15?", "/quit"]))
    cli.main(["--offline"])
    assert "Which market" in capsys.readouterr().out
    fetch.assert_not_called()

    monkeypatch.setattr("builtins.input", Mock(side_effect=["Gasoline", "/quit"]))
    cli.main(["--offline"])
    assert "Gasoline desk note, 2026-10-15.\nStocks fell by 4%." in capsys.readouterr().out
    fetch.assert_called_once_with("Gasoline", "2026-10-15")


def test_stale_terminals_reload_without_overwriting_the_newer_turn(monkeypatch, capsys):
    with open_session("maya", "main") as other:
        other.load()

        def turns():
            current = Conversation(last_tool="get_price", last_product="WTI_FM", last_date="2026-10-30")
            assert other.save(current, "WTI on Friday.")
            yield "where's Brent?"
            yield "and a week ago?"
            yield "/quit"

        inputs = turns()
        monkeypatch.setattr("builtins.input", lambda _: next(inputs))
        cli.main(["--offline", "--analyst", "maya"])
        transcript = capsys.readouterr().out
        assert "Another terminal updated this session" in transcript and "WTI on Friday." in transcript
        assert "WTI Front Month settled" in transcript and "on 2026-10-23" in transcript
        assert not other.save(Conversation(), "stale reply")
        context, reply = other.load()
        assert context.last_product == "WTI_FM" and "2026-10-23" in reply


def test_unreadable_version_is_preserved(tmp_path):
    with open_session("maya", "main") as session:
        session.save(Conversation(), "original reply")
        with session.db:
            session.db.execute("""UPDATE sessions SET context = '{"version": 2}'""")
    failed = subprocess.run(
        [sys.executable, "-m", "src.cli", "--offline", "--analyst", "maya"],
        input="where's Brent?\n", capture_output=True, text=True, timeout=15,
    )
    assert failed.returncode != 0 and "unreadable format" in failed.stderr
    with open_session("maya", "main") as session:
        assert session.db.execute("SELECT context, reply FROM sessions").fetchone() == ('{"version": 2}', "original reply")
    db = tmp_path / "state" / "sparta-market-agent" / "sessions.sqlite3"
    if os.name == "posix":
        assert db.stat().st_mode & 0o077 == 0 and db.parent.stat().st_mode & 0o077 == 0
