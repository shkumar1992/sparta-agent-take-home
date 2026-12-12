import json
from unittest.mock import Mock

import pytest
from openai.types.chat import ChatCompletion

from src import cli
from src.agent import Agent


def price_call(**arguments):
    """A recorded-style SDK response. Market data still comes from the real tool."""
    return ChatCompletion(
        id="offline-test", created=0, model="test", object="chat.completion",
        choices=[{
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "tool_calls": [{
                    "id": "call-1", "type": "function",
                    "function": {"name": "get_price", "arguments": json.dumps(arguments)},
                }],
            },
        }],
        usage={"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50},
    )


def test_price_and_follow_up_through_cli(monkeypatch, capsys):
    client = Mock()
    create = client.chat.completions.create
    create.side_effect = [price_call(product_code="BRENT_FM"), price_call(days_ago=7)]
    agent = Agent(client)
    monkeypatch.setattr(cli, "Agent", lambda **kwargs: agent)
    turns = iter(["where's brent?", "and a week ago?", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(turns))

    cli.main([])

    transcript = capsys.readouterr().out
    assert "Brent Front Month settled at 79.96 USD/bbl on 2026-10-30." in transcript
    assert "Brent Front Month settled at 78.81 USD/bbl on 2026-10-23." in transcript
    assert create.call_count == 2
    follow_up = create.call_args.kwargs["messages"]
    assert "BRENT_FM" in follow_up[0]["content"]
    assert "2026-10-30" in follow_up[0]["content"]
    assert follow_up[-1]["content"] == "and a week ago?"
    assert (agent.model_calls, agent.input_tokens, agent.output_tokens) == (2, 80, 20)


def test_failed_lookup_preserves_last_resolved_settlement():
    client = Mock()
    client.chat.completions.create.side_effect = [
        price_call(product_code="EBOB_BARGES", on_date="2026-10-17"),
        price_call(product_code="WTI_FM", on_date="2026-12-01"),
        price_call(days_ago=7),
    ]
    agent = Agent(client)

    weekend = agent.handle("eurobob on October 17?")
    assert "USD/t on 2026-10-16" in weekend
    assert "Coverage" in agent.handle("WTI on December 1?")
    follow_up = agent.handle("and a week ago?")
    assert "Eurobob Oxy Barges" in follow_up
    assert "USD/t on 2026-10-09" in follow_up


def test_follow_up_without_a_previous_product_asks_for_one():
    client = Mock()
    client.chat.completions.create.return_value = price_call(days_ago=7)
    assert "Which product" in Agent(client).handle("and a week ago?")


def test_offline_cli_never_constructs_an_api_client(monkeypatch, capsys):
    def forbid_client(*args, **kwargs):
        raise AssertionError("Offline mode tried to create an API client")

    monkeypatch.setattr("src.agent.OpenAI", forbid_client)
    turns = iter(["Where’s Brent?", "and a week ago?", "compare Brent and WTI", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(turns))
    cli.main(["--offline"])
    transcript = capsys.readouterr().out
    assert "79.96 USD/bbl on 2026-10-30" in transcript
    assert "78.81 USD/bbl on 2026-10-23" in transcript


def test_groq_cli_selects_its_own_credentials_endpoint_and_model(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("OPENAI_CUSTOM_HEADERS", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unused-openai-test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unused.invalid")
    monkeypatch.setenv("OPENAI_MODEL", "unused-openai-test-model")
    key_file = tmp_path / ".config/sparta-market-agent/groq-api-key"
    key_file.parent.mkdir(parents=True)
    key_file.write_text("file-test-key\n")
    client = Mock()
    factory = Mock(return_value=client)
    monkeypatch.setattr(cli, "OpenAI", factory)
    create = client.chat.completions.create
    create.return_value = price_call(product_code="BRENT_FM")
    for source, key in [("env", "env-test-key"), ("file", "file-test-key")]:
        if source == "env":
            monkeypatch.setenv("GROQ_API_KEY", key)
        else:
            monkeypatch.delenv("GROQ_API_KEY")
        turns = iter(["where's brent?", "/quit"])
        monkeypatch.setattr("builtins.input", lambda prompt: next(turns))
        cli.main(["--groq"])
        config = factory.call_args.kwargs
        assert config["api_key"] == key
        assert config["base_url"] == "https://api.groq.com/openai/v1"
        assert create.call_args.kwargs["model"] == "openai/gpt-oss-20b"
        assert "79.96 USD/bbl" in capsys.readouterr().out


def test_groq_without_groq_key_does_not_use_openai_key(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_CUSTOM_HEADERS", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unused-openai-test-key")
    with pytest.raises(SystemExit, match="Set GROQ_API_KEY"):
        cli.main(["--groq"])
