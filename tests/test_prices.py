import json
from unittest.mock import Mock

import pytest
from openai.types.chat import ChatCompletion

from src import cli
from src.agent import Agent


def tool_call(name="get_price", **arguments):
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
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }],
            },
        }],
        usage={"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50},
    )


def test_price_and_follow_up_through_cli(monkeypatch, capsys):
    client = Mock()
    create = client.chat.completions.create
    create.side_effect = [tool_call(product_code="BRENT_FM"), tool_call(days_ago=7)]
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
        tool_call(product_code="EBOB_BARGES", on_date="2026-10-17"),
        tool_call(product_code="WTI_FM", on_date="2026-12-01"),
        tool_call(days_ago=7),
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
    client.chat.completions.create.return_value = tool_call(days_ago=7)
    assert "Which product" in Agent(client).handle("and a week ago?")


def test_offline_cli_never_constructs_an_api_client(monkeypatch, capsys):
    def forbid_client(*args, **kwargs):
        raise AssertionError("Offline mode tried to create an API client")

    monkeypatch.setattr("src.agent.OpenAI", forbid_client)
    turns = iter(["Where’s Brent?", "and a week ago?", "compare Brent and WTI", "and a week ago?", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(turns))
    cli.main(["--offline"])
    transcript = capsys.readouterr().out
    assert "79.96 USD/bbl on 2026-10-30" in transcript
    assert "78.81 USD/bbl on 2026-10-23" in transcript
    assert "8.24 USD/bbl below WTI Front Month on 2026-10-30" in transcript
    assert "11.29 USD/bbl below WTI Front Month on 2026-10-23" in transcript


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
    create.return_value = tool_call(product_code="BRENT_FM")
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


def test_model_routes_a_mixed_unit_spread_and_repeats_both_legs():
    client = Mock()
    create = client.chat.completions.create
    create.side_effect = [
        tool_call("get_spread", product_a="RBOB", product_b="Eurobob", on_date="2026-10-17"),
        tool_call("get_spread", days_ago=7),
    ]
    agent = Agent(client)

    # RBOB is quoted in US cents/gallon, Eurobob in USD/tonne. October 17 is a Saturday.
    assert agent.handle("How did RBOB settle relative to Eurobob on 17 October?") == (
        "RBOB Front Month settled 8.43 USD/bbl below Eurobob Oxy Barges on 2026-10-16."
    )
    assert agent.handle("What was the gap seven days before that settlement?") == (
        "RBOB Front Month settled 13.10 USD/bbl below Eurobob Oxy Barges on 2026-10-09."
    )
    assert {"get_price", "get_spread"} <= {t["function"]["name"] for t in create.call_args.kwargs["tools"]}
    context = create.call_args.kwargs["messages"][0]["content"]
    assert all(value in context for value in ["get_spread", "RBOB_FM", "EBOB_BARGES", "2026-10-16"])


def test_clarification_completes_the_original_comparison_without_guessing():
    agent = Agent(Mock())
    question = agent.handle("jet diff to gasoil on 2026-10-17")
    assert question == "Did you mean ICE Low Sulphur Gasoil or Singapore Gasoil 10ppm?"
    # "Singapore" on its own names three products, but only one of the two choices.
    assert agent.handle("Singapore") == (
        "NWE Jet CIF Cargoes settled 16.54 USD/bbl above Singapore Gasoil 10ppm on 2026-10-16."
    )
    assert agent.handle("and a week ago?").endswith("18.25 USD/bbl above Singapore Gasoil 10ppm on 2026-10-09.")
    assert agent.model_calls == 0


def test_dated_price_to_regional_spread_and_back_to_a_single_price():
    agent = Agent(offline=True)
    agent.handle("price of Eurobob on 2026-10-17")
    assert agent.handle("compare that with Singapore") == (
        "Eurobob Oxy Barges settled 18.44 USD/bbl above Singapore 92 RON on 2026-10-16."
    )
    assert "Coverage" in agent.handle("Brent vs WTI on 2026-12-01")
    assert agent.handle("and a week ago?").endswith("20.88 USD/bbl above Singapore 92 RON on 2026-10-09.")
    assert agent.handle("compare that with Singapore today").endswith("14.81 USD/bbl above Singapore 92 RON on 2026-10-30.")
    agent.handle("where's Brent?")
    assert agent.handle("and a week ago?") == "Brent Front Month settled at 78.81 USD/bbl on 2026-10-23."


def test_reversing_a_pair_changes_direction_and_zero_is_level():
    agent = Agent(offline=True)
    assert agent.handle("Brent vs WTI today?") == "Brent Front Month settled 8.24 USD/bbl below WTI Front Month on 2026-10-30."
    assert agent.handle("WTI vs Brent today?") == "WTI Front Month settled 8.24 USD/bbl above Brent Front Month on 2026-10-30."
    assert "settled level on 2026-10-30 (0.00 USD/bbl spread)" in agent.handle("Brent vs Brent")


@pytest.mark.parametrize(("leg", "product", "price"), [
    ("first", "Brent", "79.26"), ("second", "WTI", "83.92"),
])
def test_outright_price_uses_the_requested_comparison_leg_and_date(leg, product, price):
    agent = Agent(offline=True)
    agent.handle("Brent vs WTI on 2026-10-15")
    assert agent.handle(f"What was the outright price of the {leg} leg in that comparison?") == (
        f"{product} Front Month settled at {price} USD/bbl on 2026-10-15."
    )
    assert agent.handle(f"where's {product}?").endswith("on 2026-10-30.")


def test_model_price_followup_inherits_resolved_date_and_respects_date_override():
    client = Mock()
    create = client.chat.completions.create
    create.side_effect = [tool_call(), tool_call(product_code="second leg", on_date="2026-10-30")]
    agent = Agent(client)
    agent.handle("Brent vs WTI on 2026-10-17")
    assert agent.handle("How much was the primary outright?").endswith("on 2026-10-16.")
    agent.handle("Brent vs WTI on 2026-10-15")
    assert agent.handle("Give me today's outright for the benchmark.") == (
        "WTI Front Month settled at 88.20 USD/bbl on 2026-10-30."
    )


def test_model_expanding_benchmark_to_a_code_preserves_only_contextual_dates():
    client = Mock()
    client.chat.completions.create.return_value = tool_call(product_code="WTI_FM")
    agent = Agent(client)
    agent.handle("Brent vs WTI on 2026-10-15")
    assert agent.handle("How much did the benchmark itself settle at in that spread?") == (
        "WTI Front Month settled at 83.92 USD/bbl on 2026-10-15."
    )
    agent.handle("Brent vs WTI on 2026-10-15")
    assert agent.handle("where's WTI?").endswith("on 2026-10-30.")


def test_model_routes_historical_questions_without_receiving_price_rows():
    client = Mock()
    create = client.chat.completions.create
    create.side_effect = [
        tool_call("get_price_move", product_code="naphtha", start_date="2026-10-26"),
        tool_call("compare_volatility", product_a="Brent", product_b="WTI"),
    ]
    agent = Agent(client)
    assert "-2.93%" in agent.handle("How much ground did naphtha lose?")
    assert "1.87% for Brent" in agent.handle("Which crude swung more over the same period?")
    assert {t["function"]["name"] for t in create.call_args.kwargs["tools"]} >= {"get_price_move", "compare_volatility"}
    messages = create.call_args.kwargs["messages"]
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "2026-10-26" in messages[0]["content"] and "643.70" not in str(messages)


def test_model_routes_note_followup_without_receiving_the_note(monkeypatch):
    client = Mock()
    create = client.chat.completions.create
    create.side_effect = [
        tool_call("get_market_commentary", vertical="the gasoline desk", on_date="2026-10-15"),
        tool_call("get_market_commentary", topic="inventories", two_lines=True),
    ]
    body = "Freight eased. Demand held steady. Cargoes traded.\n\nStocks at the terminal fell by 4%."
    fetch = Mock(return_value={"vertical": "Gasoline", "date": "2026-10-15", "commentary": body})
    monkeypatch.setattr("src.market_tools.get_market_commentary", fetch)
    agent = Agent(client)

    assert "Freight eased." in agent.handle("Give me the gasoline desk read for 15 October.")
    assert agent.handle("Pull out the stock detail briefly.") == (
        "Gasoline desk note, 2026-10-15.\nStocks at the terminal fell by 4%."
    )
    fetch.assert_called_once_with("Gasoline", "2026-10-15")
    assert "get_market_commentary" in [t["function"]["name"] for t in create.call_args.kwargs["tools"]]
    messages = create.call_args.kwargs["messages"]
    assert "Gasoline" in messages[0]["content"] and "2026-10-15" in messages[0]["content"]
    assert "Freight eased" not in str(messages) and "4%" not in str(messages)
