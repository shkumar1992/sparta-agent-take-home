# Take-home: Build a Market Data Agent

## The situation

Our analysts answer the same kinds of questions all day. The data sits behind a handful of internal functions. We want a conversational agent in front of those functions: the user types a question in plain English, the agent works out what they're asking, calls the right function(s), and answers.

You'll build that agent in Python, directly on the official `openai` SDK. No agent frameworks.

## Run the market data CLI

OpenAI is the default provider. After installing the dependencies, run these
commands in Bash or Zsh. Paste your key at the hidden prompt and press Enter.
The exported key is available to the CLI for this terminal session.

```bash
printf 'OpenAI API key: '
IFS= read -rs OPENAI_API_KEY
printf '\n'
export OPENAI_API_KEY
python -m src.cli
```

The default model is `gpt-6-luna`. Set `OPENAI_MODEL` to choose another model.
For a fresh checkout, install the dependencies with Python 3.11+ first.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Ask `where's brent?` for the latest synthetic settlement in its native unit.
Try `Brent vs WTI today?` to see which settled higher and by how much in
USD/bbl. The market API converts both legs before calculating the spread.
In either case, `and a week ago?` repeats the last lookup seven calendar days
before the reported settlement date.

After `Brent vs WTI on 2026-10-15`, ask `what was the outright price of the
first leg in that comparison?` to get Brent's October 15 settlement. You can
also ask for the second leg or specify a different date.

For a dated comparison, try `price of Eurobob on 2026-10-15`, then
`compare that with Singapore`. The agent keeps the settlement date and uses
the Singapore gasoline benchmark. If you ask `jet diff to gasoil`, it offers
both gasoil contracts. Reply `ICE` or `Singapore` to complete the comparison.
Type `/quit` to exit.

Ask `is naphtha up or down this week?` for the absolute and percentage move
from the first to the last settlement in the dataset's latest calendar week
(Monday through the latest available date). You can also ask
`how's ICE gasoil moved since September?` or specify `from YYYY-MM-DD to YYYY-MM-DD`.
Only settlements inside the requested range count. After a historical lookup,
`and a week ago?` shifts both ends of the range back seven calendar days.

Try `Brent vs WTI volatility this week`, or ask `which one's more volatile?`
after comparing two settlements. Volatility is the sample standard deviation
of daily close-to-close percentage returns, reported without annualizing.
Both markets use the same return intervals, with at least two matched returns.
An omitted period reuses the last historical range. Otherwise it defaults to
the latest data week, or the week through the quoted date for a follow-up.

For desk commentary, try these turns in one CLI session.

```text
what’s going on in gasoline?
summarise it in two lines
anything about inventories?
```

The first turn fetches the latest dated gasoline note. The two follow-ups use
that same full note locally, even when inventories were left out of the overview.
All three prompts together use one desk-note fetch and zero model calls. For a
historical note, add `on 2026-10-15` to the opening question. Switching markets
or dates changes the active note. A successful settlement lookup clears it.
Try `anything about inventories in crude on 2026-10-15?` to search another
dated note. Changing only the market in a topic follow-up keeps the note date.
If you ask about inventories before selecting a market, reply
`Gasoline` to complete the request, even after reopening the session.

### Optional modes

**Offline.** Run `python -m src.cli --offline` to try desk shorthand without
an API key. Offline mode makes zero model calls. In model-backed modes,
familiar shorthand such as `Brent vs WTI` also runs locally. Free-form
comparisons use the model to extract the markets and date.

**GroqCloud.** To use Groq as an optional provider, set its key in Bash or Zsh
and launch the CLI with `--groq`.

```bash
printf 'Groq API key: '
IFS= read -rs GROQ_API_KEY
printf '\n'
export GROQ_API_KEY
python -m src.cli --groq
```

This uses the same OpenAI SDK with Groq's endpoint and its `openai/gpt-oss-20b`
model. You can also store the key in `~/.config/sparta-market-agent/groq-api-key`
with read and write permissions only for your user (mode `600`). The environment
variable takes precedence. Create the key in your Free Plan organization to use
its free quota. [GroqCloud API keys](https://console.groq.com/keys)

### Reopen a conversation

The CLI saves each answered turn. Launch it again under the same local login
to resume the `main` session and see the last reply. On a shared login, give
each analyst a profile. Add a session name to keep separate conversations.

```sh
python -m src.cli --analyst maya --session crude
```

Ask `Brent vs WTI today?`, type `/quit`, then run the same command and ask
`and a week ago?`. The CLI remembers the pair and the settlement date.
It also restores historical windows, unanswered product choices, and the full
active desk note, so inventory follow-ups can reuse the exact text across
restarts. You can reopen the same session with `--offline`.

One local SQLite database holds the latest reply and follow-up context per
analyst and session. It lives at
`~/.local/state/sparta-market-agent/sessions.sqlite3`, or under
`$XDG_STATE_HOME/sparta-market-agent/` if set. Access follows the operating
system account. Profile names organize conversations within that account.
When two terminals answer from the same starting point, the first saved turn
wins. The other terminal shows the newer reply so you can re-enter the question
with that context.

Run `python -m pytest -q` for the offline checks, which use simulated model
tool calls and the supplied market data. They require no key or API credit.

## What you get

```
sparta-agent-take-home/
├── README.md            ← you are here
├── requirements.txt
└── src/
    ├── market_tools.py  ← the functions your agent can call (already implemented, mock data)
    ├── agent.py         ← your starting point (mostly empty)
    └── cli.py           ← a tiny REPL that talks to your agent
```

`market_tools.py` is the "internal API". Treat it as something another team owns: you can read it, wrap it and call it, but don't change its behaviour.

## What users should be able to ask

1. **"Where's X?"** — Price checks. A user asks for the price of a product, today or on some other day.
   > *where's brent* · *what did eurobob settle at on 15 Oct* · *and a week ago?*

2. **"X vs Y"** — Comparing markets. A user wants to know how two products stand against each other.
   > *brent vs wti today?* · *jet diff to gasoil* · *compare that with singapore*

3. **"How has X moved?"** — Moves over time. A user wants to know what a product has done over a period: direction, size of the move, how choppy it's been.
   > *is naphtha up or down this week* · *how's ICE gasoil moved since september?* · *which one's more volatile?*

4. **"What's going on in X?"** — Market colour. A user wants the desk's view on a market, and then digs into it.
   > *whats going on in gasoline* · *summarise it in 2 lines* · *anything about inventories?*

Users aren't careful. They use nicknames, leave things out, ask follow-ups that only make sense in context, and sometimes ask for things we can't do.

### How it will be used

- More than one analyst uses it, and people come back to a conversation later.
- We'll run it at volume, so the LLM bill matters.

## Rules

- Python 3.11+. Use the `openai` package for model calls. Any model you like.
- You can use any coding assistant you want. You must be able to explain and defend every line.
- Aim for around **4 hours**. Don't gold-plate. We'd rather see clear thinking on a smaller scope than a sprawling system.

## What to send back

1. A git repo (zip or link) with your code. Keep the commit history.
2. A `DESIGN.md` (1–2 pages) covering:
   - The assumptions you made, and the questions you would have asked a product owner if you could
   - How the agent goes from a user message to a function call
   - What the agent remembers within a conversation and across sessions, and what you chose *not* to keep
   - What you did to keep LLM usage efficient, and how you know it worked (numbers beat adjectives)
   - What breaks first at 100x usage, and what you'd do next with another week
3. Instructions to run it: `OPENAI_API_KEY=... python -m src.cli` should be enough.

Tests are welcome. We care more about which things you chose to test than about coverage.

## What happens next

We'll book a 60-minute session where you walk us through your solution, we run it together, and we change a requirement live to see how the design flexes.
