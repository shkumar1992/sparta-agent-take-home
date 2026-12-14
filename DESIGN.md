# Market data agent design

## How a question becomes an answer

At startup, the agent loads the catalogue and data coverage. Each turn through `Agent.handle` follows this order.

1. **Resolve an outstanding choice.** “Jet diff to gasoil” matches two gasoil contracts. The agent asks which one, then applies “Singapore” to the original comparison.
2. **Try desk shorthand.** Recognized spreads, moves, volatility questions and desk-note requests run locally. An outright price for the first or second leg uses the comparison date unless the analyst gives another date. “And a week ago?” shifts a settlement date or both ends of a historical window by seven calendar days.
3. **Use the model for other wording and standalone price lookups.** The official OpenAI SDK sends the question, five tool definitions, market and date references, and any pending clarification. The agent accepts one supported tool call, checks its arguments and resolves product names against the catalogue. Offline mode handles recognized price shorthand locally and offers a usage hint for unsupported wording.

Python formats every answer. Prices retain their native units. Spreads use USD/bbl. Volatility is the sample standard deviation of daily percentage returns over matched intervals. The commentary renderer counts recurring drivers and searches the full note for topic follow-ups. Price rows and note bodies stay out of the model prompt.

## What survives a restart

After each turn, the CLI saves the latest reply and context in SQLite under `(--analyst, --session)`, defaulting to the local login and `main`. Reopening in any provider mode displays that reply and restores three things.

| Saved context | What it lets the analyst do |
| --- | --- |
| Last successful tool, product, benchmark, resolved date and historical window | Repeat a dated lookup, even after a later lookup fails. |
| Pending tool arguments, unresolved field and catalogue candidates | Choose a gasoil contract or supply the missing market for an inventory question after restarting. |
| Active desk note with market, date and full text | Find inventory details omitted from the summary. A successful settlement lookup clears the note. |

The checkpoint omits earlier turns, price histories and credentials. Usage counters reset on restart. If two terminals save against the same revision, the first write wins and the other terminal shows the newer reply. Analysts sharing an OS login can open each other's profiles.

## Model calls for the example conversations

**15 user turns used 3 model calls.** Each row started with a fresh model-enabled agent using simulated SDK responses and the supplied market functions. Counts are application calls to `chat.completions.create`. Market reads exclude startup catalogue and coverage checks. Offline mode makes zero model calls. Its dated Eurobob prompt is `price of Eurobob on 2026-10-15`.

| Analyst turns, in order | Model calls per turn | Market data reads |
| --- | --- | --- |
| “Where’s Brent?” → “And a week ago?” | 1 + 1 | 2 prices |
| “What did Eurobob settle at on 15 Oct?” → “Compare that with Singapore” | 1 + 0 | 1 price, 1 spread |
| “Brent vs WTI today?” → “And a week ago?” → “Which one’s more volatile?” | 0 + 0 + 0 | 2 spreads, 2 histories |
| “Jet diff to gasoil” → “Singapore” | 0 + 0 | 1 spread, after clarification |
| “Is naphtha up or down this week?” → “And a week ago?” → “How’s ICE gasoil moved since September?” | 0 + 0 + 0 | 3 histories |
| “What’s going on in gasoline?” → “Summarise it in two lines” → reopen → “Anything about inventories?” | 0 + 0 + 0 | 1 desk note |

Both gasoline follow-ups used the same 3,977-character note. Reopening added zero calls. Run `python -m pytest -q` for the routing, call-count and restart checks.

## Assumptions and next steps

“Today” means the latest settlement, October 30, 2026 in this dataset. Weekend price lookups within coverage use Friday's settlement. Weeks start on Monday, and volatility is unannualized. Which calendars and volatility convention does the desk use? Who may reopen a session, and how long may it retain a note?

At 100× usage on a commentary-heavy desk, I expect duplicate note fetches to hurt first. Each fresh session reading the morning note pays the same two-second delay. With another week, I would measure fetches, model calls per turn and 95th-percentile response time, then cache notes by market and date across authorized sessions and invalidate them on correction. For price-heavy traffic, routing Brent price shorthand locally would save both calls in the first row.
