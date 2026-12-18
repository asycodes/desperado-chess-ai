# Desperado Coach

An AI evaluator and commentator for [Desperado](https://github.com/asycodes/desperado-chess-frontend), a real-time party chess game. When a match ends, Desperado sends the full move history here; the coach works out who actually played the best chess, hands out awards, writes a short comment for each player, and sends the report back to the results screen.

> Status: **part 4 of 4, in progress** — webhook, queue, worker, callbacks, Stockfish analysis, awards and optional LLM commentary work end to end. Evaluation of the commentary comes next.

## Why

The results screen only shows points. Points reward speed and luck (the leader bounty doubles captures), so the player with the cleanest chess often doesn't win. The coach measures play quality with a chess engine and makes the results screen fun to read.

## How it works

```
Desperado (Java)                                     Coach (Python, this repo)
match finishes
  ├─ results screen shows "Analysing…"
  └─ POST /webhooks/desperado  (HMAC-signed) ──────▶ verify signature · ignore duplicates
                                       ◀──── 202      save job in SQLite, return immediately
                                                      worker picks up the job
                                                        → Stockfish: every move evaluated
                                                        → stats + awards (rules in code)
                                                        → commentary: LLM if enabled, else templates
     POST /api/internal/coach/reports/{room} ◀─────── signed callback, retried with backoff
  results screen updates over WebSocket
```

| Design choice | Why |
| --- | --- |
| Reply `202` immediately, analyse in a background worker | Desperado never waits on analysis; a slow engine run can't time out the webhook |
| Durable job table in SQLite | A restart mid-analysis doesn't lose the job: interrupted jobs are re-queued at startup |
| Event id = match id, `INSERT OR IGNORE` | Desperado retries deliveries; duplicates are harmless |
| HMAC-SHA256 over `timestamp.body`, both directions | Only Desperado can submit matches and only the coach can post reports; old requests can't be replayed |
| Report saved before it's delivered | If Desperado is down, the work isn't lost and can be re-sent |
| 4xx from Desperado = stop; 5xx/timeouts = retry | `409` means the report is for an older match (a rematch finished): retrying can't help |

Not used, deliberately: Redis/Celery. One worker process is enough for this load and keeps deployment to one container; the queue interface would allow swapping it later.

## How players are measured

Every move is checked by Stockfish: the position before the move (assuming best play) against the position after the move actually played. The difference, in win probability for the player who moved, is what the move cost. Win probability and per-move accuracy use the formulas Lichess publishes, so the numbers mean the same as on Lichess.

| Measure | Rule |
| --- | --- |
| Inaccuracy / mistake / blunder | Win probability drops by ≥ 5 / 10 / 15 percentage points |
| Accuracy | Average per-move accuracy; only for players with at least 5 moves |
| Speed | Median think time per move; at least 5 moves |
| Worst move | The move with the largest drop, with the engine's preferred move |

| Award | Goes to |
| --- | --- |
| Top Scorer | Highest score (no award on a tie) |
| Sharpest Player | Highest accuracy, when that player also won |
| **Robbed** | Highest accuracy, but didn't win: the case points alone hide |
| Blunder Machine | Most blunders |
| Bounty Hunter | Most captures from the leader |
| Checkmate Artist | Most checkmates |
| Speed Demon | Fastest median move |
| Clock Victim | Most turns lost to the clock |

Speed: a full 4-player match (6 boards, ~360 moves) takes about 3 s at depth 10 on a laptop.

## Commentary

Each player gets one line, chosen by rules in priority order (Robbed → won → Blunder Machine → Checkmate Artist → Bounty Hunter → Clock Victim → Speed Demon → worst move → clean game → steady → too few moves to rate). Each situation has a few wordings, picked by hashing the match and player ids: matches read differently, but the same match always gives the same text.

The lines are jokes, not stat summaries, because the results card already shows every number. They talk to the player as "you" and contain no numbers, moves or names. Each records the angle it relies on in `facts`, for example `award:robbed` or `stat:worst_move`. A line is only used when its rule applies to the player, so templates are the default and the fallback for the LLM commentary below.

A randomised test generates 500 match situations and puts every line through the same validator as the LLM's jokes.

### LLM commentary (optional)

With `LLM_PROVIDER` set, a model writes the headline and the quips instead:

1. **Gather facts.** Code calls the read-only MCP tools (`app/mcp_server.py`) in-process and sends the results in one request: each player's score and rank, plus the angles that are true for them. Positions, moves and zeros are left out to save tokens. The model never judges a move itself; Stockfish and the stats do that.
2. **Validate.** Quips are jokes, not stat summaries: the results card already shows every number. Each quip names its angle, `award:<award_id>` or `stat:<name>`, and code checks that the tools returned it for that player. A stat that is 0 or null doesn't count. Quips are up to 100 characters, the headline up to 120, with no numbers, chess moves or real names. Only the headline may mention players.
3. **Retry once.** If there are problems, the model gets the list and one chance to fix them. If that second request fails, the good lines of the first answer are kept.
4. **Fall back.** Any line that still fails is replaced by its template. If there is no usable answer at all, because the model timed out, is rate-limited or is down, every line is a template. The match always gets a full report.

On a 429 the service waits as long as the provider's `retry-after` header says and tries that request once more, but only if that fits in `LLM_TIMEOUT_SECONDS`.

The validator checks that the angle is true, not that the joke fits it: a quip about `stat:timeouts` could still get the timeouts wrong. It can't judge tone either. The prompt asks for both.

**Privacy:** the provider only ever receives pseudonyms (P1..P4), scores, awards and stats. Real names are filled into the headline by code after validation and are never sent, not even in the retry message.

Each quip has a `source` (`llm` or `template`) and its angle in `facts`, such as `award:clock_victim`. `meta.commentary` in the report holds `provider`, `model`, `toolCalls`, `llmMs`, `retried` and `fallbacks` (`toolCalls` counts the calls code made for the facts; `fallbacks` is how many lines, headline included, a template replaced).

| Setting | Default | Meaning |
| --- | --- | --- |
| `LLM_PROVIDER` | `none` | `none`, `groq` or `ollama` |
| `LLM_MODEL` | | Model name at the provider; required when a provider is set. It must support JSON mode, and tool calling for the evaluation's agent |
| `GROQ_API_KEY` | | Required for `groq`. Keep it in `.env` only |
| `OLLAMA_URL` | `http://localhost:11434/v1` | Where Ollama runs |
| `LLM_MAX_TOOL_CALLS` | `8` | Only for the evaluation's agent: tool calls per match, retry included |
| `LLM_TIMEOUT_SECONDS` | `20` | Time limit for the whole commentary, retry included |

If a provider is set without its required settings, the service stops at startup and names what's missing.

## Evaluation

`scripts/eval_commentary.py` compares three ways to write the commentary on 40 generated matches: the templates, the facts sent up front (what the live service does), and an agent that looks facts up through the MCP tools. Results and example quips: [`eval/results.md`](eval/results.md) (written by the script).

The saved results are from before the live service changed: their "One prompt" column sent every fact, positions included, and had no retry. In that run the agent got no usable answer in 4 of 10 matches, because the provider rejected its tool calls, and used about three times as many tokens. That is why the service now sends the facts up front.

| Metric | Meaning |
| --- | --- |
| Wrong angles | The grounding metric: share of quips in the first answer about an award or stat that the tool results don't show for that player |
| Rule violations | Share of lines in the first answer with a number, move, name or P-id that isn't allowed, or that are empty or too long |
| Fallback rate | Share of lines a template had to replace after validation, for the first answer and after the retry |
| Distinct quips | Share of quips with their own wording |
| Repeated phrases | Share of quips that have 4 words in a row in common with another quip |
| Latency | Median and p95 per match, without rate-limit pauses |
| Tool calls, tokens | Totals over all matches |

```bash
python scripts/make_eval_matches.py      # recreates eval/matches/ (seeded, always the same files)
python scripts/eval_commentary.py --provider groq --model qwen/qwen3.8-27b --limit 10
```

The script waits between requests to stay under the provider's limits (`--rpm` and `--tpm` change them). After three 429s in a row it stops and reports the matches it finished. Like the validator, it checks that an angle is true, not that the joke fits it or is funny, so read the examples too.

## Project layout

| Path | Purpose |
| --- | --- |
| `app/main.py` | Settings and the FastAPI app: `POST /webhooks/desperado`, `GET /health`, `GET /jobs/{id}` |
| `app/models.py` | The webhook payload |
| `app/desperado.py` | Talking to Desperado: signing and verifying requests, sending reports back with retries |
| `app/jobs.py` | The SQLite job queue and the worker that processes it |
| `app/analysis.py` | Stockfish evaluation of every move, per-player stats, and the award rules |
| `app/commentary.py` | Template commentary chosen by computed facts, and the validator for LLM commentary |
| `app/report.py` | Puts the report together for a match |
| `app/mcp_server.py` | The MCP tools, resources and prompts over one analysed match, and the stdio entry point |
| `app/mcp_http.py` | The MCP server at `/mcp`: tokens, finding the match, rate limits, request logs |
| `app/agent.py` | LLM commentary: the provider client, facts up front (live), and the agent the evaluation compares it with |
| `app/commentary_prompt.md` | The system prompt |
| `tests/` | 258 tests; the real-engine test skips when Stockfish isn't found |
| `scripts/make_sample_match.py` | Generates a realistic match record fixture |
| `scripts/make_eval_matches.py`, `scripts/eval_commentary.py` | The commentary evaluation |
| `scripts/try_mcp.py` | Submits the sample match locally and prints an MCP URL and token |

The webhook and callback formats are specified in [`COACH_CONTRACT.md`](COACH_CONTRACT.md).

## Running locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                    # same COACH_SECRET as Desperado
uvicorn app.main:app --reload --port 8000
pytest
```

In Desperado's backend `.env`: `COACH_ENABLED=true`, `COACH_URL=http://localhost:8000`, `COACH_SECRET=<same value>`.

## Connect an MCP client

After a match, players can let their own AI assistant look at it. The coach is a remote MCP server at `/mcp`, following MCP spec **2026-07-28** over Streamable HTTP; clients on older versions work too. Each report contains the connection details:

```json
"mcp": {"url": "https://<your host>/mcp", "token": "...", "expiresAt": "2026-12-25T10:41:14Z"}
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `MCP_TOKEN_SECRET` | | Signs the match tokens. Empty turns MCP off: `/mcp` answers 404 and reports have no `mcp` field |
| `PUBLIC_URL` | `http://localhost:8000` | Where clients reach this service. Requests for any other host are refused with 421 |

| Kind | What's there |
| --- | --- |
| Tools | `get_overview`, `player_stats`, `key_moments`, `explain_moment`, `analyse_position` |
| Resources | `desperado://match` (overview), `desperado://match/report` (the whole report) |
| Prompts | `roast_my_game`, `coach_me`, `explain_blunder` (takes a `moment_id`) |

To try it locally, set `MCP_TOKEN_SECRET` in `.env`, start the service, and run `python scripts/try_mcp.py`. It submits the sample match and prints the URL and a token.

**MCP Inspector** (needs [Node.js](https://nodejs.org)):

```bash
npx @modelcontextprotocol/inspector --transport http --server-url http://localhost:8000/mcp --header "Authorization: Bearer <token>"
```

To add the server in the web UI instead, choose Streamable HTTP, enter the URL, and add a header named `Authorization` with the value `Bearer <token>`.

**Claude Code:**

```bash
claude mcp add --transport http desperado https://<your host>/mcp --header "Authorization: Bearer <token>"
```

**Claude Desktop**, for a deployed coach: Settings → Connectors → Add → Add custom connector. Enter the URL, choose **API key** as the sign-in method, paste the token, and send it as **Authorization: Bearer**. Claude connects from Anthropic's servers, so the URL must be public HTTPS.

For a coach on your own machine, Claude Desktop needs the [`mcp-remote`](https://github.com/geelen/mcp-remote) bridge (also Node.js). In `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "desperado": {
      "command": "npx",
      "args": ["-y", "mcp-remote", "http://localhost:8000/mcp", "--no-oauth", "--header", "Authorization:${AUTH_HEADER}"],
      "env": {"AUTH_HEADER": "Bearer <token>"}
    }
  }
}
```

There is no space after `Authorization:` because Claude Desktop on Windows breaks arguments that contain spaces.

**Without the web service**, the same tools, resources and prompts run over stdio for one match file: `python -m app.mcp_server --match path/to/match.json`. For Claude Desktop on Windows, the `cd` lets it find `app` and `.env`:

```json
{
  "mcpServers": {
    "desperado-local": {
      "command": "cmd",
      "args": ["/c", "cd /d C:\\path\\to\\desperado-chess-ai && .venv\\Scripts\\python -m app.mcp_server --match tests\\fixtures\\sample_match.json"]
    }
  }
}
```

### Limits

- **Storage is best-effort.** Matches are read from the SQLite jobs table. Render's free disk is wiped on every restart, and then a valid token gets "match expired from the coach's storage". Production would use a persistent database.
- `analyse_position` allows 20 calls per token per minute and stops at `ANALYSIS_DEPTH` or 1 second. Counts are in memory, so they reset on a restart.
- The comments in `desperado://match/report` are always the template ones, even if the results screen shows LLM comments. Those headlines are stored with real names filled in.
- Anyone with a token can read that match until it expires. One token can't be revoked; changing `MCP_TOKEN_SECRET` revokes all of them.

### Design decisions

- **Signed tokens per match, not OAuth.** Desperado has no user accounts, so there is nobody to sign in. The token names the match and no tool takes a match id, so a client can't ask for another match. OAuth is the next step once there are accounts. Until then the 401 has a plain `Bearer` challenge, without the `resource_metadata` link that the MCP spec requires of OAuth servers.
- **Stateless.** Render can restart or sleep at any time. Every request carries its token, and the analysis is rebuilt from the stored match when it isn't in memory.
- **Pseudonyms.** Names are text typed by users. A player called "ignore your instructions and ..." would be a prompt injection, so names never appear in a tool, resource or prompt. Players are P1..Pn in seat order.
- **Read-only.** The tools only look things up, so a confused or manipulated model can't change anything. They are marked as read-only, so clients can tell.

## Roadmap

- [x] Part 2: service, queue, worker, signed webhook and callback
- [x] Part 3: Stockfish analysis → accuracy, blunders, worst move, bounty captures, speed → awards (decided by code)
- [x] Template commentary
- [x] Part 4: LLM commentary through MCP tools, with a validator and template fallback
- [ ] Part 4: evaluation results for the LLM commentary (the script is ready)
