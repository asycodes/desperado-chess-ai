# Commentary evaluation

groq, `qwen/qwen3.8-27b`, 2026-12-18. 10 of 10 matches

| Metric | Templates | One prompt, no tools | MCP agent |
| --- | ---: | ---: | ---: |
| Matches | 10 | 10 | 10 |
| No usable answer | 0 | 1 | 4 |
| Wrong angles, first answer | 0.0% of 30 | 11.5% of 26 | 11.8% of 17 |
| Rule violations, first answer | 0.0% of 40 | 31.4% of 35 | 21.7% of 23 |
| Fallback rate, first answer | 0.0% | 42.5% | 57.5% |
| Fallback rate, final | 0.0% | 42.5% | 42.5% |
| Distinct quips | 50.0% | 100.0% | 100.0% |
| Repeated phrases | 86.7% | 0.0% | 11.8% |
| Median latency | 0.00 s | 0.63 s | 2.32 s |
| p95 latency | 0.00 s | 0.79 s | 3.46 s |
| Runs over 30 s | 0 | 0 | 0 |
| Tool calls | 0 | 0 | 51 |
| Total tokens | 0 | 23,719 | 78,238 |

- **Wrong angles:** quips about an award or stat that the tool results don't show for that player. This measures
  grounding, before validation or a retry. It can't tell whether the joke fits its angle.
- **Rule violations:** lines (quips and headlines) with a number, chess move, name or P-id that isn't allowed, or that
  are empty or too long. Also before validation.
- **Fallback rate:** lines (quips and headlines) replaced by a template. "Final" is after the agent's one retry; the
  one-prompt variant has no retry, so compare the two on "first answer".
- **Distinct quips:** different wordings. **Repeated phrases:** quips that share 4 words in a row with another
  quip. Both use the quips as written, before templates replace any.
- **Latency:** without pauses for rate limits. The service would stop a run over 30 s and use templates.

## Example quips

The same players for each variant, as written, before any template replaced them.

### Templates

- eval-01, P1: You found the wrong move with great confidence.
- eval-02, P4: One of your moves has asked to remain anonymous.
- eval-05, P1: Your pieces held a meeting about one of your moves. You weren't invited.
- eval-07, P1: Best chess in the room, wrong scoreboard. Somewhere a coach is crying.
- eval-08, P4: You played the cleanest chess and still lost. Robbed in broad daylight.

### One prompt, no tools

- eval-01, P1: your opening move was so bad even the squares flinched
- eval-02, P4: slippery feet all over the board
- eval-05, P1: your board went from 'immaculate' to 'oops' in a single slip
- eval-07, P1: 78% accurate yet second? The universe hates a near-perfect file
- eval-08, P4: (no quip)

### MCP agent

- eval-01, P1: you defended like it was the fence around the lawn you own
- eval-02, P4: (no quip)
- eval-05, P1: (no quip)
- eval-07, P1: you played like a chess god and still left empty-handed
- eval-08, P4: You played like a grandmaster but finished like a tourist at a buffet.
