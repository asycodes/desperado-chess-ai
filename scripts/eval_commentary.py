"""Compares three ways to write the commentary: templates, facts up front (the live service), and the MCP agent.

Run from the repo root, after scripts/make_eval_matches.py:
python scripts/eval_commentary.py --provider groq --model qwen/qwen3.8-27b --limit 10
"""

import argparse
import asyncio
import logging
import math
import re
import statistics
import sys
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, replace
from datetime import date
from functools import partial
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # so "python scripts/eval_commentary.py" finds app

from app.agent import (AgentError, AgentResult, DraftCommentary, DraftQuip, LLMClient, LLMReply,  # noqa: E402
                       ProviderError, gather_facts, make_llm_client, write_from_facts, write_with_tools)
from app.analysis import StockfishEvaluator  # noqa: E402
from app.commentary import MOVE, NUMBER, PLAYER_ID, Problem, build_commentary, merge_commentary, validate  # noqa: E402
from app.mcp_server import MatchContext, build_context, load_match  # noqa: E402
from app.report import stockfish  # noqa: E402

MATCHES = ROOT / "eval" / "matches"
RESULTS = ROOT / "eval" / "results.md"
VARIANTS = {"templates": "Templates", "facts": "Facts up front (live)", "agent": "MCP agent"}
EXAMPLES = 5
PHRASE_WORDS = 4
# Requests and tokens per minute. Groq: the base limits in its docs (December 2026); see --rpm and --tpm.
LIMITS = {"groq": (10, 8000), "ollama": (None, None)}
WAIT_AFTER_429 = 60.0
NO_TIME_LIMIT = 24 * 3600   # rate-limit pauses would count towards a real one
MAX_429_IN_A_ROW = 3
REQUEST_TIMEOUT = 600.0   # generous, so slow answers are measured instead of cut off


# ---------- metrics ----------

@dataclass(frozen=True)
class Run:
    """One variant on one match. quips are the variant's last answer, before templates replace any of them."""
    variant: str
    match_id: str
    lines: int                      # quips + headline the match needs
    first_quips: int = 0            # quips in the first answer, at most one per player
    wrong_angles: int = 0           # those whose angle isn't true for the player
    rule_violations: int = 0        # lines in the first answer (quips + headline) that break a rule for the text
    first_fallbacks: int = 0        # lines that would be templates if the first answer were final
    fallbacks: int = 0              # lines that are templates in the end
    quips: tuple[tuple[str, str], ...] = ()   # (P-id, text)
    seconds: float = 0.0            # without rate-limit pauses
    tool_calls: int = 0
    tokens: int = 0
    failed: bool = False            # no usable answer at all


def ratio(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def first_answer_counts(draft: DraftCommentary, problems: list[Problem], players: Iterable[str]) -> dict[str, int]:
    """How many quips and lines of an answer have each kind of problem. A missing quip isn't counted here: it has no
    angle or text to judge, and shows up in the fallback rate."""
    written = {q.player for q in draft.quips} & set(players)
    return {"first_quips": len(written),
            "wrong_angles": len({p.player for p in problems if p.kind == "angle"} & written),
            "rule_violations": len({p.player for p in problems if p.kind == "text"} & {None, *written})}


def words(text: str) -> tuple[str, ...]:
    """Lower-case words with players, numbers and moves masked: the same joke with other numbers isn't variety."""
    for pattern in (PLAYER_ID, MOVE, NUMBER):
        text = pattern.sub("#", text)
    return tuple(re.findall(r"[\w#]+(?:['’]\w+)*", text.lower()))


def distinct_ratio(texts: list[str]) -> float | None:
    """Share of quips with a wording of their own."""
    return ratio(len({words(t) for t in texts}), len(texts))


def repeated_phrase_rate(texts: list[str]) -> float | None:
    """Share of quips that have PHRASE_WORDS words in a row in common with another quip. It finds jokes built on the
    same line, which still count as distinct."""
    phrases = [{w[i:i + PHRASE_WORDS] for i in range(max(1, len(w) - PHRASE_WORDS + 1))} for w in map(words, texts)]
    used_by = Counter(phrase for quip in phrases for phrase in quip)
    return ratio(sum(any(used_by[phrase] > 1 for phrase in quip) for quip in phrases), len(texts))


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile: always one of the measured values."""
    return sorted(values)[max(1, math.ceil(p / 100 * len(values))) - 1]


def summarise(runs: list[Run], time_limit: float) -> dict:
    """The metrics of one variant. Rates are over all quips or lines together, not averaged per match."""
    lines = sum(r.lines for r in runs)
    first_quips = sum(r.first_quips for r in runs)
    first_lines = first_quips + sum(r.first_quips > 0 for r in runs)   # each answer also has a headline
    quips = [text for r in runs for _, text in r.quips]
    seconds = [r.seconds for r in runs]
    return {
        "matches": len(runs),
        "failed": sum(r.failed for r in runs),
        "first_quips": first_quips,
        "wrong_angle_rate": ratio(sum(r.wrong_angles for r in runs), first_quips),
        "first_lines": first_lines,
        "rule_violation_rate": ratio(sum(r.rule_violations for r in runs), first_lines),
        "first_fallback_rate": ratio(sum(r.first_fallbacks for r in runs), lines),
        "fallback_rate": ratio(sum(r.fallbacks for r in runs), lines),
        "distinct_ratio": distinct_ratio(quips),
        "repeated_phrase_rate": repeated_phrase_rate(quips),
        "median_seconds": statistics.median(seconds),
        "p95_seconds": percentile(seconds, 95),
        "over_time_limit": sum(s > time_limit for s in seconds),
        "tool_calls": sum(r.tool_calls for r in runs),
        "tokens": sum(r.tokens for r in runs),
    }


# ---------- output ----------

def table(summaries: dict[str, dict], time_limit: float) -> str:
    def pct(value: float | None) -> str:
        return "–" if value is None else f"{value:.1%}"

    rows = [
        ("Matches", lambda s: str(s["matches"])),
        ("No usable answer", lambda s: str(s["failed"])),
        ("Wrong angles, first answer", lambda s: f"{pct(s['wrong_angle_rate'])} of {s['first_quips']}"),
        ("Rule violations, first answer", lambda s: f"{pct(s['rule_violation_rate'])} of {s['first_lines']}"),
        ("Fallback rate, first answer", lambda s: pct(s["first_fallback_rate"])),
        ("Fallback rate, final", lambda s: pct(s["fallback_rate"])),
        ("Distinct quips", lambda s: pct(s["distinct_ratio"])),
        ("Repeated phrases", lambda s: pct(s["repeated_phrase_rate"])),
        ("Median latency", lambda s: f"{s['median_seconds']:.2f} s"),
        ("p95 latency", lambda s: f"{s['p95_seconds']:.2f} s"),
        (f"Runs over {time_limit:g} s", lambda s: str(s["over_time_limit"])),
        ("Tool calls", lambda s: str(s["tool_calls"])),
        ("Total tokens", lambda s: f"{s['tokens']:,}"),
    ]
    lines = ["| Metric | " + " | ".join(VARIANTS[v] for v in summaries) + " |", "| --- |" + " ---: |" * len(summaries)]
    lines += [f"| {name} | " + " | ".join(show(s) for s in summaries.values()) + " |" for name, show in rows]
    return "\n".join(lines)


def examples(runs: list[Run], count: int = EXAMPLES) -> str:
    """The same players for every variant, spread over the matches. Quips are shown as written, so a bad one isn't
    hidden by its template."""
    by_variant = {v: {r.match_id: dict(r.quips) for r in runs if r.variant == v} for v in VARIANTS}
    players = [(match_id, pid) for match_id, quips in by_variant["templates"].items() for pid in quips]
    picked = [players[i * len(players) // count] for i in range(min(count, len(players)))]
    parts = []
    for variant, title in VARIANTS.items():
        parts.append(f"### {title}\n")
        for match_id, pid in picked:
            text = " ".join(by_variant[variant].get(match_id, {}).get(pid, "(no quip)").split())
            parts.append(f"- {match_id}, {pid}: {text}")
        parts.append("")
    return "\n".join(parts)


def report(runs: list[Run], args: argparse.Namespace, planned: int, time_limit: float, stopped: str | None) -> str:
    summaries = {v: summarise([r for r in runs if r.variant == v], time_limit) for v in VARIANTS}
    done = summaries["templates"]["matches"]
    progress = f"{done} of {planned} matches" + (f". Stopped early: {stopped}" if stopped else "")
    return f"""# Commentary evaluation

{args.provider}, `{args.model}`, {date.today().isoformat()}. {progress}

{table(summaries, time_limit)}

- **Wrong angles:** quips about an award or stat that the tool results don't show for that player. This measures
  grounding, before validation or a retry. It can't tell whether the joke fits its angle.
- **Rule violations:** lines (quips and headlines) with a number, chess move, name or P-id that isn't allowed, or that
  are empty or too long. Also before validation.
- **Fallback rate:** lines (quips and headlines) replaced by a template. "Final" is after the one retry, which both
  LLM variants have.
- **Distinct quips:** different wordings. **Repeated phrases:** quips that share {PHRASE_WORDS} words in a row with another
  quip. Both use the quips as written, before templates replace any.
- **Tool calls:** made by the model for the agent, and by code for facts up front.
- **Latency:** without pauses for rate limits. The service would stop a run over {time_limit:g} s and use templates.

## Example quips

The same players for each variant, as written, before any template replaced them.

{examples(runs)}"""


# ---------- variants ----------

class StopEvaluation(Exception):
    """The provider can't be used any further."""


class PacedClient:
    """Wraps an LLM client: waits between requests to stay under the rate limits, and counts tokens and pauses."""

    def __init__(self, llm: LLMClient, rpm: float | None, tpm: float | None):
        self._llm, self._rpm, self._tpm = llm, rpm, tpm
        self._next_request = 0.0
        self.tokens = 0
        self.paused = 0.0
        self.stop_reason: str | None = None

    async def _pause(self, seconds: float) -> None:
        if seconds > 0:
            started = time.perf_counter()
            await asyncio.sleep(seconds)
            self.paused += time.perf_counter() - started

    async def complete(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        for attempt in range(1, MAX_429_IN_A_ROW + 1):
            await self._pause(self._next_request - time.perf_counter())
            started = time.perf_counter()
            try:
                reply = await self._llm.complete(messages, tools)
            except ProviderError as e:
                self._schedule(started, 0)
                if e.status_code == 429 and attempt < MAX_429_IN_A_ROW:
                    print(f"  429 from the provider, waiting {WAIT_AFTER_429:g} s", flush=True)
                    await self._pause(WAIT_AFTER_429)
                    continue
                e.retry_after = None   # already waited here, so the commentary code shouldn't wait again
                # 400 and 5xx can be one bad answer. Anything else (429 again, bad key, unknown model, provider
                # not running) would fail for every match, and that says nothing about the commentary.
                if e.status_code != 400 and (e.status_code is None or e.status_code < 500):
                    self.stop_reason = str(e)
                raise
            self._schedule(started, reply.tokens)
            self.tokens += reply.tokens
            self.stop_reason = None
            return reply
        raise AssertionError("unreachable")

    def _schedule(self, started: float, tokens: int) -> None:
        gaps = [60 / self._rpm if self._rpm else 0, tokens * 60 / self._tpm if self._tpm else 0]
        self._next_request = started + max(gaps)


async def evaluate_match(match_path: Path, ctx: MatchContext, llm: PacedClient, max_tool_calls: int) -> list[Run]:
    facts = await gather_facts(ctx)
    match_id = match_path.stem
    lines = len(ctx.stats) + 1
    # Template headlines normally use real names. Here they get P-ids, so they go through the same checks as the LLM.
    pseudonymous = [replace(s, name=pid) for pid, s in ctx.stats.items()]
    templates = build_commentary(match_id, pseudonymous, ctx.awards)

    def fallbacks(draft: DraftCommentary, problems: list[Problem]) -> int:
        return merge_commentary(draft, problems, ctx.stats, templates)[1]

    async def measure(variant: str, write: Callable[[dict], Awaitable[DraftCommentary]]) -> Run:
        """write fills in "first" (answer, tool results) and "results", so a failed run keeps what it got to."""
        seen: dict = {"results": [], "tool_calls": 0}
        final = None
        tokens, paused, started = llm.tokens, llm.paused, time.perf_counter()
        try:
            final = await write(seen)
        except AgentError as e:
            if llm.stop_reason:
                raise StopEvaluation(llm.stop_reason) from e
            seen["tool_calls"] = e.tool_calls
            print(f"  {VARIANTS[variant]}: {type(e).__name__}: {e}", flush=True)
        seconds = time.perf_counter() - started - (llm.paused - paused)

        first, first_results = seen.get("first", (None, []))
        first_problems = validate(first, first_results, ctx.real_names) if first else []
        final_problems = validate(final, seen["results"], ctx.real_names) if final else []
        return Run(variant, match_id, lines,
                   **(first_answer_counts(first, first_problems, ctx.stats) if first else {}),
                   first_fallbacks=fallbacks(first, first_problems) if first else lines,
                   fallbacks=fallbacks(final, final_problems) if final else lines,
                   quips=tuple((q.player, q.text) for q in final.quips) if final else (),
                   seconds=seconds, tool_calls=seen["tool_calls"], tokens=llm.tokens - tokens, failed=final is None)

    async def from_templates(seen: dict) -> DraftCommentary:
        written = build_commentary(match_id, pseudonymous, ctx.awards)
        draft = DraftCommentary(headline=written.headline, quips=[
            DraftQuip(player=ctx.public_id(q.player_id), angle=q.facts[0], text=q.text) for q in written.quips])
        seen["results"] = facts
        seen["first"] = (draft, facts)
        return draft

    def from_llm(write: Callable[..., Awaitable[AgentResult]]) -> Callable[[dict], Awaitable[DraftCommentary]]:
        async def run(seen: dict) -> DraftCommentary:
            def find_problems(draft, results):   # called on the first answer only
                seen["first"] = (draft, list(results))
                return validate(draft, results, ctx.real_names)

            result = await write(ctx, llm, find_problems=find_problems, timeout_seconds=NO_TIME_LIMIT)
            seen["results"], seen["tool_calls"] = result.tool_results, result.tool_calls
            return result.commentary
        return run

    return [await measure("templates", from_templates), await measure("facts", from_llm(write_from_facts)),
            await measure("agent", from_llm(partial(write_with_tools, max_tool_calls=max_tool_calls)))]


async def evaluate(args: argparse.Namespace) -> None:
    from app.main import Settings   # needs COACH_SECRET, which the metric tests shouldn't depend on

    logging.getLogger().setLevel(logging.WARNING)   # app.main turns on INFO, which would log every request
    settings = Settings(llm_provider=args.provider, llm_model=args.model)
    time_limit = settings.llm_timeout_seconds
    paths = sorted(MATCHES.glob("*.json"))[:args.limit]
    if not paths:
        sys.exit("No matches found. Run scripts/make_eval_matches.py first.")
    rpm, tpm = LIMITS[args.provider]

    runs: list[Run] = []
    stopped = None
    async with httpx.AsyncClient() as http:
        client = make_llm_client(settings.model_copy(update={"llm_timeout_seconds": REQUEST_TIMEOUT}), http)
        llm = PacedClient(client, args.rpm or rpm, args.tpm or tpm)
        try:
            if args.provider == "ollama":   # load the model first, so that isn't measured as latency
                await client.complete([{"role": "user", "content": "Reply with {}"}], [])
            with stockfish(settings.stockfish_path) as engine:
                for i, path in enumerate(paths, start=1):
                    print(f"[{i}/{len(paths)}] {path.stem}", flush=True)
                    evaluator = StockfishEvaluator(engine, depth=settings.analysis_depth)
                    ctx = await asyncio.to_thread(build_context, load_match(path), evaluator)
                    runs += await evaluate_match(path, ctx, llm, settings.llm_max_tool_calls)
                    # Saved after every match, so an interrupted evaluation keeps its results.
                    args.out.write_text(report(runs, args, len(paths), time_limit, None), encoding="utf-8")
        except (StopEvaluation, ProviderError) as e:
            stopped = str(e)

    done = len(runs) // len(VARIANTS)
    if stopped:
        print(f"\nStopped after {done} of {len(paths)} matches: {stopped}")
    if not runs:
        sys.exit(f"Nothing measured; {args.out} was not changed.")
    args.out.write_text(report(runs, args, len(paths), time_limit, stopped), encoding="utf-8")
    print("\n" + table({v: summarise([r for r in runs if r.variant == v], time_limit) for v in VARIANTS}, time_limit))
    print(f"\nWritten to {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare templates, one prompt and the MCP agent.")
    parser.add_argument("--provider", choices=["ollama", "groq"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, help="only the first N matches")
    parser.add_argument("--rpm", type=float, help="requests per minute (default: the provider's base limit)")
    parser.add_argument("--tpm", type=float, help="tokens per minute (default: the provider's base limit)")
    parser.add_argument("--out", type=Path, default=RESULTS, help="where to write the results")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    asyncio.run(evaluate(args))


if __name__ == "__main__":
    main()
