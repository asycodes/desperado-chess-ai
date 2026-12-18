"""Builds the report for a match: analysis, then awards, then commentary.
"""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from contextlib import contextmanager
from typing import TYPE_CHECKING

import chess.engine

from app.agent import AgentError, LLMClient, write_from_facts
from app.analysis import Award, Evaluator, PlayerStats, StockfishEvaluator, analyse_match, awards, player_stats, to_dict
from app.commentary import Commentary, build_commentary, merge_commentary, validate
from app.mcp_server import MatchContext, build_context
from app.models import MatchRecord

if TYPE_CHECKING:
    from app.main import Settings   # type only: app.main imports this module


log = logging.getLogger(__name__)

REPORT_VERSION = 4


def build_report_with(match: MatchRecord, evaluator: Evaluator) -> dict:
    """The report with template commentary."""
    started = time.perf_counter()
    moves = analyse_match(match, evaluator)
    stats = player_stats(match, moves)
    award_list = awards(stats)
    commentary = build_commentary(match.match_id, stats, award_list)
    return _report(match, stats, award_list, commentary, len(moves), _ms_since(started), _commentary_meta())


async def build_llm_report(match: MatchRecord, evaluator: Evaluator, llm: LLMClient, settings: "Settings") -> dict:
    """The report with LLM commentary, and templates for whatever the LLM couldn't deliver."""
    started = time.perf_counter()
    ctx = await asyncio.to_thread(build_context, match, evaluator)
    by_id = {s.player_id: s for s in ctx.stats.values()}
    stats = [by_id[p.player_id] for p in match.players]
    templates = build_commentary(match.match_id, stats, ctx.awards)
    analysis_ms = _ms_since(started)

    commentary, meta = await _llm_commentary(ctx, llm, settings, templates)
    return _report(match, stats, ctx.awards, commentary, len(ctx.moves), analysis_ms, meta)


async def _llm_commentary(ctx: MatchContext, llm: LLMClient, settings: "Settings",
                          templates: Commentary) -> tuple[Commentary, dict]:
    def find_problems(answer, tool_results):
        return validate(answer, tool_results, ctx.real_names)

    started = time.perf_counter()
    try:
        result = await write_from_facts(ctx, llm, find_problems=find_problems,
                                        timeout_seconds=settings.llm_timeout_seconds)
        problems = find_problems(result.commentary, result.tool_results)
        commentary, fallbacks = merge_commentary(result.commentary, problems, ctx.stats, templates)
        tool_calls, retried = result.tool_calls, result.retried
        if fallbacks:
            log.warning("LLM commentary: %d line(s) replaced by templates: %s", fallbacks,
                        "; ".join(map(str, problems)))
    except Exception as e:
        # AgentError is expected (timeout, 429, provider down), so one line is enough. Anything else is a bug:
        # log where it happened, but the match still gets its report.
        log.warning("LLM commentary failed, using templates: %s: %s", type(e).__name__, e,
                    exc_info=not isinstance(e, AgentError))
        commentary, fallbacks = templates, len(templates.quips) + 1
        tool_calls, retried = getattr(e, "tool_calls", 0), getattr(e, "retried", False)

    return commentary, _commentary_meta(settings.llm_provider, settings.llm_model, tool_calls, _ms_since(started),
                                        retried, fallbacks)


def _commentary_meta(provider: str = "none", model: str | None = None, tool_calls: int = 0, llm_ms: int = 0,
                     retried: bool = False, fallbacks: int = 0) -> dict:
    """fallbacks counts the lines (quips and headline) where a template replaced the LLM."""
    return {"provider": provider, "model": model, "toolCalls": tool_calls, "llmMs": llm_ms, "retried": retried,
            "fallbacks": fallbacks}


def _report(match: MatchRecord, stats: list[PlayerStats], award_list: list[Award], commentary: Commentary,
            moves_analysed: int, analysis_ms: int, commentary_meta: dict) -> dict:
    standings = sorted(stats, key=lambda s: (s.rank, s.player_id))
    return {
        "version": REPORT_VERSION,
        "matchId": match.match_id,
        "standings": [{"playerId": s.player_id, "name": s.name, "score": s.score, "rank": s.rank, "bot": s.bot}
                      for s in standings],
        "players": [_camel(to_dict(s)) for s in stats],
        "awards": [_camel(to_dict(a)) for a in award_list],
        "commentary": {
            "headline": commentary.headline,
            "quips": [{"playerId": q.player_id, "text": q.text, "facts": list(q.facts), "source": q.source}
                      for q in commentary.quips],
        },
        "meta": {"movesAnalysed": moves_analysed, "analysisMs": analysis_ms, "commentary": commentary_meta},
    }


def _ms_since(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


@contextmanager
def stockfish(path: str):
    engine = chess.engine.SimpleEngine.popen_uci(path)
    try:
        yield engine
    finally:
        engine.quit()


ExtraFields = Callable[[str], dict]   # match id -> fields to add to the report


def make_report_builder(stockfish_path: str, depth: int,
                        extra: ExtraFields = lambda match_id: {}) -> Callable[[MatchRecord], dict]:
    """One engine process per job: simple, isolated, and the start-up cost (~50 ms) is negligible."""
    def build(match: MatchRecord) -> dict:
        with stockfish(stockfish_path) as engine:
            report = build_report_with(match, StockfishEvaluator(engine, depth=depth))
        return report | extra(match.match_id)
    return build


def make_llm_report_builder(settings: "Settings", llm: LLMClient,
                            extra: ExtraFields = lambda match_id: {}) -> Callable[[MatchRecord], Awaitable[dict]]:
    """Like make_report_builder, but async, so waiting for the model doesn't hold up the API."""
    async def build(match: MatchRecord) -> dict:
        engine = await asyncio.to_thread(chess.engine.SimpleEngine.popen_uci, settings.stockfish_path)
        try:
            report = await build_llm_report(match, StockfishEvaluator(engine, depth=settings.analysis_depth), llm,
                                            settings)
            return report | extra(match.match_id)
        finally:
            try:
                await asyncio.to_thread(engine.quit)
            except chess.engine.EngineError as e:
                log.warning("Stockfish did not close cleanly: %s", e)   # the report is done, so keep it
    return build


def _camel(d: dict) -> dict:
    def conv(key: str) -> str:
        head, *rest = key.split("_")
        return head + "".join(w.title() for w in rest)
    return {conv(k): (_camel(v) if isinstance(v, dict) else v) for k, v in d.items()}
