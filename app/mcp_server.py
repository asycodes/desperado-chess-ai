"""Read-only MCP tools, resources and prompts over the analysis of one match. Players appear as P1..Pn, never by
name: names are text typed by users, so they must not reach a model.

Run locally over stdio: python -m app.mcp_server --match path/to/match.json
"""

import argparse
import asyncio
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

import anyio.to_thread
import chess
from mcp import MCPError
from mcp.server import MCPServer
from mcp.server.context import ServerMiddleware
from mcp.server.mcpserver.exceptions import ResourceError, ToolError
from mcp.types import INVALID_PARAMS, ToolAnnotations
from pydantic import Field

from app.analysis import (AnalysedMove, Award, Evaluator, Moment, PlayerStats, StockfishEvaluator, analyse_match,
                          awards, moments, player_stats)
from app.commentary import build_commentary
from app.models import MatchRecord


MAX_PV_MOVES = 5


@dataclass(frozen=True)
class MatchContext:
    """Everything the tools need for one match. Dicts are keyed by the public ids the tools hand out."""
    match_id: str
    stats: dict[str, PlayerStats]                        # "P1" -> stats, in seat order
    awards: list[Award]
    moments: dict[str, tuple[Moment, AnalysedMove]]      # moment id -> the moment and its analysed move
    moves: list[AnalysedMove]
    evaluator: Evaluator
    real_names: dict[str, str]                           # "P1" -> name; for the caller only, never for a client

    def public_id(self, player_id: int) -> str:
        return next(pid for pid, s in self.stats.items() if s.player_id == player_id)


def build_context(match: MatchRecord, evaluator: Evaluator) -> MatchContext:
    moves = analyse_match(match, evaluator)
    stats = player_stats(match, moves)
    by_player = {s.player_id: s for s in stats}
    seats = sorted(match.players, key=lambda p: p.position)
    public = {p.player_id: f"P{i}" for i, p in enumerate(seats, start=1)}

    public_moments = {}
    for moment in moments(stats, moves):
        # Moment.id contains Desperado's own player id, so tools use an id built from the pseudonym.
        pid = public[moment.player_id]
        key = f"{pid}-worst" if moment.kind == "worst_move" else f"{pid}-mate-b{moment.board_id}g{moment.game_number}"
        public_moments[key] = (moment, _move_of(moment, moves))

    return MatchContext(
        match_id=match.match_id, stats={public[p.player_id]: by_player[p.player_id] for p in seats},
        awards=awards(stats), moments=public_moments, moves=moves, evaluator=evaluator,
        real_names={public[p.player_id]: p.name for p in seats},
    )


def _move_of(moment: Moment, moves: list[AnalysedMove]) -> AnalysedMove:
    # SAN is part of the key: after a timeout pass, one player can move twice under the same move number.
    def key(m):
        return m.player_id, m.board_id, m.game_number, m.move_number, m.san
    return next(m for m in moves if key(m) == key(moment))


# ---------- what the tools return (clients get these as output schemas) ----------

class OverviewPlayer(TypedDict):
    player: str
    score: int
    rank: int
    bot: bool


class OverviewAward(TypedDict):
    id: str
    title: str
    player: str
    value: str
    reason: str


class Overview(TypedDict):
    players: list[OverviewPlayer]
    awards: list[OverviewAward]


class Stats(TypedDict):
    player: str
    accuracy: Annotated[float | None, Field(description="0-100, null when the player made too few moves to rate")]
    blunders: int
    mistakes: int
    inaccuracies: int
    captures: int
    bounty_captures: Annotated[int, Field(description="captures from the leader, worth double points")]
    checkmates: int
    timeouts: int
    median_think_ms: int | None
    moves: int


class KeyMoment(TypedDict):
    moment_id: str
    kind: Literal["worst_move", "checkmate"]
    board: int
    game: int
    move_number: int
    move_played: str


class KeyMoments(TypedDict):
    player: str
    moments: list[KeyMoment]


class Explanation(TypedDict):
    moment_id: str
    player: str
    kind: Literal["worst_move", "checkmate"]
    fen_before: str
    move_played: str
    best_move: str | None
    win_percent_before: Annotated[float, Field(description="0-100, for the player who moved")]
    win_percent_after: Annotated[float, Field(description="0-100, for the player who moved")]
    label: Literal["inaccuracy", "mistake", "blunder"] | None


class PositionAnalysis(TypedDict):
    fen: str
    side_to_move: Literal["white", "black"]
    best_move: Annotated[str | None, Field(description="null when the game is already over")]
    variation: Annotated[list[str], Field(description="the expected line, moves by both sides")]
    win_percent_white: Annotated[float, Field(description="0-100")]


# ---------- prompts ----------

PROMPT_RULES = """Use this server's tools for every fact: start with get_overview, then player_stats, key_moments \
and explain_moment. Don't state numbers or moves the tools didn't return, and don't judge moves yourself.
Players are called P1, P2 and so on, in seat order. If I haven't said which one I am, show me the scores from \
get_overview and ask."""

ROAST = f"""Roast my Desperado chess match in 4 to 6 short lines. Be playful and tease only the chess, never the \
person. Finish with one thing I did well.

{PROMPT_RULES}"""

COACH = f"""Coach me on my Desperado chess match. Be serious and brief. Give me exactly 3 concrete things to improve, \
most important first. Back each one with a moment from key_moments: use explain_moment to name the move I played, the \
better move and what it cost in win chance. If I have fewer than 3 moments, back the rest with player_stats and say so.

{PROMPT_RULES}"""

EXPLAIN = """Explain the moment {moment_id} from my Desperado chess match to a club player. Call explain_moment with \
moment_id "{moment_id}" for the position, the move played and the better move. Then call analyse_position on that \
position for the expected line. Say why the move played was worse and what idea to look for next time. State only \
moves and numbers the tools return."""


# ---------- the server ----------

def build_server(source: MatchContext | Callable[[], Awaitable[MatchContext]], *,
                 before_engine_call: Callable[[], None] = lambda: None,
                 middleware: Sequence[ServerMiddleware] = ()) -> MCPServer:
    """source is the match, or a function that finds the one the current request may see; no tool takes a match id.
    before_engine_call can raise ToolError to refuse an engine call."""
    server = MCPServer("desperado-coach", title="Desperado Coach", middleware=list(middleware), instructions=(
        "Engine analysis of one finished Desperado chess match. Players are pseudonymised as P1..Pn by seat. "
        "Start with get_overview; key_moments gives the moment ids that explain_moment needs."))
    read_only = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True,
                                open_world_hint=False)
    # One search at a time: a second one on the same engine would cancel the first.
    engine_lock = asyncio.Lock()

    async def get_context() -> MatchContext:
        return source if isinstance(source, MatchContext) else await source()

    async def context_with(player: str) -> MatchContext:
        ctx = await get_context()
        if player not in ctx.stats:
            raise ToolError(f"Unknown player. Valid ids: {', '.join(ctx.stats)}")
        return ctx

    PlayerId = Annotated[str, Field(max_length=10, description='a player id such as "P1"')]
    MomentId = Annotated[str, Field(max_length=40, description="an id from key_moments")]
    Fen = Annotated[str, Field(max_length=100, description="a position in FEN")]

    @server.tool(title="Match overview", annotations=read_only)
    async def get_overview() -> Overview:
        """All players with score, rank and whether they are a bot, plus the awards given."""
        return _overview(await get_context())

    @server.tool(name="player_stats", title="Player stats", annotations=read_only)
    async def stats_for(player: PlayerId) -> Stats:
        """One player's numbers (player is e.g. "P1"). Accuracy and median think time are null when the player
        made too few moves to rate."""
        return _stats(await context_with(player), player)

    @server.tool(title="Key moments", annotations=read_only)
    async def key_moments(player: PlayerId) -> KeyMoments:
        """One player's notable moments: their worst move and their checkmates. Pass a moment_id to
        explain_moment for details."""
        ctx = await context_with(player)
        player_id = ctx.stats[player].player_id
        return {"player": player, "moments": [
            {"moment_id": key, "kind": m.kind, "board": m.board_id, "game": m.game_number,
             "move_number": m.move_number, "move_played": m.san}
            for key, (m, _) in ctx.moments.items() if m.player_id == player_id]}

    @server.tool(title="Explain a moment", annotations=read_only)
    async def explain_moment(moment_id: MomentId) -> Explanation:
        """The position before a moment, the move played, the engine's best move, and the mover's win chance
        (0-100) before and after. Label is inaccuracy, mistake, blunder or null."""
        ctx = await get_context()
        if moment_id not in ctx.moments:
            raise ToolError(_unknown_moment(ctx))
        moment, move = ctx.moments[moment_id]
        return {"moment_id": moment_id, "player": ctx.public_id(move.player_id), "kind": moment.kind,
                "fen_before": move.fen_before, "move_played": move.san, "best_move": move.best_san,
                "win_percent_before": move.win_before, "win_percent_after": move.win_after, "label": move.label}

    @server.tool(title="Analyse a position", annotations=read_only)
    async def analyse_position(fen: Fen) -> PositionAnalysis:
        """Engine analysis of any legal position: best move, the expected line (up to 5 moves by either side)
        and White's win chance (0-100). Best move is null when the game is already over."""
        board = _parse_fen(fen)
        ctx = await get_context()
        before_engine_call()
        normalised = board.fen()
        side = "white" if board.turn == chess.WHITE else "black"
        async with engine_lock:
            # Not asyncio.to_thread: if the request is cancelled, that would free the lock during the search.
            evaluation = await anyio.to_thread.run_sync(ctx.evaluator.evaluate, normalised)
        line = evaluation.pv or ((evaluation.best_uci,) if evaluation.best_uci else ())
        variation = [board.san_and_push(chess.Move.from_uci(uci)) for uci in line[:MAX_PV_MOVES]]
        return {"fen": normalised, "side_to_move": side, "best_move": variation[0] if variation else None,
                "variation": variation, "win_percent_white": round(evaluation.win_white, 1)}

    @server.resource("desperado://match", title="Match overview", mime_type="application/json")
    async def match() -> dict[str, Any]:
        """Players with score and rank, and the awards given."""
        return _overview(await get_context())

    @server.resource("desperado://match/report", title="Coach's report", mime_type="application/json")
    async def match_report() -> dict[str, Any]:
        """The whole report: scores, awards, stats, key moments and the coach's template comments."""
        return _report(await get_context())

    @server.prompt(title="Roast my game")
    def roast_my_game() -> str:
        """A playful roast of how you played."""
        return ROAST

    @server.prompt(title="Coach me")
    def coach_me() -> str:
        """Three concrete things to improve, each backed by a moment from your match."""
        return COACH

    @server.prompt(title="Explain a blunder")
    async def explain_blunder(moment_id: str) -> str:
        """Why a move was bad and what to play instead. moment_id comes from key_moments, e.g. P1-worst."""
        try:
            ctx = await get_context()
        except ResourceError as e:         # the SDK passes its message on from tools and resources, not prompts
            raise MCPError(code=INVALID_PARAMS, message=str(e)) from e
        if moment_id not in ctx.moments:   # this also keeps arbitrary text out of the prompt
            raise MCPError(code=INVALID_PARAMS, message=_unknown_moment(ctx))
        return EXPLAIN.format(moment_id=moment_id)

    return server


def _overview(ctx: MatchContext) -> Overview:
    return {
        "players": [{"player": pid, "score": s.score, "rank": s.rank, "bot": s.bot} for pid, s in ctx.stats.items()],
        "awards": [{"id": a.id, "title": a.title, "player": ctx.public_id(a.player_id), "value": a.value,
                    "reason": a.reason} for a in ctx.awards],
    }


def _stats(ctx: MatchContext, player: str) -> Stats:
    s = ctx.stats[player]
    return {"player": player, "accuracy": s.accuracy, "blunders": s.blunders, "mistakes": s.mistakes,
            "inaccuracies": s.inaccuracies, "captures": s.captures, "bounty_captures": s.bounty_captures,
            "checkmates": s.checkmates, "timeouts": s.timeouts, "median_think_ms": s.median_think_ms,
            "moves": s.moves}


def _report(ctx: MatchContext) -> dict[str, Any]:
    """The report with P-ids. The comments are written again from the templates rather than by taking the names out
    of the finished text: a name can be any text, so removing it afterwards can't be trusted."""
    commentary = build_commentary(ctx.match_id, [replace(s, name=pid) for pid, s in ctx.stats.items()], ctx.awards)
    return {
        **_overview(ctx),
        "stats": [_stats(ctx, pid) for pid in ctx.stats],
        "key_moments": [{"moment_id": key, "player": ctx.public_id(m.player_id), "kind": m.kind, "move_played": m.san,
                         "best_move": m.best_san, "win_percent_lost": m.win_drop}
                        for key, (m, _) in ctx.moments.items()],
        "commentary": {"headline": commentary.headline, "quips": [
            {"player": ctx.public_id(q.player_id), "text": q.text} for q in commentary.quips]},
        "moves_analysed": len(ctx.moves),
    }


def _unknown_moment(ctx: MatchContext) -> str:
    return f"Unknown moment. Valid ids: {', '.join(ctx.moments) or 'none, this match has no key moments'}"


def _parse_fen(fen: str) -> chess.Board:
    try:
        board = chess.Board(fen)
    except ValueError as e:
        raise ToolError(f"Invalid FEN: {e}") from e
    # These parse, but a missing king or an absurd counter can crash the engine.
    if not board.is_valid() or board.halfmove_clock > 1000 or board.fullmove_number > 10_000:
        raise ToolError("Invalid FEN: not a legal chess position")
    return board


def load_match(path: Path) -> MatchRecord:
    """Reads a match record, or a whole webhook payload (like the test fixture) with one under "match"."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return MatchRecord.model_validate(raw.get("match", raw))


def main() -> None:
    # Imported here because app.main builds the web app and needs COACH_SECRET; build_server needs neither.
    from app.main import get_settings
    from app.report import stockfish

    parser = argparse.ArgumentParser(description="Serve one match's analysis as MCP tools over stdio.")
    parser.add_argument("--match", type=Path, required=True, help="path to a match record (JSON)")
    match = load_match(parser.parse_args().match)

    settings = get_settings()
    with stockfish(settings.stockfish_path) as engine:
        ctx = build_context(match, StockfishEvaluator(engine, depth=settings.analysis_depth))
        build_server(ctx).run("stdio")


if __name__ == "__main__":
    main()
