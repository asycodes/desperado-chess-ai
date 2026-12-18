"""The MCP tools, called through an in-memory client so schemas and serialisation are tested too.
"""

import asyncio
import json
import time

import chess
import pytest
from mcp import Client

from app.analysis import Evaluation
from app.mcp_server import build_context, build_server, load_match
from app.models import WebhookPayload
from conftest import FIXTURES
from test_analysis import START, FakeEvaluator, fen_after


BEFORE_G4 = "rnbqkbnr/pppp1ppp/8/4p3/8/5P2/PPPPP1PP/RNBQKBNR w KQkq - 0 2"
AFTER_G4 = fen_after(BEFORE_G4, "g2g4")
AFTER_MATE = fen_after(AFTER_G4, "d8h4")
EVALS = {
    BEFORE_G4: Evaluation(45.0, "e2e4"),
    AFTER_G4: Evaluation(0.0, "d8h4"),
    AFTER_MATE: Evaluation(0.0, None),
    START: Evaluation(52.04, "e2e4", ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6")),
}


def make_server(payload: dict, evaluator=None):
    match = WebhookPayload.model_validate(payload).match
    return build_server(build_context(match, evaluator or FakeEvaluator(EVALS)))


@pytest.fixture
def call(sample_payload):
    """Calls one tool through a client session and returns its structured result."""
    server = make_server(sample_payload)

    async def _call(tool: str, **arguments) -> dict:
        async with Client(server) as client:
            result = await client.call_tool(tool, arguments)
        assert not result.is_error, result.content
        assert json.loads(result.content[0].text) == result.structured_content
        return result.structured_content
    return _call


@pytest.fixture
def call_error(sample_payload):
    """Calls one tool that should fail and returns the message the model sees."""
    server = make_server(sample_payload)

    async def _call(tool: str, **arguments) -> str:
        async with Client(server) as client:
            result = await client.call_tool(tool, arguments)
        assert result.is_error
        return result.content[0].text
    return _call


async def test_all_tools_are_listed_as_read_only(sample_payload):
    async with Client(make_server(sample_payload)) as client:
        tools = (await client.list_tools()).tools
    assert {t.name for t in tools} == {"get_overview", "player_stats", "key_moments", "explain_moment",
                                       "analyse_position"}
    assert all(t.annotations.read_only_hint and t.description for t in tools)


async def test_overview(call):
    overview = await call("get_overview")

    assert overview["players"] == [{"player": "P1", "score": 1, "rank": 2, "bot": False},
                                   {"player": "P2", "score": 16, "rank": 1, "bot": False}]
    awards = {a["id"]: a for a in overview["awards"]}
    assert awards["top_scorer"] == {"id": "top_scorer", "title": "Top Scorer", "player": "P2", "value": "16 pts",
                                    "reason": "Most points: 16."}
    assert awards["clock_victim"]["player"] == "P1"


async def test_no_tool_returns_real_names_or_desperado_ids(sample_payload):
    text = json.dumps(sample_payload).replace('"playerId": 1,', '"playerId": 7001,')
    text = text.replace('"playerId": 2,', '"playerId": 7002,')
    async with Client(make_server(json.loads(text))) as client:
        calls = [("get_overview", {}), ("player_stats", {"player": "Alice"}), ("explain_moment", {"moment_id": "Bob"}),
                 ("explain_moment", {"moment_id": "P1-worst"}), ("explain_moment", {"moment_id": "P2-mate-b1g1"}),
                 ("analyse_position", {"fen": START})]
        calls += [(tool, {"player": p}) for tool in ("player_stats", "key_moments") for p in ("P1", "P2")]
        output = "".join([(await client.call_tool(tool, args)).model_dump_json() for tool, args in calls])

    assert "P1-worst" in output
    for private in ("Alice", "Bob", "7001", "7002"):
        assert private not in output


async def test_players_are_numbered_by_seat_not_list_order(sample_payload):
    sample_payload["match"]["players"].reverse()
    async with Client(make_server(sample_payload)) as client:
        overview = (await client.call_tool("get_overview", {})).structured_content
    assert [(p["player"], p["score"]) for p in overview["players"]] == [("P1", 1), ("P2", 16)]


async def test_player_stats(call):
    assert await call("player_stats", player="P1") == {
        "player": "P1", "accuracy": None, "blunders": 1, "mistakes": 0, "inaccuracies": 0, "captures": 1,
        "bounty_captures": 0, "checkmates": 0, "timeouts": 1, "median_think_ms": None, "moves": 4}

    bob = await call("player_stats", player="P2")
    assert bob["moves"] == 5 and bob["checkmates"] == 1
    assert bob["accuracy"] is not None and bob["median_think_ms"] > 0


async def test_key_moments(call):
    assert await call("key_moments", player="P1") == {"player": "P1", "moments": [
        {"moment_id": "P1-worst", "kind": "worst_move", "board": 1, "game": 1, "move_number": 2,
         "move_played": "g4"}]}
    assert await call("key_moments", player="P2") == {"player": "P2", "moments": [
        {"moment_id": "P2-mate-b1g1", "kind": "checkmate", "board": 1, "game": 1, "move_number": 2,
         "move_played": "Qh4#"}]}


async def test_explain_worst_move(call):
    assert await call("explain_moment", moment_id="P1-worst") == {
        "moment_id": "P1-worst", "player": "P1", "kind": "worst_move", "fen_before": BEFORE_G4,
        "move_played": "g4", "best_move": "e4", "win_percent_before": 45.0, "win_percent_after": 0.0,
        "label": "blunder"}


async def test_explain_uses_the_movers_point_of_view(call):
    mate = await call("explain_moment", moment_id="P2-mate-b1g1")   # Black's move: White 0% is Black 100%
    assert mate["win_percent_before"] == mate["win_percent_after"] == 100.0
    assert mate["move_played"] == mate["best_move"] == "Qh4#"
    assert mate["label"] is None


async def test_analyse_position_gives_at_most_five_moves(call):
    assert await call("analyse_position", fen=START) == {
        "fen": START, "side_to_move": "white", "best_move": "e4", "variation": ["e4", "e5", "Nf3", "Nc6", "Bb5"],
        "win_percent_white": 52.0}


async def test_analyse_finished_position_has_no_best_move(call):
    result = await call("analyse_position", fen=AFTER_MATE)
    assert result["best_move"] is None and result["variation"] == []


@pytest.mark.parametrize("fen", ["", "not a fen", "8/8/8/8/8/8/8/8 w - - 0 1",
                                 START.replace("PPPPPPPP", "PPPPPPPPP")])
async def test_invalid_fen_returns_an_error(call_error, fen):
    assert "Invalid FEN" in await call_error("analyse_position", fen=fen)


async def test_unknown_ids_list_the_valid_ones(call_error):
    for tool in ("player_stats", "key_moments"):
        assert (await call_error(tool, player="P9")).endswith("Unknown player. Valid ids: P1, P2")
    assert (await call_error("explain_moment", moment_id="nope")).endswith(
        "Unknown moment. Valid ids: P1-worst, P2-mate-b1g1")


async def test_engine_calls_never_overlap(sample_payload):
    class SlowEvaluator(FakeEvaluator):
        delay = 0.0
        running = most_running = 0

        def evaluate(self, fen):
            self.running += 1
            self.most_running = max(self.most_running, self.running)
            time.sleep(self.delay)
            self.running -= 1
            return super().evaluate(fen)

    evaluator = SlowEvaluator(EVALS)
    server = make_server(sample_payload, evaluator)
    evaluator.delay = 0.05
    fens = [START, fen_after(START, "e2e4"), fen_after(START, "d2d4")]
    async with Client(server) as client:
        results = await asyncio.gather(*(client.call_tool("analyse_position", {"fen": f}) for f in fens))

    assert [r.structured_content["fen"] for r in results] == [chess.Board(f).fen() for f in fens]
    assert evaluator.most_running == 1


def test_load_match_accepts_a_bare_match_or_a_whole_payload(tmp_path, sample_payload):
    bare = tmp_path / "match.json"
    bare.write_text(json.dumps(sample_payload["match"]), encoding="utf-8")
    assert load_match(bare) == load_match(FIXTURES / "sample_match.json")
