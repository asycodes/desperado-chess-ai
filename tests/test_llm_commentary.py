"""LLM commentary in the report: the validator, the retry, and the fallback to templates. The model is scripted.
"""

import asyncio
import json
import logging

import chess.engine
import httpx
import pytest

from app.agent import DraftCommentary, LLMReply, ProviderError, ToolResult
from app.commentary import validate
from app.desperado import DesperadoClient
from app.jobs import JobStatus, JobStore, Worker
from app.main import Settings
from app.models import WebhookPayload
from app.report import build_llm_report, build_report_with, make_llm_report_builder
from test_agent import ScriptedLLM
from test_analysis import FakeEvaluator
from test_mcp_server import EVALS


NAMES = {"P1": "Alice", "P2": "Bob"}
RESULTS = [
    ToolResult("player_stats", {"player": "P1"}, {"player": "P1", "accuracy": 81.7, "blunders": 3,
                                                  "timeouts": 0, "median_think_ms": None, "moves": 25}),
    ToolResult("get_overview", {}, {"players": [{"player": "P2", "score": 16, "bot": True}], "awards": [
        {"id": "sharpest", "player": "P2", "value": "91.5% accuracy", "reason": "Highest accuracy: 91.5%."}]}),
    ToolResult("key_moments", {"player": "P2"}, {"player": "P2", "moments": [
        {"moment_id": "P2-mate-b1g1", "kind": "checkmate", "move_played": "Qh4#"}]}),
    ToolResult("player_stats", {"player": "P9"}, {"error": "Unknown player"}),
]


def problems_for(quip: str = "Fine.", headline: str = "Fine.", players=NAMES, p1="stat:blunders",
                 p2="award:sharpest") -> list[str]:
    answer = DraftCommentary.model_validate({"headline": headline, "quips": [
        {"player": "P1", "angle": p1, "text": quip}, {"player": "P2", "angle": p2, "text": "Fine."}]})
    return [str(p) for p in validate(answer, RESULTS, players)]


# ---------- validator ----------

@pytest.mark.parametrize("text", [
    "Your queen called. She wants a safer job.", "That one hurt, and you know it.", "You weighed often, then tended bar.",
    "Your king went for a walk and you let him."])
def test_jokes_pass(text):
    assert problems_for(text, headline=text) == []


@pytest.mark.parametrize("text, number", [
    ("You made 3 blunders", "3"),                    # true, but the card already shows it
    ("97% accuracy", "97"), ("1,600 points", "1600"), ("Three blunders, you hero", "Three"),
    ("You lost a dozen pawns", "dozen"), ("fourteen regrets", "fourteen")])
def test_numbers_are_caught(text, number):
    assert problems_for(text) == [f"Quip for P1: leave out the number {number}"]
    assert problems_for(headline=text) == [f"Headline: leave out the number {number}"]


@pytest.mark.parametrize("text, move", [("You played Qh4#", "Qh4#"), ("exd5, really?", "exd5"), ("castled O-O", "O-O"),
                                        ("knight to f3", "f3"), ("g2g4", "g2g4")])
def test_chess_moves_are_caught(text, move):
    assert problems_for(text) == [f"Quip for P1: leave out the chess move {move}"]
    assert problems_for(headline=text) == [f"Headline: leave out the chess move {move}"]


def test_player_ids_are_only_allowed_in_the_headline():
    assert problems_for("P2 sends thanks") == ['Quip for P1: leave out P-ids and talk to the player as "you"']
    assert problems_for(headline="P2 takes it from P1") == []
    assert problems_for(headline="P3 wins") == ["Headline: there is no player P3"]


@pytest.mark.parametrize("p1, p2", [("stat:blunders", "award:sharpest"), ("stat:moves", "stat:checkmate")])
def test_angles_from_tool_results_pass(p1, p2):
    assert problems_for(p1=p1, p2=p2) == []


@pytest.mark.parametrize("angle", [
    "award:sharpest",          # belongs to P2
    "award:clock_victim",      # nobody got it: P1 has 0 timeouts
    "stat:timeouts",           # 0
    "stat:median_think_ms",    # null
    "stat:checkmate", "stat:player", "stat:error", "blunders", ""])
def test_angles_that_are_not_true_for_the_player_are_caught(angle):
    assert problems_for(p1=angle) == ["Quip for P1: the angle must be one of: stat:accuracy, stat:blunders, stat:moves"]


def test_player_nobody_looked_up_has_no_angle():
    answer = DraftCommentary.model_validate({"headline": "Fine.", "quips": [{"player": "P1", "text": "Fine."}]})
    (problem,) = validate(answer, [], {"P1": "Alice"})
    assert "call player_stats for them" in str(problem)


def test_length_limits():
    assert problems_for("x" * 100, "x" * 120) == []
    assert problems_for("x" * 101, "x" * 121) == ["Headline: 121 characters long, the maximum is 120",
                                                  "Quip for P1: 101 characters long, the maximum is 100"]
    assert problems_for(" ") == ["Quip for P1: the text is empty"]


def test_real_name_is_caught_but_not_repeated_in_the_message():
    (problem,) = problems_for("Nice try, Alice!")
    assert "leave out player names" in problem and "Alice" not in problem
    assert problems_for("Malice aforethought") == []                                         # whole words only
    assert problems_for(headline="P1 falls", players={"P1": "P2", "P2": "Bob"}) == []        # a nickname like a P-id


def test_every_player_needs_exactly_one_quip():
    answer = DraftCommentary.model_validate({"headline": "Fine.", "quips": [
        {"player": p, "angle": "stat:moves", "text": "Fine."} for p in ("P1", "P1", "P9")]})
    assert [str(p) for p in validate(answer, RESULTS, NAMES)] == [
        "Quip for P1: expected exactly one quip, got 2", "Quip for P2: expected exactly one quip, got 0",
        "Quip for P9: there is no such player"]


# ---------- the report ----------

def answer(p1: str = "Your king filed a complaint.", p2: str = "You came, you saw, you mated.",
           headline: str = "P2 beats P1", p1_angle: str = "stat:blunders",
           p2_angle: str = "stat:checkmates") -> LLMReply:
    return LLMReply(json.dumps({"headline": headline, "quips": [
        {"player": "P1", "angle": p1_angle, "text": p1},
        {"player": "P2", "angle": p2_angle, "text": p2}]}))


def llm_settings(**values) -> Settings:
    return Settings(_env_file=None, coach_secret="test-secret", llm_provider="ollama", llm_model="test-model", **values)


@pytest.fixture
def match(sample_payload):
    return WebhookPayload.model_validate(sample_payload).match


@pytest.fixture
def template_report(match) -> dict:
    return build_report_with(match, FakeEvaluator(EVALS))


async def llm_report(match, *script, **values) -> tuple[dict, ScriptedLLM]:
    llm = ScriptedLLM(*script)
    return await build_llm_report(match, FakeEvaluator(EVALS), llm, llm_settings(**values)), llm


def meta(report: dict) -> dict:
    """The commentary meta without its timing, which differs per run."""
    return {k: v for k, v in report["meta"]["commentary"].items() if k != "llmMs"}


async def test_valid_answer_is_used_with_real_names(match):
    report, _ = await llm_report(match, answer())

    assert report["commentary"] == {"headline": "Bob beats Alice", "quips": [
        {"playerId": 1, "text": "Your king filed a complaint.", "facts": ["stat:blunders"], "source": "llm"},
        {"playerId": 2, "text": "You came, you saw, you mated.", "facts": ["stat:checkmates"], "source": "llm"}]}
    assert meta(report) == {"provider": "ollama", "model": "test-model", "toolCalls": 5, "retried": False,
                            "fallbacks": 0}


async def test_llm_report_has_every_field_of_the_template_report(match, template_report):
    report, _ = await llm_report(match, answer())

    assert report.keys() == template_report.keys()
    for key in ("version", "matchId", "standings", "players", "awards"):
        assert report[key] == template_report[key]
    assert report["commentary"].keys() == template_report["commentary"].keys()
    for mine, template in zip(report["commentary"]["quips"], template_report["commentary"]["quips"], strict=True):
        assert mine.keys() == template.keys() and mine["playerId"] == template["playerId"]
    assert report["meta"].keys() == template_report["meta"].keys()
    assert report["meta"]["commentary"].keys() == template_report["meta"]["commentary"].keys()
    json.dumps(report)


def test_template_report_says_no_llm_was_used(template_report):
    assert template_report["meta"]["commentary"] == {"provider": "none", "model": None, "toolCalls": 0, "llmMs": 0,
                                                     "retried": False, "fallbacks": 0}


async def test_problems_are_sent_back_once_and_the_fixed_answer_is_used(match):
    report, llm = await llm_report(match, answer(p1="You had 97% accuracy, says Alice"), answer())

    assert [q["source"] for q in report["commentary"]["quips"]] == ["llm", "llm"]
    assert meta(report)["retried"] is True and meta(report)["fallbacks"] == 0
    follow_up = llm.requests[-1][0][-1]
    assert follow_up["role"] == "user" and "leave out the number 97" in follow_up["content"]
    assert "Alice" not in follow_up["content"]


async def test_quip_with_a_false_angle_is_retried_then_replaced(match, template_report):
    """P2 never lost a turn to the clock."""
    wrong = answer(p2="The clock ate your homework.", p2_angle="award:clock_victim")
    report, llm = await llm_report(match, wrong, wrong)

    alice, bob = report["commentary"]["quips"]
    assert alice["source"] == "llm" and bob == template_report["commentary"]["quips"][1]
    assert "the angle must be one of: " in llm.requests[-1][0][-1]["content"]
    assert meta(report)["retried"] is True and meta(report)["fallbacks"] == 1


async def test_lines_that_still_fail_after_the_retry_become_templates(match, template_report):
    bad = answer(p1="You had 97% accuracy", headline="P5 wins")
    report, llm = await llm_report(match, bad, bad)

    alice, bob = report["commentary"]["quips"]
    assert alice == template_report["commentary"]["quips"][0]
    assert bob["source"] == "llm"
    assert report["commentary"]["headline"] == template_report["commentary"]["headline"]
    assert meta(report)["retried"] is True and meta(report)["fallbacks"] == 2
    assert len(llm.requests) == 2   # one retry, not more


@pytest.mark.parametrize("script, retried", [([ProviderError("rate limited", 429)], False),
                                             ([LLMReply("sorry"), LLMReply("no")], True)])
async def test_failed_llm_gives_all_templates_and_a_warning_without_stack_trace(match, template_report, caplog,
                                                                                script, retried):
    report, _ = await llm_report(match, *script)

    assert report["commentary"] == template_report["commentary"]
    assert meta(report) == {"provider": "ollama", "model": "test-model", "toolCalls": 5, "retried": retried,
                            "fallbacks": 3}
    (record,) = [r for r in caplog.records if r.name == "app.report"]
    assert record.levelno == logging.WARNING and not record.exc_info


async def test_good_lines_survive_a_rate_limited_retry(match, template_report):
    report, _ = await llm_report(match, answer(p1="You had 97% accuracy"), ProviderError("rate limited", 429))

    alice, bob = report["commentary"]["quips"]
    assert alice == template_report["commentary"]["quips"][0] and bob["source"] == "llm"
    assert meta(report)["retried"] is True and meta(report)["fallbacks"] == 1


async def test_timeout_gives_all_templates(match, template_report, caplog):
    class SlowLLM:
        async def complete(self, messages, tools):
            await asyncio.sleep(30)

    report = await build_llm_report(match, FakeEvaluator(EVALS), SlowLLM(), llm_settings(llm_timeout_seconds=0.1))

    assert report["commentary"] == template_report["commentary"]
    assert "AgentTimeout" in caplog.text and "Traceback" not in caplog.text


async def test_unexpected_error_still_gives_a_report_but_logs_the_stack_trace(match, template_report, caplog):
    report, _ = await llm_report(match, RuntimeError("bug"))
    assert report["commentary"] == template_report["commentary"]
    assert "Traceback" in caplog.text


async def test_worker_saves_the_llm_report_even_if_the_engine_closes_badly(sample_payload, monkeypatch):
    class FakeEngine:
        closed = False

        def analyse(self, board, limit):
            assert not self.closed
            return {"score": chess.engine.PovScore(chess.engine.Cp(0), chess.WHITE),
                    "pv": [next(iter(board.legal_moves))]}

        def quit(self):
            self.closed = True
            raise chess.engine.EngineTerminatedError("already gone")   # must not cost us the report

    engine = FakeEngine()
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda path: engine)
    llm = ScriptedLLM(answer("Hm.", "Ha.", p1_angle="stat:moves"))
    store = JobStore(":memory:")
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(204)))
    worker = Worker(store, DesperadoClient("http://desperado.test", "s", http),
                    make_llm_report_builder(llm_settings(), llm))
    store.enqueue("m", "HSGG", "m", sample_payload)

    await worker.run_once()

    assert store.get("m").status == JobStatus.DONE and engine.closed
    assert store.get_report("m")["commentary"]["quips"][0]["text"] == "Hm."
