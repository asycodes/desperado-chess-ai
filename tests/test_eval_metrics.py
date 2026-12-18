"""The evaluation's metric functions, and its variants with a scripted model. No LLM calls.
"""

import json
from pathlib import Path

import pytest

from app.agent import DraftCommentary, DraftQuip, LLMReply, ProviderError, ToolResult
from app.commentary import validate
from app.mcp_server import build_context
from app.models import WebhookPayload
from scripts.eval_commentary import (PacedClient, Run, distinct_ratio, evaluate_match, first_answer_counts, percentile,
                                     ratio, repeated_phrase_rate, summarise, table)
from test_agent import ScriptedLLM, calls
from test_analysis import FakeEvaluator


def test_first_answer_counts_tell_wrong_angles_from_rule_violations():
    results = [ToolResult("player_stats", {}, {"player": p, "timeouts": 0, "moves": 9}) for p in ("P1", "P2", "P3")]
    draft = DraftCommentary(headline="P1 wins by 9", quips=[
        DraftQuip(player="P1", angle="stat:timeouts", text="The clock hates you."),            # 0 timeouts
        DraftQuip(player="P2", angle="stat:moves", text="You made 9 moves, Bob. " + "x" * 99),  # one line, many rules
        DraftQuip(player="P7", angle="stat:moves", text="Who is 7?")])                          # no such player
    names = {"P1": "Alice", "P2": "Bob", "P3": "Cy"}

    counts = first_answer_counts(draft, validate(draft, results, names), names)

    assert counts == {"first_quips": 2, "wrong_angles": 1, "rule_violations": 2}   # P2 and the headline


def test_ratio_of_nothing_is_undefined():
    assert ratio(1, 4) == 0.25
    assert ratio(0, 0) is None


def test_distinct_ratio_ignores_players_numbers_moves_and_punctuation():
    same = ["P1 blundered 3 times with g4.", "P2 blundered 12 times with Qxf7+!"]
    assert distinct_ratio(same) == 0.5
    assert distinct_ratio([*same, "P1 slept.", "P2 woke up."]) == 0.75
    assert distinct_ratio([]) is None


def test_repeated_phrases_count_every_quip_that_shares_one():
    shared = ["You had a staring contest with the clock.", "Your king lost a STARING contest, with style."]
    assert repeated_phrase_rate([*shared, "You slept.", "A quiet day for your rooks."]) == 0.5
    assert repeated_phrase_rate(["You played on the board.", "You hid on the board."]) == 0     # three words
    assert repeated_phrase_rate(["Ouch.", "Ouch!", "Neat."]) == pytest.approx(2 / 3)            # shorter than a phrase
    assert repeated_phrase_rate(["again and again and again and again"]) == 0                   # only with itself
    assert repeated_phrase_rate([]) is None


@pytest.mark.parametrize("p, expected", [(50, 10), (95, 19), (100, 20), (1, 1)])
def test_percentile_is_nearest_rank(p, expected):
    assert percentile(list(range(20, 0, -1)), p) == expected


def test_percentile_of_one_value():
    assert percentile([3.5], 95) == 3.5


def run(**values) -> Run:
    return Run(**{"variant": "agent", "match_id": "m", "lines": 3, **values})


def test_summary_pools_quips_and_lines_over_all_matches():
    summary = summarise([
        run(first_quips=2, wrong_angles=0, rule_violations=1, first_fallbacks=1, 
            quips=(("P1", "One."), ("P2", "Two.")), seconds=1.0, tool_calls=4, tokens=1000),
        run(lines=5, first_quips=3, wrong_angles=2, rule_violations=1, first_fallbacks=3, fallbacks=2, 
            quips=(("P1", "One."),), seconds=3.0, tool_calls=2, tokens=500),
        run(lines=2, first_fallbacks=2, fallbacks=2, seconds=40.0, failed=True)], time_limit=20)

    assert summary == {"matches": 3, "failed": 1, "first_quips": 5, "wrong_angle_rate": 0.4, "first_lines": 7,
                       "rule_violation_rate": pytest.approx(2 / 7), "first_fallback_rate": 0.6,
                       "fallback_rate": 0.4, "distinct_ratio": pytest.approx(2 / 3),
                       "repeated_phrase_rate": pytest.approx(2 / 3), "median_seconds": 3.0,
                       "p95_seconds": 40.0, "over_time_limit": 1, "tool_calls": 6, "tokens": 1500}


def test_table_shows_a_dash_when_there_is_nothing_to_measure():
    text = table({"agent": summarise([run(failed=True, first_fallbacks=3, fallbacks=3)], 20)}, 20)
    assert "| Wrong angles, first answer | – of 0 |" in text
    assert "| Fallback rate, final | 100.0% |" in text


async def test_every_variant_is_measured_on_a_match(sample_payload):
    def answer(p1: str) -> LLMReply:
        return LLMReply(json.dumps({"headline": "P2 wins", "quips": [
            {"player": p, "angle": "stat:moves", "text": text} for p, text in (("P1", p1), ("P2", "Neat."))]}))

    ctx = build_context(WebhookPayload.model_validate(sample_payload).match, FakeEvaluator({}))
    lookups = calls(("player_stats", {"player": "P1"}), ("player_stats", {"player": "P2"}))
    llm = ScriptedLLM(LLMReply("not json"), answer("Hm."),        # facts up front: unusable, then fixed
                      lookups, answer("9 moves"), answer("Hm."))   # agent: one bad line, then fixed

    templates, facts, agent = await evaluate_match(Path("m.json"), ctx, PacedClient(llm, None, None), 8)

    assert (templates.variant, templates.first_quips, templates.first_fallbacks, templates.fallbacks) == (
        "templates", 2, 0, 0)
    assert (facts.variant, facts.first_quips, facts.first_fallbacks, facts.fallbacks, facts.failed) == (
        "facts", 0, 3, 0, False)
    assert (agent.variant, agent.rule_violations, agent.first_fallbacks, agent.fallbacks, agent.tool_calls) == (
        "agent", 1, 1, 0, 2)
    assert llm.script == []


async def test_a_rate_limit_the_evaluation_waited_for_is_not_waited_for_again(monkeypatch):
    monkeypatch.setattr("scripts.eval_commentary.WAIT_AFTER_429", 0)
    llm = PacedClient(ScriptedLLM(*[ProviderError("rate limited", 429, 60) for _ in range(3)]), None, None)
    with pytest.raises(ProviderError) as e:
        await llm.complete([], [])
    assert e.value.retry_after is None and llm.stop_reason
