"""Template commentary: the right joke for each situation, and the same rules as for the LLM's jokes.
"""

import random

import pytest

from app.agent import DraftCommentary, DraftQuip, ToolResult
from app.analysis import Moment, PlayerStats, awards
from app.commentary import HEADLINES, LINES, build_commentary, validate


def stats(player_id: int, *, name: str | None = None, score: int = 0, rank: int = 1, moves: int = 10,
          accuracy: float | None = 80.0, blunders: int = 0, bounty: int = 0, checkmates: int = 0,
          timeouts: int = 0, think: int | None = 5000, worst: Moment | None = None) -> PlayerStats:
    return PlayerStats(player_id=player_id, name=name or f"P{player_id}", bot=False, score=score, rank=rank,
                       moves=moves, accuracy=accuracy, blunders=blunders, mistakes=0, inaccuracies=0, captures=0,
                       bounty_captures=bounty, checkmates=checkmates, timeouts=timeouts,
                       median_think_ms=think, worst_move=worst)


def worst_move(player_id: int, san: str = "g4", best: str | None = "e4", number: int = 2) -> Moment:
    return Moment(id=f"m{player_id}", kind="worst_move", player_id=player_id, board_id=1, game_number=1,
                  move_number=number, san=san, best_san=best, win_drop=40.0)


def commentary_for(players: list[PlayerStats], match_id: str = "match-1"):
    return build_commentary(match_id, players, awards(players))


def quip(result, player_id: int):
    return next(q for q in result.quips if q.player_id == player_id)


# ---------- the right line for the situation ----------

def test_robbed_player_gets_the_robbed_line():
    players = [stats(1, name="Bob", score=30, rank=1, accuracy=60.0),
               stats(2, name="Alice", score=4, rank=2, accuracy=91.5)]
    result = commentary_for(players)

    alice = quip(result, 2)
    assert alice.text in LINES["robbed"] and alice.facts == ("award:robbed",)
    assert result.headline in {h.format(winner="Bob", robbed="Alice") for h in HEADLINES["robbed"]}


def test_winner_who_was_also_most_accurate_gets_the_dominant_line():
    players = [stats(1, name="Bob", score=30, rank=1, accuracy=92.0), stats(2, score=4, rank=2, accuracy=70.0)]
    bob = quip(commentary_for(players), 1)
    assert bob.text in LINES["dominant"] and bob.facts == ("award:top_scorer",)


def test_blunder_machine_gets_the_blunder_line():
    players = [stats(1, score=30, rank=1, accuracy=90.0), stats(2, score=4, rank=2, blunders=3, accuracy=50.0)]
    line = quip(commentary_for(players), 2)
    assert line.text in LINES["blunder_machine"] and line.facts == ("award:blunder_machine",)


def test_player_without_an_award_gets_their_worst_move():
    players = [stats(1, score=30, rank=1, accuracy=90.0, blunders=0, think=4000),
               stats(2, name="Cara", score=4, rank=2, accuracy=70.0, think=6000, worst=worst_move(2))]
    line = quip(commentary_for(players), 2)
    assert line.text in LINES["worst_move"] and line.facts == ("stat:worst_move",)


def test_rated_player_with_nothing_notable_gets_a_steady_line_not_the_unrated_one():
    players = [stats(1, score=30, rank=1, think=3000, blunders=2),
               stats(2, name="Eve", score=4, rank=2, moves=40, blunders=1, accuracy=75.0, think=6000)]
    line = quip(commentary_for(players), 2)
    assert line.text in LINES["steady"]


def test_player_with_too_few_moves_gets_the_unrated_line():
    players = [stats(1, score=30, rank=1), stats(2, name="Dan", score=0, rank=2, moves=1, accuracy=None, think=None)]
    line = quip(commentary_for(players), 2)
    assert line.text in LINES["unrated"]


def test_tie_at_the_top_headline_names_everyone():
    players = [stats(1, name="Ann", score=12, rank=1), stats(2, name="Ben", score=12, rank=1),
               stats(3, name="Cy", score=3, rank=3)]
    assert "Ann and Ben" in commentary_for(players).headline


def test_no_points_headline():
    players = [stats(1, score=0), stats(2, score=0)]
    assert commentary_for(players).headline == HEADLINES["no_points"][0]


# ---------- stability and variety ----------

def test_same_match_always_gives_the_same_text():
    players = [stats(1, score=30, rank=1), stats(2, score=4, rank=2, blunders=2)]
    assert commentary_for(players, "m-42") == commentary_for(players, "m-42")


def test_different_matches_get_different_wordings():
    players = [stats(1, score=30, rank=1), stats(2, score=4, rank=2, blunders=2)]
    texts = {quip(commentary_for(players, f"m-{i}"), 2).text for i in range(20)}
    assert len(texts) > 1


@pytest.mark.parametrize("situation, values", [
    ("worst_move", {"worst": True}), ("clean", {}), ("unrated", {"accuracy": None, "think": None, "moves": 1})])
def test_players_in_the_same_situation_get_different_lines(situation, values):
    if values.pop("worst", False):
        values["worst"] = worst_move(1)
    players = [stats(i, **values) for i in range(1, 5)]
    for match in range(30):
        texts = [q.text for q in build_commentary(f"m-{match}", players, []).quips]
        assert len(set(texts)) == 4 and set(texts) == set(LINES[situation])


# ---------- the same rules as the LLM ----------

def tool_results(players: list[PlayerStats]) -> list[ToolResult]:
    """What the MCP tools would return about these players, as far as angles need it."""
    results = [ToolResult("get_overview", {}, {"awards": [
        {"id": a.id, "player": f"P{a.player_id}", "reason": a.reason} for a in awards(players)]})]
    for p in players:
        pid = f"P{p.player_id}"
        results.append(ToolResult("player_stats", {}, {"player": pid, "accuracy": p.accuracy, "moves": p.moves}))
        results.append(ToolResult("key_moments", {}, {"player": pid, "moments": [
            {"kind": "worst_move"}] if p.worst_move else []}))
    return results


def test_random_situations_always_pass_the_validator():
    rng = random.Random(1234)
    for case in range(500):
        n = rng.randint(2, 4)
        scores = [rng.choice([0, 0, 1, 3, 5, 9, 15, 16, 30]) for _ in range(n)]
        ordered = sorted(scores, reverse=True)
        players = []
        for i in range(n):
            rated = rng.random() > 0.2
            players.append(stats(
                i + 1, score=scores[i], rank=ordered.index(scores[i]) + 1,
                moves=rng.randint(5, 60) if rated else rng.randint(1, 4),
                accuracy=round(rng.uniform(30, 100), 1) if rated else None, blunders=rng.randint(0, 6),
                bounty=rng.randint(0, 3), checkmates=rng.randint(0, 2), timeouts=rng.randint(0, 3),
                think=rng.randint(800, 20000) if rated else None,
                worst=worst_move(i + 1) if rng.random() > 0.3 else None))

        result = commentary_for(players, f"case-{case}")
        answer = DraftCommentary(headline=result.headline, quips=[
            DraftQuip(player=f"P{q.player_id}", angle=q.facts[0], text=q.text) for q in result.quips])
        assert validate(answer, tool_results(players), {f"P{p.player_id}": f"P{p.player_id}" for p in players}) == []


@pytest.mark.parametrize("text", [text for options in LINES.values() for text in options])
def test_every_wording_follows_the_rules(text):
    """Including the rare ones that random situations might miss."""
    answer = DraftCommentary(headline="Fine.", quips=[DraftQuip(player="P1", angle="stat:moves", text=text)])
    assert validate(answer, [ToolResult("player_stats", {}, {"player": "P1", "moves": 9})], {"P1": "Alice"}) == []


def test_every_headline_fits_with_the_longest_names():
    longest = "N" * 16   # nickname limit
    for options in HEADLINES.values():
        for template in options:
            tied = f"{longest}, {longest}, {longest} and {longest}"
            assert len(template.format(winner=longest, robbed=longest, tied=tied)) <= 120, template
