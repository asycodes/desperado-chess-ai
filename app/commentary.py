"""Comments for the results screen: the template lines, and the checks that LLM-written lines must pass.
"""

import hashlib
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from app.analysis import Award, PlayerStats

if TYPE_CHECKING:
    from app.agent import DraftCommentary, ToolResult


@dataclass(frozen=True)
class Quip:
    player_id: int
    text: str
    facts: tuple[str, ...]   # the angle the joke relies on, e.g. ("award:robbed",)
    source: str = "template"


@dataclass(frozen=True)
class Commentary:
    headline: str
    quips: tuple[Quip, ...]


# Jokes, not stat summaries: the results card already shows every number. Each wording must be true for every player
# in its situation, and follows the same rules as the LLM's quips (see validate). Situations that don't depend on an
# award have a wording for each of the 4 possible players, so nobody in a match gets the same line.
LINES: dict[str, list[str]] = {
    "robbed": [
        "You played the cleanest chess and still lost. Robbed in broad daylight.",
        "The engine loved your chess. The scoreboard never got the memo.",
        "Best chess in the room, wrong scoreboard. Somewhere a coach is crying.",
    ],
    "dominant": [
        "You took the points and played the cleanest chess. Leave some for the others.",
        "Most points, best chess. You weren't playing the same game as everyone else.",
    ],
    "messy_winner": [
        "You won. Let's not ask the engine how.",
        "The points loved you. The engine had notes.",
    ],
    "winner_unrated": [
        "You barely moved and still won. Efficient.",
        "You showed up, took the win and left the thinking to everyone else.",
    ],
    "blunder_machine": [
        "You brought the chaos. The engine brought tissues.",
        "You blundered like it scored points.",
    ],
    "checkmate_artist": [
        "You smelled mate and took it. No mercy.",
        "Somewhere a king still flinches when you reach for a piece.",
    ],
    "bounty_hunter": [
        "The leader had a price on their head. You collected.",
        "You robbed the leader and got paid extra for it.",
    ],
    "clock_victim": [
        "You had a staring contest with the clock. The clock won.",
        "You thought so deeply that your turn left without you.",
    ],
    "speed_demon": [
        "You moved like the board was on fire.",
        "You played so fast your pieces got whiplash.",
    ],
    "worst_move": [
        "The engine saw your worst move and needed a minute.",
        "One of your moves has asked to remain anonymous.",
        "Your pieces held a meeting about one of your moves. You weren't invited.",
        "You found the wrong move with great confidence.",
    ],
    "clean": [
        "The engine went looking for your blunders and came home bored.",
        "You never blundered. Suspiciously tidy.",
        "You kept it so clean the engine took the day off.",
        "Not a single blunder. The engine checked your games again, just to be sure.",
    ],
    "steady": [
        "You kept the boards ticking over. A metronome would be proud.",
        "No drama, no awards, no headlines. Your chess has a desk job.",
        "You played chess the way other people do their taxes.",
        "Your game was like elevator music: nobody complained.",
    ],
    "unrated": [
        "You made so few moves the engine filed a missing person report.",
        "Were you even here? Your pieces are asking.",
        "You made a cameo. Blink and it was over.",
        "Your pieces barely got to stretch their legs.",
    ],
}

HEADLINES: dict[str, list[str]] = {
    "robbed": ["Points went to {winner}. The chess went to {robbed}.",
               "{winner} won it, but {robbed} played it best."],
    "dominant": ["{winner} wins it, and deserved it.",
                 "{winner} runs the table. No notes."],
    "winner": ["{winner} takes it.",
               "The win goes to {winner}. The excuses go to everyone else."],
    "tie": ["A tie at the top: {tied}.",
            "Nobody blinked: {tied} share first."],
    "no_points": ["Nobody scored. A match of pure defence."],
}


def build_commentary(match_id: str, stats: list[PlayerStats], awards: list[Award]) -> Commentary:
    by_player: dict[int, dict[str, Award]] = {}
    for award in awards:
        by_player.setdefault(award.player_id, {})[award.id] = award

    quips: list[Quip] = []
    for s in stats:
        quips.append(_player_line(match_id, s, by_player.get(s.player_id, {}), used={q.text for q in quips}))
    return Commentary(headline=_headline(match_id, stats, awards), quips=tuple(quips))


def _player_line(match_id: str, s: PlayerStats, mine: dict[str, Award], used: set[str]) -> Quip:
    """used holds the lines other players in this match already have."""
    situation, angle = _situation(s, mine)
    unused = [line for line in LINES[situation] if line not in used]
    return Quip(player_id=s.player_id, text=_choose(unused, match_id, s.player_id), facts=(angle,))


def _situation(s: PlayerStats, mine: dict[str, Award]) -> tuple[str, str]:
    """The first rule that applies decides the line, so every player gets exactly one.
    Returns the situation and the angle it relies on."""
    if "robbed" in mine:
        return "robbed", "award:robbed"
    if "top_scorer" in mine:
        if "sharpest" in mine:
            return "dominant", "award:top_scorer"
        return ("messy_winner" if s.accuracy is not None else "winner_unrated"), "award:top_scorer"
    for award_id in ("blunder_machine", "checkmate_artist", "bounty_hunter", "clock_victim", "speed_demon"):
        if award_id in mine:
            return award_id, f"award:{award_id}"
    if s.worst_move is not None:
        return "worst_move", "stat:worst_move"
    if s.accuracy is None:
        return "unrated", "stat:moves"
    return ("clean" if s.blunders == 0 else "steady"), "stat:accuracy"


def _headline(match_id: str, stats: list[PlayerStats], awards: list[Award]) -> str:
    ids = {a.id: a for a in awards}
    names = {s.player_id: s.name for s in stats}
    top_score = max((s.score for s in stats), default=0)
    leaders = [s for s in stats if s.score == top_score]

    if top_score == 0:
        key, values = "no_points", {}
    elif len(leaders) > 1:
        key, values = "tie", {"tied": _join([s.name for s in leaders])}
    elif "robbed" in ids:
        key, values = "robbed", {"winner": leaders[0].name, "robbed": names[ids["robbed"].player_id]}
    elif "sharpest" in ids and ids["sharpest"].player_id == leaders[0].player_id:
        key, values = "dominant", {"winner": leaders[0].name}
    else:
        key, values = "winner", {"winner": leaders[0].name}
    return _choose(HEADLINES[key], match_id, 0).format(**values)


def _choose(options: list[str], match_id: str, player_id: int) -> str:
    digest = hashlib.sha256(f"{match_id}:{player_id}".encode()).digest()
    return options[digest[0] % len(options)]


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


# ---------- checking LLM commentary ----------

MAX_QUIP_LENGTH = 100
MAX_HEADLINE_LENGTH = 120

PLAYER_ID = re.compile(r"\bP\d+\b")
NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
# "one" is left out: it is usually a pronoun ("that one hurt").
NUMBER_WORD = re.compile(r"\b(?:zero|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|(?:thir|four|fif|six|seven"
                         r"|eigh|nine)teen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|dozen)s?\b",
                         re.IGNORECASE)
# SAN, plus UCI (g2g4), so that isn't read as two numbers.
MOVE = re.compile(r"(?<![A-Za-z0-9])(?:O-O(?:-O)?|[a-h][1-8][a-h][1-8][qrbn]?|[KQRBN][a-h]?[1-8]?x?[a-h][1-8]"
                  r"|(?:[a-h]x)?[a-h][1-8](?:=[QRBN])?)(?![A-Za-z0-9])[+#]?")


@dataclass(frozen=True)
class Problem:
    """One thing wrong with an LLM answer. Shown to the model on a retry, so it must never contain a real name."""
    player: str | None          # whose quip it is about; None for the headline
    message: str
    kind: Literal["text", "angle", "player"] = "text"   # player: a missing, extra or unknown one

    def __str__(self) -> str:
        return f"{f'Quip for {self.player}' if self.player else 'Headline'}: {self.message}"


def validate(answer: "DraftCommentary", tool_results: "list[ToolResult]", players: dict[str, str]) -> list[Problem]:
    """Everything wrong with an LLM answer. players maps P-ids to real names."""

    def check(player: str | None, text: str, max_length: int) -> Iterator[Problem]:
        if not text.strip():
            yield Problem(player, "the text is empty")
        if len(text) > max_length:
            yield Problem(player, f"{len(text)} characters long, the maximum is {max_length}")
        if any(_contains_name(text, name) for name in players.values() if not PLAYER_ID.fullmatch(name)):
            yield Problem(player, "leave out player names")
        numbers, moves = _claims(text)
        for number in dict.fromkeys([*numbers, *NUMBER_WORD.findall(text)]):
            yield Problem(player, f"leave out the number {number}")
        for move in moves:
            yield Problem(player, f"leave out the chess move {move}")

    problems = list(check(None, answer.headline, MAX_HEADLINE_LENGTH))
    problems += [Problem(None, f"there is no player {pid}")
                 for pid in dict.fromkeys(PLAYER_ID.findall(answer.headline)) if pid not in players]
    written = [q.player for q in answer.quips]
    for pid in dict.fromkeys([*players, *written]):
        if pid not in players:
            problems.append(Problem(pid, "there is no such player", "player"))
        elif written.count(pid) != 1:
            problems.append(Problem(pid, f"expected exactly one quip, got {written.count(pid)}", "player"))
    for quip in answer.quips:
        problems.extend(check(quip.player, quip.text, MAX_QUIP_LENGTH))
        if PLAYER_ID.search(quip.text):
            problems.append(Problem(quip.player, 'leave out P-ids and talk to the player as "you"'))
        allowed = angles(quip.player, tool_results)
        if quip.player in players and quip.angle not in allowed:
            problems.append(Problem(quip.player, f"the angle must be one of: {', '.join(allowed)}" if allowed else
                                    "no tool result has a usable angle for this player, so call player_stats for them",
                                    "angle"))
    return problems


def angles(pid: str, tool_results: "list[ToolResult]") -> dict[str, object]:
    """The angles that are true for a player, with what they are based on: their awards, their stats that aren't null
    or 0, and their key moments."""
    found: dict[str, object] = {}
    for r in tool_results:
        if "error" in r.result:
            continue
        if r.tool == "get_overview":
            found |= {f"award:{a['id']}": a["reason"] for a in r.result["awards"] if a["player"] == pid}
        elif r.tool == "player_stats" and r.result["player"] == pid:
            found |= {f"stat:{name}": value for name, value in r.result.items() if name != "player" and value}
        elif r.tool == "key_moments" and r.result["player"] == pid:
            found |= {f"stat:{m['kind']}": True for m in r.result["moments"]}
    return found


def merge_commentary(answer: "DraftCommentary", problems: list[Problem], stats: dict[str, PlayerStats],
                     templates: Commentary) -> tuple[Commentary, int]:
    """The LLM's lines, with real names in the headline, and templates where a line has a problem. stats is keyed by
    P-id. Also returns how many lines (quips and headline) fell back to a template."""
    failed = {p.player for p in problems}
    names = {pid: s.name for pid, s in stats.items()}
    pid_of = {s.player_id: pid for pid, s in stats.items()}
    written = {q.player: q for q in answer.quips}

    quips = []
    for template in templates.quips:
        pid = pid_of[template.player_id]
        if pid in failed:
            quips.append(template)
        else:
            quips.append(Quip(template.player_id, written[pid].text, (written[pid].angle,), source="llm"))
    headline = templates.headline if None in failed else _with_names(answer.headline, names)
    fallbacks = sum(q.source == "template" for q in quips) + (None in failed)
    return Commentary(headline, tuple(quips)), fallbacks


def _claims(text: str) -> tuple[list[str], list[str]]:
    """The numbers and chess moves a text mentions. Digits inside P-ids and moves aren't numbers."""
    text = PLAYER_ID.sub(" ", text)
    moves = MOVE.findall(text)
    numbers = [n.replace(",", "") for n in NUMBER.findall(MOVE.sub(" ", text))]
    return list(dict.fromkeys(numbers)), list(dict.fromkeys(moves))


def _contains_name(text: str, name: str) -> bool:
    return bool(name.strip()) and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text) is not None


def _with_names(text: str, names: dict[str, str]) -> str:
    # One pass, so a nickname that looks like a P-id is never replaced again.
    return PLAYER_ID.sub(lambda m: names[m.group()], text)
