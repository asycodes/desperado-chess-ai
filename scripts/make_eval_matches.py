"""Generates eval/matches/*.json: 40 varied, legal match records for scripts/eval_commentary.py.

Every match has its own seed, so running this again gives the same files. Player counts and lengths rotate, so the
first N matches are already a varied sample (for --limit).
"""

import heapq
import json
import random
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import chess

MATCHES = 40
OUT = Path(__file__).resolve().parent.parent / "eval" / "matches"
PIECE_NAMES = {chess.PAWN: "PAWN", chess.KNIGHT: "KNIGHT", chess.BISHOP: "BISHOP",
               chess.ROOK: "ROOK", chess.QUEEN: "QUEEN"}
VALUES = {"PAWN": 1, "KNIGHT": 3, "BISHOP": 3, "ROOK": 5, "QUEEN": 9}
CHECKMATE_POINTS = 15
MOVE_LIMIT_MS = 60_000
T0 = 1794400000000
# Match lengths in seconds. Coprime with the 3 player counts, so all combinations come up.
LENGTHS = [600, 25, 180, 420, 300]
NAMES = ["Ayla", "Bram", "Chidi", "Dunya", "Emre", "Farah", "Goran", "Hana", "Idris", "Juno", "Kenji", "Lotte",
         "Mateo", "Nadia", "Otis", "Priya"]


@dataclass
class Player:
    id: int
    name: str
    position: int
    bot: bool
    skill: float            # chance of picking a sensible move instead of a random one
    think_ms: int           # typical think time
    timeout_rate: float
    score: int = 0


@dataclass
class Board:
    id: int
    white: Player
    black: Player
    board: chess.Board = field(default_factory=chess.Board)
    games: list[dict] = field(default_factory=list)

    def start_game(self) -> None:
        self.board = chess.Board()
        self.games.append({"boardId": self.id, "gameNumber": len(self.games) + 1, "whiteId": self.white.id,
                           "blackId": self.black.id, "result": "UNFINISHED", "events": []})

    def finish_game(self, result: str) -> None:
        self.games[-1]["result"] = result
        self.white, self.black = self.black, self.white
        self.start_game()

    def to_move(self) -> Player:
        return self.white if self.board.turn == chess.WHITE else self.black


def captured_name(board: chess.Board, move: chess.Move) -> str | None:
    if board.is_en_passant(move):
        return "PAWN"
    piece = board.piece_type_at(move.to_square)
    return PIECE_NAMES[piece] if piece else None


def choose_move(board: chess.Board, player: Player, rng: random.Random) -> chess.Move:
    """Mate if there is one, else win material: crude, but it produces checkmates, captures and real blunders."""
    moves = sorted((m for m in board.legal_moves if m.promotion in (None, chess.QUEEN)), key=chess.Move.uci)
    if rng.random() > player.skill:
        return rng.choice(moves)

    def gain(move: chess.Move) -> float:
        value = VALUES.get(captured_name(board, move) or "", 0) + (8 if move.promotion else 0)
        moved = PIECE_NAMES.get(board.piece_type_at(move.from_square), "")
        board.push(move)
        if board.is_checkmate():
            value += 1000
        elif board.is_attacked_by(board.turn, move.to_square):
            value -= VALUES.get(moved, 0)
        value += 0.5 * board.is_check()
        board.pop()
        return value + rng.random()     # random tie-break
    return max(moves, key=gain)


def pass_turn(board: chess.Board) -> chess.Board:
    """After a timeout the opponent moves. Only called when the player isn't in check, so the result is legal."""
    fen = board.fen().split(" ")
    fen[1] = "b" if fen[1] == "w" else "w"
    fen[3] = "-"
    return chess.Board(" ".join(fen))


def play_match(number: int) -> dict:
    rng = random.Random(f"desperado-eval-{number}")
    length_ms = LENGTHS[number % len(LENGTHS)] * 1000
    count = 2 + number % 3
    players = [Player(id=101 + i, name=name, position=i + 1, bot=i > 0 and rng.random() < 0.25,
                      skill=rng.uniform(0.2, 0.95), think_ms=rng.randint(2500, 14000),
                      timeout_rate=rng.choice([0, 0, 0.01, 0.04]))
               for i, name in enumerate(rng.sample(NAMES, count))]
    boards = [Board(i, *rng.sample(pair, 2)) for i, pair in enumerate(combinations(players, 2), start=1)]

    # All boards run at once. Events are handled in time order, because the bounty depends on who leads right then.
    queue: list[tuple[int, int, int]] = []    # (time, board id, think time); -1 think time means a timeout

    def schedule(board: Board, now: int) -> None:
        player = board.to_move()
        if rng.random() < player.timeout_rate:
            heapq.heappush(queue, (now + MOVE_LIMIT_MS, board.id, -1))
        else:
            think = min(MOVE_LIMIT_MS - 1, max(400, int(player.think_ms * rng.lognormvariate(0, 0.6))))
            heapq.heappush(queue, (now + think, board.id, think))

    for board in boards:
        board.start_game()
        schedule(board, 0)

    while queue and queue[0][0] <= length_ms:
        now, board_id, think = heapq.heappop(queue)
        b = boards[board_id - 1]
        player, position = b.to_move(), b.board
        opponent = b.black if player is b.white else b.white
        event = {"type": "MOVE", "playerId": player.id, "fenBefore": position.fen(), "uci": None,
                 "thinkMs": think if think >= 0 else MOVE_LIMIT_MS, "captured": None, "points": 0, "bounty": False,
                 "checkmate": False, "atEpochMs": T0 + now}
        b.games[-1]["events"].append(event)
        opponent_wins = "WHITE_WON" if opponent is b.white else "BLACK_WON"
        player_wins = "WHITE_WON" if player is b.white else "BLACK_WON"

        if think < 0 and position.is_check():
            # Assumption: the event belongs to the player who stalled, and the mate points go to the opponent.
            event["type"] = "TIMEOUT_MATE"
            opponent.score += CHECKMATE_POINTS
            b.finish_game(opponent_wins)
        elif think < 0:
            event["type"] = "TIMEOUT_PASS"
            b.board = pass_turn(position)
        else:
            move = choose_move(position, player, rng)
            event["uci"], event["captured"] = move.uci(), captured_name(position, move)
            top = max(p.score for p in players)
            leaders = [p for p in players if p.score == top]
            event["bounty"] = event["captured"] is not None and leaders == [opponent]
            position.push(move)
            event["checkmate"] = position.is_checkmate()
            event["points"] = (VALUES.get(event["captured"], 0) * (2 if event["bounty"] else 1)
                               + (CHECKMATE_POINTS if event["checkmate"] else 0))
            player.score += event["points"]
            if event["checkmate"]:
                b.finish_game(player_wins)
            elif position.is_game_over(claim_draw=True):
                b.finish_game("DRAW")
        schedule(b, now)

    match_id = f"eval-{number:02d}"
    return {"matchId": match_id, "roomCode": "EVAL", "startedAtMs": T0, "endedAtMs": T0 + length_ms,
            "players": [{"playerId": p.id, "name": p.name, "position": p.position, "bot": p.bot, "score": p.score}
                        for p in players],
            "games": [g for b in boards for g in b.games if g["events"]]}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for number in range(1, MATCHES + 1):
        match = play_match(number)
        path = OUT / f"{match['matchId']}.json"
        path.write_text(json.dumps(match, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
        events = [e for g in match["games"] for e in g["events"]]
        print(f"{path.name}: {len(match['players'])} players, {sum(e['type'] == 'MOVE' for e in events)} moves, "
              f"{sum(e['checkmate'] for e in events)} checkmates, "
              f"{sum(e['type'] != 'MOVE' for e in events)} timeouts, {sum(e['bounty'] for e in events)} bounties")


if __name__ == "__main__":
    main()
