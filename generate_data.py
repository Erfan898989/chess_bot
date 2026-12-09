"""
Create training data by letting a bot play against itself.

Every position is saved together with a label: how good is this position
for White? Two ways to label a position:

    result     (default, the old way): 1.0 = White won the game,
               0.0 = Black won, 0.5 = draw. Every position in one game
               gets the same label — even the blunders. Simple, but the
               network cannot learn WHICH positions were good.

    stockfish  (the better way, needs --engine stockfish): each position
               is labelled with Stockfish's own evaluation of THAT
               position, turned into a win probability. A blunder gets a
               bad label the moment it happens, so the network learns
               much faster. The final position of a game still gets the
               real result, because nobody moves after it.
"""

import argparse
import shutil

import chess.engine
import numpy as np

from chess_bot import make_player, play_game
from features import NUM_FEATURES, board_to_features

LABELS = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}


def win_prob_from_cp(cp):
    """Turn a Stockfish centipawn score into P(White wins), 0..1.

    This is the usual logistic curve: +100 centipawns (one pawn) is about
    64% for White, +1000 is about 99.7%. Mate scores are clamped to
    +/-1000 first, so a forced mate is ~99.7%, not exactly 100%.
    """
    cp = max(-1000, min(1000, cp))
    return 1.0 / (1.0 + 10.0 ** (-cp / 400.0))


class StockfishPlayer:
    """Stockfish as a player that also remembers its own evaluations.

    Every time Stockfish chooses a move, `engine.play(..., info=INFO_SCORE)`
    also tells us how it scored the position it moved from. We keep those
    scores (keyed by position), so the game can later be labelled with
    them instead of with only the final result.
    """

    def __init__(self, engine, limit):
        self.engine = engine
        self.limit = limit
        self.scores = {}    # position (FEN) -> centipawns, White's view

    def __call__(self, board):
        result = self.engine.play(board, self.limit,
                                  info=chess.engine.INFO_SCORE)
        score = result.info.get("score")
        if score is not None:
            # score.white() = White's view; mate becomes +/-1000.
            self.scores[board.fen()] = score.white().score(mate_score=1000)
        return result.move


def generate_games(player, games, label="result", scores=None):
    """Play `games` games. Returns (positions, labels, game numbers).

    label="result":    every position gets the game's result (0/0.5/1).
    label="stockfish":  every position gets Stockfish's win probability
                       for that position; only the final position of a
                       game (which Stockfish never evaluated) gets the
                       game's result. `scores` must be the StockfishPlayer's
                       score table from the games just played.
    """
    if label not in ("result", "stockfish"):
        raise ValueError(f"unknown label mode: {label!r}")
    if label == "stockfish" and scores is None:
        raise ValueError("stockfish labels need Stockfish's scores "
                         "(use --engine stockfish)")

    positions, results, game_ids = [], [], []
    counts = {"1-0": 0, "0-1": 0, "1/2-1/2": 0}

    for i in range(games):
        # Random moves at the start (and sometimes later) keep games different.
        result, boards = play_game(player, player, random_opening=4, epsilon=0.1)
        counts[result] += 1
        for board in boards:
            # the numbers are only 0 or 1, so uint8 saves a lot of memory
            positions.append(board_to_features(board).astype(np.uint8))
            if label == "stockfish":
                cp = scores.get(board.fen())
                # No score = nobody moved from here (the final position),
                # so the real result is the honest label.
                results.append(win_prob_from_cp(cp) if cp is not None
                               else LABELS[result])
            else:
                results.append(LABELS[result])
            game_ids.append(i)
        print(f"  game {i + 1}/{games}: {result}  ({len(boards)} positions)")

    print(f"White wins {counts['1-0']}, Black wins {counts['0-1']}, "
          f"draws {counts['1/2-1/2']}")
    X = np.array(positions, dtype=np.uint8).reshape(-1, NUM_FEATURES)
    return X, np.array(results, dtype=np.float32), np.array(game_ids)


def save_data(path, X, y, game_ids):
    np.savez_compressed(path, X=X, y=y, game_ids=game_ids)


def load_data(path):
    data = np.load(path)
    return data["X"], data["y"], data["game_ids"]


def open_stockfish(path, movetime_ms):
    """Start Stockfish. Returns (engine, player)."""
    path = path or shutil.which("stockfish")
    if path is None:
        raise SystemExit(
            "Stockfish not found. Download it from stockfishchess.org and pass\n"
            "  --stockfish-path /full/path/to/the/stockfish/program")
    engine = chess.engine.SimpleEngine.popen_uci(path)
    limit = chess.engine.Limit(time=movetime_ms / 1000)
    return engine, StockfishPlayer(engine, limit)


def add_engine_arguments(parser):
    """Options shared by this script and train_loop.py."""
    parser.add_argument("--engine", choices=["bot", "stockfish"], default="bot",
                        help="who plays the training games")
    parser.add_argument("--movetime", type=int, default=50,
                        help="Stockfish thinking time per move (milliseconds)")
    parser.add_argument("--stockfish-path", help="location of the Stockfish program")
    parser.add_argument("--label", choices=["result", "stockfish"],
                        default="result",
                        help="how to label positions: the game's result, "
                             "or Stockfish's evaluation of each position "
                             "(needs --engine stockfish)")


def main():
    parser = argparse.ArgumentParser(description="Make training data")
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--out", default="value_data.npz")
    add_engine_arguments(parser)
    args = parser.parse_args()

    if args.label == "stockfish" and args.engine != "stockfish":
        parser.error("--label stockfish needs --engine stockfish")

    if args.engine == "stockfish":
        engine, player = open_stockfish(args.stockfish_path, args.movetime)
    else:
        engine, player = None, make_player(args.depth)

    try:
        scores = getattr(player, "scores", None)
        X, y, game_ids = generate_games(player, args.games,
                                         label=args.label, scores=scores)
    finally:
        if engine:
            engine.quit()

    save_data(args.out, X, y, game_ids)
    print(f"Saved {len(y)} positions to {args.out} (labels: {args.label})")


if __name__ == "__main__":
    main()
