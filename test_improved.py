"""Smoke tests for the improvements (no torch needed).

Run:  python test_improved.py
Checks: MCTS picks legal moves and finds mate in 1; eval labels are
real probabilities, not just 0/0.5/1; the old result labels still work.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import chess
import chess.engine

from mcts import MCTS
from generate_data import (StockfishPlayer, generate_games,
                           win_prob_from_cp, LABELS)

PIECE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
         chess.ROOK: 5, chess.QUEEN: 9}


def stub_value(board):
    """Crude material-based win probability, just for testing MCTS."""
    score = 0
    for _, piece in board.piece_map().items():
        v = PIECE.get(piece.piece_type, 0)
        score += v if piece.color == chess.WHITE else -v
    return 1.0 / (1.0 + 10.0 ** (-score / 4.0))


def test_win_prob():
    assert abs(win_prob_from_cp(0) - 0.5) < 1e-9
    assert 0.63 < win_prob_from_cp(100) < 0.65
    assert win_prob_from_cp(1000) > 0.99
    assert win_prob_from_cp(-1000) < 0.01
    assert win_prob_from_cp(10000) == win_prob_from_cp(1000)  # clamped
    print("win_prob_from_cp: OK")


def test_mcts_legal():
    board = chess.Board()
    move = MCTS(stub_value, simulations=50).choose_move(board)
    assert move in board.legal_moves, f"illegal move: {move}"
    print(f"MCTS from start: OK (plays {board.san(move)})")


def test_mcts_finds_mate():
    # Scholar's mate: White to move, Qxf7 is checkmate.
    fen = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
    board = chess.Board(fen)
    move = MCTS(stub_value, simulations=200).choose_move(board)
    assert move is not None and board.san(move).endswith("#"), \
        f"expected mate, got {board.san(move) if move else None}"
    print(f"MCTS finds mate in 1: OK ({board.san(move)})")


def test_mcts_game_over():
    board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert board.is_checkmate()
    assert MCTS(stub_value, simulations=10).choose_move(board) is None
    print("MCTS on finished game: OK (returns None)")


def test_mcts_full_game():
    import random
    random.seed(7)
    from chess_bot import make_player
    board = chess.Board()
    mcts = MCTS(stub_value, simulations=30)
    black = make_player(1)  # v1 minimax: plays purposeful moves
    moves = 0
    while not board.is_game_over() and moves < 200:
        if board.turn == chess.WHITE:
            move = mcts.choose_move(board)
        else:
            move = black(board)
        assert move in board.legal_moves
        board.push(move)
        moves += 1
    assert board.is_game_over(), "game did not finish"
    print(f"MCTS full game vs v1: OK ({moves} moves, {board.result()})")


class FakeResult:
    def __init__(self, move, info):
        self.move = move
        self.info = info


class FakeEngine:
    """Pretends to be Stockfish: random moves, fixed-ish evaluations."""

    def play(self, board, limit, info=None):
        import random
        move = random.choice(list(board.legal_moves))
        cp = 120  # pretend White is one pawn up, always
        score = chess.engine.PovScore(chess.engine.Cp(cp), chess.WHITE)
        return FakeResult(move, {"score": score})


def test_eval_labels():
    import random
    random.seed(11)
    engine = FakeEngine()
    player = StockfishPlayer(engine, None)
    X, y, ids = generate_games(player, 2, label="stockfish",
                               scores=player.scores)
    assert len(y) > 0
    assert all(0.0 <= v <= 1.0 for v in y), "labels out of range"
    # Most labels must be the eval probability (~0.64), not just 0/0.5/1.
    eval_labels = [v for v in y if v not in (0.0, 0.5, 1.0)]
    assert len(eval_labels) > len(y) * 0.8, "eval labels missing"
    assert all(abs(v - win_prob_from_cp(120)) < 1e-6 for v in eval_labels)
    print(f"eval labels: OK ({len(y)} positions, "
          f"{len(eval_labels)} from Stockfish eval)")


def test_result_labels():
    import random
    random.seed(3)
    from chess_bot import make_player
    player = make_player(1)
    _, y, _ = generate_games(player, 2, label="result")
    assert set(y.tolist()) <= {0.0, 0.5, 1.0}, "result labels changed!"
    print("result labels (old way): OK")


if __name__ == "__main__":
    test_win_prob()
    test_mcts_legal()
    test_mcts_finds_mate()
    test_mcts_game_over()
    test_mcts_full_game()
    test_eval_labels()
    test_result_labels()
    print("\nALL TESTS PASSED")
