"""
Turn a chess board into numbers a neural network can read.

There are 12 kinds of piece (6 types x 2 colors). Each kind gets its own
"plane": 64 numbers, one per square, with a 1 where that piece stands.
12 x 64 = 768, plus 1 number saying whose turn it is = 769.
"""

import chess
import numpy as np

NUM_FEATURES = 12 * 64 + 1


def board_to_features(board):
    x = np.zeros(NUM_FEATURES, dtype=np.float32)

    for square, piece in board.piece_map().items():
        # planes 0-5 = White pawn..king, planes 6-11 = Black pawn..king
        plane = piece.piece_type - 1
        if piece.color == chess.BLACK:
            plane += 6
        x[plane * 64 + square] = 1.0

    # last number: 1 if White to move, 0 if Black to move
    x[768] = 1.0 if board.turn == chess.WHITE else 0.0
    return x
