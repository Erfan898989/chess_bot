"""
Step 1: a simple chess bot.

How it chooses a move:
  1. It tries every legal move (and, with --depth 2, every reply to that move).
  2. It gives each resulting position a score (positive = good for White).
  3. It picks the move with the best score for its own side.

It can also learn: after self-play games it adjusts how much it likes
having each piece on each square.
"""

import argparse
import json
import random
from pathlib import Path

import chess  # installed with: pip install python-chess

# The learned weights are saved next to this file.
WEIGHTS_FILE = Path(__file__).parent / "learned_weights.json"

# What each piece is worth. The king is never captured, so it is 0.
PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

MATE_SCORE = 100_000  # much bigger than any material score

# Learning settings
LEARN_STEP = 1.0    # points added or removed each time
LEARN_LIMIT = 50.0  # a square can never be worth more than +/- this
SAMPLES = 10        # positions we learn from in each decisive game


# ---------------------------------------------------------------------------
# Piece-square bonus: a small reward for putting pieces on sensible squares
# ---------------------------------------------------------------------------

def starting_bonus(piece_type, square):
    """Built-in bonus. `square` is seen from the owner's side (rank 0 = home)."""
    file = chess.square_file(square)  # 0..7  (a..h)
    rank = chess.square_rank(square)  # 0..7  (1..8)
    # 0 on the edge of the board, 3 in the middle
    center = 3.5 - max(abs(file - 3.5), abs(rank - 3.5))

    if piece_type == chess.PAWN:
        middle_pawn = 10 if file in (3, 4) and rank in (2, 3) else 0
        return rank * 5 + middle_pawn      # advance, especially d and e pawns
    if piece_type == chess.KNIGHT:
        return center * 10                 # knights love the middle
    if piece_type == chess.BISHOP:
        return center * 5
    if piece_type == chess.ROOK:
        return 20 if rank == 6 else 0      # rook on the 7th rank
    if piece_type == chess.QUEEN:
        return center * 2
    # King: stay at home, preferably in a castled corner
    return -rank * 10 + (20 if rank == 0 and file in (1, 2, 6) else 0)


# Work these out once so evaluation is fast.
START_BONUS = {
    piece_type: [starting_bonus(piece_type, sq) for sq in range(64)]
    for piece_type in PIECE_VALUES
}


def empty_weights():
    """A table of 64 zeros for every piece type."""
    return {piece_type: [0.0] * 64 for piece_type in PIECE_VALUES}


def load_weights():
    """Read learned_weights.json if it exists, otherwise start from zero."""
    weights = empty_weights()
    if WEIGHTS_FILE.exists():
        saved = json.loads(WEIGHTS_FILE.read_text())
        for piece_type in weights:
            weights[piece_type] = saved[chess.piece_name(piece_type)]
    return weights


def save_weights(weights):
    data = {chess.piece_name(pt): table for pt, table in weights.items()}
    WEIGHTS_FILE.write_text(json.dumps(data))


# Loaded automatically every time the program starts.
LEARNED = load_weights()


def view_square(square, color):
    """Flip the board for Black, so both colors can share one table."""
    return square if color == chess.WHITE else chess.square_mirror(square)


# ---------------------------------------------------------------------------
# Evaluation and search
# ---------------------------------------------------------------------------

def evaluate(board):
    """Score a position. Positive = White is better, negative = Black is."""
    score = 0
    for square, piece in board.piece_map().items():
        sq = view_square(square, piece.color)
        value = (PIECE_VALUES[piece.piece_type]
                 + START_BONUS[piece.piece_type][sq]
                 + LEARNED[piece.piece_type][sq])
        score += value if piece.color == chess.WHITE else -value
    return score


def game_result(board):
    """Return "1-0", "0-1", "1/2-1/2", or None if the game is still going."""
    if board.is_checkmate():
        # The side whose turn it is has been mated.
        return "0-1" if board.turn == chess.WHITE else "1-0"
    if (board.is_stalemate()
            or board.is_insufficient_material()
            or board.is_repetition(3)       # same position three times
            or board.halfmove_clock >= 100):  # fifty-move rule
        return "1/2-1/2"
    return None


def ordered_moves(board):
    """All legal moves: shuffled for variety, then captures first.

    Looking at captures first lets alpha-beta skip more of the search.
    """
    moves = list(board.legal_moves)
    random.shuffle(moves)
    moves.sort(key=lambda move: not board.is_capture(move))
    return moves


def search(board, depth, alpha, beta, evaluate_fn):
    """Minimax with alpha-beta pruning.

    White wants the highest score, Black wants the lowest.
    alpha = the best White can already get, beta = the best Black can get.
    When they cross, the rest of this branch cannot matter, so we stop.
    """
    result = game_result(board)
    if result == "1-0":
        return MATE_SCORE + depth       # + depth means "faster mate is better"
    if result == "0-1":
        return -MATE_SCORE - depth
    if result == "1/2-1/2":
        return 0
    if depth == 0:
        return evaluate_fn(board)

    maximizing = board.turn == chess.WHITE
    best = float("-inf") if maximizing else float("inf")

    for move in ordered_moves(board):
        board.push(move)    # try the move
        score = search(board, depth - 1, alpha, beta, evaluate_fn)
        board.pop()         # take it back

        if maximizing:
            best = max(best, score)
            alpha = max(alpha, best)
        else:
            best = min(best, score)
            beta = min(beta, best)
        if alpha >= beta:
            break           # prune

    return best


def choose_move(board, depth=1, evaluate_fn=evaluate):
    """Return the best move for whoever's turn it is."""
    maximizing = board.turn == chess.WHITE
    alpha, beta = float("-inf"), float("inf")
    best_move, best_score = None, None

    for move in ordered_moves(board):
        board.push(move)
        score = search(board, depth - 1, alpha, beta, evaluate_fn)
        board.pop()

        better = (best_move is None
                  or (score > best_score if maximizing else score < best_score))
        if better:
            best_move, best_score = move, score
            if maximizing:
                alpha = score
            else:
                beta = score

    return best_move


def make_player(depth, evaluate_fn=evaluate):
    """A "player" is just a function: give it a board, get back a move."""
    return lambda board: choose_move(board, depth, evaluate_fn)


# ---------------------------------------------------------------------------
# Playing games
# ---------------------------------------------------------------------------

def play_game(white, black, random_opening=0, epsilon=0.0, max_moves=200,
              show=False):
    """Play one game between two players.

    random_opening: start with this many random half-moves, so games differ.
    epsilon:        chance of a random move later on (0.1 = 10%).
    max_moves:      after this many half-moves the game counts as a draw.

    Returns (result, positions seen after the random opening).
    """
    board = chess.Board()
    positions = []
    result = None

    while result is None and len(board.move_stack) < max_moves:
        in_opening = len(board.move_stack) < random_opening
        if in_opening or random.random() < epsilon:
            move = random.choice(list(board.legal_moves))
        else:
            player = white if board.turn == chess.WHITE else black
            move = player(board)

        if show:
            side = "White" if board.turn == chess.WHITE else "Black"
            print(f"{len(board.move_stack) + 1:3}. {side}: {board.san(move)}")
        board.push(move)
        if not in_opening:
            positions.append(board.copy(stack=False))
        result = game_result(board)

    if show:
        print_board(board)
    return result or "1/2-1/2", positions


def play_match(player_a, player_b, games):
    """Play several games, swapping colors. Returns A's (wins, draws, losses)."""
    wins = draws = losses = 0
    for i in range(games):
        a_is_white = i % 2 == 0
        white, black = (player_a, player_b) if a_is_white else (player_b, player_a)
        result, _ = play_game(white, black, random_opening=4)

        if result == "1/2-1/2":
            draws += 1
        elif (result == "1-0") == a_is_white:
            wins += 1
        else:
            losses += 1
        print(f"  match game {i + 1}/{games}: {result} "
              f"(A played {'White' if a_is_white else 'Black'})")
    return wins, draws, losses


def print_board(board):
    """Uppercase letters are White, lowercase are Black."""
    print()
    for rank, row in zip(range(8, 0, -1), str(board).split("\n")):
        print(f"{rank}  {row}")
    print("\n   a b c d e f g h\n")


def play_human(bot):
    """You are White and type moves like e2e4. The bot is Black."""
    board = chess.Board()
    print('You are White. Type moves like e2e4 (promotion: e7e8q). "quit" exits.')

    while game_result(board) is None:
        print_board(board)
        if board.turn == chess.WHITE:
            try:
                text = input("Your move: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                text = "quit"
            if text == "quit":
                print("Bye!")
                return
            try:
                move = chess.Move.from_uci(text)
            except ValueError:
                print("That is not in UCI format. Example: e2e4")
                continue
            if move not in board.legal_moves:
                print("Illegal move. (To promote a pawn add q, r, b or n.)")
                continue
        else:
            print("Bot is thinking...")
            move = bot(board)
            print(f"Bot plays {move.uci()} ({board.san(move)})")
        board.push(move)

    print_board(board)
    print("Game over:", game_result(board))


# ---------------------------------------------------------------------------
# Learning
# ---------------------------------------------------------------------------

def learn_from_game(result, positions):
    """Reward the squares the winner used and punish the loser's squares."""
    if result == "1/2-1/2" or not positions:
        return False  # draws teach nothing

    winner = chess.WHITE if result == "1-0" else chess.BLACK
    for board in random.sample(positions, min(SAMPLES, len(positions))):
        for square, piece in board.piece_map().items():
            sq = view_square(square, piece.color)
            change = LEARN_STEP if piece.color == winner else -LEARN_STEP
            new_value = LEARNED[piece.piece_type][sq] + change
            # keep the value inside the allowed range
            LEARNED[piece.piece_type][sq] = max(-LEARN_LIMIT,
                                                min(LEARN_LIMIT, new_value))
    return True


def train(games, depth):
    bot = make_player(depth)
    counts = {"1-0": 0, "0-1": 0, "1/2-1/2": 0}

    for i in range(1, games + 1):
        result, positions = play_game(bot, bot, random_opening=4, epsilon=0.1)
        counts[result] += 1
        if learn_from_game(result, positions):
            save_weights(LEARNED)  # save right away, so Ctrl+C loses nothing
        print(f"Game {i}/{games}: {result}   "
              f"(White wins {counts['1-0']}, Black wins {counts['0-1']}, "
              f"draws {counts['1/2-1/2']})")


def reset_weights():
    for piece_type, table in empty_weights().items():
        LEARNED[piece_type] = table
    WEIGHTS_FILE.unlink(missing_ok=True)
    print("Learned weights cleared.")


def main():
    parser = argparse.ArgumentParser(description="Simple minimax chess bot")
    parser.add_argument("--depth", type=int, default=1, help="1 or 2")
    parser.add_argument("--selfplay", action="store_true",
                        help="bot plays one game against itself")
    parser.add_argument("--train", type=int, metavar="N",
                        help="learn from N self-play games")
    parser.add_argument("--reset", action="store_true",
                        help="forget everything learned")
    args = parser.parse_args()
    if args.depth < 1:
        parser.error("--depth must be at least 1")

    if args.reset:
        reset_weights()

    if args.train:
        train(args.train, args.depth)
    elif args.selfplay:
        bot = make_player(args.depth)
        result, _ = play_game(bot, bot, show=True)
        print("Result:", result)
    elif not args.reset:
        play_human(make_player(args.depth))


if __name__ == "__main__":
    main()
