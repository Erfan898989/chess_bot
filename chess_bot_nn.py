"""
Version 2: the same minimax search, but positions are scored by the
neural network instead of by counting material.

New: --mcts N plays with Monte Carlo Tree Search instead of minimax
(see mcts.py). MCTS thinks longer per move but searches much smarter:
it looks deeper along the promising lines instead of the same depth
everywhere. Try it with:
    python chess_bot_nn.py --mcts 200
"""

import argparse
from pathlib import Path

import torch

import chess_bot
from features import board_to_features
from value_net import load_model

DEFAULT_MODEL = Path(__file__).parent / "value_net.pt"

# The network is tiny, so one CPU thread is the fastest choice.
torch.set_num_threads(1)


def make_nn_evaluate(model):
    """Build a scoring function that asks the network."""
    def evaluate(board):
        x = torch.from_numpy(board_to_features(board)).unsqueeze(0)
        with torch.no_grad():           # we are not training here
            white_wins = model(x).item()
        # The search expects 0 = equal and positive = good for White,
        # so turn 0..1 into -1000..+1000. Checkmate still scores far higher.
        return (white_wins - 0.5) * 2000
    return evaluate


def make_nn_value_fn(model):
    """Build a function that asks the network: P(White wins), 0..1.

    This is the raw network output, for MCTS (which wants a probability,
    not a -1000..+1000 score).
    """
    def value_fn(board):
        x = torch.from_numpy(board_to_features(board)).unsqueeze(0)
        with torch.no_grad():
            return model(x).item()
    return value_fn


def make_nn_player(model, depth):
    return chess_bot.make_player(depth, make_nn_evaluate(model))


def make_mcts_player(model, simulations=200):
    """A player that chooses moves with MCTS guided by the network."""
    from mcts import MCTS
    search = MCTS(make_nn_value_fn(model), simulations=simulations)
    return lambda board: search.choose_move(board)


def main():
    parser = argparse.ArgumentParser(description="Neural network chess bot")
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="weights file")
    parser.add_argument("--mcts", type=int, default=0, metavar="N",
                        help="use MCTS with N simulations per move "
                             "instead of minimax (try 200)")
    parser.add_argument("--selfplay", action="store_true")
    parser.add_argument("--match", type=int, metavar="N",
                        help="play N games against the v1 bot")
    args = parser.parse_args()
    if args.depth < 1:
        parser.error("--depth must be at least 1")
    if args.mcts < 0:
        parser.error("--mcts must be 0 or more")

    if not Path(args.model).exists():
        raise SystemExit(f"No weights file at {args.model}. Run first:\n"
                         "  python generate_data.py --games 300 --depth 1\n"
                         "  python train_value_net.py --epochs 20")
    model = load_model(args.model)
    if args.mcts:
        bot = make_mcts_player(model, args.mcts)
        print(f"Playing with MCTS ({args.mcts} simulations per move)")
    else:
        bot = make_nn_player(model, args.depth)

    if args.match:
        v1 = chess_bot.make_player(args.depth)
        wins, draws, losses = chess_bot.play_match(bot, v1, args.match)
        score = (wins + draws / 2) / args.match
        print(f"Neural bot vs v1: {wins} wins, {draws} draws, {losses} losses "
              f"(score {score:.0%}; above 50% means the network is stronger)")
    elif args.selfplay:
        result, _ = chess_bot.play_game(bot, bot, show=True)
        print("Result:", result)
    else:
        chess_bot.play_human(bot)


if __name__ == "__main__":
    main()
