"""
Step 3: improve in rounds (like AlphaZero, but much simpler: no tree search
"MCTS" and no move-predicting network).

Each round:
  1. The current bot plays itself (or Stockfish plays) to make new games.
  2. The network trains on ALL games so far, starting from its old weights.
  3. The new network plays a short match against the previous bot.

Running it again carries on where you stopped.

What is new here: --label stockfish. Instead of labelling every position
with the game's result, each position is labelled with Stockfish's own
evaluation of that position (see generate_data.py). The labels go into a
separate file, value_data_eval.npz, because result labels and eval labels
must not be mixed in one dataset. The network still starts from your
current value_net.pt, so this is fine-tuning, not starting over.
"""

import argparse
import copy
from pathlib import Path

import numpy as np

import chess_bot
import generate_data
from chess_bot_nn import make_nn_player
from train_value_net import train
from value_net import ValueNet, load_model, save_model

DATA_FILE = Path("value_data.npz")
EVAL_DATA_FILE = Path("value_data_eval.npz")
LATEST_MODEL = Path("value_net.pt")  # the one app.py plays with


def next_round_number():
    """First unused number, so old value_net_rN.pt files are never overwritten."""
    n = 0
    while Path(f"value_net_r{n}.pt").exists():
        n += 1
    return n


def add_new_data(old, new):
    """Join two datasets, keeping game numbers unique."""
    if old is None:
        return new
    old_X, old_y, old_ids = old
    new_X, new_y, new_ids = new
    new_ids = new_ids + old_ids.max() + 1
    return (np.concatenate([old_X, new_X]),
            np.concatenate([old_y, new_y]),
            np.concatenate([old_ids, new_ids]))


def main():
    parser = argparse.ArgumentParser(description="Self-play training loop")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--match-games", type=int, default=20)
    parser.add_argument("--data", default=None,
                        help="dataset file (default: value_data.npz, or "
                             "value_data_eval.npz with --label stockfish)")
    generate_data.add_engine_arguments(parser)
    args = parser.parse_args()

    if args.label == "stockfish" and args.engine != "stockfish":
        parser.error("--label stockfish needs --engine stockfish")

    # Eval labels live in their own file: never mix them with result labels.
    data_file = Path(args.data) if args.data else (
        EVAL_DATA_FILE if args.label == "stockfish" else DATA_FILE)

    # Pick up any data and network from earlier runs.
    data = generate_data.load_data(data_file) if data_file.exists() else None
    model = load_model(LATEST_MODEL) if LATEST_MODEL.exists() else None
    print(f"Dataset: {data_file} "
          f"({0 if data is None else len(data[1])} positions so far, "
          f"labels: {args.label})")

    engine = None
    if args.engine == "stockfish":
        engine, stockfish = generate_data.open_stockfish(args.stockfish_path,
                                                         args.movetime)
    try:
        for i in range(args.rounds):
            number = next_round_number()
            print(f"\n=== Round {i + 1}/{args.rounds} (weights r{number}) ===")

            # The "previous bot": the network if we have one, else v1.
            if model is None:
                previous = chess_bot.make_player(args.depth)
            else:
                previous = make_nn_player(model, args.depth)

            print("1) Generating games...")
            player = stockfish if engine else previous
            scores = getattr(player, "scores", None)
            data = add_new_data(data, generate_data.generate_games(
                player, args.games, label=args.label, scores=scores))
            generate_data.save_data(data_file, *data)

            print(f"2) Training on all {len(data[1])} positions...")
            new_model = ValueNet() if model is None else copy.deepcopy(model)
            train(new_model, *data, epochs=args.epochs)
            save_model(new_model, f"value_net_r{number}.pt")
            save_model(new_model, LATEST_MODEL)

            print("3) New network vs previous bot...")
            new_model.eval()
            wins, draws, losses = chess_bot.play_match(
                make_nn_player(new_model, args.depth), previous, args.match_games)
            print(f"Round result: {wins} wins, {draws} draws, {losses} losses")

            model = new_model
    finally:
        if engine:
            engine.quit()


if __name__ == "__main__":
    main()
