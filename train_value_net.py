"""
Teach the neural network using the positions in value_data.npz.

For each position the network guesses the result. We measure how wrong it
was (MSE = average squared mistake) and nudge its weights to be less wrong.
"""

import argparse

import torch
from torch import nn

from generate_data import load_data
from value_net import ValueNet, save_model


def decisive_accuracy(model, X, y):
    """In games somebody won, how often did the network favor the winner?"""
    decisive = y != 0.5
    if decisive.sum() == 0:
        return None
    with torch.no_grad():
        guess = model(X[decisive].float()).squeeze(1)
    correct = (guess > 0.5) == (y[decisive] > 0.5)
    return correct.float().mean().item()


def train(model, X, y, game_ids, epochs, batch_size=256):
    X, y = torch.from_numpy(X), torch.from_numpy(y)

    # Every 10th GAME is kept aside to test the network ("validation").
    # We split by game: positions from one game look alike, so putting them
    # on both sides would make the test score look better than it is.
    is_val = torch.from_numpy(game_ids % 10 == 0)
    X_train, y_train = X[~is_val], y[~is_val]
    X_val, y_val = X[is_val], y[is_val]
    if len(y_train) == 0:
        raise SystemExit("Not enough data. Generate at least a few games.")

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_function = nn.MSELoss()

    for epoch in range(1, epochs + 1):  # one epoch = one pass over the data
        model.train()
        order = torch.randperm(len(y_train))  # shuffle every epoch
        total_loss = 0.0

        for start in range(0, len(y_train), batch_size):
            batch = order[start:start + batch_size]
            guess = model(X_train[batch].float()).squeeze(1)
            loss = loss_function(guess, y_train[batch])

            optimizer.zero_grad()  # forget the previous step
            loss.backward()        # work out which way to adjust
            optimizer.step()       # adjust
            total_loss += loss.item() * len(batch)

        model.eval()
        accuracy = decisive_accuracy(model, X_val, y_val)
        shown = "n/a (no won games in the test set)" if accuracy is None \
            else f"{accuracy:.1%}"
        print(f"epoch {epoch:2}/{epochs}  loss {total_loss / len(y_train):.4f}  "
              f"validation accuracy (decisive games) {shown}")


def main():
    parser = argparse.ArgumentParser(description="Train the value network")
    parser.add_argument("--data", default="value_data.npz")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--out", default="value_net.pt")
    args = parser.parse_args()

    X, y, game_ids = load_data(args.data)
    print(f"Loaded {len(y)} positions")

    model = ValueNet()
    train(model, X, y, game_ids, args.epochs)
    save_model(model, args.out)
    print(f"Saved the network to {args.out}")


if __name__ == "__main__":
    main()
