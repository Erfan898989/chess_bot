"""
The neural network: 769 numbers in, 1 number out.

The output is between 0 and 1: "how likely is White to win from here?"
"""

import torch
from torch import nn

from features import NUM_FEATURES


class ValueNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(NUM_FEATURES, 256),  # 769 -> 256
            nn.ReLU(),                     # ReLU: negative numbers become 0
            nn.Linear(256, 128),           # 256 -> 128
            nn.ReLU(),
            nn.Linear(128, 1),             # 128 -> 1
            nn.Sigmoid(),                  # squash into the range 0..1
        )

    def forward(self, x):
        return self.layers(x)


def save_model(model, path):
    torch.save(model.state_dict(), path)


def load_model(path):
    model = ValueNet()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()  # we are using it now, not training it
    return model
