import torch
import torch.nn as nn


class TetrisCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Channel 0: raw 20x10 binary board
        # Channel 1: vertical row coordinate (0.0 at top -> 1.0 at bottom)
        self.conv = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # -> (64, 10, 5)
            nn.ReLU(),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 10 * 5, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.fc(self.conv(x))