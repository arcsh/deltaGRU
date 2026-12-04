"""GRU classifiers for IMU and audio."""
from __future__ import annotations

import torch
import torch.nn as nn

from src.delta_gru import DeltaGRU


class GRUClassifier(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, n_classes: int, num_layers: int = 1):
        super().__init__()
        self.hidden_size = hidden_size
        self.input_size = input_size
        self.gru = nn.GRU(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, n_classes)

    def forward(self, x, lengths=None):
        # x: (B, T, I)
        out, h = self.gru(x)
        # last timestep
        logits = self.fc(out[:, -1])
        return logits

    def forward_sequence(self, x):
        out, h = self.gru(x)
        logits = self.fc(out)  # (B, T, C)
        return logits


class DeltaGRUClassifier(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        n_classes: int,
        theta_x: float = 0.0,
        theta_h: float = 0.0,
        ste: bool = False,
    ):
        super().__init__()
        self.gru = DeltaGRU(input_size, hidden_size, theta_x=theta_x, theta_h=theta_h, ste=ste)
        self.fc = nn.Linear(hidden_size, n_classes)

    def load_dense(self, dense: GRUClassifier):
        self.gru.load_from_gru(dense.gru)
        self.fc.load_state_dict(dense.fc.state_dict())

    def set_theta(self, theta_x, theta_h):
        self.gru.set_theta(theta_x, theta_h)

    def forward(self, x, count=False, record=False):
        out, h, stats = self.gru(x, count=count, record=record)
        logits = self.fc(out[:, -1])
        if count:
            return logits, stats
        return logits

    def forward_sequence(self, x, count=False, record=False):
        out, h, stats = self.gru(x, count=count, record=record)
        logits = self.fc(out)
        if count:
            return logits, stats
        return logits
