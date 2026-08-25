import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNClassifier(nn.Module):
    def __init__(
        self,
        input_dim=144,
        channels=256,
        kernel_size=5,
        hidden_dim=512,
        num_classes=3,
        dropout=0.5,
    ):
        super().__init__()

        if kernel_size != 5:
            raise ValueError("Paper CNN uses kernel_size=5.")

        self.conv = nn.Conv1d(
            input_dim,
            channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )

        self.pool = nn.AdaptiveAvgPool1d(1)

        self.fc1 = nn.Linear(channels, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B,T,D]
        x = x.transpose(1, 2)       # [B,D,T]

        x = torch.tanh(self.conv(x))

        x = self.pool(x).squeeze(-1)  # [B,256]

        x = F.relu(self.fc1(x))
        x = self.dropout(x)

        return self.fc2(x)


class LSTMClassifier(nn.Module):
    def __init__(
        self,
        input_dim=144,
        hidden_dim=256,
        num_layers=1,
        hidden_classifier_dim=512,
        num_classes=3,
        dropout=0.5,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )

        self.fc1 = nn.Linear(
            hidden_dim,
            hidden_classifier_dim,
        )

        self.fc2 = nn.Linear(
            hidden_classifier_dim,
            num_classes,
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B, T, D]

        if x.ndim != 3:
            raise ValueError(
                f"Expected [B, T, D], got {tuple(x.shape)}."
            )

        x, _ = self.lstm(x)

        # Last time step
        x = x[:, -1, :]  # [B, 256]

        x = F.relu(self.fc1(x))
        x = self.dropout(x)

        return self.fc2(x)