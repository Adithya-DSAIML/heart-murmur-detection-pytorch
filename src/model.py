import torch
import torch.nn as nn


class HeartCNNLSTM(nn.Module):

    def __init__(self, num_classes=2, N_MFCC=52):
        super().__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv1d(N_MFCC, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )

        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=32,
            batch_first=True
        )

        self.classifier = nn.Sequential(
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(32,32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):

        x = self.conv_layers(x)
        # (batch, 64, reduced_time_frames)

        x = x.transpose(1, 2)
        # (batch, reduced_time_frames, 64)

        x, _ = self.lstm(x)

        x = x[:, -1, :]

        return self.classifier(x)