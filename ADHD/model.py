# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class CNNLSTM(nn.Module):
    def __init__(self, n_channels=19, n_classes=2):
        super().__init__()
        # Conv blocks (Conv1d expects (batch, channels, time))
        self.conv1 = nn.Conv1d(n_channels, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        self.pool = nn.MaxPool1d(2)

        # after two poolings time dimension reduced by factor 4
        # input time = 128 => time' = 128 / 4 = 32
        self.lstm = nn.LSTM(input_size=128, hidden_size=128, num_layers=1, batch_first=True, bidirectional=False)
        self.fc1 = nn.Linear(128, 64)
        self.dropout = nn.Dropout(0.4)
        self.out = nn.Linear(64, n_classes)

    def forward(self, x):
        # x: (batch, channels, time)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)  # shape (batch, 128, time/4)
        x = x.permute(0, 2, 1)  # -> (batch, time', features)
        out, (h, c) = self.lstm(x)  # out shape (batch, time', 128)
        last = out[:, -1, :]  # last time-step
        x = F.relu(self.fc1(last))
        x = self.dropout(x)
        return self.out(x)
