"""Stage 1 CRNN backbone and model for loading the reference checkpoints."""

from torch import nn


class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, images):
        return self.block(images)


def build_line_cnn(dropout=0.1):
    """[B, 1, 64, W] → [B, 512, 1, W // 4], matching the CRNN notebook."""
    return nn.Sequential(
        ConvBNReLU(1, 64),
        nn.MaxPool2d((2, 2)),
        ConvBNReLU(64, 128),
        nn.MaxPool2d((2, 2)),
        ConvBNReLU(128, 256),
        ConvBNReLU(256, 256),
        nn.MaxPool2d((2, 1)),
        ConvBNReLU(256, 512),
        ConvBNReLU(512, 512, dropout),
        nn.MaxPool2d((2, 1)),
        ConvBNReLU(512, 512),
        nn.MaxPool2d((2, 1)),
        ConvBNReLU(512, 512, dropout),
        nn.MaxPool2d((2, 1)),
    )


class CRNN(nn.Module):
    def __init__(self, num_classes, hidden_size=256, cnn_dropout=0.1, rnn_dropout=0.2):
        super().__init__()
        self.cnn = build_line_cnn(cnn_dropout)
        self.rnn = nn.LSTM(512, hidden_size, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=rnn_dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, images):
        features = self.cnn(images).squeeze(2).transpose(1, 2)
        sequence, _ = self.rnn(features)
        return self.fc(sequence).transpose(0, 1)
