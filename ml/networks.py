"""The two neural networks. Both look at the last 10 seconds of the 8 side channels."""
import importlib.util

import torch
from torch import nn

from recordings import ROOT

BIOT = ROOT.parent / "BIOT"  # a clone of github.com/ycq091044/BIOT


class SmallCNN(nn.Module):
    """A small convolutional neural network in the style of EEGNet, trained from scratch."""

    epochs = 15
    rates = {"head": 1e-3}

    def __init__(self):
        super().__init__()

        def block(inputs, outputs, width):
            return nn.Sequential(
                nn.Conv2d(inputs, inputs, (1, width), padding="same", groups=inputs, bias=False),
                nn.Conv2d(inputs, outputs, 1, bias=False),
                nn.BatchNorm2d(outputs), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(0.25))

        self.body = nn.Sequential(
            nn.Conv2d(1, 16, (1, 65), padding="same", bias=False), nn.BatchNorm2d(16),  # rhythms
            nn.Conv2d(16, 32, (8, 1), groups=16, bias=False), nn.BatchNorm2d(32),  # mix of channels
            nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(0.25),
            block(32, 64, 17), block(64, 64, 17))
        self.head = nn.Linear(128, 1)

    def forward(self, x, level):
        """x: windows x channels x samples. level: each channel's usual size in that recording."""
        spectrum = torch.fft.rfft(x / level[:, :, None])
        hertz = torch.fft.rfftfreq(x.shape[2], 1 / 200, device=x.device)
        spectrum = spectrum * ((hertz >= 0.5) & (hertz <= 45))  # removes drift and mains hum
        x = torch.asinh(torch.fft.irfft(spectrum, n=x.shape[2]))
        x = self.body(x[:, None])[:, :, 0]
        return self.head(torch.cat([x.mean(2), x.amax(2)], 1))[:, 0]


class PretrainedBIOT(nn.Module):
    """BIOT, already trained on EEG from Massachusetts General Hospital, plus a new last layer.

    Uses the PREST weights. The "six-datasets" weights must not be used here: they were
    trained on CHB-MIT, so they have already seen our test children.
    """

    epochs = 8
    rates = {"encoder": 2e-4, "head": 1e-3}

    def __init__(self):
        super().__init__()
        spec = importlib.util.spec_from_file_location("biot", BIOT / "model" / "biot.py")
        biot = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(biot)
        self.encoder = biot.BIOTEncoder(n_channels=16)  # its first 8 inputs are our 8 channels
        weights = BIOT / "pretrained-models" / "EEG-PREST-16-channels.ckpt"
        self.encoder.load_state_dict(torch.load(weights, map_location="cpu"))
        self.head = nn.Sequential(nn.ELU(), nn.Dropout(0.2), nn.Linear(256 + 8, 1))

    def forward(self, x, level):
        # BIOT expects every window scaled to the same size, which hides how strong the signal
        # is. So the size of each channel, compared with its usual size, goes in separately.
        size = x.abs().kthvalue(int(0.95 * x.shape[2]), dim=2).values + 1e-3
        strength = torch.log(size / level).clamp(-3, 3)
        return self.head(torch.cat([self.encoder(x / size[:, :, None]), strength], 1))[:, 0]


NETWORKS = {"cnn": SmallCNN, "biot": PretrainedBIOT}
