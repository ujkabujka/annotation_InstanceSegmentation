"""Small two-level U-Net for testing the package interface."""

import torch
from layers.blocks import block
from torch import nn


class UNet(nn.Module):
    def __init__(self, width, out_channels=1):
        super().__init__()
        if out_channels not in (1, 2):
            raise ValueError("Choose one or two U-Net output channels")
        self.encoder = block(3, width)
        self.bridge = nn.Sequential(nn.MaxPool2d(2), block(width, width * 2))
        self.up = nn.ConvTranspose2d(width * 2, width, 2, stride=2)
        self.decoder = block(width * 2, width)
        self.head = nn.Conv2d(width, out_channels, 1)

    def forward(self, x):
        skip = self.encoder(x)
        up = self.up(self.bridge(skip))
        return self.head(self.decoder(torch.cat([skip, up], dim=1)))


def build_model(config):
    return UNet(config.get("width", 8), config.get("out_channels", 1))


def preprocess(image, config):
    return torch.from_numpy(image).permute(2, 0, 1).float() / 255


def postprocess(output, config):
    # This example ends in a convolution. Skip this hook for a model that
    # already returns background and hole probabilities.
    if config["architecture"].get("parameters", {}).get("out_channels", 1) == 2:
        return output.softmax(dim=1)
    return output.sigmoid()
