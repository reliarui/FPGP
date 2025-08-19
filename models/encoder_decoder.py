import torch.nn as nn
from models.Inn import INN


class FED(nn.Module):
    def __init__(self, diff=True, length=64):
        super(FED, self).__init__()
        self.model = INN(diff, length)

    def forward(self, x, rev=False):

        if not rev:
            out = self.model(x)

        else:
            out = self.model(x, rev=True)

        return out


class FPN(nn.Module):
    def __init__(self):
        super(FPN, self).__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 64, 3, 2, 1),
            nn.InstanceNorm2d(64),
            nn.LeakyReLU(),
            nn.Conv2d(64, 64, 3, 2, 1),
            nn.InstanceNorm2d(64),
            nn.LeakyReLU(),
            nn.Conv2d(64, 64, 3, 2, 1),
            nn.InstanceNorm2d(64),
            nn.LeakyReLU(),
            nn.Conv2d(64, 1, 3, 2, 1),
        )

    def forward(self, x):
        return self.layers(x)
