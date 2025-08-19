import torch
import torch.nn as nn
from block.Encoder import Encoder
from block.Decoder import Decoder


class INN_block(nn.Module):
    def __init__(self, clamp=2.0):
        super().__init__()

        self.clamp = clamp
        self.r = Decoder(128, 64, 64, 3)
        self.y = Decoder(128, 64, 64, 3)
        self.f = Encoder(128, 64, 64, 3)

    def e(self, s):
        return torch.exp(self.clamp * 2 * (torch.sigmoid(s) - 0.5))

    def forward(self, x, rev=False):

        x1, x2 = x[0], x[1]

        if not rev:
            t2 = self.f(x2)
            y1 = x1 + t2

            s1, t1 = self.r(y1), self.y(y1)

            y2 = torch.exp(s1) * x2 + t1

            out = [y1, y2]

        else:

            s1, t1 = self.r(x1), self.y(x1)
            y2 = (x2 - t1) / torch.exp(s1)

            t2 = self.f(y2)
            y1 = (x1 - t2)

            out = [y1, y2]
        return out
