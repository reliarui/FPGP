import torch.nn as nn
import kornia


class HUE(nn.Module):

    def __init__(self, factor):
        super(HUE, self).__init__()
        self.factor = factor

    def forward(self, image_and_cover):
        image, cover_image = image_and_cover
        return kornia.enhance.adjust_hue(image, self.factor)
