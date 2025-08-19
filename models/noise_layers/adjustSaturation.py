import torch.nn as nn
import kornia


class Saturation(nn.Module):

    def __init__(self, factor):
        super(Saturation, self).__init__()
        self.factor = factor

    def forward(self, image_and_cover):
        image, cover_image = image_and_cover
        return kornia.enhance.adjust_brightness(image, self.factor)
