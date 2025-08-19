import torch.nn as nn
import torch.nn.functional as F


class Resize(nn.Module):
    """
    Resize the image. The target size is original size * resize_ratio
    """

    def __init__(self, resize_ratio, interpolation_method='nearest'):
        super(Resize, self).__init__()
        self.resize_ratio = resize_ratio
        self.interpolation_method = interpolation_method

    def forward(self, noised_and_cover):
        noised_image = noised_and_cover[0]
        resize_image = F.interpolate(
            noised_image,
            scale_factor=(self.resize_ratio, self.resize_ratio),
            mode=self.interpolation_method)
        h, w = resize_image.shape[2:]
        hc, wc = noised_and_cover[1].shape[2:]
        pd = ((wc - w) // 2, (wc - w) - (wc - w) // 2, (hc - h) // 2, (hc - h) - (hc - h) // 2)
        noised_and_cover[0] = F.pad(resize_image, pd, mode='constant', value=-1)
        return noised_and_cover[0]
