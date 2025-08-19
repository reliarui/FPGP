import torch.nn as nn
from kornia.augmentation import RandomRotation


class Rotation(nn.Module):

    def __init__(self, degree):
        super(Rotation, self).__init__()
        self.rotation = RandomRotation(degrees=degree, p=1., keepdim=True)

    def forward(self, image_and_cover):
        image, cover_image = image_and_cover
        return self.rotation(image)

