import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F


def get_random_rectangle_inside(image_shape, height_ratio, width_ratio):
    image_height = image_shape[2]
    image_width = image_shape[3]

    remaining_height = int(height_ratio * image_height)
    remaining_width = int(width_ratio * image_width)

    if remaining_height == image_height:
        height_start = 0
    else:
        height_start = np.random.randint(0, image_height - remaining_height)

    if remaining_width == image_width:
        width_start = 0
    else:
        width_start = np.random.randint(0, image_width - remaining_width)

    return height_start, height_start + remaining_height, width_start, width_start + remaining_width


class Crop(nn.Module):

    def __init__(self, height_ratio, width_ratio):
        super(Crop, self).__init__()
        self.height_ratio = height_ratio
        self.width_ratio = width_ratio

    def forward(self, image_and_cover):
        image, cover_image = image_and_cover

        h_start, h_end, w_start, w_end = get_random_rectangle_inside(image.shape, self.height_ratio,
                                                                     self.width_ratio)
        mask = torch.zeros_like(image)
        mask[:, :, h_start: h_end, w_start: w_end] = 1

        return image * mask


class Crop3(nn.Module):

    def __init__(self, height_ratio, width_ratio):
        super(Crop3, self).__init__()
        self.height_ratio = height_ratio
        self.width_ratio = width_ratio

    def forward(self, image_and_cover):
        image, cover_image = image_and_cover

        h_start, h_end, w_start, w_end = get_random_rectangle_inside(image.shape, self.height_ratio,
                                                                     self.width_ratio)

        cropped_tensor = image[:, :, h_start:h_end, w_start:w_end].clone()

        cropped_height = h_end - h_start
        cropped_width = w_end - w_start

        pad_top = (128 - cropped_height) // 2
        pad_bottom = 128 - cropped_height - pad_top
        pad_left = (128 - cropped_width) // 2
        pad_right = 128 - cropped_width - pad_left

        padded_tensor = F.pad(cropped_tensor, (pad_left, pad_right, pad_top, pad_bottom), mode='constant', value=0)

        return padded_tensor


class Crop2(nn.Module):

    def __init__(self, height_ratio, width_ratio):
        super(Crop2, self).__init__()
        self.height_ratio = height_ratio
        self.width_ratio = width_ratio

    def forward(self, noised_and_cover):
        noised_image = noised_and_cover[0]
        # crop_rectangle is in form (from, to) where @from and @to are 2D points -- (height, width)

        h_start, h_end, w_start, w_end = get_random_rectangle_inside(noised_image.shape, self.height_ratio,
                                                                     self.width_ratio)

        noised_and_cover[0] = noised_image[
                              :,
                              :,
                              h_start: h_end,
                              w_start: w_end].clone()

        return noised_and_cover[0]


class Crop4(nn.Module):

    def __init__(self, height_ratio, width_ratio):
        super(Crop4, self).__init__()
        self.height_ratio = height_ratio
        self.width_ratio = width_ratio

    def forward(self, noised_and_cover):
        noised_image = noised_and_cover[0]
        # crop_rectangle is in form (from, to) where @from and @to are 2D points -- (height, width)

        h_start, h_end, w_start, w_end = get_random_rectangle_inside(noised_image.shape, self.height_ratio,
                                                                     self.width_ratio)

        image = noised_image[
                              :,
                              :,
                              h_start: h_end,
                              w_start: w_end].clone()

        image = F.interpolate(image, size=(noised_and_cover[0].shape[2], noised_and_cover[0].shape[3]), mode='nearest')

        return image


class Cropout(nn.Module):

    def __init__(self, height_ratio, width_ratio):
        super(Cropout, self).__init__()
        self.height_ratio = height_ratio
        self.width_ratio = width_ratio

    def forward(self, image_and_cover):
        image, cover_image = image_and_cover

        h_start, h_end, w_start, w_end = get_random_rectangle_inside(image.shape, self.height_ratio,
                                                                     self.width_ratio)
        output = cover_image.clone()
        output[:, :, h_start: h_end, w_start: w_end] = image[:, :, h_start: h_end, w_start: w_end]
        return output


class Dropout(nn.Module):

    def __init__(self, prob):
        super(Dropout, self).__init__()
        self.prob = prob

    def forward(self, image_and_cover):
        image, cover_image = image_and_cover

        rdn = torch.rand(image.shape).to(image.device)
        output = torch.where(rdn > self.prob * 1., cover_image, image)
        return output
