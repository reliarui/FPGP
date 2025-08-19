import torch
import torch.nn as nn
import config as c


def norm(tensor):
    max_v = torch.amax(tensor, dim=[1, 2, 3], keepdim=True)
    min_v = torch.amin(tensor, dim=[1, 2, 3], keepdim=True)
    return (tensor - min_v) / (max_v - min_v + 1e-6)


class Unknown(nn.Module):
    def __init__(self, num_iterations):
        super(Unknown, self).__init__()
        self.num_iterations = num_iterations

    def forward(self, stego_img, fed, gauss, message, message_loss_fn, left_noise):
        stego_img = stego_img.detach().clone()
        for i in range(self.num_iterations):
            stego_img.requires_grad = True
            gauss_noise = gauss(stego_img).view(left_noise.shape)
            output_data = [stego_img, gauss_noise]
            re_img, re_message = fed(output_data, rev=True)

            loss = message_loss_fn(re_message, message)
            if stego_img.grad is not None:
                stego_img.grad.zero_()
            loss.backward()

            gradient = stego_img.grad.clone()
            mean_value = torch.mean(gradient, dim=[1, 2, 3], keepdim=True)
            variance_value = torch.var(gradient, dim=[1, 2, 3], keepdim=True)

            stego_img.grad.zero_()
            stego_img.requires_grad = False

            with torch.no_grad():
                s = (1 - i / self.num_iterations) ** c.alpha * norm(gradient) ** c.beta
                stego_img += s * (1 + c.gamma_u * variance_value) * (
                        gradient + c.mu * mean_value * torch.randn_like(gradient))

        return stego_img
