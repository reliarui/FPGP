import kornia
import math
import torch
import torch.nn
import torch.optim
import config as c
from utils.metric import *
from utils.datasets import *
from models.encoder_decoder import FED, FPN
from models.noise_layers import *

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def load(model, model2, name):
    state_dicts = torch.load(name)
    network_state_dict = {k: v for k, v in state_dicts['fed'].items() if 'tmp_var' not in k}
    model.load_state_dict(network_state_dict)
    network_state_dict = {k: v for k, v in state_dicts['fpn'].items() if 'tmp_var' not in k}
    model2.load_state_dict(network_state_dict)


fed = FED(c.diff, c.message_length)
gauss = FPN()
fed.cuda()
gauss.cuda()
params_trainable = (list(filter(lambda p: p.requires_grad, list(fed.parameters()) + list(gauss.parameters()))))

load(fed, gauss, c.MODEL_PATH + c.test_suffix)

test_noise_layers = c.test_noise_layer

fed.eval()
with torch.no_grad():
    stego_psnr_history = []
    error_history = []
    ssim_history = []

    fed.eval()
    test_noise_layer = random.choice(test_noise_layers)
    for test_cover_img in test_loader:
        test_cover_img = test_cover_img.to(device)
        test_message = torch.Tensor(np.random.choice([-0.5, 0.5], (test_cover_img.shape[0], c.message_length))).to(
            device)
        test_input_data = [test_cover_img, test_message]

        #################
        #    forward:   #
        #################

        test_stego_img, test_left_noise = fed(test_input_data)
        test_stego_img = (test_stego_img - test_cover_img) * c.factor + test_stego_img

        if c.noise_flag:
            test_stego_noise_img = test_noise_layer([test_stego_img.clone(), test_cover_img])

        #################
        #   backward:   #
        #################

        test_z_guass_noise = gauss(test_stego_noise_img).view(test_left_noise.shape)
        test_output_data = [test_stego_noise_img, test_z_guass_noise]
        test_re_img, test_re_message = fed(test_output_data, rev=True)

        psnr_temp_stego = psnr(test_cover_img, test_stego_img, 255)
        psnr_temp_recover = psnr(test_cover_img, test_re_img, 255)

        error_rate = 1 - decoded_message_error_rate_batch(test_message, test_re_message)
        ssim = 1 - 2 * kornia.losses.ssim_loss(test_stego_img.detach(), test_cover_img, window_size=5,
                                               reduction="mean").item()
        stego_psnr_history.append(psnr_temp_stego)
        error_history.append(error_rate)
        ssim_history.append(ssim)

    stego_psnr = np.mean(np.array(stego_psnr_history), axis=0)
    error = np.mean(np.array(error_history), axis=0)
    ssims = sum(ssim_history) / len(ssim_history)
    stego_psnr_std = np.std(np.array(stego_psnr_history), axis=0)
    ssim_std = np.std(np.array(ssim_history), axis=0)
    error_std = np.std(np.array(error_history), axis=0)

    print(
        f'Stego_Psnr: {stego_psnr:.4f} ± {stego_psnr_std:.4f} | '
        f'SSIM: {ssims:.4f} ± {ssim_std:.4f} | '
        f'Error: {error:.4f} ± {error_std:.4f} |'
    )
