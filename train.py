import torch.nn
from utils.metric import *
from utils.datasets import *
from models.encoder_decoder import FED, FPN
from models.noise_layers import *

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def stego_loss_fn(stego, cover):
    loss_fn = torch.nn.MSELoss()
    loss = loss_fn(stego, cover)
    return loss.to(device)


def message_loss_fn(recover_message, message):
    loss_fn = torch.nn.MSELoss()
    loss = loss_fn(recover_message, message)
    return loss.to(device)


def gauss_loss_fn(recover_message, message):
    loss_fn = torch.nn.MSELoss()
    loss = loss_fn(recover_message, message)
    return loss.to(device)


def recon_loss_fn(recover_message, message):
    loss_fn = torch.nn.MSELoss()
    loss = loss_fn(recover_message, message)
    return loss.to(device)


def load(fed, fpn, name):
    state_dicts = torch.load(name)
    network_state_dict = {k: v for k, v in state_dicts['fed'].items() if 'tmp_var' not in k}
    fed.load_state_dict(network_state_dict)
    network_state_dict = {k: v for k, v in state_dicts['fpn'].items() if 'tmp_var' not in k}
    fpn.load_state_dict(network_state_dict)


fed = FED(c.diff, c.message_length)
fpn = FPN()
fed.cuda()
fpn.cuda()
params_trainable = (list(filter(lambda p: p.requires_grad, list(fed.parameters()) + list(fpn.parameters()))))

optim = torch.optim.Adam(params_trainable, lr=c.lr, betas=c.betas, eps=1e-6, weight_decay=c.weight_decay)

if c.train_continue:
    load(fed, fpn, c.MODEL_PATH + c.suffix)

setup_logger('train', 'logging', 'train_', level=logging.INFO, screen=True, tofile=True)
logger_train = logging.getLogger('train')

noise_layers = c.noise_layers
test_noise_layers = c.test_noise_layers

for i_epoch in range(c.train_epoch, c.epochs):

    loss_history = []
    stego_loss_history = []
    message_loss_history = []
    gauss_loss_history = []
    stego_psnr_history = []
    re_img_psnr_history = []
    error_history = []

    #################
    #     train:    #
    #################

    fed.train()
    fpn.train()
    for idx_batch, cover_img in enumerate(train_loader):
        cover_img = cover_img.to(device)

        message = torch.Tensor(np.random.choice([-0.5, 0.5], (cover_img.shape[0], c.message_length))).cuda()
        input_data = [cover_img, message]

        #################
        #    forward:   #
        #################

        noise_layer = random.choice(noise_layers)
        stego_img, left_noise = fed(input_data)
        if noise_layer == c.unknown:
            stego_noise_img = noise_layer(stego_img, fed, fpn, message, message_loss_fn, left_noise)
        else:
            stego_noise_img = noise_layer([stego_img, cover_img])
        if noise_layer == jpeg:
            diff = stego_noise_img.clone() - cover_img.clone()
            stego_noise_img = diff.detach() + cover_img
            stego_noise_img = stego_noise_img.clamp(-1, 1)

        #################
        #   backward:   #
        ################

        gauss_noise = fpn(stego_noise_img).view(left_noise.shape)
        output_data = [stego_noise_img, gauss_noise]
        re_img, re_message = fed(output_data, rev=True)

        stego_loss = stego_loss_fn(stego_img, cover_img)
        message_loss = message_loss_fn(re_message, message)
        gauss_loss = gauss_loss_fn(gauss_noise, left_noise)

        total_loss = c.message_weight * message_loss + c.stego_weight * stego_loss + c.gauss_weight * gauss_loss
        total_loss = total_loss
        total_loss.backward()

        optim.step()
        optim.zero_grad()

        psnr_temp_stego = psnr(cover_img, stego_img, 255)
        psnr_temp_re_img = psnr(cover_img, re_img, 255)

        error_rate = decoded_message_error_rate_batch(message, re_message)

        loss_history.append([total_loss.item(), 0.])
        stego_loss_history.append([stego_loss.item(), 0.])
        gauss_loss_history.append([gauss_loss.item(), 0.])
        message_loss_history.append([message_loss.item(), 0.])
        stego_psnr_history.append([psnr_temp_stego, 0.])
        error_history.append([error_rate, 0.])
        re_img_psnr_history.append([psnr_temp_re_img, 0.])

        break

    epoch_losses = np.mean(np.array(loss_history), axis=0)
    stego_epoch_losses = np.mean(np.array(stego_loss_history), axis=0)
    message_epoch_losses = np.mean(np.array(message_loss_history), axis=0)
    gauss_epoch_losses = np.mean(np.array(gauss_loss_history), axis=0)
    stego_psnr = np.mean(np.array(stego_psnr_history), axis=0)
    error = np.mean(np.array(error_history), axis=0)
    re_img_psnr = np.mean(np.array(re_img_psnr_history), axis=0)

    epoch_losses[1] = np.log10(optim.param_groups[0]['lr'])

    logger_train.info(f"Learning rate: {optim.param_groups[0]['lr']}")
    logger_train.info(
        f"Train epoch {i_epoch}:   "
        f'Loss: {epoch_losses[0].item():.4f} | '
        f'Stego_Loss: {stego_epoch_losses[0].item():.4f} | '
        f'Message_Loss: {message_epoch_losses[0].item():.4f} | '
        f'Gauss_Loss: {gauss_epoch_losses[0].item():.4f} | '
        f'Stego_Psnr: {stego_psnr[0].item():.4f} |'
        f'ACC:{1 - error[0].item():.4f} |'
    )

    #################
    #     val:      #
    #################
    with torch.no_grad():
        stego_psnr_history = []
        error_history = []

        fed.eval()
        test_noise_layer = random.choice(test_noise_layers)
        for test_cover_img in valid_loader:
            test_cover_img = test_cover_img.to(device)
            test_message = torch.Tensor(np.random.choice([-0.5, 0.5], (test_cover_img.shape[0], c.message_length))).to(
                device)

            test_input_data = [test_cover_img, test_message]

            #################
            #    forward:   #
            #################

            test_stego_img, test_left_noise = fed(test_input_data)

            if c.noise_flag:
                test_stego_noise_img = test_noise_layer([test_stego_img.clone(), test_cover_img])

            #################
            #   backward:   #
            #################

            test_z_gauss_noise = fpn(test_stego_noise_img).view(test_left_noise.shape)

            test_output_data = [test_stego_noise_img, test_z_gauss_noise]

            test_re_img, test_re_message = fed(test_output_data, rev=True)

            psnr_temp_stego = psnr(test_cover_img, test_stego_img, 255)
            psnr_temp_recover = psnr(test_cover_img, test_re_img, 255)

            error_rate = decoded_message_error_rate_batch(test_message, test_re_message)

            stego_psnr_history.append(psnr_temp_stego)
            error_history.append(error_rate)

        logger_train.info(
            f"TEST:   "
            f'PSNR_STEGO: {np.mean(stego_psnr_history):.4f} | '
            f'ACC: {1 - np.mean(error_history):.4f} | '
            f'Noise: {test_noise_layer.__class__} | '
        )

    if i_epoch > 0 and (i_epoch % c.SAVE_freq) == 0:
        torch.save({'opt': optim.state_dict(),
                    'fed': fed.state_dict(),
                    'fpn': fpn.state_dict()},
                   c.MODEL_PATH + 'fpgp_' + str(np.mean(stego_psnr_history)) + '_%.5i' % i_epoch + '.pt')

torch.save({'opt': optim.state_dict(),
            'fed': fed.state_dict(),
            'fpn': fpn.state_dict()},
           c.MODEL_PATH + 'fpgp' + '.pt')
