from models.noise_layers import *

epochs = 1000
clamp = 2.0

# optimizer
ee = -4
lr = 10 ** ee
betas = (0.5, 0.999)
gamma = 0.5
weight_decay = 1e-5

# input settings
message_weight = 1500
stego_weight = 1
gauss_weight = 0
message_length = 64

# Train:
batch_size = 16
cropsize = 128

# Val:
batchsize_val = 16
cropsize_val = 128

# Data Path
TRAIN_PATH = '/opt/data/private/Data/DIV2K_train_HR'
VAL_PATH = '/opt/data/private/Data/DIV2K_valid_HR'
TEST_PATH = '/opt/data/private/dataset/COCO_10K/test'
format_train = 'png'
format_val = 'png'
format_test = 'jpg'

# Saving checkpoints:
MODEL_PATH = 'experiments/'
SAVE_freq = 5

# Continue training or
suffix = 'fpgp.pt'
train_continue = False
train_epoch = 1

# test model loading
test_suffix = 'fpgp.pt'

# Message diffusion flag
diff = True

# Noise layers
noise_flag = True
crop = Crop(0.15, 0.15)
gf = GF(2)
cropout = Cropout(0.3, 0.3)
dropout = Dropout(0.3)
jpeg = JpegTest(50)
identity = Identity()
gn = GN(0.01)
mf = MF(7)
unknown = Unknown(10)

# Unknown layer setting
alpha = 1
beta = 1
gamma_u = 0.5
mu = 0.8

# Train noise layers setting
noise_layers = [cropout, dropout, gf, jpeg, identity, crop, unknown]
test_noise_layers = [cropout, dropout, gf, jpeg, identity, crop]

# Test noise layers setting
test_noise_layer = [cropout]

# Test image factor setting
factor = 1.0
