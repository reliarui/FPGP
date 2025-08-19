# FPGP



## [FPGP: Increasing Robustness of Flow-based Watermarking to Unknown Noise through Feature Preservation and Gradient Perturbation]



Xiaorui Zhang*, Rui Jiang, Wei Sun, and Sunil Kr. Jha.

> This is the source code of paper FPGP: Increasing Robustness of Flow-based Watermarking to Unknown Noise through Feature Preservation and Gradient Perturbation, which is submitted to IEEE Transactions on Circuits and Systems for Video Technology.


****

### Requirements

The core packages we use in the project and their version information are as follows:

- kornia `0.6.9`
- natsort `8.2.0`
- numpy `1.20.3`
- torch `1.13.1`
- torchvision `0.10.0a0`

****

### Dataset

In this project we use DIV2K as the training dataset(which contains 800 images) and the validing dataset (which contians 100 images), while adopting the COCO dataset (with 1,000 images) as the test dataset.

The data directory has the following structure:
```
├── Datasets
│   ├── DIV2K_train
│   │   ├── 0001.png
│   │   ├── ...
│   ├── DIV2K_valid 
│   │   ├── 0801.png 
│   │   ├── ...
│   ├── COCO_test 
│   │   ├── 000000014394.jpg
│   │   ├── ...
├── 

```


****


### Train
You will need to install the requirements, and change the settings in `config.py`, then run :

```bash
python train.py
```

The log files and experiment result information will be saved in `logging` in .txt format.
****



### Test

You need to define the test noise in `config.py`, and run :
```bash
python test.py
```

****



### Improvements
1. In `block/Haar.py`, discrete wavelet transform (DWT) code is available. Modify `INN.py` to:
```
　　- First apply DWT to input images before watermark embedding
　　- Perform IDWT when outputting encoded images
```
2. Replace traditional convolution structures in both FED and FPN networks with the SENet module from `SENet.py` or other feature extraction methods such as Transformer, Mamba, etc.



 ****
### License
This project is released under the MIT license.


Contact: [zxr365@126.com](mailto:zxr365@126.com)

