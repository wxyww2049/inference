import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.utils import save_image

def log_reconstruction(reconstruction, true_freq, out_dir, log_name):
    if reconstruction.dim() == 4:
        reconstruction = reconstruction[0]
    if true_freq.dim() == 4:
        true_freq = true_freq[0]

    gt_true = true_freq[[3, 2, 1], ...]
    rec_true = reconstruction[[3, 2, 1], ...]
    gt_false = true_freq[[7, 10, 1], ...]
    rec_false = reconstruction[[7, 10, 1], ...]
    concat = torch.stack(
        [gt_true, rec_true, gt_false, rec_false],)
    save_image(
        concat, 
        os.path.join(out_dir, log_name),
        nrow=2,           # 每行6张
        padding=2,        # 图片间距
        normalize=True,   # ⭐ 自动归一化每个样本到 [0, 1]
        value_range=None, # 如果指定 (min, max) 则按此归一化
        scale_each=True,  # ⭐ 每个样本独立归一化（推荐，避免某些通道太暗）
    )