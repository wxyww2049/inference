import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

def save_latent_visualization(latent_tensor, save_path="latent_check.jpg"):
    """
    latent_tensor: shape (1, 16, 64, 64) 的 PyTorch Tensor 或 (64, 64, 16) 的 Numpy
    """
    # 转换为 Numpy 并调整维度为 (H, W, C)
    if isinstance(latent_tensor, torch.Tensor):
        latent_tensor = latent_tensor.to(torch.float32)
        if latent_tensor.ndim == 4:
            latent_tensor = latent_tensor.squeeze(0)
        latent = latent_tensor.permute(1, 2, 0).detach().cpu().numpy()
    else:
        latent = latent_tensor

    def normalize(img):
        # 稳健的归一化，避免除以 0
        img_min, img_max = img.min(), img.max()
        return (img - img_min) / (img_max - img_min + 1e-8)

    # 创建画布 (2行3列)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 前 5 组 RGB
    for i in range(5):
        start = i * 3
        rgb_data = normalize(latent[:, :, start : start + 3])
        axes.flat[i].imshow(rgb_data)
        axes.flat[i].set_title(f"Channels {start}-{start+2}")
        axes.flat[i].axis('off')

    # 第 6 张：最后 1 个通道的灰度图
    gray_data = normalize(latent[:, :, 15])
    axes.flat[5].imshow(gray_data, cmap='viridis') # 使用 viridis 颜色映射比纯灰度更容易看清数值波动
    axes.flat[5].set_title("Channel 15 (Gray/Heatmap)")
    axes.flat[5].axis('off')

    plt.tight_layout()
    # 保存为高质量 JPG
    plt.savefig(save_path, format='jpg', dpi=150)
    plt.close(fig) # 释放内存
    print(f"可视化结果已保存至: {save_path}")