'''
该代码是基于一个去噪扩散概率模型（Denoising Diffusion Probabilistic Models，DDPM）的实现。其主要包含两个函数，以及一个主要的脚本执行部分。以下是代码的简单功能解释：

### 函数解释

#### `sample_timestep` 函数

* 输入参数：模型（model）、输入图像（x）和时间步长（t）。
* 功能：对给定时间步长的模型进行预测，获取图像的噪声预测并返回去噪后的图像。如果不在最后一个时间步长，会对图像应用噪声。

#### `sample_plot_image` 函数

* 输入参数：模型（model）、设备类型（device）、图像大小（img_size）和总时间步长（T）。
* 功能：绘制图像从噪声状态到清晰状态的逐步恢复过程。通过迭代时间步长，使用模型逐步去噪并展示结果。

### 脚本执行部分 (`if __name__ == "__main__":`)

* 初始化图像大小、总时间步长和设备类型。
* 加载预训练的DDPM模型。
* 使用预训练的模型，调用 `sample_plot_image` 函数展示从噪声图像到清晰图像的逐步恢复过程。

### 关键部分详解

* `get_index_from_list` 函数用于从列表中根据给定的索引获取对应的值。这些列表（如betas、sqrt_one_minus_alphas_cumprod等）在DDPM中是预定义的参数。
* 在 `sample_timestep` 函数中，通过调用模型预测噪声，并使用相关参数对预测结果进行去噪处理。最后，如果不在初始时间步长，还会添加随机噪声以模拟扩散过程。
* `sample_plot_image` 函数则展示了DDPM模型的去噪过程，通过逐步迭代时间步长，展示图像从完全噪声状态到清晰状态的转变。
'''

import torch
from forward_noising import (
    get_index_from_list,
    sqrt_one_minus_alphas_cumprod,
    betas,
    posterior_variance,
    sqrt_recip_alphas,
)
import matplotlib.pyplot as plt
from dataloader import show_tensor_image
from unet import SimpleUnet
@torch.no_grad()
def sample_timestep(model, x, t):
    """
    Calls the model to predict the noise in the image and returns
    the denoised image.
    Applies noise to this image, if we are not in the last step yet.
    """
    betas_t = get_index_from_list(betas, t, x.shape)
    sqrt_one_minus_alphas_cumprod_t = get_index_from_list(sqrt_one_minus_alphas_cumprod, t, x.shape)
    sqrt_recip_alphas_t = get_index_from_list(sqrt_recip_alphas, t, x.shape)
    model_mean = sqrt_recip_alphas_t * (x - betas_t * model(x, t) / sqrt_one_minus_alphas_cumprod_t)
    posterior_variance_t = get_index_from_list(posterior_variance, t, x.shape)
    if t == 0:
        return model_mean
    else:
        noise = torch.randn_like(x)
        return model_mean + torch.sqrt(posterior_variance_t) * noise
@torch.no_grad()
def sample_plot_image(model, device, img_size, T):
    img = torch.randn((1, 3, img_size, img_size), device=device)
    plt.figure(figsize=(15, 15))
    plt.axis("off")
    num_images = 10
    stepsize = int(T / num_images)
    for i in reversed(range(0, T)):
        t = torch.tensor([i], device=device, dtype=torch.long)
        img = sample_timestep(model, img, t)
        img = torch.clamp(img, -1.0, 1.0)
        if i % stepsize == 0:
            plt.subplot(1, num_images, int(i / stepsize) + 1)
            show_tensor_image(img.detach().cpu())
    plt.savefig("sample.png")
if __name__ == "__main__":
    img_size = 64
    T = 300
    model = SimpleUnet()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    model.load_state_dict(torch.load("trained_models/ddpm_mse_epochs_1.pth"))
    model.to(device)
    sample_plot_image(model=model, device=device, img_size=img_size, T=T)
