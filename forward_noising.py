'''
以下是针对该代码文件的简单明了的代码功能解释：

### 文件路径：.\forward_noising.py

#### 引入的库和模块：

* `torch`：PyTorch库，用于深度学习模型的构建和计算。
* `torch.nn.functional as F`：PyTorch的功能模块，用于各种神经网络操作的实现。
* `matplotlib.pyplot as plt`：用于数据可视化。
* `from dataloader import load_transformed_dataset, show_tensor_image`：从`dataloader`模块导入两个函数，用于加载数据集和展示张量图像。

#### 函数定义：

1. `linear_beta_schedule(timesteps, start=0.0001, end=0.02)`：定义了一个线性beta调度函数，返回一个从`start`到`end`的等差数列，长度为`timesteps`。这个函数用于确定扩散过程中的噪声水平。
2. `get_index_from_list(vals, time_step, x_shape)`：根据给定的时间步长和输入数据的形状，从列表`vals`中获取特定的索引值。这个函数主要用于查找预计算的一些超参数（如alpha和beta值）。
3. `forward_diffusion_sample(x_0, time_step, device="cpu")`：该函数接受一个图像（或其他数据）和一个时间步长作为输入，并返回加入噪声的版本。它使用了前面定义的超参数来计算噪声并添加到原始图像上。

#### 主程序部分 (`__name__ == "__main__"`)：

* 定义了一个beta调度的时间步长`T`为300。
* 根据beta调度计算了一些必要的超参数（如alpha值和相关累积乘积）。
* 使用`load_transformed_dataset()`函数加载数据集，并从中获取一张图像。
* 使用循环模拟正向扩散过程，每隔一定的时间步长显示一次扩散过程中的图像。这是通过调用`forward_diffusion_sample()`函数并使用matplotlib展示结果来实现的。

总体来说，这个代码文件是关于正向扩散过程的一个模拟，它接受一个图像作为输入，并随着时间的推移逐步向其添加噪声。这通常用于生成模型中的扩散过程模拟或相关的研究目的。
'''

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from dataloader import load_transformed_dataset, show_tensor_image
def linear_beta_schedule(timesteps, start=0.0001, end=0.02):
    return torch.linspace(start, end, timesteps)
def get_index_from_list(vals, time_step, x_shape):
    """
    Returns a specific index t of a passed list of values vals
    while considering the batch dimension.
    """
    batch_size = time_step.shape[0]
    out = vals.gather(-1, time_step.cpu())
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(time_step.device)
def forward_diffusion_sample(x_0, time_step, device="cpu"):
    """
    Takes an image and a timestep as input and
    returns the noisy version of it
    """
    noise = torch.randn_like(x_0)
    sqrt_alphas_cumprod_t = get_index_from_list(sqrt_alphas_cumprod, time_step, x_0.shape)
    sqrt_one_minus_alphas_cumprod_t = get_index_from_list(sqrt_one_minus_alphas_cumprod, time_step, x_0.shape)
    return sqrt_alphas_cumprod_t.to(device) * x_0.to(device) + sqrt_one_minus_alphas_cumprod_t.to(device) * noise.to(
        device
    ), noise.to(device)
T = 1000
betas = linear_beta_schedule(timesteps=T)
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, axis=0)
alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
if __name__ == "__main__":
    dataloader = load_transformed_dataset()
    image = next(iter(dataloader))[0]
    plt.figure(figsize=(15, 15))
    plt.axis("off")
    num_images = 10
    stepsize = int(T / num_images)
    for idx in range(0, T, stepsize):
        time_step = torch.Tensor([idx]).type(torch.int64)
        plt.subplot(1, num_images + 1, int(idx / stepsize) + 1)
        img, noise = forward_diffusion_sample(image, time_step)
        show_tensor_image(img)
    plt.show()
