'''
以下是针对训练模型文件的代码功能解释：

#### 代码概览：
这是一个用于训练去噪扩散概率模型（Denoising Diffusion Probabilistic Models，DDPM）的训练脚本。它主要包含了模型的训练流程、损失函数的计算以及模型的保存。

#### 导入依赖模块：
从其他文件中导入所需的模块和函数，包括前向扩散采样、U-Net模型、数据加载器以及一些PyTorch相关的功能。

#### 获取损失函数：
定义了`get_loss`函数，用于计算模型的损失。该函数首先通过前向扩散采样生成带有噪声的数据，然后利用模型预测噪声，并计算预测噪声与真实噪声之间的均方误差（MSE）损失。

#### 主程序部分：
1. **模型初始化**：创建一个简单的U-Net模型实例。
2. **设置参数**：设置扩散时间步长`T`、批量大小`BATCH_SIZE`、训练轮数`epochs`等超参数。
3. **数据加载**：使用数据加载器加载批处理数据。
4. **设备选择**：根据是否有CUDA支持选择使用GPU或CPU进行计算。
5. **模型与优化器准备**：将模型移至所选设备上，并使用Adam优化器进行模型训练。
6. **训练循环**：遍历训练轮数（epochs）和每个epoch中的批次数据（batches）。在每个批次中：
	* 清零梯度缓存。
	* 随机生成扩散时间`t`并计算损失。
	* 执行反向传播更新模型参数。
	* 打印日志信息（每隔50个批次）。
7. **模型保存**：训练结束后，将最终模型的参数保存到指定路径。

注意：这个脚本依赖于其他文件，如`forward_noising.py`、`unet.py`和`dataloader.py`，这些文件包含了前向扩散采样、U-Net模型结构和数据加载的具体实现细节。
'''

from forward_noising import forward_diffusion_sample
from unet import SimpleUnet
from dataloader import load_transformed_dataset
import torch.nn.functional as F
import torch
from torch.optim import Adam
import logging

logging.basicConfig(level=logging.INFO)   # 设置日志级别为 INFO，用于在训练过程中输出关键信息（如损失值、训练进度）

def get_loss(model, x_0, t, device):   # 定义损失函数
    x_noisy, noise = forward_diffusion_sample(x_0, t, device)   # forward_noising.py 前向传播
    noise_pred = model(x_noisy, t)
    return F.mse_loss(noise, noise_pred)

if __name__ == "__main__":   # x_0是原始图像
    model = SimpleUnet()   # unet.py 模型架构的定义
    T = 1000
    BATCH_SIZE = 128
    epochs = 1
    dataloader = load_transformed_dataset(batch_size=BATCH_SIZE)   # dataloader.py 数据集加载
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logging.info(f"Using device: {device}")
    model.to(device)
    optimizer = Adam(model.parameters(), lr=0.001)
    for epoch in range(epochs):
        for batch_idx, (batch, _) in enumerate(dataloader):   # 每个batch是 [batch_size, 通道数, 高度, 宽度] 的数据（对于图像去模糊）
            optimizer.zero_grad()
            t = torch.randint(0, T, (BATCH_SIZE,), device=device).long()   # 生成 128 个随机整数，每个数都在 0 到 999 之间
            loss = get_loss(model, batch, t, device=device)
            loss.backward()
            optimizer.step()
            if batch_idx % 50 == 0:
                logging.info(f"Epoch {epoch} | Batch index {batch_idx:03d} Loss: {loss.item()}")
    torch.save(model.state_dict(), "./trained_models/ddpm_mse_epochs_1.pth")
