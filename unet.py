'''
这个开源项目是一个基于PyTorch的简单U-Net架构的深度学习模型，用于处理带有时间嵌入的二维图像数据。下面是关于各个部分的简单明了的代码功能解释：

### Block类

* `Block` 类是U-Net中的基础模块，包括一个时间嵌入多层感知器（MLP）和两个卷积层。根据是否需要进行上采样，卷积层的结构和参数有所不同。此外，还包括批标准化（BatchNorm）和ReLU激活函数。
* `forward` 方法处理输入数据和时间嵌入，并返回处理后的输出。首先，将输入数据通过第一个卷积层和时间嵌入，然后将输出通过一个额外的卷积层处理，最后根据是否进行上采样或下采样，应用卷积变换层（`transform`）。

### SinusoidalPositionEmbeddings类

* `SinusoidalPositionEmbeddings` 类用于生成正弦位置嵌入。这些嵌入被添加到输入数据中，以提供关于像素位置的信息。它接受一个维度参数，并生成相应的位置嵌入。

### SimpleUnet类

* `SimpleUnet` 类是整个模型的主体，实现了U-Net架构。它首先通过一个初始卷积层处理输入图像数据。然后，通过一系列的下采样块（`downs`）和上采样块（`ups`）处理数据。在每个下采样块中，数据被压缩并传递通过卷积层和时间嵌入；而在每个上采样块中，数据被上采样并与先前的残差数据进行合并。最后，通过一个输出卷积层生成预测结果。
* `forward` 方法处理输入图像和时间步信息，并返回模型的预测输出。它首先通过时间嵌入模块处理时间步信息，然后通过整个U-Net架构处理输入图像数据。

### 主函数（if **name** == "**main**"）

* 在主函数中，创建了一个 `SimpleUnet` 实例并打印模型的参数数量和结构。然后，使用随机生成的图像数据和时间步信息作为输入，通过模型进行前向传播以生成预测结果。这有助于验证模型的正确性。
'''

from torch import nn
import torch
import math
class Block(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim, up=False):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        if up:
            self.conv1 = nn.Conv2d(2 * in_ch, out_ch, 3, padding=1)
            self.transform = nn.ConvTranspose2d(out_ch, out_ch, 4, 2, 1)
        else:
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
            self.transform = nn.Conv2d(out_ch, out_ch, 4, 2, 1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bnorm1 = nn.BatchNorm2d(out_ch)
        self.bnorm2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()
    def forward(
        self,
        x,
        t,
    ):
        h = self.bnorm1(self.relu(self.conv1(x)))
        time_emb = self.relu(self.time_mlp(t))
        time_emb = time_emb[(...,) + (None,) * 2]
        h = h + time_emb
        h = self.bnorm2(self.relu(self.conv2(h)))
        return self.transform(h)
class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings
class SimpleUnet(nn.Module):
    def __init__(self):
        super().__init__()
        image_channels = 3
        down_channels = (64, 128, 256, 512, 1024)
        up_channels = (1024, 512, 256, 128, 64)
        out_dim = 3
        time_emb_dim = 32
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim), nn.Linear(time_emb_dim, time_emb_dim), nn.ReLU()
        )
        self.conv0 = nn.Conv2d(image_channels, down_channels[0], 3, padding=1)
        self.downs = nn.ModuleList(
            [Block(down_channels[i], down_channels[i + 1], time_emb_dim) for i in range(len(down_channels) - 1)]
        )
        self.ups = nn.ModuleList(
            [Block(up_channels[i], up_channels[i + 1], time_emb_dim, up=True) for i in range(len(up_channels) - 1)]
        )
        self.output = nn.Conv2d(up_channels[-1], out_dim, 1)
    def forward(self, x, timestep):
        t = self.time_mlp(timestep)
        x = self.conv0(x)
        residual_inputs = []
        for down in self.downs:
            x = down(x, t)
            residual_inputs.append(x)
        for up in self.ups:
            residual_x = residual_inputs.pop()
            x = torch.cat((x, residual_x), dim=1)
            x = up(x, t)
        return self.output(x)
if __name__ == "__main__":
    model = SimpleUnet()
    print("Num params: ", sum(p.numel() for p in model.parameters()))
    print(model)
    img_size = 64
    device = "cpu"
    img = torch.randn((1, 3, img_size, img_size), device=device)
    t = torch.tensor([4], device=device)
    model(img, t)
