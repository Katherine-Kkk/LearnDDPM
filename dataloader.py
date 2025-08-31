'''
代码功能解释：

### dataloader.py 文件内容解析

#### load_transformed_dataset 函数

* **功能**：加载数据集并对数据进行预处理和转换。
* **参数**：接收两个参数，一个是图像大小 `img_size` 和批次大小 `batch_size`。默认图像大小为 64x64，批次大小为 128。
* **数据转换流程**：定义了一系列的数据转换操作，包括调整图像大小、随机水平翻转、转换为张量（将数据范围缩放到 [0, 1]）以及最后的线性变换（将数据范围扩展到 [-1, 1]）。这些转换操作用于预处理图像数据。
* **数据集加载**：使用 `torchvision.datasets.ImageFolder` 加载训练集和测试集。数据目录应位于 "./stanford_cars/car_data/car_data/" 路径下。将训练集和测试集合并成一个数据集。
* **返回**：返回一个 `DataLoader` 对象，用于批量加载数据并进行迭代。

#### show_tensor_image 函数

* **功能**：展示张量图像（Tensor 图像）。通常在调试或可视化时使用。
* **参数**：接收一个张量图像作为输入。
* **数据转换流程**：定义了一系列反向转换操作，用于将张量图像还原为人类可读的图像格式（从 [-1, 1] 范围转换回原始图像像素值）。这些操作包括缩放、通道顺序调整、数值转换以及转换为 PIL 图像。
* **可视化**：使用 matplotlib 的 `plt.imshow()` 函数展示转换后的图像。如果输入是批次数据，函数首先获取批次的第一个图像进行展示。
'''

from torchvision import transforms
from torch.utils.data import DataLoader
import numpy as np
import torch
import torchvision
import matplotlib.pyplot as plt
def load_transformed_dataset(img_size=64, batch_size=128) -> DataLoader:
    data_transforms = [
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),  # Scales data into [0,1]
        transforms.Lambda(lambda t: (t * 2) - 1),  # Scale between [-1, 1]
    ]
    data_transform = transforms.Compose(data_transforms)
    # train = torchvision.datasets.ImageFolder(root="./stanford_cars/car_data/car_data/train", transform=data_transform)
    # test = torchvision.datasets.ImageFolder(root="./stanford_cars/car_data/car_data/test", transform=data_transform)
    train = torchvision.datasets.ImageFolder(root="./Real-J/input", transform=data_transform)
    test = torchvision.datasets.ImageFolder(root="./Real-J/target", transform=data_transform)
    dataset = torch.utils.data.ConcatDataset([train, test])
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
def show_tensor_image(image):
    reverse_transforms = transforms.Compose(
        [
            transforms.Lambda(lambda t: (t + 1) / 2),
            transforms.Lambda(lambda t: t.permute(1, 2, 0)),  # CHW to HWC
            transforms.Lambda(lambda t: t * 255.0),
            transforms.Lambda(lambda t: t.numpy().astype(np.uint8)),
            transforms.ToPILImage(),
        ]
    )
    if len(image.shape) == 4:
        image = image[0, :, :, :]
    plt.imshow(reverse_transforms(image))
