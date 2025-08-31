'''
该代码定义了一个名为`show_dataset`的函数和一个获取并显示训练数据集的部分代码。以下是详细的代码功能解释：

### 函数 `show_dataset` 解释

#### 输入参数：

* `dataset`: 需要展示的数据集。这里假设数据集是一个可迭代对象，每个元素是一个图像数据。
* `num_samples`: 需要展示的样本数量，默认为20。
* `cols`: 每行展示的样本数量，默认为4。这将决定每行展示多少张图片。

#### 函数功能：

* 函数使用matplotlib库绘制数据集中的样本图像。它会根据`num_samples`和`cols`参数来决定展示多少张图片以及如何布局。例如，如果`num_samples`是20且`cols`是4，那么函数会展示5行图片。
* 函数首先创建一个大小为`(10, 10)`的图形窗口（通过`plt.figure(figsize=(10, 10))`）。然后遍历数据集，并使用`plt.subplot()`函数在图形窗口中的不同子图位置展示图片。每张图片都是通过调用`plt.imshow()`来展示的。函数会遍历数据集直到达到设定的`num_samples`数量或者遍历完整个数据集为止。最后，通过调用`plt.show()`来显示整个图形窗口及其内容。

### 代码最后部分解释：

* `train_dataset = torchvision.datasets.ImageFolder(...)`: 这行代码使用torchvision库中的ImageFolder类来加载一个图像数据集，数据位于指定的路径（"./stanford_cars/car_data/car_data/train"）。加载的数据集被存储在变量`train_dataset`中。这个数据集是一个可迭代对象，每个元素是一张图像数据。
* `show_dataset(train_dataset)`: 这行代码调用了前面定义的`show_dataset`函数来展示从`train_dataset`加载的图像样本。默认会展示前20张图像。
'''

import torchvision
import matplotlib.pyplot as plt
def show_dataset(dataset, num_samples=20, cols=4):
    """Plots some samples from the dataset"""
    plt.figure(figsize=(10, 10))
    for i, img in enumerate(dataset):
        if i == num_samples:
            break
        plt.subplot(int(num_samples / cols) + 1, cols, i + 1)
        plt.imshow(img[0])
    plt.show()
train_dataset = torchvision.datasets.ImageFolder(root="./stanford_cars/car_data/car_data/train")
show_dataset(train_dataset)
