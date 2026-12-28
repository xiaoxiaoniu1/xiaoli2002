# 数学基础
![[Pasted image 20260601131544.png]]
# Pytorch

## numpy

Numpy数组（ndarray）的核心特性

- 多维性：支持0维（标量）、1维（向量）、2维（矩阵）及更高维数组。
- 同质性：所有数据类型必须一致（通过dtype指定）。
- 高效性：基于连续内存块存储，支持向量化运算

## pytorch语法


> 整理来源：
> - `Pytorch_initial/Tensor.ipynb`
> - `Pytorch_initial/data_dataloader.ipynb`
> - `Pytorch_initial/Transforms.ipynb`
> - `Pytorch_initial/autograd.ipynb`
> - `Pytorch_initial/neural network.ipynb`
> - `Pytorch_initial/ optimize.ipynb`
> - `Pytorch_initial/save_and_load_model.ipynb`
> - `Pytorch_initial/PyTorch_Neural_Network_Basics.ipynb`

### 1. 语法问题

#### 1.1 nn 和 nn.functional 的区别

PyTorch 里常见两套接口：

```python
import torch.nn as nn
import torch.nn.functional as F
```

`torch.nn` 主要提供模块类，通常继承自 `nn.Module`：

```python
nn.Linear
nn.Conv2d
nn.ReLU
nn.CrossEntropyLoss
nn.Dropout
nn.BatchNorm2d
```

它们一般要先实例化，适合注册到模型结构里：

```python
model = nn.Sequential(
    nn.Linear(10, 20),
    nn.ReLU(),
    nn.Linear(20, 2),
)
```

特点：

- 会作为模型的一部分被注册。
- 会出现在 `print(model)` 里。
- 有些层内部有参数或状态，例如 `Linear`、`BatchNorm`。
- `Dropout`、`BatchNorm` 会受 `model.train()` 和 `model.eval()` 影响。
- 适合构建固定网络结构。

`torch.nn.functional` 主要是函数式接口：

```python
F.relu
F.linear
F.conv2d
F.cross_entropy
F.dropout
F.softmax
```

特点：

- 不需要实例化。
- 不会被注册成模型层。
- 不会出现在 `print(model)` 的结构里。
- 更适合在 `forward()` 里写临时计算逻辑。
- 对于有参数的操作，需要自己传入参数，例如 `F.linear(x, weight, bias)`。

对于没有可学习参数、没有训练/测试状态的 ReLU，下面两种写法通常等价：

```python
class NetWithModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        return self.fc2(x)
```

```python
class NetWithFunctional(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.fc1(x)
        x = F.relu(x)
        return self.fc2(x)
```

实际建议：

- `Linear`、`Conv2d`、`BatchNorm` 这类有参数或状态的层，用 `nn.xxx`。
- `relu`、`softmax`、`cross_entropy` 这类临时操作，可以用 `F.xxx`。
- 如果要写进 `nn.Sequential`，用 `nn.ReLU()` 这类模块。
- 如果只是在 `forward()` 里临时激活，用 `F.relu(x)` 更简洁。

#### 1.2torch.cat语法

torch.cat 用来把多个张量沿着某一个维度拼接起来。

```python
torch.cat(tensors, dim=0)
#tensors: 要拼接的一组张量，通常写成 tuple 或 list
#dim: 沿着哪个维度拼接
#dim=0就是按行拼接，dim=1就是按列拼接

import torch

A = torch.tensor([[1, 2],
                  [3, 4]])

B = torch.tensor([[5, 6],
                  [7, 8]])
                  
torch.cat((A,B),dim=0)
#得到tensor([[1, 2],
#        [3, 4],
#        [5, 6],
#        [7, 8]])
torch.cat((A,B),dim=1)
#得到tensor([[1, 2, 5, 6],
#        [3, 4, 7, 8]])
```

#### 1.3reshape语法

reshape(-1,1)
-1表示这一维有pytorch自动推断
1表示这一维固定为一维

#### 1.4torch.randint语法

```python
torch.randint(high, size)#表示从0到high-1之间随机取证书，生成指定形状的张量
```
#### 1.4torch.stack语法

torch.stack会把这些一维张量堆成一个二维张量
### 2. 常用导入与设备选择

```python
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import ToTensor, Lambda
```

设备优先级一般可以写成：

```python
device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print(f"Using {device} device")
```

注意：模型和输入张量必须在同一个设备上。

```python
model = model.to(device)
X = X.to(device)
y = y.to(device)
```

### 3. Tensor 基础

#### 3.1 创建张量

通过 Python 数据创建：

```python
data = [[1, 2], [3, 4]]
x_data = torch.tensor(data)
```

通过 NumPy 创建：

```python
import numpy as np

np_array = np.array(data)
x_np = torch.from_numpy(np_array)
```

使用已有张量创建：

```python
x_ones = torch.ones_like(x_data)
x_rand = torch.rand_like(x_data, dtype=torch.float)
```

通过 shape 创建随机或常量张量：

```python
shape = (2, 3)
rand_tensor = torch.rand(shape)
ones_tensor = torch.ones(shape)
zeros_tensor = torch.zeros(shape)
```

#### 3.2 张量属性

```python
tensor = torch.rand(3, 4)

print(tensor.shape)   # 形状
print(tensor.dtype)   # 数据类型
print(tensor.device)  # 所在设备，默认是 cpu
```

#### 3.3 张量移动到 GPU / MPS

```python
tensor = torch.rand(3, 4)
tensor = tensor.to(device)
```

也可以创建时直接指定设备：

```python
tensor = torch.rand(3, 4, device=device)
```

#### 3.4 索引与切片

```python
tensor = torch.ones(4, 4)

print(tensor[0])      # 第一行
print(tensor[:, 0])   # 第一列
print(tensor[:, -1])  # 最后一列

tensor[:, 1] = 0      # 把第二列改成 0
```

#### 3.5 拼接张量

`torch.cat` 会沿已有维度拼接：

```python
t1 = torch.cat([tensor, tensor, tensor], dim=1)
```

- `dim=0`：按行方向拼接，行数增加。
- `dim=1`：按列方向拼接，列数增加。
- `torch.stack` 会新增一个维度，和 `cat` 不一样。

#### 3.6 常见运算

矩阵乘法：

```python
y1 = tensor @ tensor.T
y2 = tensor.matmul(tensor.T)
```

逐元素乘法：

```python
z1 = tensor * tensor
z2 = tensor.mul(tensor)
```

把单元素 tensor 转成 Python 数值：

```python
agg = tensor.sum()
agg_item = agg.item()
```

原地操作以 `_` 结尾，会直接修改原张量：

```python
tensor.add_(5)
```

#### 3.7 Tensor 和 NumPy 的转换

CPU 上的 tensor 和 NumPy array 可能共享内存，修改一边会影响另一边。

```python
t = torch.ones(5)
n = t.numpy()

t.add_(1)
print(t)
print(n)
```

```python
n = np.ones(5)
t = torch.from_numpy(n)

np.add(n, 1, out=n)
print(t)
print(n)
```

### 4. Dataset、DataLoader 与 Transforms

#### 4.1 Dataset 和 DataLoader 的分工

- `Dataset`：负责存储样本和标签，并定义如何按索引取出一个样本。
- `DataLoader`：把 `Dataset` 包装成可迭代对象，负责 batch、shuffle、多进程加载等训练常用逻辑。

加载 FashionMNIST：

```python
training_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=ToTensor(),
)

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=ToTensor(),
)
```

#### 4.2 DataLoader

```python
train_dataloader = DataLoader(training_data, batch_size=64, shuffle=True)
test_dataloader = DataLoader(test_data, batch_size=64, shuffle=False)
```

取出一个 batch：

```python
train_features, train_labels = next(iter(train_dataloader))

print(train_features.shape)  # [64, 1, 28, 28]
print(train_labels.shape)    # [64]
```

#### 4.3 自定义 Dataset

自定义数据集通常要实现三个方法：

- `__init__`：读取路径、标注文件、transform 等初始化信息。
- `__len__`：返回数据集大小。
- `__getitem__`：根据索引返回一个样本和标签。

```python
import os
import pandas as pd
from torchvision.io import read_image

class CustomImageDataset(Dataset):
    def __init__(self, annotations_file, img_dir, transform=None, target_transform=None):
        self.img_labels = pd.read_csv(annotations_file)
        self.img_dir = img_dir
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_labels.iloc[idx, 0])
        image = read_image(img_path)
        label = self.img_labels.iloc[idx, 1]

        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)

        return image, label
```

#### 4.4 Transforms

`transform` 用于处理特征，`target_transform` 用于处理标签。

`ToTensor()` 会把 PIL 图像或 NumPy array 转成 `FloatTensor`，并把像素值缩放到 `[0, 1]`。

```python
ds = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=ToTensor(),
)
```

`Lambda` 可以自定义转换逻辑，例如把整数标签转成 one-hot：

```python
target_transform = Lambda(
    lambda y: torch.zeros(10, dtype=torch.float).scatter_(
        dim=0,
        index=torch.tensor(y),
        value=1,
    )
)
```

注意：`nn.CrossEntropyLoss()` 默认期待标签是类别整数，例如 `0, 1, 2...`，通常不需要先转成 one-hot。

### 5. Autograd 自动微分

训练神经网络时，反向传播需要计算损失函数对参数的梯度。PyTorch 用 `torch.autograd` 自动记录计算图并计算梯度。

```python
x = torch.ones(5)
y = torch.zeros(3)

w = torch.randn(5, 3, requires_grad=True)
b = torch.randn(3, requires_grad=True)

z = torch.matmul(x, w) + b
loss = F.binary_cross_entropy_with_logits(z, y)
```

#### 5.1 requires_grad 和 grad_fn

- `requires_grad=True`：表示这个 tensor 需要被追踪梯度。
- `grad_fn`：记录当前 tensor 是由哪个操作得到的。
- 叶子参数的梯度会累积到 `.grad` 中。

```python
print(z.grad_fn)
print(loss.grad_fn)
```

#### 5.2 反向传播

```python
loss.backward()

print(w.grad)
print(b.grad)
```

梯度默认会累积，所以训练循环里要清空梯度：

```python
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

#### 5.3 禁用梯度跟踪

推理或评估时不需要计算梯度，可以使用：

```python
with torch.no_grad():
    z = torch.matmul(x, w) + b
```

也可以把某个 tensor 从计算图中分离：

```python
z_detached = z.detach()
```

常见用途：

- 推理时减少显存和计算开销。
- 冻结部分参数。
- 取出中间结果但不希望继续反传。

### 6. nn.Module 与模型构建

PyTorch 中的模型通常继承 `nn.Module`：

```python
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28 * 28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

model = NeuralNetwork().to(device)
```

调用模型时使用 `model(X)`，不要直接调用 `model.forward(X)`。

```python
X = torch.rand(1, 28, 28, device=device)
logits = model(X)
```

#### 6.1 常见层

`nn.Flatten()`：把每张图片从二维展平成一维，保留 batch 维度。

```python
input_image = torch.rand(3, 28, 28)
flatten = nn.Flatten()
flat_image = flatten(input_image)

print(flat_image.shape)  # [3, 784]
```

`nn.Linear()`：线性层，执行带权重和偏置的线性变换。

```python
layer1 = nn.Linear(in_features=28 * 28, out_features=20)
hidden1 = layer1(flat_image)
```

`nn.ReLU()`：非线性激活函数。

```python
hidden1 = nn.ReLU()(hidden1)
```

`nn.Sequential()`：按顺序组合多个层。

```python
seq_modules = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 20),
    nn.ReLU(),
    nn.Linear(20, 10),
)
```

`nn.Softmax(dim=1)`：把 logits 转成概率分布。

```python
softmax = nn.Softmax(dim=1)
pred_probab = softmax(logits)
y_pred = pred_probab.argmax(1)
```

注意：训练分类模型时，如果损失函数是 `nn.CrossEntropyLoss()`，通常直接传 logits，不需要手动先做 softmax。

#### 6.2 查看模型参数

```python
print(model)

for name, param in model.named_parameters():
    print(name, param.shape)
```

### 7. 训练循环与优化器

#### 7.1 超参数

```python
epochs = 5
batch_size = 64
learning_rate = 1e-3
```

- `epochs`：完整遍历训练集的次数。
- `batch_size`：每次参数更新前送入模型的样本数。
- `learning_rate`：每次更新参数的步长。

#### 7.2 损失函数

分类任务常用：

```python
loss_fn = nn.CrossEntropyLoss()
```

`CrossEntropyLoss` 会在内部组合 `LogSoftmax` 和 `NLLLoss`，输入通常是模型输出的 logits。

#### 7.3 优化器

```python
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
```

优化器负责根据梯度更新参数。常见优化器还有 `Adam`、`RMSprop` 等。

#### 7.4 标准训练与测试循环

```python
def train_loop(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()

    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        pred = model(X)
        loss = loss_fn(pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch % 100 == 0:
            loss_value = loss.item()
            current = batch * len(X)
            print(f"loss: {loss_value:>7f} [{current:>5d}/{size:>5d}]")
```

```python
def test_loop(dataloader, model, loss_fn):
    model.eval()
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss = 0
    correct = 0

    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()

    test_loss /= num_batches
    correct /= size

    print(f"Test Error: Accuracy: {(100 * correct):>0.1f}%, Avg loss: {test_loss:>8f}")
```

完整训练：

```python
for t in range(epochs):
    print(f"Epoch {t + 1}\n------------------")
    train_loop(train_dataloader, model, loss_fn, optimizer)
    test_loop(test_dataloader, model, loss_fn)

print("Done!")
```

### 8. 保存和加载模型

#### 8.1 推荐方式：保存权重 state_dict

```python
import torchvision.models as models

model = models.vgg16(weights="IMAGENET1K_V1")
torch.save(model.state_dict(), "model_weights.pth")
```

加载时要先创建相同结构的模型，再加载权重：

```python
model = models.vgg16(weights=None)
model.load_state_dict(torch.load("model_weights.pth"))
model.eval()
```

推理前调用 `model.eval()`，否则 `Dropout` 和 `BatchNorm` 等层可能保持训练行为，导致结果不稳定。

#### 8.2 保存完整模型

```python
torch.save(model, "model.pth")
model = torch.load("model.pth")
```

这种方式简单，但依赖原来的类定义和代码环境。实际项目里更推荐保存 `state_dict()`。

#### 8.3 保存普通张量

```python
x = torch.arange(4)
torch.save(x, "x-file")

x2 = torch.load("x-file")
```

### 9. 层、块与参数管理

#### 9.1 自定义块

`nn.Sequential` 是一种特殊的 `nn.Module`。也可以自己继承 `nn.Module` 定义块：

```python
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(20, 256)
        self.out = nn.Linear(256, 10)

    def forward(self, X):
        return self.out(F.relu(self.hidden(X)))
```

#### 9.2 自定义顺序块

```python
class MySequential(nn.Module):
    def __init__(self, *args):
        super().__init__()
        for idx, block in enumerate(args):
            self.add_module(str(idx), block)

    def forward(self, X):
        for block in self._modules.values():
            X = block(X)
        return X
```

使用：

```python
net = MySequential(
    nn.Linear(20, 256),
    nn.ReLU(),
    nn.Linear(256, 10),
)
```

#### 9.3 forward 里可以写普通 Python 控制流

```python
class FixedHiddenMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.rand_weight = torch.rand((20, 20), requires_grad=False)
        self.linear = nn.Linear(20, 20)

    def forward(self, X):
        X = self.linear(X)
        X = F.relu(torch.mm(X, self.rand_weight) + 1)
        X = self.linear(X)

        while X.abs().sum() > 1:
            X /= 2

        return X.sum()
```

#### 9.4 参数访问

```python
net = nn.Sequential(
    nn.Linear(4, 8),
    nn.ReLU(),
    nn.Linear(8, 1),
)

print(net[2].state_dict())
print(net[2].bias)
print(net[2].bias.data)
```

一次性访问所有参数：

```python
for name, param in net.named_parameters():
    print(name, param.shape)
```

通过 `state_dict()` 访问：

```python
net.state_dict()["2.bias"].data
```

#### 9.5 参数初始化

```python
def init_normal(m):
    if type(m) == nn.Linear:
        nn.init.normal_(m.weight, mean=0, std=0.01)
        nn.init.zeros_(m.bias)

net.apply(init_normal)
```

```python
def init_constant(m):
    if type(m) == nn.Linear:
        nn.init.constant_(m.weight, 1)
        nn.init.zeros_(m.bias)

net.apply(init_constant)
```

Xavier 初始化：

```python
def xavier(m):
    if type(m) == nn.Linear:
        nn.init.xavier_uniform_(m.weight)

net.apply(xavier)
```

#### 9.6 参数共享

同一个层对象可以被多个位置复用，此时它们共享同一组参数：

```python
shared = nn.Linear(8, 8)

net = nn.Sequential(
    nn.Linear(4, 8),
    shared,
    nn.ReLU(),
    shared,
)
```

`net[1]` 和 `net[3]` 指向同一个 `shared` 层，因此权重是同一份。

### 10. 自定义层

#### 10.1 不带参数的层

```python
class CenteredLayer(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, X):
        return X - X.mean()

layer = CenteredLayer()
```

#### 10.2 带参数的层

如果一个 tensor 需要作为模型参数被训练，要用 `nn.Parameter` 包装。

```python
class MyLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.rand(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, X):
        linear = F.linear(X, self.weight, self.bias)
        return F.relu(linear)

dense = MyLinear(5, 3)
dense(torch.rand(2, 5))
```

### 11. 初学者常见检查清单

- 训练时用 `model.train()`，评估或推理时用 `model.eval()`。
- 推理时包一层 `with torch.no_grad():`。
- 每次反向传播前先 `optimizer.zero_grad()`，否则梯度会累积。
- `CrossEntropyLoss` 输入 logits，标签一般是类别整数，不是 one-hot。
- 模型和数据要放在同一个设备上。
- 不要直接调用 `model.forward(X)`，使用 `model(X)`。
- 原地操作如 `add_()` 会修改原 tensor，涉及 autograd 时要谨慎。
- 保存模型时优先保存 `state_dict()`，加载后记得 `eval()`。



# 多层感知机


## 权重衰退
![[Pasted image 20260520161932.png]]
![[Pasted image 20260520162019.png]]
![[Pasted image 20260520162224.png]]
![[Pasted image 20260520162318.png]]

[~/工作/CS基础/Pytorch学习/pytorch/chapter_multilayer-perceptrons/weight-decay.ipynb](file://~/%E5%B7%A5%E4%BD%9C/CS%E5%9F%BA%E7%A1%80/Pytorch%E5%AD%A6%E4%B9%A0/pytorch/chapter_multilayer-perceptrons/weight-decay.ipynb)
## 丢弃法
![[Pasted image 20260520164110.png]]
![[Pasted image 20260520164236.png]]
![[Pasted image 20260520164321.png]]
![[Pasted image 20260520164409.png]]
![[Pasted image 20260520164612.png]]

## 数值稳定性
![[Pasted image 20260520165913.png]]
h都是向量，做了太多次的矩阵乘法
![[Pasted image 20260520170011.png]]
![[Pasted image 20260520170115.png]]
![[Pasted image 20260520170215.png]]
![[Pasted image 20260520170238.png]]
![[Pasted image 20260520170406.png]]
![[Pasted image 20260520170451.png]]
![[Pasted image 20260520170504.png]]
![[Pasted image 20260520170550.png]]
## 模型初始化和激活函数
![[Pasted image 20260520170801.png]]
![[Pasted image 20260520171135.png]]
![[Pasted image 20260520171258.png]]
![[Pasted image 20260520171426.png]]
![[Pasted image 20260520171521.png]]
![[Pasted image 20260520172021.png]]
![[Pasted image 20260520172124.png]]
![[Pasted image 20260520172240.png]]
![[Pasted image 20260520172334.png]]
![[Pasted image 20260520172421.png]]

合理的权重初始值和激活函数的选取可以提升数值稳定性# 卷积
