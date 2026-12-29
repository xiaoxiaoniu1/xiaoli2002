# NumPy 与 PyTorch · 一次形状错误能让损失悄悄变大

[[01-课程与知识笔记/04-大模型与Agent/01-数学与深度学习基础/00-知识地图|知识地图]]　·　[[01-课程与知识笔记/04-大模型与Agent/01-数学与深度学习基础/01-数学基础|上篇 · 数学基础]]　·　[[01-课程与知识笔记/04-大模型与Agent/01-数学与深度学习基础/03-自动微分与反向传播|下篇 · 自动微分与反向传播]]

两条样本，预测值分别是 2 和 5，目标也恰好是 2 和 5。为什么均方误差可能等于 4.5？

先看两个对象的形状。`[2,1]` 是两行一列，`[2]` 在广播对齐时相当于一行两列。相减产生一个方阵。

```text
                    目标 [2, 5]
预测 [[2],             0   -3
      [5]]             3    0

正确比较只要对角线。把整个矩阵平方取均值却得到 18 / 4。
```

## 给每一维命名

标量没有轴。向量 `[D]` 只有一个轴，转置它不会得到列矩阵。图像常写 `[B,C,H,W]`，文本嵌入常写 `[B,T,D]`。一个 `[3,4]` 的矩阵可以是三个样本各四个特征，也可以是三类各四个权重。形状相同只说明元素排列相容。

广播从最右侧对齐。长度相同或其中一个为 1 时可扩展，缺失的前导维当作 1。`[B,T,D]+[D]` 给每个位置加同一条偏置。若要按样本缩放，`[B]` 应先改成 `[B,1,1]`。当 $B=D$ 时，错误的写法甚至不会报错。

```python
import numpy as np
import torch

a = np.array([2, 5], dtype=np.float32)
target = torch.from_numpy(a)
pred = torch.tensor([[2.], [5.]])
diff = pred - target
print(diff, diff.square().mean().item())
assert diff.shape == (2, 2)
assert (pred - target.reshape(-1, 1)).abs().sum().item() == 0

x = torch.arange(12).reshape(2, 2, 3)
print(x[0, 1], x[:, 1:2, :].shape)
assert x.transpose(1, 2).shape == x.reshape(2, 3, 2).shape
assert not torch.equal(x.transpose(1, 2), x.reshape(2, 3, 2))
a[0] = 9
assert target[0].item() == 9
```

### 原来记的 reshape(-1, 1) 如何读

`-1` 让框架从元素总数推断这条轴的长度，`1` 指定另一轴只有一列。若原来是 `[4,3]`，结果为 `[12,1]`，样本边界已经消失。若要保留第一维，写 `x.reshape(x.shape[0], -1)`。

上例中第一张矩阵是 `[[0,1,2],[3,4,5]]`。转置后第一行是 `[0,3]`，直接改形状后却是 `[0,1]`。**交换轴用 transpose 或 permute**。非连续张量调用 `view` 可能失败，`reshape` 在需要时可以复制。不要根据形状推断是否共享内存。上例最后两行还说明，CPU 上 `from_numpy` 能与兼容数组共享底层存储，想要独立副本可用 `clone()`。

## cat 把现有的轴接长，stack 新增一条轴

```python
import torch
torch.manual_seed(0)

a = torch.tensor([[1, 2], [3, 4]])
b = torch.tensor([[5, 6], [7, 8]])
assert torch.cat((a, b), dim=0).shape == (4, 2)
assert torch.cat((a, b), dim=1).tolist() == [[1, 2, 5, 6], [3, 4, 7, 8]]
assert torch.stack((a, b), dim=0).shape == (2, 2, 2)
print(torch.stack((a, b), dim=1)[0])
ids = torch.randint(10, (3, 4))
assert ids.min() >= 0 and ids.max() < 10
```

两条同样长的句子分别是 `[T]`，拼批用 `stack` 得到 `[2,T]`。同一句的两个片段长为 3 和 4，拼接用 `cat` 得到 `[7]`。`randint(10, (3,4))` 按指定形状生成整数，右边界 10 不会被取到。

## 让 dtype 和 device 一起参与检查

- `x * y` 按元素乘，`x @ y` 做矩阵乘。后者的最后两条轴承担矩阵运算，前面的批次轴可以广播。
- 从 NumPy 读取的浮点特征可能是 `float64`，模型权重常为 `float32`。先查看 `x.shape, x.dtype, x.device`。类别索引一般保持 `long`。
- `x.to(device)` 的结果要接住。需要把跟踪梯度的张量交给 NumPy 时，常用 `x.detach().cpu().numpy()`。若外部代码会原地修改，再加 `.copy()`。

> [!question]- 批大小恰好是 1，为什么不直接用 squeeze() 消除多余维？
> `[1,1]` 会变成零维标量，连批次轴也没了。只去掉最后一个单例轴可写 `squeeze(-1)`，得到 `[1]`。

查表可看 [NumPy 广播规则](https://numpy.org/doc/stable/user/basics.broadcasting.html)与 [PyTorch 张量教程](https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html)。

