

# Motivating question

## Question1 :在 15 万亿个 token 上，使用 1024 张 H100 显卡，训练一个 700 亿参数的密集型 Transformer 模型需要多久？

首先计算训练所需的总浮点运算次数（FLOPs）：

total_flops = 6 * 70e9 * 15e12 # @inspect total_flops

计算公式是：**6 * 参数量 * token 数量**，这个公式是怎么来的呢？这是下面计算要得到的

接着可以查看 H100 的每秒浮点运算次数（FLOP/s）：

assert h100_flop_per_sec == 1979e12 / 2

MFU，这是我们稍后会讨论的内容，我们先将其设为 0.5：

mfu = 0.5

然后你可以查看在此特定 MFU 下，你的硬件每天所能提供的浮点运算次数，也就是 1024 张 H100 一天的性能：

flops_per_day = h100_flop_per_sec * mfu * 1024 * 60 * 60 * 24 

接着你只需要用训练模型所需的总浮点运算次数除以你每天能获得的浮点运算次数就能估算训练时长，大约是 144 天：

days = total_flops / flops_per_day

这是非常简单的计算，稍后我们将更详细地探讨这些数字的来源，特别是 **6 * 参数量 * token 数量** 是怎么得来的

## **Question 2**：如果你不采取什么特别的优化手段，使用 AdamW 优化器，你能在 8 张 H100 上训练的最大模型是多大？

H100 有 80GB 的 HBM 显存：

h100_bytes = 80e9

每个参数需要 16 字节，包括权重、梯度和优化器状态，我们稍后会详细解释这个数字是怎么来的：

bytes_per_parameter = 4 + 4 + (4 + 4) # parameters, gradients, optimizer state

参数数量基本上就是总显存量除以每个参数所需要的字节数，这样算下来大约是 400 亿参数：

num_parameters = (h100_bytes * 8) / bytes_per_parameter

这只是一个非常粗略的计算，因为它没有考虑激活值，而激活值取决于 batch size 和 sequence length，这部分我们不会细讲，但这对于作业 1 会非常重要

这可能是大家不太习惯做的事情，大家通常只是实现一个模型、训练它，然后看结果，但请记住，效率是关键。要做到高效，你必须清楚地知道你实际消耗了多少资源，因为当这些数字很大时，它们直接就变成了成本，而你肯定希望这笔费用越低越好，所以我们后面会更详细地讨论这些数字是如何得出的

# Memory accounting

先从内存核算（memory accounting）开始讲，然后再讲计算核算（compute accounting），我们将自上而下地逐步讲解

## Tensors basic

最好的起点是张量，**张量是深度学习中存储一切的基础构建块，包括：参数、梯度、优化器状态、 [数据](https://blog.csdn.net/qq_40672115/article/details/151921574#)、激活值等等**，你可以阅读很多关于它们的文档资料[[PyTorch docs on tensors]](https://docs.pytorch.org/docs/stable/tensors.html)

你可能对如何创建张量非常熟悉了，这里有很多种创建张量的方式：

```python
x = torch.tensor([[1., 2, 3], [4, 5, 6]])  # @inspect x
x = torch.zeros(4, 8)  # 4x8 matrix of all zeros @inspect x
x = torch.ones(4, 8)  # 4x8 matrix of all ones @inspect x
x = torch.randn(4, 8)  # 4x8 matrix of iid Normal(0, 1) 

```

如果需要，也可以对张量使用一些特殊的初始化方法：

```python
x = torch.empty(4, 8)  # 4x8 matrix of uninitialized values @inspect x
nn.init.trunc_normal_(x, mean=0, std=1, a=-2, b=2) 

```

## Tensors memory

接下来我们来聊聊内存以及张量会占用多少内存，我们可能感兴趣的是每个张量都是浮点数，表示浮点数的方式有很多种，默认是 float32

### **float32**

![[Pasted image 20260828170501.png]]

float32 有 32 位，其中 1 位用于符号位，8 位用于指数位，23 位用于尾数位，如上图所示。指数位提供了动态范围，而尾数位提供了不同的数值精度。

32 位 IEEE 754 单精度浮点数，4 字节，约 7 位十进制有效数字。

**8 bit 是用来存储“100”这个指数的二进制编码的**，而不是说指数最大只能等于 8。
![[Pasted image 20260828171011.png]]
float32 也被称为 FP32 或 单精度，这是计算领域的黄金标准，当然也有些人将 float32 称为全精度

我们来看看内存占用，内存占用计算非常简单，它取决于张量中元素的数量以及每个元素的数据类型：

```python
def get_memory_usage(x: torch.Tensor):
    return x.numel() * x.element_size()

x = torch.zeros(4, 8)  # @inspect x
assert x.dtype == torch.float32  # Default type
assert x.numel() == 4 * 8
assert x.element_size() == 4  # Float is 4 bytes
assert get_memory_usage(x) == 4 * 8 * 4  # 128 bytes

```

如果你创建一个 4x8 矩阵的 torch 张量，默认情况下，它会给你一个 float32 类型。矩阵大小是 4x8，元素数量是 32，每个元素大小是 4 个字节，**内存用量就是元素个数乘以每个元素的大小**，这样你就会得到 128 字节

为了给大家一点直观感受，我们拿 GPT-3 前馈层中的一个矩阵来举例：

```python
assert get_memory_usage(torch.empty(12288 * 4, 12288)) == 2304 * 1024 * 1024  # 2.3 GB

```
结果是 2.3GB 大小，这还只是一个矩阵，所以如果我们采用默认的 float32 类型的话，这些矩阵占用的内存会变得非常大

所以很自然地，你会想把它们弄小点，以便使用更少的内存，而且事实证明如果你把它们弄小点，它们运行起来也会很快

所以另一种表示方式叫做 float16

### float16

![[Pasted image 20260828174006.png]]

正如它的名字所示，它是 16 位的，其中指数部分从 8 位缩减到 5 位，小数部分从 23 位缩减到 10 位，它也被称为 **半精度**，它能把内存用量减少一半

```python
x = torch.zeros(4, 8, dtype=torch.float16)  # @inspect x
assert x.element_size() == 2
#也就是说一个元素现在是2字节
```

这都很好，只是 float16 的动态范围不太理想：

```python
x = torch.tensor([1e-8], dtype=torch.float16)  # @inspect x
assert x == 0  # Underflow!

```

举个例子，如果你试图用 float16 来表示 1e-8 这样的数，它基本上会发生下溢，四舍五入变为 0，所以 float16 不太适合表示非常小的数，事实上，也不适合表示非常大的数

所以如果你用 float16 训练小模型可能问题不大，但对于大模型，当你有很多矩阵时就可能出现不稳定、下溢或上溢，然后就会出问题

不过有一件比较好的事情，那就是出现了另一种浮点数表示方式叫做 bfloat16（Brain Floating Point）

### bfloat16

![[Pasted image 20260828174151.png]]

bfloat16 诞生于 2018 年，由 Google 开发，目的是解决深度学习中的一个问题。我们实际上更看重动态范围，而不是这个小数部分的精度，所以 bfloat16 给指数部分分配了更多位，而给小数部分分配了更少位

它具有与 floa16 相同的内存占用，且拥有 FP32 的动态范围，听起来非常不错，但实际上，问题在于 resolution 它由小数部分决定，表现会比较差，但这对于深度学习来说没那么重要

现在，如果你尝试用 1e-8 和 BF16 创建一个张量，那么你会得到一个非零的值：

```python
x = torch.tensor([1e-8], dtype=torch.bfloat16)  # @inspect x
assert x != 0  # No underflow!

```

可以深入了解更多的细节，查看所有不同浮点运算的实际完整规格：
```python
float32_info = torch.finfo(torch.float32)  # @inspect float32_info
float16_info = torch.finfo(torch.float16)  # @inspect float16_info
bfloat16_info = torch.finfo(torch.bfloat16)  # @inspect bfloat16_info

```

所以 BF16 基本上是你通常会用来进行计算的，因为它对于计算来说已经足够好了。但结果发现，对于存储优化器状态和权重参数，你仍然需要 FP32，否则你的训练会变得不稳定

现在我们有了一种叫做 FP8 的格式

### fp8

![[Pasted image 20260828174330.png]]

这是由 NVIDIA 在 2022 年开发的，如上图所示，它有两种变体，取决于你想要更高的分辨率还是更大的动态范围，FP8 在 H100 上支持，但它在上一代产品上并不真正可用

从宏观上看，使用 FP32 进行训练是我们通常会做的，它相对稳定，但它需要更多内存。你也可以使用 FP8 或 BF16，但可能会出现一些数值不稳定的情形，总的来说，目前你大概率不会想在深度学习中使用 float16

你可以通过查看你 pipeline 中的特定环节来变得更加精细化，无论是前向传播、反向传播、优化器还是梯度累积，并真正弄清楚在这些特定环节你需要多低的精度，这就涉及到了混合精度训练

例如，有些人喜欢对注意力机制使用 float32 以确保它不会出错，而对于涉及矩阵乘法的简单前向传播，使用 BF16 是没问题的

# Compute accounting

刚才讲的是内存，现在我们来谈谈计算

## tensors on gpus

计算能力显然取决于你的硬件是什么，默认情况下，张量是存储在 CPU 里面的：

```python
x = torch.zeros(32, 32)
assert x.device == torch.device("cpu")

```

例如，如果你只是在 PyTorch 里面写 x = torch.zeros(32, 32)，那么它就会被放到你的 CPU 上，存储在你的 CPU 内存里。当然这不太好，因为如果你不使用 GPU 的话，你的速度会慢好几个数量级

所以你需要在 PyTorch 中明确指定，要把 数据移到 GPU 上：
![[Pasted image 20260828174601.png]]

上图展示了这一过程，图示左边是一个 CPU，它有内存（RAM），数据必须从这里移动到右边的 GPU 上，数据传输是有成本的，需要花费一些时间

所以无论何时你在 PyTorch 中定义一个张量时，你应该始终记住：它当前位于哪里？是位于 CPU 上还是 GPU 上？因为仅仅看变量名或代码本身，你并不总是能确定，如果你想谨慎地处理计算和数据移动，你就真的需要知道它在哪里

你可以做一些事情，比如在代码的各个位置上通过断言（`assert`）来检查它在哪里，确保它在正确的位置，符合你的预期

我们可以通过如下代码来获取你的 GPU 硬件信息：

```python
import torch

num_gpus = torch.cuda.device_count()  # @inspect num_gpus
for i in range(num_gpus):
    properties = torch.cuda.get_device_properties(i)  # @inspect properties

memory_allocated = torch.cuda.memory_allocated()  # @inspect memory_allocated

```

请记住我们默认创建的张量 `x` 是在 CPU 上的，你可以通过 `to()` 这个 PyTorch 的通用函数来移动它：

```python
z = torch.zeros(32, 32, device="cuda:0")
```

如果一切顺利的话，我们还可以查看分配显存前后的情况：

```python
new_memory_allocated = torch.cuda.memory_allocated()  # @inspect new_memory_allocated
memory_used = new_memory_allocated - memory_allocated  # @inspect memory_used
assert memory_used == 2 * (32 * 32 * 4)  # 2 32x32 matrices of 4-byte floats

```

前后差异应该正好是两个 32x32 的浮点矩阵，矩阵中的每个元素占 4 个字节，所以结果是 8192

## tensor operations

OK，现在你的张量已经在 GPU 上了，接下来做什么呢？接下来很多操作是你完成第一次作业时会需要的，并且在深度学习应用中非常普遍

**大多数张量都是通过对其他张量执行操作来创建的，每个操作都会产生一定的内存和计算开销**，我们要确保理解这一点

### tensor storage

那么首先来思考张量在 PyTorch 中到底是什么呢？**张量是一个数学对象，而在 PyTorch 中，它们实际上是指向已分配内存的一些指针**


![[Pasted image 20260828174857.png]]

```python
x = torch.tensor([
    [0., 1, 2, 3],
    [4, 5, 6, 7],
    [8, 9, 10, 11],
    [12, 13, 14, 15],
])
```

如上图所示，假设你有一个 4x4 的矩阵，它在内存中实际看起来像是一个一维长数组，而张量对象本身拥有的是元 [数据](https://blog.csdn.net/qq_40672115/article/details/151921574#)，这些元数据指定了如何在数组中找到特定的地址

在当前示例中这些元数据是两个数字（两个步长），每个维度一个步长（stride），或者说，张量每个维度对应一个数字。在本例中，因为有两个维度所以对应步长 0 和步长 1 即 `strides[0]` 和 `strides[1]`

```python
assert x.stride(0) == 4
```

`strides[0]` 指的是，如果你在维度 0 要移动到下一行，也就是增加该维度的索引，你需要跳过 4 个元素，所以步长 0 即 `strides[0]` 是 4

```python
assert x.stride(1) == 1
```

而要移动到下一列，你仅需要跳过 1 个元素，也就是步长 1 即 `strides[1]` 是 1

```python
r, c = 1, 2
index = r * x.stride(0) + c * x.stride(1)  # @inspect index
assert index == 6
```

有了这些信息，要找到一个元素，例如索引为 `(1,2)` 的元素，**只需要将各维度索引与对应步长相乘并相加就能得到它在数组中的索引**，这里是 6

这基本上就是张量的底层机制，这点非常重要，因为你可以让多个张量共享同一块存储空间

### tensor slicing

假设现在你有一个 2 行 3 列的矩阵，如下所示：

```python
x = torch.tensor([[1., 2, 3], [4, 5, 6]])  # @inspect x
```

张量的很多操作实际上并不会创建一个新的张量，它们只会创建一个不同的视图，而不会进行复制，所以你必须确保你了解张量修改带来的影响

如果你开始修改一个张量，这会导致另一个张量也发生修改，举个例子：

```python
def same_storage(x: torch.Tensor, y: torch.Tensor):
    return x.untyped_storage().data_ptr() == y.untyped_storage().data_ptr()

y = x[0]  # @inspect y
assert torch.equal(y, torch.tensor([1., 2, 3]))
assert same_storage(x, y)
```

如果你只获取 `x` 的第 1 行，并将它赋给张量 `y`，并通过 `same_storage` 函数来判断查看底层存储的两个张量是否共享同一块内存空间。答案是同一块，所以 `x[0]` 这个操作可能不会复制张量，它只是创建了一个视图

```python
y = x[:, 1]  # @inspect y
assert torch.equal(y, torch.tensor([2, 5]))
assert same_storage(x, y)
```

同样也可以获取第1列，也不会复制张量

```python
y = x.view(3, 2)  # @inspect y
assert torch.equal(y, torch.tensor([[1, 2], [3, 4], [5, 6]]))
assert same_storage(x, y)
```

你还可以调用 `view` 函数，它可以接受任何张量，并根据不同的维度来查看它，一个 2 行 3 列的张量可以被视为一个 3 行 2 列的张量，它也不会改变数据或进行任何复制

```python
y = x.transpose(1, 0)  # @inspect y
assert torch.equal(y, torch.tensor([[1, 4], [2, 5], [3, 6]]))
assert same_storage(x, y)
```

你可以进行转置操作，这也不会复制数据

```python
x[0][0] = 100  # @inspect x, @inspect y
assert y[0][0] == 100
```

就像我们之前说的，如果你开始修改 `x`，那么 `y` 实际上也会随之被修改，因为 `x` 和 `y` 都是指向同一块底层存储空间的指针

```python
x = torch.tensor([[1., 2, 3], [4, 5, 6]])  # @inspect x
y = x.transpose(1, 0)  # @inspect y
assert not y.is_contiguous()
try:
    y.view(2, 3)
    assert False
except RuntimeError as e:
    assert "view size is not compatible with input tensor's size and stride" in str(e)
```

需要注意的是，有些视图是连续的，这意味着如果你遍历这个张量就像只是平滑地遍历存储中的一维数组一样。而有些视图则不是连续的，特别是如果你对它进行转置（仅仅交换访问的步长，并没有真正在数据层面进行转置）后，如果你遍历这个张量会发现它其实是跳跃访问的（转置后原先的 strides[0] 变成了 strides[1]）

如果你有一个非连续的张量 y，并且你试图以不同方式进一步创建其视图，这是行不通的

![[Pasted image 20260828180523.png]]

也就是说转置之后pytorch并没有真的把内存改成

```python
[1] [4] [2] [5] [3] [6]
#仍是
[1] [2] [3] [4] [5] [6]
```

只是y换了一种访问方式

![[Pasted image 20260828180511.png]]

```python
y = x.transpose(1, 0).contiguous().view(2, 3)  # @inspect y
assert not same_storage(x, y)
text("Views are free, copying take both (additional) memory and compute.")

```

所以在某些情况下，如果你有一个非连续的张量，你可以先把它变成连续的，然后你就可以应用任何你想要的视图操作了。在这种情况下，x 和 y 将不会再具有相同的存储空间，因为在这种情况下，让它连续的这个操作（.contiguous()）会创建一个新的副本

这是关于 tensor slice 切片相关的内容，要注意的是张量视图并不是真正的一个新副本，所以尽管使用它们，定义不同的视图变量可以让你的代码可读性更好，并且它们不会分配任何内存，但请记住 contiguous 或 reshape 等操作可能会创建一个新的副本

### tensor elementwise

下面一些操作会创建新的张量：

```python
x = torch.tensor([1, 4, 9])
assert torch.equal(x.pow(2), torch.tensor([1, 16, 81]))
assert torch.equal(x.sqrt(), torch.tensor([1, 2, 3]))
assert torch.equal(x.rsqrt(), torch.tensor([1, 1 / 2, 1 / 3]))  # i -> 1/sqrt(x_i)

assert torch.equal(x + x, torch.tensor([2, 8, 18]))
assert torch.equal(x * 2, torch.tensor([2, 8, 18]))
assert torch.equal(x / 0.5, torch.tensor([2, 8, 18]))
```

特别是逐元素操作（element-wise）显然都会创建新的张量，因为你需要找个别的地方来存放这个新值

```python
x = torch.ones(3, 3).triu()  # @inspect x
assert torch.equal(x, torch.tensor([
    [1, 1, 1],
    [0, 1, 1],
    [0, 0, 1]],
))
```

### tensor matmul

接下来我们来聊聊矩阵乘法，深度学习的核心就是矩阵乘法

当你拿一个 16x32 的矩阵乘以一个 32x2 的矩阵时，你会得到一个 16x2 的矩阵

![[Pasted image 20260828185823.png]]

但通常来说，当我们在做机器学习应用时，所有操作你都会想在一个 batch 中完成，对于语言模型来说，这通常意味着对于 batch 中的每个序列，你都会想做点什么

```python
x = torch.ones(4, 8, 16, 32)
w = torch.ones(32, 2)
y = x @ w
assert y.size() == torch.Size([4, 8, 16, 2])
```

一般来说，你不会只有一个矩阵，而是会有一个张量（x），它维度通常是 batch，sequence，然后是你想要处理的任何内容。在这种情况下，w 是你 数据集中每个 token 对应的一个矩阵。当你拿这个四维张量和这个矩阵相乘时，实际发生的情况是对于每个批次、每次序列、每个 token，你都在进行两个矩阵的乘法，结果是你会为前两个维度中的每一个得到一个结果矩阵

## tensor einops

### einops motivation

```python
x = torch.ones(2, 2, 3)  # batch, sequence, hidden  @inspect x
y = torch.ones(2, 2, 3)  # batch, sequence, hidden  @inspect y
z = x @ y.transpose(-2, -1)  # batch, sequence, sequence  @inspect z
```

在 PyTorch 中，你会定义一些张量，然后看到上面这样的操作，`z` 的计算是 `x` 和 `y.transpose(-2, -1)` 做 **batch matmul**，也就是对每个 batch 做 `2x3 @ 3x2`，最终得到的 shape 是 `2x2x2`

其中 `y.transpose(-2, -1)` 中 `-` 表示反向索引，但这真的很容易弄错，如果你做得好，会写很多注释，但是这样一来注释可能会和代码脱节，然后在调试时遇到麻烦，所以这里的解决方案是使用 Einops

这是受到爱因斯坦求和标记法的启发，而这个想法是，**在操作张量时我们只需命名张量的所有维度，而不像以前那样本质上只依赖于索引**

###  jaxtyping basics

有一个叫做 Jaxtyping 的库它能在类型中指定维度：

```python
x = torch.ones(2, 2, 1, 3)  # batch seq heads hidden  @inspect x
```

通常在 pytorch 中，你只需要写你的代码，然后注释 `x` 的维度是 `[batch, seq, heads, hidden]`

```python
x: Float[torch.Tensor, "batch seq heads hidden"] = torch.ones(2, 2, 1, 3)  # @inspect x
```

但如果你使用 jaxtyping 就会有上面这种表示法，你用字符串的形式写下维度 `"batch seq heads hidden"`，这是一种稍微更自然的文档记录方式

### einops einsum

Einsum 基本上就是加了 “料” 的矩阵乘法，它的可读性更好，这里有个例子：

```python
x: Float[torch.Tensor, "batch seq1 hidden"] = torch.ones(2, 3, 4)  # @inspect x
y: Float[torch.Tensor, "batch seq2 hidden"] = torch.ones(2, 3, 4)  # @inspect y
```

我们定义了两个张量，每个张量有 3 个维度，分别代表 batch、seq、hidden，我们原来是通过如下的方式进行的 batch matmul：

```python
z = x @ y.transpose(-2, -1)  # batch, sequence, sequence  @inspect z
```

现在采取的替代方法是：

```python
z = einsum(x, y, "batch seq1 hidden, batch seq2 hidden -> batch seq1 seq2")  # @inspect z
```

你可以先写下这两个张量各个维度的名称，例如 batch seq1 hidden, batch seq2 hidden，然后写下哪些维度应该出现在输出结果中，例如 batch seq1 seq2，注意这里并没有写隐藏层维度 hidden，任何未在输出结果中命名的维度都会被求和

一旦你习惯了这种方法，它会非常有用，如果你是第一次看到这种方法，它可能看起来比较奇怪，但相信我，一旦你习惯了它，会比 (-2, -1) 这种方式更好

如果你更灵活，还可以使用 ... 来表示对任意数量的维度进行广播：

```python
z = einsum(x, y, "... seq1 hidden, ... seq2 hidden -> ... seq1 seq2")  # @inspect z
```

在这种情况下，我们可以用 `...` 代替写 batch 维度

### einops reduce

我们接着来看看 reduce 操作

reduce 操作只作用于一个张量，它会对张量的一个或多个维度进行聚合：

```python
x: Float[torch.Tensor, "batch seq hidden"] = torch.ones(2, 3, 4)  # @inspect x
```

如果你需要对张量 `x` 的最后一个维度求和，以前的方式你可能会使用 `mean`：

```python
y = x.mean(dim=-1)  # @inspect y
```

现在我们可以使用reduce：

```python
y = reduce(x, "... hidden -> ...", "sum")  # @inspect y
```

### einops rearrange

关于 einops 的最后一个例子可能是，有时在一个张量中，一个维度实际上代表多个维度，并且你想解包它，然后操作其中一个，再把它打包回去

```python
x: Float[torch.Tensor, "batch seq total_hidden"] = torch.ones(2, 3, 8)  # @inspect x

```

在这种情况下，假设你有 batch、seq 和 8 维的 total_hidden 三个维度，而 8 维度的 total_hidden 向量实际上是一个 `heads * hidden1` 即头数乘以某个隐藏层维度的展平表示

然后你有一个向量需要对那个隐藏维度进行操作：

```python
w: Float[torch.Tensor, "hidden1 hidden2"] = torch.ones(4, 4)
```

你可以使用 einops 非常优雅地做到这一点，通过调用 `rearrange` 函数：

```python
x = rearrange(x, "... (heads hidden1) -> ... heads hidden1", heads=2)  # @inspect x
```

你可以回想一下我们之前看过 view，它有点像 view，只不过是一个更花哨的版本，它基本上访问的是相同的 [数据](https://blog.csdn.net/qq_40672115/article/details/151921574#)，但方式不同。在这里实际上要把 `(heads hidden1)` 这个维度给它分解成两个维度，并且你必须在这里指定头数，因为有多种方式可以将一个数字分成两个

```python
x = einsum(x, w, "... hidden1, hidden1 hidden2 -> ... hidden2")  # @inspect x
x = rearrange(x, "... heads hidden2 -> ... (heads hidden2)")  # @inspect x
```

对于给定的 x，你可以使用 einsum 执行你的转换，... hidden 1 对应于 x，hidden1 hidden2 对应于 w。并且你还可以 rearrange 回来，这正是分解操作的逆过程，也就是说你有两个维度现在需要把它们组合成一个，这就是一个展平操作，在确保其他维度保持不变的情况下进行的

## tensor operation flops

现在我们来谈谈张量操作的计算成本，我们上面介绍了一系列张量操作，它们的成本是多少呢？

张量操作本质上是浮点操作，而浮点操作（floating-point operation，FLOP）是指任何涉及浮点数的运算，比如加法或乘法，而这些是在计算 FLOP 数量时会主要考虑的

当你说 flops 时，其实不清楚你具体指什么，你可能指带有小写字母 s 的 FLOPs，它代表 浮点操作次数，衡量的是你完成的计算量。或者你可能指的是带有大写字母 S 的 FLOPS，它代表 每秒浮点运算次数，衡量的是硬件的速度，在这门课上我们不会使用带有大写字母 S 的写法，因为那样会令人困惑，而是只写 /s 表示每秒浮点运算次数

为了让大家对 FLOPs 有个直观了解，下面列举了一些常见模型的 FLOPs：

- GPT-3：3.14e23 FLOPs [[article]](https://lambda.ai/blog/demystifying-gpt-3)
- GPT4：2e25 FLOPs [[article]](https://patmcguinness.substack.com/p/gpt-4-details-revealed)

而 A100 的峰值性能为 312 teraFLOP/s [[spec]](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf)

而 H100 的峰值性能带稀疏性时为 1979 teraFLOP/s [[spec]](https://www.nvidia.com/en-us/data-center/h100/)，不带稀疏性时为 50%

如果你查看 NVIDIA H100 的规格书时你会发现，如果你使用 FP32，性能实际上非常差，它比你使用 FP16 要差好几个数量级，如果你愿意降到 FP8，那么速度会更快：

![[Pasted image 20260829091605.png]]

注意规格书的左下角有个说明，***With Sparsity** 意味着带有稀疏性，通常我们在这门课里讲的很多矩阵都是稠密的，而对于稠密矩阵而言你只能得到其一半的性能 

所以你可以进行计算了，8 个 H100 用两周的 FLOPs 是多少呢？

```python
total_flops = 8 * (60 * 60 * 24 * 7) * h100_flop_per_sec  # @inspect total_flops
```

![[Pasted image 20260829091728.png]]

这是一周的浮点运算次数，大概是 4.788e21，你可以用其他模型的计算量来衡量 FLOPs 的数量，比如使用 8 块 H100 训练一个 GPT3 大概需要 3.14e23 / 4.788e21 ≈ 65.6 个周，也就是 459 天的样子

我们来看一个简单的例子，我们不会涉及 Transformer 模型，但即使是线性模型（Linear Model）也能为我们提供许多基础 block 构建方法和直观理解

假设我们有 B 个点，每个点的维度是 D 维，而线性模型只是将每个 D 维向量映射成一个 K 维向量，我们来设定一下点数 B、维度 D 以及输出的维度 K：

```python
if torch.cuda.is_available():
    B = 16384  # Number of points
    D = 32768  # Dimension
    K = 8192   # Number of outputs
else:
    B = 1024
    D = 256
    K = 64
```

然后创建我们的 [数据](https://blog.csdn.net/qq_40672115/article/details/151921574#)矩阵 `X` 和权重矩阵 `W`，并计算得到 `Y`：

```python
device = get_device()
x = torch.ones(B, D, device=device)
w = torch.randn(D, K, device=device)
y = x @ w
```

线性模型本质上就是一种映射，所以这里没什么太复杂的操作，问题来了，这总共需要多少次浮点运算（FLOPs）呢？

要计算这个，你可以这样想：当你进行矩阵乘法时基本上对于每一个 (i,j,k) 组合，你都需要将 x[i][j] 和 w[j][k] 两个数相乘，并且还需要将乘积加到总和中，所以实际的 FLOPs 总数为：

```python
actual_num_flops = 2 * B * D * K  # @inspect actual_num_flops
```

也就是 2 乘以所有相关维度的乘积，所以如果你在进行矩阵乘法，这一点你应该记住：**浮点运算次数（FLOPs）是三个维度乘积的 2 倍**

Note：在 2x2 和 2x3 的矩阵乘法运算中，每个结果元素（6 个元素）需要进行 2 次乘法运算和 1 次求和运算（3 次 FLOP），因此需要 18 次 FLOP，而不是 24 次（2x2x3 的 2 倍），因此正确的浮点运算次数应该等于 (2D - 1) * B * K

其他操作的浮点运算次数通常与矩阵或张量的大小呈线性关系，总的来说，在深度学习中，对于足够大的矩阵，你遇到的其他任何操作都不如矩阵乘法耗时，这就是为什么我们主要只关注模型执行的矩阵乘法。

当然，在某些情况下，如果你的矩阵足够小，那么其他操作的成本就会开始占据主导地位，但这并不是你想要处于的一种有利状态，因为硬件是为大型矩阵乘法量身定制的。这有点像是在兜圈子，但在本次课程中我们只考虑那些矩阵乘法是主要计算开销的模型

对于上面这个特定的线性模型，前向传播所需的浮点运算次数（FLOPs）是 2 * B * D * K，实际上这可以推广到 Transformer 模型，但还需要考虑序列长度和其他因素，如果你的序列长度不太大，这个估计大致是准确的

这仅仅是浮点运算的次数，那实际运行的时间是多少呢？🤔 这大概才是你真正关心的问题，那么我们来测一下时间：

```python
def time_matmul(a: torch.Tensor, b: torch.Tensor) -> float:
    """Return the number of seconds required to perform `a @ b`."""

    # Wait until previous CUDA threads are done
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    def run():
        # Perform the operation
        a @ b

        # Wait until CUDA threads are done
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    # Time the operation `num_trials` times
    num_trials = 5
    total_time = timeit.timeit(run, number=num_trials)

    return total_time / num_trials

actual_time = time_matmul(x, w)  # @inspect actual_time
actual_flop_per_sec = actual_num_flops / actual_time  # @inspect actual_flop_per_sec
```

![[Pasted image 20260829092332.png]]

这里有一个 time_matmul 的函数，它会运行 5 次矩阵乘法操作，并统计这 5 次的平均耗时，现在我们可以得到 1 次矩阵乘法实际运行时间了，也就是 actual_time，这个矩阵乘法操作花了 0.0028s 以及实际的每秒浮点运算次数（FLOP/s）是 1.17e10 

```python
def get_promised_flop_per_sec(device: str, dtype: torch.dtype) -> float:
    """Return the peak FLOP/s for `device` operating on `dtype`."""
    if not torch.cuda.is_available():
        text("No CUDA device available, so can't get FLOP/s.")
        return 1
    properties = torch.cuda.get_device_properties(device)

    if "A100" in properties.name:
        # https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf")
        if dtype == torch.float32:
            return 19.5e12
        if dtype in (torch.bfloat16, torch.float16):
            return 312e12
        raise ValueError(f"Unknown dtype: {dtype}")

    if "H100" in properties.name:
        # https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet")
        if dtype == torch.float32:
            return 67.5e12
        if dtype in (torch.bfloat16, torch.float16):
            return 1979e12 / 2  # 1979 is for sparse, dense is half of that
        raise ValueError(f"Unknown dtype: {dtype}")

    raise ValueError(f"Unknown device: {device}")

promised_flop_per_sec = get_promised_flop_per_sec(device, x.dtype)  # @inspect promised_flop_per_sec
```

现在我们可以将其与 A100 和 H100 的规格书进行比较。我们查看规格书可以知道 FLOP/s 取决于 数据类型，对于 H100 来说，我们看到的承诺的每秒浮点运算次数是 67.5e12，这是针对 float32 数据类型，正如我们之前看到的一样

额外提一句，有一个非常有用的概念叫做 模型浮点运算利用率（Model Flops Utilization，MFU），也就是实际浮点次数除以承诺的浮点运算次数：

```python
mfu = actual_flop_per_sec / promised_flop_per_sec  # @inspect mfu
```

所以你会听到人们谈论他们的 MFU，而 MFU 大于 0.5 通常被认为是好的，假设你的 MFU 只有 0.05，那情况就会非常糟糕。通常 MFU 很难接近 90% 或 100%，因为它在某种程度上忽略了各种通信和开销，它只是字面意义上的浮点计算。如果矩阵乘法占主导地位，MFU 通常会高得多

你也可以用 BF16 操作进行同样的操作：

```python
x = x.to(torch.bfloat16)
w = w.to(torch.bfloat16)
bf16_actual_time = time_matmul(x, w)  # @inspect bf16_actual_time
bf16_actual_flop_per_sec = actual_num_flops / bf16_actual_time  # @inspect bf16_actual_flop_per_sec
bf16_promised_flop_per_sec = get_promised_flop_per_sec(device, x.dtype)  # @inspect bf16_promised_flop_per_sec
bf16_mfu = bf16_actual_flop_per_sec / bf16_promised_flop_per_sec  # @inspect bf16_mfu
```

所以总结一下：

矩阵乘法在计算中占主导地位，通常的经验法则是：浮点运算次数是维度乘积的两倍
每秒浮点运算次数（FLOP/s）取决于你的硬件以及 数据类型，你拥有的硬件越好，这个数值就越高，数据类型越小，通常速度就越快
MFU 是一个有用的概念，可以用来衡量你如何有效地榨取你的硬件性能

## gradient flops

大家以前都在 PyTorch 中计算过梯度了，那我们来看看计算梯度需要多少浮点运算次数

我们来看一个稍微复杂一点的模型：

```python
if torch.cuda.is_available():
    B = 16384  # Number of points
    D = 32768  # Dimension
    K = 8192   # Number of outputs
else:
    B = 1024
    D = 256
    K = 64
device = get_device()
x = torch.ones(B, D, device=device)
w1 = torch.randn(D, D, device=device, requires_grad=True)
w2 = torch.randn(D, K, device=device, requires_grad=True)

h1 = x @ w1
h2 = h1 @ w2
loss = h2.pow(2).mean()
```

现在是一个两层线性模型，其中有输入 `x`，维度是 `(B, D)`，乘以 `w1`，维度是 `D, D`，这是第一层。然后你取隐藏层的激活值 `h1`，再通过另一个线性层 `w2` 得到一个 `K` 维向量，然后计算损失。总的 [数据](https://blog.csdn.net/qq_40672115/article/details/151921574#)流是 `x --w1--> h1 --w2--> h2 -> loss`

回顾一下我们在前向传播时的计算量，你需要做的是：

- Multiply `x[i][j] * w1[j][k]`
- Add to `h1[i][k]`
- Multiply `h1[i][j] * w2[j][k]`
- Add to `h2[i][k]`

所以总的计算量依旧是 2 乘以所有维度的乘积：

num_forward_flops = (2 * B * D * D) + (2 * B * D * K)  

换句话说，在前向传播这种情况下 FLOPs 是总参数量的两倍

那反向传播呢？这部分会稍微复杂一些，在反向传播中，你需要计算很多梯度，包括：

h1.grad = d loss / d h1
h2.grad = d loss / d h2
w1.grad = d loss / d w1
w2.grad = d loss / d w2
也就是说，损失函数 d loss 关于 h1、h2、w1、w2 这些变量的每一个的梯度你都需要计算，那么计算这些需要多少时间呢？

我们现在只看 w2，所有与 w2 相关的计算，你都可以通过链式法则来完成：w2.grad[j,k] = sum_i h1[i,j] * h2.grad[i,k]，所以 d loss / d w2 的梯度就是你将 h1 求和乘以损失函数关于 h2 的梯度，这只是针对 w2 的链式法则

assert w2.grad.size() == torch.Size([D, K])
assert h1.size() == torch.Size([B, D])
assert h2.grad.size() == torch.Size([B, K])

而且所有梯度的大小都相同，与对应的底层向量一样，所以这计算起来本质上看起来像一个矩阵乘法，因此同样的方法也适用，也就是说，它是所有维度的乘积的两倍：

num_backward_flops += 2 * B * D * K  # @inspect num_backward_flops

这只是关于 `w2` 的梯度，我们还需要计算相对于 `h1` 的梯度，因为我们必须一直反向传播到 `w1` 才行，`h1` 的梯度会是 `h2` 的梯度乘以 `w2`：h1.grad[i,j] = sum_k h2.grad[i,k] * w2[j,k]

所以结果基本上也看起来像矩阵乘法，而且计算每个梯度的浮点运算次数是一样的，当你把二者相加时，这只是为了计算 w2

你对 w1 也做同样的事情，而它有 D * D 个参数，当你把它们全部加起来时，对于 w2，计算量是 4 * B * D * K，对于 w1，它是 4 * B * D * D，因为 w1 的维度是 D * D：

num_backward_flops += (2 + 2) * B * D * D  # @inspect num_backward_flops

从更高层面来说，前向传播的计算量是参数数量的 2 倍，反向传播的计算量是参数数量的 4 倍，我们可以通过上面的链式法则轻松计算出来

简单总结一下，对于上面这个特定的两层线性模型：

前向传播的计算量是 数据点数量乘以参数数量的 2 倍
反向传播的计算量则是数据点数量乘以参数数量的 4 倍
总计算量是数据点数量乘以参数数量的 6 倍
这就解释了为什么我们在一开始提出那个启发性问题时，答案中会有个 6。那么，这只是针对一个简单的线性模型，但事实证明，对于许多模型来说，这基本上是计算量的主要部分

# 模型构建与训练基础

## 参数初始化

现在我们动手写代码。我们将构建一个简单的深度线性网络（Deep Linear Network），并手动实现优化器。

 模型参数的存储

[](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter3/chapter3_pytorch%E4%B8%8E%E8%B5%84%E6%BA%90%E6%A0%B8%E7%AE%97.md#%E6%A8%A1%E5%9E%8B%E5%8F%82%E6%95%B0%E7%9A%84%E5%AD%98%E5%82%A8)

在 PyTorch 中，可训练的模型参数被封装为 nn.Parameter 对象：

```
w = nn.Parameter(torch.randn(input_dim, output_dim))
```

nn.Parameter 是 torch.Tensor 的子类，因此它“表现得像一个张量”，可以进行所有张量操作。它有一个 .data 属性，用于访问其底层的 torch.Tensor 数据。

 参数初始化的重要性及常用方法

[](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter3/chapter3_pytorch%E4%B8%8E%E8%B5%84%E6%BA%90%E6%A0%B8%E7%AE%97.md#%E5%8F%82%E6%95%B0%E5%88%9D%E5%A7%8B%E5%8C%96%E7%9A%84%E9%87%8D%E8%A6%81%E6%80%A7%E5%8F%8A%E5%B8%B8%E7%94%A8%E6%96%B9%E6%B3%95)

如果你直接用 `torch.randn` 进行**标准高斯分布初始化**参数，随着层数变深，数值会变得非常大（爆炸）或非常小（消失）。

```
x = nn.Parameter(torch.randn(input_dim)) # 输入向量
output = x @ w # 输出向量
```

当 input_dim = 16384 时，输出值的大小约为 18.9，这是一个非常大的数值。这种大数值会逐层放大，导致梯度爆炸（gradient explosion），使训练过程变得极不稳定，甚至无法收敛。

为了克服这个问题，我们需要一种对输入维度 input_dim 不敏感的初始化方法。解决方法是使用 **Xavier初始化**([paper](https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf) [stackexchange社区](https://ai.stackexchange.com/questions/30491/is-there-a-proper-initialization-technique-for-the-weight-matrices-in-multi-head))。通过除以 输入维度 来缩放权重，保持数值稳定性。

```python
w = nn.Parameter(torch.randn(input_dim, output_dim) / np.sqrt(input_dim))
```

经过缩放后，输出 output 的每个元素的值变得稳定在一个较小的范围内，不再随 input_dim 增长。

即使使用了 Xavier 初始化，由于正态分布的尾部是无界的，仍然存在产生极端值（outliers）的可能性。解决方案是使用**截断正态分布（truncated normal distribution）**，将生成的随机数限制在一个合理的范围内（如 [-3, 3]）。

```
w = nn.Parameter(nn.init.trunc_normal_(torch.empty(input_dim, output_dim), 
                                      std=1 / np.sqrt(input_dim), 
                                      a=-3, b=3))
```

## 使用PyTorch自定义模型

这一节是关于如何在 PyTorch 中从零开始构建一个自定义的深度线性模型（deep linear model）。它展示了使用 nn.Parameter 来定义可学习参数，并通过组合这些参数来创建一个简单的神经网络。

**定义模型结构**。这里定义了一个名为 Cruncher 的自定义模型类，它是一个“深度线性模型”，包含 num_layers 个隐藏层和一个输出层。

```python
D = 64 # Dimension
num_layers = 2
model = Cruncher(dim=D, num_layers=num_layers)
```

Cruncher 类将多个 Linear 层组合在一起，形成一个更深的网络。在 **init** 方法中，使用 nn.ModuleList 创建一个包含 num_layers 个 Linear 层的列表。每个 Linear 层的输入和输出维度都是 dim，这意味着它们是“恒等”变换，但内部的权重是可学习的。

```python
class Cruncher(nn.Module):
    def __init__(self, dim: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([
            Linear(dim, dim)
            for i in range(num_layers)
        ])
        self.final = Linear(dim, 1)  # 创建一个最终的 Linear 层，它将 dim 维的特征映射到 1 维的标量输出
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply linear layers
        B, D = x.size()
        for layer in self.layers:
            x = layer(x)
        # Apply final head
        x = self.final(x)
        assert x.size() == torch.Size([B, 1])
        # Remove the last dimension
        x = x.squeeze(-1) # 移除最后一个维度（即大小为1的那个维度），使得最终输出是一个一维张量 (B,)，更符合我们对“预测值”的直观理解（例如，对每个样本输出一个分数）
        assert x.size() == torch.Size([B])
        return x

```

Linear 类实现了神经网络中最基本的构建块——线性层（也称为全连接层或密集层）。

```python
class Linear(nn.Module):
    """Simple linear layer."""
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(input_dim, output_dim) / np.sqrt(input_dim))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight
```

**检查模型参数**。使用 model.state_dict() 将返回一个字典，包含了模型中所有可学习参数（nn.Parameter）的名称和值

```python
param_sizes = [
    (name, param.numel())  # param.numel()：返回该参数张量中的元素总数
    for name, param in model.state_dict().items()
]
assert param_sizes == [
    ("layers.0.weight", D * D),
    ("layers.1.weight", D * D),
    ("final.weight", D),
]
```

**将模型移至 GPU**。在实际训练中，为了利用 GPU 的并行计算能力，需要将模型和数据移动到 GPU 上。get_device() 函数会自动选择可用的 GPU 或 CPU。

```python
#这种写法是错误的，
device = get_device()

model = model.to(device)
```

**在数据上运行模型**。创建一个批次大小为 B=8 的随机输入数据 x，调用 model(x) 执行前向传播，得到输出 y。验证输出 y 的形状为 (B,)，即每个样本对应一个标量输出。

```python
B = 8 # Batch size
x = torch.randn(B, D, device=device)
y = model(x)
assert y.size() == torch.Size([B])
```

### 完整代码

```python
import torch

from torch import nn

import math

import numpy as np

  

# 1.定义自己的linear层

class Linear(nn.Module):

"""

实现了简单的线性层

"""

def __init__(self,input_dim:int, output_dim:int):

super().__init__()

self.weight = nn.Parameter(torch.randn(input_dim, output_dim)/np.sqrt(input_dim)) # 初始化权重参数，使用正态分布随机初始化，并进行缩放以保持数值稳定性

def forward(self, x:torch.Tensor) -> torch.Tensor:

return x @ self.weight

# 2.定义整个神经网络

class Cruncher(nn.Module):

def __init__(self, dim: int, num_layers: int):

super().__init__()

self.layers = nn.ModuleList([Linear(dim, dim) for i in range(num_layers)])

self.final=Linear(dim, 1)#创建一个最终的Linear曾，将dim维的特征映射到1维的标量输出

def forward(self, x:torch.Tensor) -> torch.Tensor:

B, D=x.size()#获取输入张量的批次大小B和特征维度D

for layer in self.layers:

x=layer(x)#将输入张量x传递给每一层的Linear层进行线性变换

#Apply final head

x=self.final(x)

assert x.size()==(B, 1)

x = x.squeeze(-1) # 移除最后一个维度（即大小为1的那个维度），使得最终输出是一个一维张量 (B,)，更符合我们对“预测值”的直观理解（例如，对每个样本输出一个分数）

assert x.size()==torch.Size([B])

return x

# 3.设置超参数

B = 8#Batch size

D=64#Dimension

num_layers = 2

  

# 4.设置运行设备

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

  

# 5。创建模型

model = Cruncher(dim=D, num_layers=num_layers)

  

model.to(device)

  

# 6.查看模型参数

param_sizes = [

(name, param.numel()) for name,param in model.named_parameters()

]

  

assert param_sizes == [

('layers.0.weight', D*D),

('layers.1.weight', D*D),

('final.weight', D)

]

  

# 7.创建输入

x = torch.randn(B, D, device=device)

  

# 8.前向传播

y=model(x)

  

# 9.检查输出

assert y.size()==torch.Size([B])
```

重点解析

```python 
param_sizes = [

(name, param.numel()) for name,param in model.named_parameters()

]

model.named_parameters()
```
会遍历所有注册到模型中的nn.Parameter,例如：
layers.0.weight
layers.1.weight
final.weight

```python
param.numel()
```

就是Tessor一共有多少个元素

![[Pasted image 20260820185042.png]]

## 如何管理随机性 Randomness）以确保结果的可重现性


### 随机性的来源

[](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter3/chapter3_pytorch%E4%B8%8E%E8%B5%84%E6%BA%90%E6%A0%B8%E7%AE%97.md#%E9%9A%8F%E6%9C%BA%E6%80%A7%E7%9A%84%E6%9D%A5%E6%BA%90)

随机性在深度学习的许多地方都会出现：

- 参数初始化：模型权重通常从随机分布（如正态分布）中采样。
- Dropout：训练时随机“关闭”一部分神经元。
- 数据排序：数据加载器通常会打乱数据顺序。
- 其他：如数据增强、优化器中的动量等。

这些随机性会导致每次运行代码时得到不同的结果，这在调试和比较不同模型时是一个巨大的障碍。为了确保实验的可靠性和可比性，我们需要让程序的行为是确定性的（Deterministic）。

### 设置随机种子的方法

[](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter3/chapter3_pytorch%E4%B8%8E%E8%B5%84%E6%BA%90%E6%A0%B8%E7%AE%97.md#%E8%AE%BE%E7%BD%AE%E9%9A%8F%E6%9C%BA%E7%A7%8D%E5%AD%90%E7%9A%84%E6%96%B9%E6%B3%95)

有三个主要的库需要分别设置随机种子，通常在程序开始时一次性全部设置。

1. PyTorch

下面是设置 PyTorch 自身随机数生成器的种子，影响所有使用 torch.randn、torch.randint 等函数的操作。

```
seed = 0
torch.manual_seed(seed)
```

2. NumPy

许多数据预处理操作（如数据加载、划分）都依赖于 NumPy 的随机函数，因此也需要单独设置其种子。

```
import numpy as np
np.random.seed(seed)
```

3. Python 标准库 (random)

Python 内置的 random 模块也常用于数据打乱等操作，同样需要设置种子。

```
import random
random.seed(seed)
```

> 关键提示：虽然你也可以为每个随机源设置不同的种子（例如，固定初始化但允许数据变化），但在大多数情况下，为了确保完全的可重现性，最简单、最安全的做法就是将这三个种子都设为同一个值。

## 数据加载

在语言建模中，输入数据通常是经过分词器（tokenizer）处理后的整数序列。例如，句子 "Hello world" 可能被编码为 [1, 2]。为了方便处理，这些整数序列通常会被保存为 NumPy 数组文件（.npy 格式）。

```python
orig_data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.int32)
orig_data.tofile("data.npy") # 将数组保存到文件
```

对于像 LLaMA 这样高达 2.8TB 的超大数据集，不可能将其全部加载到内存中。解决方案是使用 `numpy.memmap` 创建一个“内存映射”对象。

```python
data = np.memmap("data.npy", dtype=np.int32) # 创建内存映射
assert np.array_equal(data, orig_data) # 验证加载的数据是否正确
```

data 对象本身不包含数据，而是一个指向磁盘上文件的“指针”。当你访问 data[0] 或 data[1:10] 时，系统才会按需将这部分数据从磁盘加载到内存中。这种方式极大地节省了内存占用，允许你在内存有限的情况下处理远超内存大小的数据集。

在实际训练中，我们不会直接操作整个数据集，而是通过一个“数据加载器”来生成训练所需的批次。

```python
B = 2  # 批次大小，即一次训练处理多少个样本
L = 4  # 序列长度，即每个样本包含多少个词元（token）
x = get_batch(data, batch_size=B, sequence_length=L, device=get_device())
assert x.size() == torch.Size([B, L]) # 验证输出张量的形状
```

调用 `get_batch` 函数会从 data 中随机采样 B 个起始位置，然后截取每个位置后长度为 L 的序列，最终返回一个形状为 (B, L) 的张量 x

接下来，我们详细看下`get_batch` 函数的内部处理逻辑：

```python
def get_batch(data: np.array, batch_size: int, sequence_length: int, device: str) -> torch.Tensor:
    # 随机采样起始位置
    start_indices = torch.randint(len(data) - sequence_length, (batch_size,)) # 使用 torch.randint 在 [0, len(data) - sequence_length] 范围内随机生成 batch_size 个起始索引。这样可以确保每个序列都能完整地从数据中截取出来，不会越界
    assert start_indices.size() == torch.Size([batch_size]) # 断言验证了生成的索引数量正确

    # 根据起始索引提取数据
    x = torch.tensor([data[start:start + sequence_length] for start in start_indices]) # 遍历 start_indices 中的每一个起始位置 start，从 data 中切片出长度为 sequence_length 的子序列。最后将这些子序列转换成一个 PyTorch 张量 x，其形状为 (batch_size, sequence_length)
    assert x.size() == torch.Size([batch_size, sequence_length])

    # 固定内存（Pinned Memory）优化
    if torch.cuda.is_available():
        x = x.pin_memory()

    # 异步数据传输
    x = x.to(device, non_blocking=True) 
```

这个函数的核心功能是从一个巨大的一维数组 data 中随机抽取 batch_size 个序列，每个序列长度为 sequence_length。

参数说明：

- data: 输入数据，是一个 NumPy 数组，通常是经过分词器处理后的整数序列。
- batch_size: 要采样的批次大小。
- sequence_length: 每个序列的长度。
- device: 目标设备（如 "cuda:0" 或 "cpu"）。

**固定内存（Pinned Memory）优化**：默认情况下 CPU 上的张量存储在“分页内存”（paged memory）中。当需要将数据从 CPU 传输到 GPU 时，操作系统必须先将数据复制到一个“非分页”的内存区域，然后再通过 PCIe 总线发送给 GPU。这个过程是同步的，会阻塞当前进程。通过调用 `.pin_memory()`，我们可以将 CPU 张量显式地标记为“固定”，这意味着它的物理内存地址是固定的，不会被操作系统换出到磁盘。这使得 GPU 驱动程序可以直接访问这块内存，无需额外的拷贝步骤。

**异步传输**：设置 non_blocking=True 参数，这告诉 PyTorch 数据传输可以在后台异步进行，不会阻塞当前的 Python 线程

通过结合“固定内存”和“异步传输”，我们可以实现以下高效的流水线操作：

- 在 GPU 上处理当前批次的数据。
- 在 CPU 上同时加载下一个批次的数据（例如，从硬盘读取或从内存映射文件中加载）。

这种并行化可以显著减少 GPU 的空闲等待时间，从而大幅提升整体训练吞吐量

关于数据加载更多优化的知识，可以参考 [How to Optimize Data Transfers in CUDA C/C++](https://developer.nvidia.com/blog/how-optimize-data-transfers-cuda-cc/)、[Tricks to Speed Up Data Loading with PyTorch](https://gist.github.com/ZijiaLewisLu/eabdca955110833c0ce984d34eb7ff39?permalink_comment_id=3417135)

## 优化器（Optimizer）

### 常用优化器介绍

[](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter3/chapter3_pytorch%E4%B8%8E%E8%B5%84%E6%BA%90%E6%A0%B8%E7%AE%97.md#%E5%B8%B8%E7%94%A8%E4%BC%98%E5%8C%96%E5%99%A8%E4%BB%8B%E7%BB%8D)

- SGD (随机梯度下降)：最基础的优化器，直接用学习率乘以梯度更新参数。
- Momentum (动量法)：在 SGD 基础上增加了一个“动量”项，即梯度的指数移动平均值，有助于加速收敛并减少震荡。
- AdaGrad：根据历史梯度的平方值来调整每个参数的学习率，对稀疏特征更友好。
- RMSProp：对 AdaGrad 的改进，使用梯度平方的指数加权平均代替简单累加，避免学习率过早衰减。
- Adam：融合了 RMSProp 和 Momentum 的思想，是目前最流行的优化器。

我们以 AdaGrad 为例（虽然现在常用 AdamW，但原理类似）。优化器不仅要更新参数，还要记住每个参数的历史梯度信息（状态）。

```python
class AdaGrad(torch.optim.Optimizer):
    def step(self):
        for group in self.param_groups:
            for p in group['params']:
                grad = p.grad.data
                # 获取状态（梯度平方和）
                state = self.state[p]
                if 'sum_squared_grad' not in state:
                    state['sum_squared_grad'] = torch.zeros_like(p.data)
                
                # 更新状态：累加梯度的平方
                state['sum_squared_grad'] += grad ** 2
                
                # 更新参数：除以 根号下(状态)
                std = state['sum_squared_grad'].sqrt() + 1e-10
                p.data -= group['lr'] * grad / std
```

### 优化器的使用

[](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter3/chapter3_pytorch%E4%B8%8E%E8%B5%84%E6%BA%90%E6%A0%B8%E7%AE%97.md#%E4%BC%98%E5%8C%96%E5%99%A8%E7%9A%84%E4%BD%BF%E7%94%A8)

在 PyTorch 中实例化和使用一个 AdaGrad 优化器：

```
# 实例化优化器
optimizer = AdaGrad(model.parameters(), lr=0.01) # model.parameters()：将模型中所有可学习的参数传递给优化器

# 计算梯度
loss.backward() # 计算损失函数对所有参数的梯度

# 执行一步更新
optimizer.step() # 根据梯度和优化器内部状态，更新模型参数
```

释放内存（可选）

在每次迭代开始前，需要清空上一次计算得到的梯度，否则梯度会累积。优化器在调用 `zero_grad` 函数清空梯度时，设置 set_to_none=True 是一种更高效的内存管理方式，它会将梯度指针设为 None，而不是将其置零，可以节省内存。

```
optimizer.zero_grad(set_to_none=True)
```

### 优化器的底层实现

[](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter3/chapter3_pytorch%E4%B8%8E%E8%B5%84%E6%BA%90%E6%A0%B8%E7%AE%97.md#%E4%BC%98%E5%8C%96%E5%99%A8%E7%9A%84%E5%BA%95%E5%B1%82%E5%AE%9E%E7%8E%B0)

这部分展示了 SGD 和 [AdaGrad](https://www.jmlr.org/papers/volume12/duchi11a/duchi11a.pdf) 两个优化器的自定义实现，让你深入理解其内部工作原理。

下面是最基础的梯度下降算法

```
class SGD(torch.optim.Optimizer):
    def __init__(self, params: Iterable[nn.Parameter], lr: float = 0.01):
        super(SGD, self).__init__(params, dict(lr=lr)) # 调用父类 Optimizer 的初始化方法，并将学习率 lr 存储在参数组的字典中

    def step(self):
        for group in self.param_groups: # 遍历所有的参数组（通常只有一个组）
            lr = group["lr"]
            for p in group["params"]: # 遍历该组中的每一个参数 p
                grad = p.grad.data  # 获取该参数的梯度 grad
                p.data -= lr * grad # 更新参数
```

AdaGrad 的核心思想是“自适应学习率”，它根据每个参数的历史梯度信息来动态调整其学习率，从而在处理稀疏数据时表现更好。

```
class AdaGrad(torch.optim.Optimizer):
    def __init__(self, params: Iterable[nn.Parameter], lr: float = 0.01):
        super(AdaGrad, self).__init__(params, dict(lr=lr))

    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                state = self.state[p] # 获取优化器状态
                grad = p.grad.data

                g2 = state.get("g2", torch.zeros_like(grad)) # 获取或初始化梯度平方和
                g2 += torch.square(grad) # 累加当前梯度的平方
                state["g2"] = g2 # 更新状态

                p.data -= lr * grad / torch.sqrt(g2 + 1e-5) # 更新参数
```

- state：这是一个字典，用于存储每个参数的优化器状态。对于 AdaGrad，状态是 g2，即历史梯度平方的累加和。
- state.get("g2", torch.zeros_like(grad))：如果 g2 不存在，则初始化为全零张量；如果存在，则获取其值。
- g2 += torch.square(grad)：将当前梯度的平方累加到 g2 中。
- p.data -= lr * grad / torch.sqrt(g2 + 1e-5)：更新参数。这里的除法操作使得学习率会随着 g2 的增大而减小，从而对频繁更新的参数进行惩罚，对稀疏更新的参数给予更大的步长。1e-5 是为了防止除零错误。

## 资源核算

这部分旨在教你如何估算一个模型在训练过程中所需的内存和计算资源。

### 内存占用分析

[](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter3/chapter3_pytorch%E4%B8%8E%E8%B5%84%E6%BA%90%E6%A0%B8%E7%AE%97.md#%E5%86%85%E5%AD%98%E5%8D%A0%E7%94%A8%E5%88%86%E6%9E%90)

对于一个深度线性模型，总内存需求由四部分组成：

- 参数 (Parameters)：模型中所有可学习权重的数量。
- 激活值 (Activations)：前向传播过程中产生的中间结果，需要保存下来用于反向传播。
- 梯度 (Gradients)：反向传播计算出的梯度，其数量与参数相同。
- 优化器状态 (Optimizer States)：优化器维护的额外状态信息（如 AdaGrad 的 g2），其数量也与参数相同。

假设所有数据都使用 float32 格式（每个元素占 4 字节），则总内存为：

```
total_memory = 4 * (num_parameters + num_activations + num_gradients + num_optimizer_states)
```

- 参数数量：(D * D * num_layers) + D
- 激活值数量：B * D * num_layers （每个批次、每个样本、每层都需要保存激活值）
- 梯度数量：num_parameters
- 优化器状态数量：num_parameters

> 重要提示：这只是一个简化模型。在实际的 Transformer 模型中，由于注意力机制等复杂结构，内存占用会更复杂，但基本框架保持一致。

### 计算量（FLOPs）分析

[](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter3/chapter3_pytorch%E4%B8%8E%E8%B5%84%E6%BA%90%E6%A0%B8%E7%AE%97.md#%E8%AE%A1%E7%AE%97%E9%87%8Fflops%E5%88%86%E6%9E%90)

根据前面课程的内容，我们知道训练一次（前向+反向）的总 FLOPs 约等于 6 × (数据量) × (参数量)。因此，对于一个训练步骤，其计算量为：

```
flops = 6 * B * num_parameters
```

Transformer 的处理会更加复杂，但原理相同，在作业 1 中我们会要求你去完成对其的内存和计算量的分析。下面两篇博客文章会帮到你：

- [Transformer训练的内存使用情况](https://shjwudp.github.io/blog/2023/gpt-training-memory-estimation-nemo-training-practice/)
- [Transformer的FLOPs](https://www.adamcasson.com/posts/transformer-flops)

## 训练循环：整合所有组件

这部分是一个完整的、从零开始的深度学习训练循环（Training Loop）。它们以一个简单的线性回归任务为例，清晰地演示了如何将之前学到的所有组件——数据生成、模型构建、优化器、前向传播、反向传播和参数更新——整合在一起，形成一个可运行的训练流程。

```
def train_loop():
    # 数据生成
    D = 16
    true_w = torch.arange(D, dtype=torch.float32, device=get_device()) # 创建一个真实的权重向量 [0, 1, 2, ..., 15]

    # 数据加载器，用于生成训练批次
    def get_batch(B: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.randn(B, D).to(get_device()) # 从标准正态分布中随机采样 B 个 D 维的输入样本
        true_y = x @ true_w # 根据真实的权重 true_w 计算出对应的“真实标签”，即 y = x @ w_true
        return (x, true_y) # 作为模型的输入和目标输出

    # 执行训练
    train("simple", get_batch, D=D, num_layers=0, B=4, num_train_steps=10, lr=0.01)
    # 超参数调优（hyperparameter tuning）
    train("simple", get_batch, D=D, num_layers=0, B=4, num_train_steps=10, lr=0.1) # 通过改变学习率 lr 从 0.01 到 0.1，观察不同学习率对训练效果的影响
```

`train()` 函数详细实现了深度学习的标准训练步骤

```
def train(name: str, get_batch,
          D: int, num_layers: int,
          B: int, num_train_steps: int, lr: float):

    # 初始化模型和优化器
    model = Cruncher(dim=D, num_layers=0).to(get_device())
    optimizer = SGD(model.parameters(), lr=lr)

    # 主训练循环
    for t in range(num_train_steps): # 循环执行 num_train_steps 次，每次迭代称为一个“训练步”
        # 获取数据
        x, y = get_batch(B=B) # 获取当前批次的输入 x 和目标输出 y

        # 前向传播（计算损失）
        pred_y = model(x)
        loss = F.mse_loss(pred_y, y) # 计算预测值 pred_y 和真实值 y 之间的均方误差（Mean Squared Error），作为损失值 loss

        # 反向传播（计算梯度）
        loss.backward() # 调用 loss.backward()，触发自动微分机制，计算损失函数对所有模型参数的梯度，并将这些梯度存储在 .grad 属性中
        
        # 更新参数
        optimizer.step() # 根据计算出的梯度和优化器的更新规则（这里是 SGD），更新模型参数
        optimizer.zero_grad(set_to_none=True) # 清空上一步计算得到的梯度，为下一次迭代做准备
```

`train()` 函数参数说明：

- "simple": 实验名称。
- get_batch: 数据生成函数。
- D=16: 输入维度。
- num_layers=0: 模型层数为0，意味着这是一个单层线性模型。
- B=4: 批次大小。
- num_train_steps=10: 训练步数。
- lr=0.01: 学习率。

## 检查点（Checkpointing）

大型语言模型的训练耗时极长，过程中几乎不可避免地会发生崩溃或中断，我们需要一种机制来保存进度，以便在中断后能够从中断点恢复，而不是从头开始。

### 为什么需要检查点？

[](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter3/chapter3_pytorch%E4%B8%8E%E8%B5%84%E6%BA%90%E6%A0%B8%E7%AE%97.md#%E4%B8%BA%E4%BB%80%E4%B9%88%E9%9C%80%E8%A6%81%E6%A3%80%E6%9F%A5%E7%82%B9)

- 训练时间长：训练一个大型语言模型可能需要数天、数周甚至数月。
- 系统不稳定：硬件故障、软件错误、电源中断、人为操作失误等都可能导致训练进程意外终止。
- 避免损失：如果没有任何备份，一次崩溃就意味着之前所有的计算和时间都付诸东流。

因此，定期保存“检查点”是保证项目顺利进行的基本保障。

### 检查点包含哪些内容？

[](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter3/chapter3_pytorch%E4%B8%8E%E8%B5%84%E6%BA%90%E6%A0%B8%E7%AE%97.md#%E6%A3%80%E6%9F%A5%E7%82%B9%E5%8C%85%E5%90%AB%E5%93%AA%E4%BA%9B%E5%86%85%E5%AE%B9)

为了能够完整地恢复训练，检查点必须包含所有必要的状态信息。主要包括两个核心部分：

- 模型参数：这是模型的核心，包含了所有可学习权重（nn.Parameter）的当前值。通过 model.state_dict() 可以获取一个字典，其中键是参数名称，值是对应的张量数据。
- 优化器状态 (optimizer.state_dict())：这是很多人容易忽略但极其关键的部分。优化器（如 Adam、AdaGrad）不仅存储了当前的学习率，还维护着一些内部状态变量。例如：
    - Adam：存储了动量（momentum）和方差（variance）的移动平均值。
    - AdaGrad：存储了历史梯度平方的累加和。

如果只保存了模型参数而没有保存优化器状态，那么在恢复训练时，优化器会从零开始，这会导致训练过程不连续，性能下降，甚至可能无法收敛。

### 如何保存和加载检查点？

[](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter3/chapter3_pytorch%E4%B8%8E%E8%B5%84%E6%BA%90%E6%A0%B8%E7%AE%97.md#%E5%A6%82%E4%BD%95%E4%BF%9D%E5%AD%98%E5%92%8C%E5%8A%A0%E8%BD%BD%E6%A3%80%E6%9F%A5%E7%82%B9)

#### 保存检查点

[](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter3/chapter3_pytorch%E4%B8%8E%E8%B5%84%E6%BA%90%E6%A0%B8%E7%AE%97.md#%E4%BF%9D%E5%AD%98%E6%A3%80%E6%9F%A5%E7%82%B9)

```
# 1. 创建一个字典，包含模型和优化器的状态
checkpoint = {
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
}

# 2. 使用 torch.save 将字典序列化并保存到磁盘文件
torch.save(checkpoint, "model_checkpoint.pt") # 文件名通常使用 .pt 或 .pth 后缀
```

#### 加载检查点

[](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter3/chapter3_pytorch%E4%B8%8E%E8%B5%84%E6%BA%90%E6%A0%B8%E7%AE%97.md#%E5%8A%A0%E8%BD%BD%E6%A3%80%E6%9F%A5%E7%82%B9)

```
# 1. 从磁盘文件加载保存的字典
loaded_checkpoint = torch.load("model_checkpoint.pt")

# 2. （后续步骤）将状态加载回模型和优化器
# model.load_state_dict(loaded_checkpoint["model"])
# optimizer.load_state_dict(loaded_checkpoint["optimizer"])
```

> 注意：上述代码只展示了加载步骤，完整的恢复流程还需要调用 load_state_dict() 方法将加载的数据应用到相应的对象上

## 混合精度训练 (Mixed Precision)
### 混合精度训练概述

[](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter3/chapter3_pytorch%E4%B8%8E%E8%B5%84%E6%BA%90%E6%A0%B8%E7%AE%97.md#%E6%B7%B7%E5%90%88%E7%B2%BE%E5%BA%A6%E8%AE%AD%E7%BB%83%E6%A6%82%E8%BF%B0)

**问题**：fp32 能稳定训练但内存太大；fp16/bf16 省内存但有数值不稳定风险。如何在“高精度的稳定性”和“低精度的效率”之间取得平衡？

**解决方案**：混合精度训练 [(Mixed Precision Training, 2017)](https://arxiv.org/pdf/1710.03740.pdf)

解决方案是采用混合精度策略。默认使用 float32，确保关键部分的计算精度。在可能的情况下使用 {bfloat16, fp8}，利用其高效的内存和计算特性。如下给出一个经典的混合精度训练方案：

- 前向传播（Forward Pass）：使用 bfloat16 或 fp8。这包括所有中间激活值（activations）。因为激活值通常不需要极高的精度，使用低精度可以显著节省内存。
- 其余部分：使用 float32。这包括模型参数（parameters）、梯度（gradients）以及优化器状态（optimizer states）。这些是训练的核心，需要更高的精度来保证数值稳定性和收敛性。

> 核心思想：将低精度用于“消耗大但对精度要求不高”的部分（激活值），将高精度用于“对精度敏感”的部分（参数和梯度）。

### 自动实现混合精度训练的工具

[](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter3/chapter3_pytorch%E4%B8%8E%E8%B5%84%E6%BA%90%E6%A0%B8%E7%AE%97.md#%E8%87%AA%E5%8A%A8%E5%AE%9E%E7%8E%B0%E6%B7%B7%E5%90%88%E7%B2%BE%E5%BA%A6%E8%AE%AD%E7%BB%83%E7%9A%84%E5%B7%A5%E5%85%B7)

这里我们介绍两个主要的工具库，它们可以自动化地实现混合精度训练：

- PyTorch 的 AMP 库 (Automatic Mixed Precision)：PyTorch 提供了自动混合精度（AMP）库，会自动将安全的操作（如矩阵乘法）转为 bf16，将危险操作（如 exp、softmax）保留为 fp32：

```python
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    x = torch.zeros(4, 8)  # 自动以 bf16 创建
```

> 参考：[PyTorch AMP 文档](https://pytorch.org/docs/stable/amp.html)

- NVIDIA Transformer Engine：这是一个专门针对 Transformer 模型优化的库，它支持在矩阵乘法等核心操作中使用 FP8 精度。目标是实现全链路的 FP8 训练，即在整个训练过程中都使用 FP8，以达到极致的性能和效率。- [FP8-LM: Training FP8 Large Language Models](https://arxiv.org/pdf/2310.18313)


# 算术强度与Roofline分析

## 计算不是只有“算”

![[Pasted image 20260822105401.png]]

Percy 画了一张卡通图来简化 GPU 的工作模型：

1. **从 HBM（高带宽内存）发送输入到计算核心**
2. **执行计算**
3. **将输出从计算核心送回 HBM**

> "你不只是在做一堆 MatMul 然后看它们花了多长时间。你还得把数据搬来搬去。"

总时间取决于两个因素：

|因素|含义|H100 规格|
|---|---|---|
|**加速器速度**（FLOP/s）|算得有多快|989.5 TFLOPS (bf16)|
|**内存带宽**（Bytes/s）|数据搬得有多快|3.35 TB/s|

> "记得我们之前关注内存占用吗？不仅是因为模型太大会放不进 HBM，更因为搬数据本身也需要时间。内存的大小实际上也影响速度。"


## ReLU的算术强度分析

以一个简单的 ReLU 操作为例（1024 × 1024 维的 bf16 向量）：

**内存移动（Bytes）**：

- 读入 x：2 × n（bf16 是 2 字节/元素）
- 写出 y：2 × n
- 总计：4n

**计算量（FLOPs）**：

- n 次比较（max(x, 0)）
- 共 n FLOPs

**通信时间** = 4n / (3.35 × 10¹²) ≈ 1.2 × 10⁻⁶ 秒 **计算时间** = n / (989.5 × 10¹²) ≈ 1.0 × 10⁻⁹ 秒

> 这里有一个重要假设：**通信和计算可以完美重叠（overlap）**。在理想情况下，数据到达后立即开始计算，计算的同时下一批数据已在传输。因此总时间 = max(通信时间, 计算时间)，而不是两者之和。

在这个例子中，**通信时间远超计算时间**——ReLU 是典型的 **memory-bound**（内存受限）操作。

## 算术强度的定义

为了避免每次都要计算两个时间再比较，引入**算术强度（Arithmetic Intensity）**：

```
加速器强度 = FLOP/s / Bytes/s  → H100 约 295 FLOP/byte
算术强度 = FLOPs / Bytes        → 该操作每搬运 1 字节能做多少 FLOP
```

- 算术强度 < 加速器强度 → **Memory-bound**（瓶颈在数据传输）
- 算术强度 > 加速器强度 → **Compute-bound**（瓶颈在计算）

> "对于 H100，加速器强度大约是 295。这个数字值得记一下——对于 bf16 来说，每搬运 1 字节你需要做大约 300 次浮点运算才能摆脱内存瓶颈。"

## 一系列操作的算术强度对比
![[Pasted image 20260822105624.png]]


**关键直觉**：

1. **ReLU vs GeLU**：尽管 GeLU 公式包含 tanh、多项式等复杂运算，FLOPs 是 ReLU 的 20 倍，但两者在 GPU 上的实际耗时几乎一样——因为它们都是 memory-bound，瓶颈在数据搬运而不是计算。"你以为 GeLU 很复杂所以肯定慢，但实际上它不构成瓶颈所在。"
    
2. **算术强度 = 0.25 意味着什么**：Percy 说"如果有人告诉你一个算法的算术强度是 0.25，你应该立刻说'这太糟糕了'。"
    
3. **矩阵乘法的 O(n) 优势**：对于 n×n 矩阵乘法，搬运了 O(n²) 的数据，但做了 O(n³) 的计算，所以算术强度是 O(n)。矩阵越大，算术强度越高。
    
4. **为什么大 batch size 很重要**："当你在加速器强度以下时，把矩阵变小并不会让速度变快——因为瓶颈不在计算。只有当你超过加速器强度的转折点，你才真正在**饱和使用你的 GPU**。"

## 训练和推理的算术强度差异

Percy 特别指出：

- **训练时**：输入是整个序列，相当于矩阵乘法。处理一个序列的所有 token 的矩阵乘法有很高的算术强度，是 **compute-bound**。
- **推理时**：逐 token 生成，相当于**矩阵-向量乘**（一个 vector 和一个 matrix 做点积）。如前面分析，矩阵-向量乘是 **memory-bound**。

"这解释了为什么推理的 MFU 远低于训练：你不是在喂饱计算单元，而是在等待数据从 HBM 搬过来。"

## Roofline图

![[Pasted image 20260822105806.png]]

Roofline 图直观地展示了算术强度与性能的关系：

- **X 轴**：算术强度（每个"切片"对应一个特定算法）
- **Y 轴**：实际达到的 FLOP/s
- **每条分段线性曲线**：一个特定的硬件平台（H100、B200 等）
- **转折点（kink）**：该硬件的加速器强度——转折点左侧是 memory-bound 区域（斜率上升），右侧是 compute-bound 区域（水平天花板）

Percy 解释："如果你的操作在转折点左侧，说明算术强度不够高，实际 FLOPs 远低于硬件的峰值能力。只有当算术强度超过转折点，你才能接近峰值 FLOP/s。"

**MFU 与 Roofline 的关系**：

```
MFU = min(1, 算术强度 / 加速器强度)
```

这就是 MFU 通常只有 0.5 左右的原因——很多操作的算术强度低于加速器强度，导致 GPU 的计算单元在"空转等待数据"。

有学生问：如果大部分操作都是 memory-bound，为什么 GPU 不设计更好的内存带宽？Percy 回答："也许等你了解 GPU 的更多工作原理后我们可以讨论。如果你有更好的硬件设计方案，你应该告诉 Jensen（黄仁勋）。"
