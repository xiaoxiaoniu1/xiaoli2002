# nanoGPT `model.py` 详细解读

> 源码位置：`~/Developer/courses/gpt-from-scratch/nanoGPT/model.py`  
> 学习目标：不只是知道“这里有 Transformer”，而是能看懂每个 PyTorch 模块、每次张量形状变化、每个子层为什么存在，以及后续如何把这些模块单独拆出来扩展学习。

---

## 0. 先建立整体地图

这个 `model.py` 做一件事：**定义一个 decoder-only GPT 语言模型**。

它不负责：

- 读取文本文件；
- 把文本变成 token；
- 训练循环；
- 保存 checkpoint；
- 评估 loss 曲线。

这些主要在 `data/*/prepare.py` 和 `train.py` 里。

它负责：

- 定义 GPT 的结构；
- 定义前向传播 `forward()`；
- 定义生成文本的 `generate()`；
- 定义如何加载 GPT-2 预训练权重；
- 定义 optimizer 的参数分组；
- 定义一些训练效率统计。

从大到小看，结构是：

```text
GPT
├── token embedding
├── position embedding
├── dropout
├── Block × n_layer
│   ├── LayerNorm
│   ├── CausalSelfAttention
│   ├── residual connection
│   ├── LayerNorm
│   ├── MLP
│   └── residual connection
├── final LayerNorm
└── lm_head: hidden state -> vocab logits
```

这里的 GPT 是 **decoder-only Transformer**。注意它不是完整的 encoder-decoder Transformer：

- 没有 encoder；
- 没有 cross-attention；
- 每一层只有 masked self-attention 和 MLP；
- 只能看当前位置以及左边历史 token，不能偷看右边未来 token。

![[nanogpt-model-architecture.svg]]

---

## 1. 读这个文件前必须认识的形状符号

源码里经常出现：

```python
B, T, C = x.size()
```

这三个字母非常重要：

| 符号 | 含义 | 例子 |
|---|---|---|
| `B` | batch size，一次并行处理多少条序列 | 64 |
| `T` | sequence length，也叫 block size 或 context length | 256 |
| `C` | channel / embedding dim，等于 `n_embd` | 384 |

另外注意：

| 符号 | 含义 |
|---|---|
| `vocab_size` | 词表大小，每个 token id 的取值范围是 `0 ~ vocab_size - 1` |
| `n_layer` | Transformer Block 的层数 |
| `n_head` | 多头注意力的 head 数 |
| `n_embd` | 每个 token 的向量维度，也就是隐藏层宽度 |
| `head_size` / `hs` | 每个 head 分到的维度，等于 `n_embd // n_head` |
| `block_size` | 模型最多能一次看多长的上下文 |

如果有：

```python
B = 2
T = 4
C = 12
n_head = 3
```

那么每个 head 的维度是：

```python
head_size = C // n_head = 12 // 3 = 4
```

注意力里常见的形状变化是：

```text
x:       (B, T, C)
q/k/v:   (B, T, C)
分头后:   (B, n_head, T, head_size)
注意力分数: (B, n_head, T, T)
加权求和:   (B, n_head, T, head_size)
拼回去:    (B, T, C)
```

---

## 2. PyTorch 语法预备

### 2.1 `nn.Module` 是什么

源码里每个模型组件都继承：

```python
class LayerNorm(nn.Module):
```

`nn.Module` 是 PyTorch 里所有神经网络模块的基类。继承它以后，这个类会自动获得很多能力：

- 可以被 `model.parameters()` 找到参数；
- 可以被 `.to(device)` 移到 GPU / MPS / CPU；
- 可以被 `model.train()` 和 `model.eval()` 切换训练/推理模式；
- 可以被保存到 `state_dict()`；
- 可以嵌套进别的 `nn.Module`。

几乎所有 PyTorch 模型都会有这个结构：

```python
class MyModule(nn.Module):
    def __init__(self):
        super().__init__()
        # 在这里定义层

    def forward(self, x):
        # 在这里定义数据怎么流过这些层
        return x
```

### 2.2 `__init__()` 和 `forward()` 的分工

`__init__()`：定义“有什么层”和“有什么参数”。

`forward()`：定义“输入数据如何经过这些层”。

例如：

```python
self.c_proj = nn.Linear(config.n_embd, config.n_embd)
```

这行在 `__init__()` 中，表示创建一个线性层。

而：

```python
y = self.c_proj(y)
```

这行在 `forward()` 中，表示真正把张量 `y` 喂进线性层。

### 2.3 为什么调用 `model(x)` 会自动进 `forward()`

PyTorch 中一般不直接写：

```python
model.forward(x)
```

而是写：

```python
model(x)
```

因为 `nn.Module` 重载了调用逻辑。调用 `model(x)` 时，PyTorch 会在内部调用 `forward()`，同时处理 hook、混合精度等机制。

### 2.4 `nn.Parameter`

在 `LayerNorm` 里有：

```python
self.weight = nn.Parameter(torch.ones(ndim))
```

`nn.Parameter` 的意思是：这个 tensor 是模型参数，需要被优化器更新。

如果只是：

```python
self.weight = torch.ones(ndim)
```

那么它只是普通 tensor，不会自动出现在 `model.parameters()` 里。

### 2.5 `nn.Linear`

`nn.Linear(in_features, out_features)` 做的是：

```text
y = x @ W.T + b
```

如果输入是：

```text
x: (B, T, in_features)
```

那么输出是：

```text
y: (B, T, out_features)
```

它只改变最后一个维度，不改变前面的 `B` 和 `T`。

### 2.6 `nn.Embedding`

`nn.Embedding(num_embeddings, embedding_dim)` 本质上是一张查表矩阵。

如果：

```python
wte = nn.Embedding(vocab_size, n_embd)
```

那么它内部有一个参数矩阵：

```text
wte.weight: (vocab_size, n_embd)
```

输入 token id：

```text
idx: (B, T)
```

输出 token 向量：

```text
tok_emb: (B, T, n_embd)
```

可以理解成：每个整数 token id 都被查表替换成一个长度为 `n_embd` 的向量。

### 2.7 `ModuleDict` 和 `ModuleList`

源码里有：

```python
self.transformer = nn.ModuleDict(dict(
    wte = nn.Embedding(...),
    wpe = nn.Embedding(...),
    drop = nn.Dropout(...),
    h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
    ln_f = LayerNorm(...),
))
```

`nn.ModuleDict` 类似字典，但它会让 PyTorch 正确追踪里面的子模块。

`nn.ModuleList` 类似列表，也会让 PyTorch 正确追踪里面的子模块。

不能随便用普通 `dict` 或普通 `list` 装层，因为 PyTorch 可能追踪不到里面的参数。

### 2.8 `.view()`、`.transpose()`、`.contiguous()`

这几个是读注意力时最容易卡住的地方。

`.view(...)`：重排形状，但不改变数据总数。

例如：

```text
(B, T, C) -> (B, T, n_head, head_size)
```

前提是：

```text
C = n_head * head_size
```

`.transpose(dim1, dim2)`：交换两个维度。

例如：

```python
k.view(B, T, n_head, head_size).transpose(1, 2)
```

形状变化：

```text
(B, T, n_head, head_size)
-> (B, n_head, T, head_size)
```

为什么要这样换？

因为注意力是每个 head 单独算，所以把 `n_head` 提到前面，方便并行计算。

`.contiguous()`：让内存重新连续排列。

`transpose()` 后 tensor 的逻辑形状变了，但底层内存可能不是连续的。后面如果要 `.view()`，通常需要先 `.contiguous()`。

---

## 3. `LayerNorm`

源码：

```python
class LayerNorm(nn.Module):
    """ LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False """

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)
```

### 3.1 LayerNorm 做什么

LayerNorm 的作用是让每个 token 的隐藏向量更稳定。

如果输入：

```text
input: (B, T, C)
```

LayerNorm 是对最后一个维度 `C` 做归一化：

```text
对每个 batch、每个位置，单独归一化它的 C 维向量
```

也就是：

```text
input[b, t, :] 这一条长度为 C 的向量会被归一化
```

不是对 batch 维度归一化，也不是对时间维度归一化。

### 3.2 和 BatchNorm 的区别

BatchNorm 常见于 CNN，会依赖 batch 统计量。

LayerNorm 常见于 Transformer，不依赖 batch 内其他样本。对语言模型很合适，因为：

- 序列长度可能变化；
- batch size 可能很小；
- 自回归生成时一次可能只有一个样本；
- 归一化每个 token 自己的隐藏向量更稳定。

### 3.3 `weight` 和 `bias`

LayerNorm 先把向量归一化为均值约 0、方差约 1，然后再学习一个缩放和平移：

```text
output = normalized_input * weight + bias
```

这里：

```text
weight: (C,)
bias:   (C,) 或 None
```

`bias=False` 时，不使用平移项。

### 3.4 `F.layer_norm`

源码使用的是函数式 API：

```python
F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)
```

参数含义：

- `input`：输入张量；
- `self.weight.shape`：告诉 PyTorch 对哪个末尾形状做归一化，这里是 `(C,)`；
- `self.weight`：可学习缩放；
- `self.bias`：可学习偏置；
- `1e-5`：防止除以 0 的小数。

如果输入是：

```text
input: (B, T, C)
```

输出仍然是：

```text
output: (B, T, C)
```

LayerNorm 不改变形状。

---

## 4. `CausalSelfAttention`

这是 `model.py` 里最重要也最容易卡住的模块。

```python
class CausalSelfAttention(nn.Module):
```

它实现的是 GPT 的 masked multi-head self-attention。

拆开看有三个关键词：

| 词 | 含义 |
|---|---|
| self-attention | Q、K、V 都来自同一个输入序列 |
| causal / masked | 第 t 个位置不能看第 t+1、t+2 等未来位置 |
| multi-head | 把 embedding 维度切成多个 head，并行学习不同关系 |

### 4.1 初始化部分

```python
assert config.n_embd % config.n_head == 0
```

这句要求 `n_embd` 可以被 `n_head` 整除。

原因是多头注意力要把总维度平均切给每个 head：

```text
head_size = n_embd // n_head
```

例如：

```text
n_embd = 768
n_head = 12
head_size = 64
```

### 4.2 一次性生成 Q、K、V

源码：

```python
self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
```

普通讲法里，Q、K、V 通常写成三个矩阵：

```text
q = x @ Wq
k = x @ Wk
v = x @ Wv
```

nanoGPT 为了简洁和高效，把三个线性层合并成一个：

```text
x:              (B, T, C)
self.c_attn(x): (B, T, 3C)
```

然后再切开：

```python
q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
```

形状：

```text
q: (B, T, C)
k: (B, T, C)
v: (B, T, C)
```

`split(self.n_embd, dim=2)` 的意思是：在第 2 个维度，也就是最后的通道维度上，每隔 `C` 切一段。

### 4.3 为什么要有 Q、K、V

可以先用一个直观理解：

- Query：当前位置想找什么信息；
- Key：每个历史位置提供什么索引；
- Value：每个历史位置真正携带的内容。

第 t 个 token 会拿自己的 query 去和所有可见 token 的 key 做相似度，得到注意力权重，再用这些权重对 value 加权求和。

公式：

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
```

其中 `sqrt(d_k)` 是缩放项，避免点积数值过大导致 softmax 过早饱和。

### 4.4 分成多个 head

源码：

```python
k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
```

先从：

```text
(B, T, C)
```

变成：

```text
(B, T, n_head, head_size)
```

再交换第 1 和第 2 个维度：

```text
(B, n_head, T, head_size)
```

为什么要这样？

因为每个 head 要独立算注意力。整理成 `(B, n_head, T, head_size)` 后，PyTorch 可以用一次矩阵乘法并行算所有 batch、所有 head。

### 4.5 Flash Attention 分支

源码：

```python
self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
```

如果当前 PyTorch 版本支持 `scaled_dot_product_attention`，就使用更快的内置实现：

```python
y = torch.nn.functional.scaled_dot_product_attention(
    q, k, v,
    attn_mask=None,
    dropout_p=self.dropout if self.training else 0,
    is_causal=True
)
```

这里：

- `is_causal=True`：告诉 PyTorch 自动使用因果遮罩；
- `dropout_p=self.dropout if self.training else 0`：训练时用 dropout，推理时不用；
- 输出 `y` 的形状是 `(B, n_head, T, head_size)`。

你刚开始学习时，不需要先深入 Flash Attention 的 CUDA 优化。先理解下面的手写 attention 分支更重要。

由于不同attention的显存占用太高（会保存完整的注意力矩阵）
普通 attention：先完整算出 T×T 矩阵，再 softmax，再乘 V
Flash Attention：分块计算，不显式保存完整 T×T 矩阵

### 4.6 手写 attention 分支

如果没有 Flash Attention，就用手写实现：

```python
att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
```

形状：

```text
q:                  (B, n_head, T, head_size)
k.transpose(-2,-1): (B, n_head, head_size, T)
att:                (B, n_head, T, T)
```

`att[b, h, i, j]` 表示：

```text
第 b 个样本中，第 h 个 head，位置 i 对位置 j 的注意力分数
```

也就是说，每个 token 都会对序列中其他 token 打分。

### 4.7 因果 mask

GPT 是自回归语言模型，训练目标是预测下一个 token。

所以位置 `i` 不能看到位置 `i+1`、`i+2` 等未来信息。

源码里如果不用 Flash Attention，就注册了一个下三角矩阵：

```python
self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                            .view(1, 1, config.block_size, config.block_size))
```

比如 `T = 4` 时，下三角 mask 是：

```text
1 0 0 0
1 1 0 0
1 1 1 0
1 1 1 1
```

含义：

- 第 0 个位置只能看第 0 个位置；
- 第 1 个位置能看第 0、1 个位置；
- 第 2 个位置能看第 0、1、2 个位置；
- 第 3 个位置能看第 0、1、2、3 个位置。

应用 mask：

```python
att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
```

把不能看的位置设置成负无穷。

之后：

```python
att = F.softmax(att, dim=-1)
```

softmax 后，负无穷位置的概率会变成 0。

### 4.8 用注意力权重加权求和 V

源码：

```python
y = att @ v
```

形状：

```text
att: (B, n_head, T, T)
v:   (B, n_head, T, head_size)
y:   (B, n_head, T, head_size)
```

每个位置得到一个新的向量，这个向量融合了它能看到的历史位置的信息。

### 4.9 把多个 head 拼回去

源码：

```python
y = y.transpose(1, 2).contiguous().view(B, T, C)
```

形状变化：

```text
(B, n_head, T, head_size)
-> transpose(1,2)
(B, T, n_head, head_size)
-> view(B,T,C)
(B, T, C)
```

这一步把多个 head 的结果重新拼回一个 `C` 维向量。

### 4.10 输出投影

源码：

```python
y = self.resid_dropout(self.c_proj(y))
```

`self.c_proj` 是：

```python
nn.Linear(config.n_embd, config.n_embd)
```

它把拼接后的多头结果再混合一次。

形状不变：

```text
(B, T, C) -> (B, T, C)
```

---

## 5. `MLP`

源码：

```python
class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x
```

### 5.1 MLP 在 Transformer 里做什么

注意力层主要负责“token 与 token 之间的信息交互”。

MLP 主要负责“对每个 token 自己的隐藏向量做非线性变换”。

也就是说：

- attention 会混合不同位置的信息；
- MLP 不直接混合时间位置，只对每个位置的向量独立处理。

### 5.2 为什么先扩展到 4 倍维度

源码：

```python
self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
```

形状变化：

```text
x:      (B, T, C)
c_fc:   (B, T, 4C)
GELU:   (B, T, 4C)
c_proj: (B, T, C)
dropout:(B, T, C)
```

这是一种常见 Transformer 设计：先升维，让模型在更大的中间空间里做非线性变换，再降回原维度，方便残差连接。

### 5.3 GELU 是什么

`nn.GELU()` 是激活函数。

激活函数的作用是加入非线性。如果没有激活函数，多层线性层叠起来本质上仍然可以合成一个线性变换。

GELU 是 Transformer/GPT 常用激活函数，比 ReLU 更平滑。

GELU(x)=x*$\phi$x#比ReLU更平滑的非线性函数

---

## 6. `Block`

源码：

```python
class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x
```

这是一个完整的 GPT decoder block。

### 6.1 Block 的数据流

可以写成：

```text
x
-> LayerNorm
-> Causal Self-Attention
-> residual add
-> LayerNorm
-> MLP
-> residual add
-> output
```

对应源码：

```python
x = x + self.attn(self.ln_1(x))
x = x + self.mlp(self.ln_2(x))
```

### 6.2 残差连接是什么

`x + something(x)` 就是残差连接。

直观理解：

```text
新表示 = 原来的表示 + 本层学到的改动
```

这样模型不需要每层都从零重写表示，而是在已有表示上逐步修正。

残差连接的作用：

- 让深层网络更容易训练；
- 让梯度更容易往前传播；
- 允许某些层在需要时接近“什么都不改”；
- 保留原始信息通道。

### 6.3 为什么这里是 Pre-LN

这两行是：

```python
x = x + self.attn(self.ln_1(x))
x = x + self.mlp(self.ln_2(x))
```

也就是先 LayerNorm，再进入子层。

这叫 Pre-LN Transformer。

另一种写法是 Post-LN：

```text
x = LayerNorm(x + Attention(x))
```

nanoGPT 使用 Pre-LN，训练更稳定，尤其是较深模型。

### 6.4 一个 Block 中形状不变

整个 Block 输入输出形状都是：

```text
(B, T, C)
```

这是残差连接能成立的前提：子层输出必须和 `x` 形状一致。

---

## 7. `GPTConfig`

源码：

```python
@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True
```

### 7.1 `@dataclass`

`@dataclass` 是 Python 标准库提供的语法，用来快速定义“只存配置字段”的类。

有了它，可以直接写：

```python
config = GPTConfig(n_layer=6, n_head=6, n_embd=384)
```

不用手写一堆：

```python
def __init__(self, block_size=1024, ...):
    self.block_size = block_size
```

### 7.2 各配置项含义

| 字段 | 含义 | 影响 |
|---|---|---|
| `block_size` | 最大上下文长度 | 越大能看越长文本，但注意力计算更贵 |
| `vocab_size` | 词表大小 | 影响 embedding 和输出层大小 |
| `n_layer` | Block 层数 | 越大模型越深 |
| `n_head` | 注意力头数 | 越大并行注意力子空间越多 |
| `n_embd` | hidden size | 越大每个 token 表示越宽 |
| `dropout` | 随机丢弃比例 | 训练正则化，推理时关闭 |
| `bias` | Linear/LayerNorm 是否使用 bias | GPT-2 使用 True |

---

## 8. `GPT.__init__`

`GPT` 是整个模型主体。

### 8.1 初始化检查

源码：

```python
assert config.vocab_size is not None
assert config.block_size is not None
self.config = config
```

确保必须知道：

- token id 范围；
- 最大上下文长度。

### 8.2 Transformer 主体

源码：

```python
self.transformer = nn.ModuleDict(dict(
    wte = nn.Embedding(config.vocab_size, config.n_embd),
    wpe = nn.Embedding(config.block_size, config.n_embd),
    drop = nn.Dropout(config.dropout),
    h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
    ln_f = LayerNorm(config.n_embd, bias=config.bias),
))
```

逐个看：

#### `wte`: token embedding

```python
wte = nn.Embedding(config.vocab_size, config.n_embd)
```

把 token id 变成向量。

```text
idx:     (B, T)
tok_emb: (B, T, C)
```

#### `wpe`: position embedding

```python
wpe = nn.Embedding(config.block_size, config.n_embd)
```

把位置编号变成向量。

```text
pos:     (T,)
pos_emb: (T, C)
```

注意：nanoGPT 这里用的是 **learned positional embedding**，也就是可学习的位置向量，不是原始 Transformer 论文里的 sinusoidal position encoding。

#### `drop`

```python
drop = nn.Dropout(config.dropout)
```

训练时随机把一部分元素置 0，用于正则化。

推理时 `model.eval()` 后 dropout 会自动关闭。

#### `h`

```python
h = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
```

创建 `n_layer` 个 Transformer Block。

如果 `n_layer=12`，就是 12 层。

#### `ln_f`

最后再做一次 LayerNorm。

这是 GPT 系列常见结构。

### 8.3 `lm_head`

源码：

```python
self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
```

它把每个位置的隐藏向量映射成词表上的 logits。

形状：

```text
x:      (B, T, C)
logits: (B, T, vocab_size)
```

`logits[b, t, v]` 表示：

```text
第 b 条序列的第 t 个位置，下一个 token 是 v 的未归一化分数
```

注意 logits 不是概率。需要经过 softmax 才是概率。

### 8.4 Weight tying

源码：

```python
self.transformer.wte.weight = self.lm_head.weight
```

这叫 weight tying。

含义是：

```text
输入 token embedding 的权重
和
输出词表分类层的权重
共享同一份参数
```

为什么可以这样？

输入层做的是：

```text
token id -> token vector
```

输出层做的是：

```text
hidden vector -> 每个 token 的分数
```

两者都和“词表中每个 token 的向量表示”有关，所以可以共享权重。

好处：

- 减少参数量；
- 常见于语言模型；
- 有时还能改善泛化。

### 8.5 初始化权重

源码：

```python
self.apply(self._init_weights)
```

`self.apply(fn)` 会递归遍历所有子模块，对每个子模块调用 `fn(module)`。

`_init_weights` 中：

```python
if isinstance(module, nn.Linear):
    torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    if module.bias is not None:
        torch.nn.init.zeros_(module.bias)
elif isinstance(module, nn.Embedding):
    torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
```

含义：

- Linear 权重用均值 0、标准差 0.02 的正态分布初始化；
- Linear bias 初始化为 0；
- Embedding 权重也用正态分布初始化。

### 8.6 特殊初始化 `c_proj.weight`

源码：

```python
for pn, p in self.named_parameters():
    if pn.endswith('c_proj.weight'):
        torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))
```

这里对每个 block 里的投影层做更小尺度的初始化。

`c_proj` 出现在：

- attention 输出投影；
- MLP 输出投影。

这些输出会进入残差连接。模型层数越深，残差路径累积越多，所以用更小初始化让训练开始时更稳定。

---

## 9. `get_num_params`

源码：

```python
def get_num_params(self, non_embedding=True):
    n_params = sum(p.numel() for p in self.parameters())
    if non_embedding:
        n_params -= self.transformer.wpe.weight.numel()
    return n_params
```

### 9.1 `p.numel()`

`numel()` 返回 tensor 里元素总数。

例如：

```text
shape = (10, 20)
numel = 200
```

所以：

```python
sum(p.numel() for p in self.parameters())
```

就是统计模型所有参数数量。

### 9.2 为什么默认减掉 position embedding

注释里说：

- 默认统计 non-embedding 参数；
- 减掉 position embedding；
- token embedding 原本也可以减，但因为和 `lm_head` 共享权重，所以仍然保留。

这只是统计口径问题，不影响模型计算。

---

## 10. `GPT.forward()`

这是整个模型最核心的前向传播。

源码：

```python
def forward(self, idx, targets=None):
```

输入：

- `idx`: token id，形状 `(B, T)`；
- `targets`: 训练时的目标 token id，形状也是 `(B, T)`；推理时可以为 `None`。

### 10.1 读取 device 和形状

```python
device = idx.device
b, t = idx.size()
```

`idx.device` 表示这个 tensor 在哪里，例如：

```text
cpu
cuda:0
mps
```

后面创建 `pos` 时要放在同一个 device，否则会报设备不一致错误。

### 10.2 检查序列长度

```python
assert t <= self.config.block_size
```

模型的位置 embedding 只定义到 `block_size`。

如果输入长度超过 `block_size`，就没有对应的位置向量。

### 10.3 创建位置编号

```python
pos = torch.arange(0, t, dtype=torch.long, device=device)
```

如果 `t=4`：

```text
pos = [0, 1, 2, 3]
shape: (4,)
```

### 10.4 token embedding

```python
tok_emb = self.transformer.wte(idx)
```

如果：

```text
idx: (B, T)
```

那么：

```text
tok_emb: (B, T, C)
```

每个 token id 被映射成一个向量。

### 10.5 position embedding

```python
pos_emb = self.transformer.wpe(pos)
```

如果：

```text
pos: (T,)
```

那么：

```text
pos_emb: (T, C)
```

### 10.6 为什么 `tok_emb + pos_emb` 可以相加

源码：

```python
x = self.transformer.drop(tok_emb + pos_emb)
```

形状：

```text
tok_emb: (B, T, C)
pos_emb:    (T, C)
```

它们维度不完全一样，但 PyTorch 会自动广播。

`pos_emb` 会被看成：

```text
(1, T, C)
```

然后复制到 batch 维度，与每个样本相加：

```text
(B, T, C) + (1, T, C) -> (B, T, C)
```

这一步的含义是：

```text
每个 token 的最终输入表示 = token 本身的语义向量 + 它所在位置的位置向量
```

没有位置向量，Transformer 本身不知道 token 的先后顺序。

### 10.7 经过所有 Block

```python
for block in self.transformer.h:
    x = block(x)
```

每个 block 输入输出都是：

```text
(B, T, C)
```

所以经过 `n_layer` 层以后形状仍然是：

```text
x: (B, T, C)
```

但里面的表示已经融合了上下文信息。

### 10.8 最后一层 LayerNorm

```python
x = self.transformer.ln_f(x)
```

形状不变：

```text
(B, T, C)
```

### 10.9 训练时：计算所有位置的 logits 和 loss

源码：

```python
if targets is not None:
    logits = self.lm_head(x)
    loss = F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        targets.view(-1),
        ignore_index=-1
    )
```

先看 logits：

```text
x:      (B, T, C)
logits: (B, T, vocab_size)
```

训练时每个位置都要预测下一个 token，所以所有位置都要算 logits。

### 10.10 `cross_entropy` 为什么要 `.view(-1, vocab_size)`

PyTorch 的 `F.cross_entropy` 通常期待输入：

```text
input:  (N, num_classes)
target: (N,)
```

但现在：

```text
logits:  (B, T, vocab_size)
targets: (B, T)
```

所以要把前两个维度压平：

```python
logits.view(-1, logits.size(-1))
```

变成：

```text
(B*T, vocab_size)
```

同时：

```python
targets.view(-1)
```

变成：

```text
(B*T,)
```

这相当于把 batch 内所有 token 位置都当成一个分类样本。

### 10.11 `ignore_index=-1`

```python
ignore_index=-1
```

表示如果某个 target 是 `-1`，这个位置不参与 loss。

这在某些任务中很有用，例如只想训练部分位置。

### 10.12 推理时：只算最后一个位置

源码：

```python
else:
    logits = self.lm_head(x[:, [-1], :])
    loss = None
```

推理生成下一个 token 时，只需要最后一个位置的预测。

形状：

```text
x:                (B, T, C)
x[:, [-1], :]:    (B, 1, C)
logits:           (B, 1, vocab_size)
```

为什么用 `[-1]` 而不是 `-1`？

```python
x[:, -1, :]
```

会得到：

```text
(B, C)
```

时间维度被挤掉了。

而：

```python
x[:, [-1], :]
```

会保留时间维：

```text
(B, 1, C)
```

这让训练和推理时的 logits 维度更一致。

---

## 11. 训练输入和目标为什么错位

虽然这部分主要在 `train.py`，但理解 `model.py` 的 loss 必须知道这一点。

语言模型训练时通常有：

```text
输入 x:  [t0, t1, t2, t3]
目标 y:  [t1, t2, t3, t4]
```

也就是：

```text
模型看到当前位置及其左边上下文，预测下一个 token
```

所以 `forward(idx, targets)` 中：

- `idx` 是输入 token；
- `targets` 是每个位置应该预测出来的下一个 token。

模型输出：

```text
logits: (B, T, vocab_size)
```

对应每个位置预测下一个 token 的分类分数。

---

## 12. `crop_block_size`

源码：

```python
def crop_block_size(self, block_size):
    assert block_size <= self.config.block_size
    self.config.block_size = block_size
    self.transformer.wpe.weight = nn.Parameter(self.transformer.wpe.weight[:block_size])
    for block in self.transformer.h:
        if hasattr(block.attn, 'bias'):
            block.attn.bias = block.attn.bias[:,:,:block_size,:block_size]
```

这个函数用于把模型最大上下文长度裁小。

比如加载 GPT-2 权重时，原始 `block_size=1024`，但你想在小实验里只用 `block_size=256`，就可以裁掉多余的位置 embedding。

会改两处：

1. `wpe.weight`

```text
原来: (1024, C)
裁后: (block_size, C)
```

2. 手写 attention 分支里的 causal mask

```text
原来: (1, 1, 1024, 1024)
裁后: (1, 1, block_size, block_size)
```

---

## 13. `from_pretrained`

这个方法用于从 Hugging Face 加载 GPT-2 系列权重。

```python
@classmethod
def from_pretrained(cls, model_type, override_args=None):
```

### 13.1 `@classmethod`

普通方法的第一个参数是 `self`，表示已经创建出来的对象。

类方法的第一个参数是 `cls`，表示类本身。

所以可以这样调用：

```python
model = GPT.from_pretrained("gpt2")
```

不需要先手动：

```python
model = GPT(config)
```

### 13.2 支持的模型类型

源码：

```python
assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
```

然后根据模型类型设置：

```text
gpt2:        12 layers, 12 heads, 768 dim
gpt2-medium: 24 layers, 16 heads, 1024 dim
gpt2-large:  36 layers, 20 heads, 1280 dim
gpt2-xl:     48 layers, 25 heads, 1600 dim
```

### 13.3 为什么强制 `vocab_size=50257`

GPT-2 原始词表大小是 50257，所以加载 GPT-2 checkpoint 时必须一致。

```python
config_args['vocab_size'] = 50257
config_args['block_size'] = 1024
config_args['bias'] = True
```

如果形状不一致，权重就无法复制。

### 13.4 `state_dict`

源码：

```python
sd = model.state_dict()
sd_hf = model_hf.state_dict()
```

`state_dict()` 是 PyTorch 模型中所有参数和 buffer 的字典。

大概形式：

```text
{
  "transformer.wte.weight": tensor(...),
  "transformer.h.0.attn.c_attn.weight": tensor(...),
  ...
}
```

加载预训练权重，本质上就是把 Hugging Face 模型的参数复制到 nanoGPT 模型对应的位置。

### 13.5 为什么有些权重要转置

源码：

```python
transposed = [
    'attn.c_attn.weight',
    'attn.c_proj.weight',
    'mlp.c_fc.weight',
    'mlp.c_proj.weight'
]
```

注释说 Hugging Face / OpenAI GPT-2 中某些层使用的是类似 `Conv1D` 的实现，而 nanoGPT 使用标准 `nn.Linear`。

两边权重矩阵布局不一样，所以复制时需要：

```python
sd[k].copy_(sd_hf[k].t())
```

`.t()` 是二维矩阵转置。

### 13.6 `torch.no_grad()`

复制权重时：

```python
with torch.no_grad():
    sd[k].copy_(...)
```

意思是：这段操作不需要记录梯度。

因为加载权重不是训练步骤，不需要反向传播。

---

## 14. `configure_optimizers`

这个函数给训练脚本创建 AdamW optimizer。

```python
def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
```

### 14.1 `named_parameters()`

源码：

```python
param_dict = {pn: p for pn, p in self.named_parameters()}
```

`named_parameters()` 会返回：

```text
(参数名, 参数 tensor)
```

例如：

```text
"transformer.wte.weight", tensor(...)
"transformer.h.0.ln_1.weight", tensor(...)
```

### 14.2 只保留需要梯度的参数

```python
param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
```

如果某些参数被冻结，`requires_grad=False`，就不会交给 optimizer。

### 14.3 为什么分成 decay 和 no decay

源码：

```python
decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
```

规则：

- 二维及以上参数使用 weight decay；
- 一维参数不使用 weight decay。

对应直觉：

| 参数类型 | 形状 | 是否 weight decay |
|---|---:|---|
| Linear weight | `(out, in)` | 是 |
| Embedding weight | `(vocab, C)` | 是 |
| bias | `(C,)` | 否 |
| LayerNorm weight | `(C,)` | 否 |

Weight decay 是一种正则化，倾向于让权重不要太大。但对 bias 和 LayerNorm 参数通常不做 decay。

### 14.4 AdamW

源码：

```python
optimizer = torch.optim.AdamW(
    optim_groups,
    lr=learning_rate,
    betas=betas,
    **extra_args
)
```

AdamW 是训练 Transformer 很常用的优化器。

`optim_groups` 允许不同参数组使用不同 weight decay。

### 14.5 fused AdamW

源码：

```python
fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
use_fused = fused_available and device_type == 'cuda'
```

如果 PyTorch 支持并且设备是 CUDA，就使用 fused 版本，通常更快。

如果你在 Mac 的 MPS 上跑，这里一般不会启用 fused AdamW。

---

## 15. `estimate_mfu`

```python
def estimate_mfu(self, fwdbwd_per_iter, dt):
```

MFU 是 Model FLOPs Utilization，大致表示模型实际用了多少硬件算力。

这个函数主要用于性能估算，不是理解 GPT 架构的第一优先级。

你现在可以先记：

- 它根据参数量、层数、head 数、block size 粗略估算一次迭代 FLOPs；
- 再除以 A100 bfloat16 峰值算力；
- 返回一个比例。

对于初学模型结构，这部分可以放后面。

---

## 16. `generate`

这是推理生成函数。

```python
@torch.no_grad()
def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
```

### 16.1 `@torch.no_grad()`

生成文本时不训练，不需要梯度。

`@torch.no_grad()` 会关闭梯度记录：

- 更省显存；
- 更快；
- 不会构建反向传播计算图。

### 16.2 输入输出

输入：

```text
idx: (B, T)
```

表示已有上下文 token id。

输出：

```text
idx: (B, T + max_new_tokens)
```

每循环一次生成一个新 token。

### 16.3 如果上下文太长就裁剪

源码：

```python
idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
```

如果当前序列长度超过 `block_size`，只保留最后 `block_size` 个 token。

因为模型最多只能处理这么长的上下文。

### 16.4 前向传播得到 logits

```python
logits, _ = self(idx_cond)
```

这里没有传 `targets`，所以会走 `forward()` 的推理分支：

```text
logits: (B, 1, vocab_size)
```

然后：

```python
logits = logits[:, -1, :] / temperature
```

变成：

```text
logits: (B, vocab_size)
```

### 16.5 temperature

```python
logits = logits / temperature
```

`temperature` 控制采样随机性：

| temperature | 效果 |
|---:|---|
| 小于 1 | 分布更尖锐，更保守 |
| 等于 1 | 原始分布 |
| 大于 1 | 分布更平，更随机 |

如果 temperature 很小，模型更倾向于选最高概率 token。

### 16.6 top-k

源码：

```python
if top_k is not None:
    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
    logits[logits < v[:, [-1]]] = -float('Inf')
```

含义：

只保留概率最高的 `k` 个 token，其余 token 的 logits 设为负无穷。

softmax 后，被设为负无穷的位置概率为 0。

例如 `top_k=50`：

```text
每一步只从模型最看好的 50 个 token 中采样
```

### 16.7 softmax 和 multinomial

```python
probs = F.softmax(logits, dim=-1)
idx_next = torch.multinomial(probs, num_samples=1)
```

`softmax` 把 logits 变成概率分布。

`torch.multinomial` 根据概率分布随机采样。

形状：

```text
probs:    (B, vocab_size)
idx_next:(B, 1)
```

### 16.8 拼接新 token

```python
idx = torch.cat((idx, idx_next), dim=1)
```

沿时间维拼接：

```text
原 idx:      (B, T)
idx_next:    (B, 1)
拼接后 idx:  (B, T+1)
```

循环 `max_new_tokens` 次后，就生成了指定数量的新 token。

---

## 17. 一次完整 forward 的形状总览

假设：

```text
B = 2
T = 4
vocab_size = 100
n_embd = C = 12
n_head = 3
head_size = 4
n_layer = 2
```

输入：

```text
idx: (2, 4)
```

### 17.1 Embedding

```text
tok_emb = wte(idx): (2, 4, 12)
pos = [0,1,2,3]:   (4,)
pos_emb = wpe(pos): (4, 12)
x = tok_emb + pos_emb: (2, 4, 12)
```

### 17.2 进入一个 Block

```text
ln_1(x): (2, 4, 12)
```

QKV：

```text
c_attn(x): (2, 4, 36)
q,k,v:     each (2, 4, 12)
```

分头：

```text
q,k,v: (2, 3, 4, 4)
```

注意力：

```text
att = q @ k^T: (2, 3, 4, 4)
y = att @ v:   (2, 3, 4, 4)
```

拼回：

```text
y: (2, 4, 12)
```

残差：

```text
x = x + attn(...): (2, 4, 12)
```

MLP：

```text
ln_2(x): (2, 4, 12)
c_fc:    (2, 4, 48)
gelu:    (2, 4, 48)
c_proj:  (2, 4, 12)
dropout: (2, 4, 12)
```

残差：

```text
x = x + mlp(...): (2, 4, 12)
```

### 17.3 输出层

经过所有 block 后：

```text
x: (2, 4, 12)
```

最后 LayerNorm：

```text
x: (2, 4, 12)
```

训练时：

```text
logits = lm_head(x): (2, 4, 100)
targets:             (2, 4)
cross_entropy 输入:   (8, 100)
cross_entropy 目标:   (8,)
```

推理时：

```text
x[:, [-1], :]: (2, 1, 12)
logits:        (2, 1, 100)
```

---
## 18. 把 GPT decoder 的每个子层拆开理解

你后面想系统学习 Transformer，可以按这个顺序拆：

### 18.1 Token embedding

要理解的问题：

- token id 为什么不能直接输入神经网络？
- embedding 矩阵的形状为什么是 `(vocab_size, n_embd)`？
- token embedding 是查表还是矩阵乘法？
- embedding 权重是如何训练出来的？

对应代码：

```python
self.transformer.wte = nn.Embedding(config.vocab_size, config.n_embd)
tok_emb = self.transformer.wte(idx)
```

### 18.2 Position embedding / position encoding

要理解的问题：

- Transformer 为什么需要位置信息？
- learned position embedding 和 sinusoidal position encoding 有什么区别？
- 为什么 `pos_emb` 的形状是 `(T, C)`，但可以和 `(B, T, C)` 相加？
- `block_size` 为什么限制最大上下文？

对应代码：

```python
self.transformer.wpe = nn.Embedding(config.block_size, config.n_embd)
pos = torch.arange(0, t, dtype=torch.long, device=device)
pos_emb = self.transformer.wpe(pos)
x = tok_emb + pos_emb
```

### 18.3 Causal self-attention

要理解的问题：

- Q、K、V 各自是什么？
- 为什么要除以 `sqrt(head_size)`？
- mask 为什么是下三角？
- 为什么输出形状仍然是 `(B, T, C)`？
- 多头注意力是不是简单复制多个 attention？

对应代码：

```python
q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
att = att.masked_fill(mask == 0, float('-inf'))
att = F.softmax(att, dim=-1)
y = att @ v
```

### 18.4 MLP / Feed Forward Network

要理解的问题：

- 为什么 attention 后还需要 MLP？
- 为什么中间维度是 4 倍？
- GELU 和 ReLU 有什么区别？
- MLP 是否混合不同 token 位置？

对应代码：

```python
x = self.c_fc(x)
x = self.gelu(x)
x = self.c_proj(x)
```

### 18.5 LayerNorm

要理解的问题：

- LayerNorm 对哪个维度归一化？
- 它和 BatchNorm 的区别是什么？
- 为什么 Transformer 里常用 LayerNorm？
- Pre-LN 和 Post-LN 有什么不同？

对应代码：

```python
x = x + self.attn(self.ln_1(x))
x = x + self.mlp(self.ln_2(x))
```

### 18.6 Residual connection

要理解的问题：

- 为什么是 `x + 子层输出`？
- 残差连接如何帮助深层模型训练？
- 为什么 attention 和 MLP 输出都必须回到 `C` 维？

对应代码：

```python
x = x + self.attn(...)
x = x + self.mlp(...)
```

### 18.7 LM head

要理解的问题：

- hidden state 如何变成词表预测？
- logits 和 probability 有什么区别？
- 为什么训练时所有位置都算 logits，推理时只算最后一个位置？
- weight tying 为什么合理？

对应代码：

```python
logits = self.lm_head(x)
loss = F.cross_entropy(...)
```

---

## 19. 这个文件和 `train.py` 怎么接上

`model.py` 定义模型：

```python
model = GPT(config)
```

`train.py` 会做这些事：

```text
1. 准备 batch
2. 调用 logits, loss = model(x, y)
3. loss.backward()
4. optimizer.step()
5. optimizer.zero_grad()
```

这里 `model.py` 只负责：

```text
x, y -> logits, loss
```

不负责训练循环。

所以读代码时可以这样分工：

```text
model.py: 模型结构和前向传播
train.py: 怎么训练这个模型
sample.py: 怎么用模型生成文本
prepare.py: 文本怎么变成 token
```

---

## 20. 初学者容易误解的点

### 20.1 `C` 不是类别数

在这个文件里：

```python
B, T, C = x.size()
```

`C` 是 embedding dimension，不是 classification classes。

真正的类别数是：

```text
vocab_size
```

### 20.2 `logits` 不是概率

`lm_head` 输出的是 logits：

```text
(B, T, vocab_size)
```

它们是未归一化分数，不要求加起来等于 1。

只有经过：

```python
F.softmax(logits, dim=-1)
```

才是概率。

### 20.3 Attention mask 不是把 token 删除

mask 是把不能看的位置分数设为负无穷。

softmax 后这些位置概率为 0。

token 还在张量里，只是不会被当前 token 关注。

### 20.4 `Dropout` 在训练和推理中行为不同

训练时：

```python
model.train()
```

Dropout 会随机置 0。

推理时：

```python
model.eval()
```

Dropout 会关闭。

所以生成文本前通常要：

```python
model.eval()
```

### 20.5 GPT 不是一次“输出一篇文章”

模型每次本质上是在预测：

```text
给定上下文，下一个 token 的概率分布
```

`generate()` 只是把这个动作重复很多次：

```text
预测一个 token -> 拼到输入后面 -> 再预测下一个
```

---

## 21. 推荐的学习实验

下面这些实验适合你基于这 300 行代码逐步扩展。

### 21.1 只跑一个很小的模型并打印形状

目标：确认每一步维度变化。

可以在 `forward()` 和 `CausalSelfAttention.forward()` 中临时加：

```python
print("x", x.shape)
print("q", q.shape)
print("att", att.shape)
```

建议配置：

```text
n_layer = 2
n_head = 2
n_embd = 64
block_size = 32
batch_size = 4
```

### 21.2 单独复现 LayerNorm

目标：理解归一化发生在最后一维。

自己写一个小函数：

```python
mean = x.mean(dim=-1, keepdim=True)
var = x.var(dim=-1, keepdim=True, unbiased=False)
y = (x - mean) / torch.sqrt(var + 1e-5)
```

然后和 `F.layer_norm` 对比。

### 21.3 单独复现 mask attention

目标：理解下三角 mask。

用很小矩阵：

```text
B=1, n_head=1, T=4, head_size=2
```

打印：

- `q @ k.T`；
- mask 前的 `att`；
- mask 后的 `att`；
- softmax 后的注意力权重。

### 21.4 替换 position embedding

目标：理解 learned position embedding 和 sinusoidal encoding 的区别。

可以尝试把：

```python
nn.Embedding(config.block_size, config.n_embd)
```

替换成固定 sinusoidal 位置编码。

### 21.5 改 MLP 扩展倍数

源码默认：

```text
C -> 4C -> C
```

可以尝试：

```text
C -> 2C -> C
C -> 8C -> C
```

观察参数量、loss、训练速度变化。

### 21.6 改生成策略

在 `generate()` 中可以扩展：

- greedy decoding；
- top-p / nucleus sampling；
- repetition penalty；
- temperature schedule。

但建议先把现有 top-k 和 multinomial 完全理解。

---

## 22. 建议的精读顺序

如果你刚开始学 PyTorch 和 Transformer，不建议从第一行顺序读到最后一行。

推荐顺序：

```text
1. GPTConfig
2. GPT.__init__
3. GPT.forward
4. Block
5. LayerNorm
6. MLP
7. CausalSelfAttention
8. generate
9. configure_optimizers
10. from_pretrained
11. estimate_mfu
```

原因：

- 先知道整体模型由什么组成；
- 再看数据如何从 `idx` 流到 `logits`；
- 再深入每个子模块；
- 最后看工程辅助函数。

---

## 23. 一句话总结每个类和函数

| 名称 | 一句话作用 |
|---|---|
| `LayerNorm` | 对每个 token 的隐藏向量做层归一化 |
| `CausalSelfAttention` | 让每个 token 只能关注自己和左边历史 token |
| `MLP` | 对每个 token 的隐藏向量做非线性变换 |
| `Block` | 一个 GPT decoder block：Pre-LN attention + Pre-LN MLP + 残差 |
| `GPTConfig` | 保存模型超参数 |
| `GPT.__init__` | 搭建完整模型结构 |
| `GPT.forward` | 定义训练/推理时从 token id 到 logits/loss 的过程 |
| `crop_block_size` | 裁剪最大上下文长度 |
| `from_pretrained` | 从 Hugging Face 加载 GPT-2 权重 |
| `configure_optimizers` | 创建带参数分组的 AdamW |
| `estimate_mfu` | 粗略估算硬件算力利用率 |
| `generate` | 自回归地一个 token 一个 token 生成文本 |

---

## 24. 你后续可以按专题继续拆

建议后续单独建这些笔记：

```text
01 token embedding 详解
02 position embedding 和 position encoding
03 self-attention 从矩阵乘法到多头注意力
04 causal mask 为什么能防止偷看未来
05 Transformer MLP / FFN
06 LayerNorm 和 BatchNorm 对比
07 residual connection 为什么能训练深层网络
08 GPT decoder block 完整数据流
09 logits、softmax、cross entropy
10 自回归生成、temperature、top-k、top-p
```

这份 `model.py` 笔记可以作为总览，后续每个专题再展开。

---

## 25. 自测问题

读完这份笔记后，建议你检查自己能不能回答：

1. `idx` 为什么是 `(B, T)`，而 `tok_emb` 为什么变成 `(B, T, C)`？
2. `pos_emb` 是 `(T, C)`，为什么能和 `(B, T, C)` 相加？
3. `q, k, v` 为什么先是 `(B, T, C)`，然后变成 `(B, n_head, T, head_size)`？
4. `att` 为什么是 `(B, n_head, T, T)`？
5. causal mask 为什么是下三角矩阵？
6. `att @ v` 的输出为什么是 `(B, n_head, T, head_size)`？
7. 多头结果为什么能重新拼成 `(B, T, C)`？
8. MLP 为什么先升维到 `4C` 再降回 `C`？
9. `x = x + self.attn(self.ln_1(x))` 里残差连接要求什么形状条件？
10. 训练时为什么 `logits` 是 `(B, T, vocab_size)`？
11. `F.cross_entropy` 前为什么要把 logits reshape 成 `(B*T, vocab_size)`？
12. 推理时为什么只用最后一个位置的 logits？
13. `generate()` 为什么要把新采样的 token 拼回 `idx`？
14. `temperature` 和 `top_k` 分别控制生成过程的什么？
15. nanoGPT 的 position embedding 和原始 Transformer 的 sinusoidal encoding 有什么区别？

如果这些问题都能答出来，你就已经真正读懂了 `model.py` 的主干。
