# 注意力机制与 Transformer · 当前词究竟能看见谁

[[01-课程与知识笔记/04-大模型与Agent/01-数学与深度学习基础/00-知识地图|知识地图]]　·　[[01-课程与知识笔记/04-大模型与Agent/01-数学与深度学习基础/10-循环神经网络|上篇 · 循环神经网络]]　·　[[01-课程与知识笔记/04-大模型与Agent/01-数学与深度学习基础/12-优化算法|下篇 · 优化算法]]

输入三个位置。第一个位置只有自己的信息，第二个可以参考前两个，第三个可以用全部三个。即使训练时一次性读入整句话，也可以通过掩码使每个位置只使用允许的信息。先把注意力算成三次加权平均，再看它如何组成 Transformer。

## 用一把尺子比较候选

查询 $q$ 表示当前要找什么，键 $k_i$ 用于和查询比较，值 $v_i$ 是实际取回的内容。注意力先把可见位置的匹配分数归一化，再用它们对值求加权和。

$$
S=\frac{QK^\top}{\sqrt{d_k}}+M,\qquad
A_{ij}=\frac{\exp(S_{ij})}{\sum_j\exp(S_{ij})},\qquad
Y=AV.
$$

若 $q,k$ 分量近似独立、零均值、单位方差，点积是 $d_k$ 项之和，方差约为 $d_k$。除以 $\sqrt{d_k}$ 后量级更稳定，降低大分数让 softmax 过早饱和的风险。行索引对应查询位置，列对应被读的位置。归一化沿最后一维进行。

## 先让所有匹配分数相同

给三个位置的值分别设为 2、4、12，所有点积取 0，未来位置加负无穷。第一个位置只能取到 2。第二个位置取前两项平均，得到 3。第三个位置取三项平均，得到 6。

![比较无掩码与因果掩码下的逐行归一化权重和输出](assets/dl-mask.svg)

若先对三个位置做 softmax 再把未来置零，第一行的权重和会变成 1/3，结果也会错误地变小。要在归一化之前屏蔽，且保证每个有效查询至少有一个可读位置。全是负无穷的行用朴素 softmax 会得到非有限值。

```python
import math
import torch
import torch.nn.functional as F

def causal(q, k, v):
    t = q.size(-2)
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    future = torch.ones(t, t, dtype=torch.bool, device=q.device).triu(1)
    probs = scores.masked_fill(future, -torch.inf).softmax(-1)
    return probs @ v

q = torch.zeros(1, 1, 3, 2)
k = torch.zeros_like(q)
v = torch.tensor([2., 4., 12.]).reshape(1, 1, 3, 1)
assert causal(q, k, v).flatten().tolist() == [2., 3., 6.]
torch.manual_seed(1)
q, k, v = torch.randn(3, 2, 4, 5, 8).unbind(0)
a = causal(q, k, v)
b = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
torch.testing.assert_close(a, b)
k[:, :, -1, :] += 30
v[:, :, -1, :] -= 100
torch.testing.assert_close(a[:, :, :-1], causal(q, k, v)[:, :, :-1])
```

最后几行相当于把句尾替换成一条很强的干扰。若较早位置的输出改变，就该检查三角方向和归一化轴。显式 `masked_fill` 中 True 表示要覆盖。[PyTorch SDPA 的布尔掩码](https://docs.pytorch.org/docs/2.11/generated/torch.nn.functional.scaled_dot_product_attention.html)中 True 表示允许参加。函数式接口在评估时要显式传 `dropout_p=0.0`。

## 多头到底拆了哪一维

设输入有 2 条句子，每句 5 个 token，隐藏宽度 32，使用 4 个头，每头宽度 8。各头读取同一句的全部可见位置，可以学到不同的匹配方式。

| 操作 | 形状 | 检查点 |
|---|---|---|
| 嵌入后投影 Q、K、V | 各 `[2,5,32]` | 每个位置都产生三种表示 |
| 拆特征，再交换位置轴与头轴 | `[2,4,5,8]` | 每头仍有 5 个位置 |
| 点积与归一化 | `[2,4,5,5]` | 行列都是位置，只有最后一维归一化 |
| 乘 V | `[2,4,5,8]` | 聚合后恢复值的宽度 |
| 换回轴，合头，输出投影 | `[2,5,32]` | 和输入形状匹配，可以做残差加法 |

```python
import torch
from torch import nn
from torch.nn import functional as F

torch.manual_seed(4)
B, T, D, H = 2, 5, 32, 4
x = torch.randn(B, T, D)
proj = nn.Linear(D, 3*D, bias=False)
out = nn.Linear(D, D, bias=False)
qkv = proj(x).reshape(B, T, 3, H, D//H)
q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.)
z = x + out(y.transpose(1, 2).reshape(B, T, D))
assert z.shape == x.shape
print(tuple(q.shape), tuple(z.shape))
```

这里单独验证注意力分支。常见 Pre-LN 块先对输入归一化再计算注意力并加回残差，接着对新状态归一化、通过逐位置前馈网络、再加回残差。注意力混合不同位置的信息，前馈网络在同一位置组合不同特征。

## 位置与训练目标改变了什么

词嵌入表把离散 ID 映射到向量。word2vec 根据邻近词学习表示，GloVe 使用全局共现信息，子词方法让相似词形共享部分信息。单纯查表时，同一个 ID 总是取到同一行。上下文层才让同一个词在不同句子里有不同表示。

没有位置线索和掩码的自注意力，在输入按相同方式重排时输出也随之重排。经典 Transformer 给输入添加位置编码。RoPE 在匹配前旋转 Q、K 的成对维度，位置 $i,j$ 的相对旋转满足 $R_i^\top R_j=R_{j-i}$，让点积包含相对位置。

| 任务 | 可见范围 | 训练时预测什么 |
|---|---|---|
| BERT 掩码语言模型 | 被破坏后的双向上下文 | 被选中的原始词 |
| 自回归生成 | 当前及过去 | 下一个 token |
| 编码器到解码器的交叉注意力 | 解码器查询，源序列提供 K、V | 每一步的目标词 |

对下一词预测，令模型输出为 `[B,T,V]`。训练可用 `logits[:, :-1]` 对齐 `ids[:, 1:]`，展平后送入交叉熵。若上层框架已经自动错位，就不要再手动移一次。最后一步生成时可以复用已算好的 K 和 V，内存代价见第 13 篇。

> [!question]- 因果掩码已经正确，损失仍异常低，先查什么？
> 打印三个位置的输入 ID 和目标 ID。若位置 t 在预测输入本身，模型只要复制当前 token 就能获得低损失。检查标签错位和填充位贡献后再排查模型。

延伸阅读可对照[多头注意力](https://zh.d2l.ai/chapter_attention-mechanisms/multihead-attention.html)与 [[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/Lec03-Transformer架构演进与训练细节|CS336 的结构比较]]。

