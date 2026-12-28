---
title: BPE 分词、GQA 与 RoPE 旋转位置编码推导
summary: 从字节级 BPE 词表合并到旋转位置编码的相对距离内积不变性，串联现代 Decoder-only 大模型的关键结构演进。
created: 2026-12-10
updated: 2026-12-22
order: 90
featured: true
tags:
  - llm-principles
  - transformer
  - cs336
---

## Byte-Level BPE 为什么能消灭 `<unk>`

以 `minbpe` 与 [[Lec01-课程总览与分词器(Tokenization)|CS336 概述与分词]] 的实现为参照，字节级 BPE（Byte-Level Byte Pair Encoding）直接以 UTF-8 的 $256$ 个基础字节（$0 \dots 255$）作为初始词表，并在预分词（Pre-tokenization 正则切分，防止跨标点/换行错误合并）后的词块内迭代统计最高频相邻 token 对 $(u, v) \to w$：

- **词表大小与序列长度的权衡**：词表 $V$ 越大，单 token 压缩率越高（同样文本对应的序列长度 $S$ 更短，直接降低 [[91-PagedAttention与vLLM显存吞吐折中]] 中的注意力计算与 KV Cache 长度），但 Embedding / LM Head 参数矩阵 $2 \times V \times d_{\text{model}}$ 的显存与 Softmax 开销随之线性增长。

## RoPE（旋转位置编码）的相对位置内积性质

设二维子空间上位置 $m$ 的查询向量 $\mathbf{q}_m \in \mathbb{R}^2$ 与位置 $n$ 的键向量 $\mathbf{k}_n \in \mathbb{R}^2$ 写成复数形式，旋转角频率为 $\theta_i = \text{base}^{-2i/d}$。对其施加位置相关的复平面旋转：

$$
f_q(\mathbf{q}, m) = \mathbf{R}_{\Theta, m} \mathbf{q}, \qquad \langle f_q(\mathbf{q}, m), f_k(\mathbf{k}, n) \rangle = \operatorname{Re}\left( \mathbf{q}^* \mathbf{k} \, e^{i(m - n)\theta} \right)
$$

可以看到：虽然旋转变换**独立地**作用在单侧 token（$\mathbf{q}_m$ 只依赖绝对位置 $m$，$\mathbf{k}_n$ 只依赖绝对位置 $n$，因此完全兼容线性缓存的 KV Cache 增量解码），但两者的注意力点积却**严格只依赖相对距离 $(m - n)$**！

> [!TIP]- GQA（Grouped-Query Attention）在训练与解码期的双重收益
> 将 $H_q$ 个查询头分为 $G$ 组共享 $H_{kv} = G$ 组键值头（介于 MHA 的 $H_{kv}=H_q$ 与 MQA 的 $H_{kv}=1$ 之间），在几乎不损失多头表达能力的前提下，把解码阶段的内存带宽瓶颈（Memory-bound KV 读取量）直接压缩为原来的 $H_{kv} / H_q$。
