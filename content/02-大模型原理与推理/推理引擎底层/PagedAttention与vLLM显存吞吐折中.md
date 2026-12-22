---
title: PagedAttention 与 vLLM 本地量化推理显存—吞吐折中
summary: 推导多轮 Agent 场景下的 KV Cache 显存开销，梳理 PCIe 多卡与异构架构下部署 Qwen / Gemma 的实战参数。
created: 2026-12-18
updated: 2026-12-22
order: 1
tags:
  - llm-infra
  - vllm
  - inference
---

## 多轮 Agent 评测中的 KV Cache 显存计算

在运行 [[Dual-Gate离线自进化与OpenRCA评测]] 或 SWE-bench 多轮工具调用时，单条轨迹上下文常达 $8\text{K} \sim 32\text{K}$ tokens。设模型层数为 $L$、KV 头数为 $H_{kv}$（GQA 架构下 $H_{kv} \ll H_q$，具体结构见 [[Transformer分词与RoPE位置编码推导]]）、单头维度为 $d_h$、精度字节数为 $b$（FP16/BF16 为 $2$），则序列长度 $S$ 的 KV Cache 占用为：

$$
M_{\text{KV}}(S) = 2 \times L \times H_{kv} \times d_h \times S \times b
$$

当传统连续内存预分配按 `max_model_len` 静态预留时，内部碎片与外部碎片可浪费 $60\%$ 以上显存；**PagedAttention** 将 KV Cache 切分为固定大小（如 $16$ tokens）的物理块（Blocks），通过逻辑块表按需映射，并使共享同一 System Prompt（如含长 Skill 说明的 Agent 系统提示词）的多轮请求可通过 **Prefix Caching** 零拷贝复用前缀物理块。

## 集群 Slurm 多卡部署实战检查清单

在无 NVLink 的多机 PCIe GPU 集群（混合 Ampere RTX 3090 与 Turing Tesla T4）上拉起本地回环推理服务时，有四个极易踩坑的硬件边界：

| 硬件/架构因素 | 典型报错或隐患 | 生产脚本规避方案 |
| :--- | :--- | :--- |
| PCIe 双卡无 P2P/NVLink | 自定义 AllReduce 握手挂起或通信异常 | 显式传入 `--disable-custom-all-reduce` 走标准 NCCL |
| 多模态底座跑纯文本评测 | `Qwen3.5-9B` 默认加载视觉编码器额外占用 2~3 GB 显存 | 传入 `--language-model-only` 仅加载语言模型权重 |
| Turing 架构（SM 7.5，如 T4） | 硬件不支持原生 `bfloat16` 导致启动直接抛错 | 自动探测 Compute Capability $< 8$ 时切换 `--dtype half --enforce-eager` |
| 节点驱动与 `cu130` 轮子版本差 | `Driver version too old` | 数据中心卡挂载官方 `cuda-compat-13-0` 用户态前向兼容 `LD_LIBRARY_PATH` |

```bash
vllm serve /data1/xli/model_cache/modelscope/Qwen/Qwen3.5-9B \
  --served-model-name Qwen/Qwen3.5-9B \
  --host 127.0.0.1 --port 18100 \
  --tensor-parallel-size 2 \
  --disable-custom-all-reduce \
  --language-model-only \
  --max-model-len 32768
```

> [!NOTE] 为什么评测驱动必须绑定 `127.0.0.1` 专用端口段？
> 在多租户共享集群上，将评测推理绑定在回环地址 `127.0.0.1:18100-18110` 并在 `httpx` 中强制 `trust_env=False`，既避免暴露未鉴权公网端口，又彻底阻断环境变量里的代理配置劫持本地推理流量。
