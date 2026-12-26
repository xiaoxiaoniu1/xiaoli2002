# CS336（2026 春季版）五大作业实战总目录与实验室集群运行指南

- **课程与题面版本**：Stanford CS336 *Language Modeling from Scratch*（Spring 2026 最新全套题面 `A1 v26.0.3` / `A2 v26.1.3` / `A3 v26.0.5` / `A4 v26.0.1` / `A5 v26.0.0`）
- **开发模式约定**：**方案 B · 全程 Remote-SSH 服务器开发（`xli@10.160.8.128:/data/home/xli/cs336`）+ GitHub 私有仓备份（`xiaoxiaoniu1/CS336`）+ 本地 Obsidian 防剧透实战参考书**
- **配套理论教材总入口**：[00-CS336课程总目录与知识依赖地图](../课程/00-CS336课程总目录与知识依赖地图.md)（共 14 讲图文精修教材）
- **生成日期**：`2026-12-26`

---

## 一、如何使用本套「三层防剧透折叠」作业实战参考书？

CS336 的核心灵魂在于 **From Scratch（从零手搓）**：如果一上来直接看现成代码，很容易失去自己设计数据结构、排查广播维度与定位数值溢出 Bug 的黄金锻炼机会；但如果在某个刁钻边界（比如特殊 Token 重叠切分、RoPE 奇偶配对、Triton BF16 累加类型转换、FSDP 双层预取释放或 GRPO 梯度累积权重）上盲目卡死十几个小时，又会极大消磨学习热情。

为此，本目录下的 **13 篇作业实战笔记**统一采用了**「三层防剧透递进结构」**（在 Obsidian 中阅读体验最佳）：

1. **第一层（默认展开 · 动笔前必读）**：
   - **题面动机、数学/系统机制推导与高清板书图解**：结合 2026 春季官方 PDF 与 B 站精讲视频 1080P 关键帧（每张图下方均附精确到秒的可点击回放时间戳 `?p=P&t=SEC`），把公式与硬件瓶颈彻底讲透；
   - **`tests/adapters.py` 接线契约与 `uv run pytest` 验收命令**：列清每个钩子函数的入参/返回值精确类型、张量维度不变量与单测指令；
   - **高频踩坑自检清单（`> [!warning]`）**：汇总最容易导致单测报错或训练 `NaN` 的 3–5 个工程陷阱。**当你跑挂单测时，先对照这份清单自查，90% 的 Bug 都能自己独立修好！**
2. **第二层（一级默认折叠 `> [!tip]-` · 卡壳 20 分钟点开）**：
   - 只给**分步实现思路、关键 PyTorch/Triton 算子提示与伪代码骨架**，保留你自己动手写完代码的成就感。
3. **第三层（二级默认折叠 `> [!example]-` · 跑通单测后点开对照）**：
   - 给出**可通过全部官方单测的完整参考实现、`adapters.py` 胶水代码与极小输入逐行状态手推追踪**（纯书面推导/核算题的最终精确数字也收在此层供写完核对）。

### 模式 B（Remote-SSH + GitHub）日常四步开发闭环

```bash
# 1. 在本地 VS Code / Cursor 用 Remote-SSH 连接 xli@10.160.8.128，直接打开目录：
#    /data/home/xli/cs336/assignment1-basics （后续作业同理建在 /data/home/xli/cs336/ 下）

# 2. 在服务器终端秒级运行当前模块的 CPU 单元测试（无需申卡，登录节点即可秒跑常规单测）
cd /data/home/xli/cs336/assignment1-basics
uv run pytest tests/test_train_bpe.py
uv run pytest tests/test_model.py -k "test_rmsnorm"

# 3. 需要 GPU 测速、Triton 编译或正式训练时，通过 Slurm 申请计算节点（切勿在登录节点硬跑训练！）
srun --gres=gpu:1 --cpus-per-task=8 --mem=32G --pty bash
uv run python -m cs336_basics.train ...

# 4. 每通关一个章节的单测，在服务器上直接提交并推送到你的 GitHub 私有仓库备份
cd /data/home/xli/cs336
git status
git add assignment1-basics/cs336_basics assignment1-basics/tests/adapters.py
git commit -m "feat(a1): pass BPE tokenizer and TransformerLM unit tests"
git push origin main
```

> [!important] 大数据与模型缓存目录铁律
> 服务器主目录 `/data/home/xli/` 适合存放**轻量源码与 `.venv` 虚拟环境**；凡是 **10GB+ 语料（OpenWebText、Common Crawl WARC/WET）、Checkpoint 权重与 HuggingFace 模型缓存（`OLMo-2-0425-1B`）**，请一律存放在拥有 **14TB 可用空间**的 `/workspace/` 下，再用 `ln -s` 软链到对应作业的 `data/` 目录中，并在 `~/.bashrc` 中导出 `export HF_HOME=/workspace/hf_cache`。

---

## 二、五大作业（13 篇实战笔记）全景总目录与理论课映射

```mermaid
flowchart TD
    subgraph A1["Assignment 1: Basics（从零手搓 LLM 全链路 · 4 篇）"]
        A101["A1-01 Unicode 与字节级 BPE 分词器"] --> A102["A1-02 现代 Transformer 组件与组装"]
        A102 --> A103["A1-03 交叉熵、AdamW 与训练循环"]
        A103 --> A104["A1-04 资源核算、解码与 TinyStories/OWT 实验"]
    end

    subgraph A2["Assignment 2: Systems（单卡极致压榨与多卡并行 · 3 篇）"]
        A201["A2-01 GPU 基准、Nsight 剖析与递归重计算"] --> A202["A2-02 手写 FlashAttention-2 Triton 算子"]
        A202 --> A203["A2-03 DDP、ZeRO-1 与 FSDP 全分片 + 2D 并行推导"]
    end

    subgraph A3["Assignment 3: Scaling Laws（算力分配法则 · 1 篇）"]
        A301["A3-01 Chinchilla IsoFLOPs 拟合与集群外推实验"]
    end

    subgraph A4["Assignment 4: Data（预训练网页清洗与去重 · 2 篇）"]
        A401["A4-01 CommonCrawl 提取、fastText 过滤与 PII 脱敏"] --> A402["A4-02 精确行去重、MinHash-LSH 与 Paloma 训练验证"]
    end

    subgraph A5["Assignment 5: Reasoning RL（后训练推理强化学习 · 3 篇）"]
        A501["A5-01 vLLM 推理服务与 GSM8K 提示词基线"] --> A502["A5-02 On-Policy GRPO 全组件与双卡权重热同步"]
        A502 --> A503["A5-03 Dr.GRPO / RFT / MaxRL 与 32x Off-Policy GSPO"]
    end

    A104 --> A201
    A203 --> A301
    A104 --> A401
    A301 --> A501
    A402 --> A501
```

### 1. Assignment 1 — Basics：从零手搓现代大模型全栈基座（4 篇）
- **2026 春季官方题面 PDF**：[cs336_assignment1_basics.pdf](cs336_assignment1_basics.pdf)（`Version 26.0.3`，47 页）

| 篇目跳转链接 | 涵盖的 2026 官方 `Problem` 清单 | 配套理论课讲义 | 核心验收命令 & 集群资源建议 |
| :--- | :--- | :--- | :--- |
| **[A1-01：Unicode 与字节级 BPE 分词器实战](Assignment%201-Basics/A1-01-Unicode与字节级BPE分词器实战.md)**<br>（1,758 行 · 17 图 · 12 折叠框） | `unicode1`, `unicode2`, `train_bpe`, `train_bpe_tinystories`, `train_bpe_expts_owt`, `tokenizer`, `tokenizer_experiments` | [Lec01 分词器](../课程/Lec01-课程总览与分词器%28Tokenization%29.md) | `uv run pytest tests/test_train_bpe.py tests/test_tokenizer.py`<br>多核 CPU（16–32 核）+ `/workspace/` 存 `uint16` `.npy` |
| **[A1-02：现代 Transformer 语言模型组件与组装实战](Assignment%201-Basics/A1-02-现代Transformer语言模型组件与组装实战.md)**<br>（1,535 行 · 16 图 · 18 折叠框） | `linear`, `embedding`, `rmsnorm`, `positionwise_feedforward` (`SwiGLU`), `rope`, `softmax`, `scaled_dot_product_attention`, `multihead_self_attention`, `transformer_block`, `transformer_lm` | [Lec03 架构演进](../课程/Lec03-Transformer架构演进与训练细节.md)<br>[Lec04 注意力与MoE](../课程/Lec04-注意力替代方案与混合专家模型%28MoE%29.md) | `uv run pytest tests/test_model.py tests/test_nn_utils.py`<br>CPU 秒跑全部单测 |
| **[A1-03：损失函数、AdamW 优化器与训练循环实战](Assignment%201-Basics/A1-03-损失函数、AdamW优化器与训练循环实战.md)**<br>（1,731 行 · 17 图 · 16 折叠框） | `cross_entropy`, `learning_rate_tuning`, `adamw`, `learning_rate_schedule`, `gradient_clipping`, `data_loading`, `checkpointing`, `training_together` | [Lec02 PyTorch与资源核算](../课程/Lec02-PyTorch基础与训练资源核算.md)<br>[Lec03 训练细节](../课程/Lec03-Transformer架构演进与训练细节.md) | `uv run pytest tests/test_nn_utils.py tests/test_optimizer.py tests/test_data.py tests/test_serialization.py` |
| **[A1-04：资源核算、解码与 TinyStories / OWT 实验](Assignment%201-Basics/A1-04-资源核算与TinyStories_OWT完整训练生成实验.md)**<br>（1,634 行 · 23 图 · 18 折叠框） | `transformer_accounting`, `adamwAccounting`, `decoding`, `experiment_logging`, `learning_rate`, `batch_size_experiment`, 四大消融 (`layer_norm`/`pre_norm`/`no_pos_emb`/`swiglu`), `main_experiment`, `leaderboard` | [Lec02 资源核算](../课程/Lec02-PyTorch基础与训练资源核算.md)<br>[Lec03 架构消融](../课程/Lec03-Transformer架构演进与训练细节.md) | 单卡 `1×RTX 3090`（`BF16 + compile` 约 18 分钟训完 TinyStories）；消融可用 Slurm `--array=0-3` 4 卡并行 |

### 2. Assignment 2 — Systems：单卡算子融合、显存重计算与多卡分布式并行（3 篇）
- **2026 春季官方题面 PDF**：[cs336_assignment2_systems.pdf](cs336_assignment2_systems.pdf)（`Version 26.1.3`，48 页，**含 2026 新增 Section 3 单卡激活重计算、Section 7 FSDP 与 Section 8 并行通信边界推导**）

| 篇目跳转链接 | 涵盖的 2026 官方 `Problem` 清单 | 配套理论课讲义 | 核心验收命令 & 集群资源建议 |
| :--- | :--- | :--- | :--- |
| **[A2-01：GPU 基准测试、Nsight 性能剖析与显存重计算实战](Assignment%202-Systems/A2-01-GPU基准测试、Nsight性能剖析与显存重计算实战.md)**<br>（1,445 行 · 19 图 · 12 折叠框） | `benchmarking_script`, `nsys_profile`, `mixed_precision_accumulation`, `benchmarking_mixed_precision`, `memory_profiling`, **2026 新增** `gradient_checkpointing`（含 $\mathcal{O}(\log N)$ 递归重计算） | [Lec05 GPU硬件与优化](../课程/Lec05-GPU与TPU硬件架构及性能优化.md) | 单卡 `1×RTX 3090 (24GB)` + `nsys profile` + `pytorch.org/memory_viz` |
| **[A2-02：手写 FlashAttention-2 Triton 融合算子实战](Assignment%202-Systems/A2-02-手写FlashAttention-2_Triton融合算子实战.md)**<br>（1,922 行 · 19 图 · 14 折叠框） | `pytorch_attention`, `torch_compile`, `WeightedSumFunc` 热身, `flash_forward` (PyTorch 分块 + Triton Kernel + Causal Mask), `flash_backward` (`compile` 版 + 纯 Triton 双路无锁版), `flash_benchmarking` | [Lec06 GPU编程与Triton](../课程/Lec06-GPU高性能编程：Kernels、Triton与XLA.md) | `uv run pytest tests/test_attention.py`<br>单卡 `1×RTX 3090`（注意 Ampere 每 SM `99KB` Shared Memory 分块调优） |
| **[A2-03：多卡分布式训练 DDP、ZeRO-1 与 FSDP 分片实战](Assignment%202-Systems/A2-03-多卡分布式训练DDP、ZeRO-1与FSDP分片实战.md)**<br>（2,158 行 · 20 图 · 26 折叠框） | `distributed_communication_single_node`, `naive_ddp`, `minimal_ddp_flat_benchmarking`, `ddp_overlap_individual_parameters`, `optimizer_state_sharding`, **2026 新增** `fsdp` & `fsdp_accounting`, **2026 新增** Section 8 五道并行度通信不等式 & `leaderboard` | [Lec07 分布式训练与并行策略](../课程/Lec07-分布式训练与并行策略.md) | `uv run pytest tests/test_ddp.py tests/test_sharded_optimizer.py tests/test_fsdp.py`<br>**强烈推荐单机四卡节点 `node3` (`4×RTX 3090` PCIe)**，避开跨节点千兆网瓶颈 |

### 3. Assignment 3 — Scaling：缩放定律拟合与算力预算外推（1 篇）
- **2026 春季官方题面 PDF**：[cs336_assignment3_scaling.pdf](cs336_assignment3_scaling.pdf)（`Version 26.0.5`，8 页）

| 篇目跳转链接 | 涵盖的 2026 官方 `Problem` 清单 | 配套理论课讲义 | 核心验收命令 & 集群资源建议 |
| :--- | :--- | :--- | :--- |
| **[A3-01：Chinchilla IsoFLOPs 幂律拟合与实验室集群外推实战](Assignment%203-Scaling/A3-01-Chinchilla_IsoFLOPs幂律拟合与实验室集群外推实战.md)**<br>（1,974 行 · 18 图 · 8 折叠框） | `chinchilla_isoflops`（基于 `isoflops_curves.json` 拟合外推 $10^{23}/10^{24}$ FLOPs）、`scaling_laws`（2026 版 `12 -> 48 B200-hours` Wall-clock MFU 解耦外推）+ **自建集群 12×3090 Slurm 任务数组平替方案** | [Lec08 Scaling Laws](../课程/Lec08-Scaling_Laws缩放定律与实验外推.md) | Part 1 本地 CPU 秒跑；Part 2 提供离线 Mock API 靶场 + `12×RTX 3090` 并行 `--array=0-23` 实测 OWT 缩放曲线（约 1.5 小时） |

### 4. Assignment 4 — Data：Common Crawl 网页清洗、分类过滤与模糊去重（2 篇）
- **2026 春季官方题面 PDF**：[cs336_assignment4_data.pdf](cs336_assignment4_data.pdf)（`Version 26.0.1`，16 页）

| 篇目跳转链接 | 涵盖的 2026 官方 `Problem` 清单 | 配套理论课讲义 | 核心验收命令 & 集群资源建议 |
| :--- | :--- | :--- | :--- |
| **[A4-01：Common Crawl 正文提取、多级分类过滤与 PII 脱敏实战](Assignment%204-Data/A4-01-CommonCrawl正文提取、多级分类过滤与PII脱敏实战.md)**<br>（1,646 行 · 19 图 · 14 折叠框） | 公共数据直链下载至 `/workspace/`、`look_at_cc`, `extract_text` (`Resiliparse`), `language_identification` (`lid.176.bin`), `mask_pii`, `harmful_content` (Dolma Jigsaw), `gopher_quality_filters`, `quality_classifier` | [Lec10 预训练数据工程](../课程/Lec10-预训练数据工程：采集、过滤与去重.md) | `uv run pytest tests/test_extract.py tests/test_langid.py tests/test_pii.py tests/test_toxicity.py tests/test_quality.py`<br>多核 CPU + `/workspace/` |
| **[A4-02：精确行去重、MinHash-LSH 模糊去重与模型训练验证实战](Assignment%204-Data/A4-02-精确去重、MinHash-LSH模糊去重与模型训练验证实战.md)**<br>（1,534 行 · 16 图 · 12 折叠框） | `exact_deduplication`, `minhash_deduplication`（含 LSH S 曲线、二次精确 Jaccard 核验与并查集聚类）, `filter_data`, `inspect_filtered_data`, `tokenize_data`, `train_model` (Paloma C4-100 评测) | [Lec10 预训练数据工程](../课程/Lec10-预训练数据工程：采集、过滤与去重.md)<br>[Lec11 评估体系](../课程/Lec11-大模型评估体系与基准测试.md) | `uv run pytest tests/test_deduplication.py`<br>32 核并行清洗 + `node3` `4×RTX 3090` DDP 验证对比实验 |

### 5. Assignment 5 — Alignment & Reasoning RL：推理强化学习与策略梯度前沿（3 篇）
- **2026 春季官方题面 PDF**：[cs336_spring2026_assignment5_alignment.pdf](cs336_spring2026_assignment5_alignment.pdf)（`Version 26.0.0`，39 页，**2026 全新改版聚焦 `OLMo-2-0425-1B` + `GSM8K` 推理 RL、MaxRL 与 GSPO**）

| 篇目跳转链接 | 涵盖的 2026 官方 `Problem` 清单 | 配套理论课讲义 | 核心验收命令 & 集群资源建议 |
| :--- | :--- | :--- | :--- |
| **[A5-01：vLLM 推理基线搭建与 GSM8K 奖励函数评估实战](Assignment%205-Alignment-RL/A5-01-vLLM推理基线搭建与GSM8K奖励函数评估实战.md)**<br>（1,121 行 · 20 图 · 6 折叠框） | `OLMo-2-0425-1B` & `VLLMServer` 部署、`question_only` / `r1_zero` / `r1_zero_three_shot` 提示词工程、`drgrpo_grader` 解析器、`prompting_baselines` | [Lec09 推理加速与vLLM](../课程/Lec09-大模型推理加速与系统优化.md)<br>[Lec12 后训练对齐](../课程/Lec12-中期训练与后训练对齐%28SFT_DPO_RLHF%29.md) | 单卡 `1×RTX 3090` 跑 vLLM 评测（1,319 条 GSM8K 仅需 ~2 分钟） |
| **[A5-02：On-Policy GRPO 全组件实现与双卡权重同步训练实战](Assignment%205-Alignment-RL/A5-02-On-Policy_GRPO全组件实现与双卡权重同步训练实战.md)**<br>（2,066 行 · 22 图 · 22 折叠框） | `baseline_calcs`（含 $p>1/2$ 均值基线增方差反例）, `tokenize_prompt_and_output`, `get_response_log_probs`, `compute_rollout_rewards`, `compute_group_normalized_rewards_grpo`, `compute_policy_gradient_loss_on_policy`, `aggregate_loss_across_microbatch_sequence`, `grpo_train_step_standard_on_policy`, `grpo_experiments_standard_on_policy`, `grpo_learning_rate`, `grpo_prompt_ablation` | [Lec13 推理强化学习与GRPO](../课程/Lec13-推理强化学习%28RLVR%29与GRPO算法深度解析.md) | `uv run pytest -k "tokenize_prompt_and_output or get_response_log_probs or compute_rollout_rewards or grpo"`<br>任意双卡节点（如 `node1` `2×RTX 3090`：GPU 0 训练 + GPU 1 vLLM NCCL 热同步） |
| **[A5-03：RL 算法消融实战：Dr.GRPO、拒绝采样 RFT、MaxRL 与 Off-Policy 裁剪](Assignment%205-Alignment-RL/A5-03-RL算法消融实战：Dr.GRPO、拒绝采样RFT、MaxRL与Off-Policy裁剪.md)**<br>（1,747 行 · 21 图 · 24 折叠框） | `think_about_length_normalization`, `Dr. GRPO`, `think_about_rft` (`RFT`), **2026 前沿** `MaxRL` & `derive_difficulty_reweightings` ($w(x)=1, \frac{1}{\sqrt{\eta(1-\eta)}}, \frac{1}{\eta}$), 零优势剪枝 `grpo_train_step_variants_on_policy`, **32× Off-Policy RL** (`derive_surrogate_objectives`, Token 级 `grpo` 裁剪, `CISPO`, **序列级几何平均 `GSPO`**), `try_your_own` + SFT/DPO 选做导览 | [Lec13 推理强化学习与GRPO](../课程/Lec13-推理强化学习%28RLVR%29与GRPO算法深度解析.md)<br>[Lec12 SFT与DPO](../课程/Lec12-中期训练与后训练对齐%28SFT_DPO_RLHF%29.md) | `uv run pytest tests/test_grpo.py`<br>多节点双卡并行：5 个节点可同时跑 4–5 个随机种子或算法变体对照！ |

---

## 三、实验室 5 节点 12×RTX 3090 Slurm 集群专属调度与避坑手册

你的实验室服务器集群（登录入口 `xli@10.160.8.128`）具备完成 CS336 全部五个作业的极佳硬件条件，但**必须顺应集群的物理互联拓扑来扬长避短**：

### 1. 集群物理拓扑与任务匹配原则

| 资源维度 | 实验室真实配置 | 工程影响与最佳调度策略 |
| :--- | :--- | :--- |
| **GPU 算力与显存** | `node1`(2卡)、`node2`(2卡)、**`node3`(4卡)**、`node4`(2卡)、`node5`(2卡)，合计 **12 × NVIDIA RTX 3090 (24GB, Ampere `sm_86`)** | 原生支持 **`torch.bfloat16`**（与 FP32 相同指数动态范围，无需 GradScaler！）与 FlashAttention-2；单卡 Shared Memory 上限为 **99 KB/SM**（手写 Triton FA2 时 `D=128` 建议选 `Bq=64, Bk=32, num_stages=2` 避免爆共享内存）。 |
| **节点内 vs 节点间互联** | 节点内多卡走 **PCIe**（数 GB/s–十余 GB/s）；跨节点走 **千兆以太网 `1Gbps`（理论上限仅 `125 MB/s`！）** | **黄金法则**：<br>1. **紧耦合通信任务**（A2 的 DDP/ZeRO-1/FSDP 测速、A4 多卡 DDP 训练）：**锁定在单机四卡节点 `-w node3 --gres=gpu:4` 内完成**，绝不跨节点跑 FSDP（千兆网跨机 All-Gather 会慢两个数量级）！<br>2. **松耦合双卡任务**（A5 的 `GPU 0 Policy + GPU 1 vLLM`）：任意双卡节点（`node1`/`node2`/`node4`/`node5`）申请 `--nodes=1 --gres=gpu:2` 即可，而且 **5 个节点可以同时并行跑 5 组不同的 RL 随机种子或算法消融**，总吞吐堪比单台 8 卡机器！<br>3. **零通信超参/消融网格任务**（A1 的 4 组架构消融、LR 扫描、A3 的 24 组 IsoFLOPs 采样、A5 的 4 随机种子）：使用 **`sbatch --array=0-K` 单任务单卡/双卡扇出到全部 12 张 3090 并行**，完全绕开千兆网瓶颈，获得近乎 12 倍线性加速！ |
| **存储分区** | `/data/home/xli/`（NFS 共享主目录）<br>`/workspace/`（**14TB 剩余空间**） | 代码与 `uv` 环境放在 `/data/home/xli/cs336`；大数据集、`.npy`/`.bin` 分词文件、`.nsys-rep` 剖析文件、模型 Checkpoints 和 `HF_HOME` 全部放在 `/workspace/`。 |

### 2. 四套常用 Slurm 作业脚本速查模板

#### 模板 A：交互式单卡开发调试（A1 训练 / A2 单卡剖析 & Triton 算子调试 / A5 vLLM 评测）
```bash
srun --nodes=1 --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=04:00:00 --pty bash
# 进入计算节点后：
cd /data/home/xli/cs336/assignment1-basics
uv run pytest
```

#### 模板 B：锁定 `node3` 单机 4×RTX 3090 跑高带宽分布式并行（A2 DDP/ZeRO-1/FSDP & A4 模型训练）
```bash
#!/bin/bash
#SBATCH --job-name=cs336_ddp_fsdp
#SBATCH --nodelist=node3
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/workspace/logs/cs336_ddp_%j.log

export OMP_NUM_THREADS=6
cd /data/home/xli/cs336/assignment2-systems
uv run pytest tests/test_ddp.py tests/test_sharded_optimizer.py tests/test_fsdp.py
```

#### 模板 C：跨 5 节点 12 卡零通信满血扇出并行（A1 四大架构消融 / A3 IsoFLOPs 扫描）
```bash
#!/bin/bash
#SBATCH --job-name=cs336_sweep
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/workspace/logs/ablation_%A_%a.log

CONFIGS=("baseline" "no_rmsnorm" "post_norm" "silu_ffn")
VARIANT=${CONFIGS[$SLURM_ARRAY_TASK_ID]}

cd /data/home/xli/cs336/assignment1-basics
uv run python -m cs336_basics.train --variant "${VARIANT}" --dtype bfloat16 --compile
```

#### 模板 D：单节点双卡在线推理强化学习（A5 `GPU 0 Policy` + `GPU 1 vLLM` NCCL 热同步，支持 `--array=0-3` 四种子跨节点并行！）
```bash
#!/bin/bash
#SBATCH --job-name=cs336_a5_grpo
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/workspace/logs/a5_grpo_seed%a_%A.log

export HF_HOME=/workspace/hf_cache
export VLLM_ATTENTION_BACKEND=FLASH_ATTN

cd /data/home/xli/cs336/assignment5-alignment
uv run python -m cs336_alignment.run_grpo \
    --model-id allenai/OLMo-2-0425-1B \
    --seed "${SLURM_ARRAY_TASK_ID}" \
    --policy-gpu 0 \
    --vllm-gpu 1 \
    --rollout-batch-size 256 \
    --group-size 8 \
    --gradient-accumulation-steps 32
```

---

## 四、推荐「理论教材 + 作业实战」穿插通关课表

按照你当前的进度（已完成环境统一，正处于 **Assignment 1 · BPE 分词器阶段**），推荐按以下 5 个阶段循序渐进：

1. **阶段一（打通 LLM 从零造轮子闭环）**：
   先读 `Lec01` → 动手完成 **[A1-01](Assignment%201-Basics/A1-01-Unicode与字节级BPE分词器实战.md)**；再读 `Lec02` & `Lec03`（可顺带浏览 `Lec04`）→ 依次通关 **[A1-02](Assignment%201-Basics/A1-02-现代Transformer语言模型组件与组装实战.md)**、**[A1-03](Assignment%201-Basics/A1-03-损失函数、AdamW优化器与训练循环实战.md)**、**[A1-04](Assignment%201-Basics/A1-04-资源核算与TinyStories_OWT完整训练生成实验.md)**。
2. **阶段二（掌握底层硬件剖析、Triton 核函数与多卡并行）**：
   读 `Lec05` → 动手完成 **[A2-01](Assignment%202-Systems/A2-01-GPU基准测试、Nsight性能剖析与显存重计算实战.md)**；读 `Lec06` → 攻克全课程含金量极高的 **[A2-02](Assignment%202-Systems/A2-02-手写FlashAttention-2_Triton融合算子实战.md)**；读 `Lec07` → 在 `node3` 四卡节点通关 **[A2-03](Assignment%202-Systems/A2-03-多卡分布式训练DDP、ZeRO-1与FSDP分片实战.md)**。
3. **阶段三（理解工业界百亿模型投产前的算力规划）**：
   读 `Lec08` → 完成 **[A3-01](Assignment%203-Scaling/A3-01-Chinchilla_IsoFLOPs幂律拟合与实验室集群外推实战.md)**（先秒跑 `isoflops_curves.json`，有余力再用 12 卡跑一遍本地 OWT 缩放实验）。
4. **阶段四（体验决定预训练上限的数据清洗与去重管线）**：
   读 `Lec10` & `Lec11` → 在 `/workspace/` 上依次完成 **[A4-01](Assignment%204-Data/A4-01-CommonCrawl正文提取、多级分类过滤与PII脱敏实战.md)** 与 **[A4-02](Assignment%204-Data/A4-02-精确去重、MinHash-LSH模糊去重与模型训练验证实战.md)**。
5. **阶段五（进军 DeepSeek-R1 同源的推理强化学习前沿）**：
   读 `Lec09`、`Lec12`、`Lec13`（及前沿扩展 `Lec14`）→ 在双卡 3090 节点依次通关 **[A5-01](Assignment%205-Alignment-RL/A5-01-vLLM推理基线搭建与GSM8K奖励函数评估实战.md)**、**[A5-02](Assignment%205-Alignment-RL/A5-02-On-Policy_GRPO全组件实现与双卡权重同步训练实战.md)** 与收官之战 **[A5-03](Assignment%205-Alignment-RL/A5-03-RL算法消融实战：Dr.GRPO、拒绝采样RFT、MaxRL与Off-Policy裁剪.md)**！
