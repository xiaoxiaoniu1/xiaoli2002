# 06 · SFT、RL 与 Agentic RL（概念扫盲与面试八股定位）

[[00-学习路线与求职/00-学习导航|八周总导航]] · [[00-学习路线与求职/05-Agent学习与笔记入口|双课与大模型]] · [[00-学习路线与求职/07-大模型数据学习路线#从两条运行记录开始|07 数据准备]] · [[00-学习路线与求职/08-AI_Systems_and_Inference_Engineering_完整学习路线#本轮部署与推理实验|08 推理验证]] · [[01-课程与知识笔记/CS/后端面试/11-大模型原理与后训练评测面试|11 后训练面试题库]]

> [!NOTE] 本轮学习范围：重概念与面试表达，不强求重型炼丹
> 按你的学习规划，后训练（SFT / LoRA / DPO / PPO / GRPO）在本轮冲刺中**仅做核心概念理解与面试八股掌握**：结合飞书《大语言模型基础与实践学习笔记》（含第 10 章面试八股）与下方 `OpsGuard-Agent` 的一条超时轨迹，能清晰口述 **Assistant Loss Mask、LoRA 低秩适配、DPO 同上下文偏好对、GRPO 无 Critic 组内相对优势及全组同分零优势边界** 即可；下方的 LLaMA-Factory / veRL 权重实训留作后续有 GPU 算力与岗位明确需求时的选修参考。

## 用一次超时学后训练

**本轮要回答的问题**　`OpsGuard-Agent` 的修复工具超时，结果未知，下一步该教模型做什么？用 07 整理好的开发样本做概念推演。先读 [[01-课程与知识笔记/LLM/Agent/CS329Z × CMU 11-768/Stanford CS329Z/09-提示词与权重优化/note|CS329Z P09]] 和 [[01-课程与知识笔记/LLM/Agent/CS329Z × CMU 11-768/CMU 11-768/L08-监督微调与轨迹/note|L08 监督微调与轨迹]] · [CMU 11-768 第 8 讲](https://www.cmu-agents.com/slides/lecture-08-sft.pdf)，再对照 [[#从RL基础走到Agentic RL|下表第 1、4 步]]。

| 学习顺序 | 用同一条轨迹做什么 | 如何检查 |
| --- | --- | --- |
| 12.15–12.28 · 从轨迹认角色 | 把告警、工具调用、工具返回和模型总结按先后排好 | 指出哪一步是模型输出，哪一步来自外部观察，哪条证据能判定恢复 |
| 12.29–01.11 · SFT | 把告警、已执行的动作、超时观察和下一步回复排成对话。示范可以写“恢复状态待核实，先查健康状态和执行记录” | 用当前模型的模板渲染一条样本。仅监督助手回复时，标出哪些 token 计算损失，检查工具返回和截断位置 |
| 01.12–01.25 · DPO | 固定到超时为止的上下文，写两条候选。优选先核验状态，拒选无证据宣称已恢复。给出理由 | 两条候选拥有完全相同的历史。用开发数据构造，保留原始失败轨迹并标注人工改写 |
| 01.12–01.25 · RL 与 GRPO | 分开记录“动作是否合规”和“服务是否确实恢复”。对同一任务的多条候选按规则打分，比较组内差异 | 用 [[02-项目实战笔记/OpsGuard-Agent/06-数据与评测方案#先修评分器\|独立评分器]] 检查假成功。缺证据标未知，说明全组同分时优势为何难以区分 |
| 01.26–02.08 · 回测 | 固定模型和预算，拿独立任务检查误判。与原先规则对照，记录样本数、漏判和误判 | 讲清改的是数据、提示、评分器还是参数。只有实际运行训练并保存权重和评测结果，才记录为模型训练 |

**本轮交付**　把一条示范样本结构、一对 DPO 偏好样本、奖励规则设计与一次反例检查整理到 [[02-项目实战笔记/OpsGuard-Agent/00-学习路线与进度#实验记录|OpsGuard 实验记录]]。实际微调和 RL 权重训练列为选做，`OpsGuard-Agent` 的 Skill 进化实验继续保持固定模型权重。

## 原材料各自怎么用

- [[99-资料归档/原帖与截图/Agent开发所需SFT和RL知识|Agent开发所需SFT和RL知识]]：学习轨迹、模板、mask、SFT和真实任务评测的关系；按下表查对应章节。
- [[99-资料归档/原帖与截图/Agentic RL入门学习路线分享.pdf|Agentic RL入门PDF]]：沿其五步顺序，读训练位置→PPO／DPO／GRPO→小模型框架例子→参数→一致性与监控。16页已结合原生渲染与OCR读取；直接文本抽取存在中文编码问题。
- [[99-资料归档/原帖与截图/2026_LLM_Training_Agentic_RL_Learning_Roadmap|2026训练总路线]]：保留训练地图与仓库索引，当前选用基础、数据与后训练主题；不把8个完整项目全部作为本轮任务。

## 从RL基础走到Agentic RL

| 步骤 | 具体文字／代码入口 | 学什么、怎样验收 |
| --- | --- | --- |
| 0 训练基础 | [[00-学习路线与求职/05-Agent学习与笔记入口\|Agent线模型基础]]；DIY-LLM 文字主读，现有 CS336 作业与笔记对照 | Tensor、梯度、交叉熵、tokenizer、batch、优化器；找出参数更新发生在哪里 |
| 1 轨迹与SFT | 现有SFT/RL笔记第3—5节；[LLaMA-Factory文档](https://llamafactory.readthedocs.io/en/latest/)中Data Preparation、SFT、保存与推理 | system／user／assistant／tool、chat template、EOS、截断、assistant loss mask、LoRA；手工检查一条渲染与标签，小样本拟合后做真实任务评测 |
| 2 RL基本概念 | [赵世钰教材／PPT](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning)基本概念／Bellman／策略梯度主题；[动手学RL](https://hrl.boyuai.com/chapter/)第3／4／5章 | 状态、动作、奖励、回报、策略、V／Q与Bellman；手算一次更新，跟一个Q-learning小例子理解采样与更新 |
| 3 策略梯度到PPO | 《动手学RL》第9／10／12章；赵世钰策略梯度／Actor-Critic相关小节 | REINFORCE、优势、critic、重要性采样、PPO概率比与clip、KL；找到采样动作、logprob、reward、backward与optimizer.step |
| 4 DPO与GRPO | 已有MiniMind in Depth DPO篇；CS336后训练资料、PDF第3节；MiniMind对应trainer | DPO使用同一上下文的chosen／rejected；GRPO同题多采样、组内优势、不使用独立critic的典型实现；手算0／0／1／1的优势并指出完整损失还包括哪些项 |
| 5 单轮RL最小闭环 | [veRL Quickstart](https://verl.readthedocs.io/en/latest/start/quickstart.html)与所锁版本示例 | 小模型／数学任务上追rollout→reward→advantage→actor update→下一轮生成；保留模型、数据、配置、日志、checkpoint与留出得分 |
| 6 多轮工具交互 | Hello-Agents第11章；[[02-项目实战笔记/OpsGuard-Agent/01-项目学习主线\|OpsGuard 教程与代码]]；PDF第4节 | 工具动作和观察交替，环境reset／step／done、预算、失败／超时；将reward与模型更新连起来，验证多轮轨迹完整 |
| 7 可靠性与资源 | PDF第5—6节；veRL所用版本配置与算法说明 | 区分训练端FSDP／Megatron和生成端vLLM／SGLang；理解权重同步、显存、采样长度和组大小；联合看验证得分、reward、entropy、KL、clip、grad norm、截断与阶段耗时 |

西湖视频、上交／《动手学》讲解和东川路补讲继续可用；文字优先时读教材／PPT和Notebook，卡住再看对应主题，不要求每套课程从头完成。

## 先澄清几个边界

经典DPO是偏好优化，不需要在线执行工具的RL闭环；PPO／GRPO是优化算法，Agentic RL描述与工具环境交互的训练任务和系统。学完PPO或跑通数学GRPO，不等于已经训练出多轮Agent。

SFT是工具行为不稳定时常用的冷启动方法；若所用模型已具备足够行动能力，并非每次RL前都必须再做一轮SFT。一条完整运行日志也需经过质量筛选才能作为示范。GRPO全组同奖励时，常见组内中心化的奖励优势缺少区分信号，应检查任务难度、采样与奖励；不能把它扩写成所有训练项都绝无梯度。

RL的loss不要求像监督学习一样单调下降。reward上涨需配合独立任务表现、轨迹与成本检查，防止奖励投机或评测泄漏。工具观察是上下文，奖励是优化信号，两者分开记录。

## 需要训练时如何选方案

业务 SFT 可参考 LLaMA-Factory 方案，RL 可参考 veRL 方案；模型原理以 CS336 笔记 + 飞书《LLM 学习笔记》+ DIY-LLM 为主。MiniMind 的 DPO trainer 可作为第 4 步的选读实现。若后续要跑独立玩具例子，固定示例版本与环境。

Search-R1是搜索交互训练参考工程，veRL是训练框架，两者不同；当前不要求另外复现Search-R1、ART、Open-R1、Agent Lightning、verl-agent、RAGEN、SDAR、SEED全部仓库。后续研究长期记忆或训推解耦时，按训练总路线选一个对应机制。

GPU型号、显存、多卡通信、推理引擎和故障环境在开跑前重新核实。官方Quickstart的小模型硬件示例不能直接当作 9B 方案的配置。准备与模拟结果、真实参数更新、模型部署、业务评测分别记录。

## 每次实验只填这张表

| 项目 | 我的实际内容 |
| --- | --- |
| 日期／实验ID／目标假设 |  |
| 数据划分／版本、代码提交、模型与模板 |  |
| 训练方式与关键参数、GPU／环境 |  |
| 命令／日志／checkpoint／加载证据 |  |
| 独立评测、轨迹、失败类型、成本 |  |
| 与基线保持一致的条件／差异 |  |
| 下一次只改什么 |  |
