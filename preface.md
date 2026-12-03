## 序：训练时到底改多少参数

大模型已经学会了通用表示，下游适配真的需要把每个权重都重训一遍吗？`full fine-tuning` 给出的答案是「需要」：每一份任务数据都复制一套完整模型，`trainable parameters` 覆盖全部权重，梯度与优化器状态随模型规模同步膨胀。参数高效微调给出的答案是「不需要」：冻结 `frozen weights`，只在原有权重上叠加一个低秩更新，或者插入几层小模块，或者把可训练参数放到输入侧。这本专题精读写的是训练时「改多少参数」这一笔账：低秩更新为什么够用，LoRA 接在哪些投影上，Adapter、Prefix 与 Prompt Tuning 分别省在哪，QLoRA 用 `4-bit` 冻结权重又如何把显存账重算，秩与超参怎么选，变体家族在优化什么，多适配器与部署怎么把省下的参数兑现成真实的成本下降，最后讨论什么时候干脆不该用这条路线。

**分工**：与《模型蒸馏与小型化精读》不同，那本讲推理时压缩；与《长上下文与KV缓存工程精读》不同，那本讲推理服务的显存与吞吐；与《RLHF与偏好对齐精读》也不同，那本讲偏好信号。这本只讲训练阶段的参数改动量：低秩更新、插入模块、输入侧参数、量化微调、秩与超参、变体家族、多适配器与部署，不写成训练框架教程。

## 一图速查：从冻结到部署

```text
+----------------------------------------------------------------------+
| PEFT / LORA: HOW MANY PARAMETERS DO WE CHANGE IN TRAINING?           |
|                                                                      |
| [1] why fewer -> [2] low-rank update -> [3] where to insert          |
| [4] adapters -> [5] soft prompts -> [6] 4-bit quantized base         |
| [7] rank & alpha -> [8] variants -> [9] multi-adapter                |
| [10] training -> [11] serving -> [12] when not to use                |
|                                                                      |
| frozen base + tiny update -> cheaper training -> deployment choice   |
+----------------------------------------------------------------------+
```

这张图不是调用顺序，而是「决定冻结主体之后，问题依次落在哪里」：先问更新量能不能压进低维子空间，再问把可训练参数放在权重、层内还是输入侧，随后问低精度冻结权重能省多少，最后问合并还是热切换、以及什么时候放弃这条路。越往后，问题越像工程判断而不是算法。

## 十二章一句话速查

| 章 | 主题 | 一句话 |
|---|---|---|
| 1 | 为什么要少改参数 | `full fine-tuning` 把全部权重变成 `trainable parameters`，`PEFT` 只改一小部分 |
| 2 | 低秩更新的数学直觉 | `low-rank adaptation` 把 `weight update` 压成两个 `update matrices` 的乘积 |
| 3 | LoRA 的实现位置 | `target modules` 决定接线位置，`k_proj` 等名字要与模型模块名一致 |
| 4 | 适配器路线 | `Adapter` 在层内 `插入模块`，与 LoRA 改更新量不是一回事 |
| 5 | 前缀与提示微调 | `prompt tuning` 放在输入侧，`prefix tuning` 放在每层键与值之前 |
| 6 | 量化微调 QLoRA | `QLoRA` 用 `4-bit` `NormalFloat` 存冻结权重，计算仍是高精度 |
| 7 | 秩、目标模块与超参数 | `rank` 定容量，`lora_alpha` 定缩放，`target modules` 定作用面 |
| 8 | 变体家族 | `AdaLoRA`、`DoRA`、`LoRA+`、`VeRA` 各自优化同一份秩预算 |
| 9 | 多适配器与任务切换 | `multi-adapter` 加 `hot-swapping` 让一个 `base model` 承载多任务 |
| 10 | 训练工程 | `learning rate`、`batch size`、`gradient checkpointing` 决定低秩路径稳不稳 |
| 11 | 部署与服务 | `merge_and_unload` 消延迟，`hot-swapping` 换灵活性 |
| 12 | 什么时候不该用 PEFT | 需要大改行为时，`full fine-tuning` 或 `knowledge distillation` 更合适 |

## 症状→章节：遇到问题先看这里

| 症状 | 先读 | 为什么 |
|---|---|---|
| 每个任务都要存一份完整 `checkpoint` | 第 1 章 | 先算清全量与冻结主体的存储账 |
| 训完适配器几乎没动 | 第 2、7 章 | 查 `zero initialization` 那一侧与 `scaling factor` |
| 效果差但参数量已经加了很多 | 第 3、7 章 | `target modules` 与 `rank` 哪个更值得先改 |
| 单卡装不下 `optimizer states` | 第 1、6 章 | 分清冻结权重、梯度、优化器状态与 `activations` |
| 小模型上 `prompt tuning` 追不上全量 | 第 5、12 章 | 规模效应与基座能力上限 |
| 加秩以后反而掉点 | 第 7、8 章 | 容量上限、`overfitting` 与动态预算 |
| 上线后延迟不降反升 | 第 3、11 章 | 没合并的适配器仍在推理路径上 |
| 多任务切换时显存抖动 | 第 9、11 章 | 切换成本来自权重搬运与 `batched` 重组 |
| 量化后指标掉得比预期多 | 第 6、11 章 | `quantization error` 集中在敏感层与 `outlier` |
| 不确定该不该上 PEFT | 第 12 章 | 先看任务是否真的只需要一个小改动 |

## 二十题自测

先自己答一遍，再带着问题进正文。每题都能在某一章找到答案。

1. 全量微调的显存账有哪四块，哪一块随 `sequence length` 增长最快？
2. 冻结 `frozen weights` 之后，梯度与优化器状态对应的是哪些参数？
3. 为什么说参数高效微冻结主体省的是训练与存储，而不是必然的 `inference latency`？
4. `low-rank decomposition` 与 `low-rank adaptation` 的区别是什么？
5. 低秩更新里哪一侧用 `zero initialization`，为什么训练能从原模型精确出发？
6. `lora_alpha` 除以 `rank` 得到的 `scaling factor` 实际扮演什么角色？
7. 只适配 `query and value projection` 与适配全部注意力投影，分别省在哪、亏在哪？
8. `k_proj` 这类名字写错会发生什么，动手前应该先做什么？
9. `merge_and_unload` 之后为什么推理路径与原始模型一致？
10. `Adapter` 的瓶颈结构为什么带来额外 `inference latency`？
11. `Compacter` 与 `AdapterFusion` 分别在优化什么？
12. `soft prompts` 是人写的提示词吗，它占的是什么资源？
13. `prefix tuning` 与 `prompt tuning` 的参数位置差在哪一层？
14. QLoRA 里 `4-bit` 指的是存储精度还是计算精度？
15. `double quantization` 与 `paged optimizers` 分别压缩什么？
16. `rank-stabilized` 缩放想解决什么问题？
17. `DoRA` 把更新量拆成哪两部分，`LoRA+` 又改了什么？
18. `LoftQ` 与 `QA-LoRA` 为什么都算量化感知路线？
19. `hot-swapping` 的成本主要来自训练还是来自服务调度？
20. 什么情况下应该放弃 PEFT，回到 `full fine-tuning` 或蒸馏路线？

## 一个提醒：口径与分工

一手论文逐字留存，用于机制与术语的精确写法：Parameter-Efficient Transfer Learning for NLP、AdapterFusion、Prefix-Tuning、The Power of Scale for Parameter-Efficient Prompt Tuning、Compacter、LoRA、BitFit、Towards a Unified View of Parameter-Efficient Transfer Learning、P-Tuning v2、AdaLoRA、QLoRA、LoraHub、QA-LoRA、LoftQ、VeRA、S-LoRA、DoRA 与 LoRA+。官方文档给出接入形态：PEFT 的概念指南、包参考、软提示与量化开发指南、Quicktour，以及 microsoft/LoRA、artidoro/qlora、bitsandbytes 的官方仓库说明。

本书封面所说的「基于一手论文与官方实现」，在正文里恪守同一口径：机制与术语回一手论文和官方实现，比例、倍数、显存数与趋势判断一律标「综合报告口径」，出自 B 级综合报告而非论文结论。十二章的顺序、场景、速查表与自测题属于「延伸，非语料原文」，行内代码标识只用语料中确实出现的精确原词。关于安全、合规与法律的内容不作意见，只作工程提示。