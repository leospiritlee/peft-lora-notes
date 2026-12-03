# 第6章 量化微调 QLoRA

**一句话**：`QLoRA` 用 `4-bit` 的 `NormalFloat` 格式存储 `frozen weights`，配 `double quantization` 压缩量化常数、用 `paged optimizers` 处理显存峰值，只训练低秩适配器。

**为什么需要它**：即使冻结主体，大模型权重本身也要常驻显存；七十亿参数用十六位存就要十几吉字节，再叠加 `activations` 与少量 `optimizer states`，单张消费级显卡依然装不下。量化微调的思路是把「存储」与「计算」拆开：冻结权重以低位格式存放，参与计算时再反量化到高精度。这样常驻权重显著缩小，而训练仍在较高精度下进行，尽量少损失效果。它不是把整个模型变成低位再训，这一点最容易被误读。

**核心结构**：`NormalFloat` 是针对正态分布权重设计的格式，`NF4` 是其中常用的 `4-bit` 方案；`block-wise quantization` 把权重分块处理，减轻少数 `outlier` 把整块量化范围拉大的问题；`double quantization` 再对量化常数做一次量化，省下额外字节；`paged optimizers` 在显存峰值到来时把 `optimizer states` 换出到主机内存。前向前，低位权重被反量化到 `BF16`、`bfloat16` 或 `FP16` 参与计算，只有适配器参数保存 `gradient`；`mixed precision` 的具体配置依实现而异。`quantization error` 来自低 `位宽` 表示与原始权重之间的差异，它既影响初始化，也影响最终服务质量。

**关键设计**：综合报告口径下，量化误差常集中在少数敏感层与离群权重上，因此逐层精度分配比全局统一 `位宽` 更划算；这也是 `LoftQ` 用量化误差指导初始化、`QA-LoRA` 让更新适配量化权重的动机。要区分训练侧的量化微调与推理侧的 `post-training quantization`：前者目标是降低训练显存，后者目标是加速推理；`calibration` 与 `quantization-aware` 多出现在后者及其相关流程里。QLoRA 省的是常驻权重的 `显存占用`，`activations` 仍由 `batch size`、`sequence length` 与 `gradient checkpointing` 决定。

**拆解**：
### 1. 4-bit 冻结权重
低位只用于冻结权重的存储，计算前要反量化回高精度。这样模型常驻体积大幅下降，而低秩适配器仍以正常精度训练，精度损失主要集中在权重表示本身。

### 2. NF4 与双量化
`NormalFloat` 按权重分布设计量化级别，`NF4` 在四位下更贴合常见权重形态；`double quantization` 对每块的量化常数再压缩一次。两者叠加，省下的是那些容易被忽略的辅助字节。

### 3. 反量化计算
每次用到冻结权重时先反量化到 `BF16` 或 `FP16`，再做矩阵运算。计算精度与存储精度必须分开记录，否则无法解释精度变化来自哪里；`outlier` 与 `block-wise quantization` 的设置决定了误差分布。

### 4. 显存与速度的取舍
综合报告口径：分页优化器只在峰值到来时发挥作用，不能替代对 `batch size` 与 `sequence length` 的规划；反量化带来额外开销，省显存不必然带来训练加速。量化方案与适配器叠加时，还要在合并前后各测一次 `quantization error`。

**今天怎么做**：用同一批数据分别跑低位冻结权重与十六位冻结权重的基线，记录峰值 `VRAM`、吞吐和验证指标；再逐层查看 `quantization error`，优先给敏感层保留更高精度。

<div class="chapend" markdown="1">

**容易误解的地方**：以为 QLoRA 把整网都用 `4-bit` 计算。低位只作用于冻结权重的存储，计算仍在更高精度进行。

**记住这一句**：低位存权重、高精度做计算；`double quantization` 省常数，`paged optimizers` 接峰值，误差仍要单独测。

</div>
