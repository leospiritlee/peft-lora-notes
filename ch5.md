# 第5章 前缀与提示微调

**一句话**：`prompt tuning` 只把 `soft prompts` 放在输入嵌入层，`prefix tuning` 在每一层的键与值序列前拼接一段可训练连续向量，二者都不改动 `权重矩阵`。

**为什么需要它**：低秩路线要在权重上挂矩阵，Adapter 路线要在层内插模块；有没有一种办法连模型结构都不碰，只给模型「多喂几个虚拟 token」？前缀与提示微调给出的答案正是如此：把可训练参数放在输入侧，让模型在注意力里读到它们。参数量可以小到极低，`frozen weights` 全部保留，检查点只剩几个向量。代价是这些向量会占用 `context window`，而且不同规模模型的表现差异很大。

**核心结构**：`Prefix-Tuning` 在生成任务里把连续向量拼在每一层的键与值之前，只优化这段前缀；`The Power of Scale for Parameter-Efficient Prompt Tuning` 指出，当模型规模足够大时，`prompt tuning` 与 `full fine-tuning` 的差距会明显缩小；`P-Tuning v2` 把连续提示从输入层扩展到每一层，在小模型与序列标注类任务上重新拉近差距。中文里常把这段可训练向量叫虚拟 token：它不是人写的文字，而是直接优化的连续表示，`soft prompts` 正是这类参数的统称。任务侧覆盖 `classification`、`summarization` 等，`few-shot` 场景常作为对照基线出现。

**关键设计**：综合报告口径下，`prompt tuning` 更依赖模型规模，小模型上往往明显吃力；参数量最少不等于显存最低，因为 `activations` 仍随 `sequence length` 增长，前缀还要占掉上下文长度。与低秩路线相比，这里改的是输入条件而不是更新量，因此不能直接拿参数量对比效果。语料中 `Prefix-Tuning` 与 `prefix tuning`、`Prompt Tuning` 与 `prompt tuning` 两种写法并存，引用时要按原文写法，写稿时统一按语料精确子串标注。

**拆解**：
### 1. 参数放在输入侧
`soft prompts` 只存在于输入嵌入层，模型本体完全冻结。好处是结构零改动、发布成本极低；坏处是它只能影响模型「看到什么」，不能像 `weight update` 那样直接改写映射。

### 2. 前缀与提示的差别
`prefix tuning` 在每层键与值序列前都拼接向量，影响面贯穿各层；`prompt tuning` 只在输入层放向量，影响通过前向传播间接扩散。前者容量更大，后者更省。

### 3. 规模效应
模型越大，预训练表示越完备，输入侧的小改动越够用。综合报告口径：在大模型上两者差距缩小，在小模型上前缀类通常更稳，这解释了 `P-Tuning v2` 回到每层的原因。

### 4. 上下文是真的成本
前缀占用的 `context window` 不能拿去放真实输入，`sequence length` 随之增加，`activations` 也跟着涨。长文本任务里，这项成本可能抵消参数量优势。

**今天怎么做**：先建立 `few-shot` 基线，再加 `soft prompts` 做对照；记录占用的上下文长度与 `sequence length` 变化，用同一份验证集判断这点参数是否真的换来增益。

<div class="chapend" markdown="1">

**容易误解的地方**：以为 `soft prompts` 就是精心措辞的提示词。它是可训练的连续向量，不是自然语言文本。

**记住这一句**：输入侧参数最省结构，但占上下文、吃模型规模；它改的是条件，不是权重。

</div>
