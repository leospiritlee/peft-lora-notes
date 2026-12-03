# 第3章 LoRA 的实现位置

**一句话**：`target modules` 决定把 `adapter weights` 接到哪些 `attention` 与 `MLP` 投影上，`query and value projection`、`k_proj`、`output projection` 这类名字必须与模型实际模块名逐字对应。

**为什么需要它**：同一个 `rank`、同一份数据，只因为接线位置不同，效果可能差出一大截。常见的事故是照抄别处的一份 `target modules` 列表，训练跑完了才发现模型里根本没有叫这个名字的线性层，于是一个适配器也没接上，`trainable parameters` 明明有数，行为却毫无变化。另一类事故是接得太多：把所有线性层都挂上适配器，参数量上去了，`inference latency` 也跟着上去，效果却未必改善。位置问题先于容量问题，必须最先回答。

**核心结构**：最省的版本只适配 `query and value projection`，其中 `value projection` 与 `k_proj` 所在的注意力投影承担「读什么」的职责；再扩展一层是把 `output projection` 与全部注意力投影纳入，通常在效果与成本之间更均衡；继续加入 `feed-forward` 里的门控、上投影与下投影，参数更多，行为改变也更明显，适合数据量足够大的场景。训练时适配器与 `frozen weights` 并存；训练结束有两条路：用 `merge_and_unload` 把更新量合并回 `base model`，推理路径与原模型完全一致，不增加额外 `inference latency`；或者保留适配器，按任务加载，支持切换但不合并。

**关键设计**：合并是精确相加，不改变数学形式；但在量化权重上合并，会引入 `quantization error` 的连锁影响，需要在合并后重新评测。不合并的好处是灵活，代价是运行时要加载 `adapter weights`，多任务同批请求还要按适配器分组 `batched`。综合报告口径：目标模块的选择往往比 `rank` 更关键；`Transformer` 与 `MoE` 架构的模块命名并不统一，动手前应先打印模型模块名再写列表。官方实现也提醒，融合投影等结构需要按实现约定处理，否则会踩到形状不匹配的坑。

**拆解**：
### 1. 接线清单从模型里来
先打印模型的具名模块，再决定 `target modules`。`k_proj`、`q_proj`、`v_proj` 与 `o_proj` 在不同架构里可能合并且改名，照抄清单等于把位置问题交给运气。

### 2. 为什么常从查询与值投影起步
`attention` 的查询与值投影直接决定「从序列里取什么信息」，改动它们成本低、见效快。只覆盖这两类投影时，参数量最小，`inference latency` 也最容易控制。

### 3. 合并路径
`merge_and_unload` 把低秩更新加回冻结权重，卸载适配器，得到一个普通模型。合并后推理路径与原始 `base model` 相同，适合单任务固定部署；合并是不可逆的，务必先保存未合并的检查点。

### 4. 分离路径的代价
不合并可保留多份 `adapter weights` 做热切换，但每次前向都要额外计算更新量，推理延迟会上升；多任务混批时，`batched` 分组与权重搬运成为主要开销。

**今天怎么做**：打印模型的具名模块清单，先用 `query and value projection` 起步跑一条基线，再把 `output projection` 与 `feed-forward` 逐组加入做 `ablation`，每次记录 `trainable parameters` 与延迟。

<div class="chapend" markdown="1">

**容易误解的地方**：以为 LoRA 天然零延迟。只有合并回 `base model` 之后才零额外延迟；保留适配器时推理路径变长了。

**记住这一句**：先定 `target modules`，再谈 `rank`；合并换延迟，保留换灵活，二者不可兼得。

</div>
