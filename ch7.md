# 第7章 秩、目标模块与超参数

**一句话**：`rank` 决定低秩更新的容量，`lora_alpha` 决定 `scaling factor`，`target modules` 决定作用面，三者一起决定 `有效学习率` 与最终效果。

**为什么需要它**：同一个任务，有人用 `rank` 八跑出好结果，有人照搬配置却怎么都不收敛。追问下去，前者保持 `lora_alpha` 与秩的固定比例，后者改了秩却没动缩放；或者前者适配全部注意力投影，后者只接了两层。低秩方法的超参少，但彼此耦合紧：改一个而不同步改另一个，实验之间就失去可比性。把 `rank`、缩放与目标模块当成三个独立旋钮逐个乱拧，是最常见的浪费。

**核心结构**：综合报告口径下，`rank` 的经验起点是：简单格式与风格任务常用四到八，常规指令跟随与 `领域适配` 常用八到三十二，需要大幅改变行为且数据量足够时才考虑更高秩；收益随秩增长通常递减。`scaling factor` 通常写作 `lora_alpha` 除以 `rank`，实际是 `有效学习率` 的倍增器；`rank-stabilized` 缩放是为了让高秩配置下的更新幅度不至于失衡。目标模块方面，只适配 `query and value projection` 最省，全部注意力投影更均衡，再加入 `feed-forward` 与 `output projection` 会带来更明显的行为改变；`MoE` 架构要谨慎，默认适配注意力投影与 `共享专家`，直接适配所有专家会让参数随专家数膨胀。其余 `hyperparameters` 包括 `learning rate`、`batch size`、`sequence length` 与 `regularization`。

**关键设计**：调参的正确姿势是小网格 `grid search` 加单变量 `ablation`：固定 `learning rate` 与数据，只扫 `rank`；固定秩，只扫 `lora_alpha` 与秩的比例；再单独换 `target modules`。综合报告口径：把缩放与秩绑定成固定比例，或固定缩放再单独调 `learning rate`，两种做法都可以，但同一组实验里不能混用。秩高但数据少会推高 `overfitting` 风险，这时降秩比加 `regularization` 更直接。`sequence length` 翻倍会显著推高 `activations`，长文本任务里它比 `rank` 更值得先看。

**拆解**：
### 1. 秩怎么选
`rank` 是容量上限而非质量旋钮。数据量小、任务单一时，四到八往往够用；数据多且行为改变大时才往上试。综合报告口径：每次加秩都要配一组验证曲线，不能只看训练损失。

### 2. alpha 与缩放
`lora_alpha` 除以 `rank` 得到 `scaling factor`，它乘在每次前向的更新量上。改秩不改缩放，等于同时改了容量和步长；`rank-stabilized` 这类修正尝试在高秩下保持幅度稳定。

### 3. 哪些层更值得改
注意力投影通常先于前馈层；`k_proj` 与 `value projection` 这类名字要与模型实际模块名一致。混合专家结构里优先 `共享专家`，避免给每个专家各挂一份得不到充分训练的适配器。

### 4. 经验口径与消融
综合报告口径的数字只是起点，不是结论。用 `grid search` 扫三档，用 `ablation` 一次只改一项，记录 `trainable parameters` 与验证指标，才能把经验口径变成你自己任务上的结论。

**今天怎么做**：固定其他条件，先扫 `rank` 三档，再扫 `lora_alpha` 与秩的两种比例，最后用同一 `learning rate` 对比两组 `target modules`；每格都记录 `trainable parameters` 与验证指标。

<div class="chapend" markdown="1">

**容易误解的地方**：以为 `rank` 越高效果越好。秩只是上限，数据不足时高秩更容易 `overfitting`，而且缩放不同步会让实验不可比。

**记住这一句**：秩定上限、缩放定步长、目标模块定位置；三者一次只改一个，结论才算数。

</div>
