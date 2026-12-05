# State-bank 优先的 skill-level 分析与 compounding-error 解释

> 整理日期：2026-09-25  
> 分析顺序：fixed state-bank 是 condition 局部能力的主比较；full rollout 只用于分析历史误差、到达率和入口分布加入后，观测结果如何变化。Insert 因 stage 设计问题不展示。

## 1. 为什么 full-rollout conditional SR 不能作为 condition 的主横向比较

full rollout 中某一阶段当前使用的指标是

`Q_k = P(完成 stage k | rollout 已进入 stage k)`。

不同 condition 的分母不是同一批 episode，也不是同一入口状态分布。较早失败的轨迹不会进入后段；能够进入后段的轨迹又经过各自 policy 的历史动作。因此，直接比较两个 condition 的 `Q_k` 同时混入：

1. 当前 stage 的局部控制能力；
2. 前序动作留下的物体、机器人和接触状态偏差；
3. 只保留“幸存轨迹”造成的 entry/survivor selection；
4. 不同 condition 的 stage 到达率。

所以 full-rollout `C/R` 适合描述 policy 在自己的闭环状态分布上表现如何，不适合单独回答 condition 是否改善同一个 manipulation stage。fixed state-bank 对所有 condition 使用完全相同的 expert intermediate states，才是本问题的主结果。

## 2. 主结果：fixed state-bank

每个 task/stage 有 48 个固定 expert state；每个 condition 使用 3 个训练 checkpoint，每个 checkpoint 对每个 state rollout 一次，因此每个单元格有 144 次尝试。相同 stage 在不同 condition 间的 48 个 state hash 完全一致，成功定义为 scripted FSM 完成当前状态转换；最终 stage 使用已经审计过的 `environment_done` fallback。下表为 pooled `ΣC/ΣR` 差值，单位为百分点。

| Contrast | Push | Pick | Place | Screw | 18-stage macro |
|---|---:|---:|---:|---:|---:|
| plain GP − RGB-D | +0.46 | −1.50 | +2.78 | −1.39 | +0.04 |
| TAGPoint − RGB-D | +0.46 | −0.46 | −0.28 | −0.18 | −0.19 |
| TAGPoint − plain GP | 0.00 | +1.04 | −3.06 | +1.21 | −0.23 |

结论如下。

- 在相同、稳定、无噪声的 expert entry state 上，TAGPoint **没有广泛提高当前 stage 的完成率**。18-stage macro 相对 RGB-D 和 plain GP 分别为 `−0.19 pp` 和 `−0.23 pp`，都接近零。
- plain GP 相对 RGB-D 的主要正差只出现在 Place（`+2.78 pp`），而 TAGPoint 相对 plain GP 的 Place 为 `−3.06 pp`。因此 clean local test 支持“空间点对 placement 有帮助”，但当前结果不支持颜色编码在 clean placement 上提供进一步增量。
- 相对 plain GP，颜色语义的局部增量只呈现为很小的 Pick/Screw 正差（`+1.04/+1.21 pp`），同时 Place 为 `−3.06 pp`。这不支持“颜色让所有精细操作都更好”，只支持可能存在 stage-specific interaction。
- 逐 stage 最大的 TAGPoint−GP 正差是 `round_table/base-leg-screw +7.64 pp`、`round_table/base-leg-pick +4.86 pp` 和 `lamp/hood-base-pick +4.17 pp`；最大负差是 `lamp/bulb-base-place −15.28 pp`。收益和损失高度异质，不是统一平移。
- 18 个 stage 中，TAGPoint−RGB-D 为 6 正、7 平、5 负；TAGPoint−GP 为 4 正、7 平、7 负。大量完全相同的 cell，以及 Push `99.31%–99.77%`、Pick `93.87%–95.37%` 的高基线，说明 clean state-bank 存在明显 ceiling effect。

### 2.1 Clean tracking error

clean protocol 中没有 guidance perturbation，因此 `E_GT = TE`，两者不是独立证据。按完整 stage 等权平均，单位为 cm：

| Skill type | RGB-D | plain GP | TAGPoint | TAGPoint−RGB-D | TAGPoint−GP |
|---|---:|---:|---:|---:|---:|
| Push | 5.30 | 5.24 | 5.25 | −0.05 | +0.01 |
| Pick | 2.25 | 2.05 | 2.21 | −0.04 | +0.16 |
| Place | 2.63 | 2.49 | 2.82 | +0.19 | +0.32 |
| Screw | 3.85 | 3.68 | 3.57 | −0.28 | −0.10 |

较低为好。TAGPoint 在 Screw 上有较小 error，但在 Place 上更高；这与 success-rate 中“Screw 略正、Place 为负”的方向一致。整体 stage-macro error 为 RGB-D `3.22 cm`、plain GP `3.07 cm`、TAGPoint `3.19 cm`，同样没有显示 TAGPoint 的全局 clean local advantage。

这并不否定 colored guidance 的价值。clean expert state 往往视觉明确、动力学稳定，而且 guidance 没有噪声或语义冲突；此时 RGB-D 已足够、GP/TAGPoint 信息冗余。颜色语义真正应该拉开差异的场景是候选零件歧义、错误空间点或带噪 guidance，这需要 noisy state-bank 中的 `E_GT`、`E_input`、gain `G` 和实际行为位移来检验。

## 3. 次结果：加入历史误差后的 full rollout

full rollout 的 pooled conditional `C/R` 差值如下。它描述的是各 policy 在**各自到达的入口状态分布**上的结果。

此外，这套 cascading skill 表与 main registered overall 的 RGB-D source cohort 不一致：skill 表对应的 RGB-D endpoint 为 `188/324`，main registered conservative-min 为 `170/324`；TAGPoint 两边都是 `190/324`。因此本节只能比较两个 skill protocol 的现象，不能用于解释 main 中 TAGPoint−RGB-D 的 `+6.17 pp`。完整 source audit 见 [`skill_level_metric_redesign_20260925.md`](./skill_level_metric_redesign_20260925.md)。

| Contrast | Protocol | Push | Pick | Place | Screw |
|---|---|---:|---:|---:|---:|
| TAGPoint−RGB-D | fixed state-bank | +0.46 | −0.46 | −0.28 | −0.18 |
| TAGPoint−RGB-D | full-rollout cascading | −2.16 | −0.59 | +1.73 | +0.98 |
| full−fixed contrast shift | descriptive only | −2.62 | −0.13 | +2.01 | +1.16 |
| TAGPoint−plain GP | fixed state-bank | 0.00 | +1.04 | −3.06 | +1.21 |
| TAGPoint−plain GP | full-rollout cascading | −2.78 | +0.75 | −4.12 | +9.18 |
| full−fixed contrast shift | descriptive only | −2.78 | −0.29 | −1.06 | +7.97 |

最明显的现象是 TAGPoint−GP 的 Screw 差值从 fixed-entry 的 `+1.21 pp` 变成 cascading 的 `+9.18 pp`。逐 stage 看，full rollout 的四个 Screw 对比均为正：`one_leg/leg-top +5.16`、`round_table/leg-top +15.16`、`round_table/base-leg +3.40`、`lamp/bulb-base +11.60 pp`。与之相对，fixed state-bank 只有 `round_table/base-leg-screw +7.64 pp` 明显为正，另外三个为 `−1.39` 到 `−0.69 pp`。

因此，现有数据允许的保守解释是：**颜色语义的主要价值不像是从标准 expert state 出发时普遍提高局部控制，而可能体现在长时程闭环中对动作模式、目标身份或偏离状态的维持/恢复；这会在后段 Screw 上表现为更大的差异。** Place 的 full-rollout 差值仍然为负，说明当前证据不支持 TAGPoint 在局部 placement 上优于 plain GP。

但这里不能把 `+7.97 pp` 直接命名为 compounding-error causal effect，原因有两个：

1. full rollout 的 conditional 分母分布不同，差值同时包含 history shift 和 survivor selection；
2. 两套 protocol 的 checkpoint ensemble 不完全一致。RGB-D 三个 checkpoint 对齐；plain GP 的 state-bank 使用 `main-formal/main-paired/main-batch256`，full rollout 使用 `autumn-dust-13/icy-vortex-9/2026092201`；TAGPoint 的 state-bank 使用 `main-formal/2026090701/2026090702`，full rollout 使用 `2026090701/2026090702/2026092201`。

这一限制也得到 matched-seed 检查的提醒：full rollout 唯一共享的 `2026092201` 上，TAGPoint 与 GP 的 pooled Screw 为 `91.49%` 和 `92.31%`，并未复现 ensemble 汇总的 `+9.18 pp`。所以目前 Screw amplification 是值得继续验证的机制线索，不是已完成的 color ablation 证明。

### 3.1 把到达率放回去以后，Screw 的作用更清楚

当前 full-rollout 数据已经可以从每个 task 的共同 108 条起点 rollout 计算 `A=R/108` 和 `J=C/108`。以下列出 TAGPoint−GP 在 Screw stage 的差值；`ΔQ` 是原 conditional SR 差值，`ΔA` 和 `ΔJ` 的分母则始终是共同的 108 条任务起点 rollout。

| Screw stage | ΔA: reach | ΔQ: complete given reach | ΔJ: reach and complete |
|---|---:|---:|---:|
| one_leg/leg-top-screw | −6.48 | +5.15 | −1.85 |
| round_table/leg-top-screw | −9.26 | +15.56 | +3.70 |
| round_table/base-leg-screw | +3.70 | +3.58 | +5.56 |
| lamp/bulb-base-screw | −7.41 | +11.15 | +0.93 |

这张表改变了对 conditional SR 的读法：

- one_leg 中 TAGPoint 进入最终 Screw 前已经比 GP 少到达 `6.48 pp`；虽然 pooled `Q` 高 `5.15 pp`，最终累计完成率仍低 `1.85 pp`。只报告 `Q` 会把“部分追回”误读为整体优势。
- round_table 的第一个 Screw 前，TAGPoint 到达率低 `9.26 pp`，但完成 Screw 后累计完成率反而高 `3.70 pp`；到最终 base-leg-screw 后扩大为 `+5.56 pp`。
- lamp 的 bulb Screw 前到达率低 `7.41 pp`，完成后累计完成率反超 `0.93 pp`；最终 hood-place 的累计 FSM completion 为 `+2.78 pp`。

因此，full rollout 提供的更准确现象是：**TAGPoint 并没有持续保持更高的 stage reach；它在 round_table/lamp 的 Screw 环节把前序形成的相对劣势追回，而 one_leg 只追回一部分。** 这比“TAGPoint 的 Screw 局部操控更强”更保守，也更符合 state-bank 的近零局部差值。追回可能来自对偏离入口状态更鲁棒、维持了正确目标/动作模式，也可能来自 survivor distribution 或 checkpoint ensemble；现有数据无法在三者间做因果区分。

## 4. 更合理的 full-rollout 分析方式

后续不应只横向比较 conditional `Q_k`。对于每个 stage，应从同一批任务起点 episode 同时报告（现有 full-rollout counts 已足以计算这三项）：

- `A_k = P(reach stage k)`：到达率，直接显示前序失败和 compounding error；
- `Q_k = P(complete stage k | reach stage k)`：policy 自身入口分布上的条件完成率；
- `J_k = P(reach and complete stage k) = A_k Q_k`：从共同任务起点出发的累计完成率。

解释时以 fixed state-bank 的局部成功率 `L_k` 为 condition 能力主结论，以 `A_k/J_k` 描述长时程累计影响；`Q_k` 只用于诊断 policy 到达后的状态质量，不能脱离 `A_k` 单独作 condition 排名。

若要严格估计 compounding error，最小补充实验是：对 full rollout 当前采用的 GP/TAGPoint checkpoint ensemble 重新跑同一份 48-state bank（或反向用 state-bank checkpoint 跑 full rollout），保持 checkpoint、rollout seed、成功判定完全一致。届时 `Q_k^{full}−L_k^{fixed}` 仍包含入口状态分布变化，但不再混入 checkpoint replacement；再配合 `A_k/J_k` 才能形成完整分解。

## 5. 数据溯源

- fixed state-bank 权威报告：`logs/clean-skill-level-results-n48-m1-final-stage-protocol-v2-20260925/report.json`，SHA-256 `e5d7e78262aff861a39d14187e6c393004a6198375adc8ffb21a6abb75cda6c2`。
- state-bank checkpoint registry：[`clean_skill_level_checkpoint_registry_20260923.json`](./clean_skill_level_checkpoint_registry_20260923.json)，SHA-256 `fa03c75443b884f3731245ae312b1339f8acd1b947c1fd1a0eff7ee8b9cd5e59`。
- full-rollout stage summary：[`stage_seed_summary.csv`](./data/skill_level_multiseed/stage_seed_summary.csv)，SHA-256 `11822ee414955f6350d374be6fa3e757d6ab0395fd47b36c2a6cfa822539001e`。
- 18-stage 对齐表：[`state_bank_vs_cascading.csv`](./data/skill_level_multiseed/state_bank_vs_cascading.csv)，SHA-256 `19dedc8cb8c39a8463ce0732d8844f18d6a3c5ed54ffbede80f6f7ad9ebf6ad9`。其中 `protocol_shift_* = cascading contrast − fixed contrast`，仅作描述性诊断。
- fixed state-bank 的完整逐 cell 表、state manifest hash 和 raw rollout 定位规则见 [`clean_skill_level_analysis_results_20260924.md`](./clean_skill_level_analysis_results_20260924.md)。full-rollout 三 seed 主表见 [`skill_level_analysis_multiseed_0917.md`](./skill_level_analysis_multiseed_0917.md)。
