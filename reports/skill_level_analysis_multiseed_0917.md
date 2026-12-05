# 多训练 seed 的 skill-level condition 分析

> 整理日期：2026-09-25（GP 与 TAGPoint 新训练 seed 同步）<br>
> 对应主实验登记：显式 condition 使用 3 个训练 checkpoint；RGB-D 排除 original checkpoint，使用 `2026090701`、`2026090702`、`2026091701` 三组 checkpoint。<br>
> 旧版单/少 seed 分析保留在 [`multi_task_condition_eval_0610.md`](./multi_task_condition_eval_0610.md)，本文件不覆盖旧文档。

## 1. 分析目标与数据范围

长时程家具拼装的 task success 同时受多个连续阶段影响，无法说明一个 condition 的收益来自哪个操作。本文的主要目标是定位 condition 在哪些完整语义 stage（例如 `top-leg-pick`、`bulb-base-screw`）带来提升；任务之间的总体成功率比较由 main experiment 报告，不在这里重复作为主结论。每个 rollout 内同一完整标签最多计一次；一条 rollout 可以贡献多个 Pick/Place 标签，因此相应分母可以超过 rollout 数。

完整机器数据目录仍登记 `69` 份 task JSON；本报告分析表恢复 RGB-D、plain GP、TAGPoint、grasp 和 colored grasp 五个 condition，共使用 `45` 份 task JSON。skill-only、GP+skill 和 RGB 仍按既定要求不进入本报告主表。plain GP 的三个训练 seed 为 `autumn-dust-13`、`icy-vortex-9`、`2026092201`；TAGPoint 的三个训练 seed 为 `2026090701`、`2026090702`、`2026092201`。提交 `acae6da` 引入的新 `2026092201` 数据分别替换旧 skill-level 表中的 `rare-monkey-4` 和 `absurd-voice-2`；当前仓库已 fast-forward 至 `7e1a096`，后一个提交只新增 RGB-extension 报告，没有再次改变 GP/TAGPoint 原始数据。

TAGPoint 的 `2026092201/round_table` 按主实验登记采用两次 36-rollout formal trial 中成功数较高的一次（`19/36`；选择回执为 `logs/main-gp-newseed-0924/eval/formal36_max_selected/seed2026092201/rgbd_colored_gp/round_table.selection.json`）。RGB-D 排除错误 lineage 的 original checkpoint，使用 `2026090701`、`2026090702`、`2026091701`。每个 checkpoint/task 有 36 条 rollout，因此每个主表 condition 都有三个训练 seed、108 rollout/task。

新增 JSON 通过 aligned wrist、positive-meters depth、scripted annotation 与 reward-only endpoint success 校验。grasp 两组 condition 按本文件修改前的数据登记恢复：各自使用两个 supplemental aligned seed 和一个已经核验的 `fresh36_clean_n0` 原始 seed，不重新引入七月 policy-input 不确定批次。由于各 condition 的 train-seed 集合及评测批次并非完全配对，本文用于阶段定位，不把 condition 间差值解释为严格的 train-seed 因果效应。

### 数据来源登记

| Condition | 训练 seed | Source batch | Task JSON |
|---|---|---|---:|
| RGB-D | `2026090701`, `2026090702`, `2026091701` | 前两组 `supplemental_aligned_reward_only`；第三组 `main3seed_aligned_reward_only_0921` | 9 |
| RGB-D+GP | `autumn-dust-13`, `icy-vortex-9`, `2026092201` | 前两组 `original_main_0610`；第三组 `main_gp_newseed_0924_formal36` | 9 |
| RGB-D+colored GP (TAGPoint) | `2026090701`, `2026090702`, `2026092201` | 前两组 `supplemental_aligned_reward_only`；第三组 `main_gp_newseed_0924_formal36`，其中 round_table 使用登记的 max-selected retry36 | 9 |
| RGB-D+grasp | `2026090701`, `2026090702`, `morning-glitter-1-fresh36` | 前两组 `supplemental_aligned_reward_only`；第三组 `fresh36_clean_n0` | 9 |
| RGB-D+colored grasp | `2026090701`, `2026090702`, `eternal-cosmos-2-fresh36` | 前两组 `supplemental_aligned_reward_only`；第三组 `fresh36_clean_n0` | 9 |

每一 seed/task 均为 36 条 rollout。逐文件路径、`source_host`、batch、成功数和 SHA-256 以 [`source_manifest.csv`](./data/skill_level_multiseed/source_manifest.csv) 为权威登记；旧 batch 的生成与核验背景见 [`multi_task_condition_eval_0610.md`](./multi_task_condition_eval_0610.md)。

### 统计口径

- 对任一 stage，分母 `R` 是 rollout 中观察到该 stage 标签的 episode 数；分子 `C` 由后续不同标签或 episode 最终 success 推定。正常 canonical 序列中它对应 FSM 向下一 stage 转换，但当前计数器不单独校验转换方向或相邻性。因而 Place 的 `C/R` 通常是“完成 Place 并转入 Insert/进入 Place”，不包含 Insert 本身是否执行成功。
- §2–§5 每个单元格首先在每个训练 seed 内计算 `C/R`，再报告三个 seed 的算术平均值 `mean ± sample std`；方括号 `[ΣC/ΣR]` 是同一批记录的 pooled 完成数/到达数，仅用于样本量与溯源。
- §8 的 protocol 对比沿用先前约定的 pooled `100×ΣC/ΣR`，因此与 §5 的 seed mean 可能有轻微舍入/加权差异。
- 本分析文档展示 Insert，便于检查 Place→Insert→Screw 的完整漏斗；最终论文呈现仍可隐藏 Insert。skill-only、GP+skill 和 RGB 不恢复；grasp 与 colored grasp 恢复为诊断对照。
- 每个 stage 的逐 seed 分子、分母和 rate 均保存在 `stage_seed_summary.csv/per_seed_json`。若某 seed 没有 episode 到达某 stage，该 seed 的 rate 为 `null`，不进入该格 mean/std；`n_train` 仍表示登记了三个训练 checkpoint。
- `—` 表示没有 rollout 到达该阶段，不是 0% 成功率。
- Assembly annotation 只作为诊断字段，不替代 evaluator 的完整任务成功判定。

## 2. one_leg：逐 stage 成功率（cascading）

| Condition | n_train | top-leg-pick | top-leg-push | leg-top-pick | leg-top-place | leg-top-insert | leg-top-screw |
|---|---:|---:|---:|---:|---:|---:|---:|
| RGB-D | 3 | 100.00±0.00% [108/108] | 94.44±2.78% [102/108] | 100.00±0.00% [102/102] | 96.97±5.25% [99/102] | 99.05±1.65% [98/99] | 97.91±1.82% [96/98] |
| RGB-D+GP | 3 | 100.00±0.00% [108/108] | 97.22±2.78% [105/108] | 100.00±0.00% [105/105] | 92.51±7.95% [97/105] | 100.00±0.00% [97/97] | 94.84±4.60% [92/97] |
| RGB-D+colored GP (TAGPoint) | 3 | 100.00±0.00% [108/108] | 89.81±1.60% [97/108] | 100.00±0.00% [97/97] | 95.90±1.69% [93/97] | 96.77±3.23% [90/93] | 100.00±0.00% [90/90] |
| RGB-D+grasp | 3 | 100.00±0.00% [108/108] | 87.04±5.78% [94/108] | 100.00±0.00% [94/94] | 97.95±1.78% [92/94] | 97.81±1.90% [90/92] | 96.66±0.20% [87/90] |
| RGB-D+colored grasp | 3 | 100.00±0.00% [108/108] | 91.67±2.78% [99/108] | 100.00±0.00% [99/99] | 93.94±0.18% [93/99] | 98.92±1.86% [92/93] | 100.00±0.00% [92/92] |

## 3. round_table：逐 stage 成功率（cascading）

| Condition | n_train | top-leg-push | leg-top-pick | leg-top-place | leg-top-insert | leg-top-screw | base-leg-pick | base-leg-place | base-leg-insert | base-leg-screw |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RGB-D | 3 | 100.00±0.00% [108/108] | 95.37±1.60% [103/108] | 76.67±3.24% [79/103] | 100.00±0.00% [79/79] | 100.00±0.00% [79/79] | 96.34±3.57% [76/79] | 88.15±4.01% [67/76] | 93.93±5.28% [63/67] | 93.93±5.28% [59/63] |
| RGB-D+GP | 3 | 100.00±0.00% [108/108] | 90.74±1.60% [98/108] | 92.87±1.70% [91/98] | 98.89±1.92% [90/91] | 84.84±18.30% [76/90] | 93.05±3.30% [71/76] | 91.26±4.11% [64/70] | 97.92±3.61% [64/65] | 88.67±6.57% [57/64] |
| RGB-D+colored GP (TAGPoint) | 3 | 100.00±0.00% [108/108] | 92.59±5.78% [100/108] | 81.92±3.34% [82/100] | 97.65±2.04% [80/82] | 100.00±0.00% [80/80] | 94.95±2.31% [76/80] | 89.29±3.09% [68/76] | 100.00±0.00% [68/68] | 92.06±7.27% [63/68] |
| RGB-D+grasp | 3 | 100.00±0.00% [108/108] | 84.26±5.78% [91/108] | 81.23±2.65% [74/91] | 96.15±3.85% [71/74] | 93.94±10.50% [67/71] | 66.87±23.90% [43/67] | 33.94±52.26% [17/43] | 93.75±8.84% [15/17] | 89.29±15.15% [12/15] |
| RGB-D+colored grasp | 3 | 100.00±0.00% [108/108] | 93.52±1.60% [101/108] | 81.19±1.57% [82/101] | 95.06±5.66% [78/82] | 89.09±15.43% [69/78] | 75.83±12.38% [50/67] | 28.89±50.04% [13/50] | 100.00±0.00% [13/13] | 100.00±0.00% [13/13] |

## 4. lamp：逐 stage 成功率（cascading）

| Condition | n_train | base-bulb-push | bulb-base-pick | bulb-base-place | bulb-base-insert | bulb-base-screw | hood-base-pick | hood-base-place |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RGB-D | 3 | 100.00±0.00% [108/108] | 100.00±0.00% [108/108] | 48.15±5.78% [52/108] | 100.00±0.00% [52/52] | 67.15±6.30% [35/52] | 93.94±10.50% [26/28] | 100.00±0.00% [25/25] |
| RGB-D+GP | 3 | 99.07±1.60% [107/108] | 99.05±1.65% [106/107] | 57.46±7.97% [61/106] | 100.00±0.00% [60/60] | 59.74±2.44% [36/60] | 95.83±7.22% [24/25] | 100.00±0.00% [24/24] |
| RGB-D+colored GP (TAGPoint) | 3 | 98.15±3.21% [106/108] | 99.02±1.70% [105/106] | 49.49±2.91% [52/105] | 100.00±0.00% [52/52] | 71.34±3.35% [37/52] | 100.00±0.00% [28/28] | 100.00±0.00% [27/27] |
| RGB-D+grasp | 3 | 99.07±1.60% [107/108] | 96.27±1.58% [103/107] | 55.49±13.50% [57/103] | 100.00±0.00% [57/57] | 76.80±6.11% [43/56] | 97.22±4.81% [28/29] | 96.30±6.42% [26/27] |
| RGB-D+colored grasp | 3 | 99.07±1.60% [107/108] | 96.27±1.58% [103/107] | 47.51±8.31% [49/103] | 100.00±0.00% [49/49] | 85.55±15.96% [41/49] | 90.77±10.09% [30/33] | 100.00±0.00% [29/29] |

## 5. Cross-task skill-type 汇总

| Condition | n_train | Push | Pick | Place | Insert | Screw |
|---|---:|---:|---:|---:|---:|---:|
| RGB-D | 3 | 98.15±0.93% [318/324] | 98.13±0.31% [523/533] | 77.78±2.17% [322/414] | 98.31±1.54% [292/297] | 92.14±2.44% [269/292] |
| RGB-D+GP | 3 | 98.77±1.41% [320/324] | 96.79±0.63% [512/529] | 83.62±0.19% [337/403] | 99.35±0.56% [311/313] | 83.83±8.17% [261/311] |
| RGB-D+colored GP (TAGPoint) | 3 | 95.99±1.41% [311/324] | 97.52±1.20% [514/527] | 79.49±0.94% [322/405] | 98.28±0.65% [290/295] | 93.04±1.89% [270/290] |
| RGB-D+grasp | 3 | 95.37±2.45% [309/324] | 91.10±2.45% [467/513] | 74.38±8.15% [266/358] | 97.11±0.42% [233/240] | 90.36±4.17% [209/232] |
| RGB-D+colored grasp | 3 | 96.91±0.53% [314/324] | 94.08±2.76% [491/522] | 69.61±8.68% [266/382] | 97.68±2.95% [232/237] | 93.13±4.91% [215/232] |

## 6. 连续 stage 的 compounding-error 线索

本报告不再尝试得出“哪个单独 skill 提升最大”的结论，也不建议把 skill-level analysis 写成独立论文章节。改为把同一 task/零件上相邻的 stage 串起来，检查 condition 是否减少前序动作误差对后续操作的传递。

对序列 `s_0 → … → s_k`，定义 `sequence survival = C(s_k) / R(s_0)`：分母是进入序列首 stage 的 episode 数，分子是完成序列末 stage 的 episode 数。这是同一具体 stage sequence 的累积存活率，不合并不同 task/零件。

本章所有 condition 均使用各自完整的三个训练 seed。表格百分比为三-seed mean±sample SD，方括号为三 seed pooled `[C/R]`；不在本章使用两-seed 或单-seed 子集得出结论。

### 6.1 Pick→Place：抓取结果对放置的传递

| Task / sequence | RGB-D | GP | TAGPoint | Grasp | Colored grasp |
|---|---:|---:|---:|---:|---:|
| one_leg / leg pick→place | 96.97±5.25% [99/102] | 92.51±7.95% [97/105] | 95.90±1.69% [93/97] | 97.95±1.78% [92/94] | 93.94±0.18% [93/99] |
| round_table / leg pick→place | 73.15±4.24% [79/108] | 84.26±1.60% [91/108] | 75.93±6.99% [82/108] | 68.52±6.42% [74/108] | 75.93±1.60% [82/108] |
| round_table / base pick→place | 84.87±3.25% [67/79] | 83.88±4.55% [64/76] | 84.81±4.50% [68/80] | 30.96±50.21% [17/67] | 24.07±41.70% [13/67] |
| lamp / bulb pick→place | 48.15±5.78% [52/108] | 56.96±8.44% [61/107] | 49.02±3.26% [52/106] | 53.36±12.73% [57/107] | 45.82±8.67% [49/107] |
| lamp / hood pick→place | 90.24±9.17% [25/28] | 95.83±7.22% [24/25] | 96.30±6.42% [27/28] | 89.35±2.12% [26/29] | 87.44±6.54% [29/33] |

这一组没有普遍的 condition 改善。plain GP 对 `round_table/leg` 和 `lamp/bulb` 较高，但在 `one_leg` 和 `round_table/base` 没有重现；TAGPoint−RGB-D 的三-seed mean 差值从 `-1.07` 到 `+6.06 pp`，多数差值小于对应的 seed SD，且 hood 只有 25–28 个 pooled 入口样本。因此当前不支持“condition 普遍减少不良 grasp pose 对 Place 的累积影响”。

### 6.2 Pick→Place→Insert：抓取/放置误差对插入的传递

| Task / sequence | RGB-D | GP | TAGPoint | Grasp | Colored grasp |
|---|---:|---:|---:|---:|---:|
| one_leg / leg pick→place→insert | 96.02±4.65% [98/102] | 92.51±7.95% [97/105] | 92.83±4.57% [90/97] | 95.79±1.61% [90/94] | 92.93±1.76% [92/99] |
| round_table / leg pick→place→insert | 73.15±4.24% [79/108] | 83.33±2.78% [90/108] | 74.07±5.78% [80/108] | 65.74±4.24% [71/108] | 72.22±5.56% [78/108] |
| round_table / base pick→place→insert | 79.82±7.50% [63/79] | 83.37±7.37% [64/76] | 84.81±4.50% [68/80] | 27.26±43.80% [15/67] | 24.07±41.70% [13/67] |
| lamp / bulb pick→place→insert | 48.15±5.78% [52/108] | 56.01±9.47% [60/107] | 49.02±3.26% [52/106] | 53.36±12.73% [57/107] | 45.82±8.67% [49/107] |

这一序列把 Pick→Place 之后的 Insert 损失也包含进来。TAGPoint−RGB-D 的三-seed mean 差值分别为 `-3.18/+0.93/+4.99/+0.87 pp`。最明确的新线索是 `round_table/base`：Pick→Place 时 TAGPoint−RGB-D 只有 `-0.06 pp`，纳入 Insert 后变为 `+4.99 pp`；TAGPoint 的 sequence mean 保持 `84.81%`，RGB-D 则从 `84.87%` 降到 `79.82%`。因此差异主要出现在 Place→Insert 的误差传递，而不是 Pick→Place 本身。其他三条序列没有重现这个方向。

### 6.3 Place→Insert→Screw：放置结果对旋拧的传递

| Task / sequence | RGB-D | GP | TAGPoint | Grasp | Colored grasp |
|---|---:|---:|---:|---:|---:|
| one_leg / leg place→insert→screw | 94.03±5.32% [96/102] | 87.80±9.66% [92/105] | 92.83±4.57% [90/97] | 92.59±1.49% [87/94] | 92.93±1.76% [92/99] |
| round_table / leg place→insert→screw | 76.67±3.24% [79/103] | 77.68±15.43% [76/98] | 79.99±3.24% [80/100] | 73.28±7.79% [67/91] | 68.42±10.00% [69/101] |
| round_table / base place→insert→screw | 77.69±5.65% [59/76] | 80.37±8.34% [57/70] | 82.34±9.34% [63/76] | 24.13±35.35% [12/43] | 28.89±50.04% [13/50] |
| lamp / bulb place→insert→screw | 32.41±5.78% [35/108] | 33.88±6.77% [36/106] | 35.27±1.68% [37/105] | 41.85±10.77% [43/103] | 39.83±3.75% [41/103] |

按三-seed mean，TAGPoint 相对 RGB-D 在 `round_table/leg`、`round_table/base`、`lamp/bulb` 分别为 `+3.32/+4.65/+2.86 pp`，但 `one_leg` 为 `-1.19 pp`。这比 Pick→Place 更像一个可追踪的线索，但 `round_table/base` 两个 condition 的 seed SD 为 `5.65/9.34 pp`，目前仍不是稳定的全任务提升。

### 6.4 三-seed 序列对比

下表所有 rate 和差值均使用各 condition 完整的三个训练 seed；前两列为三-seed mean±sample SD，方括号保留 pooled `[C/R]`。Δ 列是两组三-seed mean 之差，不是单 seed 差值。

| Sequence | RGB-D 3-seed | TAGPoint 3-seed | TAGPoint−RGB-D | TAGPoint−GP |
|---|---:|---:|---:|---:|
| one_leg / leg pick→place | 96.97±5.25% [99/102] | 95.90±1.69% [93/97] | -1.07 | +3.38 |
| round_table / leg pick→place | 73.15±4.24% [79/108] | 75.93±6.99% [82/108] | +2.78 | -8.33 |
| round_table / base pick→place | 84.87±3.25% [67/79] | 84.81±4.50% [68/80] | -0.06 | +0.93 |
| lamp / bulb pick→place | 48.15±5.78% [52/108] | 49.02±3.26% [52/106] | +0.87 | -7.94 |
| lamp / hood pick→place | 90.24±9.17% [25/28] | 96.30±6.42% [27/28] | +6.06 | +0.46 |
| one_leg / leg pick→place→insert | 96.02±4.65% [98/102] | 92.83±4.57% [90/97] | -3.18 | +0.32 |
| round_table / leg pick→place→insert | 73.15±4.24% [79/108] | 74.07±5.78% [80/108] | +0.93 | -9.26 |
| round_table / base pick→place→insert | 79.82±7.50% [63/79] | 84.81±4.50% [68/80] | **+4.99** | +1.44 |
| lamp / bulb pick→place→insert | 48.15±5.78% [52/108] | 49.02±3.26% [52/106] | +0.87 | -6.99 |
| one_leg / leg place→insert→screw | 94.03±5.32% [96/102] | 92.83±4.57% [90/97] | -1.19 | +5.03 |
| round_table / leg place→insert→screw | 76.67±3.24% [79/103] | 79.99±3.24% [80/100] | +3.32 | +2.31 |
| round_table / base place→insert→screw | 77.69±5.65% [59/76] | 82.34±9.34% [63/76] | **+4.65** | +1.97 |
| lamp / bulb place→insert→screw | 32.41±5.78% [35/108] | 35.27±1.68% [37/105] | **+2.86** | +1.39 |

三-seed 结果中，Pick→Place 仍没有稳定方向。Pick→Place→Insert 新增的最大正值是 `round_table/base +4.99 pp`，且对照 Pick→Place 的 `-0.06 pp` 表明差异出现在加入 Insert 之后；其他三条序列未重现。Place→Insert→Screw 上，TAGPoint−RGB-D 在 `round_table/leg`、`round_table/base`、`lamp/bulb` 分别为 `+3.32/+4.65/+2.86 pp`，是三个候选线索；但这些差值均小于或接近 condition 内的 checkpoint SD，不足以宣称稳定增益。

与同样为三-seed 的 fixed state-bank 对照：`round_table/leg` 的单步 Place/Screw 差值为 `0.00/-1.39 pp`，连续链却是 `+3.32 pp`；`round_table/base` 的单步差值为 `+0.69/+2.08 pp`，连续链为 `+4.65 pp`；`lamp/bulb` 的单步差值为 `+2.78/0.00 pp`，连续链为 `+2.86 pp`。因此 compounding/history 交互的主要候选在 round-table 两条链；lamp 的链式差值基本可由局部 Place 差值解释。这仍不是独立因果估计。

### 6.5 解释边界

1. sequence survival 使用同一 condition 的首/末 stage aggregate count，仍受 survivor selection 和异常 FSM 标签影响；它不直接证明中间物理 pose 就是失败原因。
2. `lamp/bulb-screw` 受已知 task-success fallback 影响，因此 lamp 结果只作支持性线索；`round_table/base` 是当前更值得进一步核验的场景。
3. TAGPoint−GP 的三-seed mean 在四条 Place→Screw 序列上均为正，分别是 `+5.03/+2.31/+1.97/+1.39 pp`；但 GP 与 TAGPoint 的三个 checkpoint ensemble 不是完全配对的训练 seed，且多数差值小于 condition 内 seed SD。因此这只是一致方向的描述性线索，不足以声称颜色语义相对 plain GP 稳定减少 compounding error。
4. grasp/colored-grasp 的 round-table base 序列对 source batch 极度敏感，不适合作为主结论。
5. 要把该线索升级为物理机制结论，下一步应在 matched rollout 中直接记录 Pick 结束 grasp-pose error、Place 结束 part-pose error，再用这两个连续变量预测后续 Place/Screw 成功，而不只使用 FSM count。
6. 当前 skill source 与 main registered RGB-D 存在已登记的 source-selection shift，所以这些 sequence 数字用于定位现象，不用于精确分解 overall `+6.17 pp`。完整审计见 [`skill_level_metric_redesign_20260925.md`](./skill_level_metric_redesign_20260925.md)。

## 7. 旧单-stage 图（仅供诊断）

以下图保留旧单-stage 视图以便审计，不再用于宣称某个 skill 提升最大；序列结论以 §6 的完整三-seed mean/std 和 pooled `C/R` 为准。

![逐完整 skill stage 的 TAGPoint 差值](./figures/skill_level_multiseed/skill_level_stage_contrasts_multiseed.png)

**图 1｜逐完整 stage 的三 seed mean 差值（cascading）。** 左图为 `TAGPoint−RGB-D`，右图为 `TAGPoint−plain GP`。图按最终呈现约定隐藏 Insert，但 §2–§5 的分析表和机器 CSV 保留 Insert；右图显示 TAGPoint 相对 GP 的正向差异集中于 Screw，Place 则多为负。

![TAGPoint 相对 RGB-D 与 plain GP 的四类 skill 完成率差值](./figures/skill_level_multiseed/skill_level_condition_contrasts_multiseed.png)

**图 2｜TAGPoint 的两个 pooled skill-type 对比。** 横轴依次为 Push、Pick、Place、Screw；柱高是 pooled `ΣC/ΣR` 差值，不是 seed mean。该图用于与 fixed state-bank 的四类汇总对齐，不替代图 1 的逐 stage 结论。

![多 seed 的 Place 步骤比较](./figures/skill_level_multiseed/skill_level_place_comparison_multiseed.png)

**图 3｜不同 Place stage 的 pooled 对比。** a 展示 RGB-D、plain GP、TAGPoint 的 pooled `C/R`；b 展示 `TAGPoint−RGB-D` 与 `TAGPoint−plain GP`。hood placement 因历史标签覆盖不完整继续排除。

## 8. Fixed-entry 主比较与 cascading 次分析

两套 protocol 的详细重新解释见 [`skill_level_state_bank_compounding_analysis_20260925.md`](./skill_level_state_bank_compounding_analysis_20260925.md)。本节保留汇总表，但结论顺序调整为：**fixed state-bank 用于比较相同入口状态下的 condition 局部能力；cascading 只用于描述加入 policy 历史、不同到达率和 survivor selection 后的变化。**

固定入口结果见 [`clean_skill_level_analysis_results_20260924.md`](./clean_skill_level_analysis_results_20260924.md)。下表只对齐共同的 Push/Pick/Place/Screw 类型；cascading 从任务起点执行，fixed-entry 从统一 expert intermediate state 恢复，二者回答不同问题。

| Contrast | Protocol | Push | Pick | Place | Screw |
|---|---|---:|---:|---:|---:|
| TAGPoint−RGB-D | cascading | -2.16 | -0.59 | +1.73 | +0.98 |
| TAGPoint−RGB-D | fixed-entry | +0.46 | -0.46 | -0.28 | -0.18 |
| TAGPoint−plain GP | cascading | -2.78 | +0.75 | -4.12 | +9.18 |
| TAGPoint−plain GP | fixed-entry | 0.00 | +1.04 | -3.06 | +1.21 |

fixed-entry 中 TAGPoint 相对 RGB-D 的 18-stage macro 为 `-0.19 pp`，相对 plain GP 为 `-0.23 pp`，说明从同一个稳定 expert state 启动时，没有出现广泛的 clean local success 提升。颜色相对 plain GP 在 Pick/Screw 上只有小幅增量（`+1.04/+1.21 pp`），Place 则为 `-3.06 pp`。clean tracking error 也呈现 Screw 略低、Place 更高的同向结果。

该表作为旧 skill-type protocol 对照保留，不再用于主结论。特别是 cascading 的 TAGPoint−GP Screw `+9.18 pp` 明显大于完整三-seed Place→Screw 序列中的 `+1.39` 至 `+5.03 pp`；这说明跨 stage 的 skill-type pooled 差值不能直接称为 compounding-error effect。本报告的新主线是 §6 的具体序列、完整三-seed mean/std 和原始 `C/R`。

## 9. 解释边界与后续检查

1. 本分析比较的是 policy 从任务起点运行后形成的阶段入口分布，不是将每个 policy 放到同一物理入口状态的独立 skill benchmark。
2. §2–§5 使用 seed mean±sample std；§8 和旧式汇总图使用 pooled `ΣC/ΣR`。后者按实际到达数加权，不能与 seed mean 混称为同一个统计量。
3. 表内五个 condition 都是 `n_train=3`，但不是逐 seed 配对对照；等样本量不等于 paired comparison。
4. TAGPoint `2026092201/round_table` 使用用户指定规则登记的 max-selected retry。grasp/colored grasp 又各自混合两个 supplemental aligned seed 与一个历史 `fresh36_clean_n0` seed；这些 source/batch 差异必须随结果一起保留，不能把小幅差值完全归因于 condition。
5. fixed-entry analysis 已消除 policy 自身前序轨迹造成的入口差异，但与本表并非同一 protocol 下的严格分解。更严格的验证需要同一组 checkpoint、同一 state bank 和 paired rollout seeds。

## 10. 机器可读产物

- 主实验 train-seed 登记与 registration rule：[`main_experiment_registered_20260925.csv`](./data/main_experiment_registered_20260925.csv)
- TAGPoint `2026092201/round_table` 选择回执：`logs/main-gp-newseed-0924/eval/formal36_max_selected/seed2026092201/rgbd_colored_gp/round_table.selection.json`
- 原始文件登记与哈希：[`source_manifest.csv`](./data/skill_level_multiseed/source_manifest.csv)
- 输入校验：[`validation.csv`](./data/skill_level_multiseed/validation.csv)
- 完整标签计数：[`per_step.csv`](./data/skill_level_multiseed/per_step.csv)
- 逐完整 stage 的三 seed mean/std、pooled counts 与逐 seed JSON：[`stage_seed_summary.csv`](./data/skill_level_multiseed/stage_seed_summary.csv)
- 十三条具体 Pick→Place / Pick→Place→Insert / Place→Insert→Screw 序列的五 condition 计数、完整三-seed mean/std、pooled `C/R` 与逐 seed JSON：[`sequence_compounding.csv`](./data/skill_level_multiseed/sequence_compounding.csv)
- fixed state-bank 与 cascading 的 18-stage 对齐数据：[`state_bank_vs_cascading.csv`](./data/skill_level_multiseed/state_bank_vs_cascading.csv)
- state-bank 优先的 compounding-error 分析：[`skill_level_state_bank_compounding_analysis_20260925.md`](./skill_level_state_bank_compounding_analysis_20260925.md)
- overall/source-cohort audit 与可加和指标重设计：[`skill_level_metric_redesign_20260925.md`](./skill_level_metric_redesign_20260925.md)
- 分任务 skill-type：[`task_skill_type.csv`](./data/skill_level_multiseed/task_skill_type.csv)
- 跨任务 pooled 与 seed 统计：[`cross_task_skill_type.csv`](./data/skill_level_multiseed/cross_task_skill_type.csv)
- 逐 seed skill-type：[`seed_skill_type.csv`](./data/skill_level_multiseed/seed_skill_type.csv)
- Place 标签：[`place_steps.csv`](./data/skill_level_multiseed/place_steps.csv)
