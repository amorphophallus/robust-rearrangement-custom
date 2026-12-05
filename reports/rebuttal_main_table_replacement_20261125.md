# ICLR 2027 Rebuttal · FurnitureBench 主表替换对比

更新日期：2026-11-30（北京时间）。在 11 月 25 日创建的同一文档中更新。本版使用 r218 上最新全量矩阵与正式结果 JSON，原表数值沿用论文既有登记版本。

**17 个计划 checkpoint 全部完成 300,000 步训练和每任务 36 rollout 的正式评测，共 51 个 run × task 单元、1,836 条 rollout。** 本版完整替换主表 7 行。RGB-D No Condition、GP、Colored GP 三行继续引用原表。P5–P8 已采用修复后全帧坐标轴评测结果，11 月 25 日的“待定”登记在本版解除。

**11 月 30 日追加审计：当前主表混用了不同示范版本、seed 组合和执行方式。数值与登记保持原样；统一训练前，跨版本差值仅作描述性比较。详细来源、配置核对与 9/18/20/21 个 checkpoint 的范围见文末。**

## 更新后的完整主表

单位为成功率（%），每格为训练 seed 间的均值 ± 样本标准差（ddof=1）。每个 seed 的 Overall 为三个任务成功数之和除以 108，然后对各训练 seed 的 Overall 求均值和标准差。每行等权汇总训练 seed。三个任务是 One-Leg、Round-Table、Lamp。

| Conditioning Interface | Modality | Seed 数 | One-Leg (%) | Round-Table (%) | Lamp (%) | Overall (%) | 结果来源 |
|---|---|---:|---:|---:|---:|---:|---|
| No Condition | RGB | 3 | 89.81 ± 6.99 | 57.41 ± 5.78 | 28.70 ± 4.24 | 58.64 ± 3.25 | P3、P4、P9 |
| No Condition | RGB-D | 3 | 82.41 ± 1.60 | 49.07 ± 1.60 | 25.93 ± 5.78 | 52.47 ± 1.93 | 原表 |
| GP | RGB | 2 | 84.72 ± 1.96 | 50.00 ± 3.93 | 33.33 ± 3.93 | 56.02 ± 0.65 | P10、P11 |
| GP | RGB-D | 3 | 85.19 ± 6.99 | 52.78 ± 15.47 | 33.33 ± 7.35 | 57.10 ± 5.10 | 原表 |
| Colored GP | RGB | 2 | 86.11 ± 3.93 | 50.00 ± 3.93 | 29.17 ± 1.96 | 55.09 ± 1.96 | P1、P2 |
| Colored GP | RGB-D | 3 | 83.33 ± 2.78 | 58.33 ± 12.11 | 34.26 ± 1.60 | 58.64 ± 4.57 | 原表 |
| 6D grasp | RGB | 2 | 87.50 ± 5.89 | 68.06 ± 9.82 | 47.22 ± 11.79 | 67.59 ± 5.24 | P12、P13 |
| 6D grasp | RGB-D | 3 | 80.56 ± 5.56 | 68.52 ± 4.24 | 54.63 ± 15.30 | 67.90 ± 8.09 | P5、P6、P16 |
| Colored grasp | RGB | 2 | 84.72 ± 1.96 | 69.44 ± 3.93 | 41.67 ± 3.93 | 65.28 ± 1.96 | P14、P15 |
| Colored grasp | RGB-D | 3 | 79.63 ± 3.21 | 64.81 ± 4.24 | 52.78 ± 14.70 | 65.74 ± 4.04 | P7、P8、P17 |

17 个新 checkpoint 在这 7 行中各使用一次。RGB No Condition 与两个 RGB-D 旋转 setting 的三个 seed 都由新训练组成。原第三个历史 checkpoint（No Condition 的 `2026091701`、6D grasp 的 `morning-glitter-1`、Colored grasp 的 `eternal-cosmos-2`）已由 `2026090703` 替换。RGB GP 与两个 RGB 旋转 setting 的两个 seed 为 `2026090701/02`，RGB Colored GP 保留其原计划的 `2026091801/02`。

## 相对原主表的变化

Δ 为新结果减原表结果，单位为百分点（pp），使用未舍入均值计算。

| Setting | Modality | 原 Overall (%) | 新 Overall (%) | Δ One-Leg | Δ Round-Table | Δ Lamp | Δ Overall |
|---|---|---:|---:|---:|---:|---:|---:|
| No Condition | RGB | 48.15 ± 3.34 | 58.64 ± 3.25 | +5.56 | +15.74 | +10.19 | +10.49 |
| GP | RGB | 48.61 ± 1.96 | 56.02 ± 0.65 | -0.69 | +4.17 | +18.75 | +7.41 |
| Colored GP | RGB | 47.92 ± 2.95 | 55.09 ± 1.96 | -1.39 | +4.17 | +18.75 | +7.18 |
| 6D grasp | RGB | 35.42 ± 0.98 | 67.59 ± 5.24 | +2.08 | +59.72 | +34.72 | +32.18 |
| 6D grasp | RGB-D | 46.30 ± 8.49 | 67.90 ± 8.09 | -6.48 | +53.70 | +17.59 | +21.60 |
| Colored grasp | RGB | 38.89 ± 7.86 | 65.28 ± 1.96 | -0.69 | +52.78 | +27.08 | +26.39 |
| Colored grasp | RGB-D | 47.53 ± 5.58 | 65.74 ± 4.04 | -7.41 | +42.59 | +19.44 | +18.21 |

原 RGB 带引导 setting 每 checkpoint/task 为 24 rollout，重跑结果为 36。原表其余行每 checkpoint/task 为 36。上表展示同一 setting 的版本更新，seed 替换、训练数据和评测版本的具体变更记录于下文。

## 深度与接口差值

以下深度差均为同一接口的 RGB-D 均值减 RGB 均值（pp）。

| Conditioning Interface | ΔDepth One-Leg | ΔDepth Round-Table | ΔDepth Lamp | ΔDepth Overall |
|---|---:|---:|---:|---:|
| No Condition | -7.41 | -8.33 | -2.78 | -6.17 |
| GP | +0.46 | +2.78 | 0.00 | +1.08 |
| Colored GP | -2.78 | +8.33 | +5.09 | +3.55 |
| 6D grasp | -6.94 | +0.46 | +7.41 | +0.31 |
| Colored grasp | -5.09 | -4.63 | +11.11 | +0.46 |

以下在同一输入模态下比较接口，均为前者减后者（pp）。

| 比较 | Δ One-Leg | Δ Round-Table | Δ Lamp | Δ Overall |
|---|---:|---:|---:|---:|
| RGB · GP − No Condition | -5.09 | -7.41 | +4.63 | -2.62 |
| RGB · Colored GP − GP | +1.39 | 0.00 | -4.17 | -0.93 |
| RGB · 6D grasp − GP | +2.78 | +18.06 | +13.89 | +11.57 |
| RGB · Colored grasp − 6D grasp | -2.78 | +1.39 | -5.56 | -2.31 |
| RGB-D · GP − No Condition | +2.78 | +3.70 | +7.41 | +4.63 |
| RGB-D · Colored GP − GP | -1.85 | +5.56 | +0.93 | +1.54 |
| RGB-D · 6D grasp − GP | -4.63 | +15.74 | +21.30 | +10.80 |
| RGB-D · Colored grasp − 6D grasp | -0.93 | -3.70 | -1.85 | -2.16 |

## 当前数值的描述性差异（待统一实验后定稿）

1. **旋转标记更新后的主要收益出现在 Round-Table 与 Lamp。** RGB 6D grasp 的 Overall 从 35.42% 到 67.59%，RGB-D 从 46.30% 到 67.90%。相对当前 GP，6D grasp 的 Overall 在 RGB 和 RGB-D 下分别高 11.57 和 10.80 pp。One-Leg 上 6D grasp 与 GP 的差值在 RGB 下为 +2.78 pp，RGB-D 下为 −4.63 pp。因此旧版“旋转标记没有一致收益”的概括需要修订。当前新版轴条件在较难的两个任务上取得较大经验收益，One-Leg 的效果随模态变化。
2. **夹爪开合 cue 的收益仍随任务变化。** Colored GP 相对 GP 的 Overall 在 RGB 下为 −0.93 pp，RGB-D 下为 +1.54 pp。Colored grasp 相对 6D grasp 在 RGB/RGB-D 下分别为 −2.31/−2.16 pp。Colored grasp 在 RGB 的 Round-Table 上高 1.39 pp，其余比较方向见差值表。这些结果支持逐任务讨论额外 cue。
3. **深度的总体增量明显收窄。** 当前五行 Overall ΔDepth 分别为 −6.17、+1.08、+3.55、+0.31、+0.46 pp。五个接口中四个的 One-Leg ΔDepth 为负，GP 为 +0.46 pp，较难任务的多数列为正。正文中的“所有 condition 都因 depth 获益”与“depth 普遍大幅放大接口收益”需据此修改。可以写成“在本次配置下，深度对较难任务的多数比较有帮助，整体收益依赖接口和任务”。
4. **目标点对所有 RGB-D 任务的正收益仍成立。** RGB-D GP 相对 No Condition 的三任务差值为 +2.78/+3.70/+7.41 pp。RGB 下相应差值为 −5.09/−7.41/+4.63 pp。此前“目标点会损害困难 RGB 任务”的概括需要细化，本次下降出现在 One-Leg 和 Round-Table，Lamp 得到提升。
5. **新版轴的变化同时涉及渲染和训练示范。** 点条件使用原主实验 300 条、125,307 帧示范，轴条件使用重新采集的 300 条、135,040 帧示范。新旧 grasp 的提升可以按 setting 更新来报告。将其全部归因于减少遮挡、增加旋转信息或某一种内部机制，需要在相同轨迹上的进一步对照。这里报告均值、样本标准差和经验差异，显著性结论需另做统计分析。

## 逐 checkpoint 正式计数

所有单元均为 formal36。P5–P8 使用 11 月 25 日修复后的正式结果，登记已完成。

| 队列 | 正式 run ID | 训练 seed | One-Leg | Round-Table | Lamp | Overall | 批次 |
|---|---|---:|---:|---:|---:|---:|---|
| P1 | `rb-rgb-tagpoint-imagenet-2026091801` | `2026091801` | 30/36 | 17/36 | 11/36 | 58/108 | A |
| P2 | `rb-rgb-tagpoint-imagenet-2026091802` | `2026091802` | 32/36 | 19/36 | 10/36 | 61/108 | A |
| P3 | `rb-rgb-no-condition-imagenet-2026090701-retry2` | `2026090701` | 30/36 | 20/36 | 10/36 | 60/108 | B |
| P4 | `rb-rgb-no-condition-imagenet-2026090702` | `2026090702` | 35/36 | 19/36 | 9/36 | 63/108 | B |
| P5 | `rb-rgbd-grasp-part-2026090701` | `2026090701` | 31/36 | 26/36 | 26/36 | 83/108 | C |
| P6 | `rb-rgbd-grasp-part-2026090702` | `2026090702` | 29/36 | 25/36 | 17/36 | 71/108 | C |
| P7 | `rb-rgbd-grasp-part-colored-2026090701` | `2026090701` | 30/36 | 22/36 | 17/36 | 69/108 | C |
| P8 | `rb-rgbd-grasp-part-colored-2026090702` | `2026090702` | 28/36 | 25/36 | 15/36 | 68/108 | C |
| P9 | `rb-rgb-no-condition-imagenet-2026090703` | `2026090703` | 32/36 | 23/36 | 12/36 | 67/108 | D |
| P10 | `rb-rgb-gp-imagenet-2026090701` | `2026090701` | 31/36 | 17/36 | 13/36 | 61/108 | D |
| P11 | `rb-rgb-gp-imagenet-2026090702` | `2026090702` | 30/36 | 19/36 | 11/36 | 60/108 | D |
| P12 | `rb-rgb-grasp-axes-imagenet-2026090701` | `2026090701` | 30/36 | 27/36 | 20/36 | 77/108 | D |
| P13 | `rb-rgb-grasp-axes-imagenet-2026090702` | `2026090702` | 33/36 | 22/36 | 14/36 | 69/108 | D |
| P14 | `rb-rgb-grasp-axes-colored-imagenet-2026090701` | `2026090701` | 30/36 | 26/36 | 16/36 | 72/108 | D |
| P15 | `rb-rgb-grasp-axes-colored-imagenet-2026090702` | `2026090702` | 31/36 | 24/36 | 14/36 | 69/108 | D |
| P16 | `rb-rgbd-grasp-axes-2026090703` | `2026090703` | 27/36 | 23/36 | 16/36 | 66/108 | D |
| P17 | `rb-rgbd-grasp-axes-colored-2026090703` | `2026090703` | 28/36 | 23/36 | 25/36 | 76/108 | D |

批次 A/B/C/D 分别完成 6/6/12/27 个任务单元，合计 51。每行 Overall 可由三个任务计数直接相加核对。全部 17 个模型跨任务合计成功 1,150/1,836，此值仅用于计数校验，主表仍按 setting 独立汇总。

## 训练配置、数据和评测修复

| Setting | 实际训练 seeds | 数据集 | LMDB annotation mode |
|---|---|---|---|
| RGB · No Condition | `2026090701`、`2026090702`、`2026090703` | 原主实验库 · `rgbd-skill/furniturebench.lmdb` | `none` |
| RGB · GP | `2026090701`、`2026090702` | 原主实验库 · `rgbd-gp-skill/furniturebench.lmdb` | `guidance-point` |
| RGB · Colored GP | `2026091801`、`2026091802` | 原主实验库 · `rgbd-colored-gp/furniturebench.lmdb` | `guidance-point-colored` |
| RGB · 6D grasp | `2026090701`、`2026090702` | 新轴库 · `rgbd-grasp-part/furniturebench.lmdb` | `grasp-axes-all` |
| RGB-D · 6D grasp | `2026090701`、`2026090702`、`2026090703` | 新轴库 · `rgbd-grasp-part/furniturebench.lmdb` | `grasp-axes-all` |
| RGB · Colored grasp | `2026090701`、`2026090702` | 新轴库 · `rgbd-colored-grasp-part/furniturebench.lmdb` | `grasp-axes-all-colored` |
| RGB-D · Colored grasp | `2026090701`、`2026090702`、`2026090703` | 新轴库 · `rgbd-colored-grasp-part/furniturebench.lmdb` | `grasp-axes-all-colored` |

- 原主实验库根目录为 `/mnt/nas/datasets_tmp/rr_main_supplement_0906_scripted_100per_task_v1/processed/lmdb/`。
- 新轴库的交付根目录为 `/home/hy/rr-rebuttal-fb-grasp-axes-allframes-100per-task-20261111/`。两个新轴库共享 300 条、135,040 帧示范和 manifest `dca3c2b06f8e4cd8a310586524f88fa84d39b16ac70b48e270cb0ad6b276036b`，训练节点使用各自本地 SSD 副本。
- 所有新训练的 ResNet-18 都启用 `vision_encoder.pretrained=true`，encoder 可训练。RGB 为 `observation_type=image` 与 `resnet18`，RGB-D 为 `observation_type=rgbd` 与 `resnet18_rgbd`。
- 有效 batch 均为 512，3,000 epochs × 100 optimizer steps，最终 sidecar 均为 epoch 2999 / global step 300,000。P5 使用双卡、每卡 batch 256，其余 16 个采用单卡 microbatch 256、梯度累计 2 步。Actor/encoder 学习率均为 `1e-4`，cosine、10,000 steps warmup、weight decay `1e-6`，FP32。训练执行方式与历史双卡版本的差异在解释初始化效应时需要一并说明。
- 正式评测统一使用 simulator seed 0、12 envs、36 rollout/task、low randomness、scripted annotation、physics-reward success，original front 和 center-crop-224 wrist。RGB-D 的深度契约为 `positive_meters`。
- 11 月 25 日修复的 evaluator 按 checkpoint 的 `grasp-axes-all` / `grasp-axes-all-colored` 选择全帧轴渲染，登记记录训练 LMDB 与线上渲染抽样逐像素一致 10/10。已逐单元检查 P5–P8 与 P9–P17 中的旋转模型均有 `policy_grasp_axes_mode=true`，点条件为 false。
- P5–P8 原先的旧矩形评测保留在批次 C 的 `legacy_rect_results/`。本版使用同目录的 `formal36/results/` 下复评数值。Validation12 作为正式评测前的验证记录留在各批次原目录。

## 可追溯来源与本次核对

| 批次 | 节点／归档位置 | 使用的 checkpoint |
|---|---|---|
| A | base · `/home/huyue/tmp/rr-iclr2027-rebuttal-eval-20261118/` | P1/P2 |
| B | r218 · `/data/hy/robust-rearrangement/logs/iclr2027-rebuttal-handoff/eval_remaining_four_20261123_archive/` | P3/P4 |
| C | NAS · `/mnt/nas/datasets_tmp/rr_main_supplement_0906_scripted_100per_task_v1/training/eval/iclr2027_rebuttal/grasp_axes_corrected_20261125/` | P5–P8 |
| D | NAS · `/mnt/nas/datasets_tmp/rr_main_supplement_0906_scripted_100per_task_v1/training/eval/iclr2027_rebuttal/newnine_20261130/` | P9–P17 |

正式 JSON 路径统一为 `<批次根>/formal36/results/<正式 run ID>/<task>.json`。批次 D 的 base 原件位于 `/home/huyue/tmp/rr-iclr2027-rebuttal-eval-newnine-20261130/`，`COMPLETE` 时间为 2026-11-30 20:17:25，NAS `REGISTERED` 时间为 20:20:31（北京时间）。

本次核对覆盖 r218 全量 CSV 的 17 项、NAS 17 个最终 checkpoint sidecar、四个批次的完成回执，以及全部 51 个正式 JSON 的成功计数、rollout 数、任务、训练 seed、预训练标志、评测 seed、env 数、annotation source 和 success criterion。P1/P2 直接读取 base 原件，其余 45 个 JSON 读取 r218/NAS。主表均值、样本标准差、逐任务差值和深度差均从整数计数重新计算。

- r218 全量登记表为 `/data/hy/robust-rearrangement/logs/iclr2027-rebuttal-handoff/eval_all17_formal36_20261130.csv`。
- r218 队列为同目录的 `queue.json`，17/17 均为 terminal。批次 C/D 均有 `COMPLETE` 和 `REGISTERED`。
- 最终权重路径为 `/mnt/nas/datasets_tmp/rr_main_supplement_0906_scripted_100per_task_v1/training/checkpoints/iclr2027_rebuttal/<正式 run ID>/<正式 run ID>/actor_chkpt_last.pt`。P3 使用含 `-retry2` 的正式 run ID。
- 原表数字来源为 [主实验登记 CSV](data/main_experiment_registered_20260925.csv) 和 [RGB Extension 逐 seed 登记](rgb_extension_rgb_rgbd_comparison_0925.md)。本版相对变化均以这两份既有表格为参照。

## 2026-11-30 追加：统一重训前的数据与配置审计

本节区分“完成评测”和“完成变量控制”。前文保留全部已登记数值；跨数据版本的差值暂作为描述性结果，统一数据和训练设置后再形成论文结论。本次未启动训练，也未修改队列。

### 当前十行主表的训练来源

A = 9 月 6 日原主实验数据，300 episodes / 125,307 frames，每任务 100 条；B = 11 月 10–11 日新采集并于 11 月 11 日处理的全帧坐标轴数据，300 episodes / 135,040 frames，每任务 100 条；C = 历史 GP 数据，checkpoint config 记录 117,267 frames。A/B 的动作、状态与 episode 索引不同，B 比 A 多 9,733 帧（约 7.77%），并非仅更换 overlay。

| 主表 setting | 当前 checkpoint / seeds | 数据来源 | 预训练 | 执行方式 |
|---|---|---|---|---|
| RGB · No Condition | P3/P4/P9；2026090701/02/03 | A；none | true | 单卡，256 × 累计 2 |
| RGB-D · No Condition | 旧 2026090701/0702/1701 | A；none；D058 | true | 双卡，每卡 256 |
| RGB · GP | P10/P11；2026090701/02 | A；guidance-point | true | 单卡，256 × 累计 2 |
| RGB-D · GP | 旧 2026092201、709028286、588194535 | 2026092201 用 A/D055；后两者用 C/D092 | true | 双卡，每卡 256 |
| RGB · Colored GP | P1/P2；2026091801/02 | A；guidance-point-colored | true | 单卡，256 × 累计 2 |
| RGB-D · Colored GP | 旧 2026092201/0701/0702 | A；guidance-point-colored；D054 | true | 双卡，每卡 256 |
| RGB · 6D grasp | P12/P13；2026090701/02 | B；grasp-axes-all | true | 单卡，256 × 累计 2 |
| RGB-D · 6D grasp | P5/P6/P16；2026090701/02/03 | B；grasp-axes-all | true | P5 双卡；P6/P16 单卡累计 |
| RGB · Colored grasp | P14/P15；2026090701/02 | B；grasp-axes-all-colored | true | 单卡，256 × 累计 2 |
| RGB-D · Colored grasp | P7/P8/P17；2026090701/02/03 | B；grasp-axes-all-colored | true | 单卡，256 × 累计 2 |

**针对“现在 RGB-D 三组是否与新训练同数据”的直接回答：** 如果“新训练”指 RGB 无条件、GP、Colored GP，旧 RGB-D 无条件和 Colored GP 与其对应 RGB 行使用同一 A 数据家族，旧 RGB-D GP 只有一个 checkpoint 属于 A，另两个属于 C。如果“新训练”指所有新旋转模型，则三组都未统一到旋转组的 B 数据。

### 同源性核对依据

- A 的 none、GP、Colored GP 三个 LMDB，内置 `pickle_files` 的有序清单 SHA256 完全一致：`cd1667278e243319c03ac9e56f4638e6dfa17df7b5064d7a3b16d71ecdaaa950`；300 条 episode 索引摘要也一致：`e44a8bd31b48aad0cf4237a1b8044a245129af95e04d374cecf22f86696e008f`。
- 对 A 的三个 LMDB 全部 300 episodes 逐条解包后，12 个低维数组分别进行哈希比较，全部一致，包括 `action/pos`、`action/delta`、`robot_state`、`skill`、`parts_poses`、`obs_valid` 与时间索引。`action/pos` 摘要为 `a864e7792b29f060c91d2b713ccb4c970089a5941fe5aa90733c00ae649598c4`。这说明 A 内三种条件共享动作和状态监督。
- B 两个 LMDB 的有序 `pickle_files` 摘要均为 `6755739e67bb914d16c2327ad27cbd617919b118bd1d572861e230c9d94d37a9`，共享 episode manifest `dca3c2b06f8e4cd8a310586524f88fa84d39b16ac70b48e270cb0ad6b276036b`。B 的 `action/pos` 摘要为 `817ad30eac90acad96e17d69c4f8e0eadbef8cf9d9356ec1302b6fd5999bbe21`，与 A 不同。
- A 的原始轨迹属于 `joint0821_scripted_prod_20260902_v4`；B 的 `episodes.json` 指向 `rr-rebuttal-fb-grasp-axes-20261110/collection/raw/.../axes-000/success/`。B 的 provenance 明确选择每任务原始采集顺序中隔一个取一个的成功轨迹；它不是 A 的重渲染版本。
- A 三库的深度统计摘要一致；B 两库的深度统计摘要一致，但 A/B 之间不同。因此混用数据还会改变训练时的深度统计分布，统一时必须固定归一化规则和统计来源。
- 实际权重抽查也确认上述差异：旧 RGB-D No Condition seed 2026090701 和旧 Colored GP seed 2026090701 的 wrist depth mean/std 为 0.1094016793 / 0.0712753501；新 RGB-D 6D grasp P5 为 0.1148092319 / 0.0767955556。Front 分别为 0.9910837834 / 0.4771186963 与 0.9930248200 / 0.4780559678。三者均保存了 dataset-backed buffers，并非旧两组使用硬编码常数、新组才使用数据统计。此项为代表权重抽查，未逐一读取全部 9 个旧模型的 buffers。
- 以上证据包含元数据和低维数组核对，未重新计算全部 LMDB 图像数据的整库哈希；checkpoint 训练时实际使用的本地副本仍按其配置、交付记录和已有登记追溯。
- 全量低维数组哈希覆盖 A 的三库与 B 的无色轴库；B 的有色轴库本次完成元数据、原始轨迹有序清单和 manifest 比较，未完成其全部低维数组的独立重算。它的同源性依据为相同清单和交付 provenance。

### 配置审计：已经一致的设置

逐字段对照了全部 17 个新 checkpoint 的 `training_config` 和主表引用的 9 个旧 RGB-D checkpoint 归档配置。在所读取的配置中，没有再发现类似旧 RGB `pretrained=false` 的额外架构或主要优化超参数分叉：

| 项目 | 核对结果／统一基线 |
|---|---|
| Encoder | ResNet-18；`pretrained=true`、`freeze=false`、`use_groupnorm=true`；RGB 与 RGB-D 分别为 resnet18 / resnet18_rgbd |
| DiT | hidden_dim=512、6 layers、8 heads、dropout=0.1；同一 diffusion schedule、loss 与推理步数 |
| 时域／控制 | obs/pred/action horizon=1/32/8；pos control、rot_6d、diffik |
| 优化预算 | 有效 batch=512；3,000 epochs × 100 optimizer steps；最终 checkpoint 登记 300,000 steps |
| 学习率／正则 | actor_lr=encoder_lr=1e-4；cosine；warmup=10,000；weight_decay=1e-6；FP32；EMA=false |
| 数据通用配置 | test_split=0.05；augment_image=true；min_max；pad_after=true；无额外类别／环境采样权重 |
| 噪声和附加条件 | annotation position/orientation noise=0；不启用 skill one-hot；不启用 gripper_action_vector（缺省和显式 false 等价） |
| 训练监督编码 | A/B 元数据均为 binary_open_negative、阈值 0.05 m；不是一批连续宽度、一批二值宽度 |

`demo_source` 顶层写作 teleop，而实际 `data.demo_source`、LMDB 元数据和采集来源为 rollout/scripted；该命名在已核对配置中共同存在，不代表不同组用了 teleop 与 scripted 两种示范。数据路径应以 `data_paths_override` / `data_path` 和 LMDB attrs 为准，不能只看 `suffix`。

### 仍需控制／解释的变量

1. **示范版本：已确认的主要混杂因素。** A/B 同时改变轨迹、动作标签分布、时长和深度统计；C 又使旧 RGB-D GP 行内部混合版本。当前 grasp−GP 的差值不能单独归因于旋转信息。
2. **Seed 与重复数不配对。** 当前有 2/3 个 checkpoint 混用，RGB Colored GP 用 1801/02，旧 RGB-D 三组又采用不同 seed。统一时建议每个 setting 都采用 2026090701/02/03，按 seed 配对比较；它们是 3 次独立训练，不是同次训练取 3 个 epoch。
3. **执行方式与采样流。** 历史三组为双卡，P5 也为双卡，其余新训练为单卡累计；global batch 和 optimizer steps 相同，但 rank 分片、样本顺序、随机增强及 dropout 流并不逐步相同。严格统一执行方式时，应采用同一提交、同一单卡累计配置；保留 P5 时需明确这项差异。
4. **划分必须按实际代码核对。** 新单卡使用提交 `3d3363682c19eab762727f6a4fd972f083b32ae9`。该补丁将 `ddp_shard_enabled` 从依赖 world_size 改为直接遵循配置，单卡也执行 episode split；累计 loss 除以 2，scheduler 按 optimizer step 推进。这里未发现单卡变成按帧划分或有效 batch 减半的问题。A/B 的 episode 次序不同，即使 seed 相同也不意味着选中了相同轨迹；新数据各渲染版本必须保持有序 episode IDs 一致，并保存每个 seed 的 train/val 清单。
5. **旧历史运行并非完全相同的进程经历。** 两个 C/GP 配置的 persistent_workers=false，其余主表配置为 true；旧 GP seed 588194535 的配置 start_epoch=2270，体现续训经历，不是最终只训练了 730 epochs。它们属于执行和随机流差异，不能仅看最终 epoch 宣称逐步一致。
6. **颜色语义与数据增强存在交互。** 实际训练代码对已画有标记的 RGB 图像执行 `ColorJitter(0.3,0.3,0.3,0.3)` 和 GaussianBlur；RGB-D 只对 RGB 通道做这一步。Hue jitter 会改变 colored cue 的颜色，blur 会改变点／轴的清晰度。这是共同增强配置下的接口交互，尚不能证明它解释了现有成功率差异。主表统一重训应先固定同一增强规则；若改成增强背景后再叠标记，涉及所有带标记 setting，应作为统一改版，不能仅修改新补的三组。
7. **训练与评测渲染仍要成对固定。** none、GP、Colored GP、全帧轴分别属于不同接口设计；新增 LMDB 必须核对目标点定义、出现阶段、相机、点大小、颜色语义、越界规则，以及与线上 evaluator 的一致性。B 的轴覆盖所有 skill phases，而颜色点的出现范围并非所有帧，不能仅凭 annotation mode 名称认定“只多了一项旋转”。
8. **统一评测与 checkpoint 选择。** 新表使用 last / 300k、36 rollout/task、sim seed 0、12 envs；旧表登记中仍有历史评测口径。统一实验应固定同一 evaluator 提交、相机和正米制深度契约、成功判据及 rollout budget，并使用每次训练的 last，而不按测试成功率选择 checkpoint。

### 统一重训的具体含义

**建议沿用 B 的固定 300 条原始轨迹，从同一份无标记图像重新生成 none、GP、Colored GP 三个 LMDB**，与当前两个轴数据版本共享原始轨迹、顺序、动作、深度和 episode manifest。不要从已经画轴的图像中“擦除标记”生成 no condition，也不要重新采集另一批 300 条来替代。共用相同动作／状态／深度统计并输出转换审计；每个 seed 固定相同 train/val episode IDs。

| 目标范围 | 需新训练的 checkpoint 数 | 含义 |
|---|---:|---|
| 仅补 RGB-D No Condition / GP / Colored GP | 9 | 各 3 个 seed；必须切换到 B 的对应渲染，才能与当前 RGB-D 轴组同数据 |
| 将主表所有 none / GP / Colored GP 都切换到 B | 18 | 上述 RGB-D 9 个 + RGB 三组各 3 个；当前新 RGB 点条件仍属 A，不能直接复用 |
| 十个 setting 全部各 3 个相同 seed | 20 | 上述 18 个 + RGB 6D grasp 和 RGB Colored grasp 各补 seed 2026090703；其余现有轴模型可按相同 recipe 保留 |
| 连单／双卡执行方式也严格统一为单卡累计 | 21 | 上述 20 个 + 将 P5 的 RGB-D 6D grasp seed 2026090701 按单卡累计重训 |

这几个数量对应不同统一范围，并不意味着本次已扩展训练任务或启动任何 checkpoint。若决定保留 A，则应反过来把新轴渲染到 A 的同一批轨迹并重新训练全部旋转组；不能只把 A 的三组 RGB-D 原样重跑后称整张表已统一。

训练启动前的必要验收是：同一 seed 的五种渲染共享 ordered episode IDs、train/val IDs、action/robot_state/depth；差分配置只剩 observation_type、对应 encoder 输入通道、annotation flags/mode 和与其绑定的数据路径。硬件、代码提交、环境版本、权重初始化来源、augmentation、normalizer、训练预算与 evaluator 均需写入登记。

### 审计来源

- 旧模型身份与配置：`logs/modelscope-checkpoint-upload-20261029/staging_small/model_index.csv`、`dataset_references.json`、`action_experts/furniturebench/rgbd/{no_condition,gp,tagpoint}/seed_*/config.yaml`。D092 的两次旧 GP 分别为 autumn-dust-13 / icy-vortex-9。
- 新模型：本报告批次 A/B/C/D 的正式 `one_leg.json` 中保存的 `training_config`，覆盖 P1–P17；P1/P2 从 base 原件读取，其余从 r218/NAS 读取。
- 数据：r218 上 A 的三个 LMDB 与 B 的两个 LMDB 的 `__meta__`、`__episode_index__`、逐 episode 低维数组；B 的 `episodes.json`、`provenance.json`、`PUBLISHED.json`。
- 执行实现：r218 `3d33636` 的 `src/train/bc_ddp.py`、`src/common/vision.py`；与启动脚本中的提交约束对照。win-control 的本地代码副本仍存在旧 world_size 门控，后续启动不应直接照搬该过期副本。
