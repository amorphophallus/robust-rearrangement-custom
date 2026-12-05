# Clean skill-level analysis：结果登记与可追溯表

> 原始 rollout 结果冻结日期：2026-09-24；最终 stage protocol 修订日期：2026-09-25  
> 对应方案：[clean_skill_level_analysis_plan_20260923.md](clean_skill_level_analysis_plan_20260923.md)  
> 本文件是展示层；所有统计值的权威冻结来源为下方指定 SHA-256 的 `report.json`，而不是手工录入的数值。

## 1. 结果口径

- 6 个保留 condition：RGB、RGB-D、RGB-D+GP、RGB-D+colored GP (TAGPoint)、RGB-D+grasp、RGB-D+colored grasp；不含已丢弃的 `rgbd_skill`、`rgbd_gp_skill`。
- 每个 `condition × task/stage` 是 48 个 frozen intermediate state、3 个 training checkpoint、每 checkpoint 1 个固定 rollout seed 的聚合，即 `144` 次 rollout。均值和 `±` 为三个 checkpoint 的 sample SD，**不是** rollout stochasticity 的 CI。
- 普通 stage 的 success 为 scripted FSM forward transition。任务最后一个 stage 若完成最终 assembly pair 的同一步触发 `environment_done`、因而没有下一次 annotator 调用来发布 `done`，则 evaluator 将该步记为 `final_stage_environment_done`；wrong-stage transition 仍优先判失败，reward 本身不参与判定。该修订只改变测试逻辑，不改变仿真环境或 scripted annotator 的成功信号发布逻辑。lamp bulb screw 使用固定位置阈值 `[0.010, 0.005, 0.010]`。所有 state 在 rollout 前通过 formal pinned-gripper restore gate。
- 单元格格式严格遵循 plan：`SR ± checkpoint-SD (completed/attempted) / E_GT(cm) ± checkpoint-SD / TE.position(cm) ± checkpoint-SD`。clean 条件下逐条记录验证 `E_GT = TE.position`；两项均保留以和未来 noisy schema 对齐。

## 2. 结果表

### 2.1 one_leg

每一个单元格的机器可读来源为 `report.json#/cells/<condition>/one_leg/<stage>`；字段为 `success_rate`、`success_counts`、`e_gt_cm`、`te_position_cm` 和 `per_checkpoint`。

| Condition | n_train | top-leg-pick | top-leg-push | leg-top-pick | leg-top-place | leg-top-screw |
|---|---:|---:|---:|---:|---:|---:|
| RGB | 3 | 100.0±0.0% (144/144) / 2.11±0.04 / 2.11±0.04 | 98.6±1.2% (142/144) / 3.09±0.22 / 3.09±0.22 | 100.0±0.0% (144/144) / 1.39±0.01 / 1.39±0.01 | 69.4±1.2% (100/144) / 4.42±0.72 / 4.42±0.72 | 97.2±3.2% (140/144) / 2.15±0.04 / 2.15±0.04 |
| RGB-D | 3 | 100.0±0.0% (144/144) / 2.07±0.09 / 2.07±0.09 | 97.9±2.1% (141/144) / 3.21±0.13 / 3.21±0.13 | 100.0±0.0% (144/144) / 1.39±0.04 / 1.39±0.04 | 73.6±6.4% (106/144) / 4.06±1.31 / 4.06±1.31 | 99.3±1.2% (143/144) / 2.17±0.04 / 2.17±0.04 |
| RGB-D+GP | 3 | 100.0±0.0% (144/144) / 1.93±0.02 / 1.93±0.02 | 99.3±1.2% (143/144) / 2.94±0.03 / 2.94±0.03 | 100.0±0.0% (144/144) / 1.38±0.03 / 1.38±0.03 | 66.7±2.1% (96/144) / 4.40±0.14 / 4.40±0.14 | 98.6±1.2% (142/144) / 2.16±0.01 / 2.16±0.01 |
| RGB-D+colored GP (TAGPoint) | 3 | 100.0±0.0% (144/144) / 2.09±0.13 / 2.09±0.13 | 99.3±1.2% (143/144) / 3.08±0.31 / 3.08±0.31 | 100.0±0.0% (144/144) / 1.38±0.02 / 1.38±0.02 | 68.8±2.1% (99/144) / 5.09±0.37 / 5.09±0.37 | 97.9±0.0% (141/144) / 2.12±0.07 / 2.12±0.07 |
| RGB-D+grasp | 3 | 100.0±0.0% (144/144) / 2.00±0.04 / 2.00±0.04 | 99.3±1.2% (143/144) / 2.99±0.16 / 2.99±0.16 | 100.0±0.0% (144/144) / 1.39±0.03 / 1.39±0.03 | 72.2±3.2% (104/144) / 4.52±0.27 / 4.52±0.27 | 97.9±0.0% (141/144) / 2.19±0.08 / 2.19±0.08 |
| RGB-D+colored grasp | 3 | 100.0±0.0% (144/144) / 2.00±0.10 / 2.00±0.10 | 98.6±1.2% (142/144) / 3.00±0.11 / 3.00±0.11 | 100.0±0.0% (144/144) / 1.36±0.01 / 1.36±0.01 | 66.0±5.2% (95/144) / 4.52±1.01 / 4.52±1.01 | 97.2±3.2% (140/144) / 2.13±0.10 / 2.13±0.10 |

### 2.2 round_table

每一个单元格的机器可读来源为 `report.json#/cells/<condition>/round_table/<stage>`；字段为 `success_rate`、`success_counts`、`e_gt_cm`、`te_position_cm` 和 `per_checkpoint`。

| Condition | n_train | top-leg-push | leg-top-pick | leg-top-place | leg-top-screw | base-leg-pick | base-leg-place | base-leg-screw |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RGB | 3 | 100.0±0.0% (144/144) / 5.89±0.02 / 5.89±0.02 | 93.8±2.1% (135/144) / 2.28±0.46 / 2.28±0.46 | 87.5±2.1% (126/144) / 1.00±0.25 / 1.00±0.25 | 98.6±1.2% (142/144) / 1.97±0.03 / 1.97±0.03 | 84.0±4.3% (121/144) / 2.61±0.44 / 2.61±0.44 | 84.7±4.8% (122/144) / 3.86±0.54 / 3.86±0.54 | 80.6±4.3% (116/144) / 4.05±0.07 / 4.05±0.07 |
| RGB-D | 3 | 100.0±0.0% (144/144) / 5.92±0.04 / 5.92±0.04 | 98.6±1.2% (142/144) / 1.95±0.31 / 1.95±0.31 | 88.2±2.4% (127/144) / 1.04±0.05 / 1.04±0.05 | 100.0±0.0% (144/144) / 1.90±0.06 / 1.90±0.06 | 88.9±1.2% (128/144) / 2.10±0.34 / 2.10±0.34 | 79.2±4.2% (114/144) / 3.43±0.33 / 3.43±0.33 | 82.6±4.3% (119/144) / 4.14±0.20 / 4.14±0.20 |
| RGB-D+GP | 3 | 100.0±0.0% (144/144) / 5.95±0.03 / 5.95±0.03 | 99.3±1.2% (143/144) / 1.85±0.07 / 1.85±0.07 | 88.9±3.2% (128/144) / 1.00±0.24 / 1.00±0.24 | 100.0±0.0% (144/144) / 1.73±0.06 / 1.73±0.06 | 78.5±5.2% (113/144) / 1.67±0.08 / 1.67±0.08 | 81.2±3.6% (117/144) / 3.40±0.08 / 3.40±0.08 | 77.1±4.2% (111/144) / 4.04±0.08 / 4.04±0.08 |
| RGB-D+colored GP (TAGPoint) | 3 | 100.0±0.0% (144/144) / 5.92±0.03 / 5.92±0.03 | 96.5±2.4% (139/144) / 1.96±0.15 / 1.96±0.15 | 88.2±3.2% (127/144) / 1.07±0.18 / 1.07±0.18 | 98.6±1.2% (142/144) / 1.88±0.12 / 1.88±0.12 | 83.3±5.5% (120/144) / 2.44±0.76 / 2.44±0.76 | 79.9±2.4% (115/144) / 3.45±0.07 / 3.45±0.07 | 84.7±4.3% (122/144) / 4.01±0.05 / 4.01±0.05 |
| RGB-D+grasp | 3 | 100.0±0.0% (144/144) / 5.92±0.04 / 5.92±0.04 | 97.2±1.2% (140/144) / 1.96±0.17 / 1.96±0.17 | 87.5±2.1% (126/144) / 0.93±0.16 / 0.93±0.16 | 99.3±1.2% (143/144) / 1.89±0.04 / 1.89±0.04 | 84.0±1.2% (121/144) / 2.32±0.78 / 2.32±0.78 | 76.4±1.2% (110/144) / 3.35±0.17 / 3.35±0.17 | 85.4±3.6% (123/144) / 4.15±0.16 / 4.15±0.16 |
| RGB-D+colored grasp | 3 | 100.0±0.0% (144/144) / 5.93±0.03 / 5.93±0.03 | 98.6±1.2% (142/144) / 1.84±0.07 / 1.84±0.07 | 89.6±3.6% (129/144) / 1.15±0.13 / 1.15±0.13 | 99.3±1.2% (143/144) / 1.85±0.11 / 1.85±0.11 | 86.1±1.2% (124/144) / 2.60±0.89 / 2.60±0.89 | 79.9±1.2% (115/144) / 3.34±0.06 / 3.34±0.06 | 85.4±5.5% (123/144) / 4.09±0.10 / 4.09±0.10 |

### 2.3 lamp

每一个单元格的机器可读来源为 `report.json#/cells/<condition>/lamp/<stage>`；字段为 `success_rate`、`success_counts`、`e_gt_cm`、`te_position_cm` 和 `per_checkpoint`。

| Condition | n_train | base-bulb-push | bulb-base-pick | bulb-base-place | bulb-base-screw | hood-base-pick | hood-base-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| RGB | 3 | 97.9±0.0% (141/144) / 7.03±0.02 / 7.03±0.02 | 94.4±3.2% (136/144) / 3.00±1.42 / 3.00±1.42 | 59.0±5.2% (85/144) / 3.88±0.53 / 3.88±0.53 | 98.6±2.4% (142/144) / 6.39±0.61 / 6.39±0.61 | 87.5±7.2% (126/144) / 3.62±0.52 / 3.62±0.52 | 100.0±0.0% (144/144) / 2.46±0.02 / 2.46±0.02 |
| RGB-D | 3 | 100.0±0.0% (144/144) / 6.76±0.06 / 6.76±0.06 | 95.8±2.1% (138/144) / 2.64±0.09 / 2.64±0.09 | 72.9±6.2% (105/144) / 2.28±0.15 / 2.28±0.15 | 97.9±3.6% (141/144) / 7.18±0.60 / 7.18±0.60 | 88.9±5.2% (128/144) / 3.33±0.22 / 3.33±0.22 | 100.0±0.0% (144/144) / 2.32±0.06 / 2.32±0.06 |
| RGB-D+GP | 3 | 100.0±0.0% (144/144) / 6.84±0.02 / 6.84±0.02 | 100.0±0.0% (144/144) / 1.99±0.04 / 1.99±0.04 | 91.0±1.2% (131/144) / 1.33±0.11 / 1.33±0.11 | 98.6±1.2% (142/144) / 6.76±0.63 / 6.76±0.63 | 85.4±3.6% (123/144) / 3.46±0.19 / 3.46±0.19 | 100.0±0.0% (144/144) / 2.33±0.06 / 2.33±0.06 |
| RGB-D+colored GP (TAGPoint) | 3 | 100.0±0.0% (144/144) / 6.76±0.09 / 6.76±0.09 | 100.0±0.0% (144/144) / 2.06±0.08 / 2.06±0.08 | 75.7±10.7% (109/144) / 2.14±0.55 / 2.14±0.55 | 97.9±2.1% (141/144) / 6.28±0.95 / 6.28±0.95 | 89.6±2.1% (129/144) / 3.33±0.05 / 3.33±0.05 | 100.0±0.0% (144/144) / 2.34±0.07 / 2.34±0.07 |
| RGB-D+grasp | 3 | 100.0±0.0% (144/144) / 6.79±0.10 / 6.79±0.10 | 97.9±2.1% (141/144) / 2.37±0.37 / 2.37±0.37 | 78.5±10.5% (113/144) / 2.27±0.74 / 2.27±0.74 | 95.8±2.1% (138/144) / 7.09±0.53 / 7.09±0.53 | 87.5±3.6% (126/144) / 3.54±0.07 / 3.54±0.07 | 100.0±0.0% (144/144) / 2.39±0.03 / 2.39±0.03 |
| RGB-D+colored grasp | 3 | 100.0±0.0% (144/144) / 6.73±0.09 / 6.73±0.09 | 100.0±0.0% (144/144) / 2.07±0.25 / 2.07±0.25 | 79.2±11.6% (114/144) / 1.77±0.20 / 1.77±0.20 | 100.0±0.0% (144/144) / 6.74±1.69 / 6.74±1.69 | 88.2±3.2% (127/144) / 3.60±0.45 / 3.60±0.45 | 100.0±0.0% (144/144) / 2.40±0.11 / 2.40±0.11 |

## 3. State-bank 与恢复审计

该表是所有结果表中 stage 列的 state 来源。`full manifest SHA-256` 是 48-state 合并 manifest 的散列；每一 state 在正式 cell 中还由 `per_checkpoint[*].state_sha256` 列出。`formal restore` 来自最终报告的 `state_bank_audit`，不是早期的静态 audit。

| Task/stage | n | formal restore | strata | full manifest SHA-256 | 报告 JSON pointer |
|---|---:|---:|---|---|---|
| one_leg/top-leg-pick | 48 | 48/48 | early=32, middle=8, late=8 | `1d8647b6a0cc350839008d2c2630295999660bc7865117b4cc8c7c2a33d370a8` | `/state_bank_audit/one_leg/top-leg-pick` |
| one_leg/top-leg-push | 48 | 48/48 | early=32, middle=8, late=8 | `f2e825806301cef64ab707d85ecff635d870ea2e1658bb7c45192103f62e69af` | `/state_bank_audit/one_leg/top-leg-push` |
| one_leg/leg-top-pick | 48 | 48/48 | early=32, middle=8, late=8 | `ed8294ffc860ad7cc874921ef592439236d02acf2dd796794283e17633c364d0` | `/state_bank_audit/one_leg/leg-top-pick` |
| one_leg/leg-top-place | 48 | 48/48 | early=32, middle=8, late=8 | `81478f01006c2821880fd204bec91afcf0e71a1132aed653d40f323b84dd3843` | `/state_bank_audit/one_leg/leg-top-place` |
| one_leg/leg-top-screw | 48 | 48/48 | early=32, middle=8, late=8 | `e0af92def93ee6d6f9ba3a1d927c4eb4f2e588523acf1ad301f60f2e0f0d8d56` | `/state_bank_audit/one_leg/leg-top-screw` |
| round_table/top-leg-push | 48 | 48/48 | early=32, middle=8, late=8 | `386f2c7702ca5ace2218c1bba0a97d8a374e0d8006337baae75face421e46806` | `/state_bank_audit/round_table/top-leg-push` |
| round_table/leg-top-pick | 48 | 48/48 | early=32, middle=8, late=8 | `4c2530ae595a22f10ec17135b4ae850f4366434a8491364669695247b108ca4a` | `/state_bank_audit/round_table/leg-top-pick` |
| round_table/leg-top-place | 48 | 48/48 | early=32, middle=8, late=8 | `d170fbb0df19f2083d3fb1aa6919e0e7d710686fea97bbc4223272a69f7df5cd` | `/state_bank_audit/round_table/leg-top-place` |
| round_table/leg-top-screw | 48 | 48/48 | early=32, middle=8, late=8 | `a232aee93d5214333b45f2f51d7313f4f1987b988e18c609ce6bb3b7ebf23809` | `/state_bank_audit/round_table/leg-top-screw` |
| round_table/base-leg-pick | 48 | 48/48 | early=32, middle=8, late=8 | `b447d379b68c9dfaffc3981c3e53ca5336363db4f1fbafcb73d1cf7ec7588d02` | `/state_bank_audit/round_table/base-leg-pick` |
| round_table/base-leg-place | 48 | 48/48 | early=32, middle=8, late=8 | `bc48f43b48593e71d763fc871343f016cfb8a67bf64f5ec725a639f7653f2187` | `/state_bank_audit/round_table/base-leg-place` |
| round_table/base-leg-screw | 48 | 48/48 | early=32, middle=8, late=8 | `650ae8f482d5f6e7ddeffa9e20ee91439d402d634a7da301e27345aa6a9b4088` | `/state_bank_audit/round_table/base-leg-screw` |
| lamp/base-bulb-push | 48 | 48/48 | early=32, middle=8, late=8 | `c6b780df8b53f28a99b9abfe860c201cba98a84624c78f4faf76348baf3bc1b6` | `/state_bank_audit/lamp/base-bulb-push` |
| lamp/bulb-base-pick | 48 | 48/48 | early=32, middle=8, late=8 | `4617ae49ac9ad8814b76e4d1d95087e1491c6b7063bf3bee911c258e7e8f7e03` | `/state_bank_audit/lamp/bulb-base-pick` |
| lamp/bulb-base-place | 48 | 48/48 | early=32, middle=8, late=8 | `1ab66f8cb4c687b2aa925b5ce59dac0c24f0f3189cc6a8d51dc6e6f70b2b23ce` | `/state_bank_audit/lamp/bulb-base-place` |
| lamp/bulb-base-screw | 48 | 48/48 | early=32, middle=8, late=8 | `74b47a192cd023db399a49809b7183dfed58ef525f09898b28566e673afef1b8` | `/state_bank_audit/lamp/bulb-base-screw` |
| lamp/hood-base-pick | 48 | 48/48 | pooled=48 | `3d91a184b748fc38126c2267da10821821d441a26a83c314996b7c0ca2cf7973` | `/state_bank_audit/lamp/hood-base-pick` |
| lamp/hood-base-place | 48 | 48/48 | pooled=48 | `37b24c61afc204e53941976366e06d253c751ef230ee62fe0f3e18b77ed116be` | `/state_bank_audit/lamp/hood-base-place` |

## 4. 可追溯性账本

下表锁定所有上表的源文件。重新读取时，必须先重新计算 SHA-256；若不一致，不应把本文件中的数字与当前文件混用。

| 作用 | 冻结来源 | SHA-256 / 固定标识 |
|---|---|---|
| 108 个汇总单元格的权威来源 | [`corrected report.json`](../logs/clean-skill-level-results-n48-m1-final-stage-protocol-v2-20260925/report.json) | `e5d7e78262aff861a39d14187e6c393004a6198375adc8ffb21a6abb75cda6c2` |
| 最终 stage 逐记录修订审计 | [`correction_audit.json`](../logs/clean-skill-level-results-n48-m1-final-stage-protocol-v2-20260925/correction_audit.json) | `d47dc2aa50450403d7ffb76798da93de8ee1a1b852979ee8324e07cc1e325eaf` |
| 原始冻结报告（物理 rollout 来源，保留不覆盖） | [`original report.json`](../logs/clean-skill-level-results-n48-m1-20260924/report.json) | `76fafcd150189a5362b226377bba45d299b570fe80e392714bfd295b804d082f` |
| 原始 matrix 交付完整性验证（6 condition、18 stage） | [`delivery_verified.json`](../logs/clean-skill-level-results-n48-m1-20260924/delivery_verified.json) | `a75c9be076b2d932b497a968cc0d9a8c210e518af3e28357728e1d8caa5a84e7` |
| guidance 条件第一半 matrix（每 stage 24 state） | [`fast matrix_run.json`](../logs/clean-skill-level-results-fast24-m1-20260924/matrix_run.json)；[`matrix_status.json`](../logs/clean-skill-level-results-fast24-m1-20260924/matrix_status.json) | status: `361a88608b66d213b9864d5a491d11eb7198e8d0fdcc81d699c1f05d4763df50`; 216/216 complete |
| guidance 条件第二半 matrix（不重叠 24 state） | [`complement matrix_run.json`](../logs/clean-skill-level-results-complement24-m1-20260924/matrix_run.json)；[`matrix_status.json`](../logs/clean-skill-level-results-complement24-m1-20260924/matrix_status.json) | status: `8be8a5c4c458ea173ca6addb0f98c8f94113af20182a201233ba20f5062bd146`; 216/216 complete |
| checkpoint identity、condition 映射 | [`clean_skill_level_checkpoint_registry_20260923.json`](clean_skill_level_checkpoint_registry_20260923.json) | `fa03c75443b884f3731245ae312b1339f8acd1b947c1fd1a0eff7ee8b9cd5e59` |
| 完整 48-state bank | [`logs/clean-skill-level-state-banks-20260923/`](../logs/clean-skill-level-state-banks-20260923/) | 每 stage SHA-256 见 §3 |

两份 guidance matrix 的共同冻结运行身份：root Git commit `9dff9a4f8d9287345511a287a4ba88ff80954fda`；FurnitureBench commit `dc7f4355b80e8312441d69facbee79bf3315affe`，tracked diff SHA-256 `23c1ebefb977ac9ea451c71229f308def8526be9e704fa0508ed0260efe9df89`；rollout seed `923001`；annotation source `scripted`。RGB/RGB-D 则按最终报告的 `protocol.baseline_note`，只采用历史 `n=48,m=3` matrix 的 repeat index 0，未将另外两个 historical repeat 计入本表。

### 4.1 单元格到原始 rollout 的定位规则

以表中 `RGB-D+GP / lamp / bulb-base-place` 为例：

1. 从修订后的冻结报告读取 `/cells/rgbd_gp/lamp/bulb-base-place`；其 `success_counts`、`success_rate`、`e_gt_cm` 与 `te_position_cm` 即为该表格单元。
2. 读取同一节点的 `per_checkpoint`。每项列出训练 seed、48 个 `state_sha256`、完成数、终止原因和单 checkpoint 指标；这正是表格均值/SD 的三个输入。
3. 该 stage 的完整 state set 由 §3 的 SHA `1ab66f…b23ce` 锁定；前/后半各对应 `state_bank_audit` 内的 first/second half manifest SHA。每个 raw `records.jsonl` 行同时含 state SHA、checkpoint SHA、`annotation_source=scripted`、restore gate、FSM success 和 clean 指标。
4. 对 guidance condition，raw records 的目录约定为 `logs/clean-skill-level-results-{fast24,complement24}-m1-20260924/<condition>/<registry-resolved-checkpoint-id>/<task>/<stage>/records.jsonl`；实际 checkpoint id、绝对路径和 SHA 以 checkpoint registry 与 `matrix_run.json.checkpoint_sha256` 为准。对 RGB/RGB-D，raw records 的根由 report 中保留的历史 repeat-0 baseline 记录解析，且同样通过最终 report 的逐记录验证。

此规则对 108 个单元格逐一适用：将示例中的 condition、task、stage 替换为表头/行名即可。三个任务最终 stage 还必须沿 `correction_audit.json` 定位每个 raw `records.jsonl` 及其 SHA-256；只有原始 reason 为 `environment_done`、对应 final assembly pair 已完成、原记录未完成且没有 wrong-stage transition 的行才会被提升为成功。非最终 stage 的所有字段、最终 stage 的 E_GT/TE 以及所有原始 rollout 记录均保持不变。任何审计都应从修订后的冻结 `report.json` 开始，而不是用 Markdown 中已格式化、四舍五入到两位小数的值反推。

## 5. 最终 stage protocol 修订摘要

逐记录审计覆盖 18 个 final-stage condition/checkpoint cell（共 2,592 次 rollout）：2,425 条满足同一步 `environment_done`、final assembly pair 完成且无错误跳转的条件并改记为成功，其余 167 条仍为失败。修订后 `one_leg/leg-top-screw` 的 condition SR 为 97.2%--99.3%，`round_table/base-leg-screw` 为 77.1%--85.4%，`lamp/hood-base-place` 为 100.0%。这是对既有物理 rollout 的 label-only 修订，没有重新运行 policy；所有 E_GT、TE、state hash 与非最终 stage 数据保持原值。
