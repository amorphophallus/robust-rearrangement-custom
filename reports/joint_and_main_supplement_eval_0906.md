# Joint train 与主实验补充训练评估登记

更新时间：2026-09-14（Asia/Shanghai；main 三-seed 结果已迁出）

> **主实验结果入口：** main 三-seed 的最终数字已移至独立的 [main_3seed_experiment_review_0913.md](./main_3seed_experiment_review_0913.md)。本页仍出现的 0906/0913 main 数字仅是历史执行日志，不是当前结果表；C/C.1 的旧重复表已删除，禁止据此引用。

## 实验结果总览（结果表）

本页先给出按 0906 方案重跑的正式结果；审计、协议和历史执行记录统一放在附录。当前重跑覆盖主实验中受 depth 影响的 RGB-D conditions，使用 evaluator 根据 checkpoint training config 自动启用 `positive_meters` depth contract；旧的 signed-depth 结果不再作为 RGB-D 正式结论。

### 0. AutoMate 20-task hardest-curriculum 扩展（当前 paired rgbd_gp）

> **已 supersede：** 本节的早期 20-task 手工选择表保留为执行历史，距离字段不再作为权威数据。完整 99 train + 1 unseen 的统一评测、原文对照和后续全 condition 矩阵见 [automate_multitask_generalist_comparison_0914.md](./automate_multitask_generalist_comparison_0914.md)。其中当前 paired `rgbd_gp` 为 708/1188 = 59.6%（99 train），713/1200 = 59.4%（含 1 unseen）；新表直接由 task manifest 与 result JSON 生成。

#### 2× default randomness 全 condition 结果（完成）

该矩阵采用 `training_2x_hardest_curriculum`：训练 default 扰动的 2 倍、每个 asset 固定 curriculum 上界、SBC 关闭、scripted annotation；每 condition 为 100 task（99 train + unseen `00755`）× 12 rollout。全部 8 个 condition 已 100/100 完成，最终审计为 `all_checks_pass=true`。这是较 default ×1 更难的压力测试，不能与 default ×1 的数值混合。

| Condition | 99 train SR | Paper-20 SR | 100-task SR |
|---|---:|---:|---:|
| `paired_rgb` | 693/1188 (58.3%) | 121/240 (50.4%) | 695/1200 (57.9%) |
| `paired_rgbd` | 722/1188 (60.8%) | 128/240 (53.3%) | 726/1200 (60.5%) |
| `paired_rgbd_colored_gp` | 724/1188 (60.9%) | 132/240 (55.0%) | 729/1200 (60.8%) |
| `paired_rgbd_gp` | 708/1188 (59.6%) | 130/240 (54.2%) | 713/1200 (59.4%) |
| `paired_rgbd_gp_skill` | 698/1188 (58.8%) | 118/240 (49.2%) | 699/1200 (58.2%) |
| `paired_rgbd_grasp_part` | 705/1188 (59.3%) | 130/240 (54.2%) | 707/1200 (58.9%) |
| `paired_rgbd_grasp_part_colored` | 720/1188 (60.6%) | 126/240 (52.5%) | 725/1200 (60.4%) |
| `formal_rgbd_skill` | 719/1188 (60.5%) | 128/240 (53.3%) | 726/1200 (60.5%) |

权威结果为 [summary](../logs/automate-paper-hardest-eval-0914/all_conditions/results_table.md)、[100-task TSV](../logs/automate-paper-hardest-eval-0914/all_conditions/condition_task_success_rates.tsv) 和 [audit](../logs/automate-paper-hardest-eval-0914/all_conditions/audit.json)。

为避免原 5-task AutoMate 面板只覆盖较易任务，补充当前 paired rgbd_gp checkpoint 的 20-task 扩展。每个 task 为 12 rollout；reset 保持 checkpoint 训练时的 2× default noise，但关闭 SBC、固定每个 asset 的 curriculum 上界（training_2x_hardest_curriculum）。全部使用 annotation_source=scripted，20/20 task 的初始 task_success=0 与 inserted_height=0，且无 rollout error。因此此表是最难 curriculum 泛化诊断，不可与后文正式 5-task training_2x_sbc 表直接合并或比较。

| Task | 选择组 | Disassembly distance (m) | 成功 / 12 | SR | 95% Wilson CI |
|---|---|---:|---:|---:|---:|
| 00004 | legacy baseline | 0.018 | 6/12 | 50.0% | [25.4%, 74.6%] |
| 00007 | legacy baseline | 0.022 | 7/12 | 58.3% | [32.0%, 80.7%] |
| 00014 | legacy baseline | 0.011 | 12/12 | 100.0% | [75.8%, 100.0%] |
| 00015 | legacy baseline | 0.038 | 5/12 | 41.7% | [19.3%, 68.0%] |
| 00211 | legacy baseline | 0.021 | 10/12 | 83.3% | [55.2%, 95.3%] |
| 00296 | paper geometry | 0.009 | 10/12 | 83.3% | [55.2%, 95.3%] |
| 00320 | paper geometry | 0.020 | 8/12 | 66.7% | [39.1%, 86.2%] |
| 00340 | paper geometry | 0.026 | 4/12 | 33.3% | [13.8%, 60.9%] |
| 00681 | paper geometry | 0.031 | 6/12 | 50.0% | [25.4%, 74.6%] |
| 00731 | paper geometry | 0.011 | 11/12 | 91.7% | [64.6%, 98.5%] |
| 00768 | paper geometry | 0.032 | 1/12 | 8.3% | [1.5%, 35.4%] |
| 01036 | paper geometry | 0.012 | 12/12 | 100.0% | [75.8%, 100.0%] |
| 01041 | paper geometry | 0.044 | 12/12 | 100.0% | [75.8%, 100.0%] |
| 01129 | paper geometry | 0.011 | 12/12 | 100.0% | [75.8%, 100.0%] |
| 00016 | hard review | 0.017 | 7/12 | 58.3% | [32.0%, 80.7%] |
| 00141 | hard review | 0.028 | 2/12 | 16.7% | [4.7%, 44.8%] |
| 00318 | hard review | 0.041 | 1/12 | 8.3% | [1.5%, 35.4%] |
| 00537 | hard review | 0.060 | 8/12 | 66.7% | [39.1%, 86.2%] |
| 00614 | hard review | 0.045 | 2/12 | 16.7% | [4.7%, 44.8%] |
| 00648 | hard review | 0.070 | 0/12 | 0.0% | [0.0%, 24.2%] |
| **All 20** | — | — | **136/240** | **56.7%** | — |

选择来源在 rollout 前固定：legacy baseline 是原 5-task 面板，paper geometry 是 AutoMate 论文 Figure 5 的几何多样性样本，hard review 是历史 specialist final checkpoint 相比早期成功 epoch 曾回落的 task。分组汇总分别为 40/60=66.7%、76/108=70.4%、20/72=27.8%，表明扩展确实覆盖了低成功率端。机器可读结果和完整配置见 logs/automate-paper-hardest-eval-0914/extension20/（aggregate result SHA-256：5c3f3c7e...ba99aca）。

### A. Joint train 成功率总表（8 conditions × 13 tasks，36 rollouts / task）

每一行是一个 Joint condition；列按 FurnitureBench 3 个 task、ManiSkill 5 个 task、AutoMate 5 个 task 展开，单元格为 task-level SR。FurnitureBench 已统一为 36 rollout/task：RGB-D 按 checkpoint training config 使用 `positive_meters` depth contract，RGB 沿用其 depth-independent 的正式 36-rollout 基线；均为 scripted annotation、`n_envs=3`、seed=0、low randomness。ManiSkill/AutoMate 为历史 36-rollout 数值。

| Condition | FB one_leg | FB round_table | FB lamp | MS LiftPegUpright | MS PickCube | MS PullCube | MS PushCube | MS PlaceSphere | AM 00004 | AM 00007 | AM 00014 | AM 00015 | AM 00211 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rgbd_colored_gp` | 91.7% (33/36) | 47.2% (17/36) | 22.2% (8/36) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 91.7% | 94.4% | 100.0% | 88.9% | 100.0% |
| `rgbd_gp` | 91.7% (33/36) | 25.0% (9/36) | 22.2% (8/36) | 0.0% | 0.0% | 0.0% | 8.3% | 0.0% | 94.4% | 94.4% | 97.2% | 80.6% | 100.0% |
| `rgbd_gp_skill` | 86.1% (31/36) | 30.6% (11/36) | 41.7% (15/36) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 86.1% | 88.9% | 97.2% | 88.9% | 100.0% |
| `rgbd_skill` | 80.6% (29/36) | 50.0% (18/36) | 50.0% (18/36) | 0.0% | 0.0% | 0.0% | 2.8% | 0.0% | 86.1% | 94.4% | 97.2% | 91.7% | 97.2% |
| `rgbd` | 88.9% (32/36) | 63.9% (23/36) | 33.3% (12/36) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 94.4% | 91.7% | 97.2% | 91.7% | 97.2% |
| `rgbd_grasp_part` | 97.2% (35/36) | 5.6% (2/36) | 27.8% (10/36) | 0.0% | 0.0% | 0.0% | 5.6% | 0.0% | 88.9% | 91.7% | 97.2% | 88.9% | 94.4% |
| `rgbd_grasp_part_colored` | 94.4% (34/36) | 8.3% (3/36) | 19.4% (7/36) | 0.0% | 0.0% | 0.0% | 11.1% | 0.0% | 88.9% | 94.4% | 97.2% | 88.9% | 91.7% |
| `rgb` | 91.7% | 38.9% | 8.3% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 91.7% | 88.9% | 97.2% | 91.7% | 97.2% |

正式 JSON、最终 FB-only 表与审计位于 `logs/joint-eval-0906/fb36_depthfix/`；该闭集包含 24 个 condition-task cells，`all_checks_pass=true`。

### B. 先前 RGB-D depth-fix 重跑结果（历史记录；Joint 主表以 A 为准）

| Condition | one_leg | round_table | lamp |
|---|---:|---:|---:|
| `rgbd` · Joint formal (`1027229642`) | 88.9% (32/36) | 47.2% (17/36) | 25.0% (9/36) |
| `rgbd` · Joint paired (`2026090601`) | 86.1% (31/36) | 38.9% (14/36) | 19.4% (7/36) |
| `rgbd` · Main seed `2026090701` | 88.9% (32/36) | 38.9% (14/36) | 8.3% (3/36) |
| `rgbd` · Main seed `2026090702` | 97.2% (35/36) | 55.6% (20/36) | 8.3% (3/36) |

结果目录：`logs/rgbd-depthfix-0906/eval/<checkpoint>/<task>.json`；所有任务均要求 `eval_depth_contract=positive_meters`、`annotation_source=scripted`、`n_rollouts=36`。

主实验补充队列的最新权威重跑写入 `logs/rgbd-depthfix-0906/main_supplement_eval/`；截至 2026-09-13 06:29，seed `2026090701` 已完成六个 condition 的 FB 三任务（one_leg / round_table / lamp）：`rgbd_colored_gp` = 34/36、16/36、2/36；`rgbd_gp_skill` = 31/36、16/36、5/36；`rgbd_skill` = 29/36、11/36、6/36；plain `rgbd` = 30/36、15/36、3/36；`rgbd_grasp_part` = 33/36、1/36、1/36；`rgbd_grasp_part_colored` = 30/36、4/36、4/36。seed `2026090702` 的 `rgbd_colored_gp` 已闭合为 32/36、12/36、5/36，`rgbd_gp_skill` 已闭合为 29/36、15/36、3/36，`rgbd_skill` 已闭合为 32/36、15/36、1/36，plain `rgbd` 已闭合为 32/36、12/36、5/36。它们均通过 positive-meters、scripted、low/seed0 与 tracking gate；待 `rgbd_grasp_part_colored` seed2 与旧 main seed 闭合后再写入 C/C.1 的最终 mean ± sample std，且 grasp-part 只纳入两组训练。

8-condition one-leg smoke 已全部通过输入契约检查：7 个 RGB-D condition 的 `eval_depth_contract=positive_meters` 且 tracking 完整；RGB baseline 保持 `legacy_signed`，不属于本次 depth-fix 范围。smoke 明细在 `logs/rgbd-depthfix-0906/smoke/*/one_leg.json`。

当前证据已经表明 depth 修复有效：同一 plain `rgbd` policy 在旧 signed-depth 评测中曾出现大量 `0/36`，而 positive-meters 重跑得到 32–35/36 的 one_leg、14–20/36 的 round_table，以及 3–9/36 的 lamp。C 表中的 `rgbd` 三-seed 汇总暂不替换，须等旧 main seed 也完成同一 positive-meters 协议后再重算。

### C / C.1 主实验三 seed 结果已移至独立报告

为避免把 main experiment 与 Joint train 的 checkpoint、评估协议和结论混在一起，本页不再维护 C/C.1 的重复数值副本。2026-09-14 已完成两个 supplemental seed、7 conditions、3 tasks 的统一 aligned-wrist/reward-only 复测；唯一权威的 mean ± sample std 表、逐 seed 表、错误原因与修正、完整审计和结论见 [main_3seed_experiment_review_0913.md](./main_3seed_experiment_review_0913.md)。

旧 C/C.1 表使用了未对齐 wrist 与 FSM-gated supplemental 数值，并把已完成的第二个 grasp-part checkpoint 标成缺失，现已作废；不得继续从本 joint 报告引用其历史数字。机器可读的新结果在 `logs/main-supplement-reeval-0914/results/`，逐 cell before/after 在 `logs/main-supplement-reeval-0914/before_after_comparison.md`。

当前正式重跑由 tmux `rgbd-depthfix-0906` 串行执行，日志见 `logs/rgbd-depthfix-0906/matrix.log`，结果写入 `logs/rgbd-depthfix-0906/eval/<checkpoint>/<task>.json`；它在既有 GPU0 eval 队列释放互斥锁后自动接力。

本次补丁只改变 FurnitureBench 摄像机深度的输入契约；ManiSkill/AutoMate 已经输出正米制深度，历史 36-rollout 结果不因补丁失效。下表的 ManiSkill/AutoMate 是按本轮补充协议新执行的 12-rollout joint 验证，不替代历史 36-rollout 表。

### D. Joint 全量跨模拟器 12-rollout 重跑（complete）

本补跑只覆盖 depth contract 受影响的 7 个 formal RGB-D condition；RGB baseline 沿用表 A 的既有 36-rollout 结果，不重跑。此前脚本误纳入 RGB，已产生的 3 个 FB 12-rollout JSON 仅保留作运行审计，明确排除出表格和汇总。

| Condition | FB one_leg | FB round_table | FB lamp | MS LiftPegUpright | MS PickCube | MS PullCube | MS PushCube | MS PlaceSphere | AM 00004 | AM 00007 | AM 00014 | AM 00015 | AM 00211 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rgbd_colored_gp` | 91.7% (11/12) | 33.3% (4/12) | 25.0% (3/12) | 0.0% (0/12) | 0.0% (0/12) | 0.0% (0/12) | 0.0% (0/12) | 0.0% (0/12) | 91.7% (11/12) | 100.0% (12/12) | 100.0% (12/12) | 91.7% (11/12) | 100.0% (12/12) |
| `rgbd_gp` | 100.0% (12/12) | 41.7% (5/12) | 25.0% (3/12) | 0.0% (0/12) | 0.0% (0/12) | 0.0% (0/12) | 8.3% (1/12) | 0.0% (0/12) | 91.7% (11/12) | 100.0% (12/12) | 91.7% (11/12) | 83.3% (10/12) | 100.0% (12/12) |
| `rgbd_gp_skill` | 83.3% (10/12) | 66.7% (8/12) | 8.3% (1/12) | 0.0% (0/12) | 0.0% (0/12) | 0.0% (0/12) | 0.0% (0/12) | 0.0% (0/12) | 91.7% (11/12) | 100.0% (12/12) | 91.7% (11/12) | 100.0% (12/12) | 100.0% (12/12) |
| `rgbd_skill` | 100.0% (12/12) | 66.7% (8/12) | 41.7% (5/12) | 0.0% (0/12) | 0.0% (0/12) | 0.0% (0/12) | 0.0% (0/12) | 0.0% (0/12) | 91.7% (11/12) | 100.0% (12/12) | 91.7% (11/12) | 91.7% (11/12) | 100.0% (12/12) |
| `rgbd` | 83.3% (10/12) | 33.3% (4/12) | 25.0% (3/12) | 0.0% (0/12) | 0.0% (0/12) | 0.0% (0/12) | 0.0% (0/12) | 0.0% (0/12) | 91.7% (11/12) | 100.0% (12/12) | 91.7% (11/12) | 100.0% (12/12) | 91.7% (11/12) |
| `rgbd_grasp_part` | 91.7% (11/12) | 0.0% (0/12) | 8.3% (1/12) | 0.0% (0/12) | 0.0% (0/12) | 0.0% (0/12) | 8.3% (1/12) | 0.0% (0/12) | 91.7% (11/12) | 100.0% (12/12) | 91.7% (11/12) | 83.3% (10/12) | 91.7% (11/12) |
| `rgbd_grasp_part_colored` | 91.7% (11/12) | 0.0% (0/12) | 16.7% (2/12) | 0.0% (0/12) | 0.0% (0/12) | 0.0% (0/12) | 8.3% (1/12) | 0.0% (0/12) | 91.7% (11/12) | 100.0% (12/12) | 91.7% (11/12) | 91.7% (11/12) | 100.0% (12/12) |

截至 2026-09-13 16:16（Asia/Shanghai），FurnitureBench、ManiSkill 与 AutoMate 已闭合全部 91 个 RGB-D task summaries（每格 12 rollout，合计 1,092 rollout）。独立闭集审计 `logs/joint-eval-0906/full12/audit.json` 为 `all_checks_pass=true`、`cells_checked=91`、`errors=[]`；所有 RGB-D FB 条目要求 `eval_depth_contract=positive_meters`、全部 simulator 任务要求 `annotation_source=scripted`。结果保留在 `logs/joint-eval-0906/full12/`，不覆盖上面的 36-rollout 正式表。

## 附录：协议、训练矩阵与审计记录

### A.0 本轮运行与来源审计（2026-09-13）

main RGB-D depth-fix 正式重跑使用 GPU0、`n-envs=12`、36 rollouts/task，结果写入 `logs/rgbd-depthfix-0906/main_supplement_eval/`。旧 main 的 6 个 RGB-D checkpoint（seed `1363100997`、`4073560603`、`3903998646`、`962224487`、`1574954007`、`3651007064`）已从 `base` 通过 Tailscale IPv6 直连同步到 `checkpoints/main_depthfix_old_0906/`，并以 `COMPLETE`、`SHA256SUMS` 和逐文件 SHA-256 校验闭合。

旧 plain `rgbd` seed `1363100997` 的 one_leg、round_table、lamp 均按同一 36-rollout、positive-meters、scripted provenance、tracking 协议完成，三项为 `0/36`（合计 `0/108`）。其余旧 RGB-D checkpoint 的同协议结果位于 `logs/rgbd-depthfix-0906/old_main_eval/`，也均为 `0/36`；这些 0% 是完整协议下的有效模型输出，不能归因于 depth 符号错误。

代码修复位置：`src/eval/evaluate_model.py`、`src/gym/__init__.py`，以及 `furniture-bench/furniture_bench/envs/{furniture_rl_sim_env.py,furniture_sim_env.py}`。`depth_positive_meters` 默认关闭以保持历史兼容；RGB-D checkpoint 由 training config 自动开启。

### A.1 固定评估协议

| 项目 | 设定 |
|---|---|
| Joint checkpoint 范围 | formal 8、paired 7、batch-256 对照 2，共 17 个；batch-256 仅作对照，不计 formal 主结果 |
| Joint task 范围 | FurnitureBench：one_leg、round_table、lamp；ManiSkill：LiftPegUpright-v1、PickCube-v1、PullCube-v1、PushCube-v1、PlaceSphere-v1；AutoMate：00004、00007、00014、00015、00211（正式执行前以 smoke 和 task registry 再确认） |
| Joint rollout 数 | 每 checkpoint/task 36 次；总计 17 × 13 × 36 = 7,956 次 |
| 主实验范围 | 最终统计矩阵仍为 8 condition × 3 train seed，但新增训练只覆盖 7 个 condition：`rgbd_gp` 已有 3 个完整 train seed，直接复用其训练和既有 36-rollout/task 结果，不进入补训或重复 eval 队列；其余 7 condition 各新增 2 seed，共 14 个新 run、7 × 2 × 3 task × 36 = 1,512 次新增 eval；randomness=low |
| 指标 | task success rate、Wilson 95% CI、逐 skill/FSM stage 的到达数、完成数与条件成功率；主实验最终按三个 train seed 报成功率 mean ± sample std |
| 初始状态 | checkpoint 间使用 common random numbers：FB 当前 evaluator 固定 `simulator_seed=0`；ManiSkill 固定连续 seed `9061000..9061035`；AutoMate 正式 12-env × 3-batch 固定 process seed `9062000..9062002` 并逐条登记 `env_idx=0..11`，reset 合同为 `training_2x_sbc`。如果运行时证明某 simulator 不能严格复现 reset，则降级登记 independent reset，不能把 rollout Bernoulli 方差冒充 train-seed std |
| 产物 | 每格 JSON summary、命令/config、checkpoint bytes/SHA、环境/commit、开始结束时间、异常/重试；视频上限在 smoke 后登记，不默认保留 raw pickle/depth |

### A.2 主实验 train-seed 矩阵

| Condition | 既有 seed | 新 seed 1 | 新 seed 2 | 补训数 | 数据一致性状态 |
|---|---:|---:|---:|---:|---|
| `rgbd_gp` | `3146500576`, `709028286`, `588194535` | — | — | 0 | 复用三个既有训练及既有 36-rollout/task 结果；不重复训练或评估 |
| `rgbd_colored_gp` | `4073560603` | `2026090701` | `2026090702` | 2 | 新 seed 共享同一 zstd LMDB；与旧 seed 的 episode 等同性待审计 |
| `rgbd_gp_skill` | `3903998646` | `2026090701` | `2026090702` | 2 | 同上 |
| `rgbd_skill` | `962224487` | `2026090701` | `2026090702` | 2 | 同上 |
| `rgbd` | `1363100997` | `2026090701` | `2026090702` | 2 | 同上 |
| `rgb` | `2771688886` | `2026090701` | `2026090702` | 2 | 同上 |
| `rgbd_grasp_part` | `1574954007` | `2026090701` | `2026090702` | 2 | 同上 |
| `rgbd_grasp_part_colored` | `3651007064` | `2026090701` | `2026090702` | 2 | 同上 |
| **合计** | 10 个既有 run（其中 GP 3 个） | 7 | 7 | **14** | GP 不占补训资源 |

### A.3 主实验补充数据交付矩阵

五个 condition 各交付 **1 份单体 FurnitureBench LMDB**，不是分片数据；总计 5 份 LMDB。五份共享同一组 300 episodes（one_leg、round_table、lamp 各 100）与 125,307 frames，区别只在受控图像标注渲染。五份已于 2026-09-06 17:43 全部闭合，总计 **191,311,347,712 bytes（178.1726 GiB）**。ModelScope 只上传 `rgbd-skill` 基础 LMDB一次，其余四种通过已审计的稀疏 sidecar 和重建工具派生，避免重复上传五份完整图像。

| Condition | LMDB part 数 | Episodes / frames | `data.mdb` bytes | SHA-256 | 状态 |
|---|---:|---:|---:|---|---|
| `rgbd-skill` | 1 | 300 / 125,307 | 38,252,720,128 | `cd41a5e2...c4f1e7a` | complete；全部 gate PASS |
| `rgbd-gp-skill` | 1 | 300 / 125,307 | 38,258,548,736 | `122cbeb8...a406d6d` | complete；全部 gate PASS |
| `rgbd-colored-gp` | 1 | 300 / 125,307 | 38,258,593,792 | `8e82f330...51932275` | complete；全部 gate PASS |
| `rgbd-grasp-part` | 1 | 300 / 125,307 | 38,270,693,376 | `13758e1f...735ba7b2` | complete；17:16 校验后原子发布 |
| `rgbd-grasp-part-colored` | 1 | 300 / 125,307 | 38,270,791,680 | `ff5b9019...ef56596` | complete；全量 validation、loader smoke、provenance 与原子发布 PASS |
| **总计** | **5** | **同一组 300 episodes 的五种渲染** | **191,311,347,712 bytes（178.1726 GiB）** | 每份独立登记 | **5/5 complete** |

### A.4 Joint checkpoint eval ledger

| 类别 | Condition | Seed | Checkpoint SHA | FB 3×36 | ManiSkill 5×36 | AutoMate 5×36 | 状态 |
|---|---|---:|---|---|---|---|---|
| formal | `rgbd_colored_gp` | `1119589518` | `322fb02c...0eb2a` | complete：修复版 one-leg、round-table、lamp 均 `0/36`；合计 `0/108`，旧三任务结果均作废 | complete：LiftPegUpright、PickCube、PullCube、PushCube、PlaceSphere 均 `0/36`；合计 `0/180` | complete：`00004 33/36`、`00007 34/36`、`00014 36/36`、`00015 32/36`、`00211 36/36`；合计 `171/180`，零执行错误 | FB：23:09 发现旧评测缺 annotation verify 且保存 pickle 含 colored marker，23:26 已隔离；修复版三任务分别于 23:43、00:06、00:24 闭合，聚合审计 PASS。ManiSkill：03:58 五任务正式结果闭合，180/180 rollout、零执行错误，本地与 236 逐格 SHA 一致；零成功按真实指标保留。AutoMate：06:32:46 五任务闭合并独立聚合审计 PASS，12 env × 3 batch、2× default + SBC、scripted；分步汇总 approach/engaged/inserted 均 `180/180`，aligned/task success 均 `171/180`。FB 分步：one-leg top-leg-pick `36/36`、top-leg-push `11/36`、leg-top-pick `3/11`；round-table top-leg-push `33/36`、leg-top-pick `20/33`；lamp base-bulb-push `4/36`、bulb-base-pick `3/4`，其余为 0 |
| formal | `rgbd_gp` | `1189904561` | `291beddb...ab0f0` | complete：one_leg `0/36`、round_table `0/36`、lamp `0/36`；合计 `0/108` | complete：LiftPegUpright、PickCube、PullCube、PlaceSphere 均 `0/36`，PushCube `3/36`；合计 `3/180` | complete：`00004 34/36`、`00007 34/36`、`00014 35/36`、`00015 29/36`、`00211 36/36`；合计 `168/180`，零执行错误 | FB 19:26 三任务闭合；checkpoint completion receipt/bytes/SHA/epoch/step、36 rollout、scripted provenance、policy/saved-image config、skill/FSM/tracking gates 全部 PASS。ManiSkill 04:09 五任务闭合，180/180 rollout、零执行错误，本地与 236 逐格 SHA 一致。AutoMate 06:44:25 五任务闭合；独立聚合复核 12 env × 3 batch、2× default + SBC、scripted、180 rollout、零 error 及五份 result SHA 全 PASS，分步 approach/engaged/inserted 均 `180/180`、aligned/task success 均 `168/180` |
| formal | `rgbd_gp_skill` | `2418041839` | `25dc4787...cd6cc5` | complete：one_leg `0/36`、round_table `0/36`、lamp `0/36`；合计 `0/108` | complete：五任务均 `0/36`，合计 `0/180`；PlaceSphere 分步为 move-to-sphere `15/36`、move-to-bin `16/26`、wait-settle `16/16`，其余任务首步均 `0/36` | complete：`00004 31/36`、`00007 32/36`、`00014 35/36`、`00015 32/36`、`00211 36/36`；合计 `166/180`，零执行错误 | FB 20:28 三任务闭合；checkpoint 618,554,386 bytes、epoch 2999 / step 300000、W&B finished、严格加载与 summary annotation/raw-image/skill/FSM gate PASS。ManiSkill 04:20 五任务闭合，180/180 rollout、零执行错误，本地与 236 逐格 SHA 一致。AutoMate 06:56:28 五任务闭合；独立复核确认 12 env × 3 batch、2× default + SBC、scripted、180 rollout、零 error 及五份 result SHA 全 PASS，分步 approach/engaged/inserted 均 `180/180`、aligned/task success 均 `166/180` |
| formal | `rgbd_skill` | `2482321385` | `9e784bb0...b011a1` | complete：one_leg、round_table、lamp 均 `0/36`，合计 `0/108` | complete：LiftPegUpright、PickCube、PullCube、PlaceSphere 均 `0/36`，PushCube `1/36`；合计 `1/180`、零执行错误。PickCube 分步 `2/36 → 2/2`，PlaceSphere `2/36 → 4/6 → 4/4` | complete：`00004 31/36`、`00007 34/36`、`00014 35/36`、`00015 33/36`、`00211 35/36`；合计 `168/180`、零执行错误；approach/engaged/inserted 均 `180/180`，aligned/task success 均 `168/180` | 训练于 06:00:52 正常结束；06:03 completion audit PASS，W&B [`2f895713`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/2f895713) `finished`，epoch 2999 / step 300000，checkpoint 618,554,322 bytes。FB 06:04–07:06 完成，三份 summary 均通过 scripted/low/seed0、policy/raw-image、tracking、skill/FSM 与 checkpoint SHA gate；07:10 全量 FB 闭集审计 **39/39 PASS**，SHA `653cc5b4...07d09c`。ManiSkill 于 07:17、AutoMate 于 07:30 闭合；两端均为 5×36、scripted、零 error，AutoMate 固定 12 env × 3 batch、`training_2x_sbc`；本地与 236 completion marker 一致。全程复用本机 GPU0，无新卡 |
| formal | `rgbd` | `1027229642` | `f14aa7f9...807b42` | complete：one_leg `0/36`、round_table `0/36`、lamp `0/36`；合计 `0/108` | complete：五任务均 `0/36`，合计 `0/180`；PlaceSphere 分步为 move-to-sphere `6/36`、move-to-bin `8/13`、wait-settle `8/8`，其余任务首步均 `0/36` | complete：`00004 34/36`、`00007 33/36`、`00014 35/36`、`00015 33/36`、`00211 35/36`；合计 `170/180`，零执行错误 | checkpoint completion receipt/bytes/SHA/epoch/step gate PASS；FB 三任务于 18:06 闭合，3 个 summary 的 36-rollout、skill/FSM、tracking 完整性 gate PASS。ManiSkill 04:30 五任务闭合，180/180 rollout、零执行错误，本地与 236 逐格 SHA 一致。AutoMate 07:08:02 五任务闭合；独立复核确认 12 env × 3 batch、2× default + SBC、scripted、180 rollout、零 error 及五份 result SHA 全 PASS，分步 approach/engaged/inserted 均 `180/180`、aligned/task success 均 `170/180` |
| formal | `rgbd_grasp_part` | `811214236` | `fc162b5c...9a970b` | 0/108（one_leg、round_table、lamp 均 0/36） | complete：LiftPegUpright、PickCube、PullCube 均 `0/36`，PushCube `2/36`，PlaceSphere `0/36`；合计 `2/180`。PlaceSphere 分步 `7/36 → 10/16 → 10/10` | complete：`00004 32/36`、`00007 33/36`、`00014 35/36`、`00015 32/36`、`00211 34/36`；合计 `166/180`，零执行错误 | FB 21:25 完成；三份 JSON 独立复核 low/seed0/scripted、36 rollout、grasp-part policy input、raw saved-image flags 与 tracking complete 全 PASS。ManiSkill 04:41 五任务闭合，180/180 rollout、零执行错误，本地与 236 逐格 SHA 一致。AutoMate 07:21:50 五任务闭合；独立复核确认 12 env × 3 batch、2× default + SBC、scripted、180 rollout、零 error 及五份 result SHA 全 PASS，分步 approach/engaged/inserted 均 `180/180`、aligned/task success 均 `166/180`。FB 分步：one_leg top-leg-pick `36/36`、top-leg-push `24/36`；round_table top-leg-push `36/36`、leg-top-pick `7/36`；lamp base-bulb-push `17/36`、bulb-base-pick `12/17`，其余组装步骤为 0 |
| formal | `rgbd_grasp_part_colored` | `112152722` | `691f0abb...d17ab1` | complete：one_leg、round_table、lamp 均 `0/36`；合计 `0/108` | complete：LiftPegUpright、PickCube、PullCube 均 `0/36`，PushCube `4/36`，PlaceSphere `0/36`；合计 `4/180`。PlaceSphere 分步 `5/36 → 5/10 → 5/5` | complete：`00004 32/36`、`00007 34/36`、`00014 35/36`、`00015 32/36`、`00211 33/36`；合计 `166/180`，零执行错误 | FB 22:23 三任务闭合并独立复核 low/seed0/scripted、各 36 rollout、colored-grasp policy input、raw saved-image flags、tracking complete 与 checkpoint gate 全 PASS。ManiSkill 04:51 五任务闭合，180/180 rollout、零执行错误，本地与 236 逐格 SHA 一致。AutoMate 07:35:01 五任务闭合；独立复核确认 12 env × 3 batch、2× default + SBC、scripted、180 rollout、零 error 及五份 result SHA 全 PASS，分步 approach/engaged/inserted 均 `180/180`、aligned/task success 均 `166/180`。FB 分步：one_leg top-leg-pick `35/36`、top-leg-push `23/35`；round-table top-leg-push `31/36`、leg-top-pick `4/31`；lamp base-bulb-push `15/36`、bulb-base-pick `13/15`，其余组装步骤为 0 |
| formal | `rgb` | `705159341` | `defde380...2a23ab` | complete：one_leg `33/36`、round_table `14/36`、lamp `3/36`；合计 `50/108` | complete：五任务均 `0/36`，合计 `0/180`；PlaceSphere 分步 `6/36 → 6/12 → 6/6`，其余任务首步均 `0/36` | complete：`00004 33/36`、`00007 32/36`、`00014 35/36`、`00015 33/36`、`00211 35/36`；合计 `168/180`，零执行错误 | checkpoint completion receipt/bytes/SHA/epoch/step gate PASS；FB 三个 task 于 17:02 全部闭合，lamp 分步指标完整。ManiSkill 05:02 五任务闭合，180/180 rollout、零执行错误，本地与 236 逐格 SHA 一致。AutoMate 07:47:03 五任务闭合；独立聚合复核确认 12 env × 3 batch、2× default + SBC、scripted、180 rollout、零 error 及五份 result SHA 全 PASS，分步 approach/engaged/inserted 均 `180/180`、aligned/task success 均 `168/180` |
| paired | 7 conditions | `2026090601` | colored-GP `a481160a...b0aff9b`；GP `c3c64a39...eeefd`；GP+skill `60b12c0f...53fa8`；RGB-D `d9158755...bf8c1697`；RGB `28dc3843...0858c781`；colored grasp `0dd6fc2f...e55b44`；grasp-part 待终态 | colored-GP、GP、RGB-D、GP+skill 均 `0/108`；RGB 为 `33/36、16/36、6/36`，合计 `55/108`。colored grasp 已于 20:46 自动进入 FB 队列，当前 one_leg 运行中；grasp-part 等待训练完成 | colored-GP `1/180`，GP、GP+skill、RGB-D、RGB 均 `0/180`；colored grasp 已 ready、因 FB 互斥锁延后，grasp-part 等待训练 receipt。已完成项均为 5×36、scripted/task-native、零执行错误 | colored-GP `164/180`、GP `167/180`、GP+skill `165/180`、RGB-D/RGB 均 `165/180`；均为 12 env × 3 batch、`training_2x_sbc`、scripted、零 error。colored grasp 已 ready、等待本机锁；grasp-part 等待训练 receipt | paired colored grasp 20:40 exit 0、20:45 completion receipt PASS，checkpoint/W&B/config/sampler 全通过；当前 paired 训练 **6/7 完成**，仅 grasp-part 尚待 sim400 后同卡恢复。FB 已自动执行 colored grasp，跨模拟器队列因同一 GPU0 锁 fail-closed deferred，不并发抢卡 |
| batch-256 对照 | `rgbd_colored_gp` | `1625517271` | `9a8b0a4a...b1ae2caf1` | complete：one_leg、round_table、lamp 均 `0/36`；合计 `0/108` | complete：五任务均 `0/36`，合计 `0/180`；PickCube 分步 `1/36 → 0/1`，PlaceSphere 分步 `7/36 → 7/14 → 7/7` | complete：`00004 31/36`、`00007 35/36`、`00014 35/36`、`00015 31/36`、`00211 33/36`；合计 `165/180`，零执行错误 | FB 23:27 三任务独立聚合审计 `3/3 PASS`：low/seed0/scripted、policy colored-GP、saved/requested image flags 全 false、tracking/skill/FSM 和 checkpoint SHA 均闭合。ManiSkill 05:13 五任务闭合，180/180 rollout、零执行错误，本地与 236 逐格 SHA 一致。AutoMate 07:59:55 五任务闭合并独立聚合审计 PASS：12 env × 3 batch、2× default + SBC、scripted，approach/engaged/inserted 均 `180/180`、aligned/task success 均 `165/180`。FB 分步：one-leg top-leg-pick `36/36`、top-leg-push `30/36`、leg-top-pick `16/30`；round-table top-leg-push `36/36`、leg-top-pick `20/36`；lamp base-bulb-push `23/36`、bulb-base-pick `21/23`，其余组装步骤为 0 |
| batch-256 对照 | `rgbd_gp` | `1566968072` | `01881c56...52cead559` | complete：one_leg、round_table、lamp 均 `0/36`；合计 `0/108` | complete：五任务均 `0/36`，合计 `0/180`；PlaceSphere 分步 `7/36 → 10/14 → 10/10`，其余任务首步均 `0/36` | complete：`00004 32/36`、`00007 32/36`、`00014 35/36`、`00015 29/36`、`00211 36/36`；合计 `164/180`，零执行错误 | FB 三项分别于 00:42、01:06、01:25 闭合；condition 独立审计 `3/3 PASS`，当前 formal+batch-256 全量聚合审计 `27/27 PASS`。ManiSkill 05:23 五任务闭合，180/180 rollout、零执行错误，本地与 236 逐格 SHA 一致。AutoMate 08:12:13 五任务闭合并独立聚合审计 PASS：12 env × 3 batch、2× default + SBC、scripted，approach/engaged/inserted 均 `180/180`、aligned `165/180`、task success `164/180`。FB 分步：one-leg top-leg-pick `36/36`、top-leg-push `13/36`、leg-top-pick `1/13`；round-table top-leg-push `35/36`、leg-top-pick `26/35`；lamp base-bulb-push `12/36`、bulb-base-pick `4/12`，后续为 0 |

### A.5 主实验三 seed 汇总已迁出

本节原有的 0906 provisional 表已作废并删除。当前唯一权威的三-seed汇总与逐 seed 明细见 [main_3seed_experiment_review_0913.md](./main_3seed_experiment_review_0913.md)；新结果来自 `logs/main-supplement-reeval-0914/results/`。本页 A.6 以后保留的是当时的执行日志，只用于 provenance 追溯，不能当成当前 main 结果。

### A.6 执行状态（审计日志）

21:02 paired `rgbd_grasp_part_colored` 的 FurnitureBench one_leg 完成 `0/36`，结果 SHA-256 `8ab3fa20f0e9826765d956d7cb40daf38a8ad3c5409f18dc28424fccad3a878b`。分步条件成功为 top-leg-pick `32/36`、top-leg-push `14/32`、leg-top-pick `1/14`、leg-top-place `0/1`，后续为 0；top-leg assembly step `0/36`。low/seed0、scripted provenance、36 rollout、tracking complete、colored-grasp policy/raw-image 与 checkpoint SHA 门均通过；包含该项的 joint FB 全量审计已更新为 **46/46 PASS**、0 failed，审计 SHA-256 `e5274c91d2b592358e8df5487f9101e0f6208c0ad852d5dda2c32387ecbdca73`。队列已在同一 r218 GPU0 锁内自动进入 round_table；ManiSkill/AutoMate 等待同一锁，不并发抢卡。

20:34 main `rgbd_skill` seed `2026090701` 的 lamp 完成 `0/36`，结果 SHA-256 `c10481dd1e199e25cf8a077bc65152e014264f650f5f72386e6bcea3492465c4`，`summary_contract_gate=PASS`。分步条件成功为 base-bulb-push `1/36`、bulb-base-pick `1/1`、bulb-base-place `0/1`，后续为 0；base-bulb/base-hood assembly step 均 `0/36`。36 rollout、low/seed0、scripted provenance、tracking、raw-image、checkpoint/config 和 skill/FSM 门均通过。至此该 checkpoint 的 one_leg、round_table、lamp 均为 `0/36`、合计 `0/108`；队列已原子写入 `seed2026090701__rgbd_skill.complete`，main FB checkpoint 进度为 **7/14 complete**，剩余 7 项只等待训练完成。

20:16 main `rgbd_skill` seed `2026090701` 的 round_table 完成 `0/36`，结果 SHA-256 `452f659c5888730f69af5ce6130bb8ef8b62534d94dbf8c3d9abb5c9f42620ca`，`summary_contract_gate=PASS`。分步条件成功为 top-leg-push `7/36`、leg-top-pick `0/7`，后续为 0；两个 assembly step 均 `0/36`。36 rollout、low/seed0、scripted provenance、tracking、raw-image、checkpoint/config 和 skill/FSM 门均通过。队列已在同一 r218 GPU0 互斥锁内自动进入 lamp 36 rollout，当前为单一 evaluator。

19:43–19:59 main `rgbd_skill` seed `2026090701` 在 completion receipt 闭合后被 r218 GPU0 队列自动拾取。one_leg 已完成 `0/36`，成功率 `0%`，结果 SHA-256 `05635fcd71cac88888da697ad5e9d5a953f4c7d6bec0e6f0ee575c4197e7a58a`，`summary_contract_gate=PASS`。分步条件成功为 top-leg-pick `15/36`、top-leg-push `8/15`、leg-top-pick `0/8`，后续为 0；assembly step `0/36`。36 rollout、low/seed0、`annotation_source=scripted`、tracking complete、raw saved RGB-D、checkpoint/config 与 skill/FSM 指标均通过。19:59 队列已在同一 GPU0 互斥锁内自动切入 round_table 36 rollout，没有启动第二个 evaluator。

| 工作项 | 当前状态 | 位置 / 资源 | 验收门 |
|---|---|---|---|
| Joint formal colored-GP FB eval | complete；14:59–16:00 的旧 3×36 指标已作废并隔离，真实旧 pickle 顶层为 `image_annotation_mode=guidance-point-colored`。修复版 one-leg、round-table、lamp 分别于 23:43、00:06、00:24 完成，均为 `0/36`；包含当前全部 24 份 FB summary 的独立聚合审计为 `24/24 PASS`，三份新 pickle 顶层均为 `scripted`/`none`、无 VLM revision、camera calibration 存在 | r218 GPU0；已退出 tmux `rr_joint0906_formal_colored_gp_raw_rerun_r218`；结果 `logs/joint-eval-0906/formal/rgbd_colored_gp/`；旧输出位于 `logs/joint-eval-0906/quarantine/formal_colored_gp_coupled_saved_images_20260906/`；全量审计 `fb_summary_audit/latest.json` | complete：36/low/seed0/scripted、policy colored-GP、saved/requested image flags 全 false、tracking/skill/FSM、checkpoint SHA 及三份 pickle raw-image gate 全部通过 |
| Joint 已完成 checkpoint FB eval 队列 | formal RGB 已完成 `50/108`；其余 7 个 formal 与两个 batch-256 对照均为 `0/108`。paired RGB 为 `33/36、16/36、6/36`，paired RGB-D、colored-GP、GP、GP+skill 均为 `0/108`。13:40 对 formal、batch-256、paired 三个结果根重跑闭集审计，共 **45/45 PASS**、0 failed | r218 GPU0；全量审计 `logs/joint-eval-0906/fb_summary_audit/latest.json`；六个 future completion marker 已存在 | 所有 45 份结果的 36-rollout、low/seed0/scripted、policy/raw-image、tracking、skill/FSM 与 checkpoint SHA 结构闭合；paired GP+skill 于 13:39 完成后，main skill seed2 已立即接管同一互斥锁 |
| Joint 未来 checkpoint FB eval | 8-entry 动态 watcher 持续运行；paired RGB、RGB-D、colored-GP、GP、GP+skill 与 formal skill 已自动完成，当前为 **6 complete / 2 pending**。pending 精确为尚未训练闭合的 paired grasp-part、colored grasp-part；等待 receipt 时不占 GPU | r218 GPU0；tmux `rr_joint0906_eval_future_checkpoints_fb36_r218`；状态 `logs/joint-eval-0906/future_checkpoint_queue/`；与 main/cross-simulator eval 共用单实例 flock。13:39 锁已由 main `rgbd_skill` seed2 的 one_leg 接续使用 | 每个 checkpoint 先验 completion receipt、bytes/SHA、epoch2999/step300000，再跑 3 task × 36；等待 receipt 时不持锁，避免 GPU 空窗或重复评估 |
| 主实验 raw 子集 | 完成；one_leg/round_table/lamp 各 100，共 300 条、125,307 transitions、源压缩 pickle 19,567,019,264 bytes | `logs/main-supplement-0906/selected_raw_manifest.json`；SHA-256 `c31bfb5d...44aff` | 三 task 配额、源 manifest 对应关系、scripted/none provenance 均一致 |
| 主实验五模式 LMDB smoke | 完成；五种模式各 1 条真实 one_leg，跨 condition image-only audit PASS | `/tmp/rr-main-supplement-0906-five-mode-smoke`；审计在 `logs/main-supplement-0906/five_mode_smoke/` | zstd 解码、loader、非渲染内容一致、目标 front RGB 局部像素差异 |
| 主实验五个 100/task zstd LMDB | **5/5 complete**；第五份 `rgbd-grasp-part-colored` 于 17:43 通过全量校验并原子发布，五份合计 191,311,347,712 bytes（178.1726 GiB） | NAS `/mnt/nas/datasets_tmp/rr_main_supplement_0906_scripted_100per_task_v1/processed/lmdb/`；232 的 grasp-part-colored lane 已自动开始本地 staging | 每份 300 episodes、100/task、scripted provenance、zstd level 1、结构/loader/SHA/五模式一致性审计全部 PASS |
| 主实验 `rgbd_skill` 两个新增 seed | seed `2026090701` 已为最高优先级 real40+sim400 精确暂停，固定恢复点 epoch 2079 / step 208000 / SHA `caabe52f...406b9`；前驱预计 2026-09-09 10:10 完成，原卡无空窗预占并以同一 W&B [`e9e4716b`](https://wandb.ai/huyue233-zhejiang-university/multi-task-rgbd-skill-low-0610/runs/e9e4716b) 从 epoch 2080 恢复，按暂停前速度余程约 10.3 h。seed `2026090702` 在 230 GPU4,5 稳定运行；12:59 W&B [`beeb5748`](https://wandb.ai/huyue233-zhejiang-university/multi-task-rgbd-skill-low-0610/runs/beeb5748) epoch 1280、全配置/有限曲线与 checkpoint 审计 PASS，40.29 s/epoch，ETA 2026-09-09 08:13 | seed1 恢复 232 GPU0,2；seed2 230 GPU4,5；持续进度 `logs/main-supplement-0906/wandb_progress/latest.tsv`；completion 与 resume supervisor 均 live | 两 seed 使用同一 `rgbd-skill` LMDB；恢复必须保持同 W&B ID 且首轮 epoch 2080；完成后检查 epoch 2999 / step 300000、checkpoint SHA/严格加载、W&B finished |
| 主实验 14-run 自动接力 | 14:01 为 `launched=7/14`：6 条 active 全部 W&B/config/history PASS，另 1 条 `rgbd_skill` seed1 为可恢复计划暂停，`bad_states=none`。RGB-D seed1 接 230 GPU1,2 formal skill；grasp seed1/2 接 236 GPU0,1 / 2,3 GP+skill。14:26 又修复一处未来空窗：paired GP+skill 原脚本会为已迁走且无 watcher 的 grasp seed1 建旧 claim；现改为预占 RGB seed1，并将 RGB seed1从 main skill seed1 后移到 232 GPU4,5 的 paired GP+skill 后，预计提前约 7 h 54 min 启动 | 新 RGB watcher `rr_main0908_lane_232_gpu45_rgb_seed1_after_paired_gp_skill_r218` 已 live；paired GP+skill 与 main skill resume 两个仍在等待 prerequisite 的 supervisor 已精确重载，训练进程停止数为 0。RGB 复用 232 已验证 `rgbd-skill` LMDB；旧 grasp claim token 已从 paired supervisor 闭集移除 | 15:50 扩展闭集审计仍为 21/21 PASS：14/14 registry/FB queue、**17/17** 权威 session（新增 r218 future cross-simulator queue）和 9/9 跨任务资源 claim→adopter 映射均完整，无 missing/dead 或孤立 claim。固定快照 `training_eval_mapping_audit_20260908_155035.json`，SHA `89946da7...a1fa57` |
| 主实验 config 审计 | 03:01 从 W&B API 固化旧主实验 8 condition（grasp 两项来自独立 grasp-annotation project）及当前 seed1 的 resolved config；机器审计 PASS：actor/DiT、vision encoder、condition flags、三任务、low、batch512、3000×100、save-500、normalization/augmentation、LMDB/DDP/worker 数一致。03:08–03:12 又把同一合同加入所有 14 run 的 W&B early/progress 与 completion auditor；当前 W&B config 和 epoch-500 checkpoint smoke 均全项 PASS，completion auditor 已在 230/232/240 逐机 SHA/语法验收 | `logs/main-supplement-0906/config_comparison/{wandb_configs.json,audit.json}`；`logs/main-supplement-0906/placement/config_auditor_deployment_20260907T031224+0800.json`；runner SHA `939961d4...c6c91eb`，completion auditor SHA `87decca3...9808c1` | 两个新增 seed 同 condition 使用同一新 LMDB；旧 W&B 各 condition 为 49,083–126,618 samples，新 LMDB 为 125,307，因此最终三 seed `mean±std` 必须标注 dataset-version confound，不能描述为纯 train-seed 方差；W&B 的整数/浮点归一化已按数值语义比较，避免假阳性 |
| 主实验补充 FB eval | 14-entry 动态 watcher 持续运行并明确排除已有三 seed 的 `rgbd_gp`；当前 **7 complete / 7 pending**，pending 均因训练 checkpoint 尚未闭合，当前不存在已完成 checkpoint 漏评。已完成 7 个 checkpoint × 3 task × 36，共 **756 rollout**；21 份 summary 逐项合同复核 `21/21 PASS`，任务成功均为 `0/36` | r218 GPU0；tmux `rr_main0906_eval_future_checkpoints_fb36_r218` live；状态 `logs/main-supplement-0906/eval_queue/`，结果 `logs/main-supplement-0906/eval/`；前 18 份固定聚合审计 `18/18 PASS`，新增 main skill seed1 三份均由 runner `summary_contract_gate=PASS` 并再次执行 21-summary 闭集字段审计 PASS | 下载 checkpoint 后复核 bytes/SHA、seed、batch512、epoch2999/step300000；receipt host 必须与训练 registry 一致；policy annotation 对齐 checkpoint config，保存 pickle 保持 raw RGB-D；每个 summary 固定 scripted、low、seed0、36 rollout 和完整 tracking/skill/FSM 指标 |
| 4090 实时资源审计 | 09:23 全节点持续扫描仍无可安全接管的完整双卡。新增逐 PID/owner 共租户审计实测本轮管理范围内有 24 个 RR training rank 和 **15 个外部 GPU 进程**：230 GPU0–7 各有 `zhaohengyu` 于 09:17 新启动的约 3.36 GiB 进程，236 GPU0/2/3 各有约 5.73–6.25 GiB 外部进程，240 GPU4–7 各有 `hjz` 约 3.13–7.46 GiB 进程；232 管理卡无外部进程。230 GPU3 曾瞬时 90°C，当前 checkpoint 仍 12/12 新鲜、W&B/loss/吞吐无失联，故只读监督，不终止他人进程或擅改机器级功耗。238 的 8 张卡有其他用户 reservation，243 因历史 root SIGTERM 继续隔离 | 候选监控 `rr_joint0906_cluster_gpu_candidate_monitor_r218` 每分钟复扫 7 台 4090；新增 `rr_training0908_managed_gpu_cotenants_r218` 每 5 分钟按 host/GPU/PID/owner/显存/命令原子盘点并已接入总监督器，首轮 `unreachable_hosts=0`，脚本 SHA `a71fca82...3310839`。joint/main FB eval watcher 均 live 并共享单实例 flock；等待时不持 GPU 锁 | 新训练只在完整双卡连续空闲、owner 无冲突、数据 placement/hash/loader 与本地存储余量全部通过后启动；热状态继续与吞吐/checkpoint 双门控判断，完成 checkpoint 到达后本机 FB eval 立即接管，不干扰其他用户任务 |
| 230 旧 med 数据清理 | 完成；精确删除 `/data/hy/med0801-source-stage/rgbd-skill-point-colored`，201 files、163,287,579,693 bytes；`/data` available 从 91,251,818,496 增至 254,540,460,032 bytes | 230 `/data` NVMe；receipt `logs/main-supplement-0906/placement/230_med_cleanup_receipt.md` | owner/provenance/无进程引用/无当前 config 引用在删除前通过；只清理用户授权的旧 med staging，未触碰 joint 数据 |
| 232 旧 med 数据与当前余量 | 2026-09-04 已精确删除 4 个旧 med grasp-part-colored shard，共 351,721,517,568 bytes；05:56 再次盘点确认旧 med LMDB 已无残留。06:46 又对本 campaign 两份压力测试 dummy checkpoint 完成 owner、非 symlink、reader=0 与正式 metadata 无引用审计后精确删除，共回收 2,472,012,404 bytes；NVMe available 从 79,618,502,656 增至 82,090,561,536 bytes。当前仍低于 80 GiB 保守告警线、但高于 64 GiB 硬门；其余大文件均有当前/后继消费者，不能提前删除。`/data` 为 HDD，不允许作为训练数据盘。监控已覆盖 paired/main/formal/real-sim 全部 checkpoint tmp/fallback，aggregate 将本状态分类为 `controlled_low_space`，无 fallback 或硬门告警 | 232 `/home` 为 `/dev/nvme0n1p2` NVMe；`/data` 为 HDD；旧 med 回执 `/mnt/nas/datasets_tmp/rr_joint_training_0821_scripted_prod_20260901_v1/receipts/4090_232/cleanup_old_med_lmdb_20260904.tsv`；实时监控 `logs/joint-training-production-20260901/formal_batch512_online_tools/paired_disk_monitor/latest.tsv` | 保持保守低空间告警并禁止新增 staging，但不干扰当前训练；不删除无授权的其他用户目录或普通 cache。两条 232 GP+skill 接力继续等 paired GP+skill completion、joint 热副本清理回执、共享锁及 NVMe 余量门，不迁往 HDD |
| 240 旧 med 与冗余 main 副本清理 | 旧 med 清理已完成。03:29 又在 NAS source marker/SHA、目标 bytes/SHA、无 run/session、procfs reader=0 全部通过后，精确删除已改由 232 消费的 `/home/hy/rr-main-supplement-data/rgbd-grasp-part`，回收 38,270,881,792 bytes；03:33 paired placement watcher实测可用空间已升到 115,388,428,288 bytes。当前仍低于 paired grasp 所需 178,511,581,184 bytes，因此安全等待 colored-GP 完成后清退 107,760,488,448-byte 热副本 | 240 `/home` 位于 `/dev/sda2`、`ROTA=0` 的本地 SSD；旧 med receipt `logs/main-supplement-0906/placement/240_med_cleanup_receipt.md`；本轮清理回执为 main campaign `manifests/storage_cleanup/relocated_replicas/main_grasp_relocated_240_to_232_20260908/COMPLETE` | 只删除了精确 allowlist 内且已无消费者的 main grasp replica；没有触碰 `sim400` 正在读取的旧 `rollout/med`、paired 数据或其他用户目录。目标路径已复核不存在，替代 host=232 与 source SHA 已写入回执 |
| `rgbd_gp` 三 seed | 不补训、不重复 eval；直接复用 `rare-monkey-4`、`autumn-dust-13`、`icy-vortex-9` 的既有 low/36-per-task 结果 | 既有主实验结果 | one_leg `82.41±4.24%`、round_table `41.67±12.11%`、lamp `33.33±7.35%`、macro `52.47±4.66%` |
| 03:55 联动复核 | 直接检查 236 权威状态后确认，12 个已就绪 checkpoint 的 ManiSkill/AutoMate completion marker 均已存在；`pending=5` 只表示 formal skill 与 paired GP、GP+skill、grasp-part、colored grasp-part 五个训练 receipt 尚未到，并非 AutoMate 积压。剩余 5 个 future checkpoint 在 ManiSkill/AutoMate 两端共 10 个 `delegated_to_r218` marker 仍有效；本机持久队列 `rr_joint0908_future_crosssim_r218` 每分钟写入 `pending=5`，等待时不持 GPU 锁。17-entry 全量远程审计再次为 `all_checks_pass=true`、12 verified / 5 waiting；任务闭集、每格 36 rollout、AutoMate 12-env、远端两条 queue、10 个 delegation marker、工具 SHA 与本地 future queue 合同全部通过 | 当前权威快照 `logs/joint-eval-0906/crosssim_queue_audit/latest.json`，观察时间 2026-09-09 03:55，SHA `a23033de...6ea35`；本机 future queue 状态 `logs/joint-eval-0906/crosssim_local/future_queue/`；paired colored-GP 本地结果位于 `crosssim_local/{maniskill_formal,automate_formal}/paired__rgbd_colored_gp/` | PASS；没有重复启动已完成评估。future receipt 到达后由 r218 GPU0 与 FB eval 共用单实例 flock，依次完成 ManiSkill 5×36 和 AutoMate 5×36，并逐格同步 236 后写 completion marker；236 不会重复运行被委托 checkpoint |
| Joint ManiSkill eval smoke | 03:22–03:33 在 r218 先做 1-rollout smoke，依次 fail-closed 暴露并修正自定义 actor 不接受 `strict=`、Unix socket 超长、以及把 `control_mode=pos` 的绝对 TCP 目标误读为 delta 三项 adapter 问题；修正后 1/1 完整、无 error、峰值 2675 MiB。随后 36-rollout canary 发现 ManiSkill 默认 delta controller 的 0.1 rad 范围会拒绝约 0.104–0.106 rad 的合法策略输出，因此作废该轮 36 条并保留诊断，不裁剪动作；改用现有非归一化 `pd_ee_pose`，从 canonical body-frame delta 恢复绝对 base-frame TCP target。03:47 正式 canary 闭合：36/36 无 error、103 s、峰值 2675 MiB，本地与 236 `result.json` SHA 均为 `a2692612...75bfd35` | r218 GPU0；通过结果 `logs/joint-eval-0906/crosssim_local/maniskill_formal/formal__rgbd_colored_gp/PickCube-v1/`，失败诊断保留在同级 `.failed_*` 与 `local_crosssim_smoke/failed_*`；236 统一归档已有同 SHA cell | actor 必须声明 checkpoint action convention 与 `served_action_type=canonical_delta_quaternion`；client 必须为 `pd_ee_pose` 且不裁剪物理目标；36 rollout、scripted、零 error、本地/远端 SHA 一致后才进入正式队列 |
| Joint AutoMate eval smoke | 06:01 GPU1 空闲后首次启动，但隔离的 `XDG_CACHE_HOME` 使 actor 找不到已有 ResNet18 权重并尝试联网，TLS EOF 导致其在 socket 前退出；该 run 无 client/result/`.complete`，已改名隔离，未当作结果。随后仅修改非仓库 eval wrapper：显式复用 `/home/hy/rr_joint_training_20260904/torch-cache`，启动前校验 `resnet18-f37072fd.pth` 为 46,830,571 bytes、SHA-256 `f37072fd...e07ec`，正式 checkpoint runner 同步修正。06:16 重试越过原故障点，actor READY、IsaacLab client 正常启动；06:19 1-rollout 闭合为 success `1/1`、零 error、五个阶段均成功，独立复核 schema/scripted/`training_2x_sbc`/SBC 和 result SHA `f8812df0...f3bf1b9c` 全 PASS | 236 GPU1；修复会话 `rr_joint0906_automate_eval_smoke_handoff_gpu1_v2` 已完成；失败诊断保留为 `formal_rgbd_colored_gp__00211__n1__seed9062000.failed_20260907T0601_resnet_cache`；正式 handoff 使用原 tmux `rr_joint0906_automate_formal_queue_after_smoke_gpu1` | complete；不使用 hardest init。smoke 真实结果通过后，正式队列才在第二轮 12 次连续空闲门后启动 |
| Joint cross-simulator 正式 eval 接力 | 总合同仍为 ManiSkill 与 AutoMate 各 17 checkpoint × 5 task × 36 rollout。paired colored-GP 因 236 GPU1 被训练占用，14:59–15:31 由空闲 r218 GPU0 直接接管：ManiSkill `1/180`、AutoMate `164/180`，两者均五格各 36 rollout、scripted、零 execution error；AutoMate 先通过 12-env smoke，未降低并行度。当前 ready 的 12/12 checkpoint 已在两端全部完成，各为 60 cells、2,160 rollouts；只等待 formal skill + 其余 paired 4 个 completion receipt | 15:49 起剩余 5 个 checkpoint 已明确委托给 r218 持久队列，236 两队列保留为受 delegation gate 保护的权威状态机且均 `dead=0/pending=5`。r218 queue 每个 task 先竞争与 FB eval 共用的 flock，等待时释放 GPU；ManiSkill 固定 seed `9061000..9061035`，AutoMate 固定 12 env × process seed `9062000..9062002`。本地 AutoMate 资产 1007 文件 / 150,039,263 bytes，manifest SHA `71c567dc...7579f` 与 236 一致 | 17-entry 顺序、5 task、36 rollout；每格校验 checkpoint receipt/bytes/SHA/epoch2999/step300000、scripted、动作合同、零 rollout error 和 result SHA。17:06 全量审计为 current-ready 12/12 complete、future 5 waiting receipt，10/10 远端 delegation marker 与本地 future queue 合同继续 PASS |
| Joint cross-simulator 结果归档 | 20:55 启动了独立 fail-closed 归档 watcher；只在 ManiSkill/AutoMate 两个正式队列各自写出 COMPLETE 后才从 236 拉回结果。归档器要求恰好 170 个 cell JSON、每格 36 rollout、合计 6,120 rollout，并复核 scripted、task/seed、无 error、success/Wilson 与分步指标；通过后原子发布 summary/inventory/SHA256SUMS | r218 tmux `rr_joint0906_crosssim_archive_after_complete_r218`；归档根 `logs/joint-eval-0906/crosssim_archive/`；工具 `logs/joint-eval-0906/tools/{collect_crosssim_results_from_236.sh,summarize_crosssim_results.py}` | 两个远端 COMPLETE 必须都存在；170/170 cell 和 6,120/6,120 rollout 全量通过后才写本地 COMPLETE，中途结果不被覆盖 |
| ModelScope 基础数据上传 | **joint 与 main 两个数据集均完整发布并通过独立远端验收。** Joint `rgbd+skill` base 与四条件派生 sidecar 已发布到 `huyue233/furniture-bench-joint-train-data-original`，07:50 verifier 对远端闭集、逐文件 bytes/SHA、三套 canonical LMDB 首尾帧 zstd 解码、嵌套 scripted provenance、base mode none 和 sidecar 全帧审计全部 PASS。Main `rgbd+skill` base + 四条件派生 sidecar 已发布到 `huyue233/furniture-bench-main-100rollout`，08:08 verifier 对 300 episodes / 125,307 frames、远端闭集、bytes/SHA、首尾帧解码、scripted provenance 与全帧审计全部 PASS | r218；回执 `logs/modelscope_joint_main_0906/{joint_remote_verify,main_remote_verify}/{verification.json,COMPLETE}`；两份均为 schema `rr-modelscope-release-verification-v1`、`all_checks_pass=true` | ModelScope 工作项 complete。Joint 已打开授权清理门；main 五条件 LMDB 继续保留供补训，不能因发布完成删除 |
| ModelScope 条件派生 sidecar | 300-frame smoke 与两套 production 全帧构建均完成。Joint 三 simulator sidecar 于 07:43 原子合并、07:44 上传、07:50 验收。Main FurnitureBench sidecar 于 08:07:15 原子完成：`125,307/125,307` 全帧、300 episodes、patch 17,271,029 bytes / SHA `e043e17c...e5cb1`，manifest SHA `89b8b69e...5bbcc3`；08:07:30 release 上传闭合，08:08:17 远端验收 PASS | r218；main sidecar `/mnt/nas/datasets_tmp/rr_main_supplement_0906_scripted_100per_task_v1/publication/sparse_annotation_sidecar_v1/`；release/verifier 回执在 `logs/modelscope_joint_main_0906/` | 全 episode lowdim byte equality、全 frame 除 front RGB 外不变、稀疏 patch 精确重建、五份原始 LMDB SHA、base SHA、`scripted` provenance 与远端下载复算全部闭合 |
| Joint 数据退役清理 | 07:50 ModelScope 完整远端验收通过后清理已开始；NAS 原始生产数据、PPU96/EPFS 五条件及无消费者的 4090 副本均已清理。08:56 重新在 230/232/240 对当前 payload 做逐文件实扫，实际仍有 **21 个 `data.mdb` / 764,329,771,008 bytes**：230 formal `rgbd-skill` 3 份 / 107,739,746,304 bytes；232 NVMe paired `rgbd-gp-skill` 3 份，加 HDD-only 重建 staging 四条件×三来源 12 份，合计 15 份 / 548,830,023,680 bytes；240 active `rgbd-colored-gp` 3 份 / 107,760,001,024 bytes。cleanup watcher 的 **3 个 pending label** 只表示 230 现存、240 现存及 232 colored-grasp 的未来受保护 placement，不能解释为全域只剩 3 份 LMDB | r218 tmux `rr_joint0906_modelscope_verified_4090_cleanup_r218`、`rr_joint0906_modelscope_joint_retirement_audit_r218` 与新增只读 inventory `rr_training0908_joint_payload_inventory_r218` 均 live；inventory 首轮 `unreachable_roots=0`，明细在 `logs/training-supervision-0908/joint_payload_inventory/latest.tsv`；HDD staging 仅用于后续快盘 placement，禁止直接训练 | 先验远端验收、hostname+绝对路径 allowlist、每 condition 恰好三 source LMDB 与 `/proc` reader gate 均已生效；inventory 每 5 分钟原子更新并由总 supervisor 监管，脚本 SHA `69f2cb65...9a2375`。后续还会临时放置 240 grasp 与 232 colored-grasp 各 3 份；所有 reader/completion 和三 condition placement 闭合后删除 HDD staging，最终通过 7 台 4090 + PPU96/EPFS + NAS payload-zero 复扫才算全部退役 |
| Joint 清理安全复核 | 03:03 确认 NAS 仅允许该 joint campaign 的 `raw/processed/publication/staging`；4090 与 PPU/EPFS 均为 hostname+绝对路径 allowlist、恰好三 source LMDB、离线 reader gate。22:02 发现 240 的旧 `fuser` reader 检查进入 `rpc_wait` 并阻塞约 69 分钟；已改为只读 `/proc/*/{maps,fd}` 检查并给 SSH 加 90 秒硬超时，真实 busy reader audit 在 8 秒内正确返回。仅终止本实验遗留的精确 PID `1778720/1778726`，22:04 重启后完整一轮扫描完成、`pending=3`，训练与数据均未受影响 | 4090 清理 watcher `rr_joint0906_modelscope_verified_4090_cleanup_r218` 当前 `pane_dead=0`；新 gate 已在 240 active LMDB 上实测 `state=busy_reader`，总监督器继续监控；PPU cleanup 合同不变 | 主实验补充 LMDB、checkpoint 和保留验收证据全部位于删除 allowlist 外；任何字段不符均 fail closed；不再使用可能卡死的 `fuser`，训练副本只有 procfs reader 证据为零才允许删除 |

### A.7 持续审计记录

2026-09-09 09:42 主实验补充当前已有 **4/14 training complete**：RGB-D seed2，以及 colored-GP seed1、GP+skill seed1/seed2；新增三份 completion receipt 均为 W&B online/finished、epoch 2999 / step 300000、checkpoint bytes/SHA 与完整 config PASS。当前 FB 队列正在评估 colored-GP seed `2026090701`：one_leg 已完成 `0/36` 且 summary contract PASS，round_table 正在第 8/12 轮；因此 checkpoint 级状态准确为 **1 complete / 13 pending，其中第二项 active**，不能把已完成的单 task 提前计作 checkpoint complete。训练→eval 映射在 09:42 再次 `all_checks_pass=true`，14 条 registry/queue、三条新增终态 receipt 和后继 watcher 均闭合。

2026-09-09 09:41 main `rgbd_skill` seed `2026090701` 已在原 232 GPU0/2 正确恢复。首次 v1 尝试因同一 W&B run 的旧无时间戳 checkpoint 目录被优先选中，实际首轮为 epoch 1900；启动 gate 立即只终止该错误 torchrun并保留 `startup_failure.txt`，没有写正式 started marker。v2 通过隔离的 `resume_epoch2080_v2` fallback 指向已验证 SHA `caabe52f...406b9`、epoch 2079 / step 208000 checkpoint，保持 W&B `e9e4716b`，首轮明确为 epoch 2080、两 rank live。此修复只涉及 `logs/real-sim-fullframe-cotrain-0907/tools/` 的运行编排，未修改训练核心代码或远程仓库，也未新增 GPU。

2026-09-09 08:55 main `rgbd` seed `2026090702` 的 FurnitureBench 三任务全部闭合：one_leg、round_table、lamp 均为 `0/36`，合计 `0/108`。三份 JSON 均逐项通过 36 rollout、low、simulator seed 0、`annotation_source=scripted`、无 VLM revision、零 rollout error 门，SHA-256 分别为 `ca3f6c81...6d900`、`f1608441...3bba0`、`5699bbce...dbfa`；三次 `summary_contract_gate=PASS` 后，队列于 08:55:13 原子写入 `eval_queue/seed2026090702__rgbd.complete`。本 checkpoint 的 FB eval 已完成，r218 GPU0 释放并等待下一训练 completion receipt；当前 main eval queue 为 **1 complete / 13 pending**。

2026-09-09 08:38 main `rgbd` seed `2026090702` 的 FurnitureBench round_table 已完成 `0/36`，`summary_contract_gate=PASS`；连同 one_leg 当前累计 `0/72`。队列已在同一本机 GPU0 自动切入 lamp 36 rollout，命令仍保持 low/seed0、scripted annotation verify、raw saved RGB-D 与原 checkpoint SHA，不占用新的服务器卡。

2026-09-09 08:26 主实验补充训练到 FB eval 的闭集映射重新审计为 **25/25 checks PASS**：14/14 training registry 与 14/14 eval queue 精确一致、10/10 predecessor→successor claim 均有唯一 live adopter，missing/dead session 为空。审计器对已经完成并成功接力的 RGB-D seed2 前驱采用终态语义：仅在权威 completion receipt 的 `all_checks_pass=true` 时允许原训练 lane absent，colored grasp-part seed2 successor supervisor 仍须独立保持 live。快照 `logs/main-supplement-0906/eval_queue/training_eval_mapping_audit_20260909_082648.json`，SHA-256 `d730c190eaf5e0d3351d7876014bb86741b1f7c0a2bb76e7fc65d18b2abeb23b`；没有新增 checkpoint 漏评或重复评估。

2026-09-09 08:22 main `rgbd` seed `2026090702` 的 FurnitureBench one_leg 已完成 `0/36`，结果 `logs/main-supplement-0906/eval/seed2026090702/rgbd/one_leg.json` 已通过 `summary_contract_gate=PASS`：36 rollout、low/seed0、scripted annotation verify、checkpoint/training config、raw saved-image、tracking、skill/FSM 合同闭合。队列无需人工重启即切入 round_table 36 rollout，仍使用 r218 GPU0；远程 GPU6/7 的 colored grasp-part seed2 训练同时保持满载。

2026-09-09 08:19 主实验补充的首个新 checkpoint 已就绪并被 FB 队列自动拾取。main `rgbd` seed `2026090702` 的 completion receipt 对 W&B `3e9016db`=`finished`、epoch 2999 / step 300000、checkpoint 617,447,382 bytes / SHA-256 `ad99264815823295cb76c0c137f46a8d88ed13c9a2b8e8b82a8be787e9198712`、batch512/3000×100/low/scripted config 均审计 PASS。r218 队列已将 checkpoint 下载到 `checkpoints/main_supplement_0906/seed2026090702/rgbd/actor_chkpt_last.pt`，并在本机 GPU0 启动 FurnitureBench one_leg 36 rollout；08:19 为 round 12/12、`0/36`、运行约 14.7 分钟，正常进行。队列仍按 one_leg→round_table→lamp 逐项执行，使用 low/seed0、`--annotate-skill --enable-annotation-verify --annotation-source scripted`，保存 raw RGB-D，每格完成后经 summary/checkpoint/policy/skill/FSM/tracking 门审计。这与远程 GPU6/7 上已接力的 colored grasp-part seed2 训练并行，未新占服务器卡。

2026-09-09 07:35 formal `rgbd_skill` 的三端评估全部闭合。FurnitureBench 三任务均 `0/36`、合计 `0/108`；ManiSkill 为 LiftPegUpright/PickCube/PullCube/PlaceSphere `0/36`、PushCube `1/36`，合计 `1/180`；AutoMate 为 `00004 31/36`、`00007 34/36`、`00014 35/36`、`00015 33/36`、`00211 35/36`，合计 `168/180`。两个跨模拟器结果根均为 5×36、`annotation_source=scripted`、零执行错误；AutoMate 为 12 env × 3 batch、`training_2x_sbc`，approach/engaged/inserted 均 `180/180`，aligned/task success 均 `168/180`。本地结果逐格审计后已同步 236，两端 completion marker 一致。17-entry 跨模拟器远程闭集审计为 **13 verified / 4 waiting / all PASS**，剩余项精确为 paired GP、GP+skill、grasp-part、colored grasp-part；快照 `logs/joint-eval-0906/crosssim_queue_audit/latest.json`，SHA-256 `80b1034e6eb6253a747a143e28f650ebf64c25100df302c7add68c1e3fc070c1`。本轮全程复用 r218 GPU0，完成后队列释放 GPU 锁等待剩余 receipt，没有新增或预占显卡。

2026-09-08 18:33 在不新增 GPU 的约束下重新执行三套闭集审计。FurnitureBench 对 formal、paired、batch-256 三个结果根重新计算 checkpoint SHA、rollout/provenance/policy/raw-image/tracking/skill/FSM 门，得到 **36/36 summary PASS、0 failed**；当前已完成 checkpoint 无漏评。跨模拟器 17-checkpoint 队列为 **12 verified / 5 waiting**，等待项精确为 formal skill 与 paired GP、GP+skill、grasp-part、colored grasp-part，远端两条权威队列、10 个 delegation marker 和本地 future queue 合同均 `all_checks_pass=true`。主实验 14-run registry/FB queue 再次为 **14/14**；20:54 在不新增卡的调度重排后，权威 watcher 更新为 **18 个全部 present/live**，**10 条** predecessor→successor reservation claim 均有唯一 adopter，新增唯一映射为 230 GPU0,7 colored-GP seed1→RGB seed2，旧 GPU4,5 base continuation 明确 absent。固定快照 `training_eval_mapping_audit_20260908_205427.json` SHA `787d137a...d61200b`；当前尚无主实验新增 checkpoint 完成，因此 FB 状态准确保持 0 complete / 14 pending，而不是队列漏接。

2026-09-08 19:15 再次执行跨模拟器完整远端闭集审计，结果仍为 **12 verified / 5 waiting**、`all_checks_pass=true`。17-entry 顺序、ManiSkill/AutoMate 各 5 task、每格 36 rollout、AutoMate 12-env、scripted provenance、canonical-delta 动作合同、远端两条队列、10 个 delegation marker、工具 SHA 与本地 future queue 均未漂移；等待项仍仅由尚未完成的 checkpoint receipt 决定。

2026-09-09 09:52 paired `rgbd_gp` 训练终态 receipt 已审计 PASS：W&B `9340de3f`=`finished`、epoch 2999 / step 300000、checkpoint 617,447,254 bytes / SHA-256 `c3c64a393421a1ec9a0ae2877fa03cee50ad693f28f1da636e94f6978aeeeefd`，固定 `0.50/0.35/0.15` 环境采样比例未漂移。其 checkpoint 已成为 joint eval 新就绪项；GPU 调度则在原 232 GPU4/5 上无缝接入 paired `rgbd_gp_skill`，09:50:56 验证同一 W&B `0c2ba7a5` 从 epoch 2780 正确续训，没有申请新卡。

同一时刻，主实验补充 colored-GP seed `2026090701` 的 FurnitureBench one_leg 与 round_table 已分别完成 `0/36`、`0/36` 并通过 summary contract；队列已在 r218 GPU0 自动进入 lamp，09:51 为 round 3/12、当前 `0/9`，与服务器训练并行且不占新的服务器 GPU。main `rgbd_skill` seed `2026090701` 的恢复 run `e9e4716b` 也已由 09:50 在线审计确认推进到 epoch 2093、W&B/config/history 全 PASS。
2026-09-09 10:05 主实验补充 colored-GP seed `2026090701` 的 FurnitureBench 三任务评估全部完成：one_leg、round_table、lamp 均为 `0/36`，合计 `0/108`；三份结果均通过 low/seed0、scripted provenance、36 rollout、零 rollout error、checkpoint/config、raw RGB-D、skill/FSM、tracking 与 summary contract 门。队列已写入 `eval_queue/seed2026090701__rgbd_colored_gp.complete`，因此当前 main FB checkpoint 完成为 2/14。

10:05 后 main GP+skill seed1 已进入 ready 状态；由于 r218 GPU0 的统一互斥锁随后由 joint paired-GP FurnitureBench eval 获得，main 队列保持在 ready 等待且不占 GPU。10:34 实际运行项为 paired GP 的 round_table 36-rollout，跨模拟器 paired-GP 队列也在同一锁外等待；三条队列因此不会并发争用 r218 GPU0，也不会重复评估。

09:59 修正 future cross-simulator 队列对 paired completion receipt 新 schema 的兼容：formal receipt 使用 `checks.checkpoint_epoch/global_step`，paired resume receipt 使用顶层 `epoch/global_step` 与结构化 `checks["checkpoint.epoch"]`。ManiSkill、AutoMate runner 和闭集审计器现同时严格支持两种已知 schema，离线分别用 formal skill 与 paired GP receipt 验证 PASS。队列未在修复前生成任何错误结果；10:02 闭集审计为 14 verified / 3 waiting、`all_checks_pass=true`，paired GP 保持 ready 并等待本机 GPU 锁。

10:50 主实验补充 `rgbd_skill` seed `2026090702` 新增 completion receipt PASS：W&B `beeb5748`=`finished`，epoch2999 / step300000，checkpoint 618,553,938 bytes / SHA-256 `ce387e1e11cfc144fdb8f1b2171161592fbf2c878cc2d5a137ba4a11ab048ebf`，batch512/3000×100/low/scripted 与完整主实验 config 均通过。该 checkpoint 已进入 main FurnitureBench 队列的 ready 集，但 r218 GPU0 当前仍在完成 joint paired-GP 的 lamp 36-rollout；main 队列按同一互斥锁等待，不并发占卡、不丢失此 checkpoint。

11:03 joint paired `rgbd_gp` 的 FurnitureBench 三任务评估全部完成：one_leg、round_table、lamp 均为 `0/36`，合计 `0/108`；队列已原子写入 `future_checkpoint_queue/paired__rgbd_gp.complete`。三份结果继续执行 low/seed0、scripted annotation verify、raw saved RGB-D、checkpoint SHA、policy input、skill/FSM 与 tracking 完整性 gate，未把单任务中间态提前登记为 checkpoint complete。

paired GP 释放 r218 GPU0 互斥锁后，主实验补充 `rgbd_gp_skill` seed `2026090701` 于 11:03 自动接入 one_leg 36-rollout；11:07 已完成约 2,869/12,000 simulator steps，进程与 GPU 单实例均正常。Joint future cross-simulator 队列继续每分钟竞争同一把锁并保持 deferred，不并发覆盖 FurnitureBench eval；主实验 `rgbd_skill` seed `2026090702` 仍在 ready 队列等待后续顺序执行。

11:18 主实验补充 `rgbd_gp_skill` seed `2026090701` 的 one_leg 完成 `0/36`；summary SHA-256 为 `3af3cf10060e664e89edd4ef3790ccd0bc4f8732753b90fd6292e65cbc0c0f16`。36 rollout、low/seed0、scripted、tracking complete、policy GP+skill 输入、raw saved-image flags 与 checkpoint config gate 均通过；分步为 top-leg-pick `28/36`、top-leg-push `13/28`、leg-top-pick `0/13`，后续为 0。11:18:47 队列已在同一 GPU0 锁内自动切换到 round_table，原 one_leg PID 正常退出且只存在一个新 evaluator；cross-simulator 队列继续 deferred，不发生 GPU 争用。

11:35 同一 checkpoint 的 round_table 完成 `0/36`，summary SHA-256 为 `13f71d46f78a41faaba202a6eadb29dc8350887d81b5f02aafc87dba4bdaaf0f`；独立重跑 summary contract PASS。分步为 top-leg-push `2/36`、leg-top-pick `0/2`，后续为 0。lamp 已于 11:35:26 在同一锁和 GPU0 上自动启动，PID `2019924`；one_leg/round_table 当前累计 `0/72`，checkpoint 级 completion marker 仍须等待 lamp 完成后才写入。

11:52 lamp 完成 `0/36`，summary SHA-256 为 `0e8312b1f1f10e6f84c2118efd1af83a4fefc804d0955b67c153531155e067c0`；分步为 base-bulb-push `1/36`、bulb-base-pick `1/1`、bulb-base-place `0/1`，后续为 0，summary contract PASS。至此主实验 `rgbd_gp_skill` seed `2026090701` 的 FB 三任务均为 `0/36`、合计 `0/108`，队列于 11:52:34 原子写入 `seed2026090701__rgbd_gp_skill.complete`。随后按既定 condition 优先级，11:52:42 自动开始同 condition seed `2026090702` 的 one_leg，而不是先运行较低优先级 skill；新 PID `2060662`、单一 evaluator、checkpoint/receipt gate 已通过。cross-simulator future queue 继续因本机锁 deferred。

12:40 主实验 `rgbd_gp_skill` seed `2026090702` 的 FurnitureBench 三任务全部完成：one_leg、round_table、lamp 均为 `0/36`，合计 `0/108`；结果 SHA-256 分别为 `02e6bbd6...aa61`、`72decb7e...fd7d6`、`d98d0967...dfc9d`，三份 summary contract 均 PASS。one_leg 仅完成 top-leg-pick `1/36`、后续为 0；round_table 与 lamp 均未越过首阶段。队列于 12:40:55 原子写入 `seed2026090702__rgbd_gp_skill.complete`，因此 main FB checkpoint 级进度为 **4/14 complete**；随后自动拾取已就绪的 `rgbd_skill` seed `2026090702`，继续独占 r218 GPU0 互斥锁，joint cross-simulator 队列保持 deferred。

12:41 joint paired `rgbd_gp_skill` receipt 就绪后，其 FurnitureBench 队列先取得 r218 GPU0 互斥锁；main `rgbd_skill` seed `2026090702` 保持 ready/不占卡，cross-simulator 队列同样 deferred。paired GP+skill 的 one_leg 于约 12:57 完成 `0/36`，summary SHA-256 `2d1e4f9178560e1b980ddb155bb54470f49d15e0466387e00b73ac01129fe85c`，summary contract PASS；分步为 top-leg-pick `36/36`、top-leg-push `29/36`、leg-top-pick `5/29`、leg-top-place `0/5`，后续为 0。队列已自动切入 round_table 36 rollout；checkpoint 级 completion 仍待 round_table 与 lamp 全部通过后写入。

13:13 cross-simulator 17-checkpoint 闭集审计在 paired GP+skill receipt 加入后重跑为 `all_checks_pass=true`：**15 verified / 2 waiting**；仅剩尚未训练完成的 paired `rgbd_grasp_part` 与 `rgbd_grasp_part_colored`。paired GP+skill 的 ManiSkill/AutoMate 评估尚未实际执行，当前只表示 checkpoint receipt、任务合同、12-env AutoMate、scripted provenance、远端 delegation 与本地 future queue 映射已验证并进入 ready 集；它继续等待 r218 GPU0 的 FurnitureBench 队列释放互斥锁。

13:20 joint paired `rgbd_gp_skill` 的 round_table 完成 `0/36`，summary SHA-256 `e4c2b8cd95d972b37ff3defbf6ebe6730afeddc65ba30b8b5589cc9ddf6158c`；36-rollout、low/seed0/scripted、raw saved-image、checkpoint、tracking 与 skill/FSM summary gate 均闭合。分步条件成功率为 top-leg-push `35/36`、leg-top-pick `24/35`、leg-top-place `5/24`、leg-top-insert `5/5`、leg-top-screw `1/5`，首组装步完成 `1/36`，最终 task success `0/36`。队列随后自动启动 lamp，仍由同一 r218 GPU0 互斥锁串行执行；main skill seed2 与 cross-simulator 队列继续 ready 等待，不并发抢卡。

13:39 joint paired `rgbd_gp_skill` 的 lamp 完成 `0/36`，summary SHA-256 `e4efee4f0c0ecbd744e8fc461829195bfa9c02cb9b90e0acf1f1c5490736043a`；分步为 base-bulb-push `14/36`、bulb-base-pick `13/14`、bulb-base-place `1/13`、bulb-base-insert `1/1`、bulb-base-screw `0/1`，assembly step `0/36`。三任务至此均 `0/36`、合计 `0/108`，全部 summary gate PASS，并原子写入 `future_checkpoint_queue/paired__rgbd_gp_skill.complete`。同一 GPU0 锁在释放后立即由 main `rgbd_skill` seed `2026090702` 获取并启动 one_leg 36-rollout；cross-simulator 队列继续 deferred，未发生并发抢卡。

13:48 跨模拟器 17-checkpoint 队列从 236 权威状态重新执行完整审计，仍为 `all_checks_pass=true`、**15 verified / 2 waiting**，审计 SHA-256 `ecd89a60...72922`。两个 waiting 仅为尚未完成训练的 paired grasp-part 与 colored grasp-part；刚完成的 paired GP+skill receipt、固定任务闭集、36-rollout、AutoMate 12-env、scripted provenance、本地/远端工具 SHA、委派 marker 和远端 session 全部通过。其 ManiSkill/AutoMate 实际 rollout 继续等待当前 main FurnitureBench eval 释放同一 GPU0 互斥锁。

13:54 主实验补充 `rgbd_skill` seed `2026090702` 的 one_leg 完成 `0/36`，summary SHA-256 `c79f730c0ff0014ff341de46e641aecabc82d24d106c29b4f6897a0c349fc00e`；单项独立审计 `1/1 PASS`。分步为 top-leg-pick `1/36`、top-leg-push `1/1`、leg-top-pick `0/1`，assembly step `0/36`。队列已在同一 GPU0 锁内无空窗切换至 round_table；checkpoint 级 completion marker 仍需等待 round_table 和 lamp 均闭合后写入。

14:11 主实验补充 `rgbd_skill` seed `2026090702` 的 round_table 完成 `0/36`，summary SHA-256 `01fe6d66fdc34d750519d2e4d1d24cba573e88a6f1b31b72fe007e592edd11c1`；分步为 top-leg-push `1/36`、leg-top-pick `0/1`，其余均为 0。one_leg 与 round_table 的联合摘要审计为 **2/2 PASS**，checkpoint SHA `ce387e1...48ebf`、36 rollout、low/seed0、scripted provenance、raw-image、tracking 与 skill/FSM 合同均闭合。14:11 后 lamp 已在同一 r218 GPU0 锁内自动启动，约 12 step/s；checkpoint 级 completion 继续等待 lamp 完成。

14:28 主实验补充 `rgbd_skill` seed `2026090702` 的 lamp 完成 `0/36`，summary SHA-256 `8d2ae36e2ecbfca0ff387e1488522d934b590e0bbb043cbab16018c306d91bdb`；分步为 base-bulb-push `1/36`、bulb-base-pick `0/1`，后续均为 0。三任务均为 `0/36`、合计 `0/108`，联合摘要审计 **3/3 PASS**，队列已原子写入 `seed2026090702__rgbd_skill.complete`，main FB checkpoint 进度更新为 **5/14 complete**。GPU0 锁释放后立即由已完成训练且优先级更高的 `rgbd_colored_gp` seed `2026090702` 获取，14:29 自动启动 one_leg；cross-simulator future queue 的 tmux handle仍存活并因同一锁按分钟 deferred，没有并发覆盖。

14:45 主实验补充 `rgbd_colored_gp` seed `2026090702` 的 one_leg 完成 `0/36`，summary SHA-256 `dda66c9e7783600681dc9353348788d65243d19930dbb47220f1c9005fab8981`，单项摘要审计 **1/1 PASS**。分步为 top-leg-pick `22/36`、top-leg-push `6/22`、leg-top-pick `0/6`，后续均为 0；36 rollout、low/seed0、scripted provenance、colored-GP policy input、raw saved-image 与 checkpoint SHA gate 均闭合。队列已在同一 GPU0 锁内自动启动 round_table，约 11.7 step/s；checkpoint completion仍待后两任务。

15:02 主实验补充 `rgbd_colored_gp` seed `2026090702` 的 round_table 完成 `0/36`，summary SHA-256 `7e470a7a49eda0b02580864905136e83804b8a6e776d0ef4b690cafc05525242`；分步为 top-leg-push `3/36`、leg-top-pick `0/3`，其余均为 0。前两任务联合摘要审计 **2/2 PASS**，队列随即在同一 GPU0 锁内启动 lamp；其启动阶段约 9.3 step/s，先按持续窗口判断，不以初始单点触发重启。

15:19 主实验补充 `rgbd_colored_gp` seed `2026090702` 的 lamp 完成 `0/36`，summary SHA-256 `a9162b17ee2058bf83606f62f004aebf743474d8a6e607bb25add75800f422b5`；base-bulb-push 为 `0/36`，后续均未进入。三任务均 `0/36`、合计 `0/108`，联合摘要审计 **3/3 PASS**，队列写入 `seed2026090702__rgbd_colored_gp.complete`，main FB checkpoint 进度更新为 **6/14 complete**。main 当前其余 8 项均等待训练完成，因此释放 GPU0 锁；15:20 后 joint cross-simulator 队列成功接管，不发生空转或并发覆盖。

15:43 joint paired `rgbd_gp` 的跨模拟器评估全部闭合。ManiSkill 五任务 LiftPegUpright/PickCube/PullCube/PushCube/PlaceSphere 均 `0/36`，合计 `0/180`；AutoMate 00004/00007/00014/00015/00211 分别 `31/36`、`34/36`、`35/36`、`33/36`、`34/36`，合计 **167/180**。AutoMate aggregate 的 approach/engaged/inserted 均为 `180/180`，aligned/task-success 均为 `167/180`；五项峰值显存约 8.45–8.59 GiB。10 个结果均为 `annotation_source=scripted`、零执行错误、逐 task audit PASS，并已同步 236；本地 ManiSkill/AutoMate checkpoint completion marker 分别于 15:30/15:43 落盘。队列随后无空窗进入 paired `rgbd_gp_skill`，15:49 已完成 ManiSkill **2/5**，具体 runner/actor/client 进程树和 GPU0 均在运行。15:48 重新执行包含 236 session、delegation 与工具 hash 的 17-entry 闭集审计，仍为 `all_checks_pass=true`、15 verified training receipts / 2 waiting，SHA-256 `7502865b41e698e48c692dbfc3335009cc6be6334466988540ace3de95458a1d`；该 receipt 计数与实际 eval completion 分开登记。

16:06 joint paired `rgbd_gp_skill` 的跨模拟器评估全部闭合。ManiSkill 五任务均 `0/36`、合计 `0/180`；AutoMate 00004/00007/00014/00015/00211 分别 `31/36`、`33/36`、`35/36`、`32/36`、`34/36`，合计 **165/180**。AutoMate aggregate 的 approach/engaged/inserted 均为 `180/180`，aligned/task-success 均为 `165/180`；十份结果的 `annotation_source` 均为 `scripted`，共 360 rollout、零执行错误，ManiSkill 与 AutoMate completion marker 分别于 15:53:49、16:06:24 落盘。16:11 重跑远端 17-entry 闭集审计仍为 `all_checks_pass=true`、15 verified / 2 waiting，SHA-256 `c15c810b3e9ae4b1e742d2bc396b6b30a3521b1e1fae1da19bc17fbd1e74ebb3`；当前只剩尚未产生训练 completion receipt 的 paired grasp-part 与 colored grasp-part，两个本机监督 tmux 均存活但不占用 GPU 等待。同期 14-run 训练到评估映射审计也继续 PASS。

18:10 对当前已完成的主实验补充 FurnitureBench 结果执行独立全量审计：6 个 checkpoint 各有 one_leg、round_table、lamp 三项，每项严格 36 rollout，共 **18 份 summary / 648 rollout**；`18/18 PASS`、0 failed、6 个 checkpoint SHA 互异且各自三任务内部一致。六个 checkpoint 的三任务成功数均为 `0/108`，分步指标均已存在并通过结构审计；结果保留原值，不以零成功替代为缺失。审计产物 `logs/main-supplement-0906/eval_audit/latest.json`，SHA-256 `5eed3218c4c910c4a016b49ec05c5e35ef81b1dc6843b41a22c01b462a77d706`；余下 8/14 仅等待对应训练 checkpoint 完成后由同一 watcher 自动接续。

18:27–18:29 再次从实际 tmux handle、训练 registry、eval queue 和 236 远端执行会话重跑两套闭集审计。主实验 14-run training→FB eval 映射 `all_checks_pass=true`；已终止的三个前驱 session 均有有效 completion receipt，其余 required session `dead=0`，快照 `training_eval_mapping_audit_20260909_182733.json`，SHA-256 `6a8210b931f6f562d1af4b4fdf02a89868b68c117a298ab403320327738d7a92`。Joint 跨模拟器 17-entry 审计同样 `all_checks_pass=true`、15 verified / 2 waiting；waiting 仍精确为尚未完成训练的 paired grasp-part 与 paired colored grasp-part，最新审计 SHA-256 `987bacd7eb970be6bb470e27a4f2d627015975382510cc2206a75bda8069266a`。两项均为真实会话与远端状态复核，不以静态队列表代替运行证据。

21:23 joint paired `rgbd_grasp_part_colored` 的 FurnitureBench round_table 完成 `0/36`，summary SHA-256 为 `bbe561d46965c13c75efbc3ee63024fdc1a0528b790e8ab52becbf130705bebf`。分步为 top-leg-push `34/36`、leg-top-pick `8/34`、leg-top-place `0/8`，后续均为 0；tracking 36/36 complete，eval 为 low/seed0、`annotation_source=scripted`，保存的策略输入与原始图像合同均通过。加入该结果后，formal/paired/batch256 的 FurnitureBench 全量摘要审计为 **47/47 PASS、0 failed**。队列已在同一 r218 GPU0 互斥锁内自动切换到 lamp 36 rollout；checkpoint completion marker 仍等待 lamp 通过后写入，cross-simulator 队列继续安全 deferred。

21:44 joint paired `rgbd_grasp_part_colored` 的 FurnitureBench lamp 完成 `0/36`，summary SHA-256 为 `91f3f23371e51139a0fcda01e8c451a850c222d66b7b46ab631a46d10a81bd53`。分步为 base-bulb-push `22/36`、bulb-base-pick `16/22`、bulb-base-place `0/16`，后续均为 0；tracking 36/36 complete，low/seed0/scripted 及策略输入、原始图像合同全部通过。至此该 checkpoint 的 one_leg/round_table/lamp 均 `0/36`、合计 `0/108`，队列于 21:44:04 原子写入 `paired__rgbd_grasp_part_colored.complete`；joint FurnitureBench 全量审计更新为 **48/48 PASS、0 failed**。锁释放后 cross-simulator 队列于 21:44:43 实际启动该 checkpoint 的 ManiSkill，首项 LiftPegUpright 21:46 完成 `0/36`、36 条均零执行错误并写入本地 `.complete`/远端 `.remote-sync`，随后自动进入 PickCube；不再是仅有 receipt 的 ready 状态。

22:07–22:12 joint paired `rgbd_grasp_part_colored` 的跨模拟器评估全部闭合。ManiSkill 的 LiftPegUpright/PickCube/PullCube/PushCube/PlaceSphere 分别为 `0/36`、`0/36`、`0/36`、`1/36`、`0/36`，合计 **1/180**；AutoMate 00004/00007/00014/00015/00211 分别为 `30/36`、`34/36`、`36/36`、`30/36`、`34/36`，合计 **164/180**。AutoMate 五项均为 12 env × 3 batch、`training_2x_sbc`，aggregate approach/engaged/inserted 均 `180/180`，aligned/task success 均 `164/180`；ManiSkill 与 AutoMate 共 360 rollout，全部 `annotation_source=scripted`、零执行错误。十个 task 均通过 runner audit 并写入本地 `.complete` 与远端 `.remote-sync`，checkpoint 级 completion marker 分别为 21:54:48 和 22:07:22。随后重跑 17-checkpoint 远端闭集审计为 **16 verified / 1 waiting、all checks PASS**，仅剩尚在等待 sim400 后恢复的 paired grasp-part；最新审计 SHA-256 `9d7cc1742ca7334110555983452b0e4d3ce10b1e904612debc56a2fec8eb3792`。

22:15–22:16 重跑主实验 14-run training→FB eval 映射审计时发现一项监督规则陈旧：main `rgbd_skill` seed1 已有 `all_checks_pass=true` 的 completion receipt 和已完成 FB 3×36，但旧审计仍要求其一次性 resume session 永久存在，因 session 正常退出而误报 `required_sessions_present=false`。本地 ignored 审计器已将该 session 纳入 terminal-session receipt gate：只有 completion receipt 有效才允许 session 缺席；训练、评估进程与远程仓库均未改动。`py_compile` PASS，脚本 SHA-256 `23812eb6c502d26c058b24b67fc60ce7c91070e147c5a6f7c890378fd90492ba`；重跑后 14/14 registry、14/14 eval mapping、10/10 successor claim、6/6 terminal receipt 全部通过，missing/dead sessions 均为空，审计 SHA-256 `5dbf04510fd8062f4fa9f97296106199b52cf22fb4bd4ca6c2609af038281e46`。

22:20 paired colored-grasp 跨模拟器任务退出后的本机资源清理已复核：r218 `nvidia-smi` 无 compute process，GPU0 仅 658 MiB 基础占用、11,250 MiB free；joint FB、joint cross-simulator、main FB 和远端结果归档四个持久 tmux pane 均 `dead=0`。因此不存在残留 actor/client 持有显存，也没有重复启动评估；三个队列现均精确等待各自尚未完成训练的 checkpoint。

22:42–22:43 从当前 tmux handle、14-run registry/FB queue、终态 receipts、successor claims 与 236 权威跨模拟器状态重新执行两套闭集审计。主实验训练→FB eval 映射仍为 14/14 registry、14/14 queue，missing/dead sessions 均为空且 `all_checks_pass=true`；快照 `training_eval_mapping_audit_20260909_224230.json`，SHA-256 `d5af4a515981ca65306fe91e6fea00b3d6c737106cd140a76685f2c8a47dda43`。Joint 跨模拟器审计为 **16 verified / 1 waiting / all PASS**，唯一 waiting 仍是 paired grasp-part 的训练 completion receipt；最新审计 SHA-256 `55c8eef3434b7481c6bf2940cc7dbd37be082cfb0a12b926d97f27d58e35d648`。这两项均使用实时会话和权威 receipt，而非沿用先前快照；当前没有漏接 checkpoint 或重复评估。

23:23 对已完成的主实验补充 FurnitureBench 结果重做全量闭集审计，将稍后完成的 `rgbd_skill` seed `2026090701` 三任务纳入权威汇总。当前已完成 **7 checkpoint × 3 task × 36 rollout = 21 份 summary / 756 rollout**，结果 **21/21 PASS、0 failed**；每份的 low/seed0、`annotation_source=scripted`、checkpoint SHA、policy input、raw-image、tracking、分步指标与 36-rollout 合同均通过。权威产物 `logs/main-supplement-0906/eval_audit/latest.json`，SHA-256 `4bbbb97749be318c62390d47773bc77dbd8ff374332ba9abc6448fc78219274f`。其余 7/14 checkpoint 精确等待尚未完成的训练；r218 GPU0 当前无残留 compute 进程，两条 FB queue 均有每分钟 waiting 心跳，不会漏接或并发重复评估。

23:24 使用当前 tmux panes、training registry、eval queue、terminal receipts 和 successor claims 再次重跑 14-run 训练→FB eval 映射审计：**14/14 registry、14/14 queue、missing/dead sessions 均为空、all checks PASS**。快照 `logs/main-supplement-0906/eval_queue/training_eval_mapping_audit_20260909_232426.json`，SHA-256 `093d21a2a3a36fb1cfa180b0fc47026e2dc764463033a315719d762a72c88da0`。

23:26 重新读取 236 权威 receipt、远程 queue/session、r218 delegation marker 和本地 runner hash 后，joint 跨模拟器 17-checkpoint 闭集仍为 **16 verified / 1 waiting / all checks PASS**。唯一 waiting 精确为 paired `rgbd_grasp_part`，它仍等 sim400 训练 completion receipt 后恢复；未发现遗漏、重复或错误状态。最新审计 `logs/joint-eval-0906/crosssim_queue_audit/latest.json`，SHA-256 `dc76d048eb86bbfb22c1f144a07ab615db51c91144b2591e830a1a8b8383db38`。

2026-09-10 00:43 从宿主真实 tmux/SSH 视图重跑主实验训练到评估映射审计：14/14 training registry、14/14 eval queue、10/10 successor claim 和 6/6 terminal-session receipt 全部闭合，missing/dead sessions 均为空，`all_checks_pass=true`。固定快照 `logs/main-supplement-0906/eval_queue/training_eval_mapping_audit_20260910_004346.json`，SHA-256 `613bfc2b4f52cb3ca436e9222bbfd95e6ee1497fddbd08f6fa90dbb3061b620e`；当前等待项均由尚未完成的训练决定，不存在 watcher 漏接或已完成训练未进入评估队列。

2026-09-10 01:13 复核 r218 的实际 GPU 与评估句柄：GPU0 无 compute PID，仅 658 MiB 基础占用；main FurnitureBench 队列按分钟心跳精确为 `pending=7`，joint future checkpoint 队列为 `pending=1`（paired grasp）。`rr_main0906_eval_future_checkpoints_fb36_r218`、`rr_joint0906_eval_future_checkpoints_fb36_r218`、`rr_joint0908_future_crosssim_r218`、236 跨模拟器监督与归档五个 pane 均 `dead=0`。因此当前本机空闲是因为没有新的训练 completion receipt，而不是 evaluator 残留、GPU 锁泄漏或 watcher 退出；新 checkpoint 到达后仍会自动串行接入。

2026-09-10 02:02–02:04 再次从真实 tmux pane 核验评估接力：main FB queue 按分钟保持 `pending=7`，joint FB 与 cross-simulator future queue 均保持 `pending=1`，四个本机 watcher/归档 pane 全部 `dead=0`；236 归档监督器也持续返回 ManiSkill/AutoMate completion marker 尚未闭合，状态与唯一缺失的 paired grasp 训练 receipt 一致。与此同时 joint 数据 inventory 仍精确为 240 上受 resume owner 保护的 **3 个 `data.mdb` / 109,792,104,448 bytes**，其余节点与 NAS resume staging 为 0。故 evaluator、结果同步和数据清理链路均未失联；它们在等待真实 checkpoint，不会提前删除 paired-grasp 输入或重复启动 rollout。

2026-09-10 03:03–03:05 使用当前 tmux panes、14-run registry、eval queue、终态 receipts、successor claims 与 236 权威远端状态重跑两套闭集审计。主实验训练→FB eval 映射为 **14/14 registry、14/14 queue、10/10 claim handoff、6/6 terminal receipt**，missing/dead sessions 均为空、`all_checks_pass=true`；固定快照 `training_eval_mapping_audit_20260910_030331.json`，SHA-256 `b3610e8a14316a08e35f406a593972adf51ed5289ccbf3c9da257d5f2df1aff7`。Joint 跨模拟器审计为 **16 verified / 1 waiting / all PASS**，唯一 waiting 精确为 paired `rgbd_grasp_part`；236 两个长期 queue session 均 live，远端工具 hash、r218 delegation 与任务/36-rollout/AutoMate 12-env/scripted 合同全部闭合，最新审计 SHA-256 `b792c998a5aafdb3c70e04b6be6f0a7dce86ae2268da74dbc10ab8469ced5877`。当前不存在漏接、重复评估或数据提前清理。

2026-09-10 13:25–13:33：paired `rgbd_grasp_part` 的前置 sim400 已按用户授权暂停并保留可恢复 checkpoint（epoch4579/global_step458000，SHA-256=`0117d4ab625954de89e872a7dab5f690e84122418d27dff02c6ace79c87b657e`），因此原本“等待 sim400 completion”更新为“等待 sim400 pause receipt + 240 GPU6/7 安全释放”。新的 240 tmux waiter 已启动但未执行 paired resume；当前 GPU6/7 仍由外部 `hjz` 进程占用，避免 OOM/覆盖。Joint eval 审计维持 **16 verified / 1 waiting**，该 waiting 仅为 paired grasp-part，训练恢复并完成后才会进入 FB/ManiSkill/AutoMate 评估队列。

2026-09-10 13:10 当前总览：主实验补充训练 14 个 run 中 **7 个完成、7 个运行**；W&B 13:08 快照显示所有 14/14 `all_checks_pass=true`、无 bad state。已完成的是 `rgbd_colored_gp`×2、`rgbd_gp_skill`×2、`rgbd_skill`×2、`rgbd` seed2；运行中为 `rgbd` seed1、`rgbd_grasp_part`×2、`rgbd_grasp_part_colored`×2、`rgb`×2，当前 ETA 约从 9 月 10 日 19:37 到 9 月 12 日 03:47。主实验 FB 队列已完成 7/14 checkpoint，即 21/21 summary、756 rollout，全部 contract/audit PASS；其余 7 项严格等待 training completion receipt，不漏评、不抢占 GPU。已有 `rgbd_gp` 三 seed 结果继续复用，不重复训练。

Joint eval 当前为：formal 8/8、batch-256 对照 2/2 的 FB/ManiSkill/AutoMate 均闭合；paired 7 个中 6 个完成全部跨模拟器评估，唯一等待为 `rgbd_grasp_part`（等 sim400 完成后 resume）。因此 joint 跨模拟器审计为 **16 verified / 1 waiting / all checks PASS**；FurnitureBench 当前 16 个 checkpoint 的 48 份 summary 全部 PASS。主实验补充目前只闭合 FB，ManiSkill/AutoMate 仍按训练完成 receipt 进入后续队列。

2026-09-10 13:16 资源接力复核：主补充 14-run W&B 仍为 `launched=14/14`、`audit_passed=14/14`、`finished=7/14`、`bad_states=none`；新增训练没有可安全放置的双卡，故保持现有 lanes 不变。`sim400` speed monitor 最新为 epoch 4579/5000、60.573 s/epoch、预计 20:19:49 完成，GPU6/7 低余量但无 OOM。paired `rgbd_grasp_part` 的本地 supervisor lock 被占用，重复启动返回 73，未清理锁或重复提交；待其 prerequisite receipt 到达后按原 claim/config 自动接力。

2026-09-11 01:08 最新资源与任务决策：用户撤销 `sim400`，因此不再恢复、不再把它计入待完成训练；W&B `d4f94372` 当前为旧暂停后的 `crashed` 状态（约 epoch4582），可恢复 checkpoint 保留为 epoch4579/global_step458000，SHA-256=`0117d4ab625954de89e872a7dab5f690e84122418d27dff02c6ace79c87b657e`，NAS 已写入 `cancelled.json` 且 `resume_prohibited=true`。236 上只属于我方的 `rgbd_grasp_part` paired waiter 已停止，未生成 `.resume-started`、未启动 paired rank；paired checkpoint epoch1689/global_step169000 与数据仍保留，等待新的明确调度。主实验补充 W&B 当前为 **9/14 finished、4/14 running、1/14 paused/crashed**：finished=`rgbd_colored_gp`×2、`rgbd_gp_skill`×2、`rgbd_skill`×2、`rgbd` seed2、`rgb` seed1、`rgbd_grasp_part_colored` seed2；running=`rgbd` seed1（232 GPU0/2，W&B `f0e51eab`，epoch1835）、`rgbd_grasp_part` seed1（228 GPU2/4，`8onl8qsx`，epoch1268）、`rgbd_grasp_part_colored` seed1（232 GPU1/3，`9bcdb552`，epoch2303）、`rgb` seed2（228 GPU5/7，`76ba6219`，epoch1613）；paused/crashed=`rgbd_grasp_part` seed2（236 GPU2/3，W&B `16006007`，epoch1649，checkpoint SHA=`0a72dca8c1ad141b73edd82845e8796ed16fca7eb23fd54f3adbc4adaea7969d`）。四个 running lane 均有对应 `hy` DDP rank、显存约16.7–17.3 GiB、当前无 OOM/NCCL/非有限 loss 证据，未被他人挤掉。实时盘点中 236/240/230/238/243 的候选卡均有外部 owner 或共享任务，232 其余卡亦有外部进程；没有安全的空闲双卡可直接物理 reservation，因此不覆盖他人。已在 NAS 登记明早 real-sim 混训的最高优先级资源等待策略：只在完整双卡无 compute PID、显存/磁盘 gate 通过时建立 reservation；当前 active run 保持不动，完成 run 的空闲卡若被外部接管不强行夺回。

2026-09-11 15:07–15:40 资源迁移与恢复：暂停的主实验补充 `rgbd_grasp_part` seed `2026090702` 原卡 236 GPU2/3 无安全空闲窗口，改迁至 4090_232 GPU0/2。236→232 通过 10GbE 直连推送唯一所需 FurnitureBench LMDB，实际约 277 MB/s；目标 `data.mdb` 为 38,270,693,376 bytes，SHA-256=`13758e1f90a3ecd1691b9ebb85f32509be5b681acb1a4e5ec6e25b2e735ba7b2`，32-episode validator 为 `episodes_checked=32, frames_checked=96, variable_shapes={}`，placement marker 为 `/home/hy/rr-main-supplement-data/rgbd-grasp-part/.condition-placement-ready`。232 GPU0/2 启动前仅有 Xorg、无 compute PID；我方 exact reservation PID 为 3275373/3275861，未覆盖外部进程。第一次启动在 optimizer 前被 fail-closed 拒绝，原因是 Hydra 将纯数字 W&B ID `16006007` 解析为整数；未写入训练步、未改变原 checkpoint。修正为字符串 override 后，tmux=`rr_main0906_resume_seed2026090702_b512_rgbd_grasp_part_gpu02_v2` 于 15:32 启动，W&B `16006007` online resume、代码 `cc10423b78229de2cc7d89c69d33d61d4aa2c185`、batch512/3000×100/low/scripted 配置与原 run 一致；15:39 已通过 `.training-started`，从 checkpoint epoch1649 恢复到 `start_epoch=1650`，epoch1650/1651 的 `TRAIN_TIMING` 分别约 42.99/38.46 s、optimizer 2.33/2.60 step/s，loss finite，GPU0/2 各约17.3 GiB、97–99% 利用率。预计剩余约1350 epoch，按 38–45 s/epoch 暂估约14–17小时；继续实时检查速度、W&B online history、checkpoint freshness、OOM/NCCL 与外部 owner，不恢复已取消的 sim400 或 paired 任务。

2026-09-11 15:45 现场复核：W&B `16006007` 已保持 `running` 并推进到 epoch1659；最近 5 个 epoch 稳定约38.3–38.5 s/epoch、约2.61 optimizer step/s，loss finite。232 GPU0/2 各约17.3 GiB、99%利用率，进程树仅该恢复任务；W&B `f0e51eab`（main rgbd seed1）与 `76ba6219`（main RGB seed2）已正常 `finished`，`8onl8qsx`（main grasp-part seed1）仍 `running`。228、236 及其余候选机未对外部 owner 做任何终止或覆盖；当前没有 OOM/NCCL/非有限 loss 证据。

2026-09-11 17:05–17:12 主实验补充训练 receipt 与 eval 队列补齐：`rgbd` seed `2026090701`、`rgb` seed `2026090702`、`rgbd_grasp_part_colored` seed `2026090701` 三条已完成训练补写 completion receipt，三份均通过 checkpoint epoch2999/global_step300000、config hash、batch512、low/scripted、W&B finished 与 checkpoint SHA gate；receipt 数量从 9/14 增至 **12/14**。当前未完成训练只剩 `rgbd_grasp_part` 两个 seed：228 GPU2/4 的 `8onl8qsx` 正在 epoch约2451、约52 s/epoch；232 GPU0/2 的 `16006007` 正在 epoch约1793、约38–39 s/epoch。main FB watcher 已根据新 host 映射继续接入，当前在 r218 GPU0 串行执行 `rgbd` seed `2026090701` one_leg 36-rollout（约15 simulator step/s）；后续会按队列自动执行新增 ready checkpoint。17:01 发现 watcher 已开始该 one_leg 后进行了重载，导致同一 evaluation item 从头重跑一次；当前没有重复 summary marker，也没有影响训练或 checkpoint。新增 232 自动 completion supervisor 与 228 monitor/posthoc-audit watcher，均只管理我方 run；不恢复 sim400，不启动 paired grasp。

2026-09-11 17:16 主实验补充 `rgbd` seed `2026090701` 的 FurnitureBench one_leg 已完成 `0/36`，summary SHA-256=`2bc054a71e828d9abe5f39b3f3010089e66676a72f90e5a8d479427c9c324bbd`；low/seed0、`annotation_source=scripted`、tracking complete、checkpoint gate 与 queue 内置 summary contract 均通过。分步为 top-leg-pick `22/36`、top-leg-push `6/22`、leg-top-pick `0/6`，assembly step `0/36`。watcher 已在同一 r218 GPU0 锁内自动进入 round_table 36-rollout；checkpoint 级 marker 等 round_table 与 lamp 完成后再写入。

2026-09-11 17:29 14-run training→FB eval 映射审计已同步到当前权威布局（228 grasp seed1、232 grasp seed2、228 RGB seed2）并恢复 PASS：registry 14/14、queue 14/14、required live/terminal receipt gate 均闭合，missing/dead session 为空；快照 `logs/main-supplement-0906/eval_queue/training_eval_mapping_audit_20260911_172903.json`，SHA-256=`598b111229533c48d89cbe4807dd9f94453f14338ed168d73b2b2de7051025e8`。当前 `rgbd` seed `2026090701` round_table 正在 r218 GPU0 执行，约 78% 进度、单 evaluator；两个剩余训练仍为 228 GPU2/4 的 `8onl8qsx` 与 232 GPU0/2 的 `16006007`，均有 W&B running 与本地/远端 monitor。

2026-09-11 17:34 主实验补充 `rgbd` seed `2026090701` 的 round_table 已完成 `0/36`，summary SHA-256=`e11750996222f249986a7612b0fdc0e37b5be785ce7e29915855c0be7050e798`；summary contract PASS、low/seed0、`annotation_source=scripted`、tracking complete。分步为 top-leg-push `3/36`、leg-top-pick `0/3`，后续均为 0；assembly top-leg `0/36`、leg-base `0/0`。watcher 已在同一 r218 GPU0 锁内进入 lamp；checkpoint 级 marker 仍等待 lamp 完成。

2026-09-11 19:34 主实验补充 FB eval 已把当前 **12/14** 个有 completion receipt 的 checkpoint 全部跑完，队列进入 `pending=2`，仅等待 `rgbd_grasp_part` 两个 seed 的训练完成 receipt。独立全量 summary 审计覆盖 12 checkpoint × 3 task × 36 rollout = **36 份 summary / 1296 rollout**，`all_checks_pass=true`、0 failures；产物 `logs/main-supplement-0906/eval_audit/latest.json`，SHA-256=`aaf51a2cdf91d7b8ed34379a82114b613f2938631568e876dcd74f1bddec0596`。当前已完成 checkpoint 的 FB 总成功数：`rgb` seed1=`43/108`、`rgb` seed2=`38/108`，其余已完成 condition（`rgbd`、`rgbd_skill`、`rgbd_gp_skill`、`rgbd_colored_gp`、`rgbd_grasp_part_colored`）均为 `0/108`。两个剩余训练保持 running：228 GPU2/4 `8onl8qsx` 约 epoch2614、约53 s/epoch，232 GPU0/2 `16006007` 约 epoch2014、约38.4 s/epoch；GPU owner 检查显示未覆盖外部任务，外部高占用仅在 228 GPU1/6 与 232 GPU1/3/4/5/6/7。

2026-09-11 19:36–19:37 verified wait：main FB queue 继续 `pending=2`，completion receipt 仍为 12/14；228 `8onl8qsx` 推进到 epoch2618 且 live=1，232 `16006007` 推进到 epoch2019 且 live=1。Joint FB future queue 与 ManiSkill/AutoMate future queue 均为 `pending=1`，仅等 paired grasp-part；236 远端 cross-sim monitor live。240 复核未发现 `sim400`、paired grasp 或 `b00fdcaf` 训练进程，说明 sim400 取消后没有被误恢复；240 GPU6/7 当前仍有其它占用，继续不启动新任务、不覆盖外部进程。

2026-09-11 19:39 磁盘与接力门复核：228 `/tmp` 所在 NVMe 可用约138 GiB，232 根盘可用约137 GiB，NAS 可用约18 TiB，当前没有 checkpoint/eval 写盘阻塞。两条 grasp-part 训练与所有本机 supervisor/watcher 继续 live；未启动新任务，未覆盖外部 owner。

2026-09-11 19:45 训练轮询：`8onl8qsx`（228 GPU2/4）推进到 epoch约2628，`16006007`（232 GPU0/2）推进到 epoch约2033；两条 `TRAIN_TIMING` 均持续、loss/吞吐正常，无 OOM/Traceback/CUDA/NCCL error。FB eval 保持等待两个 completion receipt，当前没有 evaluator 进程占用 r218 GPU0。

### A.8 2026-09-12 当前结果闭集汇总

本节以当前本地 JSON、completion marker 和 cross-simulator audit 为准，覆盖此前表格中仍为 `pending` 的部分，避免把旧的 9 月 9 日快照当成当前状态。

### 训练状态纠正

| 工作流 | 当前训练结论 |
|---|---|
| Joint formal | 8/8 完成；所有 formal checkpoint 均 epoch 2999 / step 300000、W&B finished、completion audit PASS |
| Joint paired | 6/7 完成；唯一未完成的是 `rgbd_grasp_part`，它因旧 sim400 被取消而暂停，保留 epoch 1689 resume checkpoint。**未完成项不是 `rgbd_gp`**；formal `rgbd_gp`、paired `rgbd_gp` 和 batch-256 `rgbd_gp` 都已完成 |
| Joint batch-256 对照 | 2/2 完成；仅作对照，不计正式 8-condition 主结果 |
| Main supplement | 14/14 新训练完成，7 个新增 condition 各 2 个 seed；已有 `rgbd_gp` 三个 seed 不重复训练 |

正式 condition 总数是 8；“7”只表示 main supplement 需要新增训练的 condition 数。

### Joint FurnitureBench eval

每个 checkpoint 为 one_leg、round_table、lamp 各 36 rollouts。当前本地已闭合 16 个 checkpoint：formal 8、paired 6、batch-256 2，共 `16×3×36=1,728` 条 FB rollout；paired `rgbd_grasp_part` 仍等待训练终态。

| 类别 | condition | one_leg | round_table | lamp | FB 合计 | 状态 |
|---|---|---:|---:|---:|---:|---|
| formal | `rgb` | 33/36 | 14/36 | 3/36 | 50/108 | complete |
| formal | 其余 7 个 condition | 各 0/36 | 各 0/36 | 各 0/36 | 各 0/108 | complete |
| paired | `rgb` | 33/36 | 16/36 | 6/36 | 55/108 | complete |
| paired | `rgbd`、`rgbd_colored_gp`、`rgbd_gp`、`rgbd_gp_skill`、`rgbd_grasp_part_colored` | 各 0/36 | 各 0/36 | 各 0/36 | 各 0/108 | complete |
| batch-256 | `rgbd_colored_gp`、`rgbd_gp` | 各 0/36 | 各 0/36 | 各 0/36 | 各 0/108 | complete |
| paired | `rgbd_grasp_part` | — | — | — | — | waiting：训练暂停，无终态 checkpoint |

Joint cross-simulator audit `logs/joint-eval-0906/crosssim_queue_audit/latest.json` 当前为 `16 verified / 1 waiting / all_checks_pass=true`。已 verified 的 16 个 checkpoint 均完成 ManiSkill 5×36 和 AutoMate 5×36；唯一 waiting 仍是 paired `rgbd_grasp_part`。

### Main supplement FurnitureBench eval

当前已闭合 12 个 checkpoint，即 `12×3×36=1,296` 条 rollout、36 个 summary，全部通过 summary contract/audit。剩余两个 checkpoint 已有训练 receipt，正在由 r218 GPU0 串行处理：seed `2026090701` 的 `rgbd_grasp_part` 已完成 one_leg，随后继续 round_table/lamp；seed `2026090702` 排队等待同一锁。

| condition | seed 2026090701 | seed 2026090702 | 当前 FB 状态 |
|---|---:|---:|---|
| `rgb` | 43/108 | 38/108 | complete |
| `rgbd` | 0/108 | 0/108 | complete |
| `rgbd_colored_gp` | 0/108 | 0/108 | complete |
| `rgbd_gp_skill` | 0/108 | 0/108 | complete |
| `rgbd_skill` | 0/108 | 0/108 | complete |
| `rgbd_grasp_part_colored` | 0/108 | 0/108 | complete |
| `rgbd_grasp_part` | 0/108（one_leg 已完成，后两 task 运行中） | — | active/queued |

`rgbd_gp` 的三个旧 seed 不在 14-entry 队列中，继续复用既有结果：one_leg `82.41±4.24%`、round_table `41.67±12.11%`、lamp `33.33±7.35%`、macro `52.47±4.66%`。

### Main 三-seed 统计口径

所有 14 个新训练 checkpoint 已完成训练，但除 `rgbd_gp` 外的正式三 seed mean±sample std 还不能在当前报告中写成最终数字：当前本地闭集已核对的是两个新增 seed 的 JSON，旧 seed 的逐 task 原始 summary 没有和 0906 新 eval JSON 放在同一闭集目录；同时最后两个新增 checkpoint 仍在串行评估。当前先登记逐 seed C/R，待最后两项完成并导入旧 seed 原始 summary 后，再按同协议、同任务、同 36-rollout 合并三 seed。

权威产物：`logs/main-supplement-0906/eval/`、`logs/main-supplement-0906/eval_queue/*.complete`、`logs/main-supplement-0906/eval_audit/latest.json`、`logs/joint-eval-0906/{formal,paired,batch256}/`、`logs/joint-eval-0906/crosssim_queue_audit/latest.json`。

### 2026-09-12 15:30 显存互斥暂停

`0/108` 的含义是成功数/总 rollout 数（3 个任务×36 次），不是完成进度；该 checkpoint 的 FB eval 已完成但成功率为 0%。本机 3060 正在运行 VLM+DiT eval（GPU0 约 3.4 GiB），因此已暂停本项目的 `rr_main0906_eval_future_checkpoints_fb36_r218` 队列，保留已写入的 summary 并等待 VLM+DiT 结束后断点续跑。未终止或覆盖 VLM 进程；恢复前再次检查 `nvidia-smi`，确保 GPU 显存互斥。

### 2026-09-12 15:50 condition 输入审计

已对现有 main supplement summary 的 checkpoint/config/命令做逐 condition 审计：两组 seed 的 `rgb` 均为 `observation_type=image`；其余条件均为 `observation_type=rgbd`，并按 condition 恢复了对应的 guidance/grasp-part/colored/skill-one-hot flags。每条命令都使用对应 condition 的 `actor_chkpt_last.pt`、`--randomness low`、`--annotation-source scripted`、`--save-depth-image`；summary contract gate 全部通过。RGBD actor 的代码还会在缺少 `depth_image1/2` 时直接报错，因此当前 `0/108` 不是 eval condition 串错或缺 depth 后静默降级。

当前证据显示：失败集中在 RGBD policy 的执行质量（例如 one_leg 已完成的 seed1 中，各 RGBD 条件通常只能完成前置 pick/push，均在后续 leg-top 阶段归零），而不是输入条件映射错误。VLM+DiT 结束后先保持显存互斥，再用一个 RGBD checkpoint 做单次受控 smoke rollout，确认实际 RGB-D 输入 contract 和首步动作；在此之前不把 0/108 改写成最终模型质量结论。

### 2026-09-12 16:32 main eval 待办校正

按当前 marker 和 task summary 重新核对，main supplement 新 checkpoint eval 为 **12/14** 闭合：

- 已闭合 12 个：`rgb`、`rgbd`、`rgbd_colored_gp`、`rgbd_gp_skill`、`rgbd_skill`、`rgbd_grasp_part_colored` 各两个 seed，均完成 3 task×36。
- 待完成 2 个：`rgbd_grasp_part` seed `2026090701` 只有 `one_leg=0/36`、`round_table=0/36`，`lamp` 尚未完成；seed `2026090702` 三个 task 尚未开始。
- 3060 GPU0 仍由 VLM+DiT eval 占用约 5.5 GiB，main 队列由 `rr_main0906_eval_resume_guard_r218` 等待显存互斥。

所以“main 3-seed eval 已完成”目前只对 `rgbd_gp` 成立（复用已有三 seed 结果）。其余 condition 需要先完成上述两个 checkpoint，再导入同协议的历史 seed 原始 summary，才能形成最终 mean±std。

### 2026-09-12 17:01 资源门复核

用户侧已认为 VLM+DiT eval 退出，但当前权威进程检查仍发现两个
`--annotation-source vlm` evaluator（PID 45648、194202）占用 r218 GPU0 合计约
5.7 GiB，故 main eval guard 尚未恢复。不得仅按用户描述启动 RGB-D smoke 或 main
queue；待两个 PID 消失且 `nvidia-smi --query-compute-apps` 清空后，guard 才会自动
恢复。ModelScope real-sim supervisor 已完成本地 real/sim 数据传输并进入
`waiting_gpu_pair gpu=0,2`，尚未启动训练。

17:11 轮询显示 VLM+DiT 队列仍在切换任务（当前 `rgbd_gp_skill/lamp` 与
`rgbd_colored_gp/round_table` evaluator），GPU0 仍有两个 CUDA worker；main guard
保持等待，该队列未被本项目中断。

### 2026-09-12 20:10 评估恢复与资源轮询

VLM+DiT 两个 evaluator 已退出；显存互斥门通过，`rr_main0906_eval_future_checkpoints_fb36_r218`
已自动恢复主实验 eval。当前 r218 GPU0 正在串行评估
`seed2026090702/rgbd_grasp_part/one_leg`，进度约 54%（6464/12000 env steps，约
12.9 step/s），显存约 2.6 GiB；未与其他本机 CUDA 任务重叠。该 task summary 尚未写入终态，完成后队列继续
`round_table`、`lamp`；seed2026090701 的该 condition 三个 task 已全部闭合。

4090 全局轮询发现并归档了一个过期的自有占位 `230 GPU2,3`（两卡已分别被
外部用户进程占用，无本实验进程），归档路径为
`logs/real-sim-modelscope-0912/cluster-reservation/stale_claims_20260912_201044/`；
没有终止或覆盖外部任务。ModelScope real-sim supervisor 仍在 232 的 GPU0/2
安全双卡门等待，训练尚未启动。

### 2026-09-12 20:12 轮询更新

主实验 eval 队列已完成 `seed2026090701/rgbd_grasp_part` 的三个任务，当前闭合
数为 **13/14**；唯一剩余 checkpoint 是 `seed2026090702/rgbd_grasp_part`，正在
完成 `one_leg`（约 71% env steps，3060 GPU0 约 2.6 GiB），随后按队列继续
`round_table`、`lamp`。当前没有启动额外 smoke，避免与正在运行的 eval 重叠。

20:38 复核：`round_table` 约 10358/12000 env steps（约 6.7 step/s，3060 GPU0
约 3.5 GiB），进程仍在推进且无 OOM；闭合数仍为 13/14。

20:41 复核：`round_table` 已完成，队列自动切换至最后的
`seed2026090702/rgbd_grasp_part/lamp`；当前仍为单进程 GPU0 串行 eval，未启动
额外任务，闭合数待 lamp 终态后更新为 14/14。

20:43 复核：`lamp` 已运行至约 813/12000 env steps（约 9.25 step/s，GPU0 约
4.0 GiB），预计还需约 20 分钟；进程健康、无 OOM，4090 轮询仍未发现安全双卡。

### 2026-09-12 21:05 main eval 闭合

`seed2026090702/rgbd_grasp_part/lamp` 已通过 summary contract gate，main
supplement FB 队列写入 `queue_completed_at=2026-09-12T21:04:33+08:00`，14/14
checkpoint、42 个 task summary 全部闭合。随后已有的
`rgbd-depthfix-0906` 矩阵在同一 eval lock 下自动接管 r218 GPU0，当前开始
`joint_formal/rgbd/one_leg`；该矩阵覆盖 4 个 RGB-D checkpoint×3 task×36
rollout，并验证 positive-meters depth contract。为避免显存重叠，不另启单次
smoke；此矩阵完成后直接作为更强的 RGB-D 输入审计证据。

### 2026-09-12 21:06 资源状态

当前正在执行的 eval 是既有 `rgbd-depthfix-0906` 后修复矩阵的
`joint_formal/rgbd/one_leg`（r218 GPU0，约 3.2 GiB）；它完成后依次继续该矩阵
其余 checkpoint/task，不与主补充队列重叠。主补充 FB eval 已保持 14/14 闭合。

实时轮询未发现可启动 real-sim 的安全双卡：232 的固定 GPU0+2 分别有外部训练与
外部渲染，230/236/228/238/240/243 也没有满足“同主机两张卡均无 compute PID、
显存 <1 GiB”的组合；232 GPU2 仍由本实验 reserve 进程保留但同时被外部进程
占用，不能强行使用。real-sim supervisor 因此继续 fail-closed 等待，不暂停或覆盖
任何外部任务。

### 2026-09-12 21:10 轮询更新

`rgbd-depthfix-0906` 仍在 r218 GPU0 执行 `joint_formal/rgbd/one_leg`，约 3.2 GiB，
无异常。4090_232 GPU2 上的外部渲染进程已退出，但本实验 reserve 仍占约 4.1 GiB；
GPU0 仍被外部训练占用约 13.3 GiB，因此固定 GPU0+2 仍未形成安全双卡，real-sim
继续等待。

### 2026-09-12 21:11 depthfix 矩阵重启确认

`rgbd-depthfix-0906` 在完成前一个初始化阶段后重新进入
`joint_formal/rgbd/one_leg`，日志已打印 `RGBD observation contract:
depth_image1=(3, 240, 320) depth_image2=(3, 240, 320)`；当前单进程占用 3060
GPU0，约 3.2 GiB。该矩阵仍是唯一占用 r218 GPU 的任务，real-sim 资源门不受影响。

### 2026-09-12 21:12 轮询更新

depthfix 矩阵仍在首个 `joint_formal/rgbd/one_leg` cell 的早期阶段，日志已再次
确认 RGB-D 输入形状为 `3×240×320`；3060 GPU0 约 3.2 GiB、无 OOM。232 GPU2
又出现外部渲染进程（约 8.5 GiB），加上本实验 reserve，且 GPU0 仍为外部训练，
因此 real-sim GPU0+2 继续不可用；watcher active claim=0。

### 2026-09-12 21:23 轮询更新

当前运行的 eval 仍为 `rgbd-depthfix-0906` 矩阵首个
`joint_formal/rgbd/one_leg` cell，使用 r218 RTX 3060 GPU0、`n-envs=12`、36
rollouts（总模拟步上限 3000）。已到 578/3000（约 19%，约 5.2 step/s），暂报
10/12 成功，进程无 OOM；该成功数不是最终任务汇总，最终结果以 cell JSON 为准。
主补充 FB eval 队列此前已 14/14 完成，本矩阵是额外的 RGB-D depth-fix/输入契约
复核。4090_232 的 GPU0 仍由外部 `xuyangjinhui` 训练占用约 13.3 GiB，GPU2
仍由本实验 reserve 占用约 3.5 GiB；其他已轮询主机尚未完成本 campaign 的本地
数据/代码准备，watcher active claim=0，real-sim supervisor 继续安全等待。

### 2026-09-12 21:24 轮询更新

`rgbd-depthfix-0906` 的 `joint_formal/rgbd/one_leg` 已推进至 1000/3000
simulator steps（约 33%，约 5.5 step/s），并完成一轮 `VerifyHistory`（
`jump_events=0`）；进程仍无 OOM，r218 GPU0 占用稳定。4090_232 GPU0/2 的外部
占用与本实验 reserve 未改变，real-sim supervisor 仍未获得安全双卡。

### 2026-09-12 21:26 轮询更新

`joint_formal/rgbd/one_leg` 当前约 1639/3000 simulator steps（55%，约
5.2 step/s），阶段性成功计数 32/36；任务仍在运行、尚未生成 cell JSON。r218
GPU0 占用稳定且无 OOM。4090_232 supervisor 仍记录 `waiting_gpu_pair gpu=0,2`，
GPU0 为外部训练、GPU2 为本实验 reserve，未建立 claim。

### 2026-09-12 主实验三-seed 汇总回填

按用户要求，C 表已先合并所有不依赖最后 `rgbd_grasp_part` checkpoint 的 condition：
旧 main seed 与 `2026090701`、`2026090702` 两个补训 seed 的 task-level SR 以
mean ± sample std（百分比点）登记。`rgbd_gp` 沿用原三 seed 汇总；`rgbd_grasp_part`
仍暂不纳入本次回填。该表是 supplement 的 provisional 汇总，旧/新 seed 的数据版本
差异仍需保留为 confound 标记。

### 2026-09-12 21:27 轮询更新

`joint_formal/rgbd/one_leg` 已推进至 1877/3000 simulator steps（约 63%，约
5.1 step/s），进程仍正常、无 OOM，cell JSON 尚未生成。4090_232 的固定
GPU0+2 组合仍不可用（GPU0 外部训练、GPU2 本实验 reserve），watcher active
claim=0，real-sim supervisor 继续等待。

### 2026-09-12 21:30 depthfix 首个 cell 完成

`joint_formal/rgbd/one_leg` 已生成 JSON 并完成验收：36/36 episodes，
`n_success=32`，success rate 88.89%；`tracking_error.complete=true`，
`annotation_source=scripted`，`eval_depth_positive_meters=true`，
`eval_depth_contract=positive_meters`。随后矩阵自动切换到
`joint_formal/rgbd/round_table`，仍由 r218 GPU0 执行。

### 2026-09-12 21:41 depthfix round_table 完成

`joint_formal/rgbd/round_table` JSON 已完成并通过验收：36 episodes，
`n_success=17`，success rate 47.22%；`annotation_source=scripted`、
`eval_depth_positive_meters=true` 且 tracking contract 完整。矩阵已自动切换到
`joint_formal/rgbd/lamp`，继续使用 r218 GPU0。

### 2026-09-12 21:51 depthfix lamp 完成

`joint_formal/rgbd/lamp` JSON 已完成并通过验收：36 episodes，`n_success=9`，
success rate 25.00%；`annotation_source=scripted`、`eval_depth_positive_meters=true`
且 tracking contract 完整。矩阵已自动切换到 `joint_paired/rgbd/one_leg`，继续
使用 r218 GPU0。

### 2026-09-12 22:02 paired one_leg 完成

`joint_paired/rgbd/one_leg` JSON 已完成并通过验收：36 episodes，`n_success=31`，
success rate 86.11%；`annotation_source=scripted`、`eval_depth_positive_meters=true`、
`eval_depth_contract=positive_meters` 且 tracking contract 完整。矩阵已切换到
`joint_paired/rgbd/round_table`，继续使用 r218 GPU0。

### 2026-09-18 Joint formal 8-condition 全矩阵闭合

`rr_joint0917_formal_all_eval_r218_recovery2` 于 02:06:36 完成最后一个
`rgbd_grasp_part_colored` AutoMate task；02:07:33 汇总器生成
`logs/joint-formal-eval-0917/summary.json`。结构化审计为 `all_checks_pass=true`，覆盖
8 conditions、104 task cells、3,744 rollouts，未发现非零 execution-error 字段。

| Condition | FurnitureBench（3×36） | ManiSkill（5×36） | AutoMate（5×36） | 状态 |
|---|---:|---:|---:|---|
| RGB | 52/108 | 2/180 | 169/180 | complete / audit PASS |
| RGB-D | 0/108 | 0/180 | 169/180 | complete / audit PASS |
| RGB-D + colored GP | 0/108 | 1/180 | 169/180 | complete / audit PASS |
| RGB-D + GP | 0/108 | 3/180 | 170/180 | complete / audit PASS |
| RGB-D + GP + skill | 0/108 | 0/180 | 167/180 | complete / audit PASS |
| RGB-D + skill | 0/108 | 3/180 | 168/180 | complete / audit PASS |
| RGB-D + grasp part | 0/108 | 1/180 | 166/180 | complete / audit PASS |
| RGB-D + colored grasp part | 0/108 | 2/180 | 164/180 | complete / audit PASS |

这里的 `audit PASS` 证明 rollout 数量、结果schema、provenance和执行闭合，不等同于
证明跨 condition 的策略输入语义正确。FurnitureBench 中除RGB外全部0成功，与独立
depth-positive复核矩阵存在明显差异；在 condition-input/transform 专项审计闭合前，
这些成功率只登记为已完成的原始评估结果，不作为最终模型优劣结论。

### 2026-09-18 paired grasp-part 终态 checkpoint 补评

formal 全矩阵释放 r218 GPU0 后，`rr_joint0917_paired_grasp_fb_after_formal` 已按同一
FurnitureBench 合同串行启动 paired `rgbd_grasp_part` 的终态 checkpoint 补评：low、
seed0、3 env、每任务36 rollout、scripted annotation verification，且不与其它本地
evaluator 重叠。截至02:43，`one_leg=33/36`、`round_table=0/36` 已写入summary；两项
均为36 rollout、scripted、tracking contract完整。`lamp` 已自动启动，完成后才把该
checkpoint 的FB状态改为complete，并继续进入既有ManiSkill/AutoMate各5×36串行队列。

02:54 接力审计发现 future cross-sim 队列曾于9月17日17:24读取到 paired grasp-part
completion receipt 后退出：原因是默认使用主工作树，而该工作树现含Joint90 task-ID
修正，`run_maniskill_checkpoint_r218.sh`的checkpoint-matched clean-tree gate在取得GPU锁
前fail closed；因此没有创建partial task目录，也没有启动第二个 evaluator。现已用formal
复评实际使用且保持clean的`/tmp/rr_joint_formal_eval_0917_resume`（commit `cc10423`）恢复
tmux `rr_joint0918_future_crosssim_r218`。恢复后进程树存活，并明确返回
`reason=local_eval_lock`进入60秒重试，没有与FB重叠。

03:05 paired grasp-part FurnitureBench 三任务全部闭合：`one_leg=33/36`、
`round_table=0/36`、`lamp=8/36`，合计`41/108`；三份summary均为low、seed0、3 env、
scripted、36 rollout，tracking episode count为36且incomplete为0。FB session随后正常退出。
03:06 future cross-sim队列取得同一flock并启动唯一evaluator：ManiSkill
`LiftPegUpright-v1`，36 rollout、start seed `9061000`，actor绑定paired grasp-part终态
checkpoint；GPU0约2.5 GiB，没有第二个`evaluate_model`或cross-sim client。该队列将按
ManiSkill五任务后AutoMate五任务的固定顺序继续执行。

03:08:30 首项ManiSkill `LiftPegUpright-v1`闭合：`0/36`，36条rollout均无error，
`complete=true`、`annotation_source=scripted`、start seed=`9061000`；最大GPU显存
2,545 MiB。结果SHA-256=`b4665e208daebe19b0c13fa5037f3aca8cdd6f4aed3ca690b4f9e96d808999c3`，
已同步至236并写`.remote-sync`。队列随即创建下一项`PickCube-v1`，仍为单实例串行。

03:17 paired grasp-part ManiSkill五任务全部闭合并逐项同步236：LiftPegUpright、
PickCube、PullCube、PlaceSphere均`0/36`，PushCube=`2/36`，合计`2/180`；全部180条
rollout为scripted、零error，每任务最大GPU显存2,545 MiB。本地
`maniskill_formal_queue/paired__rgbd_grasp_part.complete`已原子写入，队列随即在同一
GPU0/flock内切换到AutoMate首项`00004`，12 env、36 rollout、start seed `9062000`。

03:20:16 AutoMate `00004`闭合：`28/36`、零error、scripted、12 env、
`training_2x_sbc`合同，最大GPU显存8,642 MiB；结果SHA-256=
`49bbc50388cf6512a4d165c77bc542d12215dc4e7b8aecde4e149a5575196272`，已同步236。
队列于03:20:57进入`00007`，继续使用同一终态checkpoint和单实例GPU锁。

03:29 paired grasp-part AutoMate五任务全部闭合并逐项同步236：`00004=28/36`、
`00007=34/36`、`00014=35/36`、`00015=31/36`、`00211=35/36`，合计
`163/180`；全部180条rollout为scripted、12 env × 3 batch、`training_2x_sbc`、
零error。236端ManiSkill与AutoMate的`paired__rgbd_grasp_part.complete`均已写入。
future cross-sim队列保持live并回到`pending_checkpoints=1`；唯一pending是尚未训练闭合的
paired `rgbd_skill`，等待时不占GPU。

### 2026-09-18 Main RGB/RGB-D 新 seed 自动验收与评估接力

230 上 Main `rgb`（GPU0,2）与 `rgbd`（GPU5,7）seed `2026091701` 均继续训练；
03:37 分别为约 epoch460/3000 与 epoch440/3000，按实测约37/39秒每epoch，预计
2026-09-19 05:40/07:00前后结束。两条训练各增加独立终态审计watcher：只在精确训练
tmux退出且`train.rc=0`后载入最终checkpoint，严格核验epoch2999、step300000、
batch512、两卡DDP、数据路径、low randomness、无annotation condition、W&B online
run ID及terminal error；通过后才向NAS原子写completion receipt。

r218 已启动`rr_main0917_eval_queue_r218`，当前只等待上述receipt、不持有GPU锁。
receipt到齐后，它与Joint cross-sim复评共用同一flock，按RGB后RGB-D串行执行
FurnitureBench one_leg/round_table/lamp，每项36 rollout、low、seed0、3 env、scripted
annotation verification；每份summary通过schema/config/tracking复核后才写COMPLETE。
