# Skill-level metric audit 与可加和重设计

> 日期：2026-09-25  
> 目标：解释 TAGPoint−RGB-D 的 main overall `+6.17 pp` 落在什么位置，同时避免从 task/stage 中 cherry-pick 正结果。

## 1. 当前 skill-level 数字如何计算

对 condition `c` 和 skill type `s`，当前 cross-task 表先把三个任务、三个训练 checkpoint、所有同类型 stage 的计数相加：

`Q_s(c) = Σ completed(c,t,k) / Σ reached(c,t,k),  type(k)=s`。

因此一个 episode 可以贡献多个 Pick、Place 或 Screw；分母不是 task rollout 数，而是该 condition 实际进入相应 stage 的次数。TAGPoint−RGB-D 当前 pooled 结果为：

| Skill | RGB-D counts | TAGPoint counts | RGB-D Q | TAGPoint Q | ΔQ |
|---|---:|---:|---:|---:|---:|
| Push | 318/324 | 311/324 | 98.15% | 95.99% | −2.16 pp |
| Pick | 523/533 | 514/527 | 98.12% | 97.53% | −0.59 pp |
| Place | 322/414 | 322/405 | 77.78% | 79.51% | +1.73 pp |
| Screw | 269/292 | 270/290 | 92.12% | 93.10% | +0.98 pp |

这里最关键的例子是 Place：两边都是 `322` 次完成，TAGPoint 的 `+1.73 pp` 完全来自分母更小（`405` 对 `414`），不是多完成了 Place。Screw 的 `+0.98 pp` 也只对应多 1 次完成且少 2 次到达。它们是各自 survivor distribution 上的 conditional rate，既不可相加，也不应被要求等于 full-task `+6.17 pp`。

## 2. 为什么现有表不可能解释 main overall 的 6 pp

除了 conditional denominator 不同，还有更直接的 source-cohort mismatch。

### 2.1 Main registered overall

main experiment 登记的成功数为：

| Task | RGB-D | TAGPoint | TAGPoint−RGB-D | 对 overall gap 的贡献 |
|---|---:|---:|---:|---:|
| one_leg | 89/108 | 90/108 | +0.93 pp | +0.31 pp |
| round_table | 53/108 | 63/108 | +9.26 pp | +3.09 pp |
| lamp | 28/108 | 37/108 | +8.33 pp | +2.78 pp |
| **All tasks** | **170/324** | **190/324** | **+6.17 pp** | **+6.17 pp** |

这是当前唯一不 cherry-pick、并与 overall 精确闭合的分解：20 个额外成功 episode 中，one_leg `+1`、round_table `+10`、lamp `+9`。

### 2.2 Skill-level 表实际读取的 endpoint

当前 skill-level source manifest 对同一批 JSON 的 endpoint success 求和后是：

| Task | RGB-D | TAGPoint | TAGPoint−RGB-D |
|---|---:|---:|---:|
| one_leg | 96/108 | 90/108 | −5.56 pp |
| round_table | 59/108 | 63/108 | +3.70 pp |
| lamp | 33/108 | 37/108 | +3.70 pp |
| **All tasks** | **188/324** | **190/324** | **+0.62 pp** |

TAGPoint 的 9 个 task/checkpoint JSON 与 main registered 数字一致；RGB-D 的 skill source 却比 main registered 多 `18` 个成功（one_leg `+7`、round_table `+6`、lamp `+5`）。原因是 main overall 对 RGB-D 使用两次评测的 per-task conservative minimum，而当前 skill-level CSV 使用另一套较高的 aligned JSON。

所以数值关系为：

`main gap 6.17 pp = skill-source endpoint gap 0.62 pp + RGB-D cohort/selection shift 5.56 pp`。

换成计数就是 `20 = 2 + 18`。当前 skill 表呈现接近零的净优势，与它实际读取的 endpoint gap `+0.62 pp` 是一致的；它无法解释 `+6.17 pp`，因为后者大部分来自另一套 RGB-D registration source。另一个必须披露的不对称是：RGB-D 使用 per-task minimum，而 TAGPoint `2026092201/round_table` 使用两次 formal trial 的 maximum-selected retry。

## 3. 对现有结果应采取的结论

1. 不能再声称现有 clean skill-level 表证明 TAGPoint 在某类 skill 上有普遍优势。state-bank 的 paired clean local test 接近零，full-rollout conditional type table 也没有一致正向模式。
2. main overall 的 `+6.17 pp` 是真实的已登记数值，但现有 skill-level 表不是它的有效分解；把 Place `+1.73` 或 Screw `+0.98` 当作 6 pp 的来源会产生误导。
3. 不应继续从特定 task/stage 挑最大正差来建立主结论。逐 stage 结果只能作为 failure-mode diagnosis，并且必须同时展示全部 stage、分母和负差。
4. 当前最稳妥的论文叙事是：clean fixed-state local advantage 未被观察到；main benchmark 上观察到 overall advantage，但其阶段来源需要 endpoint-aligned 重新统计，且 registration-rule asymmetry 是重要限制。

## 4. 新方案：Endpoint-aligned additive skill attribution

### 4.1 先统一 cohort

对每个 condition/seed/task，skill analysis 必须读取 main table 最终登记所对应的**同一个实际 JSON**，不能一张表使用 conservative minimum，另一张表使用较高 repeat。应生成逐 cell selection receipt，至少记录：selected JSON、SHA-256、selection rule、`n_success`，并验证 skill report 的 endpoint success 与 main registry 完全相等。

更公平的最终实验应让 RGB-D 与 TAGPoint 使用相同的 repeat selection rule；如果暂时必须保持当前 main registration，则 skill decomposition 至少应忠实复现该 registration，并把 min-vs-max 不对称列为 limitation。

### 4.2 用共同分母的 cumulative survival 代替 `C/R`

对 task `t`、有序里程碑 `k`，定义：

- `J_{t,k}(c) = #从任务起点完成里程碑 k 的 episode / N_t`；
- `D_{t,k} = J_{t,k}(TAGPoint) − J_{t,k}(RGB-D)`；
- `I_{t,k} = D_{t,k} − D_{t,k−1}`，且 `D_{t,0}=0`。

最后一个里程碑强制使用 main benchmark 的 `physics_reward` success。因此每个 task 有：

`Σ_k I_{t,k} = task success gap_t`，

跨三个等权任务后：

`(1/3) Σ_t Σ_k I_{t,k} = +6.17 pp`。

这样得到的 `I` 才可以表述为“某一段让 TAGPoint 的累计优势增加/减少多少”，正负贡献最终严格加到 overall。它仍是 observational attribution，不是独立 skill 的因果效应；局部因果能力继续由 state-bank 提供。

### 4.3 Stage 定义

- Pick、Push、Screw：使用从共同任务起点计算的 stage-completion milestone。
- Place：因为 Insert 不展示且当前 FSM 把两者拆开，应合并成 `Placement chain (Place+Insert)`，直到进入下一个可展示 stage 才算完成。否则会把 insert failure 丢失，无法闭合 endpoint。
- Lamp：当前 main `physics_reward` 与 `base-bulb` assembly 对齐，hood pick/place 发生在 benchmark success 之后，不能用于解释 main lamp success；hood 只能放在附加行为分析中。
- 若 FSM 跳转与 `physics_reward` 冲突，以 benchmark endpoint 为最终权威，同时单独报告 mismatch rate，不能用 label patch 静默覆盖。

### 4.4 保留但降级当前 conditional SR

原来的 `Q=P(complete | reached)` 仍然有诊断价值，例如判断已经到达某状态后是否容易完成，但展示时必须与 `A=P(reach)` 并列，且不能参与 6 pp 的加和分解：

| Metric | 分母 | 回答的问题 | 是否与 overall 加和 |
|---|---|---|---:|
| State-bank local SR | 相同 48 expert states | 相同状态下的局部能力 | 否 |
| Reach `A` | 共同任务起点 N | 历史误差后能否到达 | 否 |
| Conditional `Q` | condition-specific reached | 到达后的自身分布表现 | 否 |
| Cumulative `J` | 共同任务起点 N | 到该里程碑还剩多少成功轨迹 | 是，配合差分 `I` |
| Endpoint SR | 共同任务起点 N | benchmark overall | 加和终点 |

## 5. 推荐呈现

主文使用三层图，而不是 cherry-pick stage：

1. **Task contribution bar**：one_leg `+0.31`、round_table `+3.09`、lamp `+2.78`，总计 `+6.17 pp`。
2. **Per-task survival curve**：横轴为所有有序可展示 milestone，纵轴为 `J`；RGB-D 与 TAGPoint 都从 100% 开始，以各自 benchmark SR 结束。
3. **Waterfall attribution**：画每个 `I_{t,k}` 的正负柱，最后一个 Total 柱严格为 `+6.17 pp`。所有 stage 同时展示，不允许筛选。

附录保留：完整 conditional `A/Q` 表、state-bank local SR/TE、所有 stage 的 confidence interval 和 endpoint/FSM mismatch audit。若新的 waterfall 仍显示正负分散而无一致 skill pattern，就应如实结论为：overall gain 存在，但不能归因于某一种普遍改善的 skill；它来自 task-specific trajectory survival。

## 6. 数据溯源

- Main registered cohort：[`main_experiment_registered_20260925.csv`](./data/main_experiment_registered_20260925.csv)，SHA-256 `f81882362c4d2766493a851629274cbb88d71c9cf434cd2ee1beb98e96c12115`。
- 当前 skill source manifest：[`source_manifest.csv`](./data/skill_level_multiseed/source_manifest.csv)，SHA-256 `922d94d217f142bb958c52a6d1b65ce640cac1221fb38c3b9cdf81a05736592b`。
- 当前 pooled skill-type counts：[`cross_task_skill_type.csv`](./data/skill_level_multiseed/cross_task_skill_type.csv)，SHA-256 `bbb2b1e57525ccd5d84f864e211d9f46c8b79f73443078a453553e555bd311d7`。
- 两套 cohort 的 task endpoint 对齐表：[`overall_gap_source_alignment.csv`](./data/skill_level_multiseed/overall_gap_source_alignment.csv)，SHA-256 `671954c9b73268491b39c3f838c77ee36fd9a8fb16b49de72c7249578f526716`。
