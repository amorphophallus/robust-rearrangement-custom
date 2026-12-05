# 固定中间状态的 clean skill-level analysis 方案

> 规划日期：2026-09-23  
> 本方案从 RL expert 采集并恢复固定中间状态，不使用 main experiment 的自然到达数据。  
> 当前只执行 clean guidance；noisy guidance 与语义错误实验复用同一 state bank。

## 1. 研究问题

在完全相同的家具、机器人和 skill 内部入口状态下，比较不同 condition 的：

1. 当前完整语义阶段是否在统一时限内完成；
2. 阶段结束时，执行器对 scripted/geometry GT 引导目标的 tracking error；
3. 后续加入位置噪声或语义错误时，策略是否真正跟随被改变的引导，而不只是被动地离扰动点更远。

这里的统计单位是完整语义阶段，例如 `one_leg/leg-top-pick`，不是把所有 task 的 `pick` 合并成一列。`insert` 不进入本分析。

## 2. 实验单元与规模

- condition：6 个，分别为 RGB、RGB-D、RGB-D+GP、RGB-D+colored GP (TAGPoint)、RGB-D+grasp、RGB-D+colored grasp。`RGB-D+skill` 与 `RGB-D+GP+skill` 已按当前实验决策丢弃，不进入任何汇总或比较。
- training checkpoint：每个保留 condition 固定 `K=3` 个训练 seed。
- state：每个完整语义阶段 `n=48`。优先覆盖更多 RL-expert episode；同一 episode 可跨多个 semantic stage 提供 state，在同一个 semantic stage 内最多提供 2 个间隔充分的 state。
- stochastic repeat：本轮加速版固定 `m=1`，使用 rollout seed `923001`。先完成分层均衡的 24-state half，再执行其不重叠的 24-state complement，合并为每 stage `n=48,m=1`；不把两 half 当成独立实验。
- clean 主矩阵增量为 `18 stages × 48 states × 4 guidance conditions × 3 checkpoints × 1 repeat = 10,368` 个短程 rollout。RGB/RGB-D 使用已经完成的 `n=48,m=3` matrix 中相同 frozen seed 的 repeat-0 记录作 matched `m=1` reference；其余两个历史 repeat 不进入本表的分子、分母或误差统计。

`m=1` 使当前表只刻画冻结 rollout seed 下的 checkpoint 间变异，不能估计 diffusion 随机性；同一 source episode 内的多个 state 也不是独立证据。表中展示三个 training seed 的均值与 sample SD；未来若需要置信区间，再追加相同 48 states 的多随机 seed rollout 并以 source episode cluster 为重采样单位。

## 3. Stage 清单

| Task | 纳入的完整语义阶段 | 数量 |
|---|---|---:|
| one_leg | top-leg-pick, top-leg-push, leg-top-pick, leg-top-place, leg-top-screw | 5 |
| round_table | top-leg-push, leg-top-pick, leg-top-place, leg-top-screw, base-leg-pick, base-leg-place, base-leg-screw | 7 |
| lamp | base-bulb-push, bulb-base-pick, bulb-base-place, bulb-base-screw, hood-base-pick, hood-base-place | 6 |
| 合计 | 不含 insert | 18 |

## 4. State bank 采样

### 4.1 来源与恢复契约

- 仅用 low-randomness RL expert live rollout 采集，不从 main experiment pickle 反推状态。
- annotation 必须显式为 scripted/geometry GT，并通过同帧几何验证。
- 每条记录保留完整 actor root pose/velocity、Franka DOF pose/velocity、夹爪状态、scripted annotation/FSM、随机数状态、stage visit 和从 stage 开始计数的帧偏移。
- 正式评测使用已经验证的 pinned-gripper-settle zero-velocity restore：载入 part pose 与 robot DOF 后将速度清零，连续 3 个 physics step 固定所有 furniture part pose 和 7 个 arm DOF、只允许夹爪手指收敛，随后解除固定并执行 1 个 physics step，再开始 policy rollout。硬 gate 为 part position ≤3 mm、part orientation ≤2 degrees、arm DOF position max error ≤0.002、gripper DOF position max error ≤0.005；任一不通过即 fail closed。全部 18×48 states 在正式 policy cell 前都必须通过独立批量 restore audit；本轮 clean matrix 不在 gate 失败后自动切换其它恢复模式。
- 每个 state 必须通过：schema/hash、scripted provenance、stage identity、workspace和上述恢复后 pose/DOF drift gate。左右手指 contact force 均记录为诊断量，但不设硬阈值：已验证的稳定抓取中瞬时 solver force 可高度不对称，不能把单帧 bilateral force 当作抓取稳定性的可靠判据。

### 4.2 阶段内部进度分层

对每个 source episode 的一次有效 stage visit，以实际 stage 起止帧定义

`progress = skill_frame_offset / (stage_length - 1)`。

每个完整语义阶段的 48 个 state 固定为：

| Stratum | progress 区间 | 数量 | 权重 |
|---|---:|---:|---:|
| early | [0.10, 0.33] | 32 | 2/3 |
| middle | [0.40, 0.65] | 8 | 1/6 |
| late | [0.70, 0.85] | 8 | 1/6 |

这样保留“前 1/3 为主”的设计，同时不完全丢掉后段。避开最初 10% 是为了减少刚切换 stage 的 annotation/control transient；避开最后 15% 是为了减少已经触发完成判定但标注尚未切换的边界帧。同一 source episode 可在不同 semantic stage 各贡献 state；在同一 semantic stage 内最多贡献 2 个 state。选择器采用 episode-balanced round robin：所有尚未使用的 episode 优先于已经贡献过 state 的 episode。若同一 stage 从同一 episode 取两个 state，两者必须同时满足 `Δprogress ≥ 0.20` 和至少相隔 3 个 control step，禁止用相邻帧凑数。

选择过程先密集记录 stage，再在 stage 结束后按实际长度归一化并在对应 stratum 内确定性抽样。只保留能够正常退出该 stage 的 expert visit。32 个 early state 是硬下限；middle/late 各 8 个是目标覆盖。对于持续时间极短、按环境 step 离散后客观上没有足够 middle/late 帧的 stage，使用预注册 fallback：缺少的 middle/late 名额由 episode-balanced 的额外 early state 补齐，总数仍为 48，并在 campaign、审计和结果表中报告实际 strata 数量、unique episode 数和每个 episode 的最大 state 数。该规则对应最初“后 2/3 采不到也可以”的约定；不得超过每 episode 每 stage 2 个 state，不得违反上述间隔 gate，也不得把不属于三个预定义 progress 区间的帧纳入。

`lamp/hood-base-pick` 和 `lamp/hood-base-place` 是预注册的 pooled 特例，不再使用 early/middle/late 配额。hood-pick 只在包含 stage 起始状态的 `[0.00, 0.33]` 内统一采 48 个 state；后 2/3 已非常接近目标，不进入分析。hood-place 继续在 `[0.00, 0.90]` 内统一采 48 个 state。选择仍采用 episode-balanced round robin、每 episode 最多 2 个 state 和相同的间隔 gate；campaign 将这两个 stage 标为 `pooled_episode_balanced`，结果表报告 pooled 数量和实际 progress 分布。hood-pick 在进入 formal matrix 前必须额外恢复并可视化全部 48 个 state，人工排查 scripted FSM 是否提前切换而 policy/物理行为仍停留在前一个 bulb-screw 阶段。

`lamp/bulb-base-screw` 使用独立的 FSM completion gate；FSM-only 位置阈值固定为 `[0.010, 0.005, 0.010]`，姿态判据沿用 lamp bulb 对 socket 轴旋转不敏感的既有判据，并要求连续 3 帧满足后才结束 screw。selector 必须从完整 stride-1 source episode 的保存 part pose 离线重算首次 FSM completion frame，只允许该帧及之前的 `bulb-base-screw` state 进入归一化进度候选；不得使用旧 annotation label 延迟切换后残留的 screw 帧。campaign 必须记录 FSM 阈值、连续确认帧数、通过 episode 数和逐原因拒绝计数。2026-09-23 固定-seed 的 112-episode RL-expert 诊断中，111 个 episode 进入 hood-pick、107 个明确继续进入 hood-place。benchmark bulb assembly threshold `[0.005, 0.0045, 0.005]`、reward 与 done 保持原样，仅记录为辅助诊断，不参与本 skill-level completion。

### 4.3 Pooled state bank 的含义与使用

Pooled state bank 不是把多个 skill 混成一个 bank，而是取消**单个 semantic stage 内部**的 early/middle/late 配额，把该 stage 的候选 state 放进一个连续 progress pool，再尽量均匀、episode-balanced 地选择 48 个入口。hood-pick 的 pool 为 `[0.00, 0.33]`，hood-place 的 pool 为 `[0.00, 0.90]`；两者都允许 progress `<0.10` 的 stage 起始状态。同一 source episode 最多贡献 2 个 state，且至少相隔 3 个 control step；默认要求 `Δprogress ≥ 0.20`，hood-pick early-only pool 因有效 episode 数量限制预注册为 `Δprogress ≥ 0.15`。这样既能凑齐 48 个 early hood-pick 入口，也避免使用相邻帧凑数。

本轮有两份 pooled bank，而不是一份：

| Bank | 语义阶段 | 用途 |
|---|---|---|
| `lamp/hood-base-pick` | 拿取 hood | 只作为 hood-pick policy rollout 的固定入口；formal 前额外人工检查是否存在 FSM 提前从 bulb-screw 跳到 hood-pick 的错标状态 |
| `lamp/hood-base-place` | 放置 hood | 只作为 hood-place policy rollout 的固定入口，并用 hood-place 的阶段完成判据评分 |

两者使用相同的 pooled 抽样设计，但不能合并，因为它们的机器人/物体入口分布、policy 当前任务和成功判据不同，最终结果表中也是两个独立 stage 列。condition 之间只共享**同一 stage 自己的 48 个 state**，不会让 hood-pick condition 使用 hood-place state。

当前 bank 位于：

```text
logs/clean-skill-level-state-banks-20260923/lamp/hood-base-pick/
logs/clean-skill-level-state-banks-20260923/lamp/hood-base-place/
```

每个目录的稳定接口为：`campaign.json` 记录来源、选择规则和实际 progress 分布；`manifest.jsonl` 固定 48 个 state 的顺序、hash、source episode/frame 和 progress；`states/` 保存可恢复的压缩 state；`distribution.json` 供人工审计分布。使用时将整个 stage 目录传给单 stage evaluator 的 `--state-bank-dir`，或将共同根目录传给 matrix runner 的 `--state-banks-root`。评估器必须按 manifest 顺序加载并校验 hash、task/stage 和 scripted provenance，恢复后通过 pose/DOF gate 才能 rollout；不得按文件名重新抽样，也不得把两份 pooled bank 拼接后汇总为一个 “hood” 结果。

两份 bank 均要求 48 个 state。hood-pick 按最新约定重建为 `[0.00, 0.33]` early-only pooled bank；hood-place 保持 `[0.00, 0.90]`。所有 18 个 semantic stage 在 formal matrix 前都必须生成按 progress 排序的 front/wrist contact sheet，人工检查 FSM/物理行为一致性；同时全部 state 必须通过结构审计和 pinned-gripper restore audit。

正式恢复协议固定为：载入 part pose 与 robot DOF 后将速度清零；连续 3 个 physics step 固定所有 furniture part pose 和 7 个 arm DOF、只允许夹爪手指收敛；随后解除固定并执行 1 个 physics step，再开始 policy rollout。恢复 gate 分别为 part position `≤3 mm`、part orientation `≤2°`、arm DOF `≤0.002 rad`、gripper DOF `≤0.005 rad`，并要求 scripted FSM stage 与保存 stage 完全一致。静态 pinned restore audit 与结构审计保留为 state-bank 构建证据；由于 `lamp/bulb-base-screw` bank 在该静态 audit 后按最终 FSM gate 重组，最终的逐 stage restore 证据以 formal matrix 的所有 state 都通过同一 gate 为准，并写入第 9 节。最终人工检查 sheet 位于 `logs/clean-skill-level-state-banks-20260923/visualizations-v2-pinned/`。

## 5. Clean rollout 协议

1. 所有 condition 恢复同一个 state；使用相同观察、scripted skill 和 clean guidance。
2. 每个 condition 使用与其训练输入一致的通道。RGB/RGB-D baseline 也接受相同物理入口，但不额外获得未训练的 guidance。
3. 从恢复后的第一个 policy action 开始计时；统一 stage-specific 最大环境步数、完成条件和提前终止规则。timeout 在任何 policy rollout 前由同一份 48-state expert bank 冻结：`max(skill floor, ceil(1.25 × max expert remaining steps / 20) × 20)`，其中 floor 为 push=180、pick=240、place=240、screw=360。所有 condition/checkpoint/repeat 共用该 stage 的同一数值；run contract 保存 expert 最大剩余步数、margin、rounding quantum 与最终 timeout。
4. 当前 stage 完成即停止；进入错误 stage、物体掉落、越界或超时均记失败。普通 stage 的完成由 scripted FSM 发布的 forward transition 判定。任务最后一个 stage 若在完成最终 assembly pair 的同一个 physics step 收到 `environment_done`，导致 annotator 没有下一帧机会发布 `done`，则 evaluator 将该终止步记为成功（`final_stage_environment_done`）；该 fallback 仅在对应 pair 已完成、当前/下一标签仍为被测 stage 且没有 wrong-stage transition 时生效。wrong-stage transition 始终优先判失败，reward 本身不作为成功依据，也不得让后续 stage 补救当前失败。此规则只属于 skill-level evaluator，不修改仿真环境或 scripted annotator 的信号发布逻辑。
5. 每条 rollout 保存 state ID、condition、training seed、repeat seed、restore mode、完成标志、完成步数、终止原因、完整末端轨迹，以及两套 clean target 轨迹：policy action 实际看到的 pre-action target 与对齐 post-action EE 的 same-frame evaluation target；stage 切换帧的 evaluation target 保留切换前当前 stage 的 target。
6. 每个 24-state half 在第一个 cell 前生成独立 `matrix_run.json`，冻结 216-cell 枚举（4 guidance condition × 3 checkpoint × 18 stage）、唯一 repeat seed、runtime 文件 SHA256、FurnitureBench commit/diff、18 个 half-manifest SHA256 与 checkpoint SHA256。每个 cell 前重新核对轻量 fingerprint，完成后核对其 run contract；任何漂移都 fail closed。最终报告仅在每个 half 的 216/216 cell 都 complete、两 half 对每 stage 严格无交集且并集等于 pinned 48-state bank 时，才声明 `n=48,m=1` 完成。

## 6. Clean 指标

### 6.1 Success rate

`SR = completed_current_stage / attempted_restores`。

每个 `condition × stage` 同时报分子/分母、百分比与逐 training-seed 值。主比较预先指定为：GP−RGB-D、TAGPoint−GP、grasp−GP、colored-grasp−grasp；其余为探索性比较。当前 `m=1` 表不报告随机性或 bootstrap 区间；同一 state 的 condition 配对和 source episode ID 会完整保留，以便未来追加 stochastic repeat 时进行 source-episode-cluster bootstrap。

### 6.2 E_GT 与 TE

- `E_GT = ||x_end - p_GT,end||_2`，单位 cm。`x_end` 是当前 stage 完成或超时处的末端位置，`p_GT,end` 是同帧 scripted clean target。失败 rollout 也必须纳入；另报 success-only 仅作诊断。
- `TE` 沿用 evaluator 的 stage-final tracking schema。point/RGB/RGB-D/skill 条件报告 position 分量；grasp 条件另报 orientation error（degree）和预注册的 normalized total。
- 在 clean point 条件中，policy-facing target 就是 GT，因此 `TE.position` 与 `E_GT` 数值相同。这两个字段都保留以维持 clean/noisy schema 一致，但不把它们当作两个独立证据。
- 主汇总报告 mean；同时给 median、IQR 和 p90，避免少数严重失败被均值掩盖。

clean 阶段不定义 `E_input(δ)`、实际行为位移 `Δx(δ)` 或方向增益 `G(δ)`；不要用零噪声下的人为零值填充这些字段。

## 7. 后续 noisy 扩展（本轮不运行）

同一 state、checkpoint 和 diffusion seed 下，对 clean target `p0` 注入 `pδ=p0+δ`，保留以下四个干预指标：

1. `E_GT(δ)=||xδ-p0||`：行为相对真实目标的误差；
2. `E_input(δ)=||xδ-pδ||`：行为相对展示/输入目标的误差；
3. `Δx(δ)=||xδ-x0||`：相对配对 clean rollout 的实际行为位移；
4. `G(δ)=<xδ-x0,δ>/||δ||²`：沿扰动方向的响应增益。

预期的小噪声稳健行为是 SR 基本保持、`E_GT` 随 `||δ||` 增长、`E_input` 较低、`Δx>0` 且 `G>0`（完全跟随时接近 1）。只看“到被扰动点的距离变大”无法证明策略使用了引导。

语义错误必须单列为 categorical intervention，而不是当成更大的 Gaussian noise：正确零件上的错误局部点、其它零件、其它插槽/目标、删除引导、正确点配错误 skill/color、点与语义同时错误。除了以上四项，再报 wrong-target preference/follow rate，从而区分“忽略错误点”和“真的转去追踪错误对象”。

## 8. 结果空表

正文可把 SR、E_GT、TE 分成三张同列宽表；下面先用 `SR / E_GT(cm) / TE` 单元格占位，最终不得只给 pooled skill type。

### 8.1 one_leg

每个单元格为 `SR ± checkpoint-SD (completed/attempted) / E_GT(cm) ± checkpoint-SD / TE.position(cm) ± checkpoint-SD`。

| Condition | n_train | top-leg-pick | top-leg-push | leg-top-pick | leg-top-place | leg-top-screw |
|---|---:|---:|---:|---:|---:|---:|
| RGB | 3 | 100.0±0.0% (144/144) / 2.11±0.04 / 2.11±0.04 | 98.6±1.2% (142/144) / 3.09±0.22 / 3.09±0.22 | 100.0±0.0% (144/144) / 1.39±0.01 / 1.39±0.01 | 69.4±1.2% (100/144) / 4.42±0.72 / 4.42±0.72 | 97.2±3.2% (140/144) / 2.15±0.04 / 2.15±0.04 |
| RGB-D | 3 | 100.0±0.0% (144/144) / 2.07±0.09 / 2.07±0.09 | 97.9±2.1% (141/144) / 3.21±0.13 / 3.21±0.13 | 100.0±0.0% (144/144) / 1.39±0.04 / 1.39±0.04 | 73.6±6.4% (106/144) / 4.06±1.31 / 4.06±1.31 | 99.3±1.2% (143/144) / 2.17±0.04 / 2.17±0.04 |
| RGB-D+GP | 3 | 100.0±0.0% (144/144) / 1.93±0.02 / 1.93±0.02 | 99.3±1.2% (143/144) / 2.94±0.03 / 2.94±0.03 | 100.0±0.0% (144/144) / 1.38±0.03 / 1.38±0.03 | 66.7±2.1% (96/144) / 4.40±0.14 / 4.40±0.14 | 98.6±1.2% (142/144) / 2.16±0.01 / 2.16±0.01 |
| RGB-D+colored GP (TAGPoint) | 3 | 100.0±0.0% (144/144) / 2.09±0.13 / 2.09±0.13 | 99.3±1.2% (143/144) / 3.08±0.31 / 3.08±0.31 | 100.0±0.0% (144/144) / 1.38±0.02 / 1.38±0.02 | 68.8±2.1% (99/144) / 5.09±0.37 / 5.09±0.37 | 97.9±0.0% (141/144) / 2.12±0.07 / 2.12±0.07 |
| RGB-D+grasp | 3 | 100.0±0.0% (144/144) / 2.00±0.04 / 2.00±0.04 | 99.3±1.2% (143/144) / 2.99±0.16 / 2.99±0.16 | 100.0±0.0% (144/144) / 1.39±0.03 / 1.39±0.03 | 72.2±3.2% (104/144) / 4.52±0.27 / 4.52±0.27 | 97.9±0.0% (141/144) / 2.19±0.08 / 2.19±0.08 |
| RGB-D+colored grasp | 3 | 100.0±0.0% (144/144) / 2.00±0.10 / 2.00±0.10 | 98.6±1.2% (142/144) / 3.00±0.11 / 3.00±0.11 | 100.0±0.0% (144/144) / 1.36±0.01 / 1.36±0.01 | 66.0±5.2% (95/144) / 4.52±1.01 / 4.52±1.01 | 97.2±3.2% (140/144) / 2.13±0.10 / 2.13±0.10 |

### 8.2 round_table

每个单元格为 `SR ± checkpoint-SD (completed/attempted) / E_GT(cm) ± checkpoint-SD / TE.position(cm) ± checkpoint-SD`。

| Condition | n_train | top-leg-push | leg-top-pick | leg-top-place | leg-top-screw | base-leg-pick | base-leg-place | base-leg-screw |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RGB | 3 | 100.0±0.0% (144/144) / 5.89±0.02 / 5.89±0.02 | 93.8±2.1% (135/144) / 2.28±0.46 / 2.28±0.46 | 87.5±2.1% (126/144) / 1.00±0.25 / 1.00±0.25 | 98.6±1.2% (142/144) / 1.97±0.03 / 1.97±0.03 | 84.0±4.3% (121/144) / 2.61±0.44 / 2.61±0.44 | 84.7±4.8% (122/144) / 3.86±0.54 / 3.86±0.54 | 80.6±4.3% (116/144) / 4.05±0.07 / 4.05±0.07 |
| RGB-D | 3 | 100.0±0.0% (144/144) / 5.92±0.04 / 5.92±0.04 | 98.6±1.2% (142/144) / 1.95±0.31 / 1.95±0.31 | 88.2±2.4% (127/144) / 1.04±0.05 / 1.04±0.05 | 100.0±0.0% (144/144) / 1.90±0.06 / 1.90±0.06 | 88.9±1.2% (128/144) / 2.10±0.34 / 2.10±0.34 | 79.2±4.2% (114/144) / 3.43±0.33 / 3.43±0.33 | 82.6±4.3% (119/144) / 4.14±0.20 / 4.14±0.20 |
| RGB-D+GP | 3 | 100.0±0.0% (144/144) / 5.95±0.03 / 5.95±0.03 | 99.3±1.2% (143/144) / 1.85±0.07 / 1.85±0.07 | 88.9±3.2% (128/144) / 1.00±0.24 / 1.00±0.24 | 100.0±0.0% (144/144) / 1.73±0.06 / 1.73±0.06 | 78.5±5.2% (113/144) / 1.67±0.08 / 1.67±0.08 | 81.2±3.6% (117/144) / 3.40±0.08 / 3.40±0.08 | 77.1±4.2% (111/144) / 4.04±0.08 / 4.04±0.08 |
| RGB-D+colored GP (TAGPoint) | 3 | 100.0±0.0% (144/144) / 5.92±0.03 / 5.92±0.03 | 96.5±2.4% (139/144) / 1.96±0.15 / 1.96±0.15 | 88.2±3.2% (127/144) / 1.07±0.18 / 1.07±0.18 | 98.6±1.2% (142/144) / 1.88±0.12 / 1.88±0.12 | 83.3±5.5% (120/144) / 2.44±0.76 / 2.44±0.76 | 79.9±2.4% (115/144) / 3.45±0.07 / 3.45±0.07 | 84.7±4.3% (122/144) / 4.01±0.05 / 4.01±0.05 |
| RGB-D+grasp | 3 | 100.0±0.0% (144/144) / 5.92±0.04 / 5.92±0.04 | 97.2±1.2% (140/144) / 1.96±0.17 / 1.96±0.17 | 87.5±2.1% (126/144) / 0.93±0.16 / 0.93±0.16 | 99.3±1.2% (143/144) / 1.89±0.04 / 1.89±0.04 | 84.0±1.2% (121/144) / 2.32±0.78 / 2.32±0.78 | 76.4±1.2% (110/144) / 3.35±0.17 / 3.35±0.17 | 85.4±3.6% (123/144) / 4.15±0.16 / 4.15±0.16 |
| RGB-D+colored grasp | 3 | 100.0±0.0% (144/144) / 5.93±0.03 / 5.93±0.03 | 98.6±1.2% (142/144) / 1.84±0.07 / 1.84±0.07 | 89.6±3.6% (129/144) / 1.15±0.13 / 1.15±0.13 | 99.3±1.2% (143/144) / 1.85±0.11 / 1.85±0.11 | 86.1±1.2% (124/144) / 2.60±0.89 / 2.60±0.89 | 79.9±1.2% (115/144) / 3.34±0.06 / 3.34±0.06 | 85.4±5.5% (123/144) / 4.09±0.10 / 4.09±0.10 |

### 8.3 lamp

每个单元格为 `SR ± checkpoint-SD (completed/attempted) / E_GT(cm) ± checkpoint-SD / TE.position(cm) ± checkpoint-SD`。

| Condition | n_train | base-bulb-push | bulb-base-pick | bulb-base-place | bulb-base-screw | hood-base-pick | hood-base-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| RGB | 3 | 97.9±0.0% (141/144) / 7.03±0.02 / 7.03±0.02 | 94.4±3.2% (136/144) / 3.00±1.42 / 3.00±1.42 | 59.0±5.2% (85/144) / 3.88±0.53 / 3.88±0.53 | 98.6±2.4% (142/144) / 6.39±0.61 / 6.39±0.61 | 87.5±7.2% (126/144) / 3.62±0.52 / 3.62±0.52 | 100.0±0.0% (144/144) / 2.46±0.02 / 2.46±0.02 |
| RGB-D | 3 | 100.0±0.0% (144/144) / 6.76±0.06 / 6.76±0.06 | 95.8±2.1% (138/144) / 2.64±0.09 / 2.64±0.09 | 72.9±6.2% (105/144) / 2.28±0.15 / 2.28±0.15 | 97.9±3.6% (141/144) / 7.18±0.60 / 7.18±0.60 | 88.9±5.2% (128/144) / 3.33±0.22 / 3.33±0.22 | 100.0±0.0% (144/144) / 2.32±0.06 / 2.32±0.06 |
| RGB-D+GP | 3 | 100.0±0.0% (144/144) / 6.84±0.02 / 6.84±0.02 | 100.0±0.0% (144/144) / 1.99±0.04 / 1.99±0.04 | 91.0±1.2% (131/144) / 1.33±0.11 / 1.33±0.11 | 98.6±1.2% (142/144) / 6.76±0.63 / 6.76±0.63 | 85.4±3.6% (123/144) / 3.46±0.19 / 3.46±0.19 | 100.0±0.0% (144/144) / 2.33±0.06 / 2.33±0.06 |
| RGB-D+colored GP (TAGPoint) | 3 | 100.0±0.0% (144/144) / 6.76±0.09 / 6.76±0.09 | 100.0±0.0% (144/144) / 2.06±0.08 / 2.06±0.08 | 75.7±10.7% (109/144) / 2.14±0.55 / 2.14±0.55 | 97.9±2.1% (141/144) / 6.28±0.95 / 6.28±0.95 | 89.6±2.1% (129/144) / 3.33±0.05 / 3.33±0.05 | 100.0±0.0% (144/144) / 2.34±0.07 / 2.34±0.07 |
| RGB-D+grasp | 3 | 100.0±0.0% (144/144) / 6.79±0.10 / 6.79±0.10 | 97.9±2.1% (141/144) / 2.37±0.37 / 2.37±0.37 | 78.5±10.5% (113/144) / 2.27±0.74 / 2.27±0.74 | 95.8±2.1% (138/144) / 7.09±0.53 / 7.09±0.53 | 87.5±3.6% (126/144) / 3.54±0.07 / 3.54±0.07 | 100.0±0.0% (144/144) / 2.39±0.03 / 2.39±0.03 |
| RGB-D+colored grasp | 3 | 100.0±0.0% (144/144) / 6.73±0.09 / 6.73±0.09 | 100.0±0.0% (144/144) / 2.07±0.25 / 2.07±0.25 | 79.2±11.6% (114/144) / 1.77±0.20 / 1.77±0.20 | 100.0±0.0% (144/144) / 6.74±1.69 / 6.74±1.69 | 88.2±3.2% (127/144) / 3.60±0.45 / 3.60±0.45 | 100.0±0.0% (144/144) / 2.40±0.11 / 2.40±0.11 |

## 9. State-bank 与恢复审计

| Task/stage | requested | valid | unique episodes | max/episode | early | middle | late | pooled | pinned restore pass | fallback used | excluded/reason |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| one_leg/top-leg-pick | 48 | 48 | 48 | 1 | 32 | 8 | 8 | 0 | 48/48 formal | no | none |
| one_leg/top-leg-push | 48 | 48 | 48 | 1 | 32 | 8 | 8 | 0 | 48/48 formal | no | none |
| one_leg/leg-top-pick | 48 | 48 | 48 | 1 | 32 | 8 | 8 | 0 | 48/48 formal | no | none |
| one_leg/leg-top-place | 48 | 48 | 48 | 1 | 32 | 8 | 8 | 0 | 48/48 formal | no | excluded=12 |
| one_leg/leg-top-screw | 48 | 48 | 48 | 1 | 32 | 8 | 8 | 0 | 48/48 formal | no | excluded=2 |
| round_table/top-leg-push | 48 | 48 | 48 | 1 | 32 | 8 | 8 | 0 | 48/48 formal | no | none |
| round_table/leg-top-pick | 48 | 48 | 48 | 1 | 32 | 8 | 8 | 0 | 48/48 formal | no | none |
| round_table/leg-top-place | 48 | 48 | 48 | 1 | 32 | 8 | 8 | 0 | 48/48 formal | no | excluded=9 |
| round_table/leg-top-screw | 48 | 48 | 48 | 1 | 32 | 8 | 8 | 0 | 48/48 formal | no | excluded=18 |
| round_table/base-leg-pick | 48 | 48 | 48 | 1 | 32 | 8 | 8 | 0 | 48/48 formal | no | excluded=2 |
| round_table/base-leg-place | 48 | 48 | 48 | 1 | 32 | 8 | 8 | 0 | 48/48 formal | no | none |
| round_table/base-leg-screw | 48 | 48 | 39 | 2 | 32 | 8 | 8 | 0 | 48/48 formal | no | none |
| lamp/base-bulb-push | 48 | 48 | 48 | 1 | 32 | 8 | 8 | 0 | 48/48 formal | no | none |
| lamp/bulb-base-pick | 48 | 48 | 48 | 1 | 32 | 8 | 8 | 0 | 48/48 formal | no | none |
| lamp/bulb-base-place | 48 | 48 | 48 | 1 | 32 | 8 | 8 | 0 | 48/48 formal | no | none |
| lamp/bulb-base-screw | 48 | 48 | 48 | 1 | 32 | 8 | 8 | 0 | 48/48 formal | no | episode-gate={"missing_fsm_geometry_completion": 5} |
| lamp/hood-base-pick | 48 | 48 | 33 | 2 | 0 | 0 | 0 | 48 | 48/48 formal | no | excluded=2 |
| lamp/hood-base-place | 48 | 48 | 48 | 1 | 0 | 0 | 0 | 48 | 48/48 formal | no | none |

## 10. Clean 结果结论

### 10.1 各 condition 的 matched-state skill completion

所有单元格均在相同的 48 个已恢复状态上评测，且每个 condition/stage 聚合 3 个训练 checkpoint 的 144 次 rollout（每个 checkpoint 对每个 state 运行一次）。最清晰的 guidance 增益出现在 `lamp/bulb-base-place`：RGB、RGB-D、RGB-D+GP、RGB-D+colored GP、RGB-D+grasp、RGB-D+colored grasp 的 SR 分别为 59.0%、72.9%、91.0%、75.7%、78.5% 与 79.2%。因此普通 GP 相对 RGB-D 为 +18.1 pp（相对 RGB 为 +32.0 pp）。

这一增益并非所有 stage 都存在：`one_leg/leg-top-place` 的 RGB-D 为 73.6%，高于四种 guidance 变体中的最高值 72.2%；round-table 的多个 pick/place stage 也只呈现小幅且不一致的差异。因此 clean matched-state 结果支持“引导在部分难放置阶段有效”，但不支持无条件地声称所有 skill 都获益。

### 10.2 tracking 与成功率是否一致

在 clean 设置中，记录级 `E_GT` 与 `TE.position` 按定义严格相等；表中的数值也逐项相同。原因是没有对输入引导施加位移，`TE` 就是相对同一 GT 引导点的末端位置误差。故 clean 表可以联合报告它们以保证指标实现一致，却不能用它们区分“跟踪了错误引导”与“没有跟踪引导”。这个区分必须留给带扰动的实验：同时报告 `E_GT(δ)`、`E_input(δ)`、增益 `G(δ)` 和实际行为位移。

### 10.3 task/stage 异质性

早期的 pick/push stage 大多已饱和（例如 one-leg 的两个 pick 与 top-leg-push 均接近或达到 100%），而 placement 的区分度最高：one-leg place 为 66.0%--73.6%，lamp bulb place 为 59.0%--91.0%。按修订后的终止步判定，三个任务最后 stage 的范围分别为：`one_leg/leg-top-screw` 97.2%--99.3%，`round_table/base-leg-screw` 77.1%--85.4%，`lamp/hood-base-place` 100.0%。此前三列全为 0 是 evaluator 在环境终止后等待下一次 annotator 调用所造成的终止顺序伪影；原始 rollout 显示终止步对应 final assembly pair 已完成，因此只修订这些记录的 success label，E_GT、TE 与非最终 stage 结果均不变。修订后的机器可读报告与逐记录审计分别为 [`report.json`](../logs/clean-skill-level-results-n48-m1-final-stage-protocol-v2-20260925/report.json)（SHA-256 `e5d7e78262aff861a39d14187e6c393004a6198375adc8ffb21a6abb75cda6c2`）和 [`correction_audit.json`](../logs/clean-skill-level-results-n48-m1-final-stage-protocol-v2-20260925/correction_audit.json)（SHA-256 `d47dc2aa50450403d7ffb76798da93de8ee1a1b852979ee8324e07cc1e325eaf`）。

### 10.4 对 noisy 与语义错误实验的具体假设

下一轮在同一 state bank 上对 guidance 施加分级位移 `δ`，并保留 clean 值作 `δ=0` 基线。主要检验为：`E_GT(δ)` 随 `||δ||` 增大、`E_input(δ)` 保持低、`G(δ)>0` 且尽量接近 1，同时记录实际行为位移。`lamp/bulb-base-place` 是首要区分 stage；还应包含一个 clean 已饱和 stage 作为对照。若出现 `E_input` 低而 `E_GT` 不随小扰动平滑变化、成功率快速下降或实际行为转向错误 part，则该模式才是语义性误导而不是正常的鲁棒跟踪。
