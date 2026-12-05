# VLM early epoch report

日期：2026-09-12

## 目的与评测口径

本报告合并 `ckpt_ver1_3000`、`ckpt_ver2_3000` 和
`ckpt_ver1_3500` 三份早期 checkpoint 实验，并补充 `ckpt_ver1_3500`
在三种 policy condition、三个 FurnitureBench 任务上的 12-rollout 对照。
重点指标是：

- 真实 Isaac Gym evaluation 的 task success rate（SR）；
- VLM 2D guidance point 相对同帧 scripted/geometry GT 的 mean/RMSE；
- VLM coarse skill accuracy，用于判断 skill collapse。

除离线 grounding 诊断外，本文所有 rollout 均是 FurnitureBench / Isaac Gym
真实仿真环境中的闭环 evaluation。VLM 预测驱动被测 policy；GT 只来自
scripted/geometry annotator，不把 VLM 输出重新标成 GT。

统一的 policy condition 为：

| Condition | 输入/训练 checkpoint | VLM 输出使用 |
| --- | --- | --- |
| `rgbd_gp` | point guidance policy | point，不使用 skill |
| `rgbd_colored_gp` | colored point guidance policy | colored point，不使用 skill |
| `rgbd_gp_skill` | point + skill policy | point + skill |

Point mean/RMSE 是每个有效 control-step 的 front-camera 像素误差。SR 按
rollout 统计；skill accuracy 按同帧 scripted shadow skill 统计。不同实验的
rollout 数量不同，单 rollout 结果只作诊断，不能与 36-rollout 正式结果做严格
显著性比较。

## Checkpoint 与部署

| Checkpoint | ModelScope / revision | 模型状态 | 评测服务 |
| --- | --- | --- | --- |
| `ver1_3000` | `ckpt_ver1_3000` / `38763512332a5c36cb6208bec77246091133d653` | `original_sft / skill_point` | 240 号机 `:8002` |
| `ver2_3000` | `ckpt_ver2_3000` / `ff22a77c597567d6af9b4d3b60f92c672ed6fc03` | `original_sft / skill_point` | 240 号机 `:8001` relaxed |
| `ver1_3500` | `ckpt_ver1_3500` / `35997ff7c7cff22eb83136fe9016e454d6c49895` | `original_sft / skill_point` | 240 号机 `:8002` |
| `last / 3779` | `ckpt_new` / `9d36062d461e6d07f78d6148bea8039e1e019f92` | `original_sft / skill_point` | 240 号机 `:8000` |

本轮 3500 评测执行节点是 `r218`（`lht-3060-12G`），仿真使用已配置的
`/home/hy/anaconda3/envs/rr` 环境；VLM 服务沿用远端 4090 上已经运行的
3500 服务，不切换 8000/8001，也不终止其他服务。

## 已完成的早期 checkpoint 结果（背景）

### ver1_3000：最小 `rgbd_gp_skill` 诊断

每个任务 1 条 rollout。三条都是真实仿真 evaluation；为避免 invalid VLM 输出
过早中止，后半程使用 relaxed diagnostic，并保留 raw prediction。

| Task | SR | Point mean/RMSE (px) | Skill accuracy |
| --- | ---: | ---: | ---: |
| `one_leg` | 0/1 | 21.13 / 23.67 | 0.8% (8/1000) |
| `round_table` | 0/1 | 33.00 / 48.55 | 26.5% (263/992) |
| `lamp` | 0/1 | 58.70 / 62.52 | 17.0% (170/1000) |
| **合计** | **0/3** | **37.62 / 47.69** | **14.7% (441/2992)** |

结论：存在明显的 task-dependent skill collapse；`one_leg` 主要塌缩到
`place`，`lamp` 大量输出 `screw`。point 在部分任务尚有有效输出，但不能
抵消 skill condition 的异常。

### ver2_3000：relaxed smoke

三种 condition × 三个任务 × 3 条 rollout，共 27 条。以下为逐 cell 结果：

| Condition / task | SR | Point mean/RMSE (px) | Skill accuracy |
| --- | ---: | ---: | ---: |
| `rgbd_gp / one_leg` | 2/3 | 131.15 / 152.68 | 16.1% |
| `rgbd_gp / round_table` | 0/3 | 43.27 / 52.28 | 6.1% |
| `rgbd_gp / lamp` | 0/3 | 72.33 / 86.34 | 37.1% |
| `rgbd_colored_gp / one_leg` | 1/3 | 148.64 / 167.47 | 34.6% |
| `rgbd_colored_gp / round_table` | 1/3 | 59.55 / 64.33 | 4.8% |
| `rgbd_colored_gp / lamp` | 0/3 | 78.82 / 97.95 | 6.6% |
| `rgbd_gp_skill / one_leg` | 0/3 | 129.22 / 146.57 | 55.8% |
| `rgbd_gp_skill / round_table` | 1/3 | 52.26 / 63.32 | 5.3% |
| `rgbd_gp_skill / lamp` | 0/3 | 74.86 / 82.69 | 11.8% |
| **全部 9 格** | **5/27** | — | — |

其中 `rgbd_gp_skill` 合计为 SR `1/9`、point mean/RMSE
`86.87/105.20 px`、skill accuracy `25.1% (2167/8634)`。该实验确认
3000 checkpoint 的问题不只出现在某一个 policy condition。

### ver1_3500：此前最小 `rgbd_gp_skill` 诊断

此前每个任务 1 条 rollout，结果为 SR `1/3`、point mean/RMSE
`49.57/63.43 px`、skill accuracy `47.2% (1156/2449)`。相对 ver1_3000，
skill collapse 明显减轻，但 point 误差没有稳定改善，因此继续进行下面的
三 condition × 三 task × 12 rollout 评测。

## ver1_3500 12-rollout 对照 last epoch（主比较）

### 实验过程与状态

本轮命令和日志位于：
`logs/vlm_early_epoch_20260912/ver1_3500_12rollouts/`。

固定配置：

- 三种 condition × 三个任务，共 9 个 cell；
- 每个 cell `n_envs=3、n_rollouts=12`，总计 108 条 rollout；
- `randomness=low`、最多 1000 control steps、VLM query interval `0`；
- VLM point projection 每个有效 pair 使用 200 个 Monte Carlo 样本；
- `annotation-source=vlm`；scripted/geometry 仅作为 shadow GT；
- relaxed diagnostic 允许 invalid/out-of-frame prediction 记录并继续运行；
- 每 cell 最多保存 10 条 rollout artifact，12 条仍全部计入 summary。

可复现 runner：
`logs/vlm_early_epoch_20260912/ver1_3500_12rollouts/tools/run_eval.sh`

单个 evaluator 内部以 `n_envs=3` 同步并行，并将三张 front/wrist 图像作为
batch 请求发送给 VLM。初始 runner 的 9 个 cell 是外层串行；15:29 起在显存
门控下增加第二个 evaluator，主 runner 负责 `rgbd_gp` 后续的
`rgbd_colored_gp`，并行 worker 负责 `rgbd_gp_skill`，两边仍各自保持
`n_envs=3`。10 分钟轮询记录在 `monitor_10min.log`。

| 时间 | 事件 | 状态 |
| --- | --- | --- |
| 2026-09-12 | 核对 r218、远端 4090、8002 readiness 与 GPU 资源 | 完成 |
| 2026-09-12 | 从既有 ver2 smoke manifest 核对三 condition 的 policy 与 flags | 完成 |
| 2026-09-12 | 建立独立 108-rollout 输出目录和具名 runner | 完成 |
| 2026-09-12 15:08 | `rgbd_gp/round_table` 在末段 VLM 请求遇到 HTTP 502 | 本次无完整 summary，作废并单独重跑 |
| 2026-09-12 15:29 | 增加第二个 `n_envs=3` evaluator 并启用统一 10 分钟监控 | 运行中，显存门控 |
| 2026-09-12 16:51 | 用户决定停止 ver1_3500 中间 epoch 测试 | 已停止；完成 4/9 cell，剩余结果不再补跑 |

用户已决定放弃中间 epoch 的进一步评测，后续实验直接采用最终 `last / 3779`
checkpoint。停止时已完成的 4 个 cell 仅作为过程记录，不用于最终模型选择或
与 last epoch 做正式汇总比较：

| ver1_3500 已完成 cell | SR | Point mean/RMSE (px) | Skill accuracy |
| --- | ---: | ---: | ---: |
| `rgbd_gp / one_leg` | 10/12 | 20.23 / 25.83 | 46.9% |
| `rgbd_gp / lamp` | 6/12 | 35.92 / 46.40 | 78.3% |
| `rgbd_colored_gp / one_leg` | 11/12 | 17.68 / 23.08 | 52.0% |
| `rgbd_gp_skill / one_leg` | 12/12 | 16.63 / 23.06 | 61.8% |

### 对比表

下表中的 last epoch 使用既有正式 `rgbd_gp_skill`/三 condition 结果，均为
36 rollouts/task。3500 测试已按用户决定停止，未完成的行保持 pending，不用于
最终选择。

| Checkpoint | Condition | 评测规模 | SR | Point mean/RMSE (px) | Skill accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| `ver1_3500` | `rgbd_gp` | 12/task | pending | pending | pending |
| `last / 3779` | `rgbd_gp` | 36/task | 63/108 (58.3%) | 28.03 / 44.20 | 51.5% (37637/73039) |
| `ver1_3500` | `rgbd_colored_gp` | 12/task | pending | pending | pending |
| `last / 3779` | `rgbd_colored_gp` | 36/task | 64/108 (59.3%) | 27.16 / 40.91 | 53.7% (38714/72028) |
| `ver1_3500` | `rgbd_gp_skill` | 12/task | pending | pending | pending |
| `last / 3779` | `rgbd_gp_skill` | 36/task | 54/108 (50.0%) | 27.25 / 42.05 | 55.6% (42552/76529) |

### 结果判断

由于 3500 测试已中止，本文不基于不完整 cell 对中间 epoch 做最终判断。后续
实验直接使用 `last / 3779`；保留的 3500 partial summary 仅用于追溯，不把
12 条与 36 条结果包装成统计显著性结论。

## 历史审计补充

### 模型文件与配置校验

| Checkpoint | model.safetensors SHA-256 | tokenizer SHA-256 | staged / manifest |
| --- | --- | --- | --- |
| `ver1_3000` | `bdcd885239162d5473dd1137670ef38080e10eb0c40c670c75594b7acfe4fc0c` | `87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4` | `/mnt/nas/share/home/hy/vlm-guidance/modelscope_hy_furniture_weights_20260912/ckpt_ver1_3000` / `manifest.original_sft_ckpt_ver1_3000.json` |
| `ver2_3000` | `2f071cead1c9cbea35a557229fea31da8ffec5b290fbf91969af0aff3be1f4ed` | 未在原报告重复记录 | `/mnt/nas/share/home/hy/vlm-guidance/modelscope_hy_furniture_weights_20260911/ckpt_ver2_3000` / `manifest.original_sft_ckpt_ver2_3000.json` |
| `ver1_3500` | `1053712f9dba15c7156a76d793f0a2959439b1ec46253d9e82435fe2a027c3b6` | `87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4` | `/mnt/nas/share/home/hy/vlm-guidance/modelscope_hy_furniture_weights_20260912/ckpt_ver1_3500` / `manifest.original_sft_ckpt_ver1_3500.json` |

三个早期 checkpoint 都是 `original_sft / skill_point / policy version 3`。
`ver1_3500` 的 `trainer_state.json` 为 `global_step=3500`、
`max_steps=3779`，其 `config.json`、`chat_template.jinja`、
`processor_config.json` 和 `tokenizer_config.json` 与 ver1_3000 相同，
因此 3000 到 3500 的主要变量是模型权重和训练状态。

### 部署与异常记录

- ver1_3000 首次严格 rollout 在 `one_leg` 第 655 步因
  `skill="invalid"` 中止，`round_table` 同类流程运行到第 767 步；之后
  切换 relaxed diagnostic，invalid prediction 记录为无 skill/无 point 并
  继续，不使用 oracle 或上一帧标签替代。
- ver2_3000 首次严格 preview 在第 8 步发现越界点 `[391.0, 214.0]`。
  relaxed preview 中 312/1000 step 越界，784/1000 step 的保存策略点为
  `None`，且 1000/1000 step 输出 `pick`；raw point 误差仍按原始输出统计，
  policy 图像 marker 只裁剪到 `[0,319] × [0,239]`。
- ver2_3000 使用 8000 严格服务和 8001 relaxed 服务；曾因候选 GPU 有
  compute PID 而 fail-closed，未终止无关进程，最终在远端 4090 GPU5
  部署成功。服务约占 4.9 GiB，8001 的 relaxed 服务使用 GPU4。
- ver1_3500 最小测试使用远端 `10.71.106.240:8002`、物理 GPU0；
  `one_leg` 在第 449 步达到成功条件后提前结束，`round_table` 和 `lamp`
  各运行到 1000 步。三任务逐项为：`one_leg` SR `1/1`、
  point `20.80/25.69 px`、skill `53.0% (238/449)`；`round_table`
  `0/1`、`38.26/52.31 px`、`28.5% (285/1000)`；`lamp` `0/1`、
  `73.79/82.58 px`、`63.3% (633/1000)`。
- 所有 rollout 的 point/skill GT 均来自同帧 scripted/geometry shadow；
  relaxed 开关只改变 invalid/out-of-frame prediction 的处理，不把预测改写
  成标签。

### 可追溯运行产物

历史三轮运行的原始 logs 仍保留在 `logs/` 下：

- `logs/vlm_ckpt_ver1_3000_20260912/`
- `logs/vlm_ckpt_ver2_3000_20260911/`
- `logs/vlm_ckpt_ver1_3500_20260912/`

本次 3500 12-rollout 运行使用独立目录
`logs/vlm_early_epoch_20260912/ver1_3500_12rollouts/`，包括 runner、
每个 cell 的 stdout 和 summary。原三份 Markdown 报告的结果、配置、异常、
结论和产物说明均已在本文件中归档；后续以本文件作为唯一报告入口。

## 来源报告与原始结果

- last epoch 正式结果：`reports/vlm_dit_guidance_eval.md`
- 新一轮 3500 原始 summary：`logs/vlm_early_epoch_20260912/ver1_3500_12rollouts/summaries/`

last epoch 正式结果报告仍保留，因为它不是本次要求合并的三个早期报告；
本文件是早期 checkpoint 的统一阅读和比较入口。
