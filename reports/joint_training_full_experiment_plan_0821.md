# 联合训练完整实验规划 0821

状态：数据配额已由用户于 2026-08-23 通过；2026-08-31 用户将本 campaign 及后续 rollout 的 annotation source 固定为 `scripted/geometry GT`，不使用 VLM，后续 launch 不再逐次确认。FurnitureBench 600 条和 ManiSkill 1,050 条均已完成正式 raw 审计；PokeCube 按用户 2026-09-03 决定单独下调为 50 条。AutoMate 排除 `00755` 后固定为 99 个任务、50 条/task，并于 2026-09-03 使用 checkpoint 训练初始化分布完成 4,950 条重采。三来源 canonical raw 现为 **6,600/6,600**。用户要求以 attempted rollouts/hour 作为 AutoMate 并行速度指标。最终数据固定为 **一份 raw pickle、五个训练 condition、默认 15 个 canonical LMDB**，其中两个 condition 放 PPU96 根盘，三个放 EPFS。

**2026-09-03 superseding decision 与执行结果：** 用户判定先前 97×50=`4,850` 条 `hardest_init` AutoMate raw 不符合 checkpoint 的训练初始化分布；旧 canonical 数据及残留 staging 已按精确路径删除，删除前清单与哈希保存在 `logs/joint-training-production-20260901/automate_hardest_deletion_20260903/receipt.md`。替代 campaign 使用训练时的 **2× default reset noise + SBC 初始化流程**、benchmark task-specific gripper width、deterministic specialist policy、scripted GT 和 raw mode=`none`，在 fresh campaign 中完成 **99×50=4,950** 条，未与旧 hardest pickle 混合。本文后续将旧 hardest 描述保留为历史诊断时，不再代表最终生产合同。

新 Codex session 不应从历史日志反推生产参数；唯一执行交接为 `reports/joint_training_data_collection_handoff.md`。本文保留任务证据、资源规划和历史诊断，若执行配置与交接文档冲突，以交接文档为准。

## 1. 数据集由什么组成

### 1.1 总量与口径

本轮只生成新数据，不复用或补标旧 pickle。排除 AutoMate `00755` 且将 PokeCube 单独改为 50 条后，物理数据集闭合为 **113 个 task、6,600 条成功轨迹、405,490 个训练 transition**；三来源均已用本轮完整 raw 实测替换历史外推：

| Environment | Task 数 | 每 task 成功轨迹 | 成功轨迹合计 | 预计 transition | 数量来源 |
|---|---:|---:|---:|---:|---|
| FurnitureBench | 3 | 200 | 600 | **251,980** | 本轮 600/600 全量 audit 实测 |
| ManiSkill | 11 | 10×100；PokeCube×50 | **1,050** | **125,856** | 11 个正式 task audit 实测；PokeCube 50 条含 1,824 transitions |
| AutoMate | 99 | **50** | **4,950** | **27,654** | 本轮 99/99 source audit 实测；明确排除 `00755` |
| 合计 | 113 | — | **6,600** | **405,490** | 三来源 canonical raw 已全部闭合 |

物理条数和训练时的 source sampling 是两件事。历史讨论中的主训练权重为 `FurnitureBench / AutoMate / ManiSkill = 50% / 35% / 15%`；精确来源是 `/home/hy/.codex/sessions/2026/08/21/rollout-2026-08-21T11-55-44-01a02275-dcb7-7191-83f8-48bfc936542f.jsonl` ordinal 10。该比例已有 sampler/DDP smoke，但仍是工程配置，不是已证明最优的比例。

randomness 合同按仿真器原生语义记录：FurnitureBench=`low`；ManiSkill 保留每个 task 的 native randomized reset，并写 `randomness_semantics=task_native`；AutoMate 复现 checkpoint 训练的 2× default reset noise + SBC 初始化流程，写 `randomness_semantics=training_2x_sbc`，并使用 deterministic specialist policy。manifest 必须记录 process seed、env index、global attempt index、初始状态 hash、2× noise resolved values 和 SBC 状态；任何 `hardest_init` AutoMate source 必须 fail-closed。

物理配额下降不改变训练时的 source sampler 权重。容量按五个 condition 管理：canonical compressed raw 仍只有一份，三来源 root 的 2026-09-03 实测合计为 **53,041,568,801 bytes（49.40 GiB）**。五套 zstd level-1 LMDB 已全部转换和验收，15 个 `data.mdb` 实际合计为 **538,868,772,864 bytes（501.861 GiB）**，每个 condition 为 100.340–100.401 GiB；这一实测值替代先前 560–610 GiB planning band。NAS canonical、PPU96 replica 与 4090 快盘 replica 的最终计数和逐 part bytes/SHA 见 §3.8。旧数据只作为步数、大小和吞吐参考，不进入本轮 manifest。

### 1.2 FurnitureBench：3 个 task

本轮 fresh v4 的 600 条正式数据共有 **251,980 transitions**，并已得到可靠的逐 task 全量统计；下面用实测值替换历史 campaign 的 328,386 aggregate 外推。

| Task | 新成功轨迹 | 规划 transition | 成功轨迹验证 | scripted 2D guidance 验证 | GPU 仿真 | 当前结论 |
|---|---:|---:|---|---|---|---|
| `one_leg` | 200 | **61,661** | v4 200/200 complete-FSM success | 全帧 strict + 重投影通过；raw mode=`none` | r218 GPU PhysX 已验证 | production raw audit 通过 |
| `round_table` | 200 | **108,849** | v4 200/200 complete-FSM success | 全帧 strict + 重投影通过；raw mode=`none` | r218 GPU PhysX 已验证 | production raw audit 通过 |
| `lamp` | 200 | **81,470** | v4 200/200 complete-FSM success | 全帧 strict + 重投影通过；raw mode=`none` | r218 GPU PhysX 已验证 | production raw audit 通过 |

首轮按用户指定复用了 `/data/hy/gpu-snatcher/auto_data_preparation.sh` 和 r218 现有 `rr` 环境。标准流程使用 4 env、`action_type=pos`、task-specific horizon/padding、low randomness，5 分 14 秒内产出 11 条成功轨迹。原始动作在 FurnitureSim 内会饱和到 `[-1,1]`；writer 现在把实际执行的 gripper 命令写入 canonical pickle。11/11 文件的 base-frame delta action、时序、GT 2D metadata 和重投影均通过，但 `--guidance-point-on-image` 在采集期把红点烧入了 front raw，因此整批 4,845-transition/3.18-GiB gate 只能作为错误证据，不能进入正式 manifest 或 LMDB。

修正后的正式合同是两阶段：`scripts/data_collection/collect_furniturebench.py` 只保存无标记 wrist/front RGB-D 和 skill/guidance metadata，并在 pickle 顶层写 `image_annotation_mode=none`；`scripts/data_collection/process_furniturebench_pickles_to_lmdb.py` 要求源 pickle 明确为 `none`，再按显式 `--image-annotation-mode` 离线绘制并把 mode 写入 LMDB metadata。首轮旧文件缺少 `none` provenance，已验证会被新 conversion runner 拒绝。

#### 固定执行入口（context 切换后仍以此为准）

FurnitureBench 后续不再直接调用 `gpu-snatcher/auto_data_preparation.sh`；它只作为参数来源参考。唯一维护入口和完整说明是 `scripts/data_collection/README.md`，执行顺序固定为：

1. annotation source 固定为 `scripted/geometry GT`；collector 必须显式传 `--annotation-source scripted`，不再逐次询问。
2. 用 `collect_furniturebench.py` 写全新 suffix。采集命令不得含任何 `*-on-image`/`grasp-part-annotate` flag；pickle 必须为 `image_annotation_mode=none`。
3. 对每个新 pickle 做 schema、GT 3D→2D 重投影和 raw-image provenance 审计。
4. 只有上述检查通过，才用 `process_furniturebench_pickles_to_lmdb.py` 离线绘图；conversion 固定要求 `--require-source-image-annotation-mode none`，并将所选 `image_annotation_mode` 写入 LMDB metadata。
5. 原始 pickle 永不原地修改；不同 raw/LMDB campaign 使用不同 suffix。首轮污染数据 `rgbd-skill-point-fb-gate-20260823-scripted` 永久排除。

本轮三任务 v2 验证的精确采集命令是：

```bash
/home/hy/anaconda3/envs/rr/bin/python scripts/data_collection/collect_furniturebench.py \
  --tasks one_leg round_table lamp \
  --target-successes 1 \
  --annotation-source scripted \
  --output-suffix rgbd-skill-guidance-metadata-fb-gate-20260823-v2 \
  --gpu 0 --n-envs 4 --randomness low
```

目检通过后的正式 200/task campaign 只更换为 `--target-successes 200` 和新的 production suffix。下面是已验证过的 `rgbd+gp+skill` 转换示例；正式流水线对 3.4 节列出的五个 mode 分别调用同一维护入口：

```bash
/home/hy/anaconda3/envs/rr/bin/python scripts/data_collection/process_furniturebench_pickles_to_lmdb.py \
  --tasks one_leg round_table lamp \
  --input-suffix <clean-raw-suffix> \
  --output-suffix <annotated-lmdb-suffix> \
  --image-annotation-mode guidance-point \
  --episodes-per-task 200
```

v2 实测结果：三任务各保存 1 条成功轨迹，共 1,445 transitions；3/3 pickle 全帧 strict audit 通过，均为 `annotation_source=scripted`、`image_annotation_mode=none`。样本 LMDB 含 3 episodes/1,445 timesteps，全量 stats/schema 校验通过，metadata 明确记录 `source_image_annotation_mode=none`、`image_annotation_mode=guidance-point`。三个 LMDB 首帧与同一 raw pickle 的离线 annotation 结果逐像素一致，源 pickle未修改；三个替换视频已由用户于 2026-08-23 目检通过。审计证据位于 `logs/joint-training-full-0821/furniturebench_metadata_v2_gate_r218_20260823/runtime/`。

### 1.3 ManiSkill：11 个 task

`预计 transition` 是每 task 100 条数据的规划值。带 `*` 的数值只是 task horizon 上界外推，因为当前没有成功轨迹，不能视为可靠容量或 ETA 证据。

| Task | Rollout policy | 20-success pilot / 原始 task success | 问题归因 | 标注结论 | 生产状态 |
|---|---|---|---|---|---|
| `LiftPegUpright-v1` | 官方 state PPO，`pd_ee_delta_pose` | reset guard 修复后 strict 20/20；目标点缓存修复后的 fresh success 1/1 | **已修复两类 annotation bug**：reset 首帧 FSM 泄漏；pick/lift target 每帧依赖当前 TCP/peg 重算而漂移 | 新轨迹 pick 5 帧与 lift/place 7 帧各自的 3D/2D target span 均为 0；pick 点距 peg 中心 0.10 m，小于 0.12 m 半长；全点在画内 | 通过；保留原始 40° front 相机，使用阶段进入时冻结的 geometry-GT target |
| `PickCube-v1` | 官方 state PPO，`pd_ee_delta_pose` | 修复 reset 泄漏后 21 attempts 得到 20 task success，strict 20/20 | **已修复 annotation FSM reset**；仅 1 条 policy fail，不是相机或投影问题 | 首 skill 20/20 为 `pick`；304/304 active 点在画内，重投影零分歧 | 通过新 20-success 复核；保留原始 40° 相机 |
| `PokeCube-v1` | 官方 state PPO，`pd_ee_delta_pose` | 相机后退 0.42 m 后，新 cohort 28 attempts 得到 20 task success，strict 20/20 | reset 泄漏与相机下缘覆盖均已解决；8 条 policy fail 与视觉无关 | 新 505/505 active 点在画内；旧 exact seeds 重跑 19/20 task success 且 19/19 strict，未复现 seed 的旧记录在新相机下重投影 15/15 可见；均零分歧 | 通过 fresh 20-success；使用 task-specific 40° 相机 |
| `PullCube-v1` | 官方 state PPO，`pd_ee_delta_pose` | strict 20/20 | 无当前阻塞 | 20 条全帧 strict pass | 通过 pilot |
| `PushCube-v1` | 官方 state PPO，`pd_ee_delta_pose` | strict 20/20 | 无当前阻塞 | 20 条全帧 strict pass | 通过 pilot |
| `StackCube-v1` | 官方 state PPO，`pd_ee_delta_pose` | strict 20/84；原始 task success 23/84（27.4%） | **主要是 policy 成功率**：61 条 task fail；另有 3 条相机拒绝 | 20 条全帧 strict pass | 达到 20 条，但采集产率仅 23.8% |
| `PegInsertionSide-v1` | 修正后的 bundled Panda MP solver | 旧实现合计 10 strict/83 attempts；3 mm 补偿修复后 fresh strict 10/11，314 秒 | 除 GPU stale OBB 外，原 solver 虽规划/抓取均成功，peg head 仍因约 3 mm 孔间隙与下垂残差撞在孔外；hole-frame z `+3 mm` 的 fresh10 配对由 1/10 提升到 6/10 | 修复版 10 条全帧通过，0 camera/annotation reject | 通过 10-success 数据与生产吞吐 gate；100 条单卡纯采集约 0.87 小时 |
| `PlaceSphere-v1` | 修正后的 bundled Panda MP solver | 新批次 20/20 strict；按用户上限选择前 10 条 | **已确认实现 bug**：OBB 中心为 builder 原点而不是 live sphere；另有单段对角搬运与释放等待不足 | 20/20 全帧通过，选择 10、排除多采的 10 | 通过；修正后当前样本成功率 100% |
| `PlugCharger-v1` | 修正后的 bundled Panda MP solver，`pd_joint_pos` | 旧实现 10 strict/202 attempts（4.95%）；修复版 fresh strict 10/97，1,215 秒 | 已补全 motion 失败传播和 grasp 验证；socket-frame z `+0.5 mm` 在 60 个配对 seed 中保留全部 7 个 baseline success 并新增 4 个。5/10 段插入均 0/4，已拒绝 | 修复版 10 条全帧通过，0 camera/annotation reject | 通过 10-success 数据与生产吞吐 gate；100 条单卡纯采集约 3.38 小时 |
| `PullCubeTool-v1` | ManiSkill bundled Panda MP solver | 0.32 m 相机下旧/新分别 19/20、18/20；改为总后退 0.42 m 后只复核三个旧失败 seed | 相机问题已关闭：`831408` 与 `832116` 实际重跑 strict pass；`832115` 本次 `screw plan failed`，但其上一轮成功记录在新标定下 259/259 重投影可见 | `831408` 为 436/436、最小边缘余量 9.31 px；`832116` 为 245/245、9.95 px；`832115` 重投影 259/259、10.72 px；均零分歧 | 通过相机/annotation gate；生产时 MP solver 偶发失败只影响吞吐，不写入数据 |
| `StackPyramid-v1` | 修正后的 bundled Panda MP solver | 新批次产出 12 条 strict；按用户上限选择前 10 条 | **已确认多处实现 bug**：stale OBB、错误绝对 push target、夹爪轴、失败后继续执行、抓取候选不足 | 12/12 全帧通过，选择 10、排除多采的 2 | 通过 10-success 数据 gate；仍有少量 base push / grasp 失败 |

最新四任务清单为 `logs/joint-training-full-0821/maniskill_remaining4_gt_20260831_v1/final_select_first_audit_20260831.json`，SHA256 为 `7ab44098de1f4a765dace2f4e62b4634ac22ccdf48f64afeac09210a4bda7902`。最终选择 **40 条、7,127 transitions、457.759 MiB**：Plug 1,643 steps，Peg 1,354，Place 1,381，Stack 2,749。40/40 均为 `annotation_source=scripted`、`image_annotation_mode=none`，无 invalid、无重复内容哈希；各 task 的最坏 front 边缘余量分别为 20.22、12.55、56.89、4.11 px，最大 3D→2D 重投影误差均小于 `4.30e-5 px`。Place 多出的 10 条和 Stack 多出的 2 条只列为 excluded，原文件未删除或移动。

对 bundled MP solver 的共同实现审计确认：GPU backend 下 `get_actor_obb()` 使用底层 PhysX component 的 builder pose，而不是 reset 后 `Actor.pose` 的 live transform。固定 seed 的 legacy OBB 与按 live pose 重建的 OBB 中心偏差为 Peg 20.5 cm、PlaceSphere 11.7 cm、PullCubeTool 22.0 cm、Stack 三块 cube 20.2/96.0/112.0 cm，旋转矩阵也明显不一致；同一检查在 `physx_cpu` 下所有中心和旋转误差均为 0。这是原版 Peg/Place/Stack 在 GPU 仿真中近乎全失败的共同上游 bug；PullCubeTool 虽绕过错误 center，仍从 stale OBB 读取 closing axis。另一个共同缺陷是示例 solver 普遍不检查所有 motion 返回值、不验证抓取稳定性，也没有单次规划超时；因此这些脚本只能作为待验证的 expert 起点，不能因“ManiSkill 自带”直接视为 production-ready。

公共 `get_actor_obb` 现已改为始终从 ManiSkill `Actor.pose` 的 live tensor transform 构建 world OBB，不再使用 GPU 下未同步的 component pose；修复后同一 GPU 对照的 OBB center 误差降到数值零。PlaceSphere 对旋转对称球体不再使用任意 OBB axis，而采用正交化后的当前 TCP closing axis；Place 固定 seeds `110–114` 为 5/5。Peg 新相机成功集合 5/5、Stack 3/3、PullCubeTool 1/2（另 1 次明确 planner failure）、Plug 正式修复后代表 success seeds 5/5。本地定向单测 14/14、236 NAS 环境同样 14/14。236 GPU0 的 fresh strict 回归 Plug/Place 各 1/1，独立审计均为 `scripted`/`none`、无 invalid/duplicate/runtime error；证据为 `logs/joint-training-full-0821/maniskill_common_bugfix_20260831_v1/common_bugfix_gpu0_v1_audit.json`。GPU0 运行时由 handoff 无空窗交接，结束后 full reservation 恢复到约 18.3 GB。

Peg 的新增阶段诊断进一步把低产率定位到物理插入，而不是 planner、相机或标注：四个失败 seed 的 reach/grasp/pre-insert/insert 均返回成功并保持抓取，但插入后 peg head 仍停在孔外 8.0–9.8 cm；插入前 z 残差约 2.4–4.1 mm，已接近或超过 3 mm 单边间隙。hole-frame z 补偿的固定 7-seed 对照中，2 mm 为 5/7、3 mm 为 6/7；独立 fresh10 配对从 0 mm 的 1/10 提升到 3 mm 的 6/10。将 3 mm 写入 solver 后，正式 RGB-D/压缩/strict collector 在 seeds `843101–843111` 中得到 10/11 success、314 秒，10/10 pickle 审计通过。对应 10 条为 1,363 transitions、78,254,944 bytes，最小 front 边缘余量 43.95 px，最大重投影误差 `2.39e-5 px`。该补偿只作用于 Panda/PhysX expert 的执行目标；skill annotation 仍使用任务的名义孔中心 geometry GT，没有把 solver 调参常数变成新的 annotation source。

Plug 修复版的正式 strict collector 在 seeds `840101–840197` 中得到 10/97 success、1,215 秒，10/10 pickle 审计通过；共 1,600 transitions、99,819,468 bytes，最小 front 边缘余量 38.90 px，最大重投影误差 `2.50e-5 px`。两项均为 `annotation_source=scripted`、`image_annotation_mode=none`，无 invalid、重复哈希、runtime error/warning 或 camera reject。完整 A/B、strict manifest 与 job results 固化在 `logs/joint-training-full-0821/maniskill_solver_bugfix_20260831_v2/`；Peg/Plug audit 文件 SHA256 分别为 `33587500697e3919f4d9a60513686f2a4a2b78b52d8ea0bfd64077731112182f`、`13ffbbdcd066a4cf38f9ff0f56c54116f0cc30d9e11780d2fc607394e7c20688`。

2026-08-23 的首批足量 pilot 共保存 **132 条新 success、8,042 transitions**。所有保存文件均为 `annotation_source=scripted`、`image_annotation_mode=none`，全帧 active point 在 224×224 内；独立 3D→2D 最大重投影误差为 `4.613e-5 px`。但它发生在 reset guard 修复前，`PickCube/PokeCube/PullCubeTool` 的跨 episode skill 状态可能错误；该批只保留为历史诊断，不进入本轮生产 manifest，也不能再用“凑够 20 个可见样本”证明这三项语义正确。2026-08-23 历史 manifest 为 `logs/joint-training-full-0821/maniskill_20success_pilot_20260823/runtime/audit_manifest.json`。

问题样本检查视频位于 `logs/joint-training-full-0821/videos/maniskill_problem_review_20260823/mp4/`，三栏固定为 wrist raw｜front raw｜pickle→video 时由 offline annotation util 绘制的 front guidance point。PPO 短轨迹提供 5 fps 慢放版；`PlugCharger` 和 `PullCubeTool` 使用 15 fps：

- `PickCube-v1-success-slow.mp4`、`PokeCube-v1-success-slow.mp4`、`StackCube-v1-success-slow.mp4`。
- `PlugCharger-v1-success.mp4`、`PullCubeTool-v1-success.mp4`。
- `LiftPegUpright-v1-success-slow.mp4` 仅是 2026-08-22 的历史 smoke。2026-08-29 新诊断视频为 `logs/joint-training-full-0821/videos/lift_peg_upright_camera_20260829_v1/mp4/LiftPegUpright-v1-seed824102-diagnostic.mp4`；它是 `diagnostic_only=true`，不进入数据 manifest。

这些视频展示的是被 strict gate 接受的成功例子。三个 0-success solver task 与相机拒绝样本没有保存 production pickle。对应的失败视频流程已固化为 `logs/joint-training-full-0821/tools/collect_maniskill_diagnostic_pickle_236.py`、`render_maniskill_diagnostic_video.py` 和 `run_maniskill_problem_video_diagnostics_then_reserve_gpu2_236.sh`：只写独立 diagnostics 根并标记 `diagnostic_only=true`，绝不进入数据 manifest；中栏保持 raw front，右栏先使用标准 annotation util，对画外 GT 另加明确标为 `DIAG offscreen` 的边界箭头。

Lift seed `824102` 已于 2026-08-29 用 scripted/geometry GT 单独补录：11 steps task success，12 个 observation 的 front point 全部有限且在 224×224 内。`--num-eval-steps` 与诊断 `--max-steps` 默认值已按用户要求从 50 统一改为 400，并由 236 单测 `2 passed`；但任务注册的 `max_episode_steps=50` 仍会 truncation，因此这项改动不是 Lift 的修复依据。其余待补录案例为 PlugCharger `823601`、PegInsertionSide `825105`、PlaceSphere `825201`、StackPyramid `825501`。

2026-09-01 的视频目检暴露了 Lift 的第二类语义问题：旧 pick target 在每次 annotation query 时用当前 TCP 姿态重新求 grasp frame，导致进入抓取前最后一帧横跳约 12.6 cm；lift target 又由当前 peg/TCP 每帧重算，看起来随夹爪移动。修复后 pick、lift、rotate、lower 均在阶段进入时缓存 geometry-GT target，并在 reset 或 grasp loss 时失效；pick 的初始 intended near-end grasp 语义没有改变。fresh seed `850201` 为 1/1 success，pick 5 帧和 place 7 帧的 3D/2D span 均为 0，最小 front 边缘余量 26.10 px；pick 点距 peg 中心 0.10 m，位于 0.12 m 半长内。本地完整 annotation 测试为 57 passed，source/video audit 均通过。证据与替换视频位于 `logs/joint-training-full-0821/videos/lift_guidance_semantics_fix_20260901_v1/`；旧统一目录 Lift 视频已被该 fresh 视频取代。

2026-08-31 用正式 PPO generator 新增的 pre-validation 证据复现并定位了旧结论：修复前在原始 40° 相机下取 20 条 task success，只有 1 条 strict pass；但 19 条失败轨迹的 observation 0 已错误进入 `place`，使用高度约 0.34–0.39 m 的目标并投影到图像上边界外，只有第一条从 `pick` 开始。记录的 2D point 与独立 3D→2D 重投影完全一致，因此不是投影器把可见点误判为画外。根因是前一 episode 的 grasp/contact 状态在 reset 后首次 annotation query 仍可能为真，使已重置为 `PICK` 的 FSM 立即跳到 `LIFT/PLACE`。FSM 现在仅对刚 reset 的 env 抑制一次 `PICK→LIFT` 转移；同一 guard 也加入 `PickCube/PokeCube/PullCubeTool`。本地完整 annotation 测试为 56 passed；236 上 annotation 定向测试为 7 passed、PPO generator 为 3 passed、MP generator 为 6 passed。Lift 修复后以新 seeds `831101–831120` 重跑：20/20 task success 全部 strict pass，首个 active skill 为 `pick` 的计数是 20/20，248/248 active 点几何可见且被记录，独立重投影零分歧，首个点距图像边缘的最小余量为 13.63 px。两轮清单分别位于 `logs/joint-training-full-0821/lift_visibility_recheck_20260831/v1/audit_manifest.json` 与 `v2/audit_manifest.json`；两轮均为隔离的 `diagnostic_only` 输出，不进入 production manifest。

同日三任务 fresh recheck 固定使用 `annotation_source=scripted` 和原始 40° front 相机，并按“恰好 20 条原始 task success”保留 strict gate 前证据：Pick 为 20/20，Poke 为 13/20，PullCubeTool 为 12/20；三项首个 active skill 都是 20/20 `pick`，记录与几何重投影分歧均为 0。20-seed 覆盖计算表明，若只沿原光轴扩大方形 FOV，Poke 覆盖当前样本至少需 48.51°（留 8 px 为 51.77°），PullCubeTool 至少需 65.57°（留 8 px 为 69.50°）；这些只是相机候选，不会未经目检写回。审计清单和逐 seed JSON 位于 `logs/joint-training-full-0821/three_task_visibility_recheck_20260831_v1/`。相机拒绝代表视频位于 `logs/joint-training-full-0821/videos/poke_pull_camera_review_20260831_v1/mp4/`：Poke seed `831301` 在 `push` 阶段从下缘出界，PullCubeTool seed `831402` 在 `push` 阶段从左侧出界；两者均为 `diagnostic_only=true`。

用户目检后只沿原光轴后退相机，朝向与 40° FOV 均不变；task-specific override 保证其他任务继续使用原相机。Poke 总后退 0.42 m：新 20 task success 全部 strict pass；旧 20 exact success seeds 中 19 个成功复现且 19/19 strict，seed `831323` 本次 policy task fail，但其旧记录的 15 个 active 3D 点用新相机标定重投影后 15/15 可见。PullCubeTool 先总后退 0.32 m，旧 exact 20 中 19/20 strict、新 20 中 18/20 strict，剩余三条后续 `push` 点最坏 `u=-3.93 px`；随后按用户要求改为与 Poke 相同的总后退 0.42 m，并只复核这三个失败 seed。`831408` 与 `832116` 实际重跑分别 436/436、245/245 active 点可见且 strict pass，最小边缘余量为 9.31、9.95 px；`832115` 本次 MP `screw plan failed`，未产生 task success，但其上一轮成功记录的 259/259 active 3D 点在 0.42 m 新标定下重投影全部可见，最小余量 10.72 px。由此 Pull 相机/annotation 项关闭，`832115` 只保留为 solver 吞吐证据。完整 old/new 证据位于 `logs/joint-training-full-0821/poke_pull_retreat_old_new20_20260831_v1/`，定向三 seed 证据位于 `logs/joint-training-full-0821/pull_retreat042_failed3_recheck_20260831_v1/`；全部标注均为 `scripted` 且 recorded-vs-geometry 分歧为 0。

这次 old/new 复核入口已固化为 `logs/joint-training-full-0821/tools/run_poke_pull_retreat_old_new20_then_reserve_gpu2_236.sh`：旧 cohort 使用上一轮清单中的 exact success seeds 并逐 seed `max-attempts=1`，新 cohort 使用不重叠 seed 连续收集 20 个原始 task success；四组分目录、分别审计且不读取旧 pickle。0.42 m Pull 三 seed 定向复核入口为 `run_pull_retreat042_failed3_then_reserve_gpu2_236.sh`。两个 runner 的第三参数均强制为 `scripted`，使用 handoff 占卡、精确结束上一 GPU2 session，结束后恢复全显存 reservation。所有输出均在独立 diagnostics 根，不进入 production manifest。

这套复核流程已固化：正式 PPO/MP generator 分别支持 `--diagnostic-task-successes` 和 `--attempt-diagnostics-dir`，因此 strict reject 也会留下 3D point、相机标定、记录 2D 与独立重投影证据；`run_three_task_visibility_recheck_then_reserve_gpu2_236.sh` 串行复核并恢复占卡；`analyze_maniskill_camera_coverage.py` 汇总多 seed FOV 边界；`run_three_task_problem_videos_then_reserve_gpu2_236.sh` 与 `render_maniskill_diagnostic_video.py` 生成 wrist raw｜front raw｜离线 annotation 三栏视频。上述 runner 都要求第三个参数显式为 `scripted`，输出根存在时 fail-closed，并保持 diagnostic 与 production manifest 隔离。

PlugCharger 的 2026-08-31 首轮本地阶段诊断使用既有 `rr-maniskill`、3060 GPU 和 4 个固定 seed，不写 pickle、不记录图像。4/4 均完成 reach、grasp、pre-insert 且保持抓取；失败样本最终停在目标前约 17–18 mm，姿态偏转约 0.14–0.25 rad，正好对应双插脚在窄孔入口碰撞。该小组对额外保持、插入降速、固定偏置、overshoot、抓取倾角和闭环重算没有给出稳定正结果，因此这些候选当时均未直接写入。随后扩大到三个互不重叠的 20-seed 配对组，socket-frame z `+0.5 mm` 合计把 7/60 提升到 11/60 且保留全部 baseline success，才据此进入正式 solver；5/10 段插入在反例中为 0/4，保持拒绝。阶段证据在 `logs/joint-training-full-0821/plug_solver_stage_diagnosis_20260831_v1/`，扩大 A/B 与 strict 吞吐证据在 `maniskill_solver_bugfix_20260831_v2/`。

交互相机工具已固化为 `scripts/data_collection/debug_maniskill_camera.py`，并按用户要求固定在 r218 本地桌面运行，不占用或释放 236 的四卡 reservation。后续本地 ManiSkill 调试固定复用已有 `/home/hy/anaconda3/envs/rr-maniskill`，其当前可用合同为 Python 3.11.15、ManiSkill 3.0.1 editable source `/data/hy/ManiSkill`、SAPIEN 3.0.3、Gymnasium 1.3.0、NumPy 1.26.4 和 OpenCV 4.11.0.86，`pip check` 无冲突；不再为单次相机或诊断任务重复新建环境。工具循环重放 seed `824102` 的官方 state PPO 成功 pickle，强制要求顶层 `annotation_source=scripted`；为避免本地依赖/动力学差异把相机检查变成失败的重新 rollout，最终模式逐帧写回 pickle 中保存的 Panda qpos 和 peg pose，并把保存的 geometry-GT guidance point 从 base frame 还原到 world frame。写回检查的 qpos 误差为 0、peg pose 矩阵最大误差为 `5.96e-8`；本地 GUI 日志明确为 `source=scripted backend=physx_cpu replay=recorded_state frames=12 checkpoint=provenance_only`，每轮固定打印 11 transitions、`success=True` 后自动重播。checkpoint 只核对并记录 policy provenance，不在相机工具中重新推理。`P` 暂停、`R` 重播、`C` 保存 viewer proposal；显式 `--apply-on-confirm` 时才写回 `camera_contract.py`。viewer 在 scene attach 后强制恢复与数据相同的 40° FOV 和 800×800 方形 viewport，避免 SAPIEN 默认 90° viewer 造成视觉合同不一致。3060 只承担 Vulkan 显示渲染；不可清空 `CUDA_VISIBLE_DEVICES`，否则 SAPIEN 看不到渲染设备。滚轮默认 `--scroll-speed 0.02`（每格 2 cm），按住 Shift 时为每格 2 mm。单条循环回放只用于语义和构图目检，不能替代多 seed pre-validation 覆盖率审计；本轮已恢复并保留原始 FB 对齐的 40° 相机，不采用手工调整的 proposal。

其余诊断采用 handoff→精确结束旧 reservation→并行或串行诊断→恢复全显存 reservation。annotation source 已固定为 scripted/geometry GT，不再逐次确认；仍须根据当前 reservation session 更新精确命令，以下旧批量命令仅留作流程参考，不应直接复制运行：

```bash
tmux new-session -d -s rr_joint0821_maniskill_problem_videos_gpu2 \
  "bash /home/hy/rr_joint_0821_20260822/run_maniskill_problem_video_diagnostics_then_reserve_gpu2_236.sh \
  2 rr_joint0821_maniskill_20success_gpu2 scripted"
```

#### 固定 pilot 入口与当前执行边界

236 上唯一使用的干净环境为 `/mnt/nas/share/home/hy/miniconda3/envs/rr-maniskill-gpu-0821-20260822`，source copy 为 `/home/hy/rr_joint_0821_20260822/ManiSkill`。6 个 PPO checkpoint 位于 `/home/hy/rr_joint_0821_20260822/assets/maniskill/<task>/ppo_pd_ee_delta_pose_ckpt.pt`；5 个 MP task 使用该 source copy 内置的 Panda solver。PPO 与 MP 的生成入口分别固定为 `scripts/data_generation/generate_ppo_pickle.py` 和 `scripts/data_generation/generate_pickle.py`。

所有 pilot 都不读取旧 pickle。2026-08-31 用户把当前验证上限改为 **每 task 最多选择 10 条新的 strict-pass 成功轨迹**；已启动而多采的 Place/Stack 文件保留并在清单中显式 excluded，不删除、不计入 selected。生产数据目标仍是本节表中的 100/task；Peg/Plug 已用修正后的 expert 各自重测 10 条 strict success，不能把验证上限误写成正式 quota。

四卡通用 runner 为 `logs/joint-training-full-0821/tools/run_maniskill_mp_chain_then_reserve_236.sh`，服务器副本位于 `/home/hy/rr_joint_0821_20260822/`。它既支持精确旧 tmux session，也支持经命令行核验为对应 GPU `occupy_one_gpu_236.py` 的 `pid:PID` 接管；两种路径都必须先建立 2 GiB handoff，任务结束或收到信号时先确认 full reservation ready 才释放 handoff。固定行为如下：

1. annotation 参数只接受 `scripted`，generator 同样要求显式 `--annotation-source scripted`。
2. 每个 run tag 使用独立 fresh shard；存在同名输出就 fail-closed，不拼接旧 pickle。
3. raw pickle 只保存原始 RGB-D 与 skill/guidance metadata，顶层强制 `image_annotation_mode=none`；marker 只在 pickle→LMDB 阶段绘制。
4. Peg 每个 seed 使用独立进程和 600 秒边界，隔离 MPLib 偶发卡死；其他任务可 batch。
5. 每张共享 GPU 在 collector 前后由 2 GiB handoff 与 full reservation 无空窗交接，`EXIT/HUP/INT/TERM` 都恢复占卡；只结束精确旧 session/PID。
6. `audit_maniskill_mp_shards.py --select-first` 审计所有生成文件，按稳定路径顺序选择每 task 前 10 个 valid 文件，并保留 excluded 和 runtime warning。

### 1.4 AutoMate：99 个 assembly task（排除 `00755`）

每个保留 ID 的生产目标相同：**50 条新成功轨迹、暂按 1,000 transitions/task 规划**。原始 100 个 ID 都有两个 checkpoint 文件、抓取参数和 `disassemble_traj.json`；排除 `00755` 后，正式 99-task 子集的这些输入也是 99/99 完整。按训练 TensorBoard 的 `successes/iter ≥ 0.8` 门槛，正式子集中有 69 个 final-ready，18 个训练末尾回落，12 个从未达阈值。这里的“回落/低成功率”来源是各 task `summaries/events.out.tfevents.*` 中的训练标量，不是本轮重新 rollout 的实测成功率。训练时 `if_sbc=true`，正式采集也必须复现该训练初始化：**2× default reset noise + SBC**，并使用 deterministic specialist policy；训练标量只用于估算获得 50 条成功轨迹所需的 attempts，不作为并行速度指标。

低指标 20 task 的历史 checkpoint 已进一步逐一检查：训练根及 NAS 镜像中每个 task 只保留 `Assembly.pth` 和 `last_Assembly_ep_100_*.pth`；两者都记录 epoch 100，且 20/20 的模型 tensor 完全一致（最大绝对差为 0）。`Assembly.pth` 是 rl_games 按 rolling mean reward 覆盖的 best 文件，不是按 `successes/iter` 峰值保存；因此即使 TensorBoard 显示更早 epoch 的 success 更高，也没有对应权重可直接换用。本轮按用户决定保留这些模型；hardest-distribution rollout 仅作为历史诊断，正式 attempts/成功率必须来自 training-2×+SBC 重采。

本轮历史抽查选择 final `successes/iter` 最低的 20 个模型做 fresh rollout。19/20 在关闭 SBC 的 hardest-init 下取得成功；代表性的低产率项为 `00110` 第 66 次成功、`00192` 第 34 次、`00863` 第 26 次、`00855` 第 17 次，其余 15 个均在 13 次以内成功。唯一例外 `00755`：deterministic hardest 110/110 失败，两个独立 stochastic hardest cohort 合计 200/200 失败，因此不能把它写成“成功率略低”。同一 checkpoint 在明确开启 SBC 后第 5 次取得成功，只证明 checkpoint 加载、资产、GPU 相机、GT guidance 与 pickle writer 可工作；该文件和一条完整 75-step hardest failure 都固定为 `diagnostic_only`。用户现已决定排除 `00755`，它不再进入正式 task list、配额、相机调试样本、ETA 或 manifest。完整历史证据仍保留在 `logs/joint-training-full-0821/automate_training_checkpoint_inventory_20260831.json`、`logs/joint-training-full-0821/automate_review_checkpoint_pair_audit_20260831.json`、`logs/joint-training-full-0821/videos/automate_low_success_review_20260831_v1/selection_provenance.json` 与 `logs/joint-training-full-0821/videos/automate_00755_full_failure_20260901_v1/`。

| 类别 | ID（已覆盖正式 99 task） | 每 ID 目标/step | 成功与 GPU/2D 结论 |
|---|---|---|---|
| final-ready，69 个 | `00004 00007 00014 00015 00021 00028 00030 00042 00074 00077 00078 00083 00103 00133 00138 00143 00163 00175 00186 00187 00190 00211 00213 00255 00256 00293 00296 00308 00319 00320 00329 00340 00345 00346 00417 00422 00426 00437 00470 00471 00480 00499 00514 00553 00559 00581 00597 00615 00649 00652 00659 00681 00686 00700 00726 00731 00768 00783 00831 00860 01036 01041 01053 01079 01092 01102 01125 01129 01136` | 50 / 约 1,000 | `00211` 四卡各 1/1 仅为 pipeline smoke；69 个 task 均需进入正式 attempt manifest |
| 曾达标但 final 回落，18 个 | `00016 00032 00062 00141 00210 00318 00360 00444 00446 00486 00506 00537 00614 00638 00648 01026 01029 01132` | 50 / 约 1,000 | NAS 未保留 success 峰值 epoch；先用现存 `Assembly.pth` 实测，只有无法产出时才进入续训/补 checkpoint 分支 |
| 从未达阈值，12 个 | `00081 00110 00117 00192 00271 00301 00388 00410 00703 00741 00855 00863` | 50 / 约 1,000 | 不再以 0.8 阈值阻塞；低产率只通过 `ceil(50/p_i)` 增加 attempt 预算 |

AutoMate 的 annotation 对正式 99 个 task 使用同一个几何合同：skill=`insert`，3D target 为 fixed asset insertion tip，2D 为保存标定下的同帧 front 投影。NAS 中正式子集 99/99 的 checkpoint、抓取参数和 disassembly JSON 完整，但通用 AutoMate USD/OBJ 原先依赖官方 Omniverse S3，236 无法直连；本轮由 r218 从同一官方 URL 下载低指标 review 20 task 的 200 个资产文件，并合入隔离的本地 Isaac 5.1 bundle。整个 bundle 共 227 个文件、约 97 MiB，runner 在接管 GPU 前执行 SHA-256 全量校验，不修改既有 `00211` 最小包。

这里的 **task-specific width** 不是 socket 宽度、插入容差，也不是 policy action 的额外输入；它是 reset 抓取 plug 前 Franka 两个手指各自张开的 joint target。运行时代码读取当前 task 的 `plug.obj`，取其 y 向 axis-aligned bounding-box 宽度 `y_extent`，计算 `min(0.04, y_extent / 1.25)`，把结果同时赋给左右 finger joint；机械手随后移动到 grasp pose，并在 0.25 s 内把 joint target 收到 0。因此它主要改变 reset 接触过程和最终抓取初态，而不改变 RGB-D 标注、scripted guidance 或成功判定。当前实测值为：`00410=0.0353176 m/finger`（总指间目标约 70.6 mm，plug y extent 44.1 mm）、`00863=0.0268064 m/finger`（总指间约 53.6 mm，plug y extent 33.5 mm）。两者在靠近前都比 plug 宽，不能据现有数据诊断为“开度不够所以夹不住”；反而 `00015=0.0081968` 的总开度约 16.4 mm，小于这两个 plug，若它改变成功率，更可能是提前碰撞/预压和 reset 抓取姿态被改变。`get_gripper_open_width()` 及 `min(0.04, y_extent/1.25)` 公式来自 IsaacLab 合入 AutoMate 的原始 benchmark 实现（commit `2fcc635b93`）；本轮修复只让它加载 `retrieve_file_path()` 真正解析出的 OBJ，公式没有变化。硬写 `00015=0.0081968` 或旧缓存 `00211=0.0060264` 都不是 benchmark 规定值，而是 compatibility diagnostic override。

训练指标也不支持“policy 根本没学会”这一结论：00410 的 `rewards/iter` 由观测区间最低 321.02 升到最终 468.36、峰值 473.46，`successes/iter` 最终 0.618、峰值 0.651；00863 的 reward 最终 518.01、峰值 519.12，success 最终 0.597、峰值 0.626。两个 checkpoint 都是 epoch 100，best/final 模型 tensor 相同。此前 `no SBC + hardest_init + deterministic` 只是现已作废的诊断分布；它与训练成功率的差异说明 policy 对 reset/distribution 敏感，也正是正式数据改回 `training_2x_sbc + deterministic` 的依据。不能单凭 width A/B 断言根因就是掉件。checkpoint 的 `env.yaml` 会在环境构造前保存，因此其中残留的 `assembly_dir=00015` 不能单独证明运行时使用了 00015；当前代码按 `assembly_id` 在环境构造时同步到 task-specific USD/OBJ。历史训练时 width 所用 OBJ 没有被显式写入 provenance，因原 benchmark 的 basename cache 逻辑而存在不确定性，这也是不能把 compatibility width 冒充 benchmark GT 的原因。

AutoMate 的共享 front camera 调试流程已固化为 `scripts/data_collection/debug_automate_camera.py`，固定在 r218 本地使用已有 `/home/hy/anaconda3/envs/rr-isaaclab` 和 3060，不新建环境。相机调试样本固定为保留任务 `00410` 的 hardest-init 成功轨迹（43 transitions / 44 frames），不得使用已排除的 `00755`。用户于 2026-09-01 批准 v2：`AssemblyCameraCfg.front.offset.pos=(1.05,0,0.315)`，OpenGL quaternion 为 `(0.5434064844747748,0.4524482209388897,0.45244822093888976,0.5434064844747747)`，即相对原配置向任务靠近 15 cm、向上 8 cm，intrinsics 不变。配置已写入本地 IsaacLab 并精确同步到 236；两端文件 SHA256 均为 `52b3204b8f07346ca04aa2e3566200271e03228db703d7011f6b6f80b405124f`。不传 camera override 的回归视频 `logs/joint-training-full-0821/automate_front_camera_shared_applied_20260901_v1/00410-shared-v2-applied.mp4` 为 44/44 frame 点在画内、`scripted`、raw mode=`none`。正式 99-task 小批 gate 仍需验证 task 分布覆盖，但不得再把 v2 描述为未批准 candidate。

历史低指标 20 个视频位于 `logs/joint-training-full-0821/videos/automate_low_success_review_20260831_v1/mp4/`，固定三栏为 wrist raw｜front raw｜pickle→video 阶段离线绘制的 front GT point。保留的 19 个 hardest-init fresh pickle 均为 `annotation_source=scripted`、`image_annotation_mode=none`、success=true，所有 observation 的 front point 在 224×224 内，内容哈希唯一；MP4 19/19 可解码。`00755.mp4` 的 2 帧 SBC diagnostic 和完整 75-transition hardest failure 只保留为排除依据，均不得进入正式 manifest。

#### 多 env attempted-rollout 吞吐与生产选择

速度基准固定统计 **attempted rollouts/hour**；成功率不参与“是否加速”的判断，只在后续用 `attempts_i=ceil(50/p_i)` 把每 task 的 50 条成功配额换算成 attempt 数。长 horizon 任务 `00110` 的 attempted rollout 通常跑满 75 steps；collection wall time 包含 reset、policy/render、record、episode finalization，以及碰巧保存成功轨迹时的同步 xz 写入，不含 Isaac app 启动和进程退出。

| envs/GPU | Attempts | Collection wall time | Attempted rollouts/hour | 去掉首 batch 后 | 峰值显存 | 相对 1 env |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 172.722 s | 166.7 | — | 约 10.2 GiB | 1.00× |
| 2 | 8 | 94.505 s | 304.7 | — | 约 10.3 GiB | 1.83× |
| 4 | 32 | 214.243 s | 537.7 | 543.8/h | 10,442 MiB | 3.22× |
| 8 | 32 | 152.783 s | 754.0 | 765.7/h | 10,856 MiB | 4.52× |
| 16 | 32 | 115.989 s | **993.2** | **1009.5/h** | 11,646 MiB | **5.96×** |
| 32 | 64 | 219.439 s | 1049.9 | 1150.8/h | 13,656 MiB | 6.30× |

easy task `00211` 的固定 16-attempt 对照也得到 1/2/4/8 env 分别 472.5/632.1/902.3/1057.8 attempts/hour。64/64 保存文件通过独立 RR strict audit，payload hash 64/64 唯一；每个 env 设置内部 initial-state hash 16/16 唯一；3D→2D 误差为 0，camera geometry 未混入 env origin。由此生产默认值定为 **每张 4090 一个 Isaac 进程、每进程 16 env**。32 env 相对 16 env 的总增益仅 5.7%，只用于预计至少需要约 256 attempts 的长任务；不要在同一张 4090 上起多个 Isaac 进程。

当前多 env collector 是 diagnostic process-local override，**不能直接进入生产**。正式开跑前必须在 IsaacLab 的维护入口实现 `--num-envs`、regex parent cameras、per-env recorder、精确 50-save cap、bounded background validation/xz writer，并保持 `num_envs=1` 向后兼容；随后重跑 schema/provenance/camera/重复性 gate。同步 batch 多出的 success 只能记为 `excluded`，正式 selected 必须恰好 50。

本轮 236 production runner 固化为 `logs/joint-training-production-20260901/tools/run_automate_production_then_reserve_236.sh` 的 runtime snapshot。正式数据固定 `deterministic + training_2x_sbc`；runner 在接管 GPU 前逐项核对 2× 参数、SBC、源码/工具/资产 hash 和 99-task 集合。collector 在独立进程组中运行，收到 `EXIT/HUP/INT/TERM` 时先终止精确 collector 进程组，再确认 full reservation ready 后释放 2 GiB handoff，避免 Isaac 子进程延迟退出造成显存占用随后跌落。

## 2. 生产前最小验证与需用户讨论的问题

每个 task 只做与造数据直接相关的最小 gate：

1. 每个 task 先生成至少 1 条本轮新 success；失败 task 记录 attempts、wall time 和明确错误后停止。FurnitureBench 使用 `gpu-snatcher/auto_data_preparation.sh` 的标准 4-env batch，因此首批实际得到 4/4/3 条。
2. 每条都验证 `annotation_source=scripted`、active frame 有有限且在 224×224 内的 2D point，并由同帧 GT 3D point/相机标定重投影一致。
3. 日志证明使用 GPU physics/render，没有 CPU fallback；保存 attempted rollouts、attempted rollouts/hour、transitions、字节数和 selected/excluded 数。成功率只用于配额所需 attempt 数，不作为并行速度指标。
4. 每个 environment 选样本生成三栏视频（wrist raw｜front raw｜annotation util front point）供用户目检。FurnitureBench v2 与 ManiSkill 11/11 task 已确认；AutoMate 历史低指标抽查只作为诊断。2026-09-03 的正式 4-env gate 已在 `00004` 上以 `training_2x_sbc` 得到 4/4 success，并通过 schema、scripted/source、raw-none、随机化/SBC manifest 和 4/4 file/payload/initial-state uniqueness 审计；随后才允许 99-task fresh rollout。
5. ManiSkill 正式 quota 为 10 个 task 各 100 条、PokeCube 单独 50 条；AutoMate 正式 quota 为 50 条/task。AutoMate 并行 gate 使用固定 attempted-rollout 数，不能为了测速度先造一批未批准的 production 数据。历史 pilot 只作为既有证据，不进入新 manifest。

LiftPegUpright 的相机项已经关闭：原始 40° 相机能完整覆盖修复后的 GT target；旧 1/20 是 FSM reset 状态泄漏，随后发现的横向跳点/随夹爪漂移则来自 target 每帧重算。两者均已在 annotation 实现中修复，不需要用户继续手调相机。最新 pickle 的 pick 帧 0–4 中，3D point 固定为 `[0.76677674, 0.06642199, 0.02500001]`，front 2D 固定为 `[156.04062, 196.89694]`；用户目检中“pick 没有点”来自标准 annotation util 的 2 px、50% alpha 标记与蓝色 peg 对比不足，而不是点缺失。另生成白色外环加红色十字的 review-only 视频用于目检，既不修改 raw pickle，也不改变正式 pickle→LMDB 标注定义。

当前需要与用户讨论、不会擅自改视觉定义的事项：

| 问题 | 已知事实 | 需要的选择 |
|---|---|---|
| r218→NAS durable write 卡住 | 512 MiB payload 已写入，但 `fdatasync` 超过 400 秒仍处于 NFS `D` 状态 | NAS 恢复后再过小批 durable-write gate；未恢复前不能正式开全量采集 |

## 3. 可用资源、NAS 和总耗时

### 3.1 当前资源

| 节点 | GPU | 当前状态 | 环境/用途 |
|---|---|---|---|
| r218 | RTX 3060 12 GB ×1 | FurnitureBench 4 env、`low` randomness；也承担本地检查 | 使用既有 `/home/hy/anaconda3/envs/rr`，本地 NVMe `/tmp` 约 202 GiB 可用 |
| 236 | RTX 4090 24 GB ×4（GPU0–3） | 当前跑 ManiSkill，随后由同一 handoff 跑 AutoMate；原始数据闭合后整组切换为训练资源池 | AutoMate/ManiSkill 使用既有 NAS Conda；训练复用该机已确认环境，数据热层为 `/home/hy` 所在 SATA SSD RAID |
| PPU96 | PPU 96 GiB ×2 | 数据传输完成后作为训练资源池；每张物理 PPU 已验证最多两个独立 world-size=1 slot | 复用 `/mnt/cpfs/users/hy/robust-rearrangement-custom/.venv` 与 PPU SDK；根盘只保留最多两个 condition 热副本 |
| NAS | `/mnt/nas/datasets_tmp` | 236 实测为 `10.71.106.245:/volume2/datasets_tmp` NFSv4.1，约 19 TiB 可用 | 作为 canonical raw、五套 LMDB、manifest 和日志存储；预留 2.0 TiB |

用户批准后，本轮使用的 campaign 根为：

```text
/mnt/nas/datasets_tmp/rr_joint_training_0821_scripted_prod_<launch-date>_v1/
  raw/{furniturebench,maniskill,automate}/
  processed/lmdb/<condition>/{furniturebench,maniskill,automate}.lmdb/
  manifests/
  logs/
  staging/
```

2026-09-02 复核时，r218 的 `/mnt/nas/datasets_tmp` 已是 `10.71.106.246:/volume2/datasets_tmp` NFSv4.1，但挂载为只读；236 的同一路径是 `10.71.106.245:/volume2/datasets_tmp` 且可写。因此 r218 直接读取和校验 canonical raw，在本地 NVMe 串行构建一个 LMDB，再通过 236 写入 NAS `.incoming`；r218 从只读挂载复核 SHA/schema/loader，最后由 236 原子改名并写 completion marker。禁止把只读挂载误判成可写路径，也不为此修改系统 mount。

GPU0–3 是共享资源。collector 暂停、退出或 task 切换时，必须先恢复占卡脚本并确认显存，或用一个串行 runner 无空窗衔接下一 task；不得让卡在两个进程之间空出来。原始数据闭合后，这四张卡仍由本 campaign 保留：只有 ManiSkill、AutoMate 的精确配额、scripted audit、NAS raw marker 和本地 staging cleanup 全部通过，才从 collection handoff 原子切换到 training reservation；不能因为 collector 进程暂时退出就释放给其他作业。GPU4–7 不属于本计划。只停止精确 tmux session/run ID，不按用户名杀进程。

### 3.2 NAS 瓶颈和落盘方式

此前卡住的是 volume1 `/mnt/nas/share` 的 durable flush，不能直接外推到本次 volume2 `/mnt/nas/datasets_tmp`。正式启动 gate 是从 r218（挂载恢复后）和 236 分别对 **精确 volume2 路径**做 disposable write→`fdatasync`→read→SHA-256 探针，并记录 durable MiB/s；探针不通过就不启动生产。

生产落盘使用有界流水线：

- 每个 collector 写本地 fresh staging，完成 strict audit 后由独立 uploader 传 NAS；不在 NAS 上做四路无界随机写。
- 236 四卡 aggregate staging 上限约 **16–20 GiB**，uploader backlog 接近上限时暂停对应 lane，并先恢复精确 GPU reservation。
- r218 优先使用约 202 GiB 空闲的 NVMe `/tmp`，不用约 179 GiB 空闲的旋转 `/data` 盘构建大 LMDB。
- 每个 closed shard 记录源文件列表、字节数和 manifest hash；上传后按 `du -sh`、manifest/SHA 对账，再释放 staging。
- volume2 的实际 durable throughput 记为 `B` MiB/s 后，传输 ETA 用 `bytes/B` 更新；在探针前不沿用旧 volume1 的 3–20 MB/s 区间。

### 3.3 采集 ETA

本节保留的是正式启动前的容量模型和调度方法；生产后的当前缺口与修订 ETA 以 §3.8.6 的带时间戳执行基线为准。

2026-09-03 的 AutoMate 重采决策使旧 hardest ETA 失效。上一轮 97 个已完成但现已判废的文件对应 13,344 attempts、9.13 GPU·h 纯 collection，按 task mix 加权为 1,461 attempted rollouts/GPU·h；其中 resume wave 的 96 次 task 进程总墙钟为 11.67 GPU·h，扣除 8.81 GPU·h collection 后，Isaac 启停/收尾约 2.86 GPU·h（约 107 秒/task）。训练 TensorBoard 的 99-task final scalar 换算为 5,684 理想 attempts，按 16-env batch 收尾取整为约 6,768；正式以 7,000–10,000 attempts 预留。4×4090 的已验证 aggregate 约 5,845 attempts/h；r218 3060 在 4/8-env gate 通过后按额外 300–600 attempts/h 规划。因此纯 rollout 约 1.1–1.7 小时，计入 99 次 app 启停、strict/xz、NAS 上传和 source audit 后，**中心墙钟 2.5–3.5 小时，保守窗口 4–5 小时**。3060 gate 失败时退回四张 4090，预计只增加约 10–25 分钟，不阻塞重采。

AutoMate 第 `i` 个 task 的计划公式为：

```text
attempts_i = ceil(50 / p_i)
total_attempts = sum(attempts_i)
pure_rollout_hours = total_attempts / sum(active GPU attempted-rollout throughput)
```

四张 4090 均按 16 env、每卡实测 993.2 attempts/hour 估算。下表是对 4,950 总配额的一次性 aggregate scenario 换算；正式执行仍按 task 分别取 ceiling，因此最终 attempts 可能略高：

| 用于换算配额的 aggregate success rate | 4,950 success 所需 attempts | 纯 4-GPU rollout 时间 |
|---:|---:|---:|
| 80% | 6,188 | 1.56 h |
| 50% | 9,900 | 2.49 h |
| 30% | 16,500 | 4.15 h |
| 10% | 49,500 | 12.46 h |

另加约 0.7–1.7 小时同步 strict validation/xz 写入，以及 99 个 task 的 app 启停/NFS tail 约 0.5–2 小时。当前 AutoMate 中心窗口为 **6–9 小时**；若 aggregate attempts 接近 10% 场景，则为 **15–20 小时**。这里始终以 attempted rollouts/hour 报告并行速度；`p_i` 只改变 attempts 总量。

| 工作 | 当前计算窗口 | 说明 |
|---|---:|---|
| FurnitureBench 600 success / r218 3060 | 6–12 h | 历史同规模 9 h 35 min；low randomness、4 env |
| AutoMate 4,950 success / 4×4090 + 3060 | **已于 2026-09-03 18:47 闭合** | 89 task 由 4×4090（16 env）完成，10 task 由 3060（4 env）完成；6,408 attempts，正式 weighted throughput 1,826.99 attempts/lane·h |
| ManiSkill 1,050 success | 已于 2026-09-03 闭合 | 10 task×100 + PokeCube×50；Poke 四卡 rollout 后严格选择 46 条新数据并与原有 4 条合并 |
| 全 campaign 纯计算 | **约 8–16 h** | 3060 与四张 4090 重叠；极低 AutoMate 产率另计 |

调度采用 longest-processing-time-first：四个低产率 AutoMate task 先分散到四卡，每个 lane 完成后从剩余队列领取 predicted attempts 最大的 task；AutoMate 长尾收缩后，把 1–2 张卡切给 ManiSkill 难项。每个 lane 使用具名 tmux，记录 host、物理 GPU、Git commit、环境绝对路径、checkpoint hash、seed、env index、global attempt index、selected/excluded 和滚动 ETA。运行中每关闭一个 task 就用实际 attempts/time 更新剩余 ETA；不等整批结束才汇报。

### 3.4 五个 condition、15 个 LMDB 的构建与大小

最新 RR writer 使用 per-frame lossless zstd：`--frame-compression zstd --frame-compression-level 1`。三个来源的 source pickle 始终只有一份，且保持 `image_annotation_mode=none`；五个 condition 从同一份 raw 离线渲染，不复制或原地修改 pickle。condition 与物理图像 mode 固定如下：

| 训练 condition | 物理目录名 | `image_annotation_mode` | 默认物理 LMDB 数 | PPU96 层级 |
|---|---|---|---:|---|
| `rgbd+skill` | `rgbd-skill` | `none` | 3 | `/` 根盘 |
| `rgbd+gp+skill` | `rgbd-gp-skill` | `guidance-point` | 3 | `/` 根盘 |
| `rgbd+colored gp` | `rgbd-colored-gp` | `guidance-point-colored` | 3 | EPFS（当前挂载点 `/mnt/cpfs`） |
| `rgbd+grasp-part` | `rgbd-grasp-part` | `grasp-part` | 3 | EPFS（当前挂载点 `/mnt/cpfs`） |
| `rgbd+grasp-part colored` | `rgbd-grasp-part-colored` | `grasp-part-colored` | 3 | EPFS（当前挂载点 `/mnt/cpfs`） |

对应训练开关固定为：

| 物理目录名 | `guidance_point` | `skill` | `gp_colored` | `grasp` | `grasp_colored` | `grasp_part` |
|---|---:|---:|---:|---:|---:|---:|
| `rgbd-skill` | F | T | F | F | F | F |
| `rgbd-gp-skill` | T | T | F | F | F | F |
| `rgbd-colored-gp` | T | F | T | F | F | F |
| `rgbd-grasp-part` | F | F | F | F | F | T |
| `rgbd-grasp-part-colored` | F | F | T | F | T | T |

每个 condition 默认包含 FurnitureBench、ManiSkill、AutoMate 各一个 LMDB，即 **5×3=15 个 canonical LMDB**。LMDB 保留统一的 skill/guidance low-dimensional metadata，训练开关决定实际输入；普通 GP 同时启用 point 与 skill，colored GP 用颜色编码 skill，两个 grasp-part condition 分别使用普通/colored grasp-part 输入。condition、物理 mode、训练开关和 provenance 必须一一对应，不能只改目录名。

2026-09-02 对本轮 production raw 做了 read-only 五模式 smoke：FurnitureBench lamp 348 帧（含 178 个 pick/place）、ManiSkill Peg 119 帧（含 50 个 pick）和 AutoMate 9 帧均能渲染全部五种 mode，`missing_grasp_geometry=0`，且 `none` 模式逐像素保持原图。另用一条 AutoMate production pickle 实际写出五个临时 zstd LMDB；五套 full-stats、condition/provenance/hash reader 均通过且 `data.mdb` hash 各不相同，临时 LMDB 随后删除。构建器会在每个 source 闭合后重跑 raw render gate；最终逐帧转换本身仍是全量 fail-closed 检查。

| 范围 | Episodes | Transitions | 当前 zstd 中心估计 |
|---|---:|---:|---:|
| 一个 condition：FurnitureBench | 600 | **251,980（本轮 raw 已实测）** | `rgbd-skill` 实测 69.95 GiB；其余 mode 暂按 70–96 GiB |
| 一个 condition：ManiSkill | 1,050 | **125,856（本轮 raw 已实测）** | 暂按约 35–40 GiB，首个实际 LMDB 完成后替换 |
| 一个 condition：AutoMate | 4,950 | **27,654（本轮 raw 已实测）** | 暂按约 7–10 GiB，首个实际 LMDB 完成后替换 |
| `rgbd-skill` condition 合计 | 6,600 | **405,490** | **约 112–120 GiB**；FB part 已实测 |
| 其余单个 condition 合计 | 6,600 | **405,490** | **约 112–122 GiB** |
| 五个 condition 合计 | **33,000 个 condition-episode** | **2,027,450** 个 condition-transition | **暂估约 560–610 GiB** |

旧规划的 145–230 GiB/condition 作为保守上界，不直接乘成已发生占用；每个新 mode/source 完成后都按实际 compressed bytes/frame 更新 ETA 和空间。2026-09-03 的 canonical raw 已全部实测：FurnitureBench 36.60 GiB、ManiSkill 7.44 GiB、替代 AutoMate 5.36 GiB，合计 **49.40 GiB**，不再沿用 350–450 GiB。加当前 LMDB planning band 560–610 GiB 后，NAS 稳态约 **610–660 GiB**；再考虑正在写入的 part、日志、manifest、失败证据和安全余量，campaign 仍预留 **2.0 TiB**。

构建按 source-major 顺序进行：每个 source 闭合后只做一次 raw manifest/hash/provenance gate，再串行渲染五个 condition。r218 `/tmp` 一次只保留一个 `.building.lmdb`；该 LMDB 经 236 写入 NAS、通过 hash/schema/loader gate并生成 completion marker 后，才删除本地派生副本并构建下一个。默认不拆分；若 FurnitureBench 单 LMDB 的实测大小使 r218 不能保留至少 40 GiB 安全余量，则在写入前暂停，更新本报告的 part 数、路径、空间与验收表并取得用户批准，不能由构建器自动增加 shard。

每个输出从 fresh `.building.lmdb` 开始，禁止 overwrite；依次验证精确 episode/task/count、source manifest/hash、`scripted`、source mode `none`、condition 对应的 output mode、zstd metadata、全量 stats、action/state/depth/order 等价和 loader/training-reader smoke。每个 condition/source 都单独记录 `data.mdb` bytes、SHA-256、本机/NAS/PPU audit 与 completion marker。

### 3.5 PPU96 容量与交付

正式执行前完整阅读 `reports/claude/ppu96_single_card_4way_zstd_runbook.md`。规划时 RR `main` 为 `bfc2ca8`，已包含该 runbook 及 native zstd writer/reader；上传前在 PPU96 用 clean worktree/clone materialize 审计后的最新 commit，不能覆盖远端 RR 现有 tracked/untracked 修改。

PPU96 上传器于 2026-09-03 启动前实测：`/root` 所在根盘 **776 GiB 可用**，EPFS `/mnt/cpfs` 约 **50 TiB 可用**（`df -h` 口径；与 `/mnt/workspace` 同一共享文件系统）。根盘在任一时刻最多保留两个 condition，按当前实测/外推暂估占用 **224–240 GiB**，完成后预计仍余 **536–552 GiB**，高于 runbook 的 100 GiB 安全线；因此当前明确结论是**两套 condition 放得下，不需要用户先迁走根盘已有数据**。上传器在每个 LMDB 传输前仍按“payload bytes + 100 GiB 根盘余量”动态 fail-closed，不能靠估计硬塞。后三个 condition 暂估占用 **336–366 GiB**，先放 EPFS并保留至少 1 TiB 动态余量。EPFS 是持久 queue，不是 PPU 的训练热层；后续 condition 必须在前一 condition 完成、checkpoint 验收和根盘 cleanup-complete 后复制到 `/root`，不能直接跨共享文件系统训练。

目标布局固定为：

```text
/root/rr-local-data/processed/joint_training_0821/
  {rgbd-skill,rgbd-gp-skill}/{furniturebench,maniskill,automate}.lmdb/

/mnt/cpfs/users/hy/rr-local-data/processed/joint_training_0821/
  {rgbd-colored-gp,rgbd-grasp-part,rgbd-grasp-part-colored}/
    {furniturebench,maniskill,automate}.lmdb/
```

每个闭合 LMDB 由能直接读取 canonical NAS 的 r218 传到对应目标的 `.lmdb.incoming/`，不经过控制工作站中转，使用 resumable `rsync -aP --partial --append-verify`。目标端核对 bytes、`data.mdb` SHA-256、condition/mode/provenance、metadata validator 和 loader smoke 后原子改名并写 `.transfer-complete`。NAS 是 canonical copy；PPU96 根盘和 EPFS 是训练副本。

r218→PPU96 的短 probe 曾测单流约 0.81 MiB/s、四流 aggregate 约 0.91 MiB/s；首份 production rsync 曾短时达到 3.3–3.7 MiB/s，但发生多次重连，不能把该峰值当成稳定吞吐。继续使用单流顺序断点续传；按当前 560–610 GiB planning band 和首份累计表现，含重连、逐 LMDB SHA/loader 校验与发布的中心操作窗口按 **4–7 天**，链路退化时仍保留 **10–13 天**保守界。后续每个实测 part 都更新剩余窗口。

### 3.6 训练资源池、236 快盘和数据队列

#### 3.6.1 实测容量与旧 med 清理边界

2026-09-02 在 236 重新确认：hostname `10-71-106-236`、用户 `hy`；`/home/hy` 与 `/` 都位于 `/dev/sda2`，底层 `sda` 为 `ROTA=0` 的 7 TiB ext4 SATA SSD RAID。`reports/lmdb_io_benchmark_report.md` 的历史实测为约 4.9 GB/s 顺序读、16-worker 4 KiB 随机读约 706 MB/s。它明显快于 HDD，但高并发随机 IOPS 会饱和，因此只作为有上限的本地训练热层，不把 NAS mount 或 symlink 伪装成快盘。

实时 `df` 为 61,360,504,832 bytes（57.15 GiB）可用；主机有 503 GiB 内存、`MemAvailable` 约 439 GiB。当前 joint campaign staging 约 2.63 GiB，ManiSkill 工作树约 0.85 GiB，不是盘满主因。已精确定位下列六个此前 med 训练数据副本：

| 可清理集合 | 精确范围 | bytes | GiB |
|---|---|---:|---:|
| colored grasp-part 4 shards | 同一父目录 `/home/hy/med0801-fast-data/data/processed/diffik/sim/lamp-one_leg-round_table/rollout/med/success/` 下精确的 `rgbd-skill-grasp-part-colored-shard-1.lmdb`、`shard-2.lmdb`、`shard-3.lmdb`、`shard-4.lmdb` | 351,721,672,704 | 327.57 |
| colored guidance-point shard 2 | `/home/hy/robust-rearrangement-custom/data/processed/diffik/sim/lamp-one_leg-round-table/rollout/med/success/rgbd-skill-point-colored-shard-2.lmdb` | 63,058,194,432 | 58.72 |
| colored guidance-point shard 4 | `/home/hy/robust-rearrangement-custom/data/processed/diffik/sim/lamp-one_leg-round_table/rollout/med/success/rgbd-skill-point-colored-shard-4.lmdb` | 43,913,564,160 | 40.90 |
| **合计** | 6 个精确目录 | **458,693,431,296** | **427.19** |

med-0801 的 8/8 实验已经完成，最终 checkpoint 均通过本地归档审计；盘点时没有活动 `bc_ddp`/`torchrun`，当前用户可见的 `/proc/*/maps` 和 fd 也没有命中六个 `data.mdb`。由于该机进程表较大，逐目录 `fuser` 在 5 秒内超时，不能把这次筛查代替删除时的 reader gate。用户允许删除这些旧 med 训练副本，但删除延迟到第一批新 LMDB 已在 NAS 验收、准备向 236 落盘时执行；不为了“先腾着”提前删除。执行者必须：

1. 重新核对 hostname/user/mount、上述六个目录均为真实目录而非 symlink，且字节数仍与台账一致；禁止用 glob 扩大范围。
2. 以足够超时重新确认没有 med trainer/tmux、没有 `data.mdb` open fd 或 mmap；适用时保留旧 upload-complete/aggregate-ready marker 摘要，并保留最终 checkpoint audit 引用。任一 reader 检查超时都按 gate 未通过处理。
3. 先写 `cleanup_receipts.tsv` 的 `planned` 行，再只删除这六个绝对目录；不删除当前 joint staging、代码、环境、checkpoint 或不在表中的旧数据。
4. 删除后记录实际 `df` 增量和 `deleted_at`，状态改为 `verified`。按当前快照，理论可用空间约 520,053,936,128 bytes（484.34 GiB），但后续 placement 只能使用删除后的实时 `df`。

236 的热层固定为**最多两个完整 condition**。两个计划热 condition 目前暂估 **224–244 GiB**；每次 transfer reservation 必须扣除现有 `.incoming`、其他 owner 预留和 checkpoint 临时空间，并保证完成后至少 **120 GiB** 可用。第三套即使按低估可能写得下，也会突破既定并发与安全余量，禁止同时驻留。

#### 3.6.2 初始 placement 与训练波次

NAS 始终保存 15 个 LMDB 的 canonical copy；PPU96 根盘和 236 SSD 只保存可释放的训练副本。初始 placement 固定如下，选择顺序参考 `reports/med_train_med_eval_0828.md` 的历史 med 结果，仅用于让更有信息量的 condition 尽早开跑，不把历史成功率当成本轮结论：

| Condition | NAS canonical | PPU96 持久/queue | 初始训练热层 | 初始执行资源 |
|---|---|---|---|---|
| `rgbd-skill` | 3 LMDB | `/root` | PPU `/root` | PPU 0，world-size=1 |
| `rgbd-gp-skill` | 3 LMDB | `/root` | PPU `/root` | PPU 1，world-size=1 |
| `rgbd-colored-gp` | 3 LMDB | EPFS | 236 `/home/hy/rr-local-data/processed/joint_training_0821/rgbd-colored-gp/` | 236 GPU0–1，两卡 DDP |
| `rgbd-grasp-part-colored` | 3 LMDB | EPFS | 236 `/home/hy/rr-local-data/processed/joint_training_0821/rgbd-grasp-part-colored/` | 236 GPU2–3，两卡 DDP |
| `rgbd-grasp-part` | 3 LMDB | EPFS | 首轮不复制；NAS/EPFS queue | 首个通过 release+cleanup gate 的资源 |

第一波最多同时跑四个不同 condition。第五个 condition 不绑定固定机器：如果 PPU 先完成，则验收 checkpoint、删除一个已释放的根盘副本，再从 EPFS 复制 `rgbd-grasp-part` 到 `/root`；如果 236 的一个两卡 job 先完成，则验收 checkpoint、删除对应本地热副本，再从 NAS 复制到 236 SSD。两条路径都必须经过 `.incoming`、bytes/SHA、metadata/condition/provenance、loader smoke、原子发布和 `.placement-ready`，不能直接从 NAS/EPFS 训练。

PPU96 已验证的上限是两张物理 PPU 上 `2+2` 个独立 world-size=1 slot，但本轮首波只有两个位于根盘的不同 condition，因此先一张物理 PPU 跑一个 condition；额外 slot 保留，不擅自增加重复 seed 或改变科学矩阵。236 使用通用训练指南已经验证的两卡 DDP 入口，首波为 `GPU0–1` 与 `GPU2–3` 两个 job。所有卡在 collection→training 和 wave1→wave2 之间由精确 reservation/handoff 保护，不用 dummy workload 冒充训练，也不占用 GPU4–7。

跨节点比较默认统一：同一 RR commit/patch manifest、condition flag、seed policy、3000 epochs、100 steps/epoch 和 **global batch 256**；236 两卡时 per-rank batch 为 128，PPU world-size=1 时为 256。该值来自 PPU96 已验证配置，正式训练启动前仍需在科学矩阵中确认。236 在真实 joint LMDB 到位后必须先跑同配置的单 job 100-step 和双 job 100-step 压力 gate，记录 aggregate steps/s、每 job step time、iowait/IO PSI、内存/swap 和 GPU utilization；若双 job aggregate 吞吐没有高于单 job，或出现持续资源压力，不得只为“占满四卡”硬开两路，需保留四卡 reservation 并调整并发/worker 后重新审批。

#### 3.6.3 NAS 登记与状态机

236 是 `/mnt/nas/datasets_tmp` 的 RW 端，r218 对同一 volume2 只读；训练 placement 的 NAS 台账由 236 单写，其他节点只追加独立 receipt 后由 coordinator 合并。固定目录为：

```text
/mnt/nas/datasets_tmp/rr_joint_training_0821_scripted_prod_20260901_v1/
  manifests/training_placement/
    asset_registry.tsv
    transfer_queue.tsv
    training_queue.tsv
    cleanup_receipts.tsv
    reservations/
    receipts/{ppu96,4090_236}/
```

`asset_registry.tsv` 每行至少登记 `condition, source, canonical_nas_path, bytes, data_mdb_sha256, source_manifest_sha256, annotation_source, image_annotation_mode, rr_commit, state`；placement/queue 再登记 `target_host, target_path, storage_tier, reserved_bytes, owner_run_id, queued_at, transfer_started_at, verified_at, consumer_run_id, released_at`。状态只允许按下列方向推进：

```text
nas_verified -> queued -> reserved -> transferring -> local_verified
             -> training_reserved -> training_running -> checkpoint_verified
             -> released -> cleanup_complete
```

`.incoming` 不算资产，`.placement-ready` 不等于可删除 canonical；任何训练副本都只有在最终 checkpoint、W&B/run 状态、无 reader 和 cleanup receipt 全部闭合后才能释放。NAS 中未轮到的所有数据都可以长期保持 `queued`，但必须有 bytes/SHA 和 owner/reservation，不能靠目录名或口头记录判断进度。

每次大文件传输前仍重新确认两端 hostname/user、目标 mount/空间和实际网络路径：peer 传输先做 `tailscale ping`，只有 direct 才直接开大流；NAS→236 则重新核对当前 RW NFS mount 并做小文件 durable/throughput probe。规划盘点时 r218 的 Tailscale daemon 不可访问，因此本节不把任何历史 Tailscale 路径当作当前事实；路径 gate 不通过时只保持 `queued`，不启动传输。

### 3.7 当前执行授权与 gate

用户已经明确批准开始数采、传输与训练并要求持续监督。数据生成和传输阶段现已闭合：**15 个 LMDB 全部在 NAS 验收；PPU96 根盘两套/EPFS 三套全部发布并有 15 份 transfer receipt；4090 快盘层 15 份 replica 全部发布并有有效 placement receipt**。训练仍是独立 gate：必须使用固定 50%/35%/15% source sampler、batch 512 和 W&B online，完成后逐 run 验收 W&B history、checkpoint 可加载性、bytes/SHA、总时间及 release receipt；数据传完不等同于训练完成。

### 3.8 最终交付清单与逐项验收表

#### 3.8.1 `condition`、`part`、`LMDB` 和副本的固定口径

- 一个 **condition** 是一个逻辑训练数据集，共 5 个。
- 每个 condition 固定包含 3 个 **source part**：`furniturebench`、`maniskill`、`automate`。
- 每个 part 是一个独立 LMDB 目录，内部有一个主 `data.mdb`、一个 `lock.mdb` 及 metadata；默认不再拆成 shard。
- 因此唯一逻辑数据为 **5 conditions × 3 parts = 15 个 LMDB**，每个 condition 恰好 3 个 part。
- NAS、PPU96、4090 快盘上内容相同且 hash 相同的目录只是 replica，不增加逻辑 LMDB 数。初始计划下限为 36 个物理目录；最终实际验收为 **45 个有效物理 LMDB 目录副本**：NAS canonical 15、PPU96 15、4090 快盘层 15。232 `/data` 上额外存在的 3 个 HDD 重复副本已有 `.hdd-invalid` 记录，不计入有效快盘副本。
- 当前空间和单 part 上界允许不拆分。若任一 FurnitureBench `.building.lmdb` 会使 r218 `/tmp` 低于 40 GiB，或实际单 part 无法通过目标盘余量 gate，必须在写入前暂停、更新本表并取得批准；不得静默把 15 个改成更多 shard，也不得用同名 `part-1/part-2` 绕过验收。

最终验收采用下列计数口径，不能把“逻辑 LMDB”和“跨存储副本”混在一起：

| 交付对象 | 唯一内容数 | 当前验收副本数 | 固定拆分/位置 | 验收结果 |
|---|---:|---:|---|---|
| canonical raw pickle set | 1 | 1 | 三 source、6,600 个 pickle；不按 condition 复制 | 6,600 files、111 unit receipts、3 source receipts |
| condition | 5 | — | 每个 condition 固定 3 个 source part | 5/5 |
| logical LMDB / `data.mdb` | 15 | — | 5 conditions × 3 source parts；每 part 恰好一个 `data.mdb` | 15/15，禁止隐式 shard |
| NAS canonical LMDB 目录 | 15 | 15 | 每个逻辑 LMDB 一份 canonical | 15 final dirs、15 NAS receipts |
| PPU96 replica | 15 | 15 | `/root` 6（2 conditions），EPFS 9（3 conditions） | 15 final dirs、15 transfer receipts |
| 4090 快盘层 replica | 15 | 15 | 230 `/data` 3；232 `/home` NVMe 6；236 `/home` SSD 6 | 15 final dirs、15 有效 placement receipts |
| **全部有效物理 LMDB 目录** | **15 unique hashes/contents** | **45** | NAS 15 + PPU96 15 + 4090 快盘 15 | **45/45 可反查 canonical SHA** |

#### 3.8.2 原始 pickle 中间交付

raw pickle 只交付一套，不随 condition 复制。最终应有 **6,600 条**：FurnitureBench 600、ManiSkill 1,050、AutoMate 4,950。逐级交付如下：

| Source | 组织方式 | 成功轨迹 | unit `SHA256SUMS`/receipt | 当前完整容量估计 |
|---|---|---:|---:|---:|
| FurnitureBench | 3 task × 200，统一 source root | 600 | 1 | 36.60 GiB（已实测） |
| ManiSkill | 10 task × 100 + PokeCube × 50 | **1,050** | 11 | 约 6.5–8 GiB |
| AutoMate | 99 task × 50 | 4,950 | 99 | **5,754,373,711 bytes / 5.36 GiB 实测** |
| **合计** | 113 个 task 单元 | **6,600** | **111 个 unit manifest/receipt** | **53,041,568,801 bytes / 49.40 GiB 实测** |

每个 source 还必须有一份 aggregate manifest/bundle hash 和 source-complete receipt，因此除 111 个 unit receipt 外，最终另有 **3 份 source-level receipt**。每条 pickle 均检查 `annotation_source=scripted`、顶层 `image_annotation_mode=none`、无 VLM metadata、task/randomness/seed/attempt/initial-state 唯一性、完整 FSM、相机标定、2D bounds/null 语义及同帧 3D 重投影。raw 是所有五个 condition 的唯一来源；15 个 LMDB 全部验收前不得删除 canonical raw。

#### 3.8.3 15 个逻辑 LMDB 的逐项 ledger

NAS 路径统一为 `<NAS>/processed/lmdb/<condition>/<source>.lmdb/`。表中容量是 zstd level 1 的交付前估计，最终验收必须用 `stat data.mdb` 和 `du -sB1` 替换估计值；同一 source 在不同渲染 mode 下可能有少量差异。

| # | Condition | Part/source | Episodes | `data.mdb` 实际容量 | NAS / PPU96 | 4090 当前快盘位置 |
|---:|---|---|---:|---:|---|---|
| 1 | `rgbd-skill` | `furniturebench` | 600 | 75,107,962,880 / 69.95 GiB | `PASS / PASS`（`/root`） | 230 `/data` PASS |
| 2 | `rgbd-skill` | `maniskill` | 1,050 | 22,980,558,848 / 21.40 GiB | `PASS / PASS`（`/root`） | 230 `/data` PASS |
| 3 | `rgbd-skill` | `automate` | 4,950 | 9,651,224,576 / 8.99 GiB | `PASS / PASS`（`/root`） | 230 `/data` PASS |
| 4 | `rgbd-gp-skill` | `furniturebench` | 600 | 75,119,992,832 / 69.96 GiB | `PASS / PASS`（`/root`） | 232 `/home` NVMe PASS |
| 5 | `rgbd-gp-skill` | `maniskill` | 1,050 | 22,987,722,752 / 21.41 GiB | `PASS / PASS`（`/root`） | 232 `/home` NVMe PASS |
| 6 | `rgbd-gp-skill` | `automate` | 4,950 | 9,652,068,352 / 8.99 GiB | `PASS / PASS`（`/root`） | 232 `/home` NVMe PASS |
| 7 | `rgbd-colored-gp` | `furniturebench` | 600 | 75,120,115,712 / 69.96 GiB | `PASS / PASS`（EPFS） | 236 `/home` SSD PASS |
| 8 | `rgbd-colored-gp` | `maniskill` | 1,050 | 22,987,816,960 / 21.41 GiB | `PASS / PASS`（EPFS） | 236 `/home` SSD PASS |
| 9 | `rgbd-colored-gp` | `automate` | 4,950 | 9,652,068,352 / 8.99 GiB | `PASS / PASS`（EPFS） | 236 `/home` SSD PASS |
| 10 | `rgbd-grasp-part` | `furniturebench` | 600 | 75,144,667,136 / 69.98 GiB | `PASS / PASS`（EPFS） | 236 `/home` SSD PASS |
| 11 | `rgbd-grasp-part` | `maniskill` | 1,050 | 23,007,961,088 / 21.43 GiB | `PASS / PASS`（EPFS） | 236 `/home` SSD PASS |
| 12 | `rgbd-grasp-part` | `automate` | 4,950 | 9,652,068,352 / 8.99 GiB | `PASS / PASS`（EPFS） | 236 `/home` SSD PASS |
| 13 | `rgbd-grasp-part-colored` | `furniturebench` | 600 | 75,144,052,736 / 69.98 GiB | `PASS / PASS`（EPFS） | 232 `/home` NVMe PASS |
| 14 | `rgbd-grasp-part-colored` | `maniskill` | 1,050 | 23,008,423,936 / 21.43 GiB | `PASS / PASS`（EPFS） | 232 `/home` NVMe PASS |
| 15 | `rgbd-grasp-part-colored` | `automate` | 4,950 | 9,652,068,352 / 8.99 GiB | `PASS / PASS`（EPFS） | 232 `/home` NVMe PASS |

最终实际汇总：5 个 condition 分别为 100.340–100.401 GiB，NAS 15 个 canonical `data.mdb` 合计 **538,868,772,864 bytes / 501.861 GiB**。PPU96 `/root` 6 个 part、EPFS 9 个 part均已完成，最新 transfer snapshot 的 15 行 bytes/SHA 全部与 canonical 相等；4090 快盘层 15 个有效 placement 也全部通过。232 `/data` 上 3 个重复 HDD 副本不属于训练快盘交付，不计入上述数量。

#### 3.8.4 每个 LMDB part 的验收项

最终验收按上表 #1–#15 逐行执行，不接受只报 condition 总数。每行必须同时填写并通过：

1. `state=nas_verified`，最终目录存在，`.building`/`.incoming` 不作为完成；同级没有 owner 冲突或失败 marker。
2. episode 总数和逐 task 数严格等于本表；episode ID、source pickle hash 和顺序无重复/缺失。
3. `annotation_source=scripted`；source mode=`none`；输出 `image_annotation_mode` 与 condition matrix 精确一致；VLM metadata 不存在。
4. frame compression 精确为 `zstd` level 1；RGB-D、action、robot state、skill、guidance geometry、camera calibration 的 leading dimension/schema/full-stats 通过。
5. `data.mdb` bytes、`du -sB1`、SHA-256、source manifest bundle SHA、RR/collector commit、writer runtime 和完成时间已登记。
6. core validator、campaign validator、loader smoke 均通过；五个 condition 的 `data.mdb` hash 不得因错误复用同一渲染输出而意外相同。
7. NAS canonical 验收后才可创建 replica；PPU/236 逐 replica 核对相同 bytes/SHA、目标为本地快盘或批准的 EPFS tier、余量 gate 通过，并各写一份 receipt。

#### 3.8.5 最终中间件、最终数据与完成定义

> **阶段说明（2026-09-07 更新）**：本节的 15 份 canonical、PPU96 15 份 replica 和 4090 15 份快盘 replica，是 ModelScope 发布前必须逐项通过的**数据生成/传输验收基线**，不是实验收尾时继续占盘的保留要求。Joint `rgbd+skill` base 与四条件派生能力已经通过 ModelScope 独立远端验收后，当前最终交付改为：ModelScope 发布物及其远端校验凭证、训练 checkpoint/W&B/eval 结果、manifest/audit/receipt 等小型证据继续保留；NAS、PPU96/EPFS 和 7 台 4090 上的 joint raw、LMDB、publication/staging payload 在读者退出后全部删除。最终退役验收必须是 **joint LMDB 0 份、payload 0 bytes**；主实验补充训练 LMDB 明确排除在该清理范围之外。

ModelScope 发布前已完成、退役后只保留其证据的中间交付：

- 6,600 条 canonical raw pickle 的验收记录、111 个 unit manifest/receipt、3 个 source aggregate receipt；raw pickle payload 已在 ModelScope 验收后删除；
- 15 份 writer provenance JSON、15 份 full-stats、15 份 NAS campaign validator 输出和 15 份 NAS canonical completion receipt；对应 LMDB payload 按 reader gate 逐份退役；
- PPU96 15 份 transfer receipt、4090 快盘层 15 份有效 placement receipt；物理 replica 已删除或在当前 reader 退出后自动删除；
- `asset_registry.tsv`、`transfer_queue.tsv`、`training_queue.tsv`、`cleanup_receipts.tsv`，以及失败/重试/排除证据；
- 每次本地 raw/building 清理的精确路径、清理前后 bytes、canonical hash 和 cleanup-complete receipt。

ModelScope 发布前的数据交付验收定义：

1. NAS 有唯一 raw 及 #1–#15 全部 canonical LMDB，合计 15/15；
2. PPU96 有 15/15 replica，其中初始 `/root` 6、EPFS 9，且无半传目录；
3. 4090 快盘层有 15/15 replica：230 `/data` 3、232 `/home` NVMe 6、236 `/home` SSD 6；无效的 HDD 重复副本另行标记且不进入训练；
4. 45 个有效物理目录副本均可由 canonical `data.mdb` SHA 反查，逻辑数据仍是 15 个；
5. 所有 queue/reservation 均有 owner，所有传输和清理均闭合；最终 audit 逐行输出 PASS/FAIL，不以“总大小大致相符”替代逐 part 验收。

验收报告中每个 part 必须占一行；下面是执行期间持续更新的 completion ledger。`LOCAL PASS` 只表示构建节点检查通过，不能替代 `NAS PASS`；PPU96 或 236 的 `.incoming` 同样不计完成。

| # | NAS actual episodes/transitions | `data.mdb` bytes / SHA256 | NAS gates / receipt | PPU96 replica | 4090 快盘 replica | Overall |
|---:|---|---|---|---|---|---|
| 1 | 600 / 251,980 | 75,107,962,880 / `e034484219a158aaca87a528bc9b99461088b4a20896e490b71df6e4a45bbeaa` | `du=75,108,102,144`；full/core/campaign/loader/receipt PASS | `/root` bytes/SHA PASS | 230 `/data` placement PASS | `PASS` |
| 2 | 1,050 / 125,856 | 22,980,558,848 / `f0048d41717e4298dcfb258032724443e95cf6f24f08e4e54d05395a7d936e39` | `du=22,980,698,112`；full/core/campaign/loader/receipt PASS | `/root` bytes/SHA PASS | 230 `/data` placement PASS | `PASS` |
| 3 | 4,950 / 27,654 | 9,651,224,576 / `acf0083d647c9279d662379abbb80c9a9ef398694058b9f129b4fc0642e19b2b` | `du=9,651,363,840`；full/core/campaign/loader/receipt PASS | `/root` bytes/SHA PASS | 230 `/data` placement PASS | `PASS` |
| 4 | 600 / 251,980 | 75,119,992,832 / `050b361b8c362c68f821c345cdd9385d33d6058eaa91c6e4bb77b49718957e7d` | `du=75,120,132,096`；full/core/campaign/loader/receipt PASS | `/root` bytes/SHA PASS | 232 `/home` NVMe placement PASS | `PASS` |
| 5 | 1,050 / 125,856 | 22,987,722,752 / `31acec634449fa1f1045825ae10ca3c18879fc7e0a181dc4b38ede48716e9663` | `du=22,987,862,016`；full/core/campaign/loader/receipt PASS | `/root` bytes/SHA PASS | 232 `/home` NVMe placement PASS | `PASS` |
| 6 | 4,950 / 27,654 | 9,652,068,352 / `30adfdd47bd7282a57c3ba66de902065b2afb6680fde7bc81c5bef211de5461b` | `du=9,652,207,616`；full/core/campaign/loader/receipt PASS | `/root` bytes/SHA PASS | 232 `/home` NVMe placement PASS | `PASS` |
| 7 | 600 / 251,980 | 75,120,115,712 / `2aa56a05d7b6e25858a3c70686d7a591ab4a5d8eb3b44a947da98b8e9e7bc228` | `du=75,120,254,976`；full/core/campaign/loader/receipt PASS | EPFS bytes/SHA PASS | 236 `/home` SSD placement PASS | `PASS` |
| 8 | 1,050 / 125,856 | 22,987,816,960 / `b027b3427f618ecca0ef36ffba902faf3c94f1f617d757092bd8c5e21fcefc32` | `du=22,987,956,224`；full/core/campaign/loader/receipt PASS | EPFS bytes/SHA PASS | 236 `/home` SSD placement PASS | `PASS` |
| 9 | 4,950 / 27,654 | 9,652,068,352 / `e768c25db6f98e1c8aef4e6f45762c200201a6dfeb1027bc09a4460a385f9a95` | `du=9,652,207,616`；full/core/campaign/loader/receipt PASS | EPFS bytes/SHA PASS | 236 `/home` SSD placement PASS | `PASS` |
| 10 | 600 / 251,980 | 75,144,667,136 / `a72b124ed8ba817423f052a6770db822e9092e90b4963fa642fe7d53d9ac9885` | `du=75,144,806,400`；full/core/campaign/loader/receipt PASS | EPFS bytes/SHA PASS | 236 `/home` SSD placement PASS | `PASS` |
| 11 | 1,050 / 125,856 | 23,007,961,088 / `9f523e8e1608aa3e4fc1440ef22fb041ffca59e5ee8e5680da568fe4dd07ef53` | `du=23,008,100,352`；full/core/campaign/loader/receipt PASS | EPFS bytes/SHA PASS | 236 `/home` SSD placement PASS | `PASS` |
| 12 | 4,950 / 27,654 | 9,652,068,352 / `a2993f43ff7e64c32bddb44d09484d0e95e3af75e45a4e3f6bbd906df6c87333` | `du=9,652,207,616`；full/core/campaign/loader/receipt PASS | EPFS bytes/SHA PASS | 236 `/home` SSD placement PASS | `PASS` |
| 13 | 600 / 251,980 | 75,144,052,736 / `dedcfa538db239f59fda72b2f9b30df4850c594a3d96f6791c8ff246b8eb9013` | `du=75,144,192,000`；full/core/campaign/loader/receipt PASS | EPFS bytes/SHA PASS | 232 `/home` NVMe placement PASS | `PASS` |
| 14 | 1,050 / 125,856 | 23,008,423,936 / `e23c54e67a4639cd913ccc584c304ab8a86b81b8d3b282551b1f56f79c7c6e77` | `du=23,008,563,200`；full/core/campaign/loader/receipt PASS | EPFS bytes/SHA PASS | 232 `/home` NVMe placement PASS | `PASS` |
| 15 | 4,950 / 27,654 | 9,652,068,352 / `7b13f7f9debe67f02413e07c994a709ad776f68e4aa691f36f2025d663b218a0` | `du=9,652,207,616`；full/core/campaign/loader/receipt PASS | EPFS bytes/SHA PASS | 232 `/home` NVMe placement PASS | `PASS` |

上述 15 行的 NAS receipt 位于 `logs/joint-training-production-20260901/lmdb_production_v3_5conditions/<condition>__<source>.receipt`，对应 full-stats、core/campaign audit 位于同目录 `audits/`；`asset_registry.tsv` 15 行均为 `nas_verified`。PPU96 证据为 `receipts/ppu96/*.receipt` 与 `latest_transfer_snapshot.tsv`，15/15 当前 bytes/SHA 与 canonical 相等；4090 证据为 15 份有效 placement receipt 和各目标 `.placement-ready`。

#### 3.8.6 2026-09-03 执行基线、后续顺序与 ETA

下表是 2026-09-03 19:00（Asia/Shanghai）的可验事实快照；它替代 §3.3 的启动前估算。采集速度始终按 **attempted rollouts/hour** 记录，多环境并行是否有效也只看这个指标；成功比例只用于把“还缺多少条成功轨迹”换算成总 attempts 和完工 ETA，不作为加速指标。

| 阶段 | 当前闭合量 | 尚欠交付 | 后续动作与通过条件 | 当前 ETA |
|---|---|---|---|---:|
| FurnitureBench raw | NAS 600/600；251,980 transitions；36.60 GiB；全量 scripted/raw/reprojection audit 与 source receipt 已通过 | 无 | canonical raw 保留到 15/15 LMDB 验收；r218 派生 staging 已在 hash 后清理并回收 39,302,455,296 bytes | `PASS` |
| ManiSkill raw | NAS **1,050/1,050**；125,856 transitions；11/11 task marker；source receipt PASS | 无 | Poke 四路最终累计 13,326 attempts，产出 58 条新成功；按用户新配额只选 46 条，与原有 4 条组成 50。正式 Poke 50/50 strict pass、50 个唯一 seed/hash、1,824 transitions、134 MiB，最大重投影误差约 `3.74e-5 px`；多出的 12 条留在 recovery staging，不进入 manifest。source receipt SHA=`d0297f0ac8c29b879e4cc04bca014fe639f5b482665ba98165684e808e43b033` | `PASS` at 2026-09-03 16:44 |
| AutoMate raw | NAS **99×50=4,950**；27,654 transitions；99/99 unit hash replay 与 source audit PASS；5.36 GiB | 无 | 4×4090 各 16 env 采 89 task，3060 以 4 env 采 10 task；共 6,408 attempts、918 个 batch-tail success 排除、540 failures。总 lane time 3.5074 h，加权吞吐 **1,826.99 attempted rollouts/lane·h**；18:47 闭合 | `PASS` at 2026-09-03 18:47 |
| NAS raw 最终闭合 | **6,600/6,600 pickle**；111/111 unit receipts；3/3 source receipts；405,490 transitions；49.40 GiB | 无 | canonical raw 保留到 15/15 LMDB 验收；所有 condition 共用这一份 raw | `PASS` |
| 15 个 NAS LMDB | **15/15 final**；538,868,772,864 bytes / 501.861 GiB；15 行 `asset_registry=nas_verified`；15 组 full/core/campaign audit 与 loader 使用通过 | 无 | canonical 保留；按 §3.8.5 的 15 行逐项验收 | `PASS` |
| PPU96 15 个 replica | **15/15**；`/root` 6、EPFS 9；2026-09-06 13:35 snapshot 逐行实际 bytes/SHA 等于 expected | 无 | PPU 暂不参与训练，但数据完整保留；15 个 `.transfer-complete` 与 NAS receipt 均在 | `PASS` |
| 4090 快盘层 | **15/15**；230 `/data` 3、232 `/home` NVMe 6、236 `/home` SSD 6；15 份有效 placement receipt | 无 | 继续由当前 formal/paired 训练读取；232 `/data` 的 3 个 HDD 重复副本不计入有效交付 | `PASS` |

PPU96 早期低速、重连和 probe 记录继续保留为传输诊断历史；最终 uploader 已闭合，当前不存在 `.incoming` 交付项。权威状态由 `receipts/ppu96/latest_transfer_snapshot.tsv` 的 15 行 `local_verified` 以及目标端 `.transfer-complete` 决定，不再用早期瞬时速率推断完成度。

持续监督由 r218 具名 tmux `rr_joint0903_production_supervisor_v3_5conditions_r218` 执行，每 300 秒向 `logs/joint-training-production-20260901/supervisor_v3_5conditions/status.log` 记录 builder/uploader 存活、NAS final/receipt 计数、本地和目标余量、PPU `.incoming` bytes、PPU receiver 进程数、在建 validator/writer 进度及 236 GPU0–3 状态；发现生产失败 marker、PPU receiver 多于单流应有的两个进程，或未完成时核心 tmux 消失，则写 `SUPERVISOR_ALERT`。该只读监督日志不替代逐 part receipt。AutoMate 完成后恢复 reservation 时，GPU0/2/3 已出现其他用户于 18:41 启动的渲染进程，三卡约 20.6–21.0 GiB 且 100% utilization；这些不是本 campaign 残留进程，不得终止。当前 reservation 只能占据剩余显存，236 GPU0–3 的训练独占性已被破坏，正式训练排程前需重新协调资源。

截至 2026-09-06 13:35，三来源 raw、NAS 15 个 canonical LMDB、PPU96 15 个 replica 和 4090 快盘 15 个 replica 均已闭合；§3.8.5 的 15 行数据交付全部为 PASS。当前剩余关键路径已从数据生成/传输切换为正式与 paired 训练完成、W&B/checkpoint 审计及训练后精确 release receipt；数据本身不再有待生成或待传输项。

## 4. 附录：此前实现细节的验证结论

### A. 环境与来源

- 当前主机按事实识别为 r218：hostname `lht-3060-12G`、用户 `hy`。主机标签不用于推断执行位置。
- AutoMate/Isaac Lab 与 ManiSkill 都按各自 README/文档从头建立了干净的 NAS Conda 环境；服务器不复用本地环境。FurnitureBench 是用户明确例外，两台机器分别使用各自现有 `rr`。
- NVIDIA Omniverse EULA 已由用户同意；Isaac Sim runner 显式设置 `OMNI_KIT_ACCEPT_EULA=YES`。
- 本轮及后续 annotation 固定为 scripted/geometry GT，不使用 VLM且不再逐次复核；仍须在命令和 pickle 顶层显式记录 provenance。

### B. checkpoint/solver 到 pickle 的流水线

- FurnitureBench：生产入口改为 `scripts/data_collection/collect_furniturebench.py` 与 `process_furniturebench_pickles_to_lmdb.py`。前者基于 gpu-snatcher 的标准 collect 参数，但强制显式 annotation source、全新 suffix 和 raw-image-only；后者才离线绘制图像标注。
- ManiSkill：6 个官方 PPO checkpoint 已下载并可加载；PPO online rollout→RR pickle 和 5 个 bundled MP solver→`RecordPickle` 均已接通。
- AutoMate：`generate_pickle.py` 已接通 specialist checkpoint、plug grasp、disassembly trajectory、GPU PhysX/RTX camera 和 RR pickle；正式 99/99 task 的 checkpoint/抓取参数/disassembly JSON 齐全，`00755` 明确排除。USD/OBJ 仍来自 NVIDIA 官方 Isaac 5.1 资产；历史低指标 review 20 task 已固化为独立本地校验 bundle，正式 99-task campaign 前按同一下载+SHA 流程补齐保留任务的全量资产。
- 三来源都写 8D delta action、224×224 wrist/front RGB-D、base-frame state/geometry、skill 和 guidance。生产合同要求所有 raw pickle 顶层均为 `image_annotation_mode=none`，图像 marker 只在 pickle→LMDB 时绘制；三来源 validator 均已 fail-closed。三个正式 collector 也要求显式 `--annotation-source scripted`；AutoMate 另在启动 Isaac Sim 前 fail-closed 排除 `00755`。

### C. GPU 与 2D point 已验证的范围

- AutoMate `00211` 在四张物理 4090 上分别 1/1 success，transitions 15/18/13/19，无 CUDA illegal access；4 条均为 scripted 且 strict pass。后续固定 attempted-rollout benchmark 覆盖 1/2/4/8 env，并以 `00110` 覆盖 1/2/4/8/16/32 env；64 条 `00211` multi-env 输出全量 strict/unique/camera audit 通过。该结果证明 multi-env 方向可行，但 process-local override 仍不能代表维护版 production collector 已通过。
- ManiSkill 11/11 task 的 SAPIEN RGB-D/schema/action/active-point render 与成功轨迹路径均已跑通。最新四个 MP 难项各选择 10 条，40/40 strict audit 通过；随后 Peg 3 mm 与 Plug 0.5 mm 插入补偿的生产吞吐 gate 分别得到 fresh strict 10/11 和 10/97，均 10/10 文件审计通过。按当前实测纯采集线性外推，Peg/Plug 100 条分别约 0.87/3.38 小时；这仍不包含 NAS durable upload。
- ManiSkill 2026-08-23 的 132 条、8,042 transitions 全量投影审计通过，但其中 Pick/Poke/PullCubeTool 发生在 reset guard 前，只保留为历史诊断。2026-08-31 reset 修复后 Lift、Pick 均 strict 20/20；Poke 在 task-specific 相机总后退 0.42 m 后新 20/20；PullCubeTool 最终采用相同的 0.42 m，相机定向复核覆盖上一轮全部三个失败 seed，其中两个实际 strict pass、另一个旧成功记录 259/259 重投影可见而本次仅 solver 失败。所有 recorded-vs-geometry projection 分歧均为 0。
- AutoMate 历史低指标 20 模型中，19 个保留 task 的 hardest-init fresh success 已通过 raw/GT/2D/video 审计；`00755` 的 SBC diagnostic 与 hardest failure 只保留为排除依据。历史 20 个成功/诊断视频位于 `logs/joint-training-full-0821/videos/automate_low_success_review_20260831_v1/mp4/`，完整 `00755` failure 位于 `logs/joint-training-full-0821/videos/automate_00755_full_failure_20260901_v1/mp4/`，两处的 `00755` 文件均不得进入正式数据。ManiSkill 11/11 task 各一条的统一目录为 `logs/joint-training-full-0821/videos/maniskill_all_tasks_20260831_v1/mp4/`；其中 Lift 已由 `lift_guidance_semantics_fix_20260901_v1/mp4/` 的 fresh 修复版取代。

### D. 历史错误 2D point 对训练的处理

`logs/vlm_dataset_null_audit_20260820/audit.json` 在 300 rollout、130,910 帧中发现 8,966 个 null 2D point（6.85%），主要集中在 trailing `screw` frame。结论不变：主 DiT 数据删除/修复错误 point、越界/null active frame 和伪装成 active skill 的尾帧，但保留 2D point 输入模态；无 point 只能作为单独受控消融，不能把旧坏标注当 baseline。

### E. 主要来源

- 配比原始讨论：`/home/hy/.codex/sessions/2026/08/21/rollout-2026-08-21T11-55-44-01a02275-dcb7-7191-83f8-48bfc936542f.jsonl` ordinal 10。
- 三来源 schema、真实小样本和 50/35/15 DDP smoke：`reports/cross_sim_pickle_alignment_20260821.md`。
- FurnitureBench 600 条、328,386 transitions、9 小时 35 分采集、容量和历史传输：`logs/data_assets_med_0801.md`。
- AutoMate 权威训练根：`/mnt/nas/share2/home/lq/logs/rl_games/Assembly/`；原始 100 task 的 TensorBoard final/max 来自各自 `summaries/events.out.tfevents.*`，正式数据只使用排除 `00755` 后的 99-task 子集。
- AutoMate 资产根：`/mnt/nas/share/home/lq/IsaacLab/AutoMate/<ID>/disassemble_traj.json`。
- ManiSkill 当前 MP 独立审计：`logs/joint-training-full-0821/maniskill_mp_gate_audit_manifest.json`。
- FurnitureBench 标准 gate runner/audit：`logs/joint-training-full-0821/furniturebench_standard_gate_r218_20260823/runtime/runner.log` 与 `all.audit.jsonl`。
- FurnitureBench metadata-only v2：`logs/joint-training-full-0821/furniturebench_metadata_v2_gate_r218_20260823/runtime/runner.log`、`all.audit.jsonl` 与 `lmdb_annotation.audit.log`。
- AutoMate multi-env 独立审计：`logs/automate-parallel-benchmark-20260901/audit.json`；长 horizon 原始 metrics 位于 `hard00110-v1/`、`v2-runs/hard00110_warm_gpu1_v2/` 和 `v2-runs/hard00110_env32_gpu1_v2/`。env4/8/16/32 metrics SHA-256 依次为 `1342c30d8e5ecc5aa2af079962b352d98d525c7407c7ed3bf6fb64e9c74fb352`、`4512eb235befdf0165007d7e8fd421bc1ee97ea4407abe612701698f72cc21c5`、`f371208579c599b1710b0eb6cc68238e5f993b8f66904bdeeff2252f880818bb`、`e20048392d3ae655ae8563128a5ee636f0ba3edda34df7fb605266935ff7e88a`。
- PPU96 压缩、容量与上传合同：`reports/claude/ppu96_single_card_4way_zstd_runbook.md`。

## 训练情况审计

NAS checkpoint 根目录统一为 `/mnt/nas/datasets_tmp/rr_joint_training_0821_scripted_prod_20260901_v1/training/checkpoints/`。

| 完成 | 类别 | 实验 | Seed / global batch | W&B | NAS checkpoint（相对根目录） | 节点 / GPU | 训练总时间 | 当前状态或完成证据 |
|---|---|---|---|---|---|---|---:|---|
| [x] | formal | `rgbd_colored_gp`（RGB-D + colored GP） | `1119589518 / 512` | [`ad8aebfa`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/ad8aebfa) | `formal_batch512_online/rgbd_colored_gp/rr_joint0904_formal_b512_rgbd_colored_gp/actor_chkpt_last.pt` | 236 / 0,1 | `35:26:23` | W&B `finished`；服务端 3,000 个 train/throughput 点、30 个 test/action 点；epoch 2999 / step 300000；checkpoint 617,447,894 bytes、SHA-256 `322fb02c...94d0eb2a`，固定源码严格加载通过 |
| [x] | formal | `rgbd_gp`（RGB-D + GP） | `1189904561 / 512` | [`eba2ba22`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/eba2ba22) | `formal_batch512_online/rgbd_gp/rr_joint0904_formal_b512_rgbd_gp/actor_chkpt_last.pt` | 232 / 4,5 | `34:12:49` | W&B `finished`；epoch 2999 / step 300000；checkpoint 617,447,830 bytes，completion audit PASS |
| [x] | formal | `rgbd_gp_skill`（RGB-D + GP + skill） | `2418041839 / 512` | [`0780478f`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/0780478f) | `formal_batch512_online/rgbd_gp_skill/rr_joint0904_formal_b512_rgbd_gp_skill/actor_chkpt_last.pt` | 232 / 6,7 | `33:32:55` | W&B `finished`；epoch 2999 / step 300000；checkpoint 618,554,386 bytes，completion audit PASS |
| [x] | formal | `rgbd_skill`（RGB-D + skill） | `2482321385 / 512` | [`2f895713`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/2f895713) | `formal_batch512_online/rgbd_skill/rr_joint0904_formal_b512_rgbd_skill/actor_chkpt_last.pt` | 230 / 1,2 | `34:41:05` | 2026-09-09 06:00 完成；W&B `finished`；epoch 2999 / step 300000；checkpoint 618,554,322 bytes，SHA-256 `9e784bb0...b011a1`；固定 50%/35%/15% sampler、三源 scripted provenance、config 与最终严格加载 completion audit 全部 PASS |
| [x] | formal | `rgbd`（RGB-D） | `1027229642 / 512` | [`bd6c7e7c`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/bd6c7e7c) | `formal_batch512_online/rgbd/rr_joint0904_formal_b512_rgbd/actor_chkpt_last.pt` | 230 / 0,3 | `34:47:49` | W&B `finished`；epoch 2999 / step 300000；train/test/action/throughput history 齐全；checkpoint 617,447,766 bytes，completion audit PASS |
| [x] | formal | `rgbd_grasp_part`（RGB-D + grasp-part） | `811214236 / 512` | [`a8501205`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/a8501205) | `formal_batch512_online/rgbd_grasp_part/rr_joint0904_formal_b512_rgbd_grasp_part/actor_chkpt_last.pt` | 236 / 2,3 | `36:20:09` | W&B `finished`；epoch 2999 / step 300000；checkpoint 617,447,894 bytes，completion audit PASS |
| [x] | formal | `rgbd_grasp_part_colored`（RGB-D + grasp-part colored） | `112152722 / 512` | [`59738163`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/59738163) | `formal_batch512_online/rgbd_grasp_part_colored/rr_joint0904_formal_b512_rgbd_grasp_part_colored/actor_chkpt_last.pt` | 232 / 1,3 | `34:59:59` | W&B `finished`；epoch 2999 / step 300000；checkpoint 617,447,958 bytes，completion audit PASS |
| [x] | formal | `rgb`（RGB） | `705159341 / 512` | [`5ec50934`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/5ec50934) | `formal_batch512_online/rgb/rr_joint0904_formal_b512_rgb/actor_chkpt_last.pt` | 230 / 4,5 | `32:53:33` | W&B `finished`；epoch 2999 / step 300000；checkpoint 617,370,338 bytes，completion audit PASS |
| [x] | paired | `rgbd_colored_gp` | `2026090601 / 512` | [`59a44ab7`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/59a44ab7) | `paired_seed2026090601/rgbd_colored_gp/rr_joint0906_paired_seed2026090601_b512_rgbd_colored_gp/actor_chkpt_last.pt` | 240 / 4,5 | `41:05:17` | 11:18:56 正常退出；11:20 completion audit 全门 PASS：W&B `finished`、epoch 2999 / step 300000、固定 50%/35%/15% sampler、batch 512 与全部 resolved config 正确；checkpoint 617,447,894 bytes，SHA-256 `a481160a...b0aff9b`，本机从 NAS 独立重算哈希一致。reader gate 随后精确清退 107,760,488,448-byte 热副本并触发 paired grasp LMDB placement |
| [x] | paired | `rgbd_gp` | `2026090601 / 512` | [`9340de3f`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/9340de3f) | `paired_seed2026090601/rgbd_gp/rr_joint0906_paired_seed2026090601_b512_rgbd_gp_2026-09-09_06-46-32.898080/actor_chkpt_last.pt` | 232 / 4,5 | `32:25:12` | 2026-09-09 09:48 completion audit PASS；W&B `finished`、epoch 2999 / step 300000、固定 50%/35%/15% sampler 与完整 config PASS；final checkpoint 617,447,254 bytes、SHA-256 `c3c64a39...eeefd`；同卡随后恢复 paired GP+skill |
| [x] | paired | `rgbd_gp_skill` | `2026090601 / 512` | [`0c2ba7a5`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/0c2ba7a5) | `paired_seed2026090601/rgbd_gp_skill/rr_joint0906_paired_seed2026090601_b512_rgbd_gp_skill_2026-09-09_09-50-10.741063/actor_chkpt_last.pt` | 232 / 4,5 | `32:08:39`（有效训练；含高优先级暂停的日历墙钟约 `76:29`） | 2026-09-09 12:21 completion audit PASS；W&B `finished`、epoch 2999 / step 300000、batch512、固定 50%/35%/15% sampler 与完整 config PASS；final checkpoint 618,553,810 bytes、SHA-256 `60b12c0f...53fa8`；终态后清退 109,749,018,624-byte 临时 joint 副本并同卡接力 main RGB seed1 |
| [x] | paired | `rgbd` | `2026090601 / 512` | [`0b76486d`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/0b76486d) | `paired_seed2026090601/rgbd/rr_joint0906_paired_seed2026090601_b512_rgbd/actor_chkpt_last.pt` | 230 / 1,2 | `33:45:05` | 10:38:41 正常退出；10:40:51 completion audit PASS：W&B `finished`、epoch 2999 / step 300000、checkpoint 617,447,830 bytes、SHA-256 `d9158755...bf8c1697`，固定 50/35/15 config 与严格加载门通过。FB/ManiSkill/AutoMate eval 已接管；formal successor 因 10:42 新出现的外部 GPU1,2 任务安全等待 |
| [ ] | paired | `rgbd_grasp_part` | `2026090601 / 512` | [`b00fdcaf`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/b00fdcaf) | `paired_seed2026090601/rgbd_grasp_part/rr_joint0906_paired_seed2026090601_b512_rgbd_grasp_part/actor_chkpt_last.pt` | 240 / 6,7 | — | 为 sim400 精确计划暂停；固定恢复点 epoch 1689 / step 169000，checkpoint SHA 与 resume supervisor 审计 PASS。11:40 三源 LMDB placement 完成：109,792,104,448 bytes，逐份 SHA、scripted provenance、32-episode validator 与闭集复核 PASS；当前只等待 sim400 completion receipt 后恢复 |
| [x] | paired | `rgbd_grasp_part_colored` | `2026090601 / 512` | [`33ddbde3`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/33ddbde3) | `paired_seed2026090601/rgbd_grasp_part_colored/rr_joint0906_paired_seed2026090601_b512_rgbd_grasp_part_colored_2026-09-09_12-51-30.758019/actor_chkpt_last.pt` | 232 / 1,3 | `34:07:01` | 20:40:03 exit 0；20:45 completion audit PASS，W&B `finished`、epoch2999 / step300000、固定 50%/35%/15% sampler 与完整 config 均通过；checkpoint 617,447,382 bytes、SHA `0dd6fc2f...e55b44`。20:46 reader/allowlist/ModelScope 门后清退本组三份 joint LMDB；`dxz` 仍在 GPU1/3，故 main seed1 安全等待、不覆盖外部进程 |
| [x] | paired | `rgb` | `2026090601 / 512` | [`caf0a3f1`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/caf0a3f1) | `paired_seed2026090601/rgb/rr_joint0906_paired_seed2026090601_b512_rgb/actor_chkpt_last.pt` | 230 / 4,5 | `31:50:13` | W&B `finished`、epoch 2999 / step 300000；completion audit PASS；checkpoint SHA-256 `28dc3843...858c781`；完成后同卡无空窗接力主实验补充 `rgbd_skill` seed `2026090702`，后者已稳定运行 |
| [x] | batch-256 对照 | `rgbd_colored_gp` | `1625517271 / 256` | [`8a91ab10`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/8a91ab10) | `rgbd_colored_gp/rr_joint0904_rgbd_colored_gp/actor_chkpt_last.pt` | 236 / 0,1 | `18:10:24` | W&B offline bundle 已同步并为 `finished`；epoch 2999 / step 300000；checkpoint 617,447,830 bytes、SHA-256 `9a8b0a4a...b1ae2caf1`；仅作 batch-size 对照，不计正式结果 |
| [x] | batch-256 对照 | `rgbd_gp` | `1566968072 / 256` | [`cb79b898`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/cb79b898) | `rgbd_gp/rr_joint0904_rgbd_gp/actor_chkpt_last.pt` | 236 / 2,3 | `19:40:33` | W&B offline bundle 已同步并为 `finished`；epoch 2999 / step 300000；checkpoint 617,447,766 bytes、SHA-256 `01881c56...52cead559`；仅作 batch-size 对照，不计正式结果 |

2026-09-06 19:38 已启动 15 分钟周期的 paired W&B 进度/异常 monitor：tmux `rr_joint0906_paired_wandb_progress_r218`，最新机器可读状态为 `logs/joint-training-production-20260901/formal_batch512_online_tools/paired_wandb_progress/latest.json`。首轮 `launched=7/7`、history PASS `7/7`、`bad_states=none`；它持续刷新 epoch/ETA/有限 train-test 曲线与 W&B state，直到 `finished=7/7` 后固化 `final.json`。最终 completion auditor 仍独立检查 epoch 2999、step 300000、checkpoint 严格加载和 SHA，不以 W&B monitor 代替 checkpoint 验收。

2026-09-06 19:10 已修正统一 paired registry 对 240 wave 的解析：只有 `wave_240.stable`、逐 run running receipt 与 W&B config receipt 三者一致时，才把 colored-GP 登记为 240/4,5、grasp-part 登记为 240/6,7，并继续把 236 作为各自 formal predecessor。重载后 authoritative registry 为 `running=7/7`；随后即时重跑远端 W&B history auditor，7/7 均为 `history_verified`、训练指标均有有限值，`all_checks_pass=true`。240 colored-GP [`59a44ab7`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/59a44ab7) 当时 epoch 86、约 39.36 s/epoch；grasp-part [`b00fdcaf`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/b00fdcaf) epoch 51、约 40.00 s/epoch。统一登记和早期曲线门至此均闭合；最终完成状态仍以后续 completion receipt 为准。

## 训练速度提升

当前 7 个已完成 formal batch-512 run 的总耗时为 `32:53:33`–`36:20:09`，平均 `34:36:14`，即约 1.44 天。colored-GP 的完整 wall time 为 `35:26:23`；稳定训练 loop 约 39.0 s/epoch、2.568 optimizer steps/s、1,315 global samples/s。其每步 data wait 为 0.00862 s、占 2.21%，compute 为 0.3808 s/step，说明当前已经主要受 GPU 计算限制，而不是 LMDB 读取或 zstd 解压限制。

| 对照 | 数据/资源方式 | 实测或投影速度 | 解释 |
|---|---|---:|---|
| 当前 formal（colored-GP） | 224×224、zstd-1 LMDB；236 本地 SSD；2×4090 DDP；global batch 512；每对卡单任务 | 39.0 s/epoch；完整 `35:26:23` | data wait 只有 2.21%，训练已接近 compute-bound |
| PPU96 原四路计划 | 同样是 zstd LMDB；每张 PPU 同时两个 world-size=1 任务；每任务 batch 256 | 95.25 s/epoch；纯 loop 3.31 天，正式预算 3.6–4.0 天 | 两边都用 zstd，因此当前相对该预算的提速不能归因于“改用了 zstd”；主要是 4090 双卡 DDP 和取消同卡双任务计算竞争。PPU 双任务 compute 约 0.907 s/step，当前为 0.381 s/step |
| 2026-05 历史 LMDB I/O 场景 | 240×320 未压缩帧约 1.05 MB/frame；HDD；双卡 batch 512 | 单任务约 60 s/epoch；同机双任务约 150 s/epoch | HDD 随机读取达到 87%–93% utilization，多训练并发还会造成 page-cache 撕裂；本轮本地快盘和单任务/卡对布局消除了该瓶颈 |

zstd 是重要的**间接加速与容量使能项**，但不是唯一或主要的算力加速项。colored-GP 三份本地 LMDB 合计 107,760,001,024 bytes（100.36 GiB）、405,490 frames，平均约 266 KB/frame；相对历史约 1.05 MB/frame 小约 74.7%。其中一部分来自 240×320→224×224，按 224×224 两路 RGB-D 的未压缩图像载荷估算，zstd 后仍约减少 62.2%。更小的数据使完整 condition 能落到本地 SSD/NVMe、降低随机读带宽并避免跨 NAS/HDD 训练；但在当前 data wait 仅 2.21% 的状态下，继续提高压缩率不会再把训练时间成倍降低。

colored-GP 的 W&B 网页“无曲线”不是服务端 history 丢失：API 直接复核得到 train loss、train grad norm 和 throughput 各 3,000/3,000 个非空点（step 100–300000），test loss 与 train/val action MSE 各 30/30 个非空点（每 100 epoch 一次）。本地同步日志在 2026-09-06 01:11–01:14 出现过代理链路 `EOF` 重试，但最终 run 为 `finished` 且上述历史已在服务端；网页现象属于当前 workspace/panel 展示或筛选问题。NAS `actor_chkpt_last.pt` 已复算 SHA-256 并用训练 commit `cc10423b...` 的固定源码实例化 `DiffusionPolicy`、完整加载 203 个 state-dict 条目，epoch 2999 / global step 300000，可用于后续评估。

## 后续训练、评估与数据发布调度（2026-09-06）

| 工作流 | 固定规模 | 资源与顺序 | 完成门 |
|---|---:|---|---|
| joint train | formal 8 + paired 7 + batch-256 对照 2，共 17 个 checkpoint | 现有 paired 实际运行于 230/232/240；236 当前 8 卡均为其他用户任务。paired 释放的双卡由已登记 handoff 无空窗接管：230 GPU1,2 先启动缺失的 formal `rgbd_skill`，230 GPU4,5 启动主实验补充 `rgbd_skill` seed2，其余卡对按补充训练 lane 队列接续。243 GPU1–4 虽空闲，但 17:31 四卡 NCCL all-reduce 成功后仍再次遭外部 SIGTERM，继续隔离 | W&B `finished`、epoch 2999 / step 300000、最终 checkpoint 可严格加载、bytes/SHA 与 NAS 登记一致、进程正常退出 |
| joint eval | 17 checkpoint ×（FB 3 + ManiSkill 5 + AutoMate 5）task × 36 rollout = 7,956 rollout | FB 只在 r218 3060 串行执行；checkpoint 按需下载和校验，不在本地同时铺开。ManiSkill/AutoMate 先完成 evaluator adapter smoke，再按可用 GPU 排队 | 每个 checkpoint/task 恰好 36 次；输出成功率、Wilson 95% CI、分步/skill 成功率、命令/config/checkpoint hash、异常与重试记录 |
| 主实验补充训练 + eval | 8 condition 的 3-seed 结果矩阵；`rgbd_gp` 已有 3 个 train seed 及对应 36-rollout/task 结果，**不补训、不重复 eval**；其余 7 condition 各补 2 个新 seed，共 **14 个新训练、1,512 个新增 eval rollout** | 固定两个新增 seed 对所有 7 condition 共用；global batch 512、3000 epoch、100 step/epoch、W&B online，并保持主实验其余 config。每 condition 的两个新 seed 必须使用同一份 LMDB。首个 `rgbd_skill` seed `2026090701` 的 W&B `e9e4716b` 于 12:28 持续审计为 running/PASS，epoch 1808，ETA 2026-09-08 01:47；15 分钟周期 watcher `rr_main0906_wandb_progress_r218` 已登记 14 项。为避开 236 其他用户任务及 GPU4–7 显式预约，20:04–20:10 将未开训 lane 重排到确定释放的卡对：240/4,5 colored-GP、240/6,7 grasp-part；232/4,5 与 6,7 在共享 staging 锁和 64 GiB 训练余量门后并行跑两个 GP+skill seed | 训练按上述完成门；新增 checkpoint 做 FB one_leg/round_table/lamp、low randomness、每 checkpoint/task 36 次；最终成功率按 3 个训练 seed 报 mean ± sample std |
| ModelScope 发布 | joint zstd `rgbd+skill` 一套；主实验补充 `rgbd+skill` 一套 | NAS 作为 staging；joint base repo 上传事务于 2026-09-07 00:29:51 闭合，main base handoff 于 00:30:10 启动；sidecar/release/remote-verify 两条链继续独立执行；不占 r218 `/data` 的双份大文件 | 远端文件清单、bytes、SHA-256、下载/loader smoke 与数据卡完整；其他 condition 必须能从 base 加已发布 sidecar 受控重建；只有 joint 完整 release 的独立远端验收通过后才打开 joint 数据清理门 |

主实验 `rgbd_gp` 复用的三个既有训练 seed 为 `3146500576`、`709028286`、`588194535`，不进入 14-run 补训队列；其既有 low-randomness 36-rollout/task 结果直接复用，不重复评估。三 seed 的既有结果为 one_leg `82.41 ± 4.24%`、round_table `41.67 ± 12.11%`、lamp `33.33 ± 7.35%`、三任务 macro `52.47 ± 4.66%`，误差项均为三个 train seed 成功率的 sample std。其余七个 condition 的新增 seed 暂定为 `2026090701`、`2026090702`，启动前须写入 run registry，并以 registry 中的精确 seed 为准。

2026-09-07 02:30 复核主实验补充 FB eval 接力时发现：训练 lane 在 20:04 后已由 236 重排到 240/232，但 14-entry eval watcher 的三个 condition receipt host 仍是旧值。检查时 14/14 receipt 均未 ready、没有任何 `seed*.complete`、没有 eval runner，故未生成错误或半成品结果。已将 colored-GP、GP+skill、grasp-part 的 receipt host 分别修正为 240、232、240，通过 `bash -n` 后于 02:31 精确重载 `rr_main0906_eval_future_checkpoints_fb36_r218`；新 pane 为 `pending=14`。02:34 又运行端到端机器审计，14 条 expected、W&B registry、eval queue 三个集合完全相等，10 个必需的 training/eval/monitor tmux 全部存在且 live，`rgbd_gp` 排除门为真；回执为 `logs/main-supplement-0906/eval_queue/training_eval_mapping_audit.json`。`rgbd_gp` 仍明确不存在于队列中。

2026-09-07 02:43 对 236 cross-simulator eval 又完成一次端到端机器审计：队列恰好 17 个 checkpoint（formal 8、paired 7、batch-256 对照 2），顺序满足 colored-GP→GP→GP+skill→RGB-D→skill/抓取条件→RGB 的优先级；ManiSkill/AutoMate 各恰好 5 个任务，每格 36 rollout，AutoMate 明确为 12 env 并行。当前 9 个已完成 checkpoint 的 receipt、训练 commit、epoch 2999、step 300000、checkpoint bytes 与完整 SHA-256 全 PASS，另 8 个按预期等待 formal skill 与 paired 完成。236 上 8 个 runner/adapter/queue 文件与 r218 本地逐文件 SHA 一致，两个 smoke handoff 和两个正式 handoff 共四个 tmux 全部存在且 live。机器回执为 `logs/joint-eval-0906/crosssim_queue_audit/latest.json`；首次审计只因审计器把 tmux 文本中的 `\\t` 当作真实制表符解析而 fail-closed，未改动任何运行句柄，改用无歧义分隔符后同一检查闭合。

2026-09-07 02:50 再次从 7 份实际 W&B resolved-config receipt 逐项确认 paired 训练均为 `data.env_sampling_weights={FurnitureBench:0.5,AutoMate:0.35,ManiSkill:0.15}`、global batch 512、3000 epochs、100 steps/epoch、W&B online；固定 sampler contract 的每 epoch 51,200 个 global samples 精确分配为 25,600 / 17,920 / 7,680，并已有 8 个 source-sampling 单测 PASS。主实验补充训练仅有 FurnitureBench 单来源，三来源 50/35/15 不适用；它保持原主实验的三任务数据与其余模型/优化配置。02:52 核对 230/232/240 的共享 main runner SHA 均为 `939961d4...c6c91eb`，completion auditor SHA 均为 `37462e70...3c8ce8`；230 原本将在 seed2 handoff 后由 continuation lane 自动复制 auditor，现已提前原子预置以消除接力依赖，未修改远程 RR source tree。部署回执为 `logs/main-supplement-0906/placement/runner_deployment_audit_20260907T0252+0800.json`。

2026-09-07 03:01 又直接从 W&B API 固化旧主实验 8 condition（含独立 grasp-annotation project）与当前补训 `rgbd_skill` 的 resolved config，并由机器审计逐字段比较。actor/DiT、vision encoder、condition flags、三任务、low randomness、global batch 512、3000×100、save-500、数据归一化/augmentation、LMDB/DDP 与 worker 数均一致；新增差异只包括 seed、zstd LMDB/输出路径、scripted provenance gate、零值 annotation-noise 元数据，以及为避免逐 epoch 重建 worker 而从 `persistent_workers=false` 改为 `true`。审计为 PASS，快照和回执分别在 `logs/main-supplement-0906/config_comparison/wandb_configs.json` 与 `audit.json`。但 W&B 的旧 condition 样本数为 49,083–126,618，而新 LMDB 固定为 125,307，已经足以证明不能声称旧 seed 与两个新 seed 使用逐帧相同的数据；因此最终 3-seed `mean±std` 继续标记 dataset-version confound。两个新增 seed 之间由同一个物理 LMDB 路径和 SHA gate 保证同数据。

03:08–03:12 将上述一次性对比固化为所有 14 个补训 run 的持续门禁，而不是只审计当前 seed1。W&B early/progress auditor v2 在 `e9e4716b` 的实际远端 config 上逐项通过，并从 run 启动早期强制检查旧主实验 actor/encoder/scheduler/regularization/control 的语义哈希、condition flags、300 episodes / 125,307 samples、唯一 LMDB 路径、scripted attrs、DDP/worker/prefetch、零噪声元数据、W&B online 和有限 train/test 曲线。completion auditor 同样增加这些字段，并在当前 epoch-500 checkpoint 上做了完整 config smoke；审计器先发现 W&B 会把 `0.0`/`10000.0` 归一化成整数而 checkpoint 保留浮点，已改为数值语义归一化后再哈希，避免假阳性阻塞。最终 completion auditor SHA-256 `87decca3...9808c1` 已原子同步到 230/232/240 的实验工具目录，逐机身份、SHA 与 `py_compile` 全 PASS；部署回执为 `logs/main-supplement-0906/placement/config_auditor_deployment_20260907T031224+0800.json`。未修改任何远程 RR source tree。

03:16 对最早释放卡后的 formal `rgbd_skill` 接力再做启动前审计：230 GPU1,2 的 predecessor paired RGB-D 当时已推进到 epoch 2354，handoff 与独立 W&B early monitor 均 live，正式 run 尚未创建。runner 已正确固定 global batch 512、3000×100、W&B online 和每 epoch 51,200 条的 FurnitureBench/AutoMate/ManiSkill `25,600/17,920/7,680`。07:47 在 ModelScope loader smoke 中进一步确认生产 LMDB 的权威标注来源位于 `attrs.provenance.annotation_source=scripted`，兼容用顶层 `attrs.annotation_source` 为 null；因此不能把 `annotation_source:scripted` 错当成 loader 的顶层 `required_lmdb_attrs`。07:53 已在未开训窗口修正 pressure/runner/early/completion 四重门：loader 继续要求 image mode、source image mode、storage format；新增独立启动 gate 逐一读取三份 LMDB，强制校验 campaign/source/condition、嵌套 scripted provenance、raw manifest/commit 及 randomness semantics，并把解析结果写入 run metadata。230 真实三源 smoke、四个部署文件 SHA 与 Bash/Python 语法全部 PASS，其中 AutoMate 明确为 `training_2x_sbc`。该修正不改变模型、采样比例或优化 config，并取代 03:16 回执中“顶层 annotation_source 必须等于 scripted”的字段解释。

数据一致性审计有一个必须显式保留的边界：2026-07 的旧主实验 300 条 pickle（one_leg/round_table/lamp 各 100）虽然存在，但抽样确认顶层没有 `annotation_source` 与 `image_annotation_mode`。按当前 provenance gate，禁止给历史 pickle 补字段后冒充新的 scripted production 数据，也禁止未经同帧几何复核直接重新封装。新补训数据只能来自新采集且通过 gate 的 100/task campaign，或来自当前 2026-09 joint scripted production raw 的可追踪确定性 100/task 子集；如果与旧 checkpoint 的实际训练数据不是逐 episode 相同，则七个 condition 的“旧 seed + 两个新 seed”统计含有数据版本混杂，最终报告必须标注为 provisional，不能声称是纯 train-seed 方差。要得到严格同数据的 3-seed mean ± std，需额外把旧 seed 在新 LMDB 上重训，不能静默混算。

2026-09-06 15:10 从 r218 启动 joint `rgbd+skill` 三来源 canonical zstd LMDB 向 ModelScope `huyue233/furniture-bench-joint-train-data-original` 的断点续传上传；本地源共 9 个文件、约 101 GiB，目标目录为 `lmdb/`，整个 base repo 上传事务已于 2026-09-07 00:29:51 正常闭合。00:45 通过 ModelScope API 只读复核远端 `lmdb/` 恰好 9 个对象：三个 `data.mdb` 的 path/bytes/content SHA-256 与本地 manifest 全部一致，三个 completion marker 和三个 lock 文件的 bytes/SHA 也逐项一致；这条证据只验收 base 层，不能替代最终 release verifier。派生可行性审计已通过：四种渲染 condition 的 episode index、全部 episode lowdim bytes、frame/lowdim specs 与非渲染 metadata 均与 `rgbd+skill` 一致；三来源各抽 32 帧确认只有 `color_image2` 像素变化，局部 bounding-box patch 可逐像素精确重建。需要注意，canonical `rgbd+skill` LMDB 本身没有保存 2-D guidance/grasp 几何，因此“只下载 base 三个 LMDB、不下载任何 sidecar”不足以重新计算 marker；发布包将附带对齐的轻量图像派生 sidecar、重建工具及校验 manifest，不能把这一依赖隐藏在数据卡之外。18:23 将原单进程串行 sidecar builder 改为至多两个低优先级进程：joint FurnitureBench 与 joint ManiSkill+AutoMate 并行，后一路完成后接 main FurnitureBench，并在最终原子合并时再次核对 patch SHA。joint 与 main 的 release upload 和 remote verification 也已拆成独立链，joint 清理门不再等待 main 发布。joint base 闭合后，主实验 `rgbd+skill` base 已由 handoff 于 00:30:10 实际开始上传到 `huyue233/furniture-bench-main-100rollout`。

### Joint 数据退役与空间回收门（2026-09-06 用户授权）

ModelScope 交付确认后允许删除全部 joint train 数据，为主实验补充训练腾空间；用户于 2026-09-06 20:21 首次确认、21:03 再次明确，并于 22:11 与 2026-09-07 再次补充确认“ModelScope 验收后全部删除、释放空间优先供主实验补充训练”的最终口径。这里的“全部 joint train 数据”覆盖 NAS canonical raw pickle、15 个 canonical LMDB、publication/sidecar/staging，以及 PPU96/EPFS 和各 4090 节点上的所有 joint LMDB 热副本，不保留一份隐藏的数据副本。执行采用 fail-closed 的两级顺序：独立 tmux `rr_joint0906_modelscope_joint_remote_verify_r218` 先生成 `logs/modelscope_joint_main_0906/joint_remote_verify/verification.json`；该文件全 PASS 后，只要 staging ledger 能证明所有仍在运行或排队的 joint run 都已有本地 bytes/SHA/loader PASS 的热副本、且不再有后续 placement 读取 NAS，NAS canonical raw/processed LMDB 与已上传 publication sidecar 就可先删除，无需等待使用本地副本的训练结束。NAS 已登记的 raw 53,041,568,801 bytes 与 15 个 canonical LMDB 538,868,772,864 bytes 合计理论回收 **591,910,341,665 bytes（551.259 GiB）**，实际值以删除前 `du -sB1` 和删除后 `df` 差值为准。PPU96/EPFS 及没有 reader 的 4090 热副本也可在同一远端验收门后删除；仍被 trainer 读取的节点热副本只能在该 condition 的最后一个 reader 退出后按精确路径删除，并最终清零全部 joint 数据副本。每次删除前必须保存精确 inventory 并检查 `fuser`、进程 cmdline 和 tmux owner，删除后记录实际回收 bytes 与时间。checkpoint、训练/eval 结果、manifest、审计、上传/远端核验/清理回执和重建说明作为不可再生的验收证据保留，不属于 joint train 数据 payload。当前 joint base 上传事务虽已于 00:29:51 闭合，但 03:01 时 joint FurnitureBench sidecar 仍为 184,000/251,980，release 上传与独立远端验收尚未闭合，因此本门尚未触发，尚未删除任何 joint payload。

2026-09-06 18:54 已启动 `rr_joint0906_modelscope_verified_nas_cleanup_r218`。该 watcher 只接受独立远端 verifier 的 `all_checks_pass=true`、三个远端 LMDB bytes/SHA、sidecar 全帧审计和 loader smoke；另要求 7 个 paired running receipt、15 个实际训练节点 `local_verified` placement receipt 以及本机 payload reader 进程检查全部通过。删除目标硬编码为本 campaign 的 `raw/`、`processed/`、`publication/`、`staging/` 四个目录；删除前把远端验收 JSON、数据/sidecar manifest、逐文件 bytes inventory、`du`/`df` 快照及其 SHA-256 固化到保留的 `manifests/retirement/modelscope_verified_cleanup_20260906/`。`training/`、`manifests/`、`receipts/`、`_gates/` 和 `logs/` 不在删除目标内。启动后实测 pane 为 live，当前只等待验收文件，未触发任何删除。

19:21 与 19:28 又分别启动 `rr_joint0906_modelscope_verified_4090_cleanup_r218` 和 `rr_joint0906_modelscope_verified_ppu96_cleanup_r218`，覆盖所有已实测存在的 joint 热副本：4090 节点共 9 个 condition 目录，PPU96 根盘 2 个、EPFS 3 个 condition 目录（共 15 个 LMDB，实占 538,870,971,392 bytes）。每个目标都采用当前 hostname+绝对路径 allowlist、恰好 `furniturebench/maniskill/automate` 三个 LMDB、`fuser` 与进程 cmdline 无 reader 的逐目录门禁；19:20–19:27 dry-run 证明 4090 上 4 个目录 idle、5 个仍有 paired reader，PPU96 五个目录均 idle。两个 watcher 同样只在 joint ModelScope verifier 全 PASS 后工作：idle 目录先清理，busy 目录每 5 分钟复核并等待最后 reader 退出；每个目录的 inventory、实际 bytes、主机、时间和状态均写入上述保留的 retirement receipt 根目录。2026-09-07 01:31 再审计发现 230 的 `rgbd-skill` 热副本除当前 paired `rgbd` reader 外，还有已登记但尚未启动的正式 batch-512 `rgbd+skill` successor；为消除前序退出与后序启动之间的 reader 空窗竞态，该单一目标额外要求正式训练 `.completion-audited` 为 `status=passed` 后才允许删除。当前 verifier 未闭合，三类 watcher 都没有执行删除。

19:40 审计发现 NAS watcher 原 reader 检查中的 `ps | awk -v root=...` 会让 `awk` 自身命令行含 payload root，从而在验收后永久假阻塞；该问题只会阻止删除，不会误删。已改为先生成独立进程快照、再离线匹配并精确重启尚在等待的 NAS watcher。升级后的独立 gate 测试只列出三个真实 reader：ModelScope base upload 与两个 sidecar builder；没有再匹配检查器自身。当前数据目录仍全部存在。

22:47 在远端 verifier 尚未启动前又补强语义门禁：除 ModelScope 远端对象 bytes/SHA、独立小文件下载和 canonical LMDB 首末帧 loader smoke 外，现强制逐来源核对 `annotation_source=scripted`、base/source `image_annotation_mode=none`、zstd level 1、source 集合、episode/transition 数、base LMDB bytes/SHA、四种 variant 的 condition→mode 映射与原始 LMDB SHA，并要求 sidecar `COMPLETE` 中声明的 manifest SHA 等于实际 manifest。02:10 继续把三个 `lock.mdb` 纳入逐文件 bytes/SHA 验收，并把远端 inventory 收紧为闭集：除 ModelScope 初始化时固定产生的 `.gitattributes` 外，任何未在 release 中声明的旧文件或误上传对象都会使 verifier 失败，不能只证明“期望子集存在”。02:22 又发现 joint README 声明 `audits/`，但原发布器未上传审计本体；已验证 `image_only_derivation_audit.json` 顶层、三来源和 12 个 source×variant 检查均为 PASS，实际 SHA-256 `342e67f5908fda3fdbd8fada2e321dfad9ca651f7be003c232712d912deb8465` 与 release manifest 完全一致，并将其作为 `audits/image_only_derivation_audit.json` 纳入上传、闭集 inventory 及独立下载复算门。尚在等待 sidecar 的 joint release watcher 已于 02:22 精确重载以采用新流程，base 上传不受影响。脚本已通过 `bash -n`、`py_compile` 与实际 JSON/hash 断言；任何内部字段不闭合都会在生成 `verification.json` 前失败，因而不能触发三个清理 watcher。22:49 另用 ModelScope 公共文件做了下载实测：API 返回的 64 位 `blob_id` 与下载内容的 SHA-256 完全一致且 bytes 相符，确认 verifier 可用同一套 bytes/SHA-256 逻辑验收普通文件与 LFS 对象。

21:07 曾按节点做只读 inventory；2026-09-07 01:56 又用最终终验的同一扫描逻辑重新核对，而不是沿用旧快照：228、230、232、236、238、240、243 的所有本地 SSD/NVMe 根中当前实际存在 **9 个** joint condition 目录，逐一等于 4090 清理 watcher allowlist；其中此前快照记为不存在的 243 colored-GP 现已实际存在，独立 helper audit 为 `audited_idle`、107,760,525,312 bytes，因已在 allowlist 中仍会在远端验收后精确清理。02:06 对 9 个目录逐项 `du -sB1`，合计 **969,913,004,032 bytes（903.3019 GiB）**；其中 232 的 GP+skill 在 `/home` 与 `/data` 各有一份，两份都已显式列入清理器。PPU96 根盘的 2 个 condition 与 EPFS 的 3 个 condition 也逐一等于 PPU 清理 allowlist；EPFS `.audits_v3_5conditions` 属于保留的验收证据，不是训练数据。NAS canonical、PPU/EPFS 与 4090 三层当前登记的理论总回收量为 **2,100,694,317,089 bytes（1,956.4240 GiB / 1.9106 TiB）**。由此，远端 verifier 通过且各 reader 退出后，所有当前观测的 joint 数据载荷都有对应清理动作，不会只回收 canonical 而遗漏热副本。

2026-09-07 01:53 增加最后一道跨节点 payload-zero 终验，避免仅凭预先登记的 allowlist 回执声称“全部删除”。tmux `rr_joint0906_modelscope_joint_retirement_audit_r218` 只在 NAS、4090、PPU96 三类 cleanup COMPLETE 全部存在后启动实际扫描：重新核对 7 台 4090 与 PPU96 的 hostname/user，扫描所有本轮使用过的 `joint_training_0821` condition 根（显式排除需保留的 `.audits_v3_5conditions` 证据目录），并复查 NAS campaign 的 `raw/processed/publication/staging` 及任意残留 `.lmdb`。01:56 dry-run 已覆盖全部节点并发现上述 243 副本，同时验证 PPU 审计目录排除边界；修正版 auditor 已精确重载。只有 SSH/身份错误为 0 且剩余 payload 为 0，才原子写出 `logs/modelscope_joint_main_0906/joint_retirement_audit/COMPLETE` 和 inventory SHA；总 pipeline 也已重载为必须等待该门通过才允许完成。当前 auditor 和新总监控 pane 均 live，尚在等待上游清理，未执行额外删除。

2026-09-07 03:03 在 verifier 尚未完成、任何清理均未触发的安全窗口复核破坏性边界：NAS 只命中该 joint campaign 的四个 payload 根；4090 与 PPU/EPFS helper 均按 hostname+绝对路径 allowlist，要求目标恰好是 FurnitureBench/ManiSkill/AutoMate 三个 LMDB，并通过 `fuser` 与离线进程快照 reader gate。审计同时发现 4090/PPU orchestrator 原先只 grep `all_checks_pass=true`，虽仍由同一个 COMPLETE 门保护，但弱于 NAS 的结构化解析；现已升级为逐项断言 verification schema、`which=joint`、精确 repo ID、全帧审计、三个 source 的 bytes/SHA 与 loader smoke，并只重载两个尚在等待的 tmux。新脚本 SHA-256 分别为 `c80d7376...8fc999e` 与 `00334567...5dfa13f`，03:03 两个 pane 均 live；主实验补充数据、checkpoint 与保留证据仍全部位于 allowlist 外。

2026-09-07 04:00:59，主实验补充 `rgbd+skill` 基础 LMDB 的 ModelScope 上传事务也正常闭合：3/3 文件 committed、0 failed，upload report 总耗时 12,648.4 秒。04:07 又从 ModelScope API 独立读取远端 `lmdb/`，闭集恰好为 marker、`data.mdb`、`lock.mdb` 三个对象，三者 bytes 与 content SHA-256 均和本地 canonical 文件或已闭合 audit manifest 一致，回执在 `logs/modelscope_joint_main_0906/main_upload/`。该里程碑只证明 main base 上传结束；main 发布仍需等待其 FurnitureBench sidecar 完成并通过独立远端全仓闭集、下载与 loader 验收。它不替代 joint release verifier，也不会打开 joint 数据清理门。

2026-09-07 05:28 用户再次明确：joint train data 在其 ModelScope **完整发布并独立远端验收通过后**即可全部删除，为主实验补充训练腾空间。这里的“全部”覆盖 NAS campaign payload、4090 训练热副本及 PPU96/EPFS 副本；主实验补充数据不在删除 allowlist 中，checkpoint、manifest、audit、upload/cleanup receipt、gate、日志与 eval 结果必须保留。05:24 sidecar 权威进度为 joint FurnitureBench `234,000/251,980`、main FurnitureBench `101,000/125,307`；按近一小时约 400 frames/min/lane 的实测速率，构建暂估分别约 06:09 与 06:25 完成，但清理仍必须继续等待 joint release 上传、独立远端闭集/bytes/SHA/下载/loader/全帧重建验收以及 reader gate，不能由 base-only 上传完成提前触发。

2026-09-07 03:22–03:49 利用 r218 3060 空档启动了 ManiSkill cross-simulator smoke，并把发现的问题全部限制在 `logs/` 临时 eval adapter 内，未修改本地或远端 RR source tree。依次发现并 fail-closed 修正：项目 Actor 的自定义 `load_state_dict` 不接收 `strict=`、Unix socket 绝对路径超过系统上限、checkpoint 的 `control_mode=pos` 输出为绝对 TCP target 而非 canonical delta，以及 ManiSkill 默认 `pd_ee_delta_pose` 的 0.1 rad 专属范围会拒绝约 0.104–0.106 rad 的合法策略输出。最终执行合同为：actor 用同帧 `ee_pos/ee_quat` 把 `pos/relative` 输出严格恢复成 RR canonical body-frame delta；ManiSkill client 再通过现有非归一化 `pd_ee_pose` 恢复绝对 base-frame TCP target 原样执行，不裁剪策略动作。正式 colored-GP/PickCube canary 于 03:47 完成 36/36 rollout、零 error、103 秒、峰值 2675 MiB，本地与 236 归档 `result.json` SHA-256 均为 `a2692612da35bf278f5f8ff911f0e9a4108f5e89e50ae1e11906f8f5075bfd35`。由于 236 八卡仍由其他用户持有，03:49 将 ManiSkill 17 checkpoint × 5 task × 36 rollout 明确委派到 r218：每个 task 与 FurnitureBench 共用 flock，FB 有新 checkpoint 时只延后当前 task；每个 cell 本地全量审计后同步到 236 并复核 SHA，最后才同步 `.complete`。236 原两个 ManiSkill 等待会话已精确替换为不占 GPU 的 delegation watcher，避免双端重复；AutoMate 仍按 2× default + SBC、12 env × 3 batch 在 236 GPU1 等待。按 canary 实测约 9 分钟/checkpoint，当前 9 个 ready checkpoint 约需 1.3 小时，其余 8 个随训练 receipt 到达继续执行。

2026-09-07 05:59 236 GPU1 释放，AutoMate handoff 在连续 12 次空闲采样后启动 smoke。首次 actor 因每次 run 隔离 `XDG_CACHE_HOME` 而找不到已有 ResNet18 权重、联网下载又遇到 TLS EOF，在创建 socket 前 fail-closed 退出；该目录没有 client/result/`.complete`，已改名隔离，未进入指标。只在非仓库 `eval_tools` wrapper 中显式复用 `/home/hy/rr_joint_training_20260904/torch-cache`，并在 smoke/正式 runner 启动前校验权重为 46,830,571 bytes、SHA-256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`；脚本本地/236 SHA 与语法均通过，未修改远端 RR source。06:16 重试越过原故障点，06:19 smoke 为 `1/1`、零 error、五阶段均成功，独立 schema/provenance/result-SHA 审计 PASS。06:21:22 正式 12-env 队列启动；formal colored-GP 于 06:32:46 完成 `171/180`，formal GP 于 06:44:25 完成 `168/180`，两者均为 5/5 task、360 rollout 合计零 execution error，随后自动接入 formal GP+skill。06:43 生命周期审计器也修正为只要求合同上应长期存活的三个 session，允许已产生有效 `.complete` 的 smoke session 正常退出；统一 cross-simulator queue audit 再次 `all_checks_pass=true`、9 verified / 8 waiting。

同日 06:21 joint FurnitureBench sidecar 已完成精确 `251,980/251,980` 帧的逐帧 image-only 审计，但这不是 sidecar 最终完成点：builder 还会重新 SHA-256 读取 base 与四个 variant 的完整 `data.mdb`。五份文件合计 375,636,791,296 bytes；06:24 直接读取 `/proc/2846082/fdinfo` 实测 base 哈希 30 秒前进 2,852,126,720 bytes（约 95 MB/s），06:38 已完成 base 并切入第二份 GP+skill 文件。Main 同期完成到 `120,000/125,307` 帧，结束后也需哈希约 191 GB。考虑两 lane 共享 NAS，joint/main 原子 `COMPLETE` 的滚动 ETA 修正为约 07:30–08:00 / 07:45–08:30；只有 part manifest、五份原始 LMDB SHA、merge manifest 与 `COMPLETE` 全部闭合后才会触发 release，不以帧计数代替验收。

2026-09-07 07:43 joint 三来源 sidecar 已原子合并，07:44 完成 ModelScope release；07:50 独立远端 verifier 对闭集对象清单、逐文件 bytes/SHA、三份 canonical LMDB 首尾帧 zstd 解码、嵌套 scripted provenance、base raw image mode 及全帧 sidecar 审计全部 PASS。随后用户授权的清理门正式打开：NAS `raw/processed/publication/staging` 于 07:51 删除，删除前 `du` 合计 **592,012,251,136 bytes（551.354 GiB）**，available 从 19,144,692,727,808 增至 19,736,616,763,392 bytes；PPU96/EPFS 五个 condition 副本共 **538,870,971,392 bytes** 同轮全部删除。4090 已删除四个 idle 副本，仍有 paired reader 的副本继续每 5 分钟复核后删除；230 `rgbd-skill` 因还要供正式 batch-512 successor 使用，额外等该 successor completion audit PASS 后再删。主实验补充数据完全位于删除 allowlist 外；joint checkpoint、manifest、audit、eval、上传/验收/清理回执继续保留。最终状态仍以跨 7 台 4090、PPU96/EPFS 与 NAS 的 payload-zero 终验为准，不能把当前分阶段回收误记为全部退役完成。

同日 08:07:15，主实验补充 FurnitureBench 的 image-only sidecar 也完成原子发布：300 episodes、125,307 frames，patch 17,271,029 bytes / SHA-256 `e043e17c7c4a1854ab95ff9bbe58631316ebfa2bb888b3f153d4978bc98e5cb1`，manifest SHA-256 `89b8b69e7cd6547736072ad7a16d8b2e1fd5c54cf6a78db252d6c1f9185bbcc3`。08:07:30 上传事务完成，08:08:17 独立远端 verifier 对 `huyue233/furniture-bench-main-100rollout` 的对象闭集、逐文件 bytes/SHA、canonical LMDB 首尾帧、`scripted` provenance 与 sidecar 全帧审计全部 PASS。至此 joint/main 两项 ModelScope 发布均完成；main 五条件 LMDB 仍须供 14 个补训 run 共用，不在 joint 删除授权范围内。

08:19–08:26 按 `reports/claude/batch_train_guide.md` 重新核对动态选机、本地快盘、双卡、reader/completion 分离门禁与存储余量。已回收部分为 NAS 592,012,251,136 + PPU96/EPFS 538,870,971,392 + 4 份 idle 4090 热副本 431,041,789,952 = **1,561,925,012,480 bytes（1,454.656 GiB / 1.4206 TiB）**。剩余五份 4090 副本约 **538.77 GB（0.4900 TiB）**：232 GP+skill、232 colored grasp-part、240 colored-GP、240 grasp-part 均有实际 paired reader；230 `rgbd-skill` 还有已登记的 formal batch-512 successor，故都不在活跃读取期强删。清理 watcher 仍为 live，训练 completion gate 通过后会逐份释放，最后再做 7 台 4090 + PPU96/EPFS + NAS payload-zero 终验。同时复扫 230/232/240 已无额外可删的旧 med LMDB；08:24 快盘门显示 230 可用 173,599,342,592 bytes（PASS）、232 可用 80,973,299,712 bytes（低于 80 GiB 保守线，禁止新 staging）、236 可用 300,089,430,016 bytes（PASS）。

09:13 用户再次确认：joint ModelScope 终验已经通过，因此所有 joint train 数据均应删除并把空间让给主实验补充训练。该确认不改变 reader/completion 安全门：已空闲副本立即清退；剩余五份活跃/后继必需副本登记为待删，并在各自最后 reader 或正式 `rgbd+skill` successor 完成审计后由 watcher 自动删除。主实验补充 LMDB、joint checkpoint、ModelScope/audit/cleanup receipt 与 eval 结果继续保留，且明确不在 joint payload 删除 allowlist 中。

08:31 针对 232 两条 GP+skill 补训 lane 的等待原因做了实时介质审计：`/home` 在 `/dev/nvme0n1p2`（`ROTA=0`），而 `/data` 实际为 `/dev/sda1`（`ROTA=1`）的 14.6 TB HDD，并非早先台账误写的 NVMe。因此不把新 LMDB 放到 `/data` 训练，两条 lane 继续等待 `/home` 上 paired GP+skill 完成及其约 100.34 GiB joint 热副本清退；释放后 NVMe 余量可越过 106,978,025,472-byte staging 门禁。这一决策保持 `batch_train_guide.md` 的“训练数据不得落 HDD/NAS”约束，不会为提前 staging 牺牲训练吞吐。

10:56 用户再次补充确认：joint train data 的 ModelScope 完整发布与独立远端验收已经通过，因而 **joint 数据 payload 的最终目标为 0 bytes / 0 个 LMDB 副本**，释放的空间优先供主实验补充训练；11:36 又明确确认 ModelScope 验收后可删除所有 joint train data。本轮确认不放宽 reader/completion 安全门，也不把主实验补充数据纳入删除范围。当前 NAS canonical payload、PPU96/EPFS 五条件副本和 4 份空闲 4090 热副本已经删除，累计实际回收 1,561,925,012,480 bytes；尚存的 5 份 4090 热副本只是受 reader/completion gate 保护的临时文件，不是长期交付。232 GP+skill、232 colored grasp-part、240 colored-GP、240 grasp-part 在各自最后 paired reader 退出后立即清理；230 `rgbd-skill` 在缺失的正式 batch-512 successor 完成并审计通过后立即清理。任何训练接力均不得把这些 joint 副本登记为永久保留，也不得复制到新的存储位置；最终必须以 NAS、PPU96/EPFS 和 7 台 4090 的实时 payload-zero 复扫 `COMPLETE` 作为退役完成证据。主实验补充 LMDB、checkpoint、ModelScope manifest、上传/核验/清理 receipt、训练与 eval 结果明确排除在删除目标之外。

08:36 又越过 tmux/W&B 快照直接审计 230/232/240 的实际 `bc_ddp` 进程树、GPU UUID↔index 与 `nvidia-smi` compute PID：当前登记的 8 个双卡 run 均有恰好两个 CUDA rank 在指定卡上，共16 张实验 GPU 均无外部 compute PID 混入。230 的外部进程仅在 0/3/6/7，240 的外部进程仅在 0–3，均未触碰。逐 run GPU/rank PID 回执保存在 `logs/main-supplement-0906/placement/live_training_process_audit_20260907T083656+0800.md`；结合 08:34 W&B `7/7 all_checks_pass=true` 和 main seed1 审计 PASS，可排除“pane 存活但训练退出”及 GPU 抢占。08:39 介质复核也证明 230 `/data` 为 `/dev/nvme1n1p1` NVMe（`ROTA=0`，可用 173,594,525,696 bytes），240 `/home` 为 `/dev/sda2` 本地非旋转 SSD（`ROTA=0`，可用 63,741,026,304 bytes）；三台当前训练数据都位于通过门禁的本地快盘。

08:45 补齐了原未覆盖 240 的持续磁盘监控：在非仓库运行编排脚本 `monitor_paired_disk_r218.sh` 中新增 240 `/home/hy`、paired run tmp/fallback 目录和 **50 GiB** 保护线，通过 `bash -n` 后只精确重启 `rr_joint0906_paired_disk_monitor_r218`。新 pane `dead=0`，首份四节点快照为：230 173,592,637,440 bytes `ok`，232 80,942,727,168 bytes `ALERT_LOW_SPACE`，236 300,086,816,768 bytes `ok`，240 63,738,101,760 bytes `ok`；240 的 checkpoint fallback/tmp 仅 8,192/16,384 bytes。后续任一周期低于保护线或 fallback 超过 1 GiB 都会进入同一实时告警表。

08:49–09:06 独立 RGB-D 速度监控发现 230 GPU1/2 出现新的外部共享：原本 `compute_seconds_per_step≈0.393`、`optimizer_steps_per_second≈2.49` 在 epoch 2842 变为 0.774/1.279，而 data wait 仍仅约 1%，排除 LMDB/dataloader 瓶颈。直接核对 GPU UUID、compute PID、owner 和 cmdline 后确认：另一用户 `zhaohengyu` 于 08:44 在 GPU1/2 启动 `medical.molab_growth_train`，各约 1.16 GiB / 22% SM；我方两个 rank 仍各约 16.9 GiB / 76–77% SM，未退出。其中 GPU2 的外部进程已于 08:56 前自行结束，GPU1 当时仍剩 PID 3294020；epoch 2847 已回升到 1.426 step/s（约 70 s/epoch）。08:59 再查 GPU1/2 已只剩我方 PID 1043289/1043290，epoch 2851–2852 完全恢复至 0.394 s/step、2.484–2.486 step/s（约 40.3 s/epoch），与事故前一致；09:01 与 09:06 两个独立持久监控周期连续得到 `foreign_compute_count=0`，09:06 epoch 2862 仍为 2.491 step/s。未终止或干扰对方任务；已把 GPU1/2 每个 compute PID 的 owner/role/cmd 及 `foreign_compute_count` 加入现有 5 分钟 RGB-D 监控，`bash -n` 后仅重启监控 tmux，新会话 `dead=0`。formal `rgbd_skill` handoff 继续要求 GPU1/2 连续多次无 compute PID 才会予约/启动，因而不会在对方任务尚存活时强行开新 run。

09:15 修正 paired aggregate watchdog 的过期布局口径：旧逻辑仍要求已退役的 236 handoff，并没有直接监督后来迁到 240 GPU4,5 / 6,7 的 colored-GP 与 grasp-part，因而会产生 `handoff_missing` 假告警。运行编排脚本现从权威 `training_registry_latest.tsv` 解析实际 host，只在 registry 仍指向 236 时要求该 handoff，并新增 240 两个真实 tmux、训练进度、W&B config receipt 和 completion receipt 检查。脚本 `bash -n` PASS、SHA-256 为 `131d5e3931a8f62f691903e7e0eb2fce0e3ae276d97f6d2c056f881fb24b1b29`；只重启本地 watchdog，未触碰训练。首轮 09:15 快照无新 `WATCHDOG_ALERT`，直接观测 240 colored-GP epoch 1395、grasp-part epoch 1355，两个 config receipt 均 PASS。

09:08 进一步审计“稳定运行”所需的可恢复性，而不只看进程和 W&B：NAS 上 7 个 paired `actor_chkpt_last.pt` 均存在、大小为 617,370,402–618,554,386 bytes，且每份都有同名原子 meta。当时的 meta epoch/global step 分别为 colored-GP 1379/138000、GP 2319/232000、GP+skill 2369/237000、RGB-D 2859/286000、grasp-part 1339/134000、colored grasp-part 1949/195000、RGB 1919/192000，全部满足 `global_step=(epoch+1)×100`并在数分钟内持续更新。7-run 聚合周期点已通过 1000-epoch `all_checks_pass=true`；此后各 run 最近的独立 500 倍数恢复点也已落盘，其中 RGB-D 已有 epoch2499/step250000。主实验 seed1 也有 618,553,938-byte 的 epoch1499/step150000 last checkpoint。因此节点如果在最后阶段失效，已有可追踪 NAS 恢复点；最终完成仍要求 epoch2999/step300000、严格加载、SHA 和 W&B finished 全部通过。

09:32 磁盘监督补齐趋势证据：原 `history.log` 只保存告警节点，无法对仍为 PASS 但接近保护线的 240 做耗尽时间外推。现保持原阈值与告警逻辑不变，另将四台节点每个 5 分钟快照全部追加到 `paired_disk_monitor/all_history.tsv`。脚本 `bash -n` PASS、SHA-256 为 `453445bcbaee5167d1005a45bd33fa258b7c7844d5c14d63db6d2035cf4c934c`，只重启磁盘 monitor、未影响训练。首轮全量记录为 230 `172,961,394,688`、232 `80,904,118,272`、236 `300,040,671,232`、240 `63,624,802,304` bytes；状态依次为 PASS、受控低空间、PASS、PASS。230 当轮 `checkpoint-tmp=617,410,560` bytes 是低于 1 GiB 的原子 checkpoint 临时文件，fallback 仍仅 16 KiB；后续全量历史可区分一次性 checkpoint 波动与持续磁盘泄漏。

09:38 第二个全量磁盘周期已按预期追加，证明新历史链持续工作。230 的 checkpoint-tmp 已回落到 32 KiB且可用空间回升到 `173,577,134,080` bytes，确认上一周期只是原子保存波动；232 五分钟只下降 585,728 bytes，仍为稳定的受控低空间。240 从 `63,624,802,304` 降至 `63,612,608,512` bytes，首个短窗口约 40.5 KiB/s；相对 50 GiB 保护线仍有 `9,925,517,312` bytes（9.25 GiB）余量。若仅作保守线性诊断，约 68 小时才触线，显著晚于 paired grasp-part/colored-GP 约 17.5 小时的完成 ETA；但只积累了两个样本，不把该外推当完成保证，仍由 5 分钟门持续监督。

11:57–11:58 对最早预计 15:52 触发的 232 GP+skill 接力做了启动前全链审计。paired GP+skill 远端 tmux `dead=0` 且实时训练 step 约 2.66 it/s；其 joint 热副本实占 `107,760,279,552` bytes，并由实际 dataloader worker 持有，因此清理 watcher 正确保持 `busy_reader`。232 `/home` NVMe 当前可用 `81,004,195,840` bytes，低于 main LMDB placement 的 `106,978,025,472`-byte 门；paired completion 后删除 joint 副本将把可用空间提高到约 `188,764,475,392` bytes。待复制的 main GP+skill LMDB 为 `38,258,548,736` bytes，落盘后预计仍余 `150,505,926,656` bytes（140.17 GiB），高于固定 64 GiB 训练 headroom。两个补训 lane 共用 condition placement flock：GPU4,5 lane 当前持锁等待空间，释放 joint 副本后只复制一次并释放锁；GPU6,7 lane随后复用同一 `.placement-ready`，以 paired GP+skill completion receipt 启动 seed `2026090702`，GPU4,5 lane继续等待 paired GP receipt 后启动 seed `2026090701`。两份脚本 `bash -n` PASS，两个 lane、paired trainer 和 cleanup watcher 均 `dead=0`；没有把训练数据放到 232 HDD，也没有在 reader 存活时提前删除。

11:59–12:00 继续预审 paired GP+skill 完成后的 eval 扇出。r218 FurnitureBench watcher 与 236 ManiSkill/AutoMate 两队列均映射到同一权威 receipt `.../4090_232/training/paired_seed2026090601/rgbd_gp_skill.completion.json`；FB runner 在下载后复核 receipt `all_checks_pass`、experiment、checkpoint bytes/SHA，并从 checkpoint 再验 epoch 2999 / step 300000 / LMDB config。两个 cross-simulator runner additionally 强制训练 commit、receipt epoch/step、checkpoint bytes/SHA；ManiSkill 固定 5×36、AutoMate 固定 5×36、12 env、`training_2x_sbc`、scripted。五个相关 shell 入口 `bash -n` PASS，跨模拟器总审计重跑为 `all_checks_pass=true`、10 verified / 7 waiting；因此 receipt 生成后会同时被三类 eval 队列拾取，不需要人工再启动。

12:01–12:03 审计 formal `rgbd_skill` 的备用卡对边界。现有 handoff、pressure gate、training queue 与 completion auditor 都按 230 GPU1,2 的单一已登记路径闭合；230 GPU4,5 已由 paired RGB reader占用，释放后又有 main seed `2026090702` 的稳定 handoff。当前不把 formal runner 静默扩展到 GPU4,5，也不让两个 handoff 竞态抢同一卡对。若 GPU1,2 上的外部任务持续到 paired RGB 接近完成，则在 GPU4,5 实际释放前重新核对 formal 是否已启动、两个 predecessor completion receipt、owner 与本地数据/磁盘状态，再显式决定是否让 formal 优先于 main seed2；任何重排都必须同步更新 training queue 的 host/GPU/tmux 登记和 completion auditor 合同。当前无安全空闲双卡，继续由 GPU1,2 handoff 每 5 秒等待，不抢占他人任务。

12:03–12:04 绕过 tmux 与 W&B，直接从三台训练节点读取最新 `TRAIN_TIMING`、terminal marker、GPU compute PID 和磁盘。六个 active paired 的远端 epoch 为 colored-GP 1657、GP 2593、GP+skill 2645、grasp-part 1615、colored grasp-part 2212、RGB 2192；主实验 `rgbd_skill` seed1 为 1773。七条 active run 均无 terminal marker，optimizer throughput 为 2.390–2.669 step/s，data-wait fraction 仅 1.4%–2.6%，与此前 compute-bound 稳态一致。232 八张实验卡各有且仅有对应 rank、每 rank 约 16.9 GiB；240 的 paired rank仍只在 GPU4–7，230 paired RGB 仍只在 GPU4,5。节点可用空间为 230 `/data` `173,541,576,704`、232 NVMe `80,999,538,688`、240 SSD `63,497,342,976` bytes，均未越过各自 fail-closed 阈值；完成的 paired RGB-D 保留 `exit_status=0`。因此 11:52 的 W&B PASS 有独立运行时证据支撑，不是仅远端 history 或 pane 存活。

12:05–12:06 补充 NAS 恢复点审计。六个 active paired 与 main `rgbd_skill` seed1 的 `actor_chkpt_last.pt`/原子 `.meta.json` 均存在，checkpoint 大小为 617,370,402–618,554,386 bytes；最近 meta epoch/global-step 分别为 colored-GP 1659/166000、GP 2589/259000、GP+skill 2639/264000、grasp-part 1609/161000、colored grasp-part 2209/221000、RGB 2189/219000、main skill 1769/177000，全部满足 `global_step=(epoch+1)×100`。active checkpoint 距审计时仅约 2.5–7.7 分钟，符合每 10 epoch 原子刷新节奏；已完成 paired RGB-D 的 final meta 则保持 epoch 2999 / step 300000。由此训练节点若意外失效，七条 active run 都有近期、路径和 step 一致的 NAS 恢复点。

12:09 用磁盘监控最近 13 个周期（约 60 分钟）对 `available + checkpoint_tmp` 做稳健 Theil–Sen 趋势估计，排除原子 checkpoint 临时文件造成的单点跌落。230 `/data` 的下降约 10.0 MiB/h，距 80 GiB 保护线约 8,351 小时；240 SSD 下降约 83.6 MiB/h，距 50 GiB 保护线约 112 小时，显著晚于其 paired 完成 ETA。232 NVMe 在波动中净回升约 175.9 MiB/h，当前虽比 80 GiB 告警线低 4.57 GiB，但没有继续耗尽趋势，并将在 GP+skill 完成后按 reader gate 回收约 100.34 GiB。236 `/home` 在包含本轮 eval/runtime 输出的近一小时窗口下降约 2.54 GiB/h；不能把全部下降归因于本实验，但其仍有 154.27 GiB 保护余量，按该保守趋势也约 60.7 小时才触线。当前跨模拟器队列等待新 receipt，不会持续按早前结果生成速率增长。没有节点在下一批训练/接力 ETA 前出现 ENOSPC 风险，原阈值和 fail-closed 策略保持不变。

20:18 纠正 real-sim 进度表的分母与 ETA：四个正式进程从启动起实际均为 `training.num_epochs=5000`、`steps_per_epoch=100`，并没有改成 3000。该事实由远端实际进程命令、`run_metadata.txt`、Hydra `config.yaml`/`overrides.yaml`、W&B resolved config 和 completion watcher 的 epoch 4999 / step 500000 完成门相互印证。此前表格把它们按 joint/main 的 3000 epoch 口径登记，属于文档与 ETA 错误，不影响正在运行的训练，也不会让 watcher 在 epoch 3000 提前完成或触发接力；下表已全部改回 5000 并按最近约 35 分钟实测速率重算。

#### real-sim 与联合训练实际 config 对照（2026-09-08）

real-sim 的 `5000` 来自固定的配置继承链 `rgbd/real_ol_cotrain_colored_gp_fullframe` → `rgbd/real_ol_cotrain_colored_gp` → `rgbd/real_ol_cotrain` → `rgbd/base`；commit `b6bcdb22fe873d8f86f2a430539eda476e0db93f` 的 `rgbd/base` 定义 `training.num_epochs=5000`，full-frame 配置只增加不裁剪设置。正式 runner 又显式传入 `training.num_epochs=5000 training.steps_per_epoch=100`，completion watcher 固定验收到 epoch 4999 / step 500000。用户给出的启动合同指定使用该 experiment，但没有另行覆盖为 3000；`3000×100` 是 joint/main 的 `batch_train_guide.md` 合同，不会被这个独立 experiment 自动继承。因此当前四组是配置一致的 5000-epoch 比较，但不能把它描述成与 joint 等训练步数的 compute-matched 对照。

| 配置项 | real-sim full-frame 四组 | joint formal / paired | 实质差异 |
|---|---|---|---|
| 训练代码 | `b6bcdb22...` | `cc10423b...` | real-sim 使用加入 full-frame cotrain pipeline 的提交；joint 使用已固化的 joint 训练快照 |
| task / domain | `one_leg`；`real`、`sim` 或二者 | `one_leg, round_table, lamp`；FurnitureBench + AutoMate + ManiSkill | 单任务 real/sim ablation 对比三任务、三来源联合训练 |
| condition | 四组均为 `rgbd+colored gp`，`skill_one_hot=false` | 八种 condition 分别切换 RGB-D / GP / skill / grasp；当前 formal 为 `rgbd+skill` | real-sim 只改变训练数据组成，不改变标注 condition |
| 图像路径 | 原始 RGB-D `240×320`，`image_spatial_transform=none` | 存储/训练输入 `224×224` | real-sim 明确不 crop、不 resize；其视觉计算量更高 |
| 模型 | diffusion actor；DiT 512/6 layers/8 heads；ResNet18 RGB-D pretrained + GroupNorm；horizon 8/32/1 | 同左 | 主干结构一致 |
| 优化 | actor/encoder LR `1e-4`；cosine；两类 warmup 均 10,000；weight decay `1e-6` | 同左 | 优化器主参数一致 |
| global batch / DDP | `256`；2×4090，per-rank 128 | `512`；2×4090，per-rank 256 | joint 每步样本数是 real-sim 的 2 倍 |
| 训练预算 | `5000 epochs × 100 steps` = 500,000 optimizer steps | `3000 × 100` = 300,000 steps | real-sim step 数为 joint 的 1.667 倍；按 global samples 则约为 0.833 倍（128M 对 153.6M） |
| 数据采样 | `env_sampling_weights=null`；混合组按合并数据集样本/帧分布 shuffle，`real10+sim400` 只额外把 real cap 到 10 episodes | 固定 FurnitureBench/AutoMate/ManiSkill = 50%/35%/15%，每 epoch 精确 25,600/17,920/7,680 samples | real-sim 没有固定 real:sim 比例；joint 必须保持固定来源比例 |
| checkpoint | last 每 10 epoch，永久点每 1000 epoch，最终门 4999/500000 | last 每 10 epoch，永久点每 500 epoch，最终门 2999/300000 | 保存周期与最终验收门不同 |
| W&B | online；`real-sim-one-leg-rgbd-colored-gp-fullframe-cotrain` | online；`rr-joint-training-0821-20260904` | 分属独立 project，避免混淆正式 joint 结果 |

四组 real-sim 的实际数据选择仅有以下差异：`real40+sim400` 使用 40 条 real + 400 条 sim；`real40` 只用 40 条 real；`real10+sim400` 复用相同两份 LMDB但把 real cap 为 10 条；`sim400` 只用 400 条 sim。四组其余模型、augmentation、优化器、batch、epoch 和 checkpoint 合同保持相同。

18:12 对 `randomness=[low,med]` 是否会引入额外数据做了代码级和运行时复核。固定训练 commit `b6bcdb22...` 的 `src/train/bc_ddp.py` 明确只有在 `data.data_paths_override is None` 时才将 `environment/demo_source/randomness` 交给 `get_processed_paths(...)` 做目录发现；本轮四份 resolved config 的 override 均非空，因此实际走 `path_override(cfg.data.data_paths_override)`，不会扫描或追加任何其他 `low`/`med` 数据。混合两组只打开从 PPU96 直传并完成 bytes/SHA 审计的 `osc/real/.../low/.../real40-timeline10hz-rgbd-skill-point-colored-zstd.lmdb` 与 `diffik/sim/.../med/.../rgbd-skill-point-colored-zstd.lmdb`；real40 单组只打开前者，sim400 单组只打开后者，real10+sim400 则在相同两份物理 LMDB 上仅把 real episode cap 为 10。这里的 `med` 是第二份指定 sim400 LMDB 自身的路径/来源标签，不代表额外混入第三份 med 数据；若将“不要 med”解释为连该 sim400 LMDB 也排除，则会与“保留 PPU96 下载的两份 LMDB”互相矛盾，本轮按后者这一明确数据闭集执行。

18:17 将上述结论从人工审计提升为最终 completion 硬门。四个 group 的 completion watcher 现在会从 final checkpoint 内嵌 resolved config 逐项断言：精确的 `data_paths_override` 闭集、对应的 `environment/demo_source/randomness`、以及仅 `real10+sim400` 存在且等于 10 的 real episode cap；receipt 新增 `data_contract` 并标记 `path_resolution=explicit-override-only`。四份现有 resolved config 的离线合同测试均 PASS，脚本 `bash -n` PASS，SHA-256 为 `77308ad3...e47611`。随后只对四个本地 completion watcher 做精确 respawn，未操作训练：四个 pane 均 `dead=0`，重新观测 epoch 3489 / 3179 / 3119 / 1830、`live=1`；11 个双卡训练的 22 个 rank PID 与重载前完全一致。按用户确认，不再启用或争抢新卡，后续只复用当前卡对执行既定接力。

18:21 复核数据发布和剩余热层。ModelScope joint/main 两份远端 verification 仍为 `all_checks_pass=true`：joint 发布物精确包含 FurnitureBench 600 / 251,980、ManiSkill 1,050 / 125,856、AutoMate 4,950 / 27,654，main 发布物为 FurnitureBench 300 / 125,307；远端文件闭集、SHA、全帧审计、首末帧 decode 和 scripted provenance 均已通过，joint NAS 与 PPU96 原始 payload 清理 receipt 也均 COMPLETE。18:17 本地/服务器闭集仍为 21 个 `data.mdb` / 766,361,874,432 bytes、`unreachable_roots=0`：3 份供 230 formal reader，3 份为 232 paired GP+skill resume 热层，12 份为 232 HDD 四-condition 恢复 staging，3 份为 240 paired grasp resume 热层；NAS resume staging 已为 0。以上每组均有尚未完成的唯一 reader/resume/placement owner，不能提前删。18:19 快盘余量为 230 119,852,855,296、232 81,408,536,576、236 250,589,024,256、240 112,387,129,344 bytes；232 低于 80 GiB 软门但高于 64 GiB 硬门，继续禁止新增 staging，等待 paired GP+skill reader 完成后按 gate 回收约 100 GiB。230 根盘 12,116,684,800 bytes，高于 10 GiB 硬门但仍处于 12 GiB warning；所有训练 checkpoint/LMDB 均不写根盘。

18:24 受管温控在 18:22 单点捕获 232 GPU3 hardware slowdown 后立即做 5×2 秒只读复采：GPU3 HW slowdown 为 1/5、GPU0 为 1/5，其余为 0/5，未形成持续硬件节流；软件温控主要见于 GPU0/1/4/5，最高 88 °C。八张卡利用率全程 96%–100%，real-sim 与 main checkpoint 均继续推进。按用户“不占新卡、充分利用当前卡”的决定，不迁移、不降 batch、不改 power/clock，只保留温控、吞吐、loss 与 checkpoint 联合监督。

18:39 再做 230/232 各 10×2 秒密集复采。230 未出现 HW slowdown，GPU3 出现 5/10 个 SW slowdown 点、最高 89 °C；232 GPU2 出现 2/10 个 HW slowdown 点，GPU5 出现 1/10 个 HW slowdown 点并最高 90 °C，其余主要为间歇 SW slowdown。各训练卡绝大多数采样仍为 95%–100% utilization，18:36 的 11/11 NAS checkpoint 恢复点审计继续 PASS，W&B/loss/throughput 状态源也全部通过，因此当前将其判定为“存在间歇热节流但训练仍连续推进”，不迁移、不暂停、不改 batch/power/clock；若后续出现 checkpoint 超时、吞吐持续下降或 loss 非 finite，再由 fail-closed 监督门升级处理。

18:50 在人工重跑恢复点审计时暴露监督器自身的并发写缺陷：持久 monitor 与手动 audit 可能在 NAS 遍历变慢时同时复用同一个 `latest.json.incoming`，其中一个进程 rename 后另一个仍可能向相同 inode 写入，导致 `latest.json` 尾部出现额外 JSON 数据。checkpoint 本体、训练进程与 W&B 均未受影响。已在 audit 内加入覆盖整个快照周期的 `fcntl` 排他锁，并将临时文件改为带 PID 的唯一文件后再 `os.replace`；两份并发 audit 实际回归均退出 0，最终 JSON 可单次解析、11 个 run 唯一、无遗留 incoming，11/11 checkpoint PASS。修复后脚本 SHA-256 为 `12df13ca...8c173`，无需重启训练或 watcher；18:57:53 持久 tmux monitor 已在自己的下一周期自动加载新脚本并写出 `active_count=11/all_checks_pass=true/state=pass`，修复闭环。

18:59 后续持久采样显示热状态已明显回落：20 张受管卡最高 80 °C、无 HW slowdown，仅 232 GPU1 有单点 SW slowdown；所有卡利用率仍为 97%–100%。四条 real-sim completion watcher 与四条对应 successor supervisor 逐会话核对均 `dead=0`，所以继续保持当前资源分配，不抢新卡、不提前迁移。

19:04 对最接近完成的 `real40` 绕过聚合状态文件直接核对实际会话：232 tmux `dead=0`，GPU4/5 为 99%/98% utilization、76/77 °C；pane 内 `TRAIN_TIMING` 已推进至 epoch 3577、loss finite，NAS rolling checkpoint 也从 epoch 3559 推进到 3569 / step 357000。由此确认聚合器 10 分钟刷新间隔内训练和恢复点都在真实前进，不做误重启。

19:05 对全部 11 个训练 pane 做同样的 `TRAIN_TIMING` 直读，当前实际 epoch 为：real-sim `real40=3579`、`real40+sim400=3269`、`real10+sim400=3208`、`sim400=1877`；main supplement `colored-GP s1=1970/s2=1770`、`GP+skill s1=1764/s2=1755`、`skill s2=1783`、`RGB-D s2=1799`；joint formal skill `2124`。四台机器身份均为预期 `10-71-106-{230,232,236,240}:hy`，不存在 pane-level 停滞或意外退出。

19:08 修复后的持久 checkpoint monitor 第二轮继续自动 PASS：11 个 meta epoch 为 real-sim 3579/3269/3209/1879、main 1969/1769/1759/1749/1779/1799、formal skill 2119，最大 age 488.1 秒。19:07 温控快照 20/20 卡无 HW/SW slowdown、最高 82 °C、利用率 94%–100%；real-sim 最新吞吐为 3.474/3.431/3.435/1.729 step/s，其中两条混合数据 run 在温度回落后速度恢复，粗略 ETA 分别约为 09-09 06:30、09:10、09:40，以及 09-10 21:20。磁盘状态不变：232 可用 81,349,378,048 bytes，仍高于 64 GiB 硬门但低于 80 GiB 软门，禁止新增 staging；21 个 joint `data.mdb` / 766,361,874,432 bytes 全部仍有唯一 reader/resume owner。

19:11 对上述 21 份现存 `data.mdb` 的最终清理责任再做脚本级闭集核对，确认没有因旧 ModelScope cleanup watcher 只显示两个 pending label 而漏项：230 的 3 份 `rgbd-skill` 继续由该 watcher 的 `formal_rgbd_skill_successor_pending` 门保护并在 formal skill completion audit 后清理；232 NVMe 的 3 份 `rgbd-gp-skill` 由 paired GP 复用，随后 paired GP+skill supervisor 以 `cleanup_after=true` 精确删除；240 的 3 份 `rgbd-grasp-part` 由 paired grasp supervisor 在完成审计后删除；232 HDD 的 12 份四条件重建 staging 则由 `rr_fullframe0907_joint_resume_final_cleanup_r218` 等待 colored-grasp 最后一份 placement 验收后整体清理。GP+skill 与 grasp 是原副本清理后为恢复任务重建的临时副本，旧 watcher 因已有原清理 receipt 而有意跳过，第二阶段 supervisor 才是当前 owner；未来 232 colored-grasp 热副本同样由其 paired supervisor 完成后删除并释放 protection marker。四类现存 payload 因而各有唯一、互不冲突的清理 owner。

19:18 持久 checkpoint monitor 第三轮继续自动 PASS，11 个恢复点推进至 real-sim 3599/3289/3229/1889、main 1979/1779/1779/1769/1799/1809、formal skill 2139，最大 age 458.4 秒；未出现 completion receipt。230 根盘 12,079,448,064 bytes，仍高于 10 GiB 硬门；232 快盘 81,336,578,048 bytes，继续维持不新增 staging。跨模拟器 19:15 重跑远端闭集审计仍为 12 verified / 5 waiting、`all_checks_pass=true`。

19:29 第四轮持久 checkpoint 审计继续 **11/11 PASS**，恢复点为 real-sim 3619/3309/3249/1899、main 1989/1789/1789/1779/1809/1829、formal skill 2149，最大 age 541.3 秒。19:27 温控快照无 slowdown、最高 78 °C；该单点同时看到 232 GPU1/3 利用率 48%/0%，立即对 `real10+sim400` 做 5×2 秒复采，五轮均恢复为 GPU1 95%–98%、GPU3 98%–100%，温度 68–72 °C，pane `dead=0` 且 `TRAIN_TIMING` 已从 epoch 3255 推进至 3256，确认只是 checkpoint/同步瞬时空档，不是训练停滞。同一分钟 W&B 也刷新为 real-sim 3626/3315/3255/1900，四条 run 均 `running/all_checks_pass=true`，吞吐 3.477/3.455/3.511/1.728 step/s。

19:32 共租户盘点显示本实验 22 个 CUDA rank PID 与前次逐一相同，证明没有训练重启；外部 GPU 进程从峰值 15 个降至 11 个，当前为 230 五个、236 三个、240 三个。按 230 各 run 最近 12 个完整 `TRAIN_TIMING` 而非全程平均重算：formal skill 42.244 s/epoch（2.367 step/s，保守 ETA 09-09 05:21）、colored-GP seed1 49.024 s/epoch（2.040，ETA 09:06）、colored-GP seed2 50.139 s/epoch（1.995，ETA 12:13）、skill seed2 43.048 s/epoch（2.323，ETA 09:38）。外部进程仍分别与这些 run 的部分 rank 共卡，因此不把进程数量下降等同于全卡独占，也不据此改训练配置或迁移。

19:34 对紧余量盘按 1/2/4/8 小时窗口做线性趋势审计。230 根盘当前 12,056,014,848 bytes，距 10 GiB 硬门尚有 1,318,596,608 bytes；最近 1/2 小时净下降 38,191,104 / 75,120,640 bytes，对应外推约 32.9 / 30.8 小时才触硬门，明显晚于 formal skill 约 9.8 小时后的预计完成时间。232 NVMe 当前 81,314,816,000 bytes，距 64 GiB 硬门 12,595,339,264 bytes；最近 1/2 小时趋势外推约 159 / 154 小时才触门，而 real40 预计约 11 小时后完成并启动后续约 100 GiB 热副本清退链。因此两处目前均无需暂停训练或删除未授权文件，但 230 继续保留 5 分钟 warning/hard-gate，232 继续禁止新增 staging。

19:38 第五轮持久 checkpoint 审计仍为 **11/11 PASS**：real-sim 3639/3329/3269/1909、main 2009/1799/1809/1799/1819/1849、formal skill 2169，最大 checkpoint age 582.5 秒；四条 real-sim completion receipt 仍均不存在，故所有 successor 正确保持等待且未预占新卡。同期温控最高 81 °C、0 alert，三个 eval queue 继续按分钟写入 14/5/5 个 pending。

19:47 按“不占新的卡、充分利用当前显卡资源”的最终调度约束，对 230/232/236/240 的 reservation 实际状态做了第二种实现独立复核。四机共 28 份 reservation JSON 可完整解析且全部为 `state=released`，`lslocks` 未发现任何 `gpu-reservations` 锁被持有，GPU compute 表也只有当前 11 个双卡训练的 22 个 rank，没有额外的 3 GiB reservation Python 进程。232 上 `pgrep` 命中的 `rr_fullframe0907_real10sim400_claim_gpu1` 实际是自 09-07 起运行的 tmux server 原始 argv；进程树和 GPU PID 均证明其下没有 reservation child，不能将其误判为重复显存占位。236 上孤立的 seed2 grasp `*.start.lock` 同样未被任何进程持有，保留为无副作用历史文件而不擅自删除。因而当前无需终止、迁移或新建任何训练，所有 successor 只会在对应前驱正常退出后抢占**同一卡对**。19:46 重跑 14-run registry / FB eval queue / 9 条 claim handoff 闭集审计继续 `all_checks_pass=true`；19:47 独立 checkpoint 审计继续 **11/11 PASS**，恢复点推进至 real-sim 3659/3349/3289/1919、main 2019/1819/1819/1809/1839/1859、formal skill 2179，最大 age 376.0 秒。19:42 的 20 张受管卡利用率均为 97%–100%、最高 76 °C、无 HW/SW slowdown；real-sim 19:44 W&B 为 3657/3346/3287/1916，四条均 running、finite、fresh，吞吐 3.484/3.447/3.510/1.767 step/s。

19:50 对“会话存在但内部可能卡死”再做 heartbeat 级检查。四条 real-sim completion watcher 的具体日志均在 19:47 刷新，最近八个 5 分钟周期中 epoch 单调推进：real40 3592→3664、real40+sim400 3282→3354、real10+sim400 3222→3295、sim400 1884→1920，且每行均 `live=1`。九条既定 claim handoff 的 tmux pane 均 `dead=0`；逐 pane 日志分别停在正确的 completion receipt/prerequisite 上，其中 236 GPU2,3 grasp seed2 watcher 仍以约 5 秒心跳写入 `waiting_predecessor_process_complete`。同一时刻进程盘点仍为本实验 22 个 `rr_training` CUDA rank + 12 个只读登记的外部共租户，温度门 `thermal_bad=0`、最高 79 °C、最低 utilization 97%。因此本轮是有具体进程与心跳证据的 verified wait；不提前占卡，继续由现有 watcher 自动完成原卡对接力。

20:02 完成下一轮跨状态源复核。四条 real-sim completion watcher 在 19:57 再次写出 `live=1`，实际 pane epoch 为 3685/3374/3315/1931；19:59 的 W&B 固定 15 分钟周期随后刷新为 3688/3377/3318/1932，四条均 `running/pass=true`、finite/fresh，吞吐 3.476/3.460/3.514/1.797 step/s，与 pane/checkpoint 单调推进一致。W&B monitor 本身确认为 PID 1403118 下正常 `sleep 900` 的周期调度，不是卡死。19:57 checkpoint 审计仍为 **11/11 PASS**，main/formal 同样继续推进；受管温度快照 `thermal_bad=0`、最高 76 °C、最低 utilization 96%。230 根盘可用 12,031,868,928 bytes，仍高于 10 GiB 硬门；232 快盘可用 81,602,088,960 bytes，仍处于 80 GiB soft alert 但高于 64 GiB hard gate，继续禁止新增 staging。没有 completion receipt、接力或 eval 启动事件，因而当前不改变任一卡对，只保持既定同卡接力。

20:09 持久温控在 20:07 单点捕获 232 GPU2 `HW thermal slowdown=Active`，当点温度仅 73 °C、利用率 98%；立即对该卡做 5×2 秒只读复采，五轮均恢复为 HW/SW `Not Active`，温度 62–73 °C、利用率 97%–100%、SM clock 2730 MHz。对应 `real40+sim400` 正式训练 PID 645403 仍为 `Rsl` 且命令行精确保持两份 PPU96 LMDB 的 explicit override，没有进程替换或 config 漂移。同期 20:07 持久 checkpoint 继续 **11/11 PASS**，恢复点推进至 real-sim 3699/3389/3329/1939、main 2039/1839/1849/1839/1869/1889、formal skill 2209；四条 completion watcher 实际 pane epoch 已为 3706/3395/3336/1941。外部共租户由 12 降至 10，但本实验 22 个 rank 不变。该事件判定为未持续的单点硬件保护脉冲，不迁移、不降 batch、不改 power/clock，继续用 checkpoint、吞吐与温控联合监督。

20:18 下一轮温控已闭环：20:12 快照 20/20 卡 `thermal_bad=0`，最高 77 °C、最低 utilization 98%，四条 real-sim pane 同时推进到 3716/3405/3347/1947。该时刻人工 checkpoint audit 曾对 `real10+sim400` 报一次 `epoch_close_to_summary=false`：checkpoint epoch 3349 新鲜且 step/size/path 全通过，但 19:59 W&B summary 仍为 3318，差值恰为 -31，而旧固定容差是 -30。代码核对证明 W&B monitor 固定 15 分钟刷新、该 run 约 28.3 s/epoch，正常一个周期即可领先约 31.8 epoch，因此这是监督阈值误报而非训练或恢复点异常。审计门已改为按“状态文件实际年龄 ÷ 该 run 实测 seconds/epoch + 10-epoch 保存周期 + 2-epoch 边界余量”动态计算 checkpoint 可领先量，同时保留最小 30 epoch 容差、30 分钟状态源 freshness、20 分钟 checkpoint freshness 和 W&B 最多领先 checkpoint 50 epoch 的硬门；用于容差计算的 epoch 时间另设不小于 20 秒的保守下界，防止异常吞吐值过度放宽。`py_compile` PASS，并发双实例回归 2/2 PASS、无 incoming 残留；20:17 持久 monitor 自己的下一周期已自动加载新脚本并输出 **11/11 PASS**，meta epoch 为 real-sim 3719/3409/3359/1949、main 2049/1849/1869/1859/1879/1909、formal skill 2219。最终脚本 SHA-256 为 `2ae6a9d7...5b9df2e`，训练进程未动。

20:24 继续观察 232 的间歇硬件 slowdown：20:22 温控在 GPU6 捕获单点 `HW=Active`（74 °C、98% utilization）。5×2 秒复采中仅第 2/5 点为 Active，其余 4/5 均 Not Active；整个窗口温度 66–74 °C、利用率 97%–99%、SM clock 始终 2715 MHz，没有实际降频或持续过热。该卡对应 main RGB-D seed2 PID 2643327 保持 `Rsl`，运行 20:45 h 后命令行仍为 batch512 / 3000×100 / W&B online / scripted `rgbd-skill` 单一 LMDB；lane 心跳在最近 20 分钟从 epoch 1886 单调推进到 1917，20:10 W&B epoch 1898 `audit_pass=true`，20:24 checkpoint epoch 1919 的 size/step/path/freshness 全通过。动态 checkpoint 门也在真实 stale-status 场景下得到验证：W&B 状态源 age 809.2 秒、实测 38.91 s/epoch，计算领先容差 33 epoch，实际 checkpoint 领先 21 epoch，合理通过而未掩盖任何 freshness 门。因训练吞吐、时钟和恢复点均连续，不改变当前卡对或配置；继续记录 232 多卡偶发的 chassis/sensor 级硬件保护脉冲。

20:29 下一轮持久状态继续 **11/11 checkpoint PASS**，meta epoch 为 real-sim 3739/3429/3379/1959、main 2069/1859/1879/1869/1889/1919、formal skill 2229。20:28 温控已无 HW/SW alert，但单点看到 232 GPU0/2 utilization 为 24%/0%；两卡恰为同一 `real40+sim400` DDP run。立即做 5×2 秒复采，两卡五轮全部恢复 97%–100% utilization、HW/SW Not Active，GPU0 SM clock 首点 1813 MHz 后恢复并稳定 2715 MHz，GPU2 始终 2730 MHz；正式 rank PID 645402/645403 均存活且命令行/data override 未变。rolling checkpoint 在 20:26:36 原子更新到 epoch 3429，completion watcher 又在 20:27/20:28 观测实际 epoch 3436 后继续运行，证明该单点是保存/同步附近的短暂空档而非训练停滞。当前不重启、不迁移，仍充分利用原卡对。

20:31 三个训练 campaign 的 W&B 状态再次交叉复核。real-sim 20:29 刷新为 3750/3439/3381/1964，四条均 running/pass，吞吐 3.473/3.453/3.498/1.804 step/s；main 20:25 六条在训 run 均 `audit_pass=true`，epoch 为 colored-GP 2066/1858、GP+skill 1879/1870、skill seed2 1886、RGB-D seed2 1922；formal skill 20:18 epoch 2223 仍 running/pass。外部共租户自 20:09 起稳定为 15 个：230 GPU0–7 各一条 `zhaohengyu` 任务，236 GPU0/2/3 三条，240 GPU4–7 四条；本实验 22 个训练 rank 始终不变。formal 当前 W&B 吞吐降至 1.986 step/s（约 50.35 s/epoch），按该共享窗口保守 ETA 从早先约 05:20 后移至 09-09 07:10 左右，因此同卡 RGB-D seed1 接力也相应后移；其他 main ETA 仍约 08:04–11:58。按用户“不占新卡”的决定，不争抢、不迁移、不干预外部进程，继续按最新共享吞吐滚动估时。20:30 快盘余量为 230 119,786,692,608、232 81,562,353,664、236 250,536,185,856、240 112,280,809,472 bytes；230 根盘可用 12,343,128,064 bytes，均未触硬门，232 仍禁止新增 staging。

20:33–20:54 在不新增显卡、不停止任何远端训练的前提下，根据 230 四条真实 `TRAIN_TIMING` 重排最后一个 main successor：formal skill、colored-GP seed1、colored-GP seed2、skill seed2 最近均值分别为 50.457/48.801/70.088/60.814 s/epoch，对应完成 ETA 约 09-09 07:10/09:03/18:37/15:13。若 RGB seed2 继续排在 GPU4,5 的 skill seed2 后面会比接在 GPU0,7 的 colored-GP seed1 后面晚约 6 小时，因此将其唯一归属改为 **230 GPU0,7：colored-GP seed1→RGB seed2**。旧 `rr_main0907_continue_base_230_after_skill_r218` 仅在 r218 精确停止；230 上 skill seed2 PID `385336/385340`、colored-GP seed1 PID `3969624/3969625` 及全部其余训练 rank 均未变化。新的 GPU4,5 skill-only watcher 已复核 38,252,720,128-byte LMDB / SHA `cd41a5e2...f1e7a`，并于 20:47 adopt 已在训 run、从 epoch 1908 继续监督；GPU0,7 RGB seed2 handoff 每 5 秒稳定写入 `waiting_predecessor_process_complete`，目标 run/checkpoint/reservation 均尚未创建，启动仍受 230 根盘 ≥10 GiB、前驱 completion receipt、精确卡占用与同一 LMDB hash 门约束。20:54 闭集审计为训练/FB 映射 14/14、**18 个**权威 watcher 全部 present/live、10/10 successor claim handoff 唯一，旧 base continuation 明确 absent；快照 `training_eval_mapping_audit_20260908_205427.json` SHA `787d137a...d61200b`。聚合 supervisor 已同步新会话清单并重载自身 pane，完整周期为 **48/48 persistent sessions present、pane_dead=0**；其脚本 SHA `86554223...4bec5`。新 handoff、mapping auditor、退役 base continuation 脚本 SHA 分别为 `02fda82c...3cd9f`、`195cc1c1...340bb`、`f30c80b8...ed914`。

20:57–21:00 重排后的首个完整监督周期正常闭合。四条 real-sim completion watcher 推进到 real40/real40+sim400/real10+sim400/sim400 = 3810/3498/3441/1995，六条 main lane 推进到 colored-GP seed1/seed2 = 2106/1884、GP+skill seed1/seed2 = 1925/1917、skill seed2 = 1918、RGB-D seed2 = 1972，formal W&B 20:48 为 epoch 2259；没有 run 退出或新 run 提前启动。20:57 checkpoint 审计继续 **11/11 PASS**，动态领先门在 W&B 约 13.5 分钟刷新间隔下正确接受 real-sim checkpoint 的 -26 至 -29 epoch lag，其余 size/step/path/freshness 全部通过。20:58 温控 20/20 卡无告警、最高 73 °C；20:55 仍为本实验 22 个训练 rank和 15 个只读登记的外部共租户，unreachable host=0。磁盘为 230 `/` 12,321,656,832 bytes（高于 10 GiB 硬门）、230/232/236/240 快盘 119,775,473,664 / 81,527,599,104 / 250,508,832,768 / 112,250,130,432 bytes；232 继续处于 soft alert、禁止新增 staging。本机 3060 当前无 CUDA compute 进程；joint FB future queue 的 5 个、main FB 的 14 个和 cross-simulator future queue 的 5 个均只是在等待尚未完成的 checkpoint，现有已就绪 cell 已落 `.complete`，因此不人为启动重复 eval 占卡。

21:03–21:08 再次用宿主 tmux pane 与四台训练节点的真实进程而非状态文件做句柄核对：formal W&B 推进到 epoch 2276，四条 real-sim 与六条 main 心跳继续单调推进；持久 watcher pane 均 `dead=0`。核对时发现旧一次性会话 `rr_main0907_230_gpu45_rgbd_skill_seed2_handoff` 仍以 dead pane 留在 tmux 列表；其尾日志明确为 2026-09-07 22:41:11 `event=stable` 后 **exit status 0**，对应训练早已由新 skill-only watcher监管，故只移除了这个精确死会话，没有终止任何 PID 或 reservation。替代 watcher `rr_main0908_lane_230_gpu45_skill_only_r218` 随即复核为 `dead=0` / PID 4170013；21:07 重跑训练/eval 映射仍为 **14/14 registry、18/18 required watcher、10/10 unique handoff PASS**，快照 `training_eval_mapping_audit_20260908_210752.json` SHA `0215a146...026751`。跨模拟器闭集同轮仍为 12 verified / 5 waiting、`all_checks_pass=true`，无已完成 checkpoint 漏评。

21:09–21:11 单独复核数据发布与退役链。ModelScope pipeline 连续周期明确为 joint/main base upload、sidecar、release upload、独立 remote verification、NAS cleanup、PPU96 cleanup 均 `complete`；joint 远端闭集为 18 个预期文件 + 仅允许的平台 `.gitattributes`，三份 base LMDB loader smoke 分别为 FurnitureBench 600 / 251,980、ManiSkill 1,050 / 125,856、AutoMate 4,950 / 27,654，均为 scripted 且首末帧可解码；main release 为 300 / 125,307，远端验证同样 `all_checks_pass=true`。当前训练/恢复所需临时副本仍精确为 **21 个 `data.mdb` / 766,361,874,432 bytes**：230 三份 107,739,746,304 bytes，232 快盘三份 109,748,514,816 bytes，232 HDD 重建 staging 十二份 439,081,508,864 bytes，240 三份 109,792,104,448 bytes；NAS resume staging 为 0，全部根可达。4090 cleanup 每五分钟只报告两个受保护 owner：230 `formal_rgbd_skill_successor_pending` 与 232 `rgbd_grasp_part_colored planned_resume_protected`，没有无主副本或不明 reader。pipeline/4090 cleanup/retirement audit/inventory 四个 tmux 句柄已直接核对为 `dead=0`（PID 3579439/1419261/2557781/2657965）；因此现在不删除仍需 resume 的 LMDB，后续由 completion+reader gate 自动逐份清退并最终验收到 0。

21:11–21:15 聚合 GPU 快照单点看到 232 GPU1/3 同时 0% utilization；两卡对应同一 `real10+sim400` DDP run，且其 completion heartbeat 随后已从 epoch 3462 推进到 3472。立即做 5×2 秒只读复采：GPU1 为 96/97/97/98/97%，GPU3 为 99/97/97/99/98%，温度 66–70 °C、SM clock 始终 2745/2760 MHz；仅 GPU1 第 5 点出现一次 HW Active，但没有降频或吞吐中断。正式 rank PID `625041/625042` 仍分别为 `Ssl/Rsl`、运行 1 天 5 小时，命令行精确保持两个 PPU96 LMDB 的 explicit override、real cap=10、batch256、5000×100、full-frame `image_spatial_transform=none` 与 W&B online；远端训练 tmux `dead=0`。21:13 持久温控又在同机 GPU2 单点捕获 70 °C HW Active；对其与同 run 的 GPU0 再做 5×2 秒复采，十个样本全部 HW/SW Not Active、utilization 98%–99%、SM clock 2715/2730 MHz，正式 `real40+sim400` rank PID `645402/645403` 与 tmux 均存活。21:14 W&B 新周期进一步确认四条 real-sim 均 `running/all_checks_pass=true`，epoch 3844/3532/3476/2011；六条 main 的 21:11 周期也全部 `all_checks_pass=true`。故两次事件都判定为未持续的传感器/硬件保护脉冲，不重启、不改 config，也不把 `randomness=[low,med]` 误解为额外路径发现；实际输入闭集仍只有各组显式指定的 PPU96 LMDB。

21:17–21:18 异常闭环后的下一次恢复点周期已按时落盘并继续 **11/11 PASS**。real-sim meta epoch/global-step 为 real40 3849/385000、real40+sim400 3539/354000、real10+sim400 3479/348000、sim400 2009/201000；main 为 colored-GP seed1/seed2 2129/213000、1899/190000，GP+skill seed1/seed2 1949/195000、1939/194000，skill seed2 1929/193000，RGB-D seed2 1999/200000；formal skill 为 2289/229000。最大 checkpoint age 684.6 秒，全部 size、step、路径、动态 W&B epoch 容差和 ≤20 分钟 freshness 门通过。同期受管温控 20/20 行无 alert、最高 80 °C，训练进程盘点仍为 22 rank、unreachable=0；因此前述瞬时事件没有造成恢复点断档或隐性训练停滞。

21:22–21:28 继续核对“等待接力是否暗中占卡”。21:23 持久温控在 232 GPU1 捕获一次 71 °C SW Active；GPU1/3 的 5×2 秒复采 utilization 为 97%–99%、温度 69–75 °C、SM clock 均保持 2745 MHz，SW slowdown 0/10，仅 GPU3 第 2 点出现一次 HW Active；`real10+sim400` rank `625041/625042` 与 tmux 均存活，completion heartbeat 已推进到 epoch 3493。随后逐机解析 230/232/236/240 的 **28 份**既有 GPU reservation JSON：28/28 均为 `state=released`，所记录 PID 28/28 均不存在；10 条 future successor claim 在前驱退出前也均未提前创建。21:22 进程门同时为本实验 22 training rank、`same_user_other_processes=0`、unreachable=0，证明没有 reservation helper 偷占显存。该状态符合“只在前驱 process-complete 后预占、receipt 后立即 adopt”的合同，不清除审计 JSON，也不提前启动后继。

21:27–21:30 下一恢复点周期继续 **11/11 PASS**，meta epoch 已推进到 real-sim 3869/3559/3499/2019、main 2139/1909/1969/1959/1939/2019、formal skill 2299，最大 age 668.5 秒。21:28 温控在 232 GPU7 单点捕获 70 °C HW Active；其与 GPU6 的 5×2 秒复采共十个样本均 HW/SW Not Active、utilization 98%–100%、SM clock 2715/2730 MHz、温度 68–78 °C，main RGB-D seed2 rank `2643327/2643350` 和远端 tmux 均存活。该 run 的 checkpoint 同周期已到 epoch 2019 / step 202000，因此继续判定为未持续脉冲，不迁移、不重启、不改 batch/config。

21:33–21:35 将此前依赖人工执行的温控二次确认固化到本地持久 supervisor。`monitor_managed_gpu_thermal_r218.sh` 现在只在 230/232/236 的受管卡出现单点 alert 时，自动对相应 GPU 做 5×2 秒只读复采，并记录 temperature/utilization/SM clock/HW/SW flag 的逐样本 TSV及 `cleared/intermittent/persistent/invalid` 分类；不调 power/clock，不杀进程，也不更改训练配置。`bash -n` PASS，脚本 SHA `fbd41b09...cc9d97`；只精确重载温控 pane（旧 monitor PID 2499449→新 PID 84736），全部训练 PID 未动。首次真实分支回归恰好捕获 232 GPU0/1：两卡均为 5/5 valid、各仅 1/5 slowdown，分类均 `intermittent`；GPU0 复采中一次 utilization=0、GPU1 一次 utilization=0，与 checkpoint/DDP 同步瞬时空档一致，最低 SM clock 仍为 2715/2655 MHz，其余样本 95%–99%。原始证据分别写入 `managed_gpu_thermal/resample_latest.tsv` 与追加式 `resample_history.tsv`，pane 复核 `dead=0`；后续夜间告警不再留下无人确认的单点状态。

21:37–21:41 新监控重载后的完整后续周期继续稳定。21:37 checkpoint 为 **11/11 PASS**、最大 age 659.3 秒；21:39 温控下一周期 20/20 行 `alerts=0`、最高 81 °C，证明自动复采分支结束后主循环已正常回到 5 分钟调度。21:35 232 可用空间一度降至 80,934,633,472 bytes，同时 checkpoint tmp 恰为 617,701,376 bytes；21:40 下一采样 tmp 已回落到 245,760 bytes、可用空间恢复至 81,535,856,640 bytes，闭合为正常原子 checkpoint 保存波动而非泄漏。同期 230 正轮到 617,603,072-byte checkpoint tmp，但快盘仍有 119,137,738,752 bytes、远高于 80 GiB 门；不删除文件、不暂停训练，继续由轮转 tmp 与可用空间联合门监督。

21:44–21:48 自动温控复采再次覆盖真实告警分支：232 GPU1/2/7 的单点分别出现 SW/HW/HW slowdown；GPU2、GPU7 后续 5/5 样本全部清除，GPU1 仅首个复采样本仍为 SW Active，随后 4/5 清除且 utilization 96%–99%、SM clock 恢复到 2745 MHz，分类仍为非持续脉冲。21:47 checkpoint 随后继续 **11/11 PASS**，meta epoch 为 real-sim 3909/3599/3539/2039、main 2159/1929/1999/1989/1959/2049、formal skill 2329；最大 age 645.5 秒，size/step/path/freshness 全部通过。21:43 共租户审计仍为本实验 22 个训练 rank、`same_user_other_processes=0`、unreachable=0，训练 PID 和 config 未变化；21:45 磁盘为 230/232/236/240 快盘 119,752,962,048 / 81,530,335,232 / 250,571,833,344 / 112,217,530,368 bytes，230 根盘 12,267,147,264 bytes，均高于硬门。故继续不迁移、不新增卡、不改 batch/power/clock，所有后继仍只等待原卡对前驱完成后接力。

21:50–22:00 下一组温控分支与训练状态再次闭环。232 GPU2/6/7 单点出现 HW Active 时温度仅 73–78 °C、利用率 98%–99%；三卡各自随后 5×2 秒复采均为 **0/5 slowdown**，最低利用率 97%–99%、SM clock 2715 MHz，21:55 的完整 20-card 周期进一步恢复为 0 alert / 最高 80 °C。21:57 checkpoint 审计继续 **11/11 PASS**，meta epoch 为 real-sim 3929/3619/3559/2049、main 2179/1929/2009/1999/1969/2059、formal skill 2339；22:00 real-sim W&B 已推进到 3938/3625/3569/2056，四条均 `running/pass=true`、吞吐 3.453/3.456/3.438/1.707 step/s，21:58 main W&B 六条 active run 也全部 `audit_pass=true`。接力 handoff 仍以 5 秒心跳等待前驱且未提前创建 reservation；本轮继续维持 11 条双卡训练满负载，不申请新卡。

22:06–22:18 对 232 GPU1 连续出现的 SW thermal flag 做了升级只读诊断。22:06 自动 5×2 秒复采为 5/5 SW Active、68–71 °C、97%–99% utilization、SM clock 2070–2430 MHz；22:09 直接在节点对同一 DDP 卡对 GPU1/3 做 10×2 秒对照时，GPU1 后 6/10 样本仍为 SW Active、2100–2670 MHz，而 GPU3 基本保持 2745 MHz。GPU1 风扇已为 100%，power limit 450 W，核心温度仅 68–74 °C，公开传感器不提供 memory temperature；因此可能是未暴露热点/显存温度触发的软件保护，但没有证据支持安全地远程改变散热或功耗参数。22:11 自动复采已回落为 2/5 alert、最低 utilization 98%；22:16 下一整轮 GPU1 已无 alert，新增 GPU0 的 SW flag 复采仅 2/5、GPU7 的 HW flag 复采 0/5，仍没有形成单卡持续恶化。对应 `real10+sim400` tmux `pane_dead=0`、rank PID 625041/625042 未变，heartbeat 21:32–22:12 从 epoch 3514 单调推进到 3596，最近九个 epoch 起始间隔约 29.3–31.1 秒，相对该 run 正常约 29.1 秒仅慢约 2%–3%。22:17 checkpoint 同时继续 **11/11 PASS**，该 run meta epoch 3599，其他十条也全部通过。当前将其登记为“间歇降频、轻微吞吐影响、训练连续”，不重启、不改 power/config；只有持续多周期且 epoch/checkpoint 吞吐明显恶化时再升级。

### 训练资源实时登记（2026-09-09 08:33 CST）

09:42 按“只使用当前卡”完成本轮接力与恢复验收。最高优先级 `real40+sim400` 于 09:24 正常结束：W&B [`da398016`](https://wandb.ai/huyue233-zhejiang-university/real-sim-one-leg-rgbd-colored-gp-fullframe-cotrain/runs/da398016) 为 `finished`，epoch 4999 / step 500000，checkpoint 617,447,958 bytes、SHA-256 `bf3d45de...02210d`，completion receipt 全门 PASS。resolved config 中的 `randomness=[low,med]` 只是两个**显式路径**的元数据维度：实际闭集仍恰好为 ppu96 下载的 real low `real40-timeline10hz-rgbd-skill-point-colored-zstd.lmdb` 和 sim med `rgbd-skill-point-colored-zstd.lmdb`，`path_resolution=explicit-override-only`，没有扫描或混入其他 med 数据。完成后 232 GPU0/2 原卡交还 main `rgbd_skill` seed1 恢复链。

09:14–09:24 主实验补充又有三条训练完成：colored-GP seed1 W&B `0e18f2ea`、checkpoint 617,447,510 bytes / SHA `8cf877db...938d3`；GP+skill seed1 W&B `1fd91f1f`、checkpoint 618,554,002 bytes / SHA `3ae65535...3500`；GP+skill seed2 W&B `b41dd594`、同尺寸 checkpoint / SHA `3cc35066...b00e`。三份 receipt 均为 `online_verified_finished`、epoch 2999 / step 300000、完整 config PASS，连同此前 RGB-D seed2，当前主实验补充为 **4/14 training complete**。colored-GP seed1 已由 r218 GPU0 自动开始 FB eval：one_leg `0/36` 且 summary gate PASS，round_table 正在执行；checkpoint 级队列仍为 **1 complete / 13 pending，第二项 active**。

09:25 首次 main skill resume 被启动门正确拦截：runner 的预检先修复了 checkpoint `config` 为普通 dict 而非 OmegaConf 的兼容问题；随后训练程序因同一 W&B run 的无时间戳旧目录优先级，实际从 epoch 1899 启动到 1900，而不是批准的 epoch 2079→2080。gate 在首轮后仅终止该精确 torchrun，保留失败目录 `resume_after_realsim_20260909_v1`，未写正式 started marker。09:39 改用隔离的 `resume_epoch2080_v2` 本地 fallback，源 checkpoint SHA `caabe52f...406b9` 与 sidecar epoch 2079 / step 208000 一致且不覆盖原文件；09:41 v2 在同一 232 GPU0/2、同一 W&B `e9e4716b` 明确打印首轮 epoch 2080，两 rank live，正式恢复通过。相关改动仅在 `logs/` 编排脚本，未修改远程 RR 仓库或核心训练代码。

资源仍不扩张：236 GPU0 的外部 PID `1327934` 阻塞 grasp-part seed1 原卡对，GPU3 的外部 PID `2562969` 阻塞 seed2 原卡对；230 GPU0 的外部 PID `2000520` 阻塞 RGB seed2 原卡对。三个既有 watcher 均只等原卡完整释放，不持有半对 reservation、不终止他人进程、不迁往新卡。paired GP 09:38 为 epoch 2984，完成后按既有 GPU4/5 队列恢复 paired GP+skill，再接 main RGB seed1。09:42 训练→eval 闭集映射审计再次 `all_checks_pass=true`，14 条 registry/queue、终态 receipt 和全部后继 owner 均一致。

08:55 main `rgbd` seed `2026090702` 的 FurnitureBench eval 已完成：one_leg、round_table、lamp 均 `0/36`，合计 `0/108`；三份 summary contract、scripted/low/seed0、零执行错误与 completion marker 全部 PASS。主实验补充 eval 队列现为 **1 complete / 13 pending**，r218 GPU0 已释放等待下一 completion receipt。08:48 W&B 最新周期中，colored-GP seed1 epoch 2967 / ETA 09:14、GP+skill seed2 epoch 2960 / ETA 09:15、GP+skill seed1 epoch 2948 / ETA 09:23，三条既有 same-card handoff 均 live；real40+sim400 08:47 为 epoch 4934，预计约 09:20 进入 main skill seed1 恢复链。不新增或迁移 GPU。

08:26 修复了训练/评估闭集审计对终态 lane 的生命周期误判：`rr_main0907_lane_232_gpu67_rgbd_seed2_r218` 已在 RGB-D seed2 正常完成并成功接力后退出，不能继续被要求保持 live；但也不能简单删除保护。审计器现仅在其权威 `rgbd.completion.json` 存在且 `all_checks_pass=true` 时接受该 session absent，同时仍独立要求 colored grasp-part seed2 的 successor supervisor 存活。重跑得到 **25/25 checks PASS**、14/14 registry、14/14 eval queue、10/10 claim handoff，missing/dead 均为空；快照 `training_eval_mapping_audit_20260909_082648.json`，SHA-256 `d730c190eaf5e0d3351d7876014bb86741b1f7c0a2bb76e7fc65d18b2abeb23b`。08:28 活动 checkpoint 闭集继续 **10/10 PASS**；08:27 实扫仍为本实验 20 个训练 rank、同用户额外进程 0、外部共卡进程 16，未新增或迁移显卡。

08:22 colored grasp-part seed2 已完成 W&B 与 rolling-checkpoint 双门接入：W&B `e6d1d9d1` 为 `running`、config/history/freshness PASS，早期估计 49.65 s/epoch、ETA 约 2026-09-11 01:31；首个 NAS checkpoint 为 epoch 9 / step 1000、617,447,318 bytes、08:18 活动 checkpoint 闭集由交接期的 9 条恢复为 **10/10 PASS**。远程训练已推进至 epoch 17；08:21 单点利用率 44%/41% 后立即做 5×2 秒复采，GPU6/7 十个样本均为 97%–100%，SM clock 恢复 2715/2730 MHz，确认为 checkpoint/同步瞬时空档，不重启、不迁移、不改 config。

08:11 首个重排的 same-card 接力已闭合。main `rgbd` seed `2026090702` 于 07:59:31 以 exit 0 退出，W&B `3e9016db` 为 `finished`，completion receipt 的 epoch 2999 / step 300000、batch512/3000×100/low/scripted config、checkpoint 617,447,382 bytes / SHA-256 `ad99264815823295cb76c0c137f46a8d88ed13c9a2b8e8b82a8be787e9198712` 均 PASS，总 wall time `32:21:50`。07:59:41/45 watcher 已用 exact claim 占住原 GPU6/7；08:04:35 验证 receipt 后启动 main `rgbd_grasp_part_colored` seed `2026090702`，08:07:34 创建远程 tmux `rr_main0906_seed2026090702_b512_rgbd_grasp_part_colored_gpu67`，claim 在发现同用户正式 rank 后自动释放。新 run W&B [`e6d1d9d1`](https://wandb.ai/huyue233-zhejiang-university/multi-task-rgbd-skill-low-0610/runs/e6d1d9d1) 已 online，08:11 连续推进至 epoch 3，loss 有限、吞吐约 2.24 optimizer step/s，GPU6/7 利用率 100%/98%。resolved command 仅读取已校验的 38,270,791,680-byte `rgbd-grasp-part-colored/furniturebench.lmdb`，保持 batch512、3000×100、low、W&B online 和 scripted provenance；未新增、迁移或超售 GPU。

07:43 对 232 GPU6/7 的 same-card 接力又做了一次启动前标记合同核对。前驱 main `rgbd` seed `2026090702` 是首次训练，其 runner 只会在正常退出后写入 `.training-process-complete`；新 colored grasp-part seed2 watcher 的实现却误写为等待 `.resume-process-complete`，若不修正会在约 07:59 留下 GPU6/7 空窗。已只修正这一个 marker 名称，`bash -n` PASS，新脚本 SHA-256 `22b6fbbaf4d1902ad2fa82e6d4b6d954a69427ddd1afb3a66733faa7a4720067`；然后精确重载本地 tmux `rr_main0908_lane_232_gpu67_grasp_colored_seed2_after_paired_r218`。新 pane PID `1467434`、`dead=0`，每 5 秒持续写 `waiting_predecessor_process_complete`；232 上 RGB-D 两个训练 rank PID `2643327/2643350`、显存与 GPU6/7 均保持原状，未停止、重启或迁移任何训练，未新占显卡。

| 类别 | condition / run | 节点 / GPU | W&B | 当前状态 | 速度 / ETA | checkpoint / 后续交接 |
|---|---|---|---|---|---|---|
| real-sim 最高优先级 | `real40`，seed `2026090712` | 232 / 4,5 | [`0d7d4a01`](https://wandb.ai/huyue233-zhejiang-university/real-sim-one-leg-rgbd-colored-gp-fullframe-cotrain/runs/0d7d4a01) | **已完成**：06:34 正常退出；06:39 最终审计 PASS，W&B `finished`、epoch 4999 / step 500000、checkpoint 617,447,574 bytes / SHA `157505aa...1a9ef3`；数据闭集仅 real40 low LMDB | 总训练时间 `40:33:06` | completion watcher 在 post-exit 阶段发现 checkpoint config 为原生 dict、旧属性访问不兼容；GPU4/5 reservation 未丢失。修复并离线回归后 receipt 闭合，paired GP 已在同卡恢复 |
| real-sim 最高优先级 | `sim400`，seed `2026090714` | 240 / 6,7 | [`d4f94372`](https://wandb.ai/huyue233-zhejiang-university/real-sim-one-leg-rgbd-colored-gp-fullframe-cotrain/runs/d4f94372) | 09-10 00:58 直接 heartbeat epoch3829/5000、`running`；00:51 W&B epoch3820、step382100、有限指标、batch/world-size 与 checkpoint 均 PASS。我方 rank PID841866/841867 于 09-07 15:18 先占 GPU6/7；`hjz` 后加 GPU6 eval PID3003343（09-09 22:55）与 GPU7 train PID2868101（09-09 21:29），分别占约 6.71/7.29 GiB | 最近 5 epoch 约 56.47 s/epoch；短窗动态 ETA 2026-09-10 19:20，仍以共租可能变化的约 20:35 作为保守估计 | GPU6/7 约余 4.54/3.97 GiB、100% utilization、约 66–69°C，训练与内核可读日志无 OOM/Xid/NCCL/NaN/Traceback；00:58 rolling checkpoint meta epoch3829 / step383000 与活动恢复点闭集均 PASS。不再叠加进程；完成后 paired `rgbd_grasp_part` 仅在两卡连续 12 次无 compute PID 且 used<1024 MiB 时启动 |
| real-sim 最高优先级 | `real10+sim400`，seed `2026090713` | 232 / 1,3 | [`7ff53596`](https://wandb.ai/huyue233-zhejiang-university/real-sim-one-leg-rgbd-colored-gp-fullframe-cotrain/runs/7ff53596) | **完成**：10:04:32 completion audit PASS；W&B `finished`、epoch 4999 / step 500000、严格 checkpoint load 与两 LMDB explicit-override 数据闭集均通过 | 总训练时间 42:27:47（W&B runtime 152,866.9 s） | checkpoint 617,448,086 bytes / SHA `2d613b8b...d27dd7d`；原 GPU1/3 当前用于 opportunistic main colored grasp，paired placement ready 后自动按 checkpoint 边界切回高优先级 paired resume |
| [x] real-sim 最高优先级 | `real40+sim400`，seed `2026090711` | 232 / 0,2 | [`da398016`](https://wandb.ai/huyue233-zhejiang-university/real-sim-one-leg-rgbd-colored-gp-fullframe-cotrain/runs/da398016) | 09:24 completion audit PASS；W&B `finished`、epoch4999 / step500000、严格 checkpoint load 与两份 PPU96 显式 LMDB 数据闭集均通过 | W&B runtime `41:36:19` | checkpoint 617,447,958 bytes / SHA `bf3d45de...02210d`；同卡已从 epoch2080 恢复 main `rgbd_skill` seed1，当前继续运行 |
| [x] 主实验补充 | `rgbd_colored_gp`，seed `2026090701` | 230 / 0,7 | [`0e18f2ea`](https://wandb.ai/huyue233-zhejiang-university/multi-task-rgbd-skill-low-0610/runs/0e18f2ea) | **完成**：09:13:55 exit 0；09:14 completion audit PASS，W&B finished、epoch2999 / step300000、batch512/low/scripted config 全通过 | 总训练时间 `40:59:43` | final checkpoint 617,447,510 bytes / SHA `8cf877db...2938d3`；原 GPU0/7 已有外部进程，RGB seed2 唯一 lane 改为等待 230 GPU4/5 全空闲，不覆盖共租户 |
| [x] 主实验补充 | `rgbd_colored_gp`，seed `2026090702` | 230 / 3,6 | [`1d37786c`](https://wandb.ai/huyue233-zhejiang-university/multi-task-rgbd-skill-low-0610/runs/1d37786c) | **完成**：13:21 训练 exit 0；13:23 completion audit 全门 PASS，W&B `finished`、epoch2999 / step300000、batch512/low/scripted 与完整主实验 config 均正确 | 总训练时间 `42:15:26` | final checkpoint 617,447,510 bytes / SHA `f78a9b9c...42ebaa`；GPU3/6 上后加入的外部 PID 仍在，不在该卡对强行接新任务，既有 RGB seed2 lane 继续等待 GPU4/5 安全空闲 |
| joint formal | `rgbd_skill`，seed `2482321385` | 230 / 1,2 | [`2f895713`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/2f895713) | **已完成**：2026-09-09 06:00:52 正常退出；06:03 completion audit PASS，W&B `finished`，epoch 2999 / step 300000，最终 checkpoint 可严格加载，618,554,322 bytes / SHA `9e784bb0...b011a1`；固定 50%/35%/15% 采样不变 | 总训练时间 `34:41:05` | 同卡 `rgbd` seed1 的前驱 receipt 已验证；根盘经安全迁移后已恢复到 8 GiB 启动硬门以上，当前仅因 GPU1/2 的外部进程保持无 claim 等待，不占新卡 |
| [x] 主实验补充 | `rgbd_gp_skill`，seed `2026090701` | 236 / 0,1 | [`1fd91f1f`](https://wandb.ai/huyue233-zhejiang-university/multi-task-rgbd-skill-low-0610/runs/1fd91f1f) | 09:24 completion audit PASS；W&B `finished`、epoch2999 / step300000、完整主实验 config 与 scripted provenance 均通过 | W&B runtime `34:29:41` | final checkpoint 618,554,002 bytes / SHA `3ae65535...41223500`；后继 grasp-part seed1 因 GPU0/1 上外部任务保持无占卡等待 |
| [x] 主实验补充 | `rgbd_gp_skill`，seed `2026090702` | 236 / 2,3 | [`b41dd594`](https://wandb.ai/huyue233-zhejiang-university/multi-task-rgbd-skill-low-0610/runs/b41dd594) | 09:14 completion audit PASS；W&B `finished`、epoch2999 / step300000、完整主实验 config 与 scripted provenance 均通过 | W&B runtime `34:20:01` | final checkpoint 618,554,002 bytes / SHA `3cc35066...9db00e`；后继 grasp-part seed2 因 GPU2/3 上外部任务保持无占卡等待 |
| 主实验补充接力 | `rgbd`，seed `2026090701` | 230 / 1,2 | 待启动 | formal receipt 已验证；23:44 根盘 available 约 10.37 GB，低于 10 GiB**提前告警线**，但仍高于 lane 的 8 GiB**启动硬门**约 1.78 GB。GPU1 为 `xuyangjinhui` PID1718583（约 19.7 GiB），GPU2 为 `ch` PID2508734（约 20.7 GiB）；lane 保持 `stable_samples=0`，未建 claim/run | 两卡外部进程释放并通过连续空闲采样后立即启动；按 seed2 速度完整训练约 32.4 h | 本地 38,252,720,128-byte `rgbd-skill` LMDB 与 SHA `cd41a5e2...f1e7a` 已复核；若根盘届时低于 8 GiB 则继续等待。启动前仍执行快盘、hash/validator、exact reservation 与 GPU 空闲门，不干扰外部进程，也不申请新卡 |
| [x] 主实验补充 | `rgbd`，seed `2026090702` | 232 / 6,7 | [`3e9016db`](https://wandb.ai/huyue233-zhejiang-university/multi-task-rgbd-skill-low-0610/runs/3e9016db) | 07:59:31 exit 0；08:03 completion audit PASS；W&B `finished`、epoch2999 / step300000、batch512/3000×100/low/scripted config 全通过 | 总 wall time `32:21:50` | final checkpoint 617,447,382 bytes / SHA `ad992648...9198712`；同卡随后接力 main colored-grasp seed2 |
| joint paired | `rgbd_colored_gp` | 240 / 4,5 | [`59a44ab7`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/59a44ab7) | **完成**：11:18:56 退出码 0；11:20 completion audit PASS；W&B `finished`、epoch 2999 / step 300000、曲线与固定 sampler config 全部通过 | 总训练时长 `41:05:17`（W&B runtime 147,916.6 s）；共享负载使后段约 76 s/epoch | NAS final checkpoint 617,447,894 bytes、SHA `a481160a...b0aff9b`，独立复算一致；11:18 reader gate 清退 107,760,488,448-byte 热副本，11:21 空间门通过并启动 232→240 paired grasp LMDB 直传；外部计算进程仍在时 GPU4/5 不视为空卡 |
| joint paired | `rgb` | 230 / 4,5 | [`caf0a3f1`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/caf0a3f1) | **完成**：20:43 训练退出码 0；20:47 completion audit PASS；W&B `finished`，epoch 2999 / step 300000 | 总训练时长 31 h 50 min 13 s（W&B runtime 114,612.8 s） | NAS final checkpoint SHA `28dc38431b9b9570353cf7bea761e06c8a44a50c85a5c6be70e7e2590858c781`；completion receipt 已落盘 |
| [x] 主实验补充 | `rgbd_skill`，seed `2026090702` | 230 / 4,5 | [`beeb5748`](https://wandb.ai/huyue233-zhejiang-university/multi-task-rgbd-skill-low-0610/runs/beeb5748) | **完成**：10:43:53 exit 0；10:50 completion audit PASS；W&B `finished`、epoch2999 / step300000、batch512/low/scripted/完整 config 均通过 | W&B 总 runtime `36:04:51`（129,891.5 s） | final checkpoint 618,553,938 bytes / SHA `ce387e1e...48ebf`；RGB seed2 lane 已在同一 GPU4/5 上 live，但当前两卡均有 `ch` 的外部 hold 进程，按安全门等待，不覆盖别人进程 |
| 主实验补充接力 | `rgb`，seed `2026090702` | 230 / 4,5 | 待启动 | 10:30 已从被外部 GPU0 阻塞的旧 0/7 handoff 移至当前 GPU4/5；旧 watcher 精确停止且 run 尚不存在，新 lane 已接管前驱 | skill seed2 完成并通过 receipt 后立即同卡接力 | 复用 230 已验证的 38,252,720,128-byte `rgbd-skill` LMDB，SHA `cd41a5e2...f1e7a`；保持 batch512/3000×100/low/scripted/W&B online，与原主实验 config 一致 |
| [x] 主实验补充 | `rgbd_skill`，seed `2026090701` | 原/恢复均为 232 / 0,2 | [`e9e4716b`](https://wandb.ai/huyue233-zhejiang-university/multi-task-rgbd-skill-low-0610/runs/e9e4716b) | **完成**：19:38 exit 0；19:43 completion audit PASS，W&B `finished`、epoch2999 / step300000、batch512/low/scripted 与主实验语义哈希全部通过 | W&B 总 active runtime `33:12:40`（本次 resume wall `9:59:05`） | final checkpoint 618,553,362 bytes / SHA `131e754f...92443d`；19:43 本机 GPU0 已自动启动 FB low eval，GPU0/2 上的 `dxz` AI2THOR 保持不动，不串行新训练 |
| 计划暂停，可恢复 | paired `rgbd_gp` | 恢复 232 / 4,5 | [`9340de3f`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/9340de3f) | **完成**：09:48 completion audit PASS；W&B `finished`，epoch 2999 / step 300000，固定 50%/35%/15% sampler 与完整 config PASS | 总训练时间 32:25:12（W&B runtime 116,711.8 s） | final checkpoint 617,447,254 bytes / SHA `c3c64a39...eeefd`；同一 GPU4/5 已无缝接力 paired GP+skill |
| [x] joint paired | `rgbd_gp_skill` | 232 / 4,5 | [`0c2ba7a5`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/0c2ba7a5) | **完成**：12:11:34 exit 0，12:21 completion audit PASS；W&B `finished`、epoch2999 / step300000、batch512、固定 FB/AutoMate/ManiSkill=`0.50/0.35/0.15` sampler 与完整 config 均通过 | 两段有效运行约 `32 h 10 min`；含高优先级任务暂停的日历墙钟约 `76 h 29 min` | final checkpoint 618,553,810 bytes / SHA `60b12c0f...53fa8`；终态 receipt SHA `c621beb6...f315f6b`。同卡先以 exact claim 占住，再无空窗启动 main RGB seed1；reader=0 后清退 109,749,018,624-byte joint 临时副本 |
| 主实验补充 | `rgb`，seed `2026090701` | 232 / 4,5 | [`f80e90e2`](https://wandb.ai/huyue233-zhejiang-university/multi-task-rgbd-skill-low-0610/runs/f80e90e2) | 12:24:18 同卡启动；09-10 00:53 W&B epoch1194，config/history、loss 与恢复点均 PASS | W&B 37.63 s/epoch；ETA 2026-09-10 19:46 | 复用已验证的 38,252,720,128-byte `rgbd-skill` LMDB；batch512、3000×100、low、scripted、W&B online，与主实验 config 一致；GPU4/5 各余不足约 1 GiB，有后来加入的 AI2THOR 共租，未新增任务 |
| 主实验补充接力 | `rgbd_grasp_part`，seed `2026090701` | 236 / 0,1 | 待启动 | 前驱 GP+skill seed1 已完成且 receipt PASS；236 本地 38,270,693,376-byte grasp LMDB 的 SHA `13758e1f...735ba7b2` 与 validator PASS。09-10 00:47 GPU0 新出现 `zhaohengyu` PID176448（约 1.15 GiB），GPU1 仍有 `xuyangjinhui` PID2760064（约 19.7 GiB），因此完整卡对持续 `stable_samples=0` | 两卡外部进程均释放并通过连续空闲门后启动；完整训练约 32.5 h | 未建目标 run 或 reservation，不占半对卡、不覆盖外部任务；仍由 `rr_main0908_lane_236_gpu01_grasp_part_seed1_after_gp_skill_r218` 唯一管理。seed2 完成时会重新比较原 GPU0/1 与已释放 GPU2/3，只有在排除重复 run/claim 后才决定是否同卡接续 |
| 主实验补充 | `rgbd_grasp_part`，seed `2026090702` | 236 / 2,3 | [`16006007`](https://wandb.ai/huyue233-zhejiang-university/multi-task-rgbd-skill-low-0610/runs/16006007) | 原等待 lane 在外部进程退出后才通过完整双卡空闲门；19:58:39/45 建立 exact reservation，20:01:51 启动。09-10 00:53 W&B epoch451，config/history/provenance 与恢复点全部 PASS | 38.70 s/epoch；动态 ETA 2026-09-11 04:17 | 只读取已验证的 38,270,693,376-byte grasp LMDB，SHA `13758e1f...735ba7b2`；batch512、3000×100、low、scripted、W&B online。GPU2/3 各余约 7.27 GiB、98%–99%，仍只有本任务两条 rank，未覆盖他人任务 |
| 计划暂停，可恢复 | paired `rgbd_grasp_part` | 恢复 240 / 6,7 | [`b00fdcaf`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/b00fdcaf) | resume supervisor `pane_dead=0`；ModelScope 重建与本地 SSD placement 已完成，现只等 sim400 completion 与 GPU6/7 外部 PID 清空 | sim400 按当前共租速度约 2026-09-10 20:32 结束；本项余约 1310 epoch，恢复后约 14.2 h，实际启动/完成时间还取决于 `hjz` 释放 GPU6/7 的时刻 | 固定 epoch 1689 / step 169000 / SHA `a1c19926...33c73c`；启动门要求两卡连续空闲，不会与外部任务叠加；终态后只清退其三份临时 joint LMDB并释放该卡对 |
| [x] joint paired | `rgbd_grasp_part_colored` | 232 / 1,3 | [`33ddbde3`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/33ddbde3) | 20:40:03 exit 0；20:45:43 completion audit PASS，W&B `finished`、epoch2999 / step300000、固定 50%/35%/15% sampler 与完整 config 均通过 | W&B 总 active runtime `34:07:01` | final checkpoint 617,447,382 bytes / SHA `0dd6fc2f...e55b44`；20:46:09 精确清退对应三份 joint LMDB，payload 闭集降至 3 个 `data.mdb` / 109,792,104,448 bytes。GPU1/3 仍有 `dxz` 外部进程，main seed1 恢复 lane 保持 `stable_samples=0` |
| 已计划暂停，待恢复 | `rgbd_grasp_part_colored`，seed `2026090701` | 232 / 1,3 | [`9bcdb552`](https://wandb.ai/huyue233-zhejiang-university/multi-task-rgbd-skill-low-0610/runs/9bcdb552) | 10:14 先行启动；12:49:33 捕获 placement 后首个 10-epoch checkpoint，12:49:41 精确暂停。paired 已完成且 receipt PASS，但 GPU1/3 当前各有约 9.8–10.0 GiB 的 `dxz` AI2THOR 进程，恢复 supervisor 因完整空闲门保持等待 | 暂停前约 38.8 s/epoch；已完成至 epoch239 / step24000 | pause checkpoint 617,447,510 bytes / SHA `c264039c...47f2be`；仅在两卡连续 12 次无 compute PID 后沿用 W&B `9bcdb552` 从 epoch240 恢复，不重复建 run、不覆盖外部任务 |
| 主实验补充 | `rgbd_grasp_part_colored`，seed `2026090702` | 232 / 6,7 | [`e6d1d9d1`](https://wandb.ai/huyue233-zhejiang-university/multi-task-rgbd-skill-low-0610/runs/e6d1d9d1) | 08:07 同卡接力启动；09-10 00:53 W&B epoch1347，batch512/3000×100/low/scripted config、history 与恢复点 PASS | 44.75 s/epoch；ETA 2026-09-10 21:26 | 与 seed1 共用已校验的 38,270,791,680-byte LMDB；GPU6/7 当前存在后来加入的 AI2THOR 共租，free memory 约 0.84/0.85 GiB，保持现有 rank、不新增任务 |
| 数据集发布与退役门 | joint / main ModelScope 发布；joint 本地 payload 最终清零 | ModelScope + NAS + PPU96/EPFS + 4090 | — | joint verifier 与 main verifier 均 `all_checks_pass=true`；joint NAS、PPU96/EPFS、232 colored-grasp 热层与 reconstruction staging 清理均 COMPLETE。22:46 闭集实扫仅余 **3 个 `data.mdb` / 109,792,104,448 bytes**，恰为 240 paired `rgbd-grasp-part` 三来源；230、232 与 NAS resume staging 均为 0 | 唯一剩余 payload 有 paired grasp resume supervisor 保护，不能提前删除；其 completion receipt 后由 reader=0 + hostname/allowlist 门精确清退 | ModelScope 发布物不受清理影响；只读 inventory 每 5 分钟闭集扫描。paired grasp 训练与清理闭合后，以 4090 + PPU96/EPFS + NAS 的 `0 LMDB / 0 byte` 复扫作为最终退役验收 |
| [x] 临时恢复 staging | paused paired 所需 joint base + 四种 image variant | ModelScope/NAS → 232 `/data` HDD（只作 staging） | — | **重建、放置与清理全部完成**：12 份重建 `data.mdb` 合计 439,081,508,864 bytes；`rgbd-gp-skill`、`rgbd-grasp-part`、`rgbd-grasp-part-colored` 三次目标 placement 均对三来源逐文件 bytes/SHA、scripted marker、validator 与恰好三 LMDB 闭集验收 PASS | 最后一项 colored-grasp placement 于 12:44:06 完成；cleanup watcher 12:46:17 正常 exit 0，232 HDD reconstruction 根已不存在，inventory 为 0 LMDB / 0 byte | NAS 临时下载层也已于 00:43 按 reader=0 门清理。重建 staging 不再占空间；现存仅是两组活动 paired 训练的本地 NVMe 输入副本，按各自终态门清退 |
| 活动 checkpoint 恢复点门 | 当前 W&B 判定 running 的 real-sim 1、main 3，共 4 条 | real-sim 与 main campaign 的 NAS checkpoint 根 | — | 09-10 00:58 **4/4 PASS**：sim400、main grasp-part seed2、main colored grasp-part seed2、main RGB seed1 的 summary/meta epoch 分别为 `3820/3829`、`451/459`、`1347/1349`、`1194/1199`，最大 age 384.1 秒；size、step/epoch、目标路径、freshness 与唯一 writer 全部通过 | 仅仍贡献 active run 的状态源受 30 分钟 freshness 门；终态源继续要求完整 W&B/config/history PASS。checkpoint 候选只选进度最高者并要求 **恰好一个 fresh writer**；checkpoint 必须 ≤20 分钟、600–700 MB，step/epoch/路径一致 | tmux `rr_training0908_active_checkpoint_monitor_r218` 持续运行且 `dead=0`；训练 PID 未重启、未迁移、未新增 GPU |
| 共享卡温度门 | 240 / GPU4–7 | 当前本实验仅 real-sim sim400 使用 GPU6/7；外部 `hjz` 任务共享 | — | 09-10 00:47 的 5-sample 窗口在 GPU6 捕获 1 次瞬时 HW thermal flag；立即追加 12×2 秒连续复采，GPU6/7 共 24 个卡样本全部 `Not Active`，温度 58–69°C、功耗约 225–336 W，确认不是持续热降频。GPU4/5 已无本实验训练，不把其外部进程温度解释成本实验状态 | 5 分钟共享卡监控每周期采 5 次、间隔 2 秒；任一次 HW/SW slowdown、max≥85°C 或样本数不为 5 均告警。当前不终止外部任务、不静默修改功耗或训练 config，继续结合 loss/checkpoint/吞吐判断 | sim400 同一 PID 已推进至 epoch3817，近 5 epoch 60.20 s；所有复核均为只读，训练 PID 未动 |
| 受管训练卡温度/利用率门 | 230 GPU0–7、232 GPU0–7、236 GPU0–3，共 20 张已分配/等待卡；240 另行覆盖 | 当前 active 为 232 GPU4–7 与 236 GPU2/3 共 6 张；其余为外部占用或等待卡 | — | 09-10 00:58 对 232 GPU4–7 做 5×2 秒直接复采：利用率 97%–100%、温度 60–76°C；GPU5 仅 1/5 样本出现瞬时 HW thermal flag，下一样本恢复且训练/W&B/checkpoint 连续推进，未构成持续节流。四卡实时余量约 0.85/0.97/0.83/0.90 GiB，继续按高显存风险监督；低利用率告警若来自 waiting 卡不解释为 RR active 停滞 | tmux `rr_training0908_managed_gpu_thermal_r218` 每 5 分钟只读采样 20 张已分配卡；单点 utilization <80% 自动触发 5×2 秒复采。判定 active 健康时必须与实时 RR PID、epoch 和 checkpoint 交叉验证 | 00:58 活动 checkpoint 4/4 PASS；只有低利用率或降频跨周期持续且对应 active checkpoint/吞吐也恶化才升级，不会因为等待卡低利用率误重启训练 |
| 外部共卡进程门 | 230/232/236/240 的全部本实验已分配卡 | 当前本实验 **4 条双卡训练、8 个 `rr_training` rank**；只读核对每个 GPU compute PID 的 owner/显存/cmdline | — | 09-10 00:16 实时枚举为 RR rank 8、同用户额外 GPU 进程 0、节点不可达 0、外部进程 61。230 主要为 `ch/xuyangjinhui`，232 为 `dxz` AI2THOR，236 GPU1 为 `xuyangjinhui`，240 GPU6/7 为后加入的 `hjz` | tmux `rr_training0908_managed_gpu_cotenants_r218` 每 5 分钟重新枚举，不用历史 PID 推断当前状态；外部进程出现/消失都进入快照，ETA 使用最近持续共享窗口 | 不终止、不暂停、不修改他人进程；不因共卡静默改训练 batch/config。对应完整双卡释放并通过连续空闲门后，原 watcher 才在既有卡对启动后继，不申请新卡 |
| 230 根盘保护门 | 230 `/` 与 `/data` 分离监控 | 等待 main RGB-D seed1 与 RGB seed2；当前无 RR active | — | 09-10 00:20 直接 `df -PB1`：根盘 available `10,301,833,216` bytes，低于 10 GiB 提前告警线但仍比 8 GiB启动硬门高约 1.71 GB；`/data` available `222,806,081,536` bytes。用户已授权的旧 med LMDB和已校验编辑器迁移均已完成，剩余显著根盘占用不属于可安全删除范围 | successor 的 LMDB、checkpoint、W&B、cache、tmp 均明确重定向到 `/data` 或 NAS；**8 GiB 启动硬门保持不变**。RGB-D seed1 的 GPU1/2 与 RGB seed2 的 GPU4/5 当前均被外部 PID占用，故不建 claim/run | 远端迁移回执与每分钟根盘监控继续有效；空间跌破 8 GiB 时即使 GPU 后续释放也 fail-closed。不碰其他用户、系统日志或外部 GPU 进程，不占新卡 |
| 资源门 | 228 / 230 / 232 / 236 / 238 / 240 / 243 | GPU、快盘与系统内存 | — | 按用户决定不占新卡；当前仅保留 240 sim400、232 两条 main、236 一条 main，共 **4 条双卡训练/8 rank**。其余后继只复用已登记卡对；PPU96 继续不可用，243 继续隔离 | 09-10 00:20 实测 available：230 根盘 `10,301,833,216` bytes、`/data` `222,806,081,536`；232 NVMe `187,291,205,632`；236 `297,047,670,784`；240 `109,018,386,432`。各活动训练数据与 checkpoint 空间充足，230 仍受 8 GiB 根盘硬门约束 | 当前不迁移、不超售、不终止其他用户任务，也不预占新卡；五个后继由既有 fail-closed supervisor 等待对应双卡完全释放后接力 |
| 退出接力门 | 四组 real-sim → paused main/paired successor | r218 completion watcher → 对应 232/240 双卡 reservation | — | 02:09 审计发现无空窗 reservation 脚本的 mtime 为 09-07 21:03，而原四个 watcher 启动于 17:06；为排除运行 Bash 持有旧 inode，已只重载四个 watcher，训练进程未动。02:13 又将所有最终 checkpoint 审计阶段的远端调用改为仅对 SSH `255` 每 15 秒重试，非连接类真实错误仍 fail-closed；再次只重载 watcher 后 4/4 pane `dead=0`，重新观测 epoch 1504 / 845 / 1238 / 1254、`live=1` | 每条 watcher 在远端 `train.rc=0` 后、最终 checkpoint SHA/W&B finished 审计前，先以 exact successor claim 占住刚释放的双卡；successor supervisor 只可 adopt 同名 claim，并在首个恢复 epoch 验证后释放。四组 claim mapping 静态合同审计 PASS | 映射固定：real40→paired GP，sim400→paired grasp-part，real10+sim400→paired colored grasp-part，real40+sim400→main skill seed1；若卡上仍有外部进程，reservation fail-closed，不抢占；瞬时 SSH 断线不会让 watcher 退出并遗留 claim |
| 队列 | 其余 main supplement 与 paused paired resume | 仅复用当前双卡，不申请新卡 | — | main supplement 当前 7/14 finished、3 running、1 planned-paused、3 waiting-launch；joint paired 当前 6/7 finished，仅 grasp-part 待恢复。active 恰为 sim400 + main RGB seed1 + grasp-part seed2 + colored grasp-part seed2 | 五个后继依次为 paired grasp-part、main RGB-D seed1、main grasp-part seed1、main colored grasp-part seed1 resume、main RGB seed2；各自已有唯一 live supervisor 和数据/checkpoint 保护，不因优先级较低而丢失 | 所有等待 lane 当前 `stable_samples=0`；训练→eval 映射、W&B、checkpoint 与数据 retirement 监控保持运行。不触碰外部任务、不迁移 active、不建立重复 run |

2026-09-09 09:51 paired `rgbd_gp` 已在原 232 GPU4/5 完成并通过终态审计：W&B [`9340de3f`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/9340de3f) 为 `finished`，epoch 2999 / step 300000，checkpoint 617,447,254 bytes、SHA-256 `c3c64a393421a1ec9a0ae2877fa03cee50ad693f28f1da636e94f6978aeeeefd`，batch512、3000×100 与固定 FurnitureBench/AutoMate/ManiSkill=`0.50/0.35/0.15` sampler 全部 PASS。终点处本地监督器曾因远端 NAS 写入与 r218 挂载可见性存在短暂时序差而在读取 receipt 时退出；权威 receipt 已于 09:46:37 落盘且 09:48:31 审计 PASS，训练和 checkpoint 未受影响。独立的同卡后继监督器于 09:49:32 接管既有 reservation，并在 09:50:56 验证 paired `rgbd_gp_skill` 沿用 W&B [`0c2ba7a5`](https://wandb.ai/huyue233-zhejiang-university/rr-joint-training-0821-20260904/runs/0c2ba7a5)、从 epoch 2780 正确恢复；GPU4/5 无空转且没有申请新卡。已在 `logs/real-sim-fullframe-cotrain-0907/tools/supervise_paired_resume_after_realsim_r218.sh` 增加最多 60 秒的结构化 receipt 可见性重试，`bash -n` PASS，SHA-256 `4300cf2d69c4de8c9600ab3e1e8dfe766acdc51c6142fda2d9be3fb413a950cd`；未修改训练核心代码或任何远程仓库。

2026-09-09 09:50 main `rgbd_skill` seed `2026090701` 的 v2 恢复已由在线 W&B 再确认：run `e9e4716b` 为 `running`，summary epoch 2093，平均 40.24 s/epoch，训练/测试曲线、resolved config、单一 LMDB、low randomness、batch512/3000×100 和原主实验语义哈希全部 PASS，最新 ETA 约 2026-09-09 19:58。09:48 活动 checkpoint 闭集仍为 `all_checks_pass=true`；本轮继续只使用既有 232 GPU0/2，不新增卡。
### 2026-09-09 继续执行记录：real10+sim400 完成与现有卡对接续

10:04 `real10+sim400` full-frame 训练完成并通过终态审计：4090_232 GPU1/3，W&B `7ff53596`=`finished`，epoch 4999 / step 500000，checkpoint 617,448,086 bytes，SHA-256 `2d613b8b08f723401ee2ed8f6ec2a4b54de6e00ce72b22f84fba721f2d27dd7d`。completion receipt 的数据闭集仍只含 PPU96 直传的 real40 LMDB 与 sim400 LMDB，并对 real 设置 episode cap=10；路径解析为 `explicit-override-only`，没有目录发现或额外数据混入。

10:14 为避免该卡对在 paired colored grasp-part placement 就绪前空转，仅在已经释放的同一 GPU1/3 上临时启动主实验补充 `rgbd_grasp_part_colored` seed `2026090701`。训练为 batch512、3000×100、low、scripted、W&B online `9bcdb552`；已通过首 epoch、W&B config/history 和首个 epoch9/step1000 checkpoint 门。独立 pause watcher 会在高优先级 paired colored grasp-part 数据 placement 完成后，等待下一个 10-epoch 原子 checkpoint，再只中断这一精确 run；随后 paired 训练接管 GPU1/3，paired 完成后使用同一 W&B ID 与已验证 checkpoint 恢复主实验。该安排不新增 GPU，预期最多损失不足 10 epoch 的临时计算。

10:30 对另一即将释放的现有卡对做无缝续跑调整：230 GPU4/5 当前 `rgbd_skill` seed `2026090702` 完成后，直接使用同一份已落地 `rgbd-skill` LMDB 启动 RGB seed `2026090702`。原先等待 230 GPU0/7 的 RGB seed2 handoff 已精确停止，避免 GPU0 外部进程导致等待和未来重复启动；远端正在训练的 skill 进程未被停止。新 lane 已接管正在运行的 skill（10:32 观测 epoch2985），并会在 `.training-process-complete` 后先预占同一 GPU4/5，再完成前驱审计并启动 RGB。14-run registry/eval queue 数量与 host 登记不变；10:34 训练→eval 映射审计重新通过，所有 predecessor、claim、adopter 和终态 receipt 闭合。

10:54 核对 240 GPU6/7 的占用先后：我方 `sim400` 于 2026-09-07 15:18 启动；用户 `hjz` 的 GPU7 训练 PID `1440715` 于 2026-09-09 06:17 启动，GPU6 eval PID `1717716` 于 10:05 启动，均晚于我方。当前我方每卡约 12.94 GiB，叠加后 GPU6 使用 16.09/24.56 GiB、余 8.12 GiB；GPU7 使用 20.27/24.56 GiB、余 3.95 GiB。尚无 OOM、sim400 仍连续推进且 checkpoint PASS，但共租户监控在 06:37 与 08:47 曾捕获单卡瞬时 headroom <1 GiB，因此 GPU7 存在不可忽略的瞬时 OOM 风险。保持现有任务、不再往 GPU6/7 添加进程，也不终止晚启动的他人任务；继续按 5 分钟显存/温度/速度门与 10-epoch NAS checkpoint 监督，若进程失效则只从最新已验证 checkpoint 恢复。

11:09 重新按实时进程而非历史可用性检查 236 GPU0–3：GPU0 已有 `zhaohengyu` 进程约 3.4 GiB，GPU2 约 19.9 GiB，GPU3 约 3.7 GiB，仅 GPU1 单卡为空。主实验 grasp-part seed1/seed2 均要求双卡，故既有 GPU0/1 与 GPU2/3 lane 继续等待，不把“236 0–3 之前可用”当作当前事实，也不覆盖外部 PID。230 GPU4/5 也已被同一用户 PID `3850324` 各占约 4.9 GiB，RGB seed2 接力维持 `stable_samples=0`；它只会在两卡无外部 compute PID 后启动。所有等待 lane 均保持 live，不创建新 reservation、不申请新卡，符合“高优先级保持最快速度，但不抢占别人已用显卡”的最新资源约束。

12:11–12:25 paired `rgbd_gp_skill` 在 232 GPU4/5 正常完成并闭合接力。训练 exit 0，W&B `0c2ba7a5`=`finished`；12:21 独立终态审计确认 epoch2999 / step300000、batch512、3000×100、固定 50%/35%/15% sampler、checkpoint 618,553,810 bytes / SHA `60b12c0f3c9c73db957b8432efdb70811268f5497a5de7c6347347165c153fa8` 全部 PASS。长期运行的 supervisor 在终态阶段遇到旧 Bash inode 的语法错误，训练和 checkpoint 未受影响；当前脚本 `bash -n` PASS，未热改其他运行中的 supervisor。人工恢复终态审计后，12:24 同卡 reservation 被 main `rgb` seed `2026090701` 精确接管，12:25 首 epoch完成；paired 数据 reader 清零后仅删除 109,749,018,624-byte 临时 joint 副本，NAS checkpoint/receipt 未动。

12:24 起 paired `rgbd_grasp_part_colored` 的三来源 LMDB 从 232 HDD reconstruction staging 放置到同机 NVMe；空间门以总剩余字节加 64 GiB headroom 通过。最大 76.9 GB FurnitureBench `data.mdb` 已完成传输并进入/通过逐文件 SHA 校验，随后继续 ManiSkill 与 AutoMate；只有三份 bytes/SHA、scripted marker、validator 和闭集门全部 PASS 后才写 placement COMPLETE。当前 main colored-grasp seed1 仍在 GPU1/3 运行，pause watcher 只会在 COMPLETE 后等待最近 10-epoch checkpoint，再精确暂停该 run 并交接给高优先级 paired 恢复任务；不提前空转，也不覆盖陌生进程。

12:33 再次核对 240 GPU6/7 占用先后与 OOM 风险：我方 sim400 于 2026-09-07 15:18 启动，明确早于用户 `hjz` 的 GPU7 PID `1440715`（2026-09-09 06:17）和 GPU6 当前 PID `1944318`（12:27）。实时余量分别约 GPU6 8.1 GiB、GPU7 3.9 GiB；当前无 OOM，sim400 在 12:34 推进到 epoch2951/5000，约 60.6 s/epoch、1.67 optimizer step/s，动态 ETA 约 2026-09-10 23:00。GPU7 因共卡仍为中等 OOM 风险：不再添加进程、不停止后来启动的他人任务，持续由 5 分钟共享显存/温度门和 10-epoch checkpoint 门监督。

12:44–12:52 paired colored-grasp 的高优先级交接闭合。三来源 placement 在 12:44:06 以 109,792,301,056 bytes、逐文件 SHA/validator/scripted/闭集全 PASS 原子发布；main seed1 随后继续运行到 placement 后的首个 rolling checkpoint epoch239 / step24000，于 12:49:41 精确暂停，checkpoint 617,447,510 bytes / SHA `c264039cb2891f6d81b4054f90f265f314747fd31ea34b89d8f0ab8d0147f2be`。GPU1/3 连续 12 次确认无 compute PID 后，paired supervisor 先短暂 reservation、再于 12:50:48 启动原 W&B `33ddbde3`；12:52:15 验证首个恢复 epoch 恰为 2290，两个 rank 满载、loss finite、固定 50%/35%/15% sampler 未漂移。reservation 已释放，main seed1 的恢复 supervisor也已安装并只等待 paired completion receipt；没有新增卡、没有覆盖其他用户、没有重复 W&B run。

12:58 活动 checkpoint 闭集在上述交接后自动纳入 paired colored-grasp 与 main RGB seed1，得到 **7/7 PASS**；paired 新 checkpoint 已到 epoch2299 / step230000，main RGB seed1 到 epoch49 / step5000，sim400 到 epoch2969 / step297000，均为唯一 fresh writer、目标路径和 step/epoch 一致。12:59 再查 240 时，`hjz` 原 GPU7 7.31-GiB 进程已退出，替换为其 12:50 启动的约 3.13-GiB eval；GPU6/7 当前各剩约 8.1 GiB、100% utilization、74/73 °C，sim400 推进至 epoch2976，日志无 OOM/Traceback。风险由先前 GPU7 中等余量回落为当前低风险，但仍按实时进程而非历史余量判断，监控策略不变。

13:21–13:29 主实验 `rgbd_colored_gp` seed `2026090702` 正常闭合：训练 exit 0，总 wall time `42:15:26`；W&B `1d37786c`=`finished`，epoch2999 / step300000、batch512/low/scripted 与完整 config 全 PASS。final checkpoint 617,447,510 bytes、SHA-256 `f78a9b9c4eba5984a859bf2fe66d7c24b928757193886fee479a9db76242ebaa`。完成后的 GPU3/6 仍有后来加入的外部 PID，故不在该卡对接新任务；更新终态 receipt 映射后，14-run 训练→eval 审计重新 `all_checks_pass=true`。13:38 活动 checkpoint 闭集收敛为当前真实 **5/5 PASS**，不再把已完成 run 当作活动 writer。

13:33–13:50 对 232 全卡进行共租与降速复核。四组本实验训练均早于 `dxz` 后续启动的 AI2THOR；本实验单 rank 占约 16.7–17.3 GiB，99% 左右 utilization，W&B 速度仍稳定为 skill seed1 `40.0 s/epoch`、paired colored-grasp `41.3 s/epoch`、main colored-grasp seed2 `44.5 s/epoch`、RGB seed1 `37.8 s/epoch`。外部 AI2THOR 持续动态创建/退出，每进程约 1.5 GiB；13:50 快照中各卡只余约 0.3–1.2 GiB，属于明确 OOM 风险。GPU4 的一次硬件降速快照经 3 次直接复采均恢复 `2700 MHz`、98%–99%、HW/SW/power-brake flags 全 inactive，说明不是持续节流。保持现有训练、不加新进程、不终止后来加入的他人任务；5 分钟 owner/PID/显存与 checkpoint 门继续监控，若训练进程失效只从最后一个已验证 rolling checkpoint 恢复。

14:00 再次按启动时间核对 240 GPU6/7：我方 sim400 两个 rank `841866/841867` 均于 2026-09-07 15:18 启动，早于 `hjz` 的 GPU6 PID `1944318`（2026-09-09 12:27）与 GPU7 PID `1981342`（12:50）。我方每卡约 12.94 GiB，实时剩余显存约 7.0/6.6 GiB，98%/99% utilization、72/70 °C；训练在 13:48 W&B 审计为 epoch3024，15 分钟推进 16 epoch，`all_checks_pass=true`，未见 OOM。结论为当前共卡余量可控但禁止再叠加任务；持久共享监控继续每 5 分钟按实时 PID/owner/headroom 复核，任何恢复动作只针对本实验精确 run。

14:00 对 232 的同轮安全快照显示 8 卡剩余显存为 0.46–2.07 GiB，四组本实验双卡训练 rank 均仍存活、各卡 97%–99% utilization；13:58 外部共租闭集仍为 `dxz` 动态 AI2THOR 进程，未出现本用户额外 GPU 进程。该节点继续判定为高 OOM 风险，不建立任何新 reservation/run，也不覆盖或终止他人进程；当前训练依靠每 10 epoch rolling checkpoint 保留可恢复点。

14:02–14:13 新一轮空闲卡复核没有发现可安全使用的新增双卡。240 GPU4 于 14:03 被 `sjc` 的 residual-RL 三进程占用（约 3.1 GiB、99%），GPU5 单卡空闲，因此不使用 4/5；236 GPU4–7 于 14:02 被 `xuyangjinhui` 的四卡 residual-RL 占用，GPU0/2/3 仍有 `zhaohengyu` 进程、仅 GPU1 空闲，因此两个 grasp-part main lane继续无占卡等待；230 同样只有零散单卡空闲，不能组成无外部进程的双卡对。以上均按实时 owner/PID/启动时间判断，不覆盖他人任务，也不把单卡空闲误作可用训练资源。

14:03–14:19 sim400 的 W&B 连续速度窗口从 epoch3024→3049（15.1 分钟，约 36.1 s/epoch）再到 3080（15.1 分钟，约 29.1 s/epoch），两窗 `all_checks_pass=true`；共享高峰后的吞吐已经连续恢复。以最近两窗范围估算剩余 1919 epoch 约需 15.5–19.3 小时，动态 ETA 为 2026-09-10 05:50–09:40；仍保留共享波动，不用单点速度给出过度精确承诺。14:18 活动 checkpoint 闭集继续 **5/5 PASS**。

14:34 第三个独立 15 分钟 W&B 窗口继续由 epoch3080→3111（约 29.1 s/epoch），`all_checks_pass=true`、最新 optimizer throughput `3.419 step/s`；因此前述提速不是单窗口偶然值，sim400 的当前中心 ETA 约为 2026-09-10 06:00。14:38 活动 checkpoint 闭集仍为 **5/5 PASS**，但继续保留共享卡负载变化带来的 ETA 区间。

14:49 第四个 W&B 窗口继续推进到 epoch3142（3111→3142，约 29.1 s/epoch），optimizer throughput `3.404 step/s`、审计 PASS；14:58 活动 checkpoint 仍 **5/5 PASS**。因此 sim400 当前约 29 s/epoch 的恢复速度已由三个连续增量窗口交叉确认，中心 ETA 仍约 2026-09-10 06:00。

15:51–16:00 再次按启动时间核对 240 GPU6/7：我方 sim400 rank `841866/841867` 于 2026-09-07 15:18:14 启动，明确早于用户 `hjz` 的 GPU6 PID `1944318`（2026-09-09 12:27:23）和 GPU7 PID `1981342`（12:50:50）；后两项均为 `dgpo/eval.py`。两卡实时显存余量为 7160/7144 MiB、利用率 98%/99%、温度 72/70 °C，未见 OOM/CUDA/Traceback。sim400 推进到 epoch3289/5000，最近 epoch 约 29.3 秒、进度条剩余约 14 小时。结论仍为我方先占、他人后加入，当前余量可控但存在共享负载导致的中等风险；不再叠加任何进程、不终止他人任务，并继续按实时 owner/PID、显存、温度、速度与 rolling checkpoint 门监督。

16:12–16:19 `hjz` 在同一 GPU6/7 又启动新任务：GPU6 PID `2348137` 约 7.4 GiB、GPU7 PID `2347855` 约 3.1 GiB，仍均晚于我方 sim400。GPU6/7 实时余量降至约 3.8/8.1 GiB；sim400 rank 均存活、利用率 99%/100%、温度约 73 °C，未见 OOM，但 epoch3314 起因 GPU6 计算共租从约 29.3 秒/epoch 降至连续约 61.6–62.1 秒/epoch。若该共租持续到终点，剩余约 1682 epoch 的保守 ETA 将后移至 2026-09-10 21:00 左右；共租提前结束则会恢复。按用户约束不终止他人进程、不迁移或新增卡。sim400 完成后的 paired grasp-part 接力已复核为 fail-closed：等待监督器要求 GPU6/7 连续 12 次均无 compute PID 且 used<1024 MiB 才 reserve/start，因此当前外部 PID 存在时不会强行启动 batch512 导致 OOM。232 的四组现有双卡训练同轮仍全部 rank live、利用率约 96%–100%，但在 `dxz` 动态 AI2THOR 共租下最低余量仅约 257 MiB，继续判定高 OOM 风险并禁止任何新增进程。

16:21 五分钟实测 sim400 从 epoch3316→3321，确认新共租下约 60 秒/epoch 的降速持续，但进程仍 live；completion 与 paired grasp-part waiting supervisor 均为 `pane_dead=0`。230 又出现 `liutao` 的 GPU0/2 进程，连同既有 `zhaohengyu`、`xuyangjinhui` 占用后仍无安全双卡对；236 GPU0–3 也继续由 `zhaohengyu`/`xuyangjinhui` 占用。所有等待 main lane 均保持不占卡，不能依据历史空闲状态覆盖这些后来启动的任务。

16:20–16:25 数据发布与退役链复核：joint/main 两个 ModelScope release、独立远端 verifier、joint NAS 与 PPU96/EPFS 清理仍全部 complete。实时 payload inventory 仅剩 **6 个 `data.mdb` / 219,584,405,504 bytes**：232 paired colored-grasp 三来源 109,792,301,056 bytes，以及 240 paused paired grasp-part 三来源 109,792,104,448 bytes；230、232 HDD reconstruction 与 NAS resume staging 均为 0。四个权威句柄 `rr_joint0906_modelscope_pipeline_monitor_r218`、`rr_joint0906_modelscope_verified_4090_cleanup_r218`、`rr_joint0906_modelscope_joint_retirement_audit_r218`、`rr_training0908_joint_payload_inventory_r218` 均 `pane_dead=0`。前一组仍有 paired reader，后一组仍是 paired resume 的唯一必要输入，故不提前删除；两项 paired 终态审计后将自动清退并以跨节点 0 LMDB / 0 byte 复扫闭合数据集任务。

16:31 为高优先级 sim400 增加独立 60 秒只读速度/显存监督器 `rr_fullframe0909_sim400_speed_r218`，不修改训练、不占 GPU。它从最后 5 个 `TRAIN_TIMING` 直接计算 epoch 时长，同时记录基于该窗口的动态 ETA、GPU6/7 free/util/temp、rank live 与 `shared_slow/critical_slow`、`low_headroom/critical_headroom` 分类，并只在正式 completion receipt `all_checks_pass=true` 后退出。16:30–16:39 连续样本稳定在 61.7–61.8 秒/epoch；16:39 为 epoch3339、动态 ETA `2026-09-10T21:07:57+08:00`，GPU6/7 余量 3784/8124 MiB、利用率 100%/100%、rank live，tmux `pane_dead=0`。脚本位于 `logs/real-sim-fullframe-cotrain-0907/tools/monitor_sim400_speed_r218.sh`，SHA-256 `f0d7c577be9682153a7b1edb5b71670eee5aacf7fa74ae47436701384633fa75`。

16:44–16:46 232 上 `dxz` 的动态 AI2THOR 外部 compute 进程数明显下降；实时八卡显存余量依次为 6911/5278/5310/3586/4129/4238/2445/4069 MiB，利用率均为 98%–100%，当前五组本实验训练的全部 rank 仍存活且 checkpoint audit PASS。相较 16:19 最低 257 MiB 的高风险窗口，本轮最低余量回升至 2445 MiB，OOM 风险暂时降为中等；但外部进程具有动态重建行为，仍不把这视为可用新卡、不启动或迁移任何任务，继续由 5 分钟 owner/PID 与 10 分钟 checkpoint 门复核。

17:08–17:11 训练盘与剩余数据清理合同复核。230/232/236/240 的训练盘可用空间分别为 `222,807,277,568`、`77,589,549,056`、`297,378,021,376`、`109,292,224,512` bytes；232 低于 80 GiB 软门但仍高于 64 GiB 硬门，近 15 分钟仅净下降约 10.9 MB，继续禁止新增 staging，不中断现有 reader。paired colored grasp-part 预计约 20:50 完成，随后会释放其 3 份 joint 热层约 `109,792,301,056` bytes。230 根盘可用 `11,331,911,680` bytes，高于 10 GiB 硬门但保持 warning；本轮 checkpoint、LMDB 与训练输出均未写入根盘。代码级复核 `supervise_paired_resume_after_realsim_r218.sh` 确认 232 `rgbd-grasp-part-colored` 与 240 `rgbd-grasp-part` 两个分支均固定 `cleanup_after=true`：必须先通过训练 completion 审计，再调用带 reader/ModelScope 验证门的统一清理 helper，最后写入 supervisor `COMPLETE`。因此当前 6 个 `data.mdb` 各有唯一终态清理 owner，不会提前删除，也不会在训练完成后遗留为无人管理数据。

17:14–17:21 232 的 `dxz` AI2THOR 动态进程再次扩张至八卡每卡约四个外部进程；5×2 秒复采的显存余量为 GPU0–7 `517/515/529/236/958/1110/923/913` MiB，最低 GPU3 仅 236 MiB，利用率 97%–100%，判定为高 OOM 风险。实际进程启动时间证明我方四组训练链分别始于 08:07、09:39、12:24、12:50，而当前这批 `dxz` AI2THOR 全部始于 17:05–17:06；因此我方没有覆盖已占用卡，是外部进程后加入现有训练卡位。按“现有高优先级训练保持最快、不得覆盖他人”的约束，不终止外部进程、不新增任务，也不在尚无错误时主动暂停已有训练。直接扫描四条 active 日志未见 CUDA OOM、alloc failure 或 traceback；粗筛的 198 个 `inf` 命中均为首次 validation 前正常的进度字段 `test_loss=inf`，实际 train loss finite 且 epoch 已推进至 main colored-grasp seed2 738、RGB seed1 466、main skill 2784、paired colored-grasp 2691。17:18 NAS checkpoint 闭集仍 **5/5 PASS**，对应 meta epoch 739/459/2779/2689 及 sim400 3369。为缩短风险发现窗口，新增只读 60 秒监控 `rr_training0909_232_headroom_r218`，记录八卡 free/util/temp 与硬/软件热节流，任何时刻都不占 GPU或修改进程；首批连续样本最低余量均为 236 MiB，最高温度 81 °C。脚本 `logs/training-supervision-0908/tools/monitor_232_headroom_r218.sh`，SHA-256 `04493b767370eecf439208c44160c3adad451771eecae27b0ab91cdc0a68ea59`。

17:31–17:36 再次按进程实际启动时间核对 240 GPU6/7：我方 `sim400` rank 于 2026-09-07 15:18 启动，明确早于用户 `hjz` 当前 GPU6 PID `2348137`（2026-09-09 16:12）与 GPU7 PID `2483341`（17:17）；因此不是本实验覆盖别人已使用的卡，而是外部任务后来加入。我方每卡约 12.94 GiB，叠加后实时余量为 GPU6 `3784 MiB`、GPU7 `8124 MiB`，利用率均 100%、温度约 72–73 °C。GPU6 当前为中等 OOM 风险且计算共租把 `sim400` 降至约 `61.9 s/epoch`；训练仍从 epoch3389 连续推进，动态 ETA 约 2026-09-10 21:13，最近 50 MB 日志无 OOM、CUDA error、NCCL error、traceback 或非有限 train loss。继续禁止在 GPU6/7 添加任何任务，不终止 `hjz`，只用 60 秒速度/显存门与 10-epoch rolling checkpoint 做 fail-closed 监督；后继 paired grasp-part 仍须等两卡连续空闲门通过后才可启动。17:36 手动重跑活动恢复点闭集仍为 **5/5 PASS**：sim400 / main skill / main colored grasp-part seed2 / main RGB seed1 / paired colored grasp-part 的 meta epoch 分别为 3389/2809/759/489/2709，最大 checkpoint age 498.1 秒。232 同时因 `dxz` 后加入的动态 AI2THOR 将 GPU3 余量压至 159 MiB，已提升为临界监控状态；原四组训练 rank 仍存活并满载，未见错误前不主动暂停，若失效只从上述已验证恢复点恢复精确 run。

17:38–17:41 重跑主实验补充训练→eval 闭集审计仍为 **14/14 registry、14/14 queue、required sessions 全部 live、`all_checks_pass=true`**，快照 `training_eval_mapping_audit_20260909_173853.json`；当前已有 6 个 FB eval completion，另 8 个仅等待尚未完成的训练 checkpoint，没有遗漏或重复启动。17:40 W&B 新一轮将 main skill seed1 / colored grasp-part seed2 / RGB seed1 更新到 epoch2818/768/502，三条均 running、曲线 finite、审计 PASS；paired colored grasp-part 的直接心跳到 epoch2722，paired W&B epoch2713、预计约 20:41 完成。230 GPU1/2 与 GPU4/5 当前分别被 `xuyangjinhui` PID1718583 和 `zhaohengyu` PID3850324 占用；236 GPU0/1 与 GPU2/3 分别被 `zhaohengyu` PID1327934、`xuyangjinhui` PID2760064、`zhaohengyu` PID3077297/2562969 占用。四条后继 lane 均以 `stable_samples=0` 或 `waiting_gpu_pair_free` 持续心跳，未创建 reservation/run；因此继续不把历史可用性当作实时空卡、不覆盖他人，待原卡对满足连续空闲门后再自动启动。

17:44–17:50 新一轮恢复点审计继续 **5/5 PASS**，meta epoch 为 sim400/main skill/main colored-grasp seed2/main RGB seed1/paired colored-grasp = 3399/2819/769/499/2729，最大 checkpoint age 462.0 秒。17:43 的 232 单点监控曾看到 GPU6/7 utilization 0%/27%，随即对两卡做 5×2 秒复采：十个卡样本全部恢复 98%–100%，SM clock 为 2685–2730 MHz，对应训练 rank 与后加入的 `dxz` 进程均仍在，确认是保存/同步瞬时空档，不做误重启；GPU3 最低余量仍约 166 MiB，继续临界监督。跨模拟器队列 17:48 完成新的远端闭集审计，17 个登记 checkpoint 中 15 个 verified、仅 paired grasp-part 与 paired colored-grasp 两个 waiting，ManiSkill/AutoMate 两条远端队列和 36-rollout/任务合同均 `all_checks_pass=true`。两条 paired 终态链脚本 `bash -n` PASS：`supervise_paired_resume_after_realsim_r218.sh` SHA `4300cf2d...950cd` 固定先 completion audit、再用受保护 helper 删除对应三份 joint LMDB、最后发布 COMPLETE；colored-grasp 还会预留原 GPU1/3 给已暂停的 main seed1，并由 `supervise_main_colored_grasp_resume_after_paired_232.sh` SHA `701e054c...70f8` 验证 epoch239 checkpoint 后以原 W&B ID 恢复。17:48 paired colored-grasp 已到 epoch2737、预计约 20:48 完成；剩余 payload 仍精确为 6 个 `data.mdb` / 219,584,405,504 bytes。232 快盘可用 77,559,042,048 bytes，高于 64 GiB 硬门；集群候选审计 17:50 显示 228/230/232/236/238/240/243 均无安全完整双卡对，因此不申请新卡，继续既定同卡接力。

17:55–17:57 对最终验收使用的顶部“训练情况审计”表做一致性修正：paired `rgbd_gp` 与 `rgbd_gp_skill` 早已分别在 09:48、12:21 通过 completion audit，但旧行仍停留在计划暂停状态；现已按 W&B finished、epoch2999/step300000、最终 checkpoint 路径/bytes/SHA 和实测训练时长改为 `[x]`。该表当前严格为 **17 行 = formal 8 + paired 7 + batch-256 对照 2，其中 15 行完成、仅 paired grasp-part 与 paired colored-grasp 2 行未完成**，与 17:48 跨模拟器队列的 15 verified / 2 waiting 完全一致；colored-grasp 行同时更新为实际恢复目录与 epoch2745 heartbeat。17:57 活动 checkpoint 再次 **5/5 PASS**，meta epoch 已推进到 sim400/main skill/main colored-grasp seed2/main RGB seed1/paired colored-grasp = 3409/2839/789/519/2749，最大 age 467.6 秒；登记修正未触碰任何训练进程或远程仓库。

17:58–18:00 232 单点监控在 paired colored-grasp 的 GPU1/3 同时捕获 0% utilization，但同秒 supervisor heartbeat 已从 epoch2745 推进至 2752。随即 5×2 秒复采中两卡首轮均为 100%，其余正常计算点为 98%–100%，只有一次短同步点为 79%/54%；SM clock 2055–2745 MHz，正式 rank PID2372202/2372250 自 12:51 启动后未更换，训练日志继续完整产出 epoch2752/2753/2754 的有限 timing 与 loss。因此仍判定为 checkpoint/DDP 同步空档，不重启。运行命令现场复核保持 batch512、3000×100、显式三份本地 LMDB、固定 FurnitureBench/AutoMate/ManiSkill=`0.50/0.35/0.15`、W&B continue ID `33ddbde3` 与 low randomness 全部未漂移；当前没有安全完整双卡候选，接力策略不变。

18:01–18:07 同步修正“训练资源实时登记”表的陈旧行：real40+sim400、main GP+skill 两个 seed、main RGB-D seed2 均改为已有 completion receipt/W&B finished/checkpoint SHA/总时长的终态；main skill seed1、RGB seed1、colored-grasp seed2 改为当前真实 running epoch/ETA；230 RGB-D seed1 与 236 grasp-part 两 seed 改为当前外部卡主 PID 和无占卡等待状态。修正后再次人工运行活动 checkpoint 审计为 **5/5 PASS**：sim400/main skill/main colored-grasp seed2/main RGB seed1/paired colored-grasp meta epoch = 3419/2859/799/539/2759，最大 age 432.2 秒；直接 paired heartbeat 同时到 epoch2760，sim400 60 秒监控到 epoch3424、约 61.8 s/epoch。文档更新未改动远端代码、GPU进程或 reservation。

18:18–18:25 继续按共享显存风险门复核。240 `sim400` 从 epoch3434 推进到 3439，最近五 epoch 约 `61.61 s/epoch`、GPU6/7 余量仍为 3784/8124 MiB，动态 ETA 约 2026-09-10 21:05；最新 20 MB 日志无 OOM、NCCL error、traceback 或非有限 loss。232 单点曾捕获 main skill GPU0/2 utilization 同时为 0%，但 supervisor 已同步从 epoch2876 推进到 2883；随后 5×2 秒实采十个卡样本全部为 98%–99%，日志连续写出 epoch2883–2886、约 38.8–39.2 秒/epoch且无错误，确认仍是同步/保存瞬时空档。paired colored-grasp 同期推进到 epoch2790；GPU1 的软件热降频与 GPU3 的硬件热降频标志在复采中间歇出现，但实际 epoch2784–2787 仍连续、约 39.2–40.0 秒/epoch且无错误，因此不重启。232 最低显存余量仍为 GPU3 89 MiB，保持临界监控且禁止任何新增进程；本轮活动 checkpoint 审计继续 **5/5 PASS**。

18:36–18:38 对五条活动训练逐一直接扫描最新 12–20 MB 远端日志，均无 CUDA OOM、NCCL error、traceback、NaN/Inf loss；最新 epoch/timing 为 main skill `2905 / 39.19s`、paired colored-grasp `2811 / 39.01s`、main colored-grasp seed2 `844 / 44.49s`、main RGB seed1 `592 / 37.20s`、sim400 `3453 / 61.87s`。四条 RGB-D 活动训练 data-wait fraction 约 0.95%–3.20%，RGB 为 1.55%，当前降速主要来自共享 GPU compute 而非 LMDB/dataloader。240 GPU6/7 本轮余量 3754/8124 MiB、98%/100%、74 °C，HW/SW thermal slowdown 均未激活；232 先前 GPU6 单点硬件热降频在 5×2 秒十个后续卡样本中未复现。继续不迁移、不叠加任务，等待既定终态接力门。

19:18–19:21 手工触发的活动 checkpoint 审计出现一次假阳性：五条训练 heartbeat 均推进，但 main skill 的 NAS 目录遍历瞬时只返回三份历史 checkpoint，漏掉实际已于 19:16 写入的时间戳 resume 目录，因而错误选择 epoch2079 并报告约 51.7 小时 age。5 秒后连续两次重跑均正确选择 epoch2969 / step297000、五条恢复为 `5/5 PASS`，持久 monitor 在 19:18:32 的独立周期也始终 PASS，证明训练与 checkpoint 本身无故障。修正本地监督脚本：若只发现历史候选且 fresh candidate 为 0，不再首轮提前退出，而是在固定 5×1 秒窗口内重查；超过窗口仍无 fresh writer 则照常 fail-closed。脚本语法检查及连续三次实跑均 PASS，新 SHA-256 `1e6d59510e88d8e79b00aa2f9947a0adcb6f836291de82717dbc7473d1a61d48`。修正仅位于 ignored `logs/` 监督工具，不修改训练代码、远程仓库或任何进程。

19:25 对 240 GPU6/7 再次以实时 UUID→PID→owner 映射复核：我方 `hy` 的 sim400 rank `841866/841867` 于 2026-09-07 15:18:14 启动；当前共卡进程为 `hjz` 的 GPU6 PID `2348137`（高约 7.50 GiB，09-09 16:12:26 启动）和 GPU7 PID `2607289`（约 4.09 GiB，09-09 18:21:35 启动），两者均明确晚于我方，因此不存在本实验覆盖他人先占卡的情况。实测 GPU6/7 剩余 `3752/7164 MiB`，两卡均 100% utilization；GPU6 的 3.66 GiB 余量对突发显存增长仍属中等 OOM 风险，但当前 rank 稳定、无 OOM/NCCL/NaN，checkpoint 闭集继续 `5/5 PASS`。sim400 为 epoch3497/5000、最近 `62.09 s/epoch`，共租持续时 ETA 约 2026-09-10 21:17。继续不向该卡对叠加任务、不动 `hjz` 进程，后继 paired grasp-part 仍只在两卡连续空闲门通过后启动。

19:38–19:47 main `rgbd_skill` seed `2026090701` 闭合完成：训练精确到 epoch2999 / step300000 并 exit 0，W&B `e9e4716b` 已 `finished`；19:43 远程 completion auditor 对最终 checkpoint 严格加载、完整 config/数据闭集/scripted provenance/语义哈希全部 PASS。最终 checkpoint 为 618,553,362 bytes，SHA-256 `131e754f6d3f67054f76be3801b3196ec44b55f4d6f01c30b5a7e1c27192443d`，W&B 总 active runtime 119,560 秒（`33:12:40`），本次 resume wall `9:59:05`。远程 auditor 写出合法 receipt 后，r218 的 NAS mount 出现数秒可见性延迟，旧 supervisor 立即读取时退出；训练、receipt 和 checkpoint 都未失败。本地编排脚本已增加最多 60 秒的 receipt 可见性重试，`bash -n` PASS，SHA-256 `b3f7aab64556e19c2428d335c531b48be185049cc90021b76226de49797b27ca`；19:47 重载后只验证现有 receipt 并写入 `RESUME_COMPLETE`，没有重启训练或占卡。19:43 r218 GPU0 已自动接管该 checkpoint 的 FurnitureBench low eval，当前 one_leg 9/36 rollouts；232 GPU0/2 上仍有 `dxz` 后加 AI2THOR（各约 9.5 GiB），不启动新训练。权威训练表现为 **17 条中 16 条完成**，仅 paired grasp-part 与 paired colored-grasp 尚未完成。

19:52–19:54 对 paired `rgbd_grasp_part_colored` 的终态接力门逐项复核：当前训练由我方 `hy` 于 12:51 先启动，`dxz` 的 AI2THOR 进程从 17:27 后陆续加入。训练连续推进至 epoch2930，最近三轮 `38.45–38.66 s/epoch`，loss/timing finite，无 OOM/NCCL/traceback；但 GPU1/3 实时余量仅 `373/1785 MiB`，GPU1 属临界 OOM 风险。保持现有 rank、不新增或终止任何进程，依靠每 10 epoch rolling checkpoint 保留可恢复点。终点链路的安全性审计通过：paired supervisor 先做 completion audit，再以 reader=0/allowlist/ModelScope 门删除恰好三份 colored-grasp joint LMDB；main seed1 supervisor 必须等 GPU1/3 连续 12 次无 compute PID 且 used<1024 MiB 才可 reserve/start。因此当前 `dxz` 进程存在时，数据会按门清理，但不会强行恢复 main 训练导致 OOM。

19:58–20:22 原已登记的 236 GPU2/3 grasp-part seed2 lane 完成安全接力。该 lane 从 09:14 前驱 GP+skill seed2 完成后一直每 15 秒记录 `waiting_gpu_pair_free`，没有持有半对卡或覆盖 `zhaohengyu` 的外部 PID；外部任务退出并满足完整双卡空闲门后，分别于 19:58:39/45 建立 GPU2/3 exact reservation，19:58:55 验证前驱 receipt，20:01:48 完成本地 LMDB placement 复验，20:01:51 启动训练，20:02:24 完成首个训练 batch。W&B [`16006007`](https://wandb.ai/huyue233-zhejiang-university/multi-task-rgbd-skill-low-0610/runs/16006007) 已 online，early audit 对 batch512、3000×100、low、scripted、唯一 38,270,693,376-byte grasp LMDB、主实验 actor/control/scheduler/regularization/encoder 语义哈希及有限 train metrics 全部 PASS；20:22 心跳到 epoch30，初段约 45.38 s/epoch，动态 ETA 约 2026-09-11 09:51。20:18 活动恢复点闭集从 4 条自动增为 5 条并保持 **5/5 PASS**。这属于原卡对既有等待队列的自动接力，没有申请计划外卡；同一卡对当前只运行本任务两条 DDP rank。

20:22 再次按实时 UUID→PID→owner 与启动时间核对 240 GPU6/7：sim400 的 `hy` rank `841866/841867` 始于 2026-09-07 15:18:14；当前后加入者为 `hjz`，GPU6 PID `2348137` 始于 09-09 16:12:26、占约 7.5 GiB，GPU7 PID `2704307` 始于 19:25:55、占约 3.1 GiB。故本实验明确先使用两卡，不存在覆盖他人。实测余量为 GPU6 `3752 MiB`、GPU7 `8124 MiB`，两卡 100% utilization、约 72°C；GPU6 有中等突发 OOM 风险但目前无报错且 checkpoint 持续有效。继续禁止向该卡对新增进程，不终止 `hjz`，由 60 秒速度/显存监控和 rolling checkpoint 共同监督。

20:34–20:48 paired `rgbd_grasp_part_colored` 完成最终两轮并闭合全部终态门。训练在 GPU3 仅余 138 MiB 的外部共租窗口内仍连续推进至 epoch2999 / step300000，于 20:40:03 以 exit 0 退出；20:45:43 completion receipt 对 W&B `33ddbde3=finished`、完整固定 50%/35%/15% sampler/config、checkpoint 严格加载、bytes/SHA 全部 PASS。final checkpoint 为 617,447,382 bytes、SHA-256 `0dd6fc2fa77601bc1e131404cd954e579438dbef468ed3dd005a213dd6e55b44`，W&B 总 active runtime 122,820.584 秒（`34:07:01`）。后续清理严格在 reader=0、allowlist 与 ModelScope 发布门通过后执行，20:46:09 只移除 232 上对应三份 joint LMDB；20:46:18 全局 inventory 已从 6 个 `data.mdb` / 219,584,405,504 bytes 收敛为 **3 个 / 109,792,104,448 bytes**，剩余恰为 240 paired grasp-part 的必要输入。main colored-grasp seed1 恢复 supervisor 已验证 paired receipt，但 GPU1/3 仍有 `dxz` compute PID，连续空闲计数保持 0，故没有强行启动或 OOM。至此 joint 训练审计表为 **16/17 完成（formal 8 + paired 6/7 + batch-256 对照 2）**；仅 paired grasp-part 仍需从已有中间 checkpoint 恢复完成，因此跨模拟器 eval 的训练 receipt 口径暂保持 16 verified / 1 waiting。

20:56–20:58 修正主实验 W&B 汇总器对历史 pause receipt 的终态优先级：旧逻辑在 resumed process 退出后仍会把已完成的 main skill seed1 误标为 `planned_paused`。本地 ignored 监督脚本现先验证对应 completion receipt 的 `all_checks_pass=true`、epoch2999 / step300000；receipt 已闭合时继续查询 W&B 终态，只有未完成时才采用历史 pause 状态。`bash -n` PASS，脚本 SHA-256 `9a411bb7ba219e03cfc07a31ad2879332dca0f69663967bb3be7e0bb70658d9e`；只精确重载本机 `rr_main0906_wandb_progress_r218`，没有改动训练进程或远程仓库。新一轮 14-run 查询将 main skill seed1 正确登记为 W&B `finished` / epoch2999，当前 main supplement 为 7 finished、3 running、1 planned-paused、3 waiting-launch，所有已启动项 audit PASS、`bad_states=none`。paired 汇总同时更新为 6/7 finished、仅 grasp-part 可恢复暂停；20:58 活动 NAS checkpoint 闭集相应收敛为真实 **4/4 PASS**：sim400、main grasp seed2、main colored-grasp seed2、main RGB seed1。

21:30 对 sim400 共租状态复核：`hy` 的 GPU6/7 rank 仍为原 PID `841866/841867`，checkpoint 推进到 epoch3619，近 5 epoch 为 61.39 s/epoch，动态 ETA 2026-09-10 21:01。`hjz` 在 GPU6 的后加入 PID `2348137` 仍占约 7.5 GiB；GPU7 的旧 eval PID 已退出，后续同用户 PID `2868101` 又在该卡启动并占约 7.2 GiB，使实时空闲显存变为约 3.7/4.0 GiB。两卡仍为 100% utilization、71°C，HW/SW thermal slowdown 均 Not Active，活动 checkpoint 闭集 **4/4 PASS**，未见 OOM/NCCL/NaN/traceback。因我方先占卡且训练连续，不迁移或终止任何进程；同时继续禁止在 GPU6/7 增加任务，将两卡均按中等突发 OOM 风险监督。

22:18 新一轮活动恢复点审计继续 **4/4 PASS**：sim400、main grasp-part seed2、main colored grasp-part seed2、main RGB seed1 的 checkpoint meta epoch 分别为 3659/209/1139/939，global step 分别为 366000/21000/114000/94000；最大 checkpoint age 628.6 秒，size/step/path/freshness/唯一 writer 全部通过。sim400 独立速度心跳进一步到 epoch3666，近 5 epoch 61.88 s/epoch、ETA 2026-09-10 21:13，GPU6/7 约 70°C 且 HW/SW slowdown 均 Not Active；日志仍无 OOM/NCCL/NaN/traceback。既定等待项继续不抢卡：paired grasp 等 sim400 receipt，main colored grasp seed1 等 232 GPU1/3 外部进程完全退出。

22:20–22:30 230 根盘发生一次 686,305,280-byte 台阶下降，捕获快照为 `logs/training-supervision-0908/root_space_steps_230/snapshot_20260909_222008_step_drop.txt`（SHA-256 `90a2f030a10c09b471af0b10d5023c6ca64aa996be21626eb937fe92f53a6213`）。22:30 available 为 10,690,392,064 bytes，低于独立监控的 10 GiB 提前告警线，但仍比训练 lane 的 8 GiB 启动硬门高约 2.10 GB；因此当前是预警，不等同于启动门失败。用户授权删除的旧 med LMDB 已于 09-06 清理并释放 163,288,641,536 bytes，09-09 又已将本用户编辑器目录安全迁至 `/data` 并释放 4,305,481,728 allocated bytes；本轮只读检查没有发现新的本用户大文件可安全删除，剩余显著占用主要是系统日志或其他用户数据，未越权清理。每分钟台阶捕获和 10-GiB 告警继续运行；若降至 8 GiB 以下，230 的待启动 successor 必须保持等待。

22:29 修正 232 显存监督输出的一处标签歧义：旧版 `latest.tsv` 把全机最小 free memory 状态复制到每张 GPU 行，导致 GPU0–3 即使各有 14–16 GiB free 仍被标成 `<1 GiB`。只读监控脚本现按每卡 free MiB 独立分类，同时在 history 中保留全机 `node_memory_state`；`bash -n` PASS，SHA-256 `fa06f40ea257615caa519029a0c07ed4896aacc775c5d2d334c225600ddc1795`，仅精确重启监控 tmux，未触碰训练。首个修正快照：GPU0–3 为 `headroom_ok`，GPU4/6/7 低于 1 GiB，GPU5 为 1.2 GiB warning；正在 GPU4–7 运行的三组本实验训练仍存在较高共存 OOM 风险，但进程、checkpoint 与 finite-loss 门均正常，继续不加新任务、不覆盖或终止后来加入的 `dxz` AI2THOR 进程。

22:32–22:34 实时复核显示三组 main active W&B 均继续推进且 audit PASS：grasp-part seed2 epoch230、38.92 s/epoch、ETA 09-11 04:28；colored grasp-part seed2 epoch1157、44.76 s/epoch、ETA 09-10 21:26；RGB seed1 epoch967、37.66 s/epoch、ETA 09-10 19:48。sim400 远端日志已推进到 epoch3682，最近连续 epoch 约 61.5–62.2 s/epoch，估算剩余约 22.6 小时、ETA 09-10 21:10 左右；GPU6/7 实时余量 3718/3996 MiB、100% utilization、68°C，错误扫描未见 OOM/NCCL/NaN/traceback。启动顺序再次由 `/proc` 核实：本实验 rank 于 09-07 15:18 启动，`hjz` 的 GPU6/GPU7 进程分别于 09-09 16:12 与 21:29 后加入；本实验没有覆盖先占卡者，但两卡当前按中等突发 OOM 风险继续监督且不再叠加任务。

22:38 活动 NAS 恢复点闭集再次 **4/4 PASS**：sim400、main grasp-part seed2、main colored grasp-part seed2、main RGB seed1 的 checkpoint meta epoch 为 3679/239/1159/969，最大 checkpoint age 589.0 秒；四项 size、path、step/epoch、freshness 与唯一 writer 全部通过。sim400 完成后的 paired grasp 接力脚本也重新核对为 fail-closed：必须连续 12 次（每次间隔 5 秒）确认 GPU6/7 都无 compute PID 且 used memory <1 GiB，才允许建立 reservation；因此若届时 `hjz` 仍共卡，后继会等待而不会覆盖或叠加造成 OOM。

22:42–22:45 三节点活动训练进程和最近 20 分钟日志再次只读实扫：232、236、240 的目标 rank 均存活，未检出 CUDA OOM、NCCL error/failure、traceback 或 NaN loss。232 GPU4 的 60 秒监控曾单点记录 HW thermal slowdown=`Active`；立即对 GPU4–7 做 5×2 秒复采，GPU4 仅 1/5 样本 Active，SM clock 始终约 2700 MHz，其余三卡 0/5，利用率正常计算点为 95%–100%，判定为间歇标志而非持续降频。由于 GPU4/6/7 free memory 仍不足 1 GiB、GPU5 约 1.15 GiB，OOM 风险评级不下调；保持现有训练、不叠加任务。同期主实验训练→FB eval 闭集与 joint 跨模拟器闭集均重跑 PASS，后者仍精确为 16 verified / 1 waiting。

22:54 230 根盘监控又捕获一次 217,255,936-byte 台阶下降，自动保存快照 `snapshot_20260909_225423_step_drop.txt`（SHA-256 `f1f339c441fe49d351a96727319b45399a58e3730152f734077730231ca8daae`）；捕获后空间部分回升，22:55 available 为 10,584,748,032 bytes。该值仍低于 10 GiB提前告警线、但高于 8 GiB训练启动硬门约 2.0 GB；230 当前本来也因目标 GPU 对被外部进程占用而不会启动。继续每分钟记录，不删除系统日志或他人文件；真正跌破 8 GiB 时 lane 会在 reservation 前 fail-closed。

22:57–22:59 直接从三个节点的活动日志抽取最新 timing：main colored grasp-part seed2 / RGB seed1 / grasp-part seed2 已分别推进到 epoch1193/1009/271，最近一轮 44.35/37.29/38.28 秒，三份近 2.5 MB 日志均无 OOM/NCCL/traceback/NaN 命中。sim400 推进到 epoch3706；240 GPU6 上后加入的 `hjz` PID2348137 已退出，GPU7 的 PID2868101 仍占约 7.26 GiB，故显存余量改善为 11,251/3,996 MiB。训练 rank PID 未变，最近三轮耗时 55.81/54.13/54.40 秒，说明吞吐开始恢复但样本窗口尚短；继续每轮监督，暂不迁移或重启。

22:58 最新活动 checkpoint 审计继续 **4/4 PASS**：sim400 / main grasp-part seed2 / main colored grasp-part seed2 / main RGB seed1 的 meta epoch 为 3699/269/1189/1009，最大 age 542.6 秒；四项均为唯一 fresh writer 且 step/epoch、size、path 正确。22:59 的 230 根盘 available 回升为 10,761,871,360 bytes，重新高于 10 GiB告警阈值但仍处 warning 区；8 GiB启动硬门与 GPU 空闲门保持不变。

23:01 对 sim400 的 GPU6 共租户退出后窗口继续取样到 6 个完整 epoch：3704–3709 分别耗时 55.81/54.13/54.40/54.22/54.50/54.86 秒，均明显快于此前约 62 秒且 optimizer throughput 为 1.80–1.85 step/s。GPU6 仅本实验 rank、free 11,251 MiB；GPU7 仍叠加 `hjz` PID2868101、free 3,996 MiB。以剩余 1,290 epoch 估算，当前中心 ETA 约 09-10 18:40；考虑 GPU7 外部负载变化，继续把 21:10 作为保守上界，不用当前改善触发重启或迁移。

23:03–23:06 新一轮在线状态交叉验证通过：main grasp-part seed2 / colored grasp-part seed2 / RGB seed1 的 W&B epoch 为 279/1200/1017，速度 38.85/44.76/37.66 s/epoch，三项均 running/audit PASS；real-sim W&B 随后更新 sim400 至 epoch3713、optimizer throughput 1.837 step/s、`pass=true`，与直接日志的提速窗口一致。等待 lane 的实时 owner/PID 复核仍无完整空闲双卡对，所有 `stable_samples=0`，未建立 reservation 或重复 run。

23:11–23:12 再次以 GPU UUID→PID→owner 和 `/proc` 启动时间核对 240 GPU6/7：我方 sim400 rank `841866/841867` 均于 09-07 15:18:14 启动，明确早于 `hjz` 在 GPU7 的训练 PID `2868101`（09-09 21:29:04，约 7.26 GiB）和 GPU6 的评估 PID `3003343`（22:55:55，约 688 MiB），因此不存在本实验覆盖他人先占卡的情况。GPU6/7 实时剩余约 10.56/4.00 GiB：GPU6 OOM 风险低，GPU7 对突发显存增长的风险偏高，但当前两 rank 持续满载、无 OOM/NCCL/NaN/traceback，最新恢复点闭集仍 **4/4 PASS**。sim400 已到 epoch3721，近 5 epoch `54.42 s/epoch`，动态 ETA 约 09-10 18:31。继续不向该卡对追加任务、不终止 `hjz`；后继 paired grasp-part 仍必须等 GPU6/7 连续空闲门通过才能启动。

23:16–23:20 主动重跑 NAS 恢复点闭集仍 **4/4 PASS**，meta epoch 已到 sim400/main grasp-part seed2/main colored grasp-part seed2/main RGB seed1=`3719/299/1209/1029`，大小、step/epoch、路径、freshness 和唯一 writer 全部通过。随后 W&B 新周期更新三条 main active 为 epoch `303/1221/1043`，速度 `38.83/44.76/37.65 s/epoch`，均 running/audit PASS；sim400 直接心跳至 epoch3728，近 5 epoch `54.60 s/epoch`、动态 ETA 约 09-10 18:36。所有接力 tmux 已按实时 pane 复核：运行与等待项都有心跳，已完成的 cleanup 会话均为 exit 0 终态；230 GPU1/2、GPU4/5，232 GPU1/3 与 236 GPU0/1 等待 lane 均因外部 compute PID 保持 `stable_samples=0`，未占卡、未重复启动。232 GPU4–7 仍只剩约 0.83–1.01 GiB，故继续保持现有 rank 而不叠加任务。

23:26–23:27 240 GPU6 出现显存台阶增长；UUID→PID 复核证明不是新的本实验进程，而是 `hjz` 于 22:55:55 后加入的同一 eval PID `3003343` 从初始约 688 MiB 扩张到约 6.71 GiB。此时 GPU6/7 上仍分别是我方早于 09-07 启动的 sim400 rank，叠加 `hjz` 的 PID `3003343/2868101`；实时剩余显存降至 `4542/3968 MiB`，两卡均按中高突发 OOM 风险监督。sim400 仍 99%–100% utilization、HW/SW thermal slowdown 未激活，W&B epoch3729 / 1.848 optimizer step/s / audit PASS，直接心跳至 epoch3736，近 5 epoch 约 55.77 s，活动 checkpoint 闭集仍 **4/4 PASS**。不终止后加的他人进程，也不再向 GPU6/7 追加任务；如我方 rank 失效，只从最新已审计 rolling checkpoint 精确恢复。

23:29–23:31 对四条 active 做跨节点直接复核。sim400 的 GPU6 后加 eval 保持 6.71 GiB，GPU7 后加训练保持 7.29 GiB；我方 rank 均为 `R`状态，最新 epoch3736–3739 约 60.15–61.27 s，如该共租持续，中心 ETA 约 09-10 20:40，不再沿用扩容前的 18:30 点估计。232 上 main RGB seed1 到 epoch1061，近三轮约 37.2 s；main colored grasp-part seed2 到 epoch1236，近三轮约 44.7–44.9 s。GPU4–7 的 5×2 秒采样中正常计算点均为 96%–99%，GPU4/GPU7 各仅 1/5 瞬时 HW thermal flag，时钟随后恢复且 epoch 连续，不判为持续节流。236 main grasp-part seed2 到 epoch323，近三轮约 38.3 s，GPU2/3 各余 7.27 GiB、98%–100%、无 thermal flag。三节点最新日志均无 OOM/NCCL/traceback/NaN，活动 checkpoint 审计再次 **4/4 PASS**。

23:35–23:36 W&B 新周期将 main grasp-part seed2 / colored grasp-part seed2 / RGB seed1 更新到 epoch `328/1242/1068`，速度 `38.80/44.76/37.64 s/epoch`，ETA 分别约 09-11 04:23、09-10 21:26、09-10 19:47，三项均 running/audit PASS。主动恢复点审计随后取到 meta epoch `3739/329/1239/1069`，仍 **4/4 PASS**。sim400 60 秒监控到 epoch3745，近 5 epoch `60.19 s`、ETA 09-10 20:34。230 根盘 available `10,751,504,384` bytes，只比 10 GiB 提前预警线高约 14.1 MB，但仍比 8 GiB 训练启动硬门高约 2.16 GB；当前 230 successor 同时受外部 GPU PID 阻塞，故不会启动。根盘监控继续每分钟采样，不删除系统或他人文件。

23:37 230 根盘监控捕获到新的 `378,732,544`-byte 台阶下降，available 降为 `10,372,771,840` bytes：现已低于 10 GiB 提前预警线，但仍比 8 GiB 训练启动硬门高约 1.78 GB。捕获快照 `logs/training-supervision-0908/root_space_steps_230/snapshot_20260909_233739_step_drop.txt`，SHA-256 `10786f60a27ea8747c8c29b499879b7d0cfc2f586fd3b65e154663b9a306fd7d`。快照中 `/home/hy` 仅约 258 MB，显著根盘占用仍来自 `/var`、`/tmp` 及其他 owner；未发现可继续安全删除的本用户旧 med 数据。因此不越权删除系统日志或他人数据；230 两条 waiting lane 继续必须同时通过实时根盘硬门和双卡空闲门才能启动。

23:39–23:41 后续复核显示 sim400 到 epoch3750，近三轮约 59.8–60.3 s，GPU6/7 后加 PID 及显存保持稳定，无 OOM/NCCL/NaN/traceback；恢复点闭集仍 **4/4 PASS**。232 GPU5 单点 HW thermal flag 经 5×2 秒定点复采为 **0/5 复现**，五个样本均 98%–99% utilization、2715–2745 MHz、72–75 °C；对应 RGB 训练连续到 epoch1078、约 37.2–37.5 s/轮且无错，故判为瞬时标志而非持续节流。230 GPU5 的 waiting 快照中新 PID `3175335` 已确认为用户 `ch` 于 23:36:58 启动的 `hold_gpus.py --gpus 5,6`；GPU4 仍为其 18:58 启动的 PID `2509028`。因此 RGB seed2 的 GPU4/5 lane 保持 `stable_samples=0`，不覆盖对方。根盘实时 available 约 `10,369,773,568` bytes，继续 warning 但未跌破 8 GiB 硬门。

23:44–23:51 训练资源实时表已用当前权威状态刷新，不再沿用 22:47–23:01 的旧数值。W&B 新周期将 main grasp-part seed2 / colored grasp-part seed2 / RGB seed1 更新为 epoch `353/1263/1093`，速度 `38.77/44.75/37.64 s/epoch`，三项 running/audit PASS。同期直接日志的 RGB / colored grasp-part heartbeat 已到 epoch1091/1261；sim400 到 epoch3760，近 5 epoch `60.30 s`、ETA 09-10 20:36。主动 checkpoint 审计对四项取到 meta epoch `3759/349/1259/1089`，再次 **4/4 PASS**。表内同步更新了 sim400 后加共租户、实时显存/ETA、230 根盘门、三条 main active 和 paired grasp 接力条件；未改动任何远程仓库或训练进程。

23:55–23:58 再次直接核验 240 GPU6/7 的进程启动顺序与 OOM 风险：我方 sim400 rank `841866/841867` 均于 09-07 15:18:14 启动；用户 `hjz` 的 GPU7 训练 PID `2868101` 于 09-09 21:29:04 启动，GPU6 评估 PID `3003343` 于 22:55:55 启动，均晚于我方，因此 sim400 没有覆盖他人先占卡。当前我方每卡约占 12.94 GiB，`hjz` 分别占 6.71/7.29 GiB，GPU6/7 空闲约 `4542/3966 MiB`；两卡 100% utilization、约 67–70°C，内核和训练日志均无 OOM/Xid/NCCL/NaN/traceback。风险维持中等偏高但当前稳定：不终止 `hjz`、不再向该卡对叠加任务；若 rank 失效，仅从已审计 rolling checkpoint 精确恢复。sim400 已到 epoch3767，近 5 epoch `60.33 s/epoch`，动态 ETA 09-10 20:37；现有显存、速度、热状态与 checkpoint 监控持续运行。

09-10 00:00–00:07 跨日监督确认四条 active 的 tmux pane 均实时处于当前 optimizer step，训练 loss finite；00:06 W&B 原子快照把 main grasp-part seed2 / colored grasp-part seed2 / RGB seed1 更新到 epoch `377/1284/1118`，速度 `38.74/44.75/37.64 s/epoch`，ETA 分别为 09-11 04:20、09-10 21:26、09-10 19:47，三项 running/audit PASS。sim400 的 W&B 同期为 epoch3775 / step377600 / `1.672 optimizer step/s`，直接 60 秒监控为近 5 epoch `59.98 s/epoch`、ETA 09-10 20:29；GPU6/7 仍余 `4542/3966 MiB`，未再叠加任务。00:07 主动恢复点闭集继续 **4/4 PASS**，meta epoch 为 `3769/379/1279/1119`，最大 checkpoint age 618.5 秒。总控实时快照还直接证明 paired grasp 后继 supervisor `rr_joint0907_resume_supervisor_rgbd_grasp_part_r218` 为 `pane_dead=0`；它会先等 sim400 completion receipt，再要求 GPU6/7 连续 12×5 秒无 compute PID且 used memory <1 GiB，因此不会在 `hjz` 仍占卡时误启动。232 GPU1/3、230 和 236 的其他等待 lane 也仍为 `stable_samples=0`，未抢卡；远程仓库保持未改动。

00:08–00:11 对总控显示为 dead 的旧 `rr_main0908_lane_230_gpu07_rgb_seed2_after_colored_gp_r218` 做了接力所有权复核：该 GPU0/7 入口已经有意退休，不是待修复的活动 supervisor；权威后继为仍 `pane_dead=0` 的 `rr_main0908_lane_230_gpu45_skill_only_r218`。对应 lane 日志明确登记 queue=`2026090702:rgbd_skill 2026090702:rgb`，前项 `rgbd_skill` completion receipt 已通过，当前正在等待同卡对启动 `rgb` seed2。00:10 的实时快照为 GPU4 PID `2509028`、GPU5 PID `3175335`，均属后加入的外部占用，因此 `stable_samples=0`，没有覆盖或重复启动。同期 main RGB-D seed1 的 230 GPU1/2、grasp-part seed1 的 236 GPU0/1、colored grasp-part seed1 的 232 GPU1/3 也分别以当前 PID 快照持续心跳且 `stable_samples=0`；四条 waiting lane 均有人监管，只缺安全空闲卡对而非丢失接力。sim400 心跳继续推进到 epoch3778、约 `60.04 s/epoch`，活动 checkpoint 闭集仍 **4/4 PASS**。

00:33–00:34 对三条 active main 的 W&B 记录做指标级而非仅状态级审计，结果全部 PASS。grasp-part seed2 / colored grasp-part seed2 / RGB seed1 的最近 **200/200** 个 `epoch_loss`、`train_bc_loss`、`train_grad_norm`、`throughput/optimizer_steps_per_second` 均为 finite，最新吞吐分别为 `2.609/2.238/2.696 optimizer step/s`；各自现有 4/13/11 个测试采样点的 train/val action MSE 与 test loss 也全部 finite。最新 train loss 为 `0.00759/0.00248/0.00305`，grad norm 为 `0.0497/0.0427/0.0450`；因此远端 W&B 确实持续记录完整训练与测试曲线，不是只有 epoch/test-only 心跳。对应 run `16006007/e6d1d9d1/f80e90e2` 均仍 `running`、config/history audit PASS；未修改训练或远程仓库。

01:01–01:02 继续从真实 tmux pane、lane heartbeat、W&B 与 NAS checkpoint 交叉监督。sim400 直接推进到 epoch3831，近 5 epoch 56.85 s、GPU6/7 余量 4.54/3.97 GiB；三条 main 的直接 heartbeat 分别为 RGB seed1 epoch1206、colored grasp-part seed2 epoch1358、grasp-part seed2 epoch463。00:53 W&B 将三项更新到 1194/1347/451，00:58 活动 checkpoint 对四项取到 meta epoch3829/1199/1349/459，**4/4 PASS**。230 GPU1/2、GPU4/5，232 GPU1/3 与 236 GPU0/1 的真实等待监督器均 `pane_dead=0`，且因外部 PID 保持 `stable_samples=0`，未建立 reservation 或覆盖别人。230 根盘 available `10,296,123,392` bytes，仍高于 8 GiB启动硬门；joint payload 闭集仍仅为 240 上 paired grasp 所需 **3 个 `data.mdb` / 109,792,104,448 bytes**，有唯一 resume/cleanup owner 保护。

01:04–01:06 进一步绕过汇总文件，从 232/236/240 活动进程的实际 run root 直接读取训练日志。sim400 / main RGB seed1 / main colored grasp-part seed2 / main grasp-part seed2 的最新 epoch 分别为 `3836/1213/1364/472`，optimizer throughput 为 `1.756/2.693/2.254/2.614 step/s`；最近约 3 MB 日志中 `CUDA out of memory`、`OutOfMemoryError`、NCCL error/failure、traceback 与非有限 train loss 的命中均为 0。对应 data-wait fraction 约 `1.18%/1.54%/1.78%/2.67%`，说明四项当前均由有效计算持续推进，未出现 LMDB/NAS I/O 阻塞。所有核验均为只读，未改进程、batch、配置或远程仓库。

01:08–01:10 新一轮权威在线审计继续闭合。main grasp-part seed2 / colored grasp-part seed2 / RGB seed1 的 W&B epoch 更新为 `476/1369/1219`，速度 `38.68/44.74/37.62 s/epoch`，三项均 running、config/history audit PASS；对应直接 lane heartbeat 已到 `477/1364/1221`。活动 checkpoint 审计取到 sim400 / grasp-part / colored grasp-part / RGB meta epoch `3839/469/1359/1209`，再次 **4/4 PASS**。sim400 60 秒监控到 epoch3841、近 5 epoch 57.01 s、短窗 ETA 19:31，GPU6/7 余量仍为 4.54/3.97 GiB；共享负载未继续扩张，故保持现有训练，不新增卡、不重启。

01:11–01:12 共享显存快照出现有利但不足以启动新任务的变化：232 上部分 `dxz` AI2THOR 进程退出后，active GPU4/5/6 的 free memory 回升到约 `2.48/2.54/2.41 GiB`，GPU7 仍仅约 `0.84 GiB`；RGB seed1 风险下降，colored grasp-part seed2 仍由 GPU7 的低余量约束，两项 rank 均为 98%–99% utilization 且 epoch 继续推进。暂停的 colored grasp seed1 所需 GPU1/3 仍有约 9.72/6.73 GiB 外部占用，`stable_samples=0`，不恢复。240 上 `hjz` 的 GPU6 eval 由旧 PID 轮换为 PID3191127、显存仍约 6.71 GiB，GPU7 PID2868101 仍约 7.29 GiB；sim400 共租状态实质不变，5-sample 温度门 GPU6/7 均无 thermal slowdown。所有动态 PID 均按 owner 和实时占用重新识别，没有把共卡误判为空卡。

01:13–01:15 240 GPU7 的同一 `hjz` PID2868101 显存由约 7.29 GiB 增至 7.83 GiB，使该卡 free memory 从约 3.97 GiB 降到 `3.34 GiB`；GPU6 的 `hjz` PID3191127 仍约 6.71 GiB，free memory 4.54 GiB。两卡上我方 rank PID841866/841867 未变化，sim400 从 epoch3844 推进到3845，近 5 epoch约 56.98 s；W&B epoch3836 / step383700 / throughput1.756、finite metrics 与 config audit 均 PASS，最近日志仍无 OOM/Xid/NCCL/NaN/traceback。GPU7 风险随外部显存增长上调，但仍高于 2 GiB 临界门；不叠加、不迁移、不终止任何一方，仅继续 60 秒显存/速度和 10-epoch恢复点监督。

01:16–01:18 继续对 GPU7 显存台阶做持续窗口验证：sim400 从 epoch3847 连续推进到3848，近 5 epoch稳定约 56.85–56.90 s，GPU6/7 free memory 保持 4.54/3.34 GiB，没有继续下降；三条 main lane 同期分别推进到 RGB1229、colored grasp-part1378、grasp-part487。01:18 活动恢复点闭集刷新为 **4/4 PASS**，sim400 / grasp-part / colored grasp-part / RGB 的 meta epoch 为 `3849/489/1379/1229`，最大 checkpoint age 319.5 秒。由此确认外部显存增长尚未导致训练或 checkpoint 失效；风险门继续生效，不做抢占或重启。

01:19–01:22 sim400 的后续在线周期继续确认稳定：W&B 更新到 epoch3852 / step385300，optimizer throughput `1.762 step/s`，epoch loss `0.000548`、grad norm `0.02234` 与其余指标均 finite，`all_checks_pass=true`；直接 60 秒心跳到 epoch3853、近 5 epoch 56.90 s、短窗 ETA 19:29。GPU6/7 free memory 继续保持 4.54/3.34 GiB，外部 PID 与显存未再增长。三条 main 的直接 lane heartbeat 同期为 RGB1239、colored grasp-part1385、grasp-part495，均由同一活动 run 继续推进。

01:25–01:26 main 新一轮 W&B 原子快照继续 PASS：grasp-part seed2 / colored grasp-part seed2 / RGB seed1 更新到 epoch `500/1390/1244`，速度为 `38.65/44.74/37.61 s/epoch`，ETA 分别约 09-11 04:16、09-10 21:26、09-10 19:46，三项 config/history 与 running state 均正确。232 active GPU4/5/6 仍各余约 2.4–2.5 GiB，GPU7 约 0.84 GiB，四卡利用率 98%–100%、无当前 thermal flag；显存改善没有造成吞吐异常，也仍不足以叠加新任务。sim400 同期到 epoch3857、57.12 s/epoch，GPU6/7 余量保持 4.54/3.34 GiB。

01:28–01:29 活动恢复点闭集再次 **4/4 PASS**：sim400 / main grasp-part seed2 / main colored grasp-part seed2 / main RGB seed1 的 checkpoint meta epoch 为 `3859/499/1389/1249`，最大 age 404.4 秒，路径、大小、step/epoch、freshness 与唯一 writer 均通过。sim400 直接心跳到 epoch3860、57.08 s/epoch，GPU6/7 free memory 仍为 4.54/3.34 GiB。230 GPU1/2、GPU4/5，236 GPU0/1 和 232 GPU1/3 四个后继卡对均由真实 lane 继续采样且 `stable_samples=0`；230 根盘 available `10,271,686,656` bytes，仍高于 8 GiB硬门。未建新 claim/run，保持当前四条训练。

01:29–01:31 232 上更多 `dxz` 动态进程退出，active GPU6 free memory 回升到约 4.0 GiB，但 GPU7 仍仅约 0.84 GiB。自动单点先在 GPU6 捕获 HW thermal flag；随即对 GPU6/7 做 8×2 秒直接复采，GPU6 为 8/8 `Not Active`，GPU7 仅首样本 Active、后续 7/7 `Not Active`，温度 62–68°C、利用率 95%–100%，时钟恢复到约 2730 MHz，确认不是持续节流。colored grasp-part seed2 心跳继续到 epoch1391，故不重启；GPU7 仍按高 OOM 风险由分钟级监控覆盖。sim400 同期到 epoch3861、57.09 s/epoch，GPU6/7 余量未变化；其余三条 active 也继续推进。

01:33–01:39 延长窗口继续证明低显存卡没有转化成训练故障。sim400 W&B 于 01:36 更新到 epoch3868、throughput `1.750 step/s`、epoch loss `0.000493`、grad norm `0.01929`，全部 finite 且 audit PASS；直接心跳到 epoch3869、57.01 s/epoch，GPU6/7 余量仍为 4.54/3.34 GiB。三条 main 直接推进到 RGB1263、colored grasp-part1405、grasp-part519。01:38 活动 checkpoint 审计再次 **4/4 PASS**，meta epoch 为 sim400/grasp-part/colored grasp-part/RGB=`3869/519/1399/1259`，最大 age 549.5 秒；W&B、直接日志和恢复点三类证据一致。

01:39–01:42 232 的动态外部负载继续缩减：active GPU5 free memory 从约 2.54 GiB 回升到 4.11 GiB，GPU4/6 分别约 2.48/3.98 GiB；GPU7 仍约 0.84 GiB，是当前唯一低于 1 GiB 的活动卡。四卡利用率 97%–99%、无当前 thermal flag，RGB 与 colored grasp-part rank 均持续推进。01:41 main W&B 新周期将 grasp-part seed2 / colored grasp-part seed2 / RGB seed1 更新到 epoch `525/1411/1270`，三项均 running、audit PASS，速度/ETA分别为约 `38.64 s/09-11 04:15`、`44.74 s/09-10 21:26`、`37.61 s/09-10 19:45`。等待卡对仍为 `stable_samples=0`，不把局部 headroom 改善误判为完整空闲卡对。

01:45 再次从 240 的 GPU UUID、compute PID 与 `/proc` 启动时间直接核验共卡先后：本实验 sim400 两条 DDP rank `841866/841867` 均于 09-07 15:18:14 启动；`hjz` 的 GPU7 训练 PID `2868101` 于 09-09 21:29:04 启动，GPU6 当前 eval PID `3191127` 于 09-10 00:54:22 启动，明确均晚于本实验。因此不存在我方覆盖别人先占卡。实时占用为我方每卡约 12.94 GiB，`hjz` 分别约 6.71/7.83 GiB，GPU6/7 尚余 `4542/3424 MiB`，两卡 100% utilization、69/66°C；GPU7 因仅余约 3.34 GiB 被维持为偏高突发 OOM 风险，但当前进程与 epoch 心跳稳定。继续禁止叠加新任务或干预 `hjz`，只在本实验 rank 异常时从最新已审计 checkpoint 精确恢复；paired grasp 后继仍须等待完整双卡连续空闲门。

01:48 下一轮活动 NAS 恢复点审计按期完成并继续 **4/4 PASS**：sim400 / main grasp-part seed2 / main colored grasp-part seed2 / main RGB seed1 的 meta epoch 分别为 `3879/529/1419/1279`，最大 checkpoint age `454.1 s`；四项的路径、大小、step/epoch、freshness 与唯一 writer 均通过。真实 tmux 句柄也同时复核为存活：四条活动训练、sim400 completion/W&B、paired grasp 接力和四个 main 等待 lane 均 `pane_dead=0`；旧 colored-grasp 接力及旧 230 GPU0/7 入口的 dead pane 均为有权威后继的预期终态，不是监督丢失。没有卡对满足连续空闲门，因此本轮未建立新 reservation、未叠加训练。

01:49–01:51 延长速度/显存窗口未发现恶化：sim400 连续推进至 epoch3884，近 5 epoch `57.003 s/epoch`、动态 ETA 约 09-10 19:30；GPU6/7 free memory 稳定为 `4542/3424 MiB`，均 100% utilization、69/68°C，12-sample thermal window 的 HW/SW slowdown 命中均为 0。main RGB seed1 / colored grasp-part seed2 / grasp-part seed2 的直接心跳分别推进到 epoch1284/1418/539。232 GPU5 free memory 进一步回升至 5.68 GiB，但 GPU7 仍只有 863 MiB；230 GPU1/2、GPU4/5，232 GPU1/3 与 236 GPU0/1 四个 waiting lane 的实时 `stable_samples` 均为 0，因此局部余量改善没有触发新 reservation。本轮继续保持四条活动训练，不迁移、不重启、不新增卡。

01:51 sim400 的下一轮 W&B 在线核验也同步到 epoch3883 / step388400，run `d4f94372` 仍为 running，global/per-rank batch、world size、名称、run ID、状态、freshness、finite metrics 与正吞吐门全部 PASS。最新 optimizer throughput 为 `1.7624 step/s`，epoch/train BC loss `0.0005124`、grad norm `0.02141`、train/val action MSE 与 test loss 均 finite；因此 57 秒/epoch 的共享负载状态仍是有效训练，而非进程空转或日志假活。

01:56–01:59 main W&B 与 NAS 恢复点完成下一轮交叉验证。grasp-part seed2 / colored grasp-part seed2 / RGB seed1 的 W&B epoch 更新到 `550/1432/1295`，速度约 `38.62/44.74/37.61 s/epoch`，ETA 分别约 09-11 04:14、09-10 21:26、09-10 19:45；三项均 running、config/history audit PASS，主实验汇总仍为 7 finished、3 running、1 planned-paused、3 waiting-launch，`bad_states=none`。01:58 checkpoint 原子审计取到 sim400 / grasp-part / colored grasp-part / RGB meta epoch `3889/549/1429/1289`，再次 **4/4 PASS**，最大 age 483.5 秒。sim400 随后直接推进到 epoch3892，近 5 epoch `56.871 s`、ETA 19:28，GPU6/7 free memory 仍为 4.54/3.34 GiB。230 根盘 available 约 10.56 GB，继续高于 8 GiB 硬门但尚无完整空闲卡对；本轮不启动新进程。

02:02 绕过本地汇总器，直接从 232/236/240 实际训练目录各读取最近 3 MB `train.log`。main RGB seed1 / colored grasp-part seed2 / grasp-part seed2 / sim400 分别推进到 epoch `1305/1441/560/3896`，最近 optimizer throughput 为 `2.705/2.249/2.622/1.764 step/s`；data-wait fraction 分别仅约 `1.31%/1.85%/2.00%/0.99%`。四份窗口中 `CUDA out of memory`、`OutOfMemoryError`、NCCL error/failure、Traceback 及非有限 epoch/train loss 的命中均为 0，证明当前训练、dataloader 与 LMDB 读取都持续有效。232 GPU1/3 外部占用虽进一步下降，但仍存在 `dxz` compute PID，resume lane 的 `stable_samples=0`，因此继续不恢复、不覆盖对方。

02:05–02:09 240 GPU6 出现一次短暂 free-memory 回升至约 9.9 GiB，但直接 UUID/PID 复核证明只是 `hjz` 的评估进程轮换：旧 PID3191127 退出后，新 PID3309875 于 02:04:58 启动并很快占约 6.71 GiB；我方 PID841866/841867 仍是 09-07 15:18 的原始 rank，GPU7 的 `hjz` PID2868101 也未变。故未把瞬时窗口误判为空卡，未启动任何后继。sim400 W&B 随后更新至 epoch3899 / step390000、throughput `1.7941 step/s`，loss/grad/MSE/test 指标全部 finite、audit PASS；直接速度心跳到 epoch3902，近 5 epoch `56.650 s`、ETA 约 19:24，GPU6/7 free memory 回到 4.54/3.34 GiB。02:08 活动 checkpoint 审计再次 **4/4 PASS**，sim400 / main grasp-part seed2 / colored grasp-part seed2 / RGB seed1 的 meta epoch 为 `3899/569/1449/1309`，最大 age 335.7 秒。

02:10–02:14 main 下一轮 W&B 更新到 grasp-part seed2 / colored grasp-part seed2 / RGB seed1=`574/1454/1321`，速度 `38.61/44.74/37.59 s/epoch`，ETA 约 09-11 04:14、09-10 21:25、09-10 19:45；三项均 running、audit PASS，`bad_states=none`。232 外部负载继续收缩，GPU4–7 free memory 约 `5.60/7.32/3.98/2.41 GiB`，但 colored-grasp seed1 所需 GPU1/3 仍分别存在 `dxz` PID3813205 与多条 AI2THOR PID，lane 在 02:13:47 的实时状态仍为 `stable_samples=0`。230 GPU1/2、GPU4/5 与 236 GPU0/1 同样为 0；因此没有以低 utilization 或较大 free memory 代替“无他人 compute PID”门，所有 successor 均继续等待。sim400 同期至 epoch3907、约 57.06 s/epoch，现有四条训练保持满载。

02:14–02:16 232 GPU5 的分钟快照出现一次 HW thermal slowdown=`Active`，随即直接在该卡执行 8×2 秒复采：仅第 3/8 个样本为 Active，其余 7/8 均 Not Active；全窗 utilization 99%–100%、SM clock 2715–2745 MHz、71–76°C、free memory 恒定 7491 MiB。对应 RGB seed1 心跳在复采期间从 epoch1324 推进到1325，其他 GPU4/6/7 最新状态均无 thermal flag。判定为间歇标志而非持续降频，不重启、不迁移；继续由分钟级监控观察是否形成连续异常。sim400 同期到 epoch3910、约 57.15 s/epoch，GPU6/7 状态无新变化。

02:18 GPU5 瞬时 thermal flag 之后的首轮恢复点审计按期完成，活动 checkpoint 继续 **4/4 PASS**：sim400 / main grasp-part seed2 / colored grasp-part seed2 / RGB seed1 的 meta epoch 分别为 `3909/579/1459/1329`，最大 age 347.7 秒，路径、大小、step/epoch、freshness 与唯一 writer 全部通过。sim400 直接心跳同步到 epoch3912、近 5 epoch `56.977 s`、ETA 约 19:30，GPU6/7 余量仍为 4.54/3.34 GiB。该结果进一步确认间歇热标志没有破坏训练或 checkpoint；维持原进程与既定接力门。

02:21–02:23 sim400 W&B 新周期更新到 epoch3915 / step391600、throughput `1.7566 step/s`，epoch/train BC loss `0.0005051`、grad norm `0.02052`，train/val action MSE 与 test loss 均 finite，所有 run/config/freshness 门 PASS；直接速度心跳到 epoch3916、约 57.05 s/epoch。同期 232 GPU6 分钟快照单点出现 HW thermal flag，立即 8×2 秒复采为 **0/8 Active**，利用率 98%–100%、65–70°C、free memory 恒定 4072 MiB；两次短时 SM clock 下降发生时 thermal reason 仍为 Not Active，随后恢复 2730 MHz。colored grasp-part seed2 心跳继续到 epoch1466，因此不判持续节流、不重启，继续观察。230 根盘 available 约 10.53 GB，仍高于 8 GiB硬门。

02:28–02:30 main W&B 与恢复点再次在同周期闭合。grasp-part seed2 / colored grasp-part seed2 / RGB seed1 更新到 epoch `599/1475/1346`，速度 `38.61/44.74/37.59 s/epoch`，三项 running/audit PASS；活动 checkpoint meta epoch 为 sim400/main 三项=`3919/599/1469/1339`，继续 **4/4 PASS**，最大 age 426.5 秒。sim400 直接到 epoch3924、近 5 epoch `56.761 s`、ETA 约 19:26。另确认 230 根盘于 02:23 发生 `376,692,736`-byte 台阶下降，监控自动保存 `snapshot_20260910_022327_step_drop.txt`（SHA-256 `bad00271e644454661a2f70510eaef452d19785846f9f98bf6538104dc570383`）；02:29 available 为 `10,140,205,056` bytes，低于 10 GiB 提前预警线、但仍高于 8 GiB 启动硬门约 1.55 GB。快照显示 `/home/hy` 仅约 258 MB，主要可见占用为 `/var`、`/tmp` 及 syslog 的约 5.09 GB `auth.log`，未发现新的本用户旧 med 数据；不越权删除系统日志或他人文件，230 successor 继续同时受根盘硬门和外部 GPU PID 门约束。

02:31–02:32 再次直接读取四份远端 `train.log` 的最近 3 MB：main RGB seed1 / colored grasp-part seed2 / grasp-part seed2 / sim400 已到 epoch `1352/1480/605/3927`，optimizer throughput 为 `2.708/2.253/2.611/1.759 step/s`，data-wait fraction 约 `1.46%/1.69%/2.65%/1.11%`；OOM、NCCL error/failure、Traceback 及非有限 loss 命中继续全为 0。232 GPU4–7 free memory 约 `7.17/7.32/3.98/3.97 GiB`，96%–100% utilization、无 thermal flag。230 根盘连续 8 分钟稳定在约 10.14–10.15 GB，未再出现大台阶；四个等待卡对的实时快照仍含外部 PID、`stable_samples=0`。现有四条训练保持原位，无需干预。

02:33–02:34 对 230 根盘风险做速率审计：实时 available `10,135,900,160` bytes，距 8 GiB硬门约 1.55 GB。包含 02:23 一次性 376.7 MB 台阶的最近 17 分钟表观平均约 `-23.5 MB/min`，若机械外推仅约 66 分钟裕量；但台阶后的 9 分钟实际约 `-1.6 MB/min`，对应约 16 小时，因此两者都只作上下界，不能替代硬门。远端直接复核 `/home/hy` 仅 257,576,960 bytes；`auth.log` 为 5,091,019,604 bytes，较 02:23 快照仅增约 0.28 MB，不能解释该台阶。来源仍属于系统/其他 owner 范围，本实验不删除；分钟监控与 lane 的 8 GiB fail-closed 保持启用，若再发生台阶会自动保存快照并阻止启动。

02:37–02:39 sim400 W&B 新周期到 epoch3931 / step393200、throughput `1.7564 step/s`，epoch/train loss `0.0005119`、grad norm `0.02078`，train/val MSE 与 test loss 均 finite，audit PASS；直接心跳到 epoch3933、近 5 epoch `56.895 s`、ETA 约 19:29。02:38 活动 checkpoint 审计继续 **4/4 PASS**：sim400 / main grasp-part seed2 / colored grasp-part seed2 / RGB seed1 的 meta epoch 为 `3929/609/1489/1359`，最大 age 406.7 秒；sim400 meta 落后 W&B 两个 epoch但处于允许窗口且 freshness、step、唯一 writer 全部通过。230 根盘 available 同期约 `10,133,995,520` bytes，台阶后仍为缓慢下降，8 GiB硬门持续生效。

02:40–02:45 main W&B 下一轮更新到 grasp-part seed2 / colored grasp-part seed2 / RGB seed1=`623/1496/1372`，速度 `38.59/44.74/37.58 s/epoch`，ETA 分别约 09-11 04:13、09-10 21:25、09-10 19:44；三项 running、audit PASS，汇总仍为 7 finished / 3 running / 1 planned-paused / 3 waiting-launch，`bad_states=none`。sim400 同期到 epoch3940、近 5 epoch `56.877 s`。232 外部进程进一步退出后 GPU2 已基本空闲、GPU7 free memory 回升至 5.54 GiB，但既定 waiting pair GPU1/3 仍有他人 PID，且用户要求不占新卡，故不重排或叠加。230 根盘从 02:40 到02:44 仅由 10,123,554,816 降至 10,120,396,800 bytes，未出现第二个大台阶，仍处预警而未触发 8 GiB硬门。

02:46–02:49 活动 checkpoint 下一轮继续 **4/4 PASS**：sim400 / main grasp-part seed2 / colored grasp-part seed2 / RGB seed1 的 meta epoch 为 `3939/629/1499/1379`，最大 age 436.4 秒，四项 size/path/step/freshness/唯一 writer 均正常。sim400 心跳到 epoch3944、近 5 epoch `56.839 s`、ETA 约 19:28，GPU6/7 free memory 仍为 4.54/3.34 GiB。232 的外部负载继续自然退出，GPU0/2 已回到基础占用，GPU7 free memory 上升到 7.11 GiB；但 fixed successor pair GPU1/3 仍有外部 compute PID，因此仍不启动、不重排。230 根盘 available 在 10.12 GB 左右小幅波动，未触发硬门。

02:50–02:53 sim400 W&B 新周期更新到 epoch3947 / step394800、throughput `1.7588 step/s`，epoch/train BC loss `0.0005060`、grad norm `0.02025`，train/val MSE 与 test loss 均 finite，run/config/freshness 审计 PASS；直接心跳到 epoch3948、近 5 epoch `56.889 s`、ETA 约 19:29。232 fixed successor pair GPU1/3 仍分别有 PID3813205 与多条 `dxz` PID，02:52:54 的 lane 状态为 `stable_samples=0`；230 GPU1/2、GPU4/5 与236 GPU0/1也仍由外部PID占用。230根盘available为`10,119,131,136` bytes，仍处预警区但高于8 GiB硬门，未发生新大台阶。本轮没有reservation、启动、迁移或重启。

02:54–03:01 活动 checkpoint 与 main W&B 再次先后闭合。02:58 checkpoint 审计为 **4/4 PASS**，sim400 / main grasp-part seed2 / colored grasp-part seed2 / RGB seed1 的 meta epoch=`3949/639/1509/1389`，最大 age 465.8 秒；sim400 直接到 epoch3955、约 56.97 s/epoch。02:59–03:00 main W&B 更新到 `649/1517/1397`，速度约 `38.58/44.74/37.57 s/epoch`，ETA 约09-11 04:12、09-10 21:26、09-10 19:44，三项 running/audit PASS、`bad_states=none`。232 GPU1/3 仍有外部 PID、所有 waiting lane 仍未建立 reservation；230 根盘在 `10.12 GB` 左右小幅波动，未再出现大台阶且仍高于 8 GiB硬门。

03:02–03:07 下游映射审计结果为 main 14/14 与 joint cross-sim 16 verified / 1 waiting，全部 PASS；详细闭集与 SHA 记录在 eval 文档。同期 240 GPU7 的外部任务发生轮换：旧 `hjz` PID2868101 退出后，新 eval PID3416858 于 03:04:37 启动、占约 3132 MiB；因此 03:04 短暂显示的 11,259 MiB free 不是可复用空卡。03:06 直接复核时 GPU7 为我方 PID841867 约12.94 GiB + `hjz` PID3416858约3.13 GiB，free `8124 MiB`；GPU6仍为我方PID841866 + `hjz` PID3309875，free `4542 MiB`。相较此前GPU7仅3.34 GiB余量，当前突发OOM风险显著下降，但两卡仍是sim400既定卡对，不追加任务或干预他人进程；sim400心跳到epoch3962、约56.93 s/epoch。

03:07–03:12 GPU7 新共租 eval 开始持续占用计算后，sim400 的近 5 epoch 速度由约56.7逐步变为 `60.82 s/epoch`，epoch3968的动态 ETA 后移至约20:37；W&B仍为 running/audit PASS，03:08 checkpoint闭集仍 **4/4 PASS**，meta epoch=`3959/659/1529/1409`。这是外部计算争用导致的约7%吞吐下降，不是I/O或训练故障；按“不覆盖别人、无需新卡”约束不终止对方、不迁移或重启。232 GPU6同期单点thermal flag的8×2秒复采仅1/8 Active、SM clock始终2730 MHz，colored grasp-part继续到epoch1533，仍判为间歇标志。230根盘03:09采样曾瞬时降至9,888,509,952 bytes并触发194,801,664-byte step snapshot（SHA-256 `b2a281ec55e82c0d3c5f589a61bb9706dd5b14136a05992c179e60553d8f1b97`），但完整快照和下一分钟均恢复到约10.138 GB，确认是临时写入窗口而非持久占用；8 GiB硬门继续生效。

03:13–03:25 232 GPU1/3 的既定 colored grasp-part seed1 接力在最后一批 `dxz` compute PID 自然退出后，完成 **12/12×5 秒**“无 compute PID、显存占用低于门限”的连续空闲采样；03:14:40 建立 reservation，03:14:41 从原 W&B run `9bcdb552` 与 epoch239 checkpoint 精确续跑，没有抢占或覆盖他人进程。启动后两条 rank 仅占 GPU1/3、各约 17.27 GiB；日志确认 `Continuing run 9bcdb552`、`Loaded weights from run 9bcdb552`，epoch240–250 连续完成且 loss finite，最近约 37.5–40.7 s/epoch，最近 2 MB 无 OOM/NCCL/RuntimeError/Traceback。03:16 W&B 权威表已将该项更新为 `launched/running`；首个异步 rolling checkpoint 于03:19写入训练器自动生成的时间戳续跑目录，meta epoch249/global_step25000。主动重跑活动恢复点审计后 **5/5 PASS**，确认该 checkpoint 路径、大小、step/epoch、freshness 与唯一 writer 均正确。当前共 5 条训练活动，仍不向已有卡对叠加新任务。

03:15–03:22 再次核对 sim400 的共卡先后与即时风险：我方 DDP rank `841866/841867` 于09-07 15:18:14先启动；用户 `hjz` 的当前 GPU7/GPU6 eval PID `3416858/3435472` 分别于09-10 03:04:37/03:15:32后启动，因此本实验没有覆盖对方先占卡。GPU6/7当前分别为我方约12.94 GiB加`hjz`约6.71/3.13 GiB，剩余约`4542/8124 MiB`；短期 OOM 风险可控但仍高于独占状态。保持原训练，不终止他人、不再向这对卡部署任务，并继续实时监控显存、OOM、速度与 checkpoint。

03:23–03:32 常驻监督完成新一轮闭环。230 根盘在03:23出现一次 `731,045,888`-byte 瞬时台阶，available最低约9.37 GB；快照 `snapshot_20260910_032338_step_drop.txt`（SHA-256 `e0286d50ca4bb6d097aece2c114906762b5f03916554204aaab027ec9192122a`）仍显示 `/home/hy` 仅约258 MB，下一分钟空间自动恢复到约10.20 GB，故不删除系统/他人文件，8 GiB启动硬门继续生效。03:28周期性 active checkpoint 审计已自动识别 colored grasp-part seed1 的时间戳续跑目录，稳定为 **5/5 PASS**。03:31 W&B全表将该项更新到epoch264、`38.74 s/epoch`、ETA约09-11 08:58；其余 active main 为 grasp-part seed2 epoch698 / colored grasp-part seed2 epoch1560 / RGB seed1 epoch1448，均`running`且config/history audit PASS。sim400直接速度心跳到epoch3988、近5轮`60.90 s/epoch`、ETA约09-10 20:38，GPU6/7仍余4542/8124 MiB。所有关键训练、W&B、checkpoint、显存/热状态、根盘和接力 supervisor pane 均`dead=0`；等待卡对仍有他人 compute PID、`stable_samples=0`，本轮无新增卡、无抢占、无重复启动。

03:33–03:39 下一监督周期继续闭合。恢复 run `9bcdb552` 的 W&B 独立审计确认最近200/200个 `epoch_loss`、`train_bc_loss`、`train_grad_norm` 和吞吐点均 finite，train/val action MSE 与 test loss 已各有2个 finite 采样点，resolved config全部通过；不是仅有状态心跳。03:37 sim400 W&B 更新到epoch3992、`1.6391 optimizer step/s`，loss/grad/MSE/test指标全部 finite、在线审计PASS；直接心跳到epoch3995、近5轮`60.68 s/epoch`、ETA约20:34。03:38 active checkpoint审计再次 **5/5 PASS**，meta epoch为sim400 / main grasp-part seed2 / colored grasp-part seed1 / colored grasp-part seed2 / RGB seed1=`3989/709/269/1569/1459`。230 GPU1/2、GPU4/5和236 GPU0/1仍因他人PID保持`stable_samples=0`；230根盘约10.18 GB可用，高于8 GiB硬门。继续维持既定任务与接力，不新增卡、不覆盖他人进程。

03:40–03:42 跨 232/236/240 直接按 PID 与 owner 复核活动训练。232 GPU1/3、4/5、6/7 的六条 rank 均属 `hy`，分别对应 colored grasp-part seed1、RGB seed1、colored grasp-part seed2；显存约17.27/16.7–16.9 GiB，进程启动时间与原 run 一致。236 GPU2/3 两条 grasp-part seed2 rank 均属 `hy`、各约16.9 GiB；GPU1 的约19.7 GiB进程属于 `xuyangjinhui`，GPU0虽近空闲但不是完整空闲双卡对，故 seed1 lane 保持等待。240 GPU6/7 仍为我方 sim400 rank加后启动的 `hjz` eval，无新增共享进程。三机合计10条训练 rank 全部仍在既定卡位，未发现 rank 丢失、错误重启或越权占卡。

03:43–03:44 进一步定位并直接读取五份活动 `train.log`。RGB seed1 / colored grasp-part seed1 / colored grasp-part seed2 / grasp-part seed2 / sim400 的最新 epoch 为 `1469/284/1577/718/4000`，最近完整 epoch 耗时约 `37.00/37.81/44.14/38.27/60.93 s`；各自最近约3 MB窗口中 OOM、OutOfMemoryError、NCCL error/failure、RuntimeError、Traceback及非有限 epoch/train loss命中均为0。该证据与W&B和NAS checkpoint一致，确认10条rank确实在做有效optimizer计算，而非仅保留GPU进程或日志假活。

03:47–03:50 main W&B全表更新：grasp-part seed2 / colored grasp-part seed1 / colored grasp-part seed2 / RGB seed1=`722/289/1581/1474`，平均速度约`38.56/38.67/44.72/37.55 s/epoch`，四项均running且audit PASS。03:48 active checkpoint审计继续 **5/5 PASS**，对应meta epoch为sim400/main四项=`3999/719/289/1579/1469`；sim400直接心跳到epoch4004、`60.78 s/epoch`、ETA约20:36。230 GPU5 的外部 PID由旧holder轮换为用户`ch`的PID4112170（03:48:41启动，`hold_gpus.py --gpus 5,6`），GPU2/4也仍为`ch`的holder，GPU1仍为`xuyangjinhui`训练；实时根盘available `10,171,265,024` bytes、`/data`约222.8 GB。两个230 waiting pair继续`stable_samples=0`，没有把PID轮换间隙误判为空闲，也未覆盖或终止对方。

03:50–03:53 数据交付闭集复核继续通过。ModelScope pipeline 常驻状态为 joint/main upload、release、remote verify、sidecar、NAS/4090/PPU cleanup 全部complete，retirement audit alive；joint release的FurnitureBench/ManiSkill/AutoMate RGBD+skill基底分别为600/1050/4950 episodes、251980/125856/27654 frames，均`annotation_source=scripted`且首末帧可解码，远端逐文件hash与manifest一致。main release为FurnitureBench 300 episodes / 125307 frames，同样全帧审计、scripted provenance和hash验证PASS。03:52实时存储清单显示228/230/232/236/238/243/PPU96 joint payload均为zero；仅240保留paired grasp接力必需的3个`data.mdb`、共`109,792,104,448` bytes，并由唯一后继owner保护。由此数据生成、发布与可安全清理范围已完全闭合；未结束的工作仅为使用这些数据的训练和后续eval。

03:52–03:59 sim400 W&B更新至epoch4007、throughput `1.6452 step/s`，epoch/train BC loss、grad norm、train/val action MSE与test loss全部finite，在线审计PASS。03:58活动checkpoint闭集再次 **5/5 PASS**，meta epoch为sim400 / grasp-part seed2 / colored grasp-part seed1 / colored grasp-part seed2 / RGB seed1=`4009/739/299/1589/1489`。直接速度心跳随后到sim400 epoch4014、`60.83 s/epoch`、ETA约20:37；colored grasp-part seed1接力心跳到epoch303。230/236三组等待pair仍各有外部PID、`stable_samples=0`，230根盘available约10.16 GB且高于8 GiB硬门。本轮无异常、无重复启动、无资源冲突。

04:00–04:09 236 GPU0 新出现用户 `zhaohengyang` 的医学训练PID625644（03:59:29启动），显存由约525 MiB增至约1.17 GiB；GPU1仍为`xuyangjinhui`约19.76 GiB，因此GPU0/1 lane持续以“存在他人compute PID”阻断，没有因GPU0初始显存较小而覆盖对方。04:03 main W&B更新到grasp-part seed2 / colored grasp-part seed1 / colored grasp-part seed2 / RGB seed1=`747/314/1603/1499`，速度约`38.56/38.61/44.72/37.55 s/epoch`，四项均running/audit PASS。04:07 sim400 W&B为epoch4021、throughput `1.6468 step/s`、全部train/test指标finite；04:08 active checkpoint继续 **5/5 PASS**，meta epoch=`4019/749/319/1609/1499`。现有任务未迁移、未重启、未新增卡。

04:09–04:11 活动GPU热状态快照全部无HW/SW thermal slowdown；232六条rank利用率97%–99%、每卡free约6.9–7.5 GiB，240 sim400卡对free仍为4.54/8.12 GiB。随后直接读取五份真实日志：RGB seed1 / colored grasp-part seed1 / colored grasp-part seed2 / grasp-part seed2 / sim400最新epoch=`1511/326/1613/759/4026`，最近完整轮耗时约`37.07/37.79/44.27/38.35/60.77 s`；每份最近3 MB窗口的OOM、NCCL、RuntimeError、Traceback和非有限loss命中均为0。训练、显存与温度三类运行态继续一致。

04:18–04:20 下一周期恢复点与W&B再次闭合。active checkpoint为 **5/5 PASS**，meta epoch=`4029/769/339/1619/1519`；main W&B随后更新 grasp-part seed2 / colored grasp-part seed1 / colored grasp-part seed2 / RGB seed1=`772/339/1624/1525`，速度约`38.56/38.55/44.71/37.54 s/epoch`，四项running/audit PASS。sim400直接到epoch4034、`60.78 s/epoch`、ETA约20:37。236 GPU0/1仍分别有`zhaohengyang`和`xuyangjinhui` PID，230两个等待pair也仍由外部holder/训练占用，三项`stable_samples=0`；活动GPU热状态无持续降频，230根盘available约10.14 GB。本轮继续零抢占、零重复启动。

04:22–04:29 sim400 W&B更新到epoch4036、throughput `1.6456 step/s`，全部train/test指标finite、audit PASS。GPU7 的 `hjz` eval由PID3416858轮换为04:23:08启动的PID3562596，轮换重叠时free短暂降至7.16 GiB，旧进程退出后恢复8.12 GiB；我方rank PID841866/841867始终未变，内核无Xid/OOM。04:28 active checkpoint再次 **5/5 PASS**，meta epoch=`4039/779/349/1629/1539`。sim400近5轮速度暂改善至约`57.06 s/epoch`、短窗ETA19:37；共享进程仍在且GPU6显存波动，故只记录为短窗改善，不触发迁移或修改保守调度。04:25后续热窗口GPU4–7均0个thermal active样本，证明GPU5此前单点alert也未持续。

04:34–04:39 速度改善获得第二类独立证据。main W&B更新 grasp-part seed2 / colored grasp-part seed1 / colored grasp-part seed2 / RGB seed1=`796/364/1645/1550`，四项running/audit PASS，速度约`38.56/38.50/44.71/37.53 s/epoch`。sim400 W&B于04:37到epoch4052，throughput由约1.645回升为`1.7572 step/s`（约56.91 s/epoch），全部指标finite、audit PASS；直接5-epoch窗口同步为epoch4054、`57.03 s/epoch`、短窗ETA19:37。04:38 active checkpoint仍 **5/5 PASS**，meta epoch=`4049/799/369/1649/1549`。因此提速并非日志采样假象，但共享负载仍可能轮换，继续保留动态ETA而不迁移。三组waiting pair仍`stable_samples=0`，230根盘available约10.13 GB、高于8 GiB硬门。

04:39–04:42 提速窗口继续由真实日志验证。RGB seed1 / colored grasp-part seed1 / colored grasp-part seed2 / grasp-part seed2 / sim400最新epoch=`1560/374/1654/806/4057`，最近完整轮耗时约`36.94/37.72/44.32/38.45/56.99 s`；每份最近3 MB的OOM、NCCL、RuntimeError、Traceback和非有限loss命中仍全为0。240 GPU4–7后续8-sample热窗口全部无thermal active，sim400 GPU6/7余量约4.9/8.1 GiB。三组waiting pair的外部PID未退出，230根盘available约10.13 GB；继续原位训练与fail-closed接力。

04:48–04:53 本轮三方闭环完成。active checkpoint为 **5/5 PASS**，meta epoch=`4059/819/379/1659/1569`；main W&B更新 grasp-part seed2 / colored grasp-part seed1 / colored grasp-part seed2 / RGB seed1=`821/389/1667/1576`，四项running/audit PASS。sim400 W&B更新到epoch4068、throughput `1.7549 step/s`，全部train/test指标finite；直接心跳到epoch4069、近5轮`57.13 s/epoch`、动态ETA19:38。GPU4–7最新热窗口仍全部0个thermal active样本，GPU6/7余量4.9/8.1 GiB。230/236三组等待pair继续`stable_samples=0`，230根盘available约10.13 GB。本周期无错误、无抢占、无重复启动。

04:54–04:59 再次直接核验五份日志：RGB seed1 / colored grasp-part seed1 / colored grasp-part seed2 / grasp-part seed2 / sim400最新epoch=`1582/395/1672/828/4071`，最近完整轮约`36.83/37.65/44.20/38.31/56.93 s`，最近3 MB错误窗口仍全部为0。04:58 active checkpoint继续 **5/5 PASS**，meta epoch=`4069/829/399/1669/1589`；直接速度心跳到sim400 epoch4076、`57.25 s/epoch`、动态ETA19:40。GPU4–7热窗口仍无thermal active，GPU6/7余量4.9/8.1 GiB。三组waiting pair继续`stable_samples=0`，236 GPU0外部进程约1.27 GiB、GPU1外部训练未退出；230根盘available约10.12 GB、高于8 GiB硬门。

05:06–05:09 周期性状态继续一致。main W&B更新到 grasp-part seed2 / colored grasp-part seed1 / colored grasp-part seed2 / RGB seed1=`846/414/1689/1602`，均running/audit PASS；sim400 W&B到epoch4083、throughput `1.7510 step/s`，所有train/test指标finite、audit PASS。05:08 active checkpoint仍 **5/5 PASS**，meta epoch=`4079/849/409/1689/1599`；直接速度到epoch4086、`57.00 s/epoch`、ETA约19:36。236 GPU0的外部PID已退出但GPU1仍被`xuyangjinhui`占用，pair仍不满足；230两组也继续有外部PID。230根盘available约10.12 GB，未触发硬门。

05:09 资源门复核显示236 GPU0已近空闲（约23 MiB used），但GPU1仍约19.7 GiB且100%利用率、属于`xuyangjinhui`，不能以单卡空闲替代0/1双卡门；230 GPU1/2和4/5仍分别有外部训练/holder。230根盘available短暂回升至约10.23 GB。所有等待lane保持`stable_samples=0`，没有建立reservation或重复启动。

05:15 sim400 资源归属与共享风险复核：240 GPU6/7 的 sim400 审计于 09-07 15:04 启动，随后由我方训练占用；监督记录中 hjz 的外部 DLPМ/LIM `eval.py` 进程最早于 18:39 才出现在同一对 GPU，因此 sim400 先于该外部任务启动。当前外部占用者为 hjz（GPU6 约6.3–6.7 GiB，GPU7 约3.1 GiB），不得终止或覆盖。sim400 仍 100% 利用率，GPU6/7 可用显存约 4902/8124 MiB，速度约57.1 s/epoch，监督器为 `headroom_ok`；近期未见 OOM、CUDA error 或 Xid，但共享显存余量有限，继续禁止在该卡对叠加任务。

05:28 高优先级训练接力：重新审计后确认 230 无完整空闲双卡，236 GPU0 空闲但 GPU1 被 `xuyangjinhui` 占用、GPU2/3 为我方 grasp-part，240 无完整空闲双卡；232 GPU0/2 各约22 MiB且无 compute PID。colored-GP 与 GP+skill 两个 seed 已在 registry 中 `history_verified`，因此使用 232 GPU0/2 启动尚缺的 `rgbd` seed1。远端 tmux=`rr_main0906_seed2026090701_b512_rgbd_gpu02`，W&B=`f0e51eab`，代码=`cc10423b78229de2cc7d89c69d33d61d4aa2c185`，LMDB SHA=`cd41a5e2ad445607a24bfaccb10ce8114eb637917cc5af9ee727ab4c0c4f1e7a`，global batch=512、3000 epoch、100 step/epoch、randomness=low。05:28 已完成 epoch0/1，optimizer steps/s=`2.478/2.616`，loss finite，无 OOM/Traceback；GPU0/2 约16.9 GiB、98%利用率，任务正式运行。

05:32 rgbd seed1 启动后心跳：已推进至 epoch5，optimizer steps/s=`2.615`（约38.3 s/epoch），data-wait fraction=`0.0229`，训练日志无 OOM、Traceback 或非有限 loss；232 GPU0/2 仍仅由该训练 rank 与 reservation 使用。原有 eval watcher 队列保持 `pending=7`，未手动重复触发。

05:42 监督与映射审计修正：由于 rgbd seed1 实际按资源门启动在 232 GPU0/2（而非原排队脚本中的旧 230 GPU1/2），已同步更新 W&B progress、early-history、eval queue 和映射审计的 host 记录；本地 `training_eval_mapping_audit.json` 刷新为 `all_checks_pass=true`，14 个训练条目与 eval 队列一一对应，`rgbd_gp` 仍明确排除。未重启任何训练或占用其他人的 GPU。

05:45 资源复核与接力决策：230 的 GPU0–7 均有外部 compute/holder，且根盘仅约 9.5 GB 可用，暂不作为启动节点；232 的 0/2 为 rgbd seed1、1/3 与 4/5/6/7 均为我方主实验补充训练，八卡全满；236 的 GPU2/3 为我方 grasp-part seed2，GPU1 为 `xuyangjinhui` 外部任务、GPU0 空闲，因缺少无外部进程的完整双卡而继续等待；240 的 GPU6/7 为我方 sim400 与 `hjz` DLPМ/LIM eval 共用，其余也有外部任务。当前没有满足“双卡无外部 compute + 磁盘硬门”的新资源，未启动重复训练；rgbd grasp-part seed1 与 RGB seed2 保持排队，已有训练和监督器继续运行。

05:54 W&B 监督周期确认 `rgbd_colored_gp` 两个 seed 均已完成（epoch 2999、early-history PASS），但其原 230 卡位已被外部 compute/holder 占用，未误判为可接力资源；其余等待条件不变，继续保持 fail-closed。

06:00 扩展检查 228/238/243：228 的 GPU2/4 表面上均无 compute PID，但 `/home` 已满（0 bytes free）、`/data` 仅约 4.2 GB，无法放置本实验 LMDB/checkpoint，故不启动；238 八卡均由 `ybh` 的 wilor 任务占用；243 多卡由外部训练/collector 使用且无完整空闲双卡。扩展节点也未发现可安全接力资源。

06:10 主 W&B 监控进入新一轮审计：`latest.tsv` 仍保留上一轮一致快照，但 `latest.tsv.incoming` 正在生成，审计子进程 CPU 活跃，并非监督器停止；因此不重启监控器、不重复启动训练，等待该轮原子替换完成。

06:11 审计子进程已陆续确认 `rgbd_gp_skill` 两个 seed、`rgbd_skill` 两个 seed、`rgbd` seed2 等历史完成 run 为 finished/epoch2999/all_checks_pass；当前仍在顺序审计其余 run，`latest.tsv` 尚未原子替换。236 GPU1 外部任务仍在，故没有接力启动。

06:12 `wandb_progress/latest.tsv` 已完成本轮原子替换：7 个 run finished、5 个 run running、2 个 run waiting_launch，全部已启动条目的 `audit_pass=true`；当前等待项仍是 `rgbd_grasp_part` seed1 与 RGB seed2。资源门未改变，未启动新训练。

06:25–06:49 为避免继续等待 236 GPU0/1（GPU1 持续被 `xuyangjinhui` 的外部 compute 占用），对 228 做了重新的动态资源审计：GPU2/4 均无 compute PID、利用率 0%，根挂载 `/dev/nvme1n1p3` 为 NVMe、可用 `233,802,747,904` bytes，`MemAvailable` 约 231 GiB；`/home`/`/data` 满盘因此没有使用它们。由 236 直接拉取 `rgbd-grasp-part/furniturebench.lmdb` 到 `/tmp/rr_main_supplement_0906_local_nvme/`，38,270,693,376-byte `data.mdb` 以约 111.05 MB/s 完成（06:26:28–06:31:56，约 5 分 28 秒），目标总目录 38,270,830,245 bytes；目标 SHA-256=`13758e1f90a3ecd1691b9ebb85f32509be5b681acb1a4e5ec6e25b2e735ba7b2`，与生产审计一致，300 episodes/125,307 frames/100 per task。为保持代码合同，另从 236 复制 `rr-code-cc10423` 快照（约 459 MiB）和 ResNet cache（45 MiB）到同一 NVMe；不使用 228 上不同版本 checkout。

同一 run 的两次启动前失败均未进入 optimizer、未作为有效 W&B 结果登记：第一次缺少 `DATA_DIR_PROCESSED`，第二次远程 shell 未引用 Hydra `required_lmdb_attrs` 字典。失败日志保留在 228 的 `training.log`/`training_retry.log`；第三次仅修正环境与 shell quoting 后正式启动：tmux=`rr_main0906_seed2026090701_b512_rgbd_grasp_part_228_gpu24_final`，W&B=`8onl8qsx`（online），代码=`cc10423b78229de2cc7d89c69d33d61d4aa2c185`，GPU=`228:2,4`，LMDB 为上述 SHA，global batch=`512`、3000 epoch、100 step/epoch、randomness=`low`，模型 checkpoint 仍写 NAS `.../training/checkpoints/main_supp_seed2026090701/rgbd_grasp_part`，checkpoint tmp/fallback 写 228 根 NVMe。06:48 已完成 epoch 0 的 100/100 optimizer steps，loss finite、data-wait fraction=`3.20%`、optimizer=`1.70 step/s`，epoch 1 正在推进；两张卡各约 16.94 GiB、100% 利用率，仅见本 run rank。由于 228 首个窗口约 59 s/epoch（含冷启动），先按 47–50 小时全程上界估算，待连续两个完整 epoch 后再更新稳定 ETA；当前仍需 checkpoint freshness/W&B history/无错误窗口监督后才把该 waiting 条目标记为 running。

06:54–06:56 新 run 已连续完成 epoch 1–5，`TRAIN_TIMING` 为约 `55.2–58.0 s/epoch`（epoch 1–5 平均约 56.6 s），data-wait fraction=`1.2–1.8%`，loss 全部 finite，日志无 OOM/NCCL/Traceback/RuntimeError/non-finite；W&B `8onl8qsx` 仍 `running`，summary epoch 已到 5。228 GPU2/4 当前分别约 16.94 GiB、99–100% 利用率、约 2,700/2,655 MHz、63/55°C，compute PID 仅为本 run；这是比 232/236 同配置约 38 s/epoch 更慢的 compute-bound 主机差异（不是 dataloader 等待），不改批准配置、不迁移正在运行的 rank。228 根 NVMe 尚余约 195.0 GB，短期空间安全；GPU1/6 由 `kcheng` 外部进程、GPU3/5 由其他外部进程占用，GPU7 仅单卡空闲，因此 RGB seed2 仍未启动。

07:00 继续核验 228 新 run：epoch 10–12 约 `58.7–59.0 s/epoch`，optimizer=`1.698–1.705 step/s`，data-wait fraction=`1.1–1.4%`，无 OOM/NCCL/Traceback/non-finite；NAS 已成功写入 epoch 9、global_step 1000 的 `actor_chkpt_last.pt`，SHA-256=`b2df9d38f80fea78f52a2b9c133f5e55a27026ed2eb5751bf7634648337c5811`。因此该等待项已具备有效 checkpoint freshness，继续保持 running 登记。

07:06 资源与训练健康复核：232 八卡均为我方训练（rgb seed1 epoch1793、rgbd seed1 epoch151、grasp-part-colored seed1 epoch603、seed2 epoch1850；另有历史已完成进程/会话），236 GPU2/3 为 grasp-part seed2 epoch1032，GPU1 仍是 `xuyangjinhui` 外部任务、GPU0 单卡空闲，228 GPU2/4 为新 grasp-part seed1 epoch16，240 GPU6/7 为 sim400 epoch4208 并与 `hjz` 后起的 eval 共享。230 八卡仍由 `ch`/`xuyangjinhui` 占用且根盘仅约 9.5 GB；228 GPU7 仅单卡空闲，无法满足双卡训练。所有活跃日志近期错误扫描无 OOM、Traceback、RuntimeError 或非有限 loss（仅保留正常 NCCL 初始化行），各任务继续稳定运行；当前唯一未启动的是低优先级 RGB seed2，未因资源不足而强行单卡或覆盖外部任务。

07:10 新一轮直接日志核验显示 active 任务继续前进：232 的 rgb epoch1797、rgbd seed1 epoch155、colored grasp-part seed1 epoch606、seed2 epoch1853；236 grasp-part seed2 epoch1036；228 grasp-part seed1 epoch19；240 sim400 epoch4211。对应最近完整 epoch 约 `37.1/38.2/37.7/44.1/38.2/58.5/56.9 s`，近期错误窗口均为空。228 NAS `actor_chkpt_last.pt` 已更新至 epoch19/global_step2000，SHA-256=`e85776047da3ca4382878dec654a3931e946635a1c1e4ff91cf6b155c9f4d9c2`。补查 238（8 卡均为 `ybh` wilor）与 243（`xyjh` dexmachina/Ray 等多用户任务）均非安全资源；RGB seed2 继续等待，预计最早待 232 GPU4/5 的 RGB seed1 完成后接力。

07:31 sim400 共卡归属与风险复核：我方 sim400 rank（240 GPU6/7，PID 841866/841867）于 09-07 15:18:14 启动；外部用户 `hjz` 的 eval 分别于 09-10 06:34:20、06:50:53、07:18:04 启动，当前与 sim400 共享 GPU6/7，因此 sim400 先占用、不得覆盖或终止对方。当前 GPU6/7 显存约 19.6/16.1 GiB（总 24.6 GiB），余量约 4.95/8.48 GiB；没有立即 OOM，但 GPU6 峰值余量较小，保守判为“可运行、持续监控、禁止叠加新任务”。sim400 日志到 epoch4236，近轮约 56.9–57.3 s/epoch，错误窗口无 OOM/NCCL/Traceback/non-finite。

07:33–07:48 新一轮动态资源与数据闭环：236 GPU0 仅约 23 MiB、无 compute PID；GPU1 为外部用户 `xuyangjinhui` 的 PID2760064（约 19.7 GiB，启动于 09-09 14:08），GPU2/3 为我方 grasp-part seed2，GPU4–7 也有外部任务，故没有可安全拼出的双卡。228 GPU2/4 为我方 grasp-part seed1，GPU6 为 `kcheng`、GPU7 单卡空闲；232 八卡均为我方训练；230、238、240、243 均无新的安全双卡。确认 236 GPU0/1 上旧 grasp-part 等待器的 run root 不存在而 NAS checkpoint 已被 228 接力占用后，精确清理过期 session `rr_main0908_lane_236_gpu01_grasp_part_seed1_after_gp_skill_r218`，未触碰任何训练进程。随后启动 RGB seed2 安全等待器 `rr_main0906_wait_rgb_seed2_236`：目标 LMDB placement 已于 07:47:04 通过，SHA=`cd41a5e2ad445607a24bfaccb10ce8114eb637917cc5af9ee727ab4c0c4f1e7a`；07:47 起持续 `stable_samples=0`（GPU1 外部 PID），尚未创建 W&B 或训练进程，满足 fail-closed 规则。

07:46–07:48 数据发布/退役监控仍为 `joint_upload=complete`、`main_upload=complete`、sidecar/release/remote verify/NAS/4090/PPU96 cleanup 全部 complete；retirement audit `errors=0, remaining=1`，剩余仅受 paired reader 保护的 240 payload，数据生成和上传本身无未完成项。实时训练抽查中 232 RGB epoch1859（约 37.1 s/epoch）、232 RGBD epoch215（约 38.3 s/epoch）、236 grasp-part epoch1096（约 38.1 s/epoch）、240 sim400 epoch4252（约 53.4 s/epoch），错误窗口均无 OOM/NCCL/Traceback/non-finite。

07:49 即时复采：236 GPU0 仍 23 MiB/0%，GPU1 仍为 `xuyangjinhui` PID2760064、19.7 GiB/100%；RGB seed2 等待器持续 `stable_samples=0`，未创建 W&B/训练进程。对 228/232/236/240 最近 30 分钟训练日志做错误扫描，未发现 OOM、CUDA/NCCL、Traceback、RuntimeError 或 non-finite；现有 active ranks 继续推进。保持 RGB seed2 队列，不单卡降配、不抢占外部 GPU。

07:51 资源状态未改变：236 GPU0/1 仍为 `23 MiB + 外部 19.7 GiB`，GPU2/3 我方 grasp-part 继续 99% 利用率；全节点没有出现新的安全双卡。W&B watcher 最新快照为 `launched=12/14`、`finished=7/14`、`bad_states=none`，running 条目继续推进（RGBD epoch212、grasp-part epoch1094、colored-grasp seed1/2 epoch665/1904、RGB epoch1858）。ModelScope/cleanup pipeline 仍全 complete，retirement audit 最新 `errors=0, remaining=1`；RGB seed2 队列保持 live、未越过 GPU gate。

07:54 为避免 236 GPU1 的外部 DexMachina 任务长时间阻塞固定 pair，RGB seed2 调度改为单实例动态队列 `rr_main0906_rgb_seed2_dynamic_236`：按 `0,1`→`2,3` 顺序扫描，只有整对无 compute PID 且显存<1 GiB才调用既有 lane runner；lane 自身仍执行 12 次稳定采样、reservation、LMDB/hash/W&B/config/smoke gate。当前两对分别为外部阻塞与我方 grasp-part，队列只记录 busy，不创建重复 run；脚本 `bash -n` 通过。

07:56 动态队列继续 live：236 `0,1`=`23 MiB + xuyangjinhui 19.7 GiB`，`2,3`=`我方 16.9/16.9 GiB`，两对均 busy。直接日志显示 236 grasp-part seed2 到 epoch1113、约 38.3 s/epoch；240 sim400 到 epoch4264、约 60.1 s/epoch，均持续推进且近期无错误。W&B watcher 当前处于正常 900 秒轮询 sleep（不是失活），最近有效快照仍 `launched=12/14, finished=7/14, bad_states=none`；retirement audit 仍 `errors=0, remaining=1`。

08:10–08:25 RGB seed2 资源接力：236 的 `0,1` 仍被 `xuyangjinhui` 阻塞，故转用新审计出的 228 GPU5/7（无 compute PID、各约 33–36 MiB、NVMe 可用约180 GiB）。RGB LMDB 从 NAS 直传并核对完成，`data.mdb` 38,252,720,128 bytes，SHA-256=`cd41a5e2ad445607a24bfaccb10ce8114eb637917cc5af9ee727ab4c0c4f1e7a`。首次启动在优化器前因 Hydra 相对 `outputs/` 解析到已满的 `/home` 退出（tmux=`rr_main0906_seed2026090702_b512_rgb_gpu57`，exit 1），无 W&B/checkpoint/训练副作用；失败目录已改名归档为 `rgb_preflight_failed_20260910_0822`。已修正启动器在 NVMe `run_root` 下执行并安全重试，当前仍处于双重 SHA 预检阶段，尚未创建训练进程或占用 GPU；预检完成后继续确认首个 optimizer step、W&B online 与 checkpoint freshness。

08:24 sim400 共享卡复核：240 GPU6/7 仍是我方 PID 841866/841867 先启动的训练；`hjz` 的 eval 进程后加入（GPU6 约6.7 GiB、GPU7约3.1 GiB）。当前总显存约19.7/16.1 GiB（24.6 GiB卡），余量约4.9/8.5 GiB；无立即 OOM，但 GPU6 余量偏小，继续只监督、不叠加任务、不终止他人进程。

08:31 RGB seed2 重试通过启动门：tmux=`rr_main0906_seed2026090702_b512_rgb_gpu57`，W&B=`rr_main0906_main_supp_seed2026090702_b512_rgb_228_gpu57`，228 GPU5/7 仅见本 run rank，显存约16.95 GiB/卡、利用率99–100%。已出现 `Job started` 和 epoch0 的完整 optimizer `TRAIN_TIMING`，约41 s/epoch、global 1258 samples/s、data-wait fraction 4.64%，loss/初始化无异常；`.training-started` 已生成。RGB seed2 从 waiting 转为 running，后续继续做稳定速度、W&B history、checkpoint freshness 与错误窗口审计。

08:33–08:40 全节点资源与登记复核：ppu96 仍不可用。228 GPU2/4 为 grasp-part seed1、GPU5/7 为 RGB seed2（两条均为我方）；GPU0/1/3/6 为外部进程或非成对空闲，根 NVMe 尚有约146 GiB。232 八卡均为我方已启动主实验；236 GPU0 为 `zhaohen+` Whisper 训练（约2.5 GiB）、GPU1 为 `xuyangjinhui` DexMachina（约19.7 GiB）、GPU2/3 为我方 grasp-part seed2，故 0–3 当前不存在可安全覆盖的空闲双卡；230、238、243 也分别有外部 compute/holder，240 sim400 与 `hjz` eval 共卡，均不新增任务。统一 W&B 监督器已修正 228 接力路径和 W&B base-36 run ID 识别，当前 14/14 条目均已登记，12/14 审计通过、两条新 run 仍在早期 history 审计重试；无 bad state。

08:41 配置纠偏：W&B 审计发现 RGB seed2 的第一次 228 run（`00759f3d`）实际解析成 `rgbd/dit`/`resnet18_rgbd`，不符合正式 RGB seed1 的 `image/dit`/`vision_encoder=resnet`/`pretrained=false`。该 run 只完成早期 epoch，未作为正式结果使用；已停止精确 tmux、保留日志与 checkpoint 到 `rgb_wrong_config_20260910_0840` 归档目录。已用正式 RGB 命令重启同一 GPU5/7，启动器已固定 `+experiment=image/dit vision_encoder=resnet vision_encoder.pretrained=false`，并恢复 canonical W&B name；当前正在做 LMDB SHA 预检，待首个 optimizer step 后重新审计配置与速度。

08:50 纠偏后 RGB seed2 正式启动：W&B run 使用 canonical name `rr_main0906_main_supp_seed2026090702_b512_rgb`，image/dit 配置已通过进程命令核对；GPU5/7 仅见本 run、各约16.74 GiB/98%。已完成 Job started 与 epoch0 optimizer，约37.9 s/epoch、optimizer 2.646 step/s、data-wait fraction 2.61%，无 OOM/NCCL/Traceback；旧误配置 run 不计入正式结果。W&B 审计器同时放宽为“canonical 名或明确 placement suffix”、并接受已核验的 228 NVMe LMDB 路径，仍保留所有语义 config/hash/数据属性检查。

08:53 纠偏后两条接力 run 的独立 W&B 审计均 PASS：RGB seed2 新 run=`76ba6219`（epoch2，所有 config/train/test checks true），228 grasp-part seed1=`8onl8qsx`（epoch130，所有 config/train checks true）。旧 RGB run=`00759f3d` 保留为错误配置审计记录，不纳入正式 14 项结果；监督器下一周期将自动切换到新 metadata/run ID。

08:56 资源/数据监督闭环：W&B 监督器当前 `14/14 launched, 14/14 audit_passed, 7/14 finished, bad_states=none`。228 正式 RGB seed2 与 grasp-part seed1 进程均存活，近期训练日志无 OOM/NCCL/Traceback；232/236 其余 active ranks 仍在推进。ModelScope pipeline 的 joint/main upload、release、remote verify、NAS/4090/PPU96 cleanup 全部 complete；retirement audit 连续无错误但保留 `remaining=1`，对应唯一受 paired reader 保护的临时 payload，不能误删。所有安全双卡均已分配，无新的空闲双卡可接力，继续监督不抢占。

08:57 直接速度心跳：228 grasp-part seed1 最近约53.3 s/epoch、data-wait约1.4%；228 正式 RGB seed2 最近约36.1 s/epoch、data-wait约1.4%；240 sim400 最近约61.1 s/epoch、data-wait约0.8%，均有 finite loss/test_loss 且错误窗口为空。GPU5/7 的短时利用率采样虽会因 batch 边界显示0%，对应 rank 仍存活、显存约16.7 GiB，未判为掉线。236 GPU0/1 外部任务、GPU2/3我方任务的归属未变化，未启动额外训练。

09:01 接力复核仍无可安全新增任务：228、232、236、240 的我方 rank 均存活；236 GPU0=`zhaohen+` Whisper、GPU1=`xuyangjinhui` DexMachina、GPU2/3=`hy` grasp-part seed2，故用户指定的 0–3 区间仍不能覆盖。230 根盘仅约9.4 GiB可用且 GPU 全有外部进程，238 全卡由 `ybh` 占用，243 为外部多用户任务。W&B watcher session 存活（当前在 15 分钟轮询间隔内），未因 snapshot 时间未更新而重复启动。

09:09 直接 W&B API 与 GPU 复核：14 个 run 当前仍为 7 finished / 7 running；colored-GP、GP、GP+skill 已全部 finished，未出现优先级更高的待启动项。运行中的 epoch 为 rgbd=333、grasp-part seed1/2=`141/1214`、colored grasp-part seed1/2=`787/2008`、RGB seed1/2=`1982/19`。228、232、236、240 显存/进程与上轮一致；236 GPU0/1 仍是外部任务、GPU2/3 是我方任务；没有安全双卡可接力，继续保持原位训练。

09:12 新鲜 W&B API/远端进程复核：active epoch 已推进到 rgbd=336、grasp-part=`143/1217`、colored grasp-part=`790/2011`、RGB=`1985/22`，7 条运行中均有实际进程。228 NVMe 可用约146 GiB；236 根盘可用约277 GiB但 GPU0/1 仍被外部任务、GPU2/3 为我方训练；240 sim400 仍与 `hjz` eval 共卡且 GPU6/7 满载。ModelScope pipeline 最近 summary 仍为 upload/release/verify/cleanup complete，retirement audit `errors=0, remaining=1`，继续不清理受保护 payload。

09:06 新鲜 API/资源复核：14 项仍为 **7 finished / 7 running**，active epoch 为 rgbd=338、grasp-part=`145/1220`、colored grasp-part=`793/2013`、RGB=`1987/24`；均有实际 rank。236 GPU0/1 外部、GPU2/3 我方；228 GPU2/4/5/7 我方训练；240 sim400 与 `hjz` 共卡，未出现可安全复用的完整双卡。数据 pipeline 最新 summary 仍 `joint_upload=complete main_upload=complete`，退役审计 `errors=0 remaining=1`。

09:08 再次直接 API/进程复核：W&B 仍为 7 finished / 7 running，active epoch 继续推进至 rgbd=340、grasp-part=`146/1221`、colored grasp-part=`794/2014`、RGB=`1989/26`。236/228/240 的 GPU owner 与显存占用无变化，没有安全双卡接力窗口；数据退役 reader gate 仍未释放，继续保持不删除、不抢占。

09:10 paired 数据保护原因进一步核验：240 上 `rgbd_grasp_part` 的唯一保护 owner 是 planned-pause/resume 合同（W&B=`b00fdcaf`，暂停 epoch1695，resume checkpoint epoch1689，要求 sim400 完成后以同一 config/data manifest/continue_run_id 恢复），不是失联 reader。paired monitor 进程仍存活；sim400 已推进到 epoch4336/5000，最近约61.1 s/epoch、loss/test_loss finite、data-wait约1.0%。因此 240 的三份 paired grasp LMDB 继续保留，待 sim400 completion 后按唯一 successor gate 恢复并清退。

09:12 训练复核：sim400 已推进至 epoch4337/5000，GPU6/7 仍由我方 rank 与 `hjz` eval 共享、两卡满载；paired monitor 两个进程仍存活。主实验 7 条 active W&B epoch=`346/150/1228/801/2020/1995/33`（rgbd、grasp-part×2、colored grasp-part×2、RGB×2），均 running，无异常；尚未达到 successor 恢复门。

09:14 卡归属与启动先后核验：sim400 两个 rank（`hy` PID 841866/841867）于 2026-09-07 15:18 启动，早于同卡 `hjz` 的三个 diffusion train/eval 进程（最早 2026-09-10 07:18）；因此 sim400 是先占用者，不能覆盖。当前 GPU6/7 分别约 19.7/17.0 GiB 已用，`hjz` 占约 6.7/4.1 GiB，仍有约 4.9/7.5 GiB余量；暂无 OOM，但余量有限且双方满载，继续只监控、不新增进程、不杀其他用户任务。

09:18 资源与训练调度复核：236 的 GPU0 为外部 `zhaohen+` AudioBench、GPU1 为外部 `xuyangjinhui` DexMachina，GPU2/3 为我方 grasp-part seed2；“236 0–3 可用”在当前实时状态下仍没有形成安全双卡窗口，未覆盖任何外部任务。230、232、228、238、243 也没有安全空闲双卡；230 根盘仅约9.4 GiB、228 `/home` 与 `/data` 已满、240 根盘约102 GiB。主补充训练的 14 个 seed/condition 均已登记并已有 rank 或完成状态，当前不重复启动；高优先级 colored-gp/gp/gp+skill 已完成，剩余 rgbd、grasp-part、grasp-part-colored、rgb 继续运行。各 lane watcher 仍在等待/接力监控，不新增进程以避免 OOM。

09:20 sim400 速度心跳：240 日志显示已到 epoch 4347/5000，上一完整 epoch 4346 用时约58.6 s（100 steps，1.68 optimizer step/s，data-wait fraction约1.2%，loss/test_loss finite），按当前速度还需约10.6小时；GPU6/7 仍为我方先启动的 sim400 与 `hjz` 后启动任务共卡，未增加任何进程。主补充训练 lane 日志仍显示剩余任务 rank 存活，继续按优先级等待完成后接力。

09:21 资源复核无释放：236 GPU0/1 仍为外部任务、GPU2/3 为我方 grasp-part，其他 4090 也未形成可安全复用的双卡；未抢占或覆盖任何进程。sim400 已到 epoch 4348/5000，epoch 4347 用时约58.95 s、optimizer约1.76 step/s、data-wait约1.4%，loss/test_loss finite；继续原位训练和速度监控。

09:24 共卡风险复核：sim400 已推进到 epoch 4351/5000，最近完整 epoch 4350 约59.94 s、optimizer约1.65 step/s、data-wait约1.1%，loss/test_loss仍 finite。240 GPU7 新增的约7.7 GiB显存进程确认属于 `hjz` 于09:21启动的 diffusion train，GPU7 总占用约20.6/24.6 GiB、余量约3.9 GiB；GPU6 余量约4.9 GiB。sim400 是先占用者，但不干预后启动的 `hjz` 任务；当前有潜在 OOM 风险，继续密切监测显存峰值，不再增加任何共卡进程。

09:26 训练心跳：sim400 已到 epoch 4353/5000，epoch 4352 用时约60.48 s、optimizer约1.64 step/s、data-wait约1.0%，loss/test_loss finite，按近几 epoch 约60 s/epoch估算剩余约10.8–10.9小时。240 GPU6/7 显存占用与上一轮一致，未发生 OOM 或退出；236 GPU0/1 外部、GPU2/3 我方的归属也未变化，继续不新增、不抢占。

09:27 复核：sim400 rank 仍存活并推进至 epoch 4354/5000，240 GPU6/7 仍满载但无 OOM；236 GPU0/1 外部进程、GPU2/3 我方训练，未形成安全双卡窗口。继续保持现有任务，不重复启动。

09:28 live-handle 轮询：sim400 日志仍在持续写入，当前处于 epoch 4354 后续 batch，GPU6/7 利用率约100%且显存稳定（约19.7/20.6 GiB），未见 OOM、NCCL 或进程退出；继续等待下一 epoch 和 GPU 释放事件。

09:29 接力门复核：sim400 两个 rank 均为 `Rsl` 存活状态，已推进到 epoch 4355/5000；240 的 paired successor monitor 两个进程仍存活，但 sim400 尚未达到完成门，因此不恢复 paired 训练、不释放其受保护数据。GPU6/7 显存和利用率稳定，继续原位监督。

09:30 全局 GPU 扫描：230/232/236/240/228/238/243 均未出现安全空闲双卡；236 GPU0仍为外部 AudioBench、GPU1为外部 DexMachina、GPU2/3为我方训练，240 GPU6/7为sim400与`hjz`共卡。没有符合 batch_train 双卡启动条件的空闲窗口，不启动重复任务；继续等待并保持所有现有 rank。

09:30:38 sim400 心跳：两个 rank 仍为 `Ssl`，日志已推进到 epoch 4357/5000；epoch 4356 用时约60.89 s，optimizer约1.64 step/s，data-wait约1.0%，loss/test_loss finite。GPU6/7 显存稳定、无 OOM，继续保持现有资源分配。

09:31 UUID 映射复核：240 GPU6=`GPU-ee3d…` 实际约19.4 GiB（sim400 12.9 GiB + `hjz` 6.4 GiB），GPU7=`GPU-7cbe…`约20.6 GiB（sim400 12.9 GiB + `hjz` 7.7 GiB）；先前瞬时 `nvidia-smi` 汇总读数存在采样抖动，按 UUID 明细判断两卡均无安全余量。sim400 与 paired monitor 均存活，未触发接力。

09:32 接力复核：sim400 已推进至 epoch 4359/5000，rank 仍为 `Rsl`；GPU7 约20.6 GiB，GPU6 的瞬时汇总下降是 `hjz` 进程切换/采样变化，UUID 明细仍显示 sim400 持有 GPU6，不能作为空卡使用。`hjz` 仍有 train/eval 进程，paired monitor 存活，未达到恢复门。

09:34 live 复核：sim400 已到 epoch 4360/5000，最近 epoch 4359 用时约61.05 s、optimizer约1.69 step/s、data-wait约0.9%，loss/test_loss finite；两 rank 仍为 `Rsl`。GPU6/7 仍分别约18.5/20.6 GiB，未形成可用双卡，继续不抢占、不新增。

09:35 接力准备检查：sim400 仍在运行（两个 `Rsl` rank），当前位于 epoch 4360 后续 batch，GPU6/7 UUID 显存约19.7/20.6 GiB、利用率100%；尚未达到5000 epoch完成门，故不执行 checkpoint 接收、paired 恢复或数据清理。

09:35:06 新心跳：sim400 已推进到 epoch 4361/5000，epoch 4360 用时约60.95 s、optimizer约1.67 step/s、data-wait约1.1%，loss/test_loss finite；两个 rank 仍 `Rsl`，GPU6/7 无 OOM。继续等待完成门。

09:36 live 复核：sim400 已到 epoch 4362/5000，epoch 4361 用时约60.64 s、optimizer约1.67 step/s、data-wait约0.9%，loss/test_loss finite；两个 rank 存活，GPU6/7 约19.7/20.6 GiB，无 OOM。未达到完成门，继续不启动新任务。

09:36:25 再次轮询：sim400 两个 `Rsl` rank 仍存活，当前已进入 epoch 4362 后续 batch；GPU6/7 UUID 显存约19.7/20.6 GiB、利用率100%，没有完成/退出信号，继续等待。

09:37 live 复核：sim400 已到 epoch 4363/5000，epoch 4362 用时约60.42 s、optimizer约1.67 step/s、data-wait约0.9%，loss/test_loss finite；两个 rank 仍 `Rsl`，GPU6/7 无 OOM。继续等待完成门。

09:38 live 复核：sim400 已到 epoch 4364/5000，epoch 4363 用时约60.35 s、optimizer约1.66 step/s、data-wait约0.9%，loss/test_loss finite；两个 rank 仍 `Rsl`，GPU6/7 显存约19.7/20.6 GiB、利用率100%，没有完成信号或 OOM。

09:38:23 复核：sim400 两个 rank 仍为 `Rsl`，当前位于 epoch 4364 后续 batch；GPU6/7 UUID 显存与利用率保持稳定，未出现完成/退出或 OOM，继续等待完成门。

09:39 live 复核：sim400 已到 epoch 4365/5000，epoch 4364 用时约60.30 s、optimizer约1.66 step/s、data-wait约1.0%，loss/test_loss finite；两个 rank 仍 `Rsl`，GPU6/7 约19.7/20.6 GiB、无 OOM。

09:39:35 轮询确认：sim400 两个 rank 仍 `Rsl`，当前在 epoch 4365 后续 batch；GPU6/7 显存/利用率无变化，尚未达到5000 epoch完成门，继续等待。

09:40 live 复核：sim400 已到 epoch 4366/5000，epoch 4365 用时约60.30 s、optimizer约1.66 step/s、data-wait约0.9%，loss/test_loss finite；两个 rank 仍 `Rsl`，GPU6/7 显存约19.7/20.6 GiB，无 OOM或退出。

09:41 live 复核：sim400 已到 epoch 4367/5000，epoch 4366 用时约60.27 s、optimizer约1.66 step/s、data-wait约1.2%，loss/test_loss finite；两个 rank 仍 `Rsl`，GPU6/7 显存稳定，无 OOM。

09:42 live 复核：sim400 已到 epoch 4368/5000，epoch 4367 用时约60.34 s、optimizer约1.66 step/s、data-wait约1.0%，loss/test_loss finite；两个 rank 仍 `Rsl`，GPU6/7 显存约19.7/20.6 GiB，无 OOM。

09:43 live 复核：sim400 已到 epoch 4369/5000，epoch 4368 用时约60.31 s、optimizer约1.67 step/s、data-wait约1.1%，loss/test_loss finite；两个 rank 仍 `Rsl`，GPU6/7 显存稳定，无 OOM或退出。

09:44 live 复核：sim400 两个 rank 仍 `Rsl`，当前在 epoch 4369 后续 batch；GPU6/7 UUID 显存约19.7/20.6 GiB、利用率接近100%，尚未达到完成门。

09:45 live 复核：sim400 已到 epoch 4370/5000，epoch 4369 用时约60.26 s、optimizer约1.68 step/s、data-wait约0.9%，loss/test_loss finite；两个 rank 仍 `Rsl`，GPU6/7 显存稳定，无 OOM。

09:46 live 复核：sim400 已到 epoch 4371/5000，epoch 4370 用时约60.49 s、optimizer约1.67 step/s、data-wait约1.0%，loss/test_loss finite；两个 rank 仍 `Rsl`，GPU6/7 约19.7/20.6 GiB，无 OOM。

09:47 live 复核：sim400 已到 epoch 4373/5000，epoch 4372 用时约60.28 s、optimizer约1.66 step/s、data-wait约1.0%，loss/test_loss finite；rank0短暂 `Ssl`、rank1 `Rsl` 属正常 batch/同步状态，进程均存活，GPU6/7 无 OOM。

09:47:26 轮询确认：sim400 两个 rank 均存活，当前仍在 epoch 4373 后续 batch；GPU6/7 显存与利用率稳定，尚未达到5000 epoch完成门。

09:49 live 复核：sim400 已到 epoch 4374/5000，epoch 4373 用时约60.32 s、optimizer约1.66 step/s、data-wait约1.2%，loss/test_loss finite；两个 rank 仍 `Rsl`，GPU6/7 显存约19.7/20.6 GiB，无 OOM。

09:50 live 复核：sim400 已到 epoch 4375/5000，epoch 4374 用时约60.29 s、optimizer约1.67 step/s、data-wait约0.9%，loss/test_loss finite；两个 rank 仍 `Rsl`，GPU6/7 显存稳定，无 OOM。

09:51 live 复核：sim400 已到 epoch 4376/5000，epoch 4375 用时约60.25 s、optimizer约1.65 step/s、data-wait约1.1%，loss/test_loss finite；两个 rank 仍 `Rsl`，GPU6/7 约19.7/20.6 GiB，无 OOM。

09:52 live 复核：sim400 已到 epoch 4377/5000，epoch 4376 用时约60.35 s、optimizer约1.66 step/s、data-wait约1.0%，loss/test_loss finite；两个 rank 仍 `Rsl`，GPU6/7 显存稳定，无 OOM。

09:53 live 复核：sim400 已到 epoch 4379/5000，epoch 4378 用时约60.34 s、optimizer约1.66 step/s、data-wait约1.2%，loss/test_loss finite；两个 rank 仍 `Rsl`，GPU6/7 显存约19.7/20.6 GiB，无 OOM。

09:54 live 复核：sim400 已到 epoch 4380/5000，epoch 4379 用时约60.32 s、optimizer约1.67 step/s、data-wait约1.0%，loss/test_loss finite；两个 rank 仍 `Rsl`，GPU6/7 显存稳定，无 OOM。

09:55 live 复核：sim400 两个 rank 仍 `Rsl`，当前在 epoch 4380 后续 batch；GPU6/7 UUID 显存约19.7/20.6 GiB、利用率100%，没有完成或退出信号。

09:56 live 复核：sim400 已到 epoch 4381/5000，epoch 4380 用时约60.64 s、optimizer约1.67 step/s、data-wait约0.9%，loss/test_loss finite；两个 rank 仍 `Rsl`，GPU6/7 显存稳定，无 OOM。

09:57 live 复核：sim400 已到 epoch 4382/5000，epoch 4381 用时约60.47 s、optimizer约1.66 step/s、data-wait约0.9%，loss/test_loss finite；两个 rank 仍 `Rsl`，GPU6/7 约19.7/20.6 GiB，无 OOM。

09:53 live 复核：sim400 已到 epoch 4378/5000，epoch 4377 用时约60.33 s、optimizer约1.66 step/s、data-wait约1.1%，loss/test_loss finite；两个 rank 仍 `Rsl`，GPU6/7 显存约19.7/20.6 GiB，无 OOM。

09:58 live 复核：sim400 已到 epoch 4383/5000，epoch 4382 用时约60.41 s、optimizer约1.67 step/s、data-wait约1.0%，loss/test_loss finite；两个 rank 仍 `Rsl`，GPU6/7 显存稳定，无 OOM。

10:00 live 复核：sim400 已到 epoch 4385/5000，epoch 4384 用时约60.27 s、optimizer约1.66 step/s、data-wait约1.0%，loss/test_loss finite；两个 rank 仍 `Rsl`，GPU6/7 约19.7/20.6 GiB，无 OOM。

13:06 长间隔复核：sim400 已推进至 epoch 4570/5000，最近 epoch 4569 用时约60.36 s、optimizer约1.67 step/s、data-wait约1.1%，loss/test_loss finite（当前 test_loss 约0.13，未触发退出）；两个 rank 仍 `Rsl`。GPU6/7 当前约20.2/20.7 GiB，较上午略升但仍未 OOM，余量有限，继续不新增共卡进程；按约60.5 s/epoch估计还需约7.2小时。

13:09 训练总览：real/sim 四组中 `real40`、`real40+sim400`、`real10+sim400` 均已在 2026-09-09 完成 5000 epochs，completion receipt、checkpoint SHA 与 W&B `finished` 均通过；唯一运行中为 `sim400`，当前约 epoch 4572/5000，速度约 60.0 s/epoch，预计 20:15 左右完成。其配置均使用 explicit data path override；sim400 只读 ppu96 下载的 sim LMDB，未回退扫描其他 randomness 数据。sim400 占用 4090_240 GPU6/7，并与外部用户 hjz 进程共租，当前余量约 3.5/4.0 GiB、无 OOM；不再添加共享任务。

13:16 资源复核与接力：4090_230 的 GPU0–7 均有外部 cuphead/dexmachina 或既有占用，且 `/` 仅约 9.4 GiB 可用；4090_232 八张卡均为本实验主补充训练（GPU0/2 `rgbd` seed1、GPU1/3 `rgbd-grasp-part-colored` seed1、GPU4/5 `rgb` seed1、GPU6/7 `rgbd-grasp-part-colored` seed2）；4090_236 GPU0 为外部 AudioBench、GPU1 为外部 Spider、GPU2/3 为本实验 `rgbd-grasp-part` seed2，不能抢占；4090_240 GPU6/7 为 `sim400` 与外部 hjz 共租，余量约 3980/3552 MiB。当前没有安全的双卡空闲组合，不启动重复 run。`rgbd_grasp_part` 的接力 supervisor 锁仍存在，等待 `sim400` completion receipt 后自动申请 240 GPU6/7；直接重启尝试因已有 supervisor lock 返回 73，未强行清锁。

13:25–13:33 sim400 按用户授权暂停：仅向我方 torchrun/rank 进程组发送 SIGTERM，未触碰同卡 `hjz`。最近可恢复 checkpoint 为 epoch=4579、global_step=458000，617,447,510 bytes，SHA-256=`0117d4ab625954de89e872a7dab5f690e84122418d27dff02c6ace79c87b657e`；暂停收据为 `.../receipts/4090_240/sim400/pause.json`，明确 `status=paused`、`checkpoint_verified=true`，不伪造 completion receipt。原 supervisor 因旧 lock/旧 completion gate 未强行清理；已部署新的 240 tmux 等待器 `rr_joint0907_resume_wait_rgbd_grasp_part_gpu67`，接受 pause receipt、复用已验证的 240 三份 LMDB，不重复传输，连续 12 次确认 GPU6/7 空闲后才调用 paired resume runner。当前 GPU6/7 仍分别由 `hjz` PID 4139614/3976413 占用约 7.3/7.7 GiB，等待器稳定运行、未启动 paired，避免 OOM 和覆盖他人任务。

2026-09-11 01:08 最新调度覆盖旧 sim400 接力计划：`sim400` 已按用户新决定取消，禁止任何恢复或新启动；保留 epoch4579 checkpoint 与 hash 作为历史可追溯中断点，NAS receipt 为 `.../receipts/4090_240/sim400/cancelled.json`。236 上会自动恢复 paired grasp 的我方 waiter 已停止，paired checkpoint/data 不删除、不自动启动。当前 4 条主补充 active lane 仍分别稳定运行：228 GPU2/4=`rgbd_grasp_part` seed1，228 GPU5/7=`rgb` seed2，232 GPU0/2=`rgbd` seed1，232 GPU1/3=`rgbd_grasp_part_colored` seed1；其余 9 个 canonical run 已 finished，1 个 `rgbd_grasp_part` seed2 在 epoch1649 暂停。全节点检查未发现我方训练被外部进程挤掉；228/232 active rank 仍存活，236/240/230/238/243 的空闲候选均被外部 owner 或共享任务占用。明早 real-sim 混训设为最高优先级，先使用完全空闲且通过 owner/显存/磁盘 gate 的双卡建立精确 reservation；在没有安全空闲双卡前不抢占、不伪造 hold、不终止他人任务。

2026-09-11 15:07–15:40 主实验补充 `rgbd_grasp_part` seed `2026090702` 完成安全迁移恢复：236→4090_232 直连推送 38,270,693,376-byte FurnitureBench LMDB（约277 MB/s），目标 SHA=`13758e1f90a3ecd1691b9ebb85f32509be5b681acb1a4e5ec6e25b2e735ba7b2`；32-episode validator PASS（96 frames、无 variable shape）。232 GPU0/2 仅有基础 Xorg、无 compute PID，建立我方 exact reservation 后启动；首次因纯数字 W&B ID 被 Hydra 解析为 int，在 optimizer 前 fail-closed，未产生训练步，随后用字符串 override 重试。v2 tmux=`rr_main0906_resume_seed2026090702_b512_rgbd_grasp_part_gpu02_v2`、W&B `16006007` online、代码 `cc10423b78229de2cc7d89c69d33d61d4aa2c185`，保持 batch512/3000×100/low/scripted；15:39 `.training-started` PASS，从 epoch1649 接续 epoch1650，epoch1650/1651 约42.99/38.46 s、2.33/2.60 optimizer step/s，loss finite，GPU0/2约17.3GiB。预计剩余约1350 epoch、约14–17小时；继续监控 W&B、checkpoint、OOM/NCCL 及外部 owner，sim400 已取消且不恢复，paired grasp 暂不自动启动。

2026-09-11 15:45 现场复核：W&B `16006007` 保持 `running` 并推进到 epoch1659；最近 5 个 epoch 约38.3–38.5 s/epoch、约2.61 optimizer step/s，loss finite。232 GPU0/2 各约17.3GiB、99%利用率，只有该恢复任务；W&B `f0e51eab`（main rgbd seed1）与 `76ba6219`（main RGB seed2）已 `finished`，`8onl8qsx`（main grasp-part seed1）仍 `running`。未终止或覆盖任何外部 owner，sim400 继续维持 `cancelled`。

2026-09-11 17:05–17:12 训练登记与评估接力补齐：已对 W&B finished 但缺 completion receipt 的三条主实验补充 run 完成审计登记：`f0e51eab`=`rgbd` seed `2026090701`（232 GPU0/2，checkpoint SHA=`1e4c0ae33cf121b5e4b861fa30db8d7ed7f3926ece865cdc52dbc1a6304d5d59`）、`76ba6219`=`rgb` seed `2026090702`（228 GPU5/7，checkpoint SHA=`7ab1505f0a81e2aa1ade7ab8121745beb443187ac5eaffb315f969d7f66ece31`）、`9bcdb552`=`rgbd_grasp_part_colored` seed `2026090701`（232 GPU1/3 resume，checkpoint SHA=`53ebd5c144244a4fca7161ac4d203074fe5934a763993f99a2cd446e0c5a519c`）；三者均确认 checkpoint epoch2999/global_step300000、batch512、3000×100、low、scripted、W&B online finished，且 receipt `all_checks_pass=true`。main completion receipt 现为 **12/14**，剩余仅 `8onl8qsx`=`rgbd_grasp_part` seed `2026090701`（228 GPU2/4，W&B epoch约2451，约52 s/epoch）与 `16006007`=`rgbd_grasp_part` seed `2026090702`（232 GPU0/2，W&B epoch约1793，约38–39 s/epoch）仍在训练；均有我方 rank 存活，未覆盖外部任务。r218 main FB eval watcher 已接上新 receipt，当前正在重跑/继续 `rgbd` seed `2026090701` one_leg（约15 step/s），随后会串行执行新增 ready checkpoints；注意 17:01 重载 watcher 时中断过同一项刚启动的 one_leg eval，当前为重跑同一 evaluation item，未产生 checkpoint 或训练改动。已新增 232 自动 completion supervisor `rr_main0906_supervise_resume_seed2026090702_rgbd_grasp_part_232_r218`，以及 228 只监控/自然完成后 posthoc 审计的 `rr_main0906_monitor_grasp_part_seed1_228_r218`；sim400 保持 cancelled，paired grasp 不自动恢复。

2026-09-11 17:29 当前资源/状态表已刷新：W&B progress 为 **14/14 launched、14/14 audit_pass、12/14 finished、bad_states=none**；`8onl8qsx` 约 epoch2466、ETA 2026-09-12 00:53，`16006007` 约 epoch1812、ETA 2026-09-12 06:07。training→eval mapping 审计 PASS（快照 `training_eval_mapping_audit_20260911_172903.json`，SHA-256=`598b111229533c48d89cbe4807dd9f94453f14338ed168d73b2b2de7051025e8`）。r218 FB eval 已完成 `rgbd` seed `2026090701` one_leg `0/36` 并自动进入 round_table；继续由单 GPU0 串行执行，不与 joint/cross-sim eval 并发抢锁。

2026-09-11 19:34 资源调度状态：主实验补充训练仍为 **12/14 finished、2/14 running**；running 仅为 `rgbd_grasp_part` seed1/seed2。228 GPU2/4 的 `8onl8qsx` 已到约 epoch2614，最近约52–53 s/epoch，ETA 约 2026-09-12 00:53；232 GPU0/2 的 `16006007` 已到约 epoch2014，最近约38.4 s/epoch，ETA 约 2026-09-12 06:07。两者 loss/timing 正常，无 OOM/Traceback/非有限 loss；`NCCL` grep 命中仅为正常初始化提示。GPU owner 复核显示 228 GPU2/4 和 232 GPU0/2 均为我方 rank，未抢占外部进程；其它高占用卡保持外部 owner。main FB eval 已完成所有 12 个 ready checkpoint，共 36 summary / 1296 rollout，审计 PASS（SHA-256=`aaf51a2cdf91d7b8ed34379a82114b613f2938631568e876dcd74f1bddec0596`），现在仅等待两个 grasp-part training receipt 后自动继续。

2026-09-11 19:39 资源与磁盘复核：两条训练继续 live，228 已推进到 epoch2621（约52–53 s/epoch），232 已推进到 epoch2021（约38.4 s/epoch）；两台 GPU owner 与前次一致，未覆盖外部任务。228 本地 NVMe 可用约138 GiB，232 根盘可用约137 GiB，NAS 可用约18 TiB；当前 checkpoint/eval 接力无磁盘阻塞风险。main FB watcher、两个 completion supervisor/monitor、W&B progress monitor 均 live；joint/cross-sim 队列仍等待唯一 paired grasp 项。

2026-09-11 19:45 训练健康轮询：W&B `8onl8qsx` 仍 running、epoch约2626–2628，最近约52.7 s/epoch；`16006007` 仍 running、epoch约2031–2033，最近约38.5 s/epoch。两台机器的对应 GPU 仍由我方 DDP rank 独占训练卡；未发现 OOM、Traceback、CUDA/NCCL error，`TRAIN_TIMING` 持续写入且 finite。main FB queue 仍 `pending=2`，不提前启动任何新 eval 或训练。

## 2026-09-12 新增最高优先级：ModelScope real-sim 四组重训

用户新增的 real-sim 四组重训覆盖旧 real-sim 结果，数据源为 [ModelScope furniture_bench-one_leg-real_sim_joint_dataset](https://modelscope.cn/datasets/huyue233/furniture_bench-one_leg-real_sim_joint_dataset/files)，当前 campaign 台账为 `logs/real-sim-modelscope-0912/plan.md`。数据集 Git revision 为 `928ff903982823d32370d4b331042894441c5ae0`，`metadata/MANIFEST.txt` 标注 `annotation_source=scripted`、`frame_compression=zstd:1`、native full-frame RGB-D；包含 real40（40 episodes / 32,921 frames）和新的 locked-camera sim400（400 episodes，待下载后以 LMDB metadata 完整核对）。

本轮固定 `+experiment=rgbd/real_ol_cotrain_colored_gp_fullframe`、RGB-D + colored GP、`image_spatial_transform=none`、global batch 256、双卡 DDP、5000×100、W&B online；所有数据均通过显式 `data.data_paths_override`，不会因 `randomness=[low,med]` 扫描额外数据。四组按 `real40+sim400 → real10+sim400 → real40 → sim400` 串行复用同一份本地 LMDB，seed 分别为 `2026091211–2026091214`，checkpoint 统一写 NAS。

资源门：2026-09-12 实测 ppu96 被其他作业占满；4090_230、236、240 的候选卡均有外部 owner/保留进程；4090_232 GPU0、GPU2 无 compute PID、显存约 24 MiB，成为唯一安全双卡槽。未暂停或覆盖外部训练，旧 sim400 仍保持 cancelled。ModelScope Git-LFS 下载正在 NAS `/mnt/nas/datasets_tmp/rr_real_sim_modelscope_0912/source/repo` 续传；完成后按 bytes/SHA、metadata、episode/frame、schema、depth、colored-GP 可见性、full-frame transform、batch=1 和正式 batch optimizer-step 逐级验收，再启动第一组。

13:55 复核：ModelScope LFS 仍在续传，NAS 临时文件约为 real40 6.68/12.42 GB、sim400 7.02/36.96 GB。4090_232 GPU0 已被外部用户 `xuyangj+` 的 residual-RL 占用，GPU2 仍空闲；监督器保持等待，不抢占 GPU0。4090_228、230、236、238、240、243 也未发现可安全组成双卡的空闲槽位，因此暂不迁移或暂停任何外部任务；数据完成后重新扫描，若仍无双卡，仅暂停我方可恢复的低优先级任务并登记 receipt。

## 2026-09-12 训练完成与评估门修正

- **Condition 总数固定为 8**：`rgb`、`rgbd`、`rgbd_skill`、`rgbd_gp`、`rgbd_gp_skill`、`rgbd_colored_gp`、`rgbd_grasp_part`、`rgbd_grasp_part_colored`。此前“7 个”只表示主实验补充中需要新增训练的 7 个 condition；`rgbd_gp` 已有 3 个 seed，故不重复训练。主实验补充实际为 7×2=**14 个新 run**，当前 14/14 completion receipt 与最终 checkpoint 审计通过。
- **Joint formal**：8/8 完成（epoch 2999/step 300000，W&B finished，checkpoint completion audit PASS）。**Joint paired**：6/7 完成；`rgbd_grasp_part` 仍是按旧 sim400 计划暂停的可恢复 run，不应写成“全部完成”，当前没有自动恢复。
- 之前 main eval 的 `pending=2` 不是 checkpoint 不存在：两个 grasp-part run 当时 checkpoint/W&B 已 finished，但 completion receipt 尚未生成，队列按 receipt gate 有意等待。2026-09-12 14:25–14:26 已补齐并通过审计（seed2026090701/0702），receipt 数达到 14/14；main FB eval 队列已接入第一个新增 checkpoint，当前正在执行 36-rollout/task 序列，不能再据此判断为训练未完成。Joint eval 当前 `pending=1` 则是另一件事：它对应被用户取消 sim400 后保留为 paused 的 paired `rgbd_grasp_part`，没有终态 checkpoint，必须等用户重新授权恢复后才进入 eval；每个 eval 仍以 checkpoint gate、summary/image gate 和最终 receipt 为完成标准。
- **资源轮询**：新增 `logs/real-sim-modelscope-0912/tools/poll_all_4090_reserve_pair.sh`，每 30 秒轮询 228/230/232/236/238/240/243 全部 4090，要求同一双卡连续 3 次无 compute PID 且显存 <1 GiB 才写入 reservation。当前无安全双卡：228/230/232/236/238/240/243 均有外部 owner 或多用户进程；不暂停、不覆盖、不借用外部任务。r218 仅运行 VLM eval，不作为训练卡。
- **最高优先级 real-sim ModelScope**：LFS 下载仍在 NAS 续传（最近 real≈11.99/12.42 GB，sim≈12.33/36.96 GB），4090_232 supervisor 保持 fail-closed 等待。出现安全双卡时先建立精确 reservation，再核对 source/target SHA 与 LMDB metadata，随后传输到目标 NVMe、做 full-frame/schema/smoke gate，最后才启动四组 real40+sim400、real10+sim400、real40、sim400；不因等待而抢占外部卡。

14:55 继续监督：main supplement 的新增 FB eval 已通过第一个 `rgbd_grasp_part/seed2026090701/one_leg` summary gate，并开始下一个 entry；main eval watcher 仍存活。Joint eval 的 `pending=1` 保持不变，仍对应暂停的 paired `rgbd_grasp_part`。全节点显存扫描仍无安全双卡；4090_232 GPU2 单卡空闲但 GPU0/其余卡被外部任务占用，不能单卡启动双卡 DDP。ModelScope real 对象已闭合，sim 当前约 14.10/36.96 GB，supervisor 继续等待完整 LFS 和双卡 reservation。

14:59 复核：main eval 当前 round_table 条目仍由 r218 单 GPU0 运行，队列进程树和 evaluator 线程均存活；ModelScope 的 `git-lfs pull` 进程仍在 NAS 上活动，sim400 已推进至约 15.17/36.96 GB，real40 对象完整。全局 4090 watcher 最近连续多轮均记录 `no_safe_pair`，没有建立 reservation，不提前传输或启动 real-sim。

## 2026-09-16 ModelScope latest-data real-sim 重训执行台账

本轮数据门已闭合：real40 v13（40 episodes / 32,921 frames，`data.mdb` SHA-256 `a68d922be9c6b0875ec007e8c2ac2ea7436fa5f82b7c80bf11653d3d07b22ece`）与 sim400 locked-camera v1（400 episodes / 118,290 frames，SHA-256 `ed86d4f7c0b386d8822734ec4b4253bcc05a269d5f2b61797589d1dcad1971b2`）均为 `annotation_source=scripted`、zstd、native 240×320 RGB-D、colored guidance point。两份数据的 schema/depth/可见性/full-frame transform 与 batch1、正式 batch256 optimizer-step gate 均 PASS；训练始终使用 explicit LMDB path override，不会从 `randomness` 枚举额外数据。

| latest 数据设置 | 状态（2026-09-16 19:04） | 节点 / GPU | tmux / checkpoint |
|---|---|---|---|
| real40+sim400，seed 2026091211 | running，epoch 2842/5000，约 3.42 step/s | 4090_230 GPU1,3 | `rr_modelscope0915_real40_sim400_230_dual`；`/mnt/nas/datasets_tmp/rr_real_sim_modelscope_0912/training/checkpoints/real40_sim400/rr_modelscope0912_real40_sim400_b256_seed2026091211` |
| real40，seed 2026091213 | running，epoch 156/5000，约 3.54 step/s | 4090_236 GPU5,7 | `rr_modelscope0916_real40_236_dual`；`/mnt/nas/datasets_tmp/rr_real_sim_modelscope_0912/training/checkpoints/real40/rr_modelscope0912_real40_b256_ws2_seed2026091213_modelscopev13_0916` |
| sim400，seed 2026091214 | running，epoch 64/5000，约 2.45 step/s | 4090_236 GPU0,6 | `rr_modelscope0916_sim400_236_dual`；`/mnt/nas/datasets_tmp/rr_real_sim_modelscope_0912/training/checkpoints/sim400/rr_modelscope0912_sim400_b256_ws2_seed2026091214_modelscopev1_0916` |
| real10+sim400，seed 2026091212 | queued，尚未启动 | 不占 GPU | 等现有 latest-data run 完成或用户重新指定资源优先级后启动 |

三条 active run 均采用 `rgbd/real_ol_cotrain_colored_gp_fullframe`、`image_spatial_transform=none`、global batch 256、双卡 DDP、5000×100、W&B online。230 的 GPU1,3 与 236 的 GPU0,6、5,7 都有训练后自动 reservation guard：正常完成或异常退出后以 20,480 MiB/卡接管，避免被其他任务抢占。当前监控脚本 `rr_modelscope0916_current_resource_monitor` 每 120 秒只读检查会话、checkpoint、GPU 与候选资源；不启动、停止或覆盖外部进程。

## 2026-09-17 Joint 两组补训与全量 eval 队列

用户确认的 Joint 目标是 formal 与 paired 两组都完整训练，并补齐 eval。现状因此从旧的“formal 8/8 + paired 6/7”更正为 **formal 8/8，paired 6/8**：`rgbd_skill` paired 从未启动；`rgbd_grasp_part` paired 保留同一 W&B run `b00fdcaf`、epoch 1689 / step 169000 的可恢复 checkpoint，尚未终态。正式补训一律复用既有 paired contract：seed `2026090601`、global batch 512、3000 epochs × 100 steps、固定 FurnitureBench/AutoMate/ManiSkill=`50/35/15` sampler、scripted provenance、W&B online；grasp-part 必须 `continue_run_id=b00fdcaf` 恢复，skill 则建立新的 paired run。训练 launcher/config 只能由已有 paired training log 与 checkpoint resolved config 重建，启动前重新核验 LMDB hash、loader、smoke、resolved config 和 batch512 optimizer step。

| 优先级 / 队列项 | 状态与启动 gate | 资源 / 预计耗时 | 后继交付 |
|---|---|---|---|
| P0 active：latest real40+sim400 | 4090_230 GPU1,3 正在运行；不为 Joint 暂停 | 约 3.5 step/s；按 2026-09-16 23:26 的 epoch3387，约余 13 h | 完成后 reservation 保持 |
| P0 active：latest real40 | 4090_236 GPU5,7 正在运行 | 约 3.55 step/s；epoch710，约余 34 h | 其 GPU5,7 优先接 latest `real10+sim400` |
| P0 active：latest sim400 | 4090_236 GPU0,6 正在运行 | 约 2.4–2.5 step/s；epoch455，约余 52 h | 完成后 reservation 保持 |
| P1 queued：latest real10+sim400 | 仅等 real40 释放同机 GPU5,7；该机已有两份 latest LMDB，无需再传输 | 预计约 40 h training；最早约 2026-09-18 上午启动 | latest real-sim 四组的第 4 项 |
| P2 queued：paired `rgbd_grasp_part` resume | 需目标双卡、>=约 175 GiB NVMe 可用空间；复用 240 已保留的三份 LMDB（109,792,104,448 bytes）及 epoch1689 checkpoint；迁移前逐文件 SHA / loader / smoke | 约 14–16 GPU h，另计传输和验收约 1 h | terminal checkpoint 后接 FurnitureBench 3×36、ManiSkill 5×36；AutoMate full-suite 使用用户指定的中途 checkpoint |
| P3 queued：paired `rgbd_skill` fresh | 需另一份已验收的 RGBD+skill 三来源 LMDB 本地 NVMe staging；从已发布 joint release 恢复、hash/metadata/loader 通过后启动 | 约 32–35 GPU h，另计 staging/验收约 1–2 h | terminal checkpoint 后接 FurnitureBench 3×36 与 ManiSkill 5×36 |
| P4 queued：Joint AutoMate full-suite eval | 8 个 checkpoint 选择固定为：paired `rgb`、`rgbd`、`rgbd_colored_gp`、`rgbd_gp`、`rgbd_gp_skill`、`rgbd_grasp_part_colored`，formal `rgbd_skill`，paired-grasp 中途 checkpoint；各使用既有 checkpoint observation contract | 按每个 task 36 rollout；生产 task 清单实际为 99 个有效 task，`00755` 按既有永久排除合同不运行。共 `8×99×36=28,512` rollout；以生产吞吐作保守预算为约 24–30 single-GPU h，可按安全空闲卡并行缩短 | success、逐 assembly-step success、task aggregate、命令/config、seed、日志、视频/summary 与 completion audit |

2026-09-17 实时资源门：232 GPU1,3 当前无 compute 占用但仅有约 79 GiB NVMe 余量，不能放置任一约110 GiB joint 三来源 LMDB（更不满足 64 GiB 安全余量）；`/data` 的 1.9 TiB 不是已验收的 NVMe 训练根，不能直接替代。232 因此只作为**低优先级候选**：先精确盘点并清理用户已授权的旧 med-train LMDB，达到数据容量/盘型门后才 reservation、直传、smoke 和启动；若该节点训练掉线，先保留 checkpoint、记录退出原因并在下一个满足 owner/GPU/NVMe gate 的节点继续恢复，绝不覆盖外部进程。230 与236当前 NVMe 分别仅约70 GiB、84 GiB空闲，同样不满足 Joint staging；不得为排队任务提前占卡。

2026-09-17 容量审计补充：232 已明确找到可按用户授权回收的旧 full-frame med 数据 `~/rr-real-sim-fullframe-data/processed/diffik/sim/one_leg/rollout/med/success/rgbd-skill-point-colored-zstd.lmdb`（`data.mdb`=53,686,038,528 bytes）；同一历史目录中的 real40 副本另为 12,423,712,768 bytes。即使两者均移除，约79 GiB 当前余量也仅增加到约140 GiB，仍低于 Joint 三来源数据约110 GiB 加64 GiB安全余量的启动门。故本次**不提前删除**这批数据：它不能单独解除阻塞，且删除应只在已选定的有效 staging 方案中执行。`~/rr-main-supplement-data/` 的四份约38 GB LMDB 不是已确认的“旧 med”对象，保持不动。

既有 Joint eval 已完成的 formal/paired checkpoint 不重复运行：FurnitureBench 16 个 checkpoint 的3任务×36与 ManiSkill/AutoMate 的既有 5任务×36闭集保留。新队列只补上述两个训练缺口及用户新增的 AutoMate full-suite；每项终态 checkpoint 进入现有 future-checkpoint eval gate 后再写 completion receipt。

2026-09-17 00:09–00:10 资源纠偏：4090_240 GPU6 发现我方遗留的单卡旧 `sim400` run（tmux `rr_modelscope0914_sim400_240_ws1`）。它读取旧 `rgbd-skill-point-colored-zstd.lmdb`，输出名为 `...ws1...timeline10hz`，与本轮唯一有效的 ModelScope locked-camera v1 run（4090_236 GPU0,6，输入 `sim400-camera-locked-20260911-v1-...`）重复且数据版本不合格。按用户已明确淘汰旧 sim400 的决定，仅向该精确 tmux 发送优雅中断；未触碰 240 的 VLM/外部进程或 236 的 current v1 run。停止前最终 checkpoint 已落 NAS：epoch3869 / step387000、617,447,574 bytes、SHA-256 `2a71426b8260491f0fb7a35b07cc11101e165d7f059e09a4a37eab018c3efb46`，保留作历史追溯、**不作为交付或恢复候选**。随后旧训练 rank 已消失，既有 guard `rr_modelscope0914_hold_10-71-106-240_gpu6_after_sim400` 在 GPU6 精确占用20,864 MiB，完成无空档 reservation；当前 locked-camera v1 sim400 继续仅由236运行。

### 2026-09-17 当前资源占用与后续调度

| 类型 | 节点 / GPU | 任务或 reservation | 当前动作 |
|---|---|---|---|
| active training | 4090_230 GPU1,3 | latest ModelScope `real40+sim400`，seed2026091211 | 保持训练；结束后 guard 接管原卡对 |
| active training | 4090_236 GPU5,7 | latest ModelScope `real40`，seed2026091213 | 保持训练；结束后 guard 接管原卡对，优先接 `real10+sim400` |
| active training | 4090_236 GPU0,6 | latest ModelScope locked-camera v1 `sim400`，seed2026091214 | 保持训练；结束后 guard 接管原卡对 |
| reservation | 4090_240 GPU6,7 | GPU6 为已取消旧 sim400 的 post-run guard，GPU7 为既有我方 guard | 保持 reservation，不启动旧数据训练 |
| reservation | 4090_228 GPU1；GPU2,3；GPU4,5；GPU6,7 | 我方历史 ModelScope reservation guards | 按用户最新指令暂不释放；不把它们误报成 active training |
| reservation | 4090_243 GPU0,6 | 我方历史 ModelScope reservation guard | 按用户最新指令暂不释放 |
| low-priority candidate | 4090_232 GPU1,3 | 空闲但本地 NVMe 容量不满足 Joint 三来源 staging | 继续健康扫描；不在无数据容量门时空占或启动 |

本轮确认既有历史 reservation 与三对 active training 同时存在；虽超过先前“最多四组双卡”的旧计数，用户最新指令要求暂不释放，故完整保留。新增动态 reservation 改为真实显存占用而非仅写 JSON marker：本机 tmux `rr_modelscope0917_dynamic_pair_reserver` 每30秒轮询所有4090；仅在连续3次无 compute PID、显存<1GiB、目标节点已验收 current 数据/代码/本地盘容量时，才在远端新建精确 tmux，使用20,480 MiB/卡 reservation，并等 ready file 后才写 claim。230满足“可立即训练”资产门；238满足“先 reserve、后目标机 direct ModelScope staging”的 SSD/环境门，尚不具备已部署数据；232仍只是低优先级候选。任一排队 Joint 任务只有数据本地化、hash/smoke/resolved config 全通过后，才会释放其**自己的** reservation 并启动训练；绝不结束外部进程或将训练叠加到他人任务。

2026-09-17 00:19 paired `rgbd_grasp_part` resume 启动前 gate：4090_240 的三份必要 LMDB 仍完整位于 `~/rr-local-data/processed/joint_training_0821/rgbd-grasp-part/`（FurnitureBench 76,902,289,408 bytes、ManiSkill 23,083,892,736 bytes、AutoMate 9,805,922,304 bytes），GPU6,7 也均由我方 guard 保留；但该机根盘仅约54 GiB可用，低于64 GiB checkpoint/async-saver 安全余量。旧 `rr_joint0906_paired_seed2026090601_b512_rgbd_grasp_part_gpu67` pane 已于2026-09-07 signal 2死亡，不能误作活跃恢复柄。故本轮 fail-closed：保持GPU reservation、不启动恢复；待在不影响已有LMDB reader的前提下获得足够本地空间或另一个通过数据/盘型门的双卡节点后，重新核验 checkpoint、hash、resolved config 与正式batch smoke再续训。

2026-09-17 00:31–00:35 上述 paired gate 已解除并完成实际启动：用户已授权回收的旧 med sim LMDB `~/rr-real-sim-fullframe-data/processed/diffik/sim/one_leg/rollout/med/success/rgbd-skill-point-colored-zstd.lmdb`（`data.mdb` 53,686,038,528 bytes）确认无 reader 后移除；240 `/home` 可用空间从约54 GiB升至 110,744,838,144 bytes。三份 Joint 输入未改动。旧的“等待 sim400 completion” supervisor 已精确停止；新的 `rr_joint0917_paired_grasp_resume_240_v2` 以 paused/cancelled receipt 为 gate，连续12次确认GPU6,7空闲，临时 reservation 后启动 `rr_joint0907_resume_rgbd_grasp_part_gpu67`。checkpoint `actor_chkpt_last.pt` 已核验为 epoch1689 / step169000、617,447,894 bytes、SHA-256 `a1c1992649dba97c5520a160953fd320b17ba463788e1045abf0d6d94333c73c`；W&B 同一 run `b00fdcaf` 已从 epoch1690 继续。`.resume-started`、epoch1690–1692 `TRAIN_TIMING` 和双 rank GPU6,7 各约17.3GiB/≈100%均通过；稳态约2.50 step/s、约40 s/epoch、data wait约3.6–4.0%，无 OOM/Traceback。余1310 epoch，预计约14.6小时；终态后才进入其缺失的 FurnitureBench/ManiSkill eval gate。

### 2026-09-17 00:35 资源快照（以本轮监测为准）

| 类型 | 节点 / GPU | 我方任务 | 状态 / 后续 |
|---|---|---|---|
| active training | 230 GPU1,3 | latest `real40+sim400` | epoch3529，约3.50 step/s；预计约12小时，结束后保留此卡对 |
| active training | 236 GPU5,7 | latest `real40` | epoch854，约3.53 step/s；完成后优先接 latest `real10+sim400` |
| active training | 236 GPU0,6 | latest locked-camera v1 `sim400` | epoch554，约2.43 step/s；继续运行，结束后保留此卡对 |
| active training | 240 GPU6,7 | paired Joint `rgbd_grasp_part` resume，W&B `b00fdcaf` | epoch1692后持续；约14.6小时至3000，随后补其缺失 eval |
| reservation | 228 GPU1；2,3；4,5；6,7 | 历史 ModelScope guards | 显存保留中，不误报为训练；按用户指示不释放 |
| reservation | 243 GPU0,6 | 历史 ModelScope guard | 显存保留中，按用户指示不释放 |
| low-priority candidate | 232 GPU1,3 | 尚无本地盘/数据门的 Joint 候选 | 仅持续巡检；掉线时记录并改投合格节点，不能空占或共卡 |

`rr_modelscope0917_dynamic_pair_reserver` 保持每30秒轮询；它只会在目标节点数据、代码和本地盘均已验收，并连续3次证实一对卡无compute PID且显存<1GiB时，才实际以20,480MiB/卡建立 reservation。它不终止、不覆盖外部任务；当前无新合格双卡，因此没有额外占用。

## 2026-09-17 新增待审阅：main RGB / RGB-D 各一条重训 seed 与评估

> **状态：配置于 2026-09-17 10:39 已获用户通过；登记为 P5 queued。** RGB 与 RGB-D 各一条新的补充重训，使用相同的新随机 seed `2026091701` 以保持两个 observation condition 的 seed 可配对。它不会静默覆盖当前三-seed 正式结果；训练和评估完成后，再由用户指定其替换哪一条旧 seed 或作为额外 replicate 纳入统计。依照“先 reservation、后目标机直连下载”的资源规则，当前不提前下载或占卡。

| 项目 | `rgb` 重训 | `rgbd` 重训 |
|---|---|---|
| 训练入口 | `src.train.bc_ddp`，`+experiment=image/dit` | `src.train.bc_ddp`，`+experiment=rgbd/dit` |
| 视觉编码器 | `resnet18`，`pretrained=false` | `resnet18_rgbd`，`pretrained=true`（继承 `rgbd/dit`） |
| seed / tasks | `2026091701`；`[one_leg,round_table,lamp]` | 同左 |
| 数据 | ModelScope `huyue233/furniture-bench-main-100rollout` 的 canonical `lmdb/furniturebench.lmdb`，下载到目标机本地 NVMe 后显式 `data.data_paths_override=[<TARGET_NVME>/main100rollout/rgbd-skill/furniturebench.lmdb]` | 同左 |
| 数据 gate | release manifest: 300 episodes / 125,307 transitions / `data.mdb` 38,252,720,128 bytes / SHA-256 `cd41a5e2ad445607a24bfaccb10ce8114eb637917cc5af9ee727ab4c0c4f1e7a`；zstd:1、`annotation_source=scripted`、`image_annotation_mode=none`、`stored_image_size=224` | 同左 |
| condition 解释 | raw RGB-D LMDB；模型只取 RGB，`data.suffix=rgbd-only-skill` | raw RGB-D LMDB；模型输入 RGB-D，`data.suffix=rgbd-only-skill` |
| annotation flags | GP / colored-GP / grasp / colored-grasp / grasp-part / skill 全部 `false`；所有 annotation noise 为 0 | 同左 |
| DDP / batch | 2 GPU，global batch 512（per-rank 256） | 同左 |
| train schedule | 3000 epochs × 100 steps；`save_per_epoch=500`、async checkpoint saver、`early_stopper.patience=inf` | 同左 |
| fixed training contract | `demo_source=rollout`、`demo_outcome=success`、`randomness=low`、LMDB、4 workers、DDP episode shard、`load_into_memory=false` | 同左 |
| W&B / checkpoint | `multi-task-rgbd-skill-low-0610`、online；新 run 名 `rr_main0917_main_retrain_seed2026091701_b512_<condition>`；checkpoint 写 NAS，临时 saver 写训练机 NVMe | 同左 |
| 评估（训练 receipt 后） | r218 串行 FB：one_leg / round_table / lamp，各 36 rollout；`n_envs=3`、`seed=0`、`randomness=low`、scripted annotation + verification；记录 success、Wilson CI、逐 skill/FSM stage 到达/完成/条件成功率 | 同左；由 checkpoint config 自动保持 RGB-D `positive_meters` depth contract |

完整启动时只允许上述 explicit local-NVMe data path，且先核对 release hash、LMDB metadata、loader batch 与 resolved Hydra config；不得通过 NAS 挂载目录训练，也不得扫描/混入其他 randomness 或历史 LMDB。固定代码版本为此前主实验补充使用的 `cc10423b78229de2cc7d89c69d33d61d4aa2c185`，环境为目标 4090 的 NAS Conda `rr-joint-training-zstd-20260904`。相对旧 main 补充 runner，唯一有意变化为新 seed、独立 run/checkpoint 命名，以及 ModelScope release → 目标机 NVMe 的受 hash 约束 staging；其余训练超参数与 RGB/RGB-D condition contract 不变。

2026-09-17 10:32 live 监督：本机动态 reservation（30 s）、real40→real10 接力、Joint FB/cross-sim future-checkpoint watcher 均为存活进程；后两项仍各等待 2 个终态 receipt。活跃训练全部持续写入 `TRAIN_TIMING` 且无 OOM/NCCL 异常：230 GPU1,3 的 latest `real40+sim400` 为 epoch 4764/5000、3.48 step/s、data-wait 约2.8%（约1.9 h 剩余）；236 GPU5,7 `real40` 为 2112/5000、3.54 step/s（约22.6 h）；236 GPU0,6 `sim400` 为1406/5000、2.46 step/s（约40.5 h）；240 GPU6,7 paired `rgbd_grasp_part` resume 为2601/3000、2.56 step/s、data-wait约2.3%（约4.3 h）。240 两卡仅我方 DDP rank 占用；未见可安全双卡可供新任务，232/236虽出现单卡低利用候选但不满足双卡/owner gate，未错误启动或覆盖任何外部作业。

### 2026-09-17 10:40 已批准 main RGB / RGB-D 队列与评估接力

| 排队项 | 启动门与资源策略 | 训练交付 | 评估接力 |
|---|---|---|---|
| P5 `main_retrain/rgb` | 等 P0–P4 已承诺的双卡 lane；先由目标机在安全双卡上建立精确 reservation，再直接下载 ModelScope base LMDB 至本地 NVMe、核对 manifest SHA/300 episodes/125,307 transitions、loader+batch512 smoke 与 resolved config | seed `2026091701`，`image/dit`，3000×100、2×256 DDP；NAS `.../rr_main_retrain_0917_modelscope_v1/training/checkpoints/main_retrain_seed2026091701/rgb/` | r218 串行 one_leg / round_table / lamp，各36 rollout；low、seed0、scripted，记录 SR/Wilson/逐 skill-FSM |
| P5 `main_retrain/rgbd` | 与 RGB 同一已核验 local-NVMe LMDB；优先在同一目标机的后续安全双卡 lane 启动，避免重复下载。不得与另一训练共卡 | seed `2026091701`，`rgbd/dit`，其余训练合同同 RGB | 同上，并由 checkpoint config 启用 RGB-D `positive_meters` depth contract |

10:40 实时队列/评估复核：P0 active 为 230 GPU1,3 latest `real40+sim400` epoch4782/5000（3.49 step/s）、236 GPU5,7 `real40` epoch2130/5000（3.55 step/s）、236 GPU0,6 `sim400` epoch1418/5000（2.44 step/s）、240 GPU6,7 paired `rgbd_grasp_part` epoch2614/3000（2.57 step/s）。P1 `real10+sim400` 仍由 live handoff 等待 real40 终态；P2/P3 为 paired grasp terminal eval 与 paired rgbd-skill fresh train；P4 为 Joint AutoMate full-suite。main supplement 既有 14/14 checkpoint 的 FB queue 已于 2026-09-12 21:04 闭合（45 task JSON）；当前无 evaluator process。Joint future FB queue 和 cross-sim queue 均 live、各 `pending=2`，且均在等待 receipt，不存在卡死的实际 eval。

paired resume supervisor 的**训练后** reservation 也已改为约20GiB/卡（target ratio 0.82、保留1GiB headroom）；这项参数只在该 run 正常完成或异常退出后生效，不会改变当前训练显存或数据路径。由此 240 GPU6,7 不会在 checkpoint/eval 接力期间退化为可与他人叠加的约3GiB小占用。

2026-09-17 00:43 paired `rgbd_skill` 数据恢复路径复核：此前 canonical NAS 路径 `.../processed/lmdb/rgbd-skill/` 已依照“ModelScope 发布确认后删除 Joint 临时数据”的既有清理 receipt 移除，不能作为 staging 源，也不能用其它 image-annotation condition 替代。P3 的唯一候选源是已发布的 `huyue233/furniture-bench-joint-train-data-original` 中原始 `rgbd-skill` 三份 LMDB；下载必须在目标4090直接进行，训练前核对 FurnitureBench=`75,107,962,880` bytes/SHA `e034484219a158aaca87a528bc9b99461088b4a20896e490b71df6e4a45bbeaa`、ManiSkill=`22,980,558,848`/`f0048d41717e4298dcfb258032724443e95cf6f24f08e4e54d05395a7d936e39`、AutoMate=`9,651,224,576`/`acf0083d647c9279d662379abbb80c9a9ef398694058b9f129b4fc0642e19b2b`；合计 `107,739,746,304` bytes。4090_238 `/home` 是本地非旋转 SSD、可用约512GiB，是当前唯一满足该数据+64GiB async-checkpoint安全余量的预备目标；232 `/data` 为机械盘、240仅约103GiB、243大容量`/data`亦为机械盘，均不合格。238 只有在安全双卡出现、用户4条active双卡上限留出 lane 后，才先建立20GiB/卡 reservation，再由238直接下载 ModelScope数据、复制固定 `cc10423` 训练代码、做hash/metadata/loader/batch512 smoke gate，最后启动新 paired run；当前不得提前下载或第5并发启动。

2026-09-17 00:51 P3 source-connectivity gate：4090_238 已只读确认 `git-lfs/3.0.2` 存在，且 `git ls-remote https://www.modelscope.cn/datasets/huyue233/furniture-bench-joint-train-data-original.git HEAD` 返回 `f332dbf86ad58c20096b1a1a231b1d9ac5b13cdc`。这只证明目标机可直接访问发布物，不创建目录、不下载 LFS object，也不改变上述“先 reservation、后目标机下载”的顺序。

2026-09-17 00:55 paired grasp-part checkpoint/W&B 写入复核：恢复源目录（epoch1689）时间保持9月7日是预期行为；本次 resume 使用新的时间戳 run 子目录 `rr_joint0906_paired_seed2026090601_b512_rgbd_grasp_part_2026-09-17_00-32-53.054463`。异步 saver 已在 NAS 成功写入 epoch1699 与1709的 `actor_chkpt_last.pt`（后者 617,447,318 bytes，00:46:22），训练本身已继续到 epoch1714；本地 tmp snapshot 与 NAS 写入日志均无错误。W&B run `b00fdcaf` 的 resolved config 为 `mode=online`，debug log 未见上传/网络/权限失败；这次检查只修正了旧恢复目录与新输出目录的识别，不改变训练。

2026-09-17 00:57 终态 checkpoint selector/auditor 审计：`audit_paired_resume_completion.py` 会在 paired condition checkpoint root 下递归枚举每个 `actor_chkpt_last.pt`，以 `(epoch, global_step, mtime)` 选取最高进度候选，并要求终态为 epoch2999/step300000。因此本次 completion receipt、FB 与 cross-sim eval 将绑定 resume 新时间戳目录的最终 checkpoint，不会误用旧 epoch1689 恢复源；supervisor 的 completion-audit 调用路径已与此 selector 对齐。

2026-09-17 02:03 eval 接力注册修正：future FurnitureBench watcher 与 r218-only cross-simulator watcher 均已登记未来 fresh paired `rgbd_skill`，其唯一预期 terminal receipt 为 `manifests/training_placement/receipts/4090_238/training/paired_seed2026090601/rgbd_skill.completion.json`。4090_236 上 ManiSkill、AutoMate 各自的 `paired__rgbd_skill.delegated_to_r218` marker 已写入，明确只允许 r218 执行；两个 watcher 当时均处于等待、没有实际 evaluator process，重启后分别显示 FB `pending=2`、cross-sim `pending_checkpoints=2`（当前 grasp-part resume + future rgbd-skill）。因此 P3 不会因未在旧队列中出现而漏掉 FB 3 task×36、ManiSkill 5 task×36 与 AutoMate 5 task×36。

2026-09-17 02:01 reservation dispatch 修正：238 此前通过 local-SSD/Git-LFS gate 但没有本地 guard 工具，首次空双卡时会 fail closed 而无法真正占卡。现已仅部署并校验 `reserve_gpu_memory.py`（SHA-256 `2bfd24d99c5e09d66f42eadfe069968a9063ac2dd032a6e5b05546f641a5b832`）至 `/home/hy/rr_modelscope0917/tools/`，动态 reservation 守护改用该路径和本地 ready-file 目录，并经 `bash -n`、单实例重启和远端 `--help` gate 确认。该修正不传输数据、不启动第五条训练、也不释放任何既有 guard；仍须连续3轮安全双卡后才 reserve 约20GiB/卡。

2026-09-17 02:10 real-sim 接力修正：236 上 latest `real40` 的原始 launcher 只会在终态后建立 GPU5,7 reservation，不会自动启动排队的 latest `real10+sim400`。现已启动本机 tmux `rr_modelscope0917_real40_to_real10_236`：它先等待 `rr_modelscope0916_real40_236_dual` 消失并要求其 `train.rc=0`，然后确认 real10 的输出目录未存在、commit `b6bcdb2`、两项 existing audit 与共享 stage receipt 均通过，精确停止**我方** post-run guard，等待两卡无 compute PID/<1GiB 后启动 `rr_modelscope0917_real10_sim400_236_dual`。启动在120秒内未见 `Job started at:` 时会停止该精确 tmux 并重建约20GiB/卡 guard；训练日后任意退出也会重建 guard。为修正 group launcher 的双源 gate，`stage_from_230.PASS` 已原子写入 real v13 SHA `a68d...22ece` 和 locked-camera sim v1 SHA `ed86...971b2`、两个 byte count，依据此前 source-target SHA receipt 与现存 full audit；未读写任何 LMDB payload、未影响当前 real40/sim400 reader。

## 2026-09-17 新增：Joint formal 全量复评与第 3 个 seed（低优先级）

| 队列项 | 范围 / 固定合同 | 当前状态与 gate |
|---|---|---|
| P2a `joint_formal_eval_0917` | **formal 8 个 condition**，每 checkpoint 与 paired 相同规格：FurnitureBench 3 task、ManiSkill 5 task、AutoMate 5 task，全部每 task 36 rollout；FB 为 low/seed0/n_envs3，ManiSkill 固定 start seed9061000，AutoMate 为 training_2x_sbc/seed9062000/n_envs12；共 `8×13×36=3,744` rollout | 使用隔离的 `formal0917` result namespace，不覆盖历史 formal/paired 结果。checkpoint receipt、SHA、epoch2999/step300000、代码 commit `cc10423`、干净 submodule 和 r218 GPU 无 compute job 全部通过后串行启动；每项先写 completion marker，遇到既有 evaluator lock 则只等待。 |
| P6 `joint_extra_seed` | formal 8 condition 各新增一个**同一新 seed**的训练；固定 scripted、batch512 (2×256 DDP)、3000 epoch×100 step、固定 sampler FurnitureBench/AutoMate/ManiSkill=`50/35/15`、online W&B；训练 terminal 后接上行同规格 eval | 低于 real-sim、paired 补训、formal eval 和 main RGB/RGB-D 队列；尚未分配 seed、GPU 或下载，不能与其它训练共卡。启动前以既有 training receipt/recovered resolved config 逐项重建 launcher。 |

第 3 seed 的 LMDB 物理映射为：`rgb`、`rgbd`、`rgbd_skill` 共用 clean `rgbd-skill`；`rgbd_gp`、`rgbd_gp_skill` 共用 `rgbd-gp-skill`；colored-GP、grasp-part、colored-grasp-part 各使用对应物理 variant。服务器盘点确认现存仅 236/240 的 `rgbd-grasp-part` 三来源副本（合计 107,739,746,304 bytes）；其余 clean base 已按此前 ModelScope 发布后的清理流程移除。发布的 joint canonical base 三份仍由 `huyue233/furniture-bench-joint-train-data-original` 提供：FurnitureBench 75,107,962,880 bytes、ManiSkill 22,980,558,848 bytes、AutoMate 9,651,224,576 bytes，且 manifest/sidecar 均为 `annotation_source=scripted`。

用户本轮给出的 `huyue233/furniture_bench-one_leg-real_sim_joint_dataset` 是 one-leg real/sim 数据发布物，不能覆盖本 Joint 所需的三域 base LMDB；因此不得混入本队列。已新增维护入口 `scripts/data_collection/reconstruct_joint_lmdb_variants.py`：它从同一 joint release 的 clean base + `rr-sparse-image-annotation-sidecar-v1` 精确重建 `rgbd-gp-skill`、`rgbd-colored-gp`、`rgbd-grasp-part`、`rgbd-grasp-part-colored`，强制校验 base/patch SHA，只修改保存的 front RGB 稀疏 marker 像素，保留 wrist RGB、RGB-D、lowdim episode payload 和 scripted provenance，并原子写入 reconstruction receipt。clean base LMDB 本身缺少重投影所需的 2-D/相机几何，因此没有 sidecar 时必须 fail closed，不能从 LMDB 猜测或重画 marker。

容量调度：4090_238 的本地 SSD 约512 GiB 空闲，是恢复 base 的候选 staging 节点；base（约108 GB）+单次 derived variant（三源约108 GB）+64 GiB checkpoint 安全余量可同时容纳。维护重建器可通过 `--variants <one-physical-variant>` 只写所需输出，避免默认四 variant 同时重建造成约540 GB派生输出。五个 physical variant 全部常驻约648 GB，不适合同时落盘；待每个 training/eval receipt 验收后，按明确的临时数据清理记录轮换 derived variant，不触及源 base 或其它用户数据。

2026-09-17 11:04 formal 全量复评已实际启动于 r218 tmux `rr_joint0917_formal_all_eval_r218`：使用独立 `cc10423` clean worktree，首项为 formal `rgb` / FurnitureBench `one_leg`（36 rollout、low、seed0、n_envs3、scripted annotation verification）。启动前复核了 checkpoint receipt 的 SHA、epoch2999/step300000 和 r218 无其它 compute PID；11:15 进程仍存活并持续 rollout。GPU0 只由这一项 evaluator 使用；本轮严格串行，后续每个 condition 的 FB 3 项完成并通过 summary gate 后，再接同规格 ManiSkill 与 AutoMate 5 task×36。

2026-09-17 11:18 reservation 台账纠正：4090_230 已有我方 `rr_modelscope0917_dynamic_reserve_230_0_2` 与 `..._230_5_7` 两对、各20,480 MiB/卡 guard；之前本地只写入后者 marker。两对远端 ready-file/PID 均已核验，现已补全 0,2 本地 reservation record；不终止、不过度解释为 active training。poller 因现有 reservation marker 保持不再创建新 claim，符合“现有卡保留、不覆盖他人”的约束。

2026-09-17 11:14 active-training health audit：四条我方训练均有新 `TRAIN_TIMING`、双 rank 存活且无 OOM/NCCL/data-wait 异常。230 GPU1,3 latest `real40+sim400` 为 epoch4856/5000、3.50 optimizer step/s、data wait≈2.5%、约1.15 h 剩余；236 GPU5,7 `real40` 为2209/5000、3.55 step/s、data wait≈1.9%、约22 h；236 GPU0,6 `sim400` 为1473/5000、2.40 step/s、data wait≈1.2%、约40 h；240 GPU6,7 paired `rgbd_grasp_part` 为2668/3000、2.57 step/s、data wait≈2.1%、约3.6 h。现阶段均未终态，因此不触发 real40→real10 handoff 或 paired terminal-eval gate；现有 guard 与外部 GPU 进程均不改动。

2026-09-17 11:18 reservation durability：新增本机 tmux `rr_modelscope0917_dynamic_reservation_watchdog`，每60秒核验上述230两对 dynamic guard 的远端 tmux 与 ready-file。若某 guard 意外消失，它仅在两张指定卡均无 compute PID、且各自显存<1GiB 时重建同一20,480MiB guard；出现任何外部/未知占用只记录，不杀进程、不叠加运行。该 watchdog 与原30秒全节点 candidate poller、real40→real10 handoff supervisor 均已存活。

2026-09-17 11:20 formal-eval durability：新增 r218 tmux `rr_joint0917_formal_eval_watchdog`。它每60秒检查 `rr_joint0917_formal_all_eval_r218`；总 `COMPLETE` 出现后正常退出，若 queue session 在完成前消失则原子写 `logs/joint-formal-eval-0917/ALERT_SESSION_MISSING` 和最后60行 queue log。它**不会自动重启** evaluator，避免在未核验 partial artifacts、r218 GPU owner 与失败原因时重复/叠加 rollout；启动时 queue 存活且 alert 不存在。

2026-09-17 12:42 formal-eval recovery：RGB 的 FurnitureBench 三个 task（均为36 rollout）已产生并通过各自 summary gate；初始队列在切换至 ManiSkill 前以 fail-closed 方式退出，原因是 runner 固定的 evaluator SHA 是9月7日版本，而当前脚本已于9月13日更新为 scripted 图像注释版本。已审阅当前 actor/client 的输入合同，并将门禁固定为 actor `ee90b621...69052db2`、client `1633aa17...ce23e9d3a`；恢复队列仍使用独立 clean `cc10423` worktree、相同 paired 规格和原 checkpoint SHA。已有 FB 结果由 summary gate 验证后跳过，不重跑。12:42 恢复后的 RGB/ManiSkill `LiftPegUpright-v1` 已完成36/36、结果/本地 completion/4090_236 同步审计均 PASS（其 `0/36` 是该 task 的成功数，**不是**完成进度）；队列继续串行执行余下4个 ManiSkill task、5个 AutoMate task，再处理其余7个 condition。watchdog 已重新运行。

2026-09-17 12:48 Joint 第3 seed 数据复核：230、232、243 的 `joint_training_0821` 根目录均无可用 LMDB；236 与240只保留 `rgbd-grasp-part/{furniturebench,maniskill,automate}.lmdb`，其余 clean base/派生数据已按已验收的 ModelScope 清退合同删除。P6 因而固定从 `huyue233/furniture-bench-joint-train-data-original` 在获分配的本地SSD节点直接恢复 clean `rgbd-skill` 与同 release sidecar；不得使用 one-leg real/sim release。新重建器已通过语法、help 与单 variant synthetic end-to-end smoke：逐一比对 base 与 sidecar hash、复制 episode/lowdim、只覆盖 front RGB 的记录像素，并原子写 receipt。第3 seed 仍为低优先级：未分配GPU、未下载、未启动训练；仅当获得合格双卡与本地SSD容量时才以一次一个 physical variant 的方式 staging/reconstruct/smoke/train，且遵循既有 50/35/15 sampler、2×256 DDP、3000×100、online W&B 和 terminal 后13×36 eval。

2026-09-17 12:52 formal-eval result closure：新增 `rr_joint0917_formal_summary_publisher`。它不占 GPU、只等待 formal queue 的总 `COMPLETE`；随后以 `summarize_formal0917.py` fail-closed 读取全部 8×(FB3+ManiSkill5+AutoMate5)=104 个 task JSON，逐项校验 36 rollout、scripted provenance、FB low/seed0/n_envs3、ManiSkill task-native/seed9061000、AutoMate training_2x_sbc/seed9062000/n_envs12、零 rollout error 和 condition marker，恰好合计3,744 rollout 后原子发布 `logs/joint-formal-eval-0917/summary.json` 与 `SUMMARY_COMPLETE`。因此完成判定不会只依赖 queue exit 或零散 cell 日志。

2026-09-17 12:58 formal AutoMate recovery：RGB 的五个 ManiSkill cell 已全部完成并经 local/236 sync audit 通过。切换到 AutoMate 时连续暴露两个 fail-closed 漂移，而非 rollout 故障：先是 runner 固定的旧 client hash（已改为已审阅的 `15c154...37d146a`）；随后 global asset manifest 因9月14日新增**永久排除**的`00755`诊断资产（11 files）从 `71c567...`变为`d2c6d3...`。五个批准 task 的资产未变，且用 `find ! -path '*/AutoMate/00755/*'` 重算清单恰好为原审计 hash `71c567...`；runner 现明确排除00755后才验证清单，仍对全部实际评测资产 fail closed。RGB/00004 已在 r218 GPU0 实际启动（actor/client、scripted、training_2x_sbc、36 rollout/12 env、checkpoint/asset hash 均写入 metadata）。`rr_joint0917_formal_rgb00004_handoff` 只等待它写 `.complete` 并复核 JSON 后恢复 queue/watchdog；若 trace session 无 completion 消失则只写 alert，绝不自动重跑。

2026-09-17 13:14–13:20 formal 复评续报：formal `rgb` condition 已闭合，FurnitureBench 3、ManiSkill 5、AutoMate 5 共13个 task cell 均为36 rollout，且 cross-sim cell 均有本地 completion 与4090_236同步回执；`rgb.complete` 已写入。队列已自动进入 formal `rgbd` / FurnitureBench `one_leg`，r218 GPU0 当前只运行该评估（约3.3GiB、无与其他 eval 重叠）。尚未生成 `rgbd/one_leg.json` 或总 summary，故不把这项 partial rollout 计入完成结果。

2026-09-17 13:20 P6 追加 seed 执行登记：8个 condition 将使用统一的新 seed `2026091703`（保留各 condition 独立 run、checkpoint、W&B run 与completion receipt），训练合同不变：`cc10423`、scripted provenance、LMDB、固定50/35/15跨域采样、2×256 DDP/global batch512、3000×100、online W&B，终态后接 formal 同规格13×36 eval。它继续低于所有 active real-sim、paired补训、formal eval及main队列；当前只完成可复现实装准备，未下载、未重建、未占GPU。P6 的数据恢复必须使用发布的 `furniture-bench-joint-train-data-original` clean RGB-D+skill三LMDB与同release `rr-sparse-image-annotation-sidecar-v1`：用户给出的 `furniture_bench-one_leg-real_sim_joint_dataset` 仅用于 one-leg real/sim，明确禁止混入 Joint。`reconstruct_joint_lmdb_variants.py` 已以base/patch SHA、frame count、metadata及脚本化 provenance为 gate；它仅改 `color_image2`（front RGB）稀疏marker像素，保留wrist RGB、depth、lowdim和episode payload，并输出原子 reconstruction receipt。当前NAS未发现可直接复用sidecar目录；获安全SSD双卡lane后，先在目标机直接恢复同release base+sidecar并验证，再一次只重建所需的一个物理variant。

2026-09-17 13:23 P6 sidecar 发布可用性复核：并非缺少发布物；`huyue233/furniture-bench-joint-train-data-original` 的独立远端验收回执明确包含 `derivation/sparse_annotation_sidecar_v1/manifest.json`、三份patch、重建工具及 `DATASET_MANIFEST.json`。2026-09-07 07:50 的远端闭集/bytes/SHA/下载/loader/全帧审计均为 PASS（`joint_remote_verify/verification.json`）。NAS/服务器本地未留sidecar是此前已授权 payload 清理的预期结果；P6 需要在获资源的目标机直接从上述同一发布物恢复 sidecar，而不是重算或从 real/sim 发布物替代。

2026-09-17 13:30 formal eval 进度：formal `rgbd` 的 FurnitureBench `one_leg` 完成36 rollout，结果 JSON 已通过 scripted/low/seed0/n_envs3 summary gate，成功率 `0/36`。该数值是模型结果，非队列完成进度；保留用于最终聚合，不因低成功率重跑。队列随后自动启动同一 checkpoint 的 `round_table`，未与其它 r218 eval 重叠。

2026-09-17 13:31 P6 重建器端到端 smoke：在独立 `/tmp` synthetic LMDB/sidecar 上实际完成一份 `rgbd-gp-skill` 输出；验证 patch SHA/base SHA、原子输出、scripted provenance、目标front RGB精确像素变更，以及 wrist RGB、两路depth、lowdim episode payload逐值不变，结果 `synthetic_reconstruction_smoke=PASS`。这不是生产数据生成或下载。

2026-09-17 13:42 formal-eval live audit：r218 的 formal queue、watchdog 与summary publisher 三个tmux句柄均存活；当前唯一 evaluator 是 `rgbd` / FurnitureBench `round_table`（PID 562567，36 rollout、low、seed0、n_envs3），CPU约325%、GPU0约3.5GiB/81%，仍在推进且尚未写终态JSON。此前 `rgbd/one_leg` 的 `0/36` 已作为有效结果保留；RGB condition 仍是唯一闭合condition。未重启、不重复跑、不与其它r218 eval叠加。

2026-09-17 14:45–14:49 formal RGB-D Lamp recovery：小时核验发现原queue已在 `rgbd/lamp` 的首个3-env round退出；`rgbd/round_table.json` 已先完成并通过gate。根因是 FurnitureBench Lamp 的某个刚体返回零四元数，使 scripted annotator 在计算新目标时 `torch.linalg.inv` 抛 singular `LinAlgError`；不是checkpoint、GPU或采样规格漂移。保留既有5个通过JSON，未重跑。新建 detached `cc10423` recovery worktree，仅含已审计单文件diff `2d8275...69a4bde`：只捕获字符串明确为 `linalg.inv` 且 `singular` 的该错误；有该环境最后有效scripted skill/guidance target时才逐帧carry-forward并记录fallback，首帧/无历史target或任何其他异常均fail-closed。unit smoke覆盖carry-forward与无历史target重抛，PASS。r218 GPU0已启动缺失的 `rgbd/lamp` 36 rollout（low、seed0、n_envs3、scripted）；无GPU handoff只在其summary同时通过36 rollout、tracking complete与合同门禁后，切换到独立clean `cc10423` worktree恢复原queue。若recovery或恢复queue提前消失，仅写alert，不会自动重跑。

2026-09-17 15:14–15:27 formal recovery closure：`rgbd/lamp` 重跑完成，36 rollout、scripted、low、seed0、tracking complete gate均 PASS；结果成功率为0/36（有效模型结果）。其运行日志的singular fallback计数为**0**，故没有任何帧使用carry-forward分支，先前异常判定为瞬态。handoff 已自动以clean `cc10423` worktree启动恢复queue；RGB-D 的5个ManiSkill cell已逐项audit PASS，当前为AutoMate `00004`（36 rollout、12 env、start seed9062000），r218 GPU0约8.5GiB/44%。旧 `ALERT_SESSION_MISSING` 保留作原始失败记录，`RECOVERED_QUEUE_STARTED` 与新的watchdog表明该alert已被受控恢复覆盖，而非当前故障。

## 2026-09-17 训练合同更新：AutoMate 90/10 holdout 为后续 Joint training 唯一标准

本节以 [`automate_90_10_holdout_training_plan_0917.md`](automate_90_10_holdout_training_plan_0917.md) 为准，并**替代**上文 P6 的 `seed=2026091703`、FurnitureBench/AutoMate/ManiSkill=`50/35/15` 和“三域 Joint”训练合同。历史 formal/paired checkpoint 的复评仍按其原始合同继续，不能倒改；本节只约束此后新启动的 AutoMate90 Joint training。当前没有按新合同启动的训练。

| 项目 | 冻结合同 |
|---|---|
| Conditions / seeds | 8 conditions：`rgb`、`rgbd`、`rgbd_colored_gp`、`rgbd_gp`、`rgbd_gp_skill`、`rgbd_skill`、`rgbd_grasp_part`、`rgbd_grasp_part_colored`；每个使用 `2026091801`、`2026091802`、`2026091803`，共24 runs。首个 plumbing pilot 固定为 `rgbd_colored_gp` / `2026091801`；通过首 epoch 全部 gate 后即为正式 seed。 |
| 训练数据 | 原 FurnitureBench LMDB + 对应物理 condition 的 AutoMate99 LMDB；只以外部 `rr-episode-selection-v1` index 从 AutoMate 保留 Train90。**不使用 ManiSkill，不重写 LMDB，不把 Test10 episode 放入 manifest。** |
| 固定 heldout | Test10=`00015,00296,00320,00340,00681,00731,00755,00768,01036,01041`；其中00755无 specialist demonstration，原AutoMate99中实际排除其余9个，输入必须99 task/4,950 episode，输出必须90 task/4,500 episode。 |
| 采样 / DDP | 两卡 DDP，global batch=512，100 step/epoch；每 epoch 全局51,200 sample，严格 FurnitureBench=25,600、AutoMate=25,600（50:50）。rank 内 source 分配可不同，但全局 quota 不得偏离；`ddp_shard_enabled=true`、`minority_class_power=false`。 |
| schedule / naming | `num_epochs=3000`、`save_per_epoch=500`、`async_checkpoint_saver=true`、`early_stopper.patience=inf`；run name=`automate90_fb50_<condition>_seed<seed>_formal`；唯一主 checkpoint 为epoch3000 final。 |
| index / physical mapping | 使用 NAS `manifests/automate90_paper_tsne_plus_00755_v1/condition_index_registry.tsv`：`rgb/rgbd/rgbd_skill→rgbd-skill`、`rgbd_gp/rgbd_gp_skill→rgbd-gp-skill`、其余3个condition各自物理LMDB。每次 staging 必须核 registry 的 data.mdb SHA和对应 index SHA，训练数据必须在目标机本地SSD/NVMe，不能从NAS挂载目录直接训练。 |
| eval | 只评 epoch3000 final：FB formal每task36 rollout；AutoMate ID90每task12 rollout；Test10每task/seed100 rollout（5个固定 eval seed、每个20）。报告Test10 task-macro、rollout-micro、task bootstrap95% CI、逐任务SR；9个有 specialist task 再报generalist/specialist、差值及比值，00755独立列出。 |

每个 launcher 必须显式传入：`data.episode_selection_index=<absolute-index>`、`data.env_sampling_weights={FurnitureBench:0.5,AutoMate:0.5}`、`data.ddp_shard_enabled=true`、`data.minority_class_power=false`、`training.batch_size=512`、`training.steps_per_epoch=100`、`training.num_epochs=3000`、`training.save_per_epoch=500`、`training.async_checkpoint_saver=true`、`early_stopper.patience=inf`。训练前先作manifest audit，首epoch必须写出全局25,600/25,600 source quota；任一门禁失败只允许修复后用同一run ID/resume重启。

实现入口已按历史 formal receipt 复核并固定：`rgb` 的 Hydra base 为 `+experiment=image/dit`；其余7个 condition 均为 `+experiment=rgbd/dit`，再显式传入对应的 `data.required_lmdb_attrs.image_annotation_mode` 与 annotation flags（完整映射见 `automate_90_10_holdout_training_plan_0917.md` 的 condition 接口表）。不存在 `+experiment=<condition>/dit` 这一实际 config 路径；因此任何 launcher 使用它都必须 fail before launch，不能以缺省 RGB-D+无标注接口替代。

### NAS training-code gate（2026-09-17）

权威训练代码为 `/mnt/nas/share/home/hy/robust-rearrangement-custom`，base HEAD=`e51711153ef5fc78b2462caba43dc1a04af2e92d`。该checkout原先缺少 `episode_selection_index`，现已只增加 `src/config/data.yaml`、`src/dataset/storage.py`、`src/train/bc_ddp.py` 的 fail-closed index 支持（tracked diff SHA-256=`08ea616ecdab822d0ca99ce983c6ec6ba44e7694e1f6a9792425af4d4398acdc`），并新增未提交单测 `tests/test_episode_selection_index.py`；不触及原有 dirty `furniture-bench` 和 `services/vlm_guidance/app.py`。NAS joint-training Conda 中直接执行的合同 smoke 已 PASS：五个物理condition index均为99/4,950→90/4,500，50:50 DDP global quota=25,600/25,600，非sharded DDP被拒绝，`compileall`与`git diff --check`通过。2026-09-17 再次用该环境的真实 `apply_episode_selection_index` 跑实际 `rgbd-skill` index 的合成99-task/4,950-episode manifest，输出90-task/4,500-episode且保留FurnitureBench；同一实现的两rank quota为全局25,600/25,600。带临时可写的 Matplotlib/Numba cache 后，`rgbd/dit` 的完整90/10 Hydra override 也成功解析；`rgbd_colored_gp/dit` 被 Hydra 正确拒绝，因而已把 launcher 映射修正为上段的实际 formal base+flags。该环境未安装pytest，故未把pytest未运行伪记为通过。r218/NAS 的 registry、heldout、Train90和5份index逐文件SHA均一致；后续目标机复制此NAS code snapshot时，必须保留该精确diff并重新执行同一smoke，未经验证不得启动。

### 2026-09-17 paired `rgbd_grasp_part` terminal closure

本次恢复训练已于14:52正常达到 epoch2999 / step300000；精确终态 checkpoint 为 `.../paired_seed2026090601/rgbd_grasp_part/rr_joint0906_paired_seed2026090601_b512_rgbd_grasp_part_2026-09-17_00-32-53.054463/actor_chkpt_last.pt`，617,447,318 bytes，SHA-256=`c28358b940f93779f3cbef14888f07bcf02c9ca10b1dcd9dd98557ecd2b921a3`。resume runner `train.rc=0`、terminal `exit_code=0`、配置/三域50:35:15/annotation contract与W&B `b00fdcaf=finished` 均重新核验；由于旧 completion monitor 只观察原始启动目录、不会识别本次 resume 目录，已由独立 fail-closed resume audit 写入正式 completion receipt `receipts/4090_240/training/paired_seed2026090601/rgbd_grasp_part.completion.json`，随后精确停止该已过期 monitor。4090_240 GPU6,7 在训练退出后曾短暂无 guard，现已由我方 tmux `rr_joint0917_postrun_reserve_240_6_7` 每卡20,480MiB reservation 接管（ready-file / PID / 双卡显存均核验）；r218 的 `rr_joint0917_postrun_reservation_watchdog_240` 每60秒只在该guard消失且两卡都无compute PID、显存<1GiB时重建它，发现外部占用则只记录、不覆盖。现有 r218 FB 与 cross-sim future-checkpoint watcher 可据此 receipt 串行接入该 checkpoint；formal eval 持有 r218 GPU0 时它们只等待锁，不重叠执行。

17:30 调度纠偏：旧 future FB watcher 未等待 formal 0917 queue，曾与 formal `rgbd_colored_gp/one_leg` 短暂重叠启动 paired grasp-part 的 `one_leg` evaluator。该 paired worker 是新启动、未写终态 summary，已先精确停止其 watcher与已验证子进程；formal worker保持存活，partial artifact只保留作诊断、不会计入结果。替代 handoff `rr_joint0917_paired_grasp_fb_after_formal` 现在只等待 formal `SUMMARY_COMPLETE`，之后以同一 `completed_checkpoint_queue.lock`、GPU0无compute PID/<1GiB gate 串行运行 paired 3×36 FurnitureBench；不会再次与 formal 或其它r218 eval重叠。

### 2026-09-17 23:03 当前权威调度台账

| 状态 | 节点 / GPU | 任务 | 当前证据 / 后续 |
|---|---|---|---|
| active training | 230 GPU0,2 | Main `rgb` seed `2026091701` | 22:54 修复 `DATA_DIR_PROCESSED` 后重启；epoch14，约37 s/epoch；W&B online `2f9olu76`；预计约31 h。首次失败发生在数据读取前，原日志与空 checkpoint 目录已改名归档。 |
| active training | 230 GPU5,7 | Main `rgbd` seed `2026091701` | 同上；epoch13，约38 s/epoch；W&B online `kqq7uumv`；预计约32 h。 |
| active training | 236 GPU5,7 | latest ModelScope `real40` | epoch3704/5000；W&B `3700d1c5`；保持运行，预计约10–11 h。 |
| active training | 236 GPU0,6 | latest ModelScope locked-camera `sim400` | epoch2537/5000；W&B `c70f57b0`；保持运行，预计约27–29 h。 |
| active training | 236 GPU2,3 | latest ModelScope `real10+sim400` | 22:45 新启动，epoch35；两份已审计 LMDB 均为本地输入，约29.4 s/epoch；W&B `4c7faf18`；预计约40–41 h。 |
| staging → formal training | 240 GPU6,7 | AutoMate90 Joint pilot `rgbd_colored_gp` seed `2026091801` | 每卡20,000 MiB guard，24 h硬超时；从 ModelScope commit `723b63d` 只拉 FurnitureBench、AutoMate、对应 sidecar/index。自动接力在下载后核 base/patch/index SHA，删除仅为重复缓存的 Git-LFS objects，精确重建两份 colored-GP LMDB并执行逐帧 base+sidecar 全量语义审计（重建时间/路径会改变整文件 SHA，故不错误要求等于历史发布机 SHA），再审计99→90 task、4,950→4,500 episode和首epoch全局25,600/25,600 quota，最后释放guard并启动2卡正式训练。 |
| active serial eval | r218 GPU0 | Joint formal 8-condition full eval | `rgb/rgbd/rgbd_colored_gp/rgbd_gp/rgbd_gp_skill` 已完整闭合；`rgbd_skill` 的FB 3/3、ManiSkill 5/5、AutoMate 1/5完成，当前串行运行 AutoMate `00007`；其后为 formal grasp-part 与 colored grasp-part。 |
| free / no claim | 228 GPU6,7（及其余当前空卡） | 无可安全匹配任务 | `/data` NVMe仅105 GiB可用，`/data/hy`只有约3.4 GiB本人数据可清理；不足以容纳Joint基座/派生/64 GiB余量，且Main两项已在230运行，因此短暂检查后的guard已释放。 |

资源策略已同步写入仓库根 `AGENTS.md`：每次轮询全局扫描GPU/PID/owner/磁盘；发现合格空卡先建立短期guard，再按优先级、数据本地性匹配队列；缺空间时只删除本人最老、无reader、已有权威副本的数据；传输、hash、metadata、smoke和resolved config通过后立刻把guard转为训练。guard保留原始时间戳且最多24 h；无可通过容量/来源/非重复门的任务时立即释放。当前全局inventory每30 s更新，reservation watchdog存活。

240训练代码身份不得只记为Git HEAD。NAS base HEAD为`e51711153ef5fc78b2462caba43dc1a04af2e92d`，但Train90支持位于materialized working-tree文件中；`src/config/data.yaml`、`src/dataset/storage.py`、`src/dataset/source_sampling.py`、`src/train/bc_ddp.py`的有序内容manifest SHA-256固定为`5e60813ac6ced90037d3921c826b86ae44bf683b5c96d7a6d0fec7f1d099f713`。该版本在 selection 层将 AutoMate manifest 的完整任务名（如 `automate_insertion_00422`）严格映射为权威 index 使用的五位 assembly ID（`00422`），并拒绝规范化碰撞；LMDB 与 index 均保持不变。240 launcher逐文件比较NAS与本地副本并同时核该manifest hash，run metadata记录base commit和materialized hash；普通`git status`因索引标志隐藏这些差异，不再作为唯一代码身份依据。

### 2026-09-17 23:14 228 资源复核与候补 lane

- 228 的瞬时 `nvidia-smi` 显存看似低占用，但进程表显示外部用户 `zyz` 已用 `embbrain.cli run --gpu N` 对 GPU0–7 **逐卡绑定**；GPU6/7 分别有活进程，且任务会在 CPU/远端推理阶段暂不创建 CUDA context。故当前安全空闲卡为 **0**，没有建立 reservation，也没有覆盖这些任务。
- 全局 inventory 已增加 `bound_gpu_processes` 列；除 CUDA compute PID 外，同时登记命令行显式 `--gpu N` 的活进程。调度资格必须两类占用都为空，避免把低显存的 pre-CUDA rollout 误判为空卡。
- 228 `/data` 为 NVMe，当前约105 GiB可用；本人目录只剩约3.4 GiB，已无大块安全清理项。它可以容纳约84.8 GB的 Joint original FurnitureBench+AutoMate 两份 base LMDB及小型代码/index，但不能同时再放一份约84.8 GB派生 LMDB。
- 候补用途固定为 AutoMate90 Joint 的 `rgb`/`rgbd`/`rgbd_skill` base-data lane。它必须先等待240的 `rgbd_colored_gp` seed `2026091801` plumbing pilot 完成首 epoch并通过99→90、50:50 quota、DDP、loss和W&B门禁；之后在228出现真实空闲双卡时，优先6/7，先建立短时guard，再把已校验base LMDB staging到本地NVMe并启动队列中的下一正式run。若外部绑定进程仍在或pilot门未通过，不占卡。

### 2026-09-17 23:23 调度执行更新

| 节点 / GPU | 类型 | 当前任务 / 接力 |
|---|---|---|
| 230 GPU0,2 | actual training | Main `rgb` seed `2026091701`，W&B online，约37 s/epoch。 |
| 230 GPU5,7 | actual training | Main `rgbd` seed `2026091701`，W&B online，约38 s/epoch。 |
| 236 GPU5,7 | actual training | latest ModelScope `real40`。 |
| 236 GPU0,6 | actual training | latest ModelScope `sim400`。 |
| 236 GPU2,3 | actual training | latest ModelScope `real10+sim400`。 |
| 240 GPU6,7 | short reservation → handoff | 每卡约20 GiB guard；Joint Train90 frozen release下载约60 GiB，完成后自动重建/审计并换成`rgbd_colored_gp` seed `2026091801` pilot。新增`rr_joint90_240_pilot_epoch0_gate`，只有首epoch、99→90、全局25,600/25,600、resolved config、finite loss和W&B metadata全部通过才向NAS原子发布pilot gate。 |
| r218 GPU0 | serial eval | Joint formal前6/8 condition已闭合；当前执行`rgbd_grasp_part/one_leg`，无第二个本地evaluator重叠。 |
| 228 GPU0–7 | external bound jobs | `zyz` rollout仍逐卡绑定；没有本实验guard。 |

228 的准备工作已并行展开而不占GPU：

1. `/data/hy/rr_joint90_0917/base-release-723` 固定为ModelScope commit `723b63d`的 original FurnitureBench+AutoMate base。228系统缺`git-lfs`的首次尝试在大文件下载前fail-closed；复用相同`git-lfs 3.0.2`后二次实测发现“ModelScope→NAS LFS cache”仅约3–4 MB/s，已精确停止该tmux并删除1.7 GB可恢复临时cache，避免拖慢240的高优先级下载。替代链为：240 pilot首epoch gate通过后，`rr_joint90_240_publish_base_after_pilot`把已校验base顺序写入NAS staging；`rr_joint90_228_base_from_nas`再局域网复制约84.8 GB到228 NVMe并复核bytes/SHA。两端handoff均已进入等待。
2. `rr_joint90_228_code_stage` 从NAS权威工作树复制本地代码快照；初始要求base HEAD=`e517111`、四个materialized关键文件hash=`5689d3...`，01:16 task-ID selection 修正后已同步更新为`5e60813...`，详见后续门禁修正记录。
3. `rr_joint90_228_dispatch_rgbd_skill_seed2026091801` 已进入无GPU等待：同时等待data-ready、code-ready和240 pilot epoch0 gate。之后全量检查CUDA PID、显存和显式`--gpu N`/`CUDA_VISIBLE_DEVICES`外部绑定；优先6/7，任意真实空闲双卡也可。claim后每卡20 GiB guard，关闭scan/claim race并立即运行manifest/config/hash审计，随后将guard原位替换为`rgbd_skill` seed `2026091801`两卡正式训练。任何门禁失败均释放guard，不长期空占。

23:52 数据准备恢复记录：ModelScope所需LFS object及全部working文件已完整落盘；完整SHA再次命中两份base LMDB、两份sidecar、selection index和commit。`git-lfs pull`随后在`.git/lfs/tmp`生成一份冗余第三副本，增长到约61 GiB；在上述全SHA gate通过后精确终止该payload tmux并只删除task-local临时目录，未删除working source。原prepare再次独立复核全部hash、删除79 GiB duplicate object cache并释放到约206 GiB可用，但首次重建在创建输出前fail-closed：冻结代码快照漏带未提交的`reconstruct_joint_lmdb_variants.py`。已确认无partial derived LMDB，随后把通过synthetic end-to-end smoke的脚本（SHA-256=`0a52c89975211561600acaa5eee61c10832467bf1a661a6a0dbcf05973723a1a`）只补入240本地data-prep快照，未改变四个训练关键文件；新session `rr_joint90_240_prepare_colored_gp_v3` 已重新执行相同hash/capacity gate。guard、pilot waiter、epoch0 gate、NAS publisher均保持存活。

### 2026-09-18 00:10 colored-GP 重建门禁修正

v3 在写入派生 LMDB 前再次 fail-closed：发布的 clean base 把 `annotation_source=scripted` 存在 `attrs.provenance.annotation_source`，而旧重建门禁只检查 legacy 顶层字段。已把有效 provenance 定义固定为“顶层字段或 nested provenance，且结果必须严格为 `scripted`”；修订后重建器 SHA-256=`9b7aef6d3718fb9b0981e4930d8bb1effd29cbd5d46ccbcd9074d1be158b4b87`，只部署到240的data-prep快照，训练四个关键文件及其manifest hash不变。v4 已通过 provenance/base/patch/index/capacity gate并持续写入 FurnitureBench colored-GP，00:09达到51,000/251,980 frames；GPU6,7 guard、24 h TTL、pilot waiter和首epoch gate均存活。

发布工具在派生 metadata 中写入重建时刻与本机路径，因此派生 `data.mdb` 的整文件 SHA **不应被错误要求**与历史发布机生成的 original SHA 字节相同。替代验收为全量语义审计：逐字节核 episode index 与全部 episode payload；逐帧核 wrist RGB、两路depth及其余字段完全不变；逐帧解码发布 sidecar 并要求 front RGB 精确等于 base+patch；同时核 changed-pixel aggregate/min/max/nonempty、scripted provenance、image annotation mode、base/patch SHA和重建 receipt。审计脚本 SHA-256=`6880c98e499d98cdf6a244d3be0ed7614e992f523c4a78f981fe3ef3a6ded2ed`。只有 FurnitureBench 和 AutoMate 两份全量审计同时 PASS 才原子写 `colored-gp-data-ready.json`；pilot launcher随后以该ready receipt中的实际派生SHA复核本地文件并启动训练。发布 original SHA仍保留在审计结果中作对照，但不伪装为可复现的byte-identity gate。

### 2026-09-18 00:33 live 调度更新

- 240 的 colored-GP 重建已于00:27完成：FurnitureBench `251,980/251,980`、AutoMate `27,654/27,654` frames，两份输出均已原子落盘。全量语义审计随后自动启动，00:31已审计FurnitureBench 20,000 frames；进程存活、CPU约73%，本地盘尚余约126 GiB。GPU6,7仍由同一20 GiB/卡guard持有，pilot data-ready marker尚未写出，因此训练没有绕过审计提前启动。
- 已为230 Main `rgb` GPU0,2、Main `rgbd` GPU5,7，以及240 Joint pilot GPU6,7分别安装精确训练tmux退出后的post-run supervisor。它们当前只等待训练会话，不占额外显存；训练结束后仅在显存<1 GiB、无CUDA PID、无显式`--gpu N`/`CUDA_VISIBLE_DEVICES`外部绑定时才建立20,480 MiB/卡reservation，且由`timeout`强制最多持续86,400秒。230部署脚本SHA-256=`53b5b076aa63b0eab763ad23daec8bc5620677e53894488400465b6e284d71d1`，两个supervisor均已核验`pane_dead=0`；240同样已核验等待精确pilot session。
- 五条实际训练继续健康：230 Main RGB epoch159（约36.7 s/epoch）、RGB-D epoch154（约37.9 s/epoch）；236 latest real40 epoch3893（约28.3 s/epoch）、sim400 epoch2676（约38.8 s/epoch）、real10+sim400 epoch218（约29.1 s/epoch）。五者均未出现terminal rc，最新data-wait约1.5%–2.9%。
- r218 formal `rgbd_grasp_part` 已完成FB 3 task与ManiSkill 5 task；AutoMate `00004`、`00007`均完成并通过审计，其中`00004=31/36`。队列保持串行，不与其它本地eval重叠。全局inventory每30秒继续更新；此刻仅232 GPU7及243 GPU0,6满足空闲快照，但当前已有五条双卡训练加240 pilot guard，且243没有通过本地快盘数据门的立即任务，故未新增空guard。
- 00:34 为语义审计终结器增加独立 fail-closed watchdog `rr_joint90_240_finalize_watchdog`（脚本SHA-256=`6146cd85149650e08a266aec68fc212b5f86fc0551858b1780fd78699f1b6855`）：它只等待精确finalizer session；若finalizer退出且两来源ready audit不是结构化PASS，则写`colored-gp-data-finalize.ALERT`并保持pilot继续等待，绝不伪造ready或释放guard。00:35 FurnitureBench全量审计达到60,000/251,980 frames，finalizer/watchdog/guard/pilot waiter/post-run supervisor均为live且无alert。

### 2026-09-18 00:46 236 接力纠偏与下一条 Joint90 lane

- 审计发现旧本机 `rr_modelscope0917_real40_to_real10_236` 仍在等待real40，但236 GPU2,3已经运行另一条正式 `real10+sim400`（实际tmux=`rr_modelscope0917_real10_236_dual`、run tag=`modelscopev1_0917_236`）。旧supervisor目标却是GPU5,7、tmux=`...real10_sim400...`、tag=`modelscopev13_0916`，若保留会在real40终态后启动重复实验。已于00:36精确退役该**我方旧supervisor**并写`retired_duplicate_handoff.txt`；没有停止任何训练。当前正确real10随后继续到epoch229，GPU2,3两rank存活，错误目标目录仍不存在。为正确训练安装了独立post-run supervisor `rr_modelscope0917_postrun_guard_236_gpus2_3_after_real10_sim400`，最多保留24小时。
- 236本地SSD仅余88,492,523,520 bytes，无法容纳Joint90 base与64 GiB checkpoint余量。按已授权清理策略，逐项盘点本人目录并再次核reader/process：`/home/hy/rr-local-data/processed/joint_training_0821/rgbd-grasp-part` 是旧Joint三来源热副本，109,792,620,544 bytes，formal/paired训练已经闭合、无reader，且可由已验收ModelScope original+sidecar恢复。仅删除该精确目录并留下远端cleanup receipt；available增至198,285,017,088 bytes，未触碰当前real-sim或main数据。
- 236已完成Joint90训练代码本地staging；2026-09-18 pilot preflight 暴露 AutoMate 完整任务名与五位 assembly ID index 的命名不一致后，selection 层已增加严格规范化与回归测试，`code-ready.json`须固定base commit=`e517111`、materialized critical SHA=`5e60813...`并PASS。`rr_joint90_236_base_from_nas`正等待240 pilot首epoch后发布的NAS base receipt；receipt出现后将把FurnitureBench+AutoMate base及Train90 index复制到本地SSD并复核bytes/SHA。
- 新接力 `rr_joint90_236_handoff_real40_to_rgbd_skill` 与其24小时post-run supervisor已启动：它同时等待本地data/code、240 pilot epoch0 gate、real40 `train.rc=0`以及GPU5,7的精确post-run guard；若存在任何外部`--gpu`/`CUDA_VISIBLE_DEVICES`绑定则继续等待，不覆盖。全部gate通过后才把该guard原位交给 `rgbd_skill` seed `2026091801` launcher。228与236 launcher现共享NAS原子claim，先取得真实GPU guard的一方才能认领该run；另一方释放自己guard，不会重复hash或重复训练。

### 2026-09-18 01:03 colored-GP 数据语义终验闭合

两份重建LMDB的全量语义审计已于01:02全部PASS并原子生成`colored-gp-data-ready.json`，独立watchdog于01:02:50写PASS后正常退出，无alert。结果如下：

| 来源 | episodes / frames | base SHA-256 | sidecar SHA-256 | 本次derived SHA-256 | 发布机历史SHA（仅对照） | 全量语义结果 |
|---|---:|---|---|---|---|---|
| FurnitureBench | 600 / 251,980 | `e0344842...eaa` | `24c28849...6f` | `685bddba7933fe9084b604bd5b7610ca9420e32c4a779fb7bb41afced04e9d9e` | `2aa56a05...c228` | episode index/payload逐字节相同；所有非front-RGB字段逐帧相同；front RGB逐帧精确等于base+sidecar；6,791,877 changed pixels；PASS |
| AutoMate | 4,950 / 27,654 | `acf0083d...b2b` | `728d56c6...e15` | `dbd75365ab3f9eb4b0962fa7e8e6d881ba2473c7e68325c76445708a303ee6b9` | `e768c25d...a95` | 同上；746,658 changed pixels，所有27,654帧均有27个changed pixels；PASS |

两份`byte_identical_to_published_original=false`符合预期：重建metadata包含本次时间与绝对路径，不能伪造为历史发布机字节相同。01:03 pilot launcher已读取结构化ready并正在重新SHA本次FurnitureBench派生文件；GPU6,7仍由原guard各20,394 MiB持有。只有本次实际SHA、index、代码materialized hash、manifest 99→90、50:50 quota及resolved config全部通过后才释放guard并启动DDP。

### 2026-09-18 01:16 Train90 task-ID 门禁修正

pilot 在释放 GPU guard 前被 manifest audit 正确拦截：权威 selection index 使用五位 assembly ID（例如 `00422`），而 AutoMate LMDB manifest 的 task 字段保留完整名称（`automate_insertion_00422`），旧 selection 实现进行原字符串比较，因而把全部 Train90 task 误报为缺失。没有训练进程或 W&B run 被错误启动，GPU6,7 guard 全程保持。

修复固定在 selection 层：仅对 `source=AutoMate` 且严格匹配 `^automate_insertion_(\d{5,})$` 的 task 取数字 ID；过滤后仍保留原始 `EpisodeRef.task`，并在规范化后 task ID 发生碰撞时 fail closed。LMDB、ModelScope release 和 SHA=`d697be1d...a18c0b` 的权威 index 均不修改。新增 prefixed-name 回归测试后，selection 测试 `3 passed`；NAS、240、236、228 的冻结代码均同步为 materialized critical SHA=`5e60813ac6ced90037d3921c826b86ae44bf683b5c96d7a6d0fec7f1d099f713`，236/228 `code-ready.json` 已原子刷新并再次 PASS。首次失败留下的纯 preflight run/checkpoint 空目录移动到240 `preflight-failures/` 留档；01:16:36 pilot 已在相同 guard 上重启，重新执行实际派生 LMDB SHA 与完整 manifest/config gate。

01:22 修复后的 preflight 已得到 AutoMate `99→90 tasks`、`4950→4500 episodes`和全局`25,600/25,600` quota，resolved config 与 W&B 初始化也通过；但首 batch 前 DataLoader 报 `AF_UNIX path too long`。根因是把较长的 run-local路径设为 `TMPDIR`，PyTorch multiprocessing resource-sharer 在其下追加 socket 名后超过Linux AF_UNIX上限。该次没有完成 optimizer step，NAS checkpoint 仅有空目录；精确停止该pilot后，既有post-run supervisor于01:28接管GPU6,7并各保留20,480 MiB。失败run及空checkpoint目录已移动到`preflight-failures/*-af-unix`留档。launcher改用短路径`/tmp/hy/j90p1801`，且可显式接管post-run guard；01:29:41从同一guard原位启动第三次尝试，并安装新的最多24小时post-run supervisor。其余训练未受影响。

后续交接审计又在训练启动前拦截两处guard plumbing问题：一处仍硬编码读取初始guard receipt，另一处是reservation Python在其tmux session结束后仍保留CUDA context。均未完成optimizer step或写checkpoint。launcher现从实际`guard_ready`参数读取PID，在已逐卡验证CUDA PID唯一等于receipt PID后，精确`TERM`该PID并最多等待120秒清空，禁止模糊杀进程。01:53:23第四次尝试正式启动DDP；GPU6,7各约16.9 GiB、96–99%利用率，W&B online run=`192cba04`。epoch0训练100 step闭合，`TRAIN_TIMING`为42.90秒、约2.34 optimizer step/s、global约1195.8 samples/s，data-wait约5.2%，loss finite。epoch-0 gate另修正为只解析`Training [rank 0]`实际loss，避免把初始化阶段正常的`test_loss=inf`误判为训练loss异常；01:58:53结构化PASS receipt已发布，确认AutoMate/FurnitureBench全局quota各25,600。02:00 base publisher已响应并在重新SHA FurnitureBench original，完成后按既定240→NAS→236/228链路分发。pilot稳定epoch约39.1秒，按3000 epochs线性估计约32.6小时，即约2026-09-19 10:30完成。

### 2026-09-18 02:28 Joint90 base 发布与双节点 staging

- 240 已把经过源端 SHA gate 的 FurnitureBench 与 AutoMate clean base、Train90 selection index 发布到 NAS：`/mnt/nas/datasets_tmp/rr_joint_training_automate90_0917/staging/base-release-723/`。原子 receipt `base-staging-ready.json` 于02:28:24写入并为 `all_checks_pass=true`；FurnitureBench SHA-256=`e034484219a158aaca87a528bc9b99461088b4a20896e490b71df6e4a45bbeaa`，AutoMate SHA-256=`acf0083d647c9279d662379abbb80c9a9ef398694058b9f129b4fc0642e19b2b`，selection index SHA-256=`d697be1daa63b46f0f7ba072940d737b2e47ae88d1e404dbc954638b7da18c0b`，release commit=`723b63da4d56616b82196f3ff9a6c65e006a10af`。发布使用 `rsync --no-owner --no-group`，避免 NAS 的 chgrp 权限差异被误判为 payload 失败。
- 236 与228的等待接收器在 receipt 出现后均已实际启动本地 NVMe 复制，不只是 marker 等待。02:29观测速度分别约270 MB/s与100 MB/s；先传约75.1 GB FurnitureBench，再传约9.65 GB AutoMate和index，随后在目标端独立计算三项 SHA并原子写 `base-data-ready.json`。236目标为`/home/hy/rr_joint90_0917/base-release-723`，228目标为`/data/hy/rr_joint90_0917/base-release-723`；228复制启动时本地NVMe可用约99 GB，能够容纳约84.8 GB payload，但余量较紧，因此禁止再在该盘并行落其它大数据。
- 236 的 `rgbd_skill` seed `2026091801` 仍由 `rr_joint90_236_handoff_real40_to_rgbd_skill` 等待：除本地data-ready/code-ready/pilot gate外，还必须等待latest real40 clean terminal及GPU5,7 post-run guard，预计real40约09:12结束后才交接。228 dispatcher同样等待本地hash终验和真实空闲双卡；当前228仍有外部任务绑定，绝不覆盖或叠加启动。
- 当前pilot于240 GPU6,7继续健康训练；02:22为epoch47/3000，约39.1秒/epoch，预计2026-09-19 10:26前后终态。NAS发布与两端复制均不读取pilot派生训练LMDB，不改变其I/O路径。

02:41–02:49 目标端终验更新：236 已完成全部84.8 GB payload复制及本地独立SHA，`/home/hy/rr_joint90_0917/base-data-ready.json` 为结构化PASS；三项hash与NAS receipt完全一致。handoff于02:42记录`all_joint_gates_ready`，但仍正确等待latest real40 clean terminal，GPU5,7继续由real40满载使用，没有提前启动或叠加。228于02:48也完成全部payload本地SHA，`/data/hy/rr_joint90_0917/base-data-ready.json`为结构化PASS；receiver clean close、dispatcher保持live。其`/data`只余约24 GiB，因此只保留本次base lane，禁止再写其它大数据或派生variant。02:49全局inventory仍显示外部用户`zyz`逐卡绑定GPU0–7（GPU6/7实际满载），所以dispatcher没有建立guard或启动训练，符合不覆盖外部任务的门禁。

02:57 236 GPU7 owner顺序复核：我方real40两个rank均启动于9月16日17:48；外部用户`lzk`的调度父进程到9月17日15:06才以`--gpu 7 --gpu 1`启动，目前实际CUDA worker只在GPU1（约8.6 GiB），GPU7唯一compute PID仍是我方rank、约12.9 GiB/98%利用率。因此不存在我方覆盖别人；但外部父进程未来可能调度GPU7，已纳入全局30秒inventory监控。不得终止外部进程；若GPU7出现第二个compute PID，只记录冲突并优先检查我方OOM/速度与checkpoint，不做模糊kill。

### 2026-09-18 03:43–04:00 新空卡调度与介质门禁

- 全局扫描发现243 GPU6,7无CUDA PID或显式绑定，先按策略建立20,480 MiB/卡、最长24小时guard。数据开始从NAS staging后，块设备审计确认243 `/data`实际为旋转盘`/dev/sda1`（`ROTA=1`），不满足训练数据必须落本地SSD/NVMe的门禁；在任何训练/W&B/checkpoint产生前精确停止启动waiter和staging，并释放该guard，GPU6,7回到约20 MiB。HDD上的不完整task-local staging暂不作为训练输入。
- 230 GPU1,3初查虽无CUDA context，但`ps args`显示外部用户`lxh`的长期tmux server保留了创建时的`CUDA_VISIBLE_DEVICES=0,1,2,3` argv，因此先保守排除。随后进程树证明该argv只是7月28日遗留的tmux server标题，当前子进程仅为无GPU的日志`cat`，不是活跃GPU绑定。全局inventory与post-run guard解析器已修正为忽略`$3 == tmux`的陈旧server argv，同时仍识别真实进程命令中的`CUDA_VISIBLE_DEVICES`。GPU4,6在修正前后均满足低显存、无CUDA PID、无真实显式绑定；03:58已建立20,480 MiB/卡、最长24小时guard，故没有再重复占用1,3。
- 230 `/data`为`/dev/nvme1n1p1`，claim前可用约251 GB，能够容纳约84.8 GB base LMDB及checkpoint余量。04:00已并行启动NAS→本地NVMe base staging、冻结代码staging、SHA/config/manifest gate和自动handoff；目标run为Joint90 `rgb` seed `2026091801`，不会与236已排队的`rgbd_skill`重复。guard只有在本地数据hash、代码materialized hash、pilot gate、50:50 quota和resolved config全部通过后才原位释放给正式两卡DDP。
- base-LMDB launcher现只允许`rgb`、`rgbd`、`rgbd_skill`三种逻辑condition；RGB固定`image/dit + vision_encoder=resnet + pretrained=false`，其余为`rgbd/dit`，annotation flags显式设置。TMPDIR固定为短路径`/tmp/hy/j90-<host>-<condition>-1801`，避免PyTorch multiprocessing的AF_UNIX路径长度故障；训练结束或异常退出后GPU4,6由独立post-run supervisor最多保留24小时。

04:20–04:27 230 staging与正式启动闭合：两份本地NVMe LMDB分别以bytes和SHA-256命中
权威receipt，`base-data-ready.json`为结构化PASS；launcher又独立重算两份SHA后才运行
manifest audit。审计确认AutoMate `90 tasks / 4500 episodes`、FurnitureBench `3 tasks /
600 episodes`，训练/验证episodes分别为`4275+570 / 225+30`，全局epoch quota严格为
`AutoMate 25,600 + FurnitureBench 25,600`。resolved config固定`observation_type=image`、
`image/dit`、`resnet18 pretrained=false`、六个annotation flag全false、low randomness、
2卡DDP/global batch512、3000×100。04:26:49 W&B online run `2f39797e`启动；GPU4,6
guard原位释放后两rank各约16.7 GiB/99–100%。epoch0于04:27闭合，38.86秒、
2.578 optimizer step/s、global 1319.7 samples/s、data-wait 2.57%、loss finite，无
OOM/NCCL/Traceback。因此`automate90_fb50_rgb_seed2026091801_formal`正式启动验收PASS，
线性ETA约2026-09-19 12:50。

228 dispatcher已同步同一短TMPDIR launcher，并按用户规则把双卡空闲阈值改为每卡总显存
20%，但仍要求无CUDA PID且无真实`--gpu`/`CUDA_VISIBLE_DEVICES`绑定。04:24复核发现
`zyz`的EmbBrain进程仍实际绑定GPU1–5，GPU6,7也有CUDA训练，因此没有建立guard；
dispatcher继续等待，绝不覆盖这些外部任务。它与236的未来handoff竞争同一个
`rgbd_skill` NAS原子claim，先启动者唯一获权，避免重复训练。

04:30–04:38 同机第二条base-data lane启动：230 GPU1,3 在两次复验中均为约20 MiB、
无CUDA PID、低于20%显存门限且无真实绑定；一次瞬时绑定gate返回后先不占卡，待进程
自然退出并重新通过完整gate才建立20,480 MiB/卡guard。由于base/code已在本地NVMe，
无需再次传输；`rgbd` seed `2026091801`取得独立NAS claim，重新执行两份LMDB SHA、
manifest与resolved-config gate后于04:36启动。配置为`rgbd/dit`、`resnet18_rgbd
pretrained=true`、六个annotation flag全false、50:50、global batch512/2卡DDP；W&B
online run=`ad9a8a29`。epoch0于04:38闭合，40.80秒、2.455 optimizer step/s、global
1256.8 samples/s、data-wait 4.68%、loss finite，GPU1,3各约16.94 GiB/98–100%，无
OOM/NCCL/Traceback。正式启动验收PASS，线性ETA约2026-09-19 14:40。至此230八卡
全部用于四条实际训练：Main RGB 0,2；Joint90 RGB-D 1,3；Joint90 RGB 4,6；Main RGB-D
5,7，不存在空guard。

### 2026-09-18 04:48 终态验收链部署

- r218 启动 `rr_joint90_0918_active_monitor_r218`，每120秒只读检查230的RGB/RGB-D与
  240的colored-GP精确训练session、`train.rc`、最新`TRAIN_TIMING`及OOM/NCCL/
  traceback；首轮三条均为live、无alert。
- 新增通用 fail-closed 终态审计器，仅在训练session退出且`train.rc=0`后读取final
  checkpoint。它要求epoch=`2999`、global step=`300000`、2卡DDP/global batch512、
  `3000×100` schedule、冻结condition flags与physical mode、Train90 index SHA、
  90+3 task / 4500+600 episode manifest、每epoch `25,600/25,600` source quota、
  W&B online身份及终端日志无OOM/NCCL/traceback；随后核checkpoint meta并计算完整
  checkpoint SHA-256，只有全部通过才原子写NAS completion receipt。
- 三个精确等待器均已实际存活：230 `rr_joint90_230_completion_audit_rgb`、
  `rr_joint90_230_completion_audit_rgbd`，240
  `rr_joint90_240_completion_audit_colored_gp`。它们不占GPU，不会把周期checkpoint误认
  为完成态。终态receipt路径为
  `/mnt/nas/datasets_tmp/rr_joint_training_automate90_0917/receipts/<condition>/seed2026091801.completion.json`。

04:55 后续 seed 接力已预部署，所有等待器当前均不占GPU：

| 当前释放源 | 固定GPU | 自动接力顺序 | 每条均有终态审计 | 最终保留 |
|---|---|---|---|---|
| 230 Main RGB | 0,2 | Joint90 RGB seed1802 → seed1803 | 是 | seed1803后最多24 h |
| 230 Main RGB-D | 5,7 | Joint90 RGB-D seed1802 → seed1803 | 是 | seed1803后最多24 h |
| 230 Joint90 RGB seed1801 | 4,6 | Joint90 RGB-D+skill seed1802 | 是 | 最多24 h |
| 230 Joint90 RGB-D seed1801 | 1,3 | Joint90 RGB-D+skill seed1803 | 是 | 最多24 h |
| 240 colored-GP seed1801 | 6,7 | colored-GP seed1802 → seed1803 | 是 | seed1803后最多24 h |

base launcher已泛化为仅接受冻结seed `2026091801/02/03`，run/checkpoint/claim/TMPDIR均按seed
隔离；colored-GP launcher同样按seed隔离并在每次接力前重新计算两份派生LMDB SHA、重跑
90/10 manifest、50:50 quota与resolved-config gate。未来run目录不得预建；completion waiter
的等待日志写到同级`<run>.completion-watch.log`，避免破坏launcher“目标必须不存在”的
fail-closed门禁。部署时该问题曾使四个未来审计waiter立即退出，但没有启动或影响任何训练；
修复后四个230 waiter及两个240 waiter均已实测持续live。

若当前均速保持，RGB/RGB-D三seed链约在9月21日晚至9月22日凌晨闭合，colored-GP三seed
链约在9月22日凌晨闭合；RGB-D+skill seed1801仍由236/228原子claim竞争，seed1802/03
由230两组卡并行，约9月20日晚至9月21日零点闭合。实际完成时间以每条首100 epoch均速
重新校正，不以该线性估算替代终态receipt。

05:04 r218已启动Joint90 FurnitureBench final-eval等待队列：8 conditions × 3 train seeds ×
3 tasks × 36 rollouts，共2,592 rollouts。队列只接受上述结构化completion receipt和
epoch2999/step300000 checkpoint，逐文件核bytes/SHA后才执行；复用既有eval全局flock，
因此不会与Main补训或历史Joint eval重叠使用唯一的r218 GPU0。当前24项均无final
receipt，队列只等待且不占GPU。详细协议和后续结果登记在
`reports/automate_90_10_holdout_eval_0918.md`。AutoMate ID90/Test10 runner仍需适配新receipt
与`00755` evaluation-only gate，未在高优先级训练占卡期间抢占GPU。

05:18–05:22 AutoMate eval infra已从236经NAS staging传到243并完成全树hash终验，未通过
r218中转。243独立目录`/data/hy/rr_joint90_eval_0918`约2.5 GB，包含冻结RR代码、
IsaacLab、100套资产（含00755）、90/10 split及审计过的actor/client。等待调度器仅考虑
GPU0/6/7，每次启动前要求显存低于5%、无CUDA PID/真实显式绑定并取得per-GPU flock；
当前无final receipt，故不占GPU。未来ID90固定12 rollouts/task，Test10固定五组×20，
显式使用`training2x + curriculum_mode=training`而非hardest，并只对冻结Test10中的00755
开启evaluation-only override。

05:36 资源轮询复核：全局30秒inventory、Joint90 120秒active monitor、Main/Joint90
FurnitureBench eval等待队列、243 AutoMate dispatcher与aggregate watcher均保持live，未发现
OOM/NCCL/traceback或非零终态。real-sim只读监控补齐此前漏掉的236 GPU2,3
`real10+sim400`，现同时覆盖real40、sim400、real10+sim400，并记录精确tmux状态、
`train.rc`、最近5 MB终端错误计数、GPU状态、checkpoint及最新`TRAIN_TIMING`；异常会写独立
`latest_modelscope0916_resource_monitor.ALERT`。重新加载后四项首轮均为`errors=0`，三项活跃
run均为live，历史real40+sim400为`rc=0`。

同轮发现243 GPU0/6/7真实空闲，但块设备门禁再次确认：`/data`是14.6 TB旋转盘，SSD阵列
根分区仅余约58 GB，而Joint90 clean base约79 GB。SSD上可确认的旧用户数据即使清理后也
不足以同时安全容纳完整base和训练临时空间，因此不把GPU6/7投入会退化为HDD随机读的
Joint90训练；GPU0/6/7继续作为AutoMate eval可用池，不建立空reservation。232仅GPU7单卡
空闲，当前Joint90正式配置固定双卡DDP，故不启动不匹配配置的单卡run。

05:37 Main补训也补齐独立active monitor：r218 tmux
`rr_main0917_active_monitor_r218`每120秒检查230上RGB/RGB-D精确session、completion receipt、
`train.rc`、最新epoch timing及末尾5 MB的OOM/NCCL/traceback。首轮RGB epoch655、RGB-D
epoch635，均session live、`errors=0`、receipt尚未产生；终态仍由既有fail-closed auditor判定，
active monitor不代替checkpoint审计，也不修改训练或GPU状态。

05:43–05:48 完整8-condition队列复核发现，当前已部署训练链只覆盖`rgb`、`rgbd`、
`rgbd_skill`和`rgbd_colored_gp`；计划中的`rgbd_gp`、`rgbd_gp_skill`、
`rgbd_grasp_part`、`rgbd_grasp_part_colored`尚无本地训练副本，不能把“24项eval已排队”误作
“24项训练均已排队”。为避免当前四类结束后才开始准备数据，已在243大容量HDD
`/data/hy/rr_joint90_0917/reconstructed-variants-v1`启动四种物理LMDB的离线重建，tmux为
`rr_joint90_243_reconstruct_remaining_variants_v1`。重建读取243本地clean base，仅从NAS读取
约40 MB冻结sidecar；不占GPU，不作为训练I/O路径，也不影响230/236/240的NVMe训练。

重建工具SHA-256=`9b7aef6d3718fb9b0981e4930d8bb1effd29cbd5d46ccbcd9074d1be158b4b87`，
对FurnitureBench和AutoMate各生成`rgbd-gp-skill`、`rgbd-colored-gp`、`rgbd-grasp-part`、
`rgbd-grasp-part-colored`，随后逐source/variant执行8次全帧语义审计：episode index和payload
逐字节相同、非front-RGB字段逐帧相同、front RGB精确等于base+sidecar、scripted provenance
和changed-pixel统计全部通过后才写`COMPLETE`。r218 watcher
`rr_joint90_0918_reconstruction_243_watcher`每5分钟监督session、字节进度和终态；异常退出且
没有`COMPLETE`会fail closed写ALERT。首个实测速率约3,000 FurnitureBench frames/min，
重建本体预计约1.6小时；加上8次全量审计，保守预计09:00–10:00完成。完成后仍需按空闲
训练机逐个variant复制到本地SSD/NVMe并核SHA，禁止直接从243 HDD训练。

05:52 后续数据/训练接力已预置但尚未占GPU：243 tmux
`rr_joint90_243_publish_reconstructed_variants_v1`等待本地`COMPLETE`，随后把约340 GB四种
物理variant发布到NAS staging的`.incoming`目录，逐份重算目标`data.mdb` SHA并核8项语义
audit后才原子改名和写`STAGING_READY.json`；NAS当前可用约18 TB。通用NVMe staging脚本
每次只搬一个physical condition，要求目标盘至少100 GB可用，使用可断点续传的
`rsync --partial --append-verify`，本地重算两份SHA后才写
`rr-joint90-derived-data-ready-v1` receipt。通用derived launcher只接受冻结四类logical
condition和三个seed，固定其physical mapping/index SHA/六个annotation flags、双卡DDP、
global batch512、3000×100、50:50 quota、W&B online及NAS原子claim；没有本地NVMe receipt、
精确guard PID、pilot gate和完整config/manifest审计时不会释放guard或启动训练。

上述后续工具已按NFS兼容方式发布到
`/mnt/nas/datasets_tmp/rr_joint_training_automate90_0917/tools/derived-v1/`，并逐文件`cmp`：
launcher SHA=`af00dfb27663e85904af0080c193c33b712be6fe9da89ff4a19c2976a691c3f8`，
NVMe staging SHA=`d97deac5a6b1532ceedcd809f3f17d8ee5b1af55c37cacd6a0c5df4f80e7dcfb`，
guard handoff SHA=`5a412033ae9e40563e6967b22289e3c6dca8bb1498ab777852c8b61aeeab8a81`。
这些只是待部署工具，不代表剩余12个run已启动；每条run仍须在实际host完成data/code/guard
门禁并由completion auditor生成独立receipt。

### 2026-09-18 资源接力与数据审计更新

09:22–10:01，ModelScope最新数据版`real40` seed `2026091213`在236 GPU5/7完成
5000 epochs：远端`train.rc=0`，最终checkpoint metadata为epoch4999/global step500000，NAS
`actor_chkpt_last.pt`大小617,447,702 bytes，SHA-256为
`b7ac91616006421a49aa7d04c6c62c96d2d4c9afe13d02ecfe911bf37ce8f450`，路径为
`/mnt/nas/datasets_tmp/rr_real_sim_modelscope_0912/training/checkpoints/real40/rr_modelscope0912_real40_b256_ws2_seed2026091213_modelscopev13_0916/rr_modelscope0912_real40_b256_ws2_seed2026091213_modelscopev13_0916/actor_chkpt_last.pt`。
训练会话退出后原post-run reservation没有建立，调查确认GPU7上的`lzk` PID900808显式绑定
进程启动于2026-09-17 15:06，晚于本任务2026-09-16 17:48的占用，且当时没有CUDA context。
按用户固定的“本任务先占，后来叠加者不能迫使释放”规则，经过user/PID/start-time/命令行和
GPU compute PID门禁后重新建立GPU5/7 guard；没有停止或修改该外部进程。

09:54 guard由Joint90 launcher原子接管，`rgbd_skill` seed `2026091801`已在236 GPU5/7正式
启动，global batch512、双卡DDP、3000×100、FurnitureBench:AutoMate严格50:50、W&B online；
10:01已到epoch8，10:02后稳定速度约38.2 s/epoch、两卡约16.9 GiB且97–98%利用率，无
OOM/NCCL/traceback。对应completion auditor和最长24小时post-run guard均live；后者已加入
同一经过启动先后验证的PID例外，避免终态后再次出现guard空窗。

缺失四种物理LMDB的两份source重建均已结束。截至11:03，FurnitureBench的
`rgbd-gp-skill`、`rgbd-colored-gp`、`rgbd-grasp-part`三项全帧语义审计已PASS，第四项
`rgbd-grasp-part-colored`正在进行；之后仍需完成四项AutoMate审计。243发布器继续等待全部
8/8 PASS和本地`COMPLETE`，未提前向NAS声明可训练。原09:00–10:00审计完成预估因全帧审计
为单进程、HDD读取且每项遍历全部帧而过于乐观，现以实际完成数和发布receipt为准。

全局GPU扫描仍为30秒，资格事件现在要求三个不同快照连续满足：单卡显存<5%，双卡候选各
<20%，且无CUDA PID或显式GPU绑定。该稳定窗口排除了232在07:30出现、07:31消失的一次
外部任务重启间隙。11:02没有新的稳定双卡；仅232 GPU7为稳定空闲单卡，当前正式队列均需
双卡DDP，因此不建立空reservation。

11:54–12:41，八项语义审计全部`all_checks_pass=true`，243本地最终SHA sweep完成并写入
`COMPLETE`；NAS发布器随后开始复制四种physical condition的FurnitureBench/AutoMate LMDB，
在目标逐份复核SHA并写`STAGING_READY.json`前仍不允许训练使用。为给首个
`rgbd-gp-skill` physical variant准备本地训练盘，按用户固定清理策略检查236：原可用仅104 GB；
`/home/hy/rr-main-supplement-data`为四份无活跃进程引用的旧Main 100-rollout LMDB副本，共
143 GB，正式Main补训读取230本地副本，且可从用户指定ModelScope数据集恢复。已精确删除
该单一目录，未触碰任何其他用户或活跃训练数据；236根盘可用空间增至246 GB。删除前四份
`data.mdb`路径、bytes、时间、host和恢复URL已记录在
`/home/hy/rr_joint90_0917/deletions/20260918_main_supplement_data_cleanup.txt`。后续仅在NAS
`STAGING_READY`闭合后把`rgbd-gp-skill`搬到236本地盘，并在搬运时控制I/O干扰。

13:26，NAS发布正式闭合：`STAGING_READY.json`为
`rr-joint90-derived-staging-ready-v1`、`all_checks_pass=true`，FurnitureBench与AutoMate均
登记4/4 physical variants及目标端SHA。236随即以idle I/O优先级开始
`rgbd-gp-skill`断点复制，但实测Joint90 skill由约38秒/epoch一度升至53秒，故13:30精确
`SIGSTOP`本次rsync的三个PID，保留35,090,333,696-byte partial和可恢复receipt。暂停后主机
采样仍显示三个现有训练dataloader合计约100k次4-KiB读取/秒、404–439 MiB/s，`sda`利用率
80–81%；因此当前波动来自同盘三训练随机读，不能在此时继续叠加staging写入。

13:40已把下一个实际训练接力绑定到236 GPU0/6的现有sim400 lane，而非另占新卡：四个
supervisor均live，分别等待sim400成功终态、恢复上述partial、从精确post-run guard无空窗
启动`rgbd_gp` seed `2026091801`、执行final completion audit并在训练结束后最多guard 24小时。
恢复gate要求`train.rc=0`、严格加载sim400 final checkpoint并核epoch4999/global step500000、
计算checkpoint SHA、确认GPU0/6唯一CUDA PID为本实验guard；随后才`SIGCONT`精确rsync PID。
本地两份LMDB SHA及selection index未形成`derived-data-ready`前，handoff保持等待且不会释放
guard或启动训练。预置session为
`rr_joint90_236_resume_gp_stage_after_sim400`、
`rr_joint90_236_handoff_sim400_to_rgbd_gp_seed2026091801`、
`rr_joint90_236_completion_audit_rgbd_gp_seed2026091801`和
`rr_joint90_236_postrun_guard_0_6_after_rgbd_gp_seed2026091801`。

## 2026-09-21 Joint90 FurnitureBench corrected eval 协议与数据来源

本轮重测的七个 `seed2026091801` checkpoint 均由 ModelScope 数据集
`huyue233/furniture-bench-joint-train-data-original` 的固定 revision
`723b63b459a1e9fb804989d0c37cdfb1b0f9dbca` 延伸训练。FurnitureBench LMDB 的
`data.mdb` 为 75,107,962,880 bytes，SHA-256 为
`e034484219a158aaca87a528bc9b99461088b4a20896e490b71df6e4a45bbeaa`；共600 episodes、
251,980 frames，one_leg/round_table/lamp各200 episodes。原始 wrist/front RGB-D 都是
240×320，构建 LMDB 时对两路同步执行 `[8:232,48:272]` 中心裁剪，直接得到224×224，
没有 resize/interpolation；depth 合同是 finite positive metres。图像未烧录 guidance、
grasp、skill marker，`image_annotation_mode=none`，annotation provenance 为 scripted。

Joint checkpoint 中虽然可能保存 `data.image_spatial_transform=legacy-224`，但训练 LMDB
已经是224×224，所以训练时该 resize 实际为 identity；raw simulator eval 若照抄该字段会
错误地把240×320 wrist 图像 resize。Joint eval 必须显式覆盖为
`--wrist-image-transform center-crop-224`。这和 Main/real-sim 的区别是：Main
2026090701/02 supplemental 与2026091701新RGB/RGB-D同属240×320→224中心裁剪 lineage，
但 Main 表中沿用的0610 historical seed 必须用 `legacy-resize`；real-sim full-frame
real40/sim400保存完整240×320、transform为`none`，其 sim eval 还必须使用
`locked_20260910` front-camera preset，不能复用本轮 original-camera bundle。

本轮在 r218 GPU0 串行执行，冻结代码位于 `/tmp/rr_joint90_corrected_eval_0921`，结果根目录
为 `logs/joint90-fb-corrected-eval-0921/r218`。每个 condition/task 先跑12 rollout，全部21格
合同检查通过后才跑36 rollout正式结果。单格正确入口和完整参数如下（formal 只把12改成36，
并把输出目录由`validation12`改成`formal36`）：

```bash
/home/hy/anaconda3/envs/rr/bin/python -m src.eval.evaluate_model \
  --wt-path /data/hy/robust-rearrangement/checkpoints/joint90_0917/seed2026091801/<condition>/actor_chkpt_last.pt \
  --gpu 0 \
  --task <one_leg|round_table|lamp> \
  --n-envs 12 \
  --n-rollouts 12 \
  --seed 0 \
  --randomness low \
  --max-rollout-steps 1000 \
  --action-type pos \
  --observation-space image \
  --annotate-skill \
  --enable-annotation-verify \
  --annotation-source scripted \
  --sim-front-camera-preset original \
  --wrist-image-transform center-crop-224 \
  --eepose-frame robot-base \
  --tracking-metric-type position \
  --if-exists error \
  --task-summary-out /data/hy/robust-rearrangement/logs/joint90-fb-corrected-eval-0921/r218/validation12/results/<condition>/<task>.json
```

入表门禁要求每格同时登记并验证：checkpoint path/SHA、完整 eval command、
`success_criterion=physics_reward`、`annotation_source=scripted`、输入240×320与 policy 224×224、
RGB-D positive-meters（RGB为not_applicable）、requested/resolved transform均为
center-crop-224、tracking complete，以及 checkpoint annotation flags 与对应 condition 一致。
完整 source registry 在
`logs/joint90-fb-corrected-eval-0921/source_registry.json`；可直接交给调度 agent 的跨 lineage
说明和 Main 3-seed、real-sim、0610 命令在 `reports/eval_protocol_lineage_handoff_0921.md`。

### Corrected validation12 结果

`7 conditions × 3 tasks × 12 rollouts` 于2026-09-21 20:01:02（Asia/Shanghai）完成。
21/21结果文件重新统一审计通过：`n_envs=12`、`seed=0`、`randomness=low`、
`annotation_source=scripted`、`success_criterion=physics_reward`、raw wrist输入240×320、
policy输入224×224、requested/resolved transform均为`center-crop-224`、RGB-D depth为
positive metres（RGB为not_applicable），且`tracking_error.complete=true`。结果如下：

| condition | one_leg | round_table | lamp | total |
|---|---:|---:|---:|---:|
| rgb | 11/12 | 9/12 | 3/12 | 23/36 (63.9%) |
| rgbd | 11/12 | 6/12 | 2/12 | 19/36 (52.8%) |
| rgbd_colored_gp | 11/12 | 6/12 | 3/12 | 20/36 (55.6%) |
| rgbd_gp | 11/12 | 6/12 | 1/12 | 18/36 (50.0%) |
| rgbd_gp_skill | 10/12 | 7/12 | 4/12 | 21/36 (58.3%) |
| rgbd_grasp_part_colored | 11/12 | 0/12 | 2/12 | 13/36 (36.1%) |
| rgbd_skill | 10/12 | 5/12 | 6/12 | 21/36 (58.3%) |
| **all** | **75/84** | **39/84** | **21/84** | **135/252 (53.6%)** |

这组12-rollout结果用于验证 protocol 和发现明显异常，不替代36-rollout正式比较；尤其
`rgbd_grasp_part_colored/round_table=0/12`需以formal36复核。formal36已在 validation gate
闭合后自动启动，结果根目录为
`logs/joint90-fb-corrected-eval-0921/r218/formal36/results`。

同轮资源核验中，243 GPU0按用户指令建立一次性20,480-MiB reservation，硬TTL为24小时；
allocator被外部kill或自然退出后只记录终态、不自动重建。232 GPU7并非空卡：`sjc`的
`concurrent_queue.py --gpus 7`持续派生CUDA rollout子进程，观测从936 MiB/40%升至约
2.8 GiB/100%，因此未覆盖他人任务。该结论不影响现有训练、eval dispatcher或全局只读扫描。
