# AutoMate Train90/Test10 泄露与可信度审计（2026-09-23）

> **协议更正：本报告中的性能数字已作废。** 后续检查确认本批评测误用了 `training2x + curriculum_mode=training + SBC-on`，而正式 Joint90 eval 规定为 `default1 + fixed-hardest + SBC-off`。数据集 task-level 泄露检查仍可保留，但 `OOD > ID`、first-step 分解和成功率不得作为正式结果。详见 [`automate_joint90_eval_protocol_audit_0923.md`](automate_joint90_eval_protocol_audit_0923.md)。

## 结论

本轮没有发现 Test10 assembly identity 进入训练集的证据。现有证据链反而较强地支持 Train90 过滤确实生效：冻结 split 互斥、五份物理 condition 索引都只输出 90 tasks/4,500 episodes、七个 checkpoint 都记录了对应 `episode_selection_index`，且 checkpoint 内总 episode 数为 5,100（AutoMate 4,500 + FurnitureBench 600），而不是未过滤时的 5,550。

但是，当前 `OOD > ID` 不能解释成“策略对 unseen assembly 的控制能力更强”。主要原因不是数据泄露，而是 Test10 的重置状态更容易立即满足官方 AutoMate success predicate：跨七个 condition，Test10 的首步成功率为 52.50%，ID90 为 43.16%。去掉首步成功后，Test10 后续成功率只有 5.83%，低于 ID90 的 9.51%，而且七个 condition 全部如此。

因此，当前结果可以保留为“官方 success predicate 下的 12-rollout 诊断”，不能作为稳定物理插入率，也不能用 `OOD > ID` 支持更强的泛化结论。

## 1. 数据泄露检查

### 1.1 Split 与结果目录

- `train_90.txt`：90 行，SHA-256 `e804fa0dd91e81a5bf261836de08006873cc65503e931d132edc8e340f79c61a`。
- `heldout_10.txt`：10 行，SHA-256 `4ccf9ed4e97df0cb1f3945494e4bd6437ff6205bf38a7bf5e643cb672c0c8d90`。
- 两份冻结列表交集为空。
- 评测产物共 700 个 `result.json`，正好是 7 conditions × (90 ID + 10 Test)；所有文件均 `complete=true`、12 rollouts，结果目录中的 ID/Test task 交集为空。

### 1.2 训练索引与 checkpoint

NAS 保留的五份 `rr-episode-selection-v1` 索引都声明：

- 输入恰好 99 tasks / 4,950 AutoMate episodes；
- 输出恰好 90 tasks / 4,500 episodes；
- 九个原本存在于 AutoMate99 LMDB 的 Test10 task 被显式排除；
- `00755` 原本就不在 AutoMate99 LMDB，因此不可能通过该 LMDB进入训练；
- 五份索引的 `source_episode_manifest_sha256` 都是 `40adb0d1b030ddebe98608b95dc1462ab83d16286722f1ab5459b2c1ce53cd32`。

七个正式 checkpoint 均保留了 condition 对应的 `config.data.episode_selection_index`，同时记录：

- `config.n_episodes=5100`，与 AutoMate Train90 4,500 + FurnitureBench 600 完全一致；
- `config.n_samples=276852`；
- `AutoMate: FurnitureBench = 0.5:0.5`。

训练入口也不是“只登记、不执行”：[`storage.py`](../src/dataset/storage.py) 会验证 include/exclude 互斥、99/4,950 输入计数、90/4,500 输出计数，再按 `ref.task in include_tasks` 过滤；[`bc_ddp.py`](../src/train/bc_ddp.py) 将同一索引同时传给训练 manifest 和 depth statistics。

审计边界：历史 condition-specific 大 LMDB 已按原清理策略删除，因此现在无法再对每个原始 frame 做独立内容哈希去重；现有结论是“没有 task-level 泄露证据，且配置/索引/计数三条链一致”，不是对已经删除的大 LMDB 做过全帧数学证明。

## 2. 为什么 Test10 比 ID90 高

跨七个 condition 合并：

| 指标 | ID90 | Test10 | Test10 - ID |
|---|---:|---:|---:|
| 官方总成功率 | 3,982/7,560 = 52.67% | 490/840 = 58.33% | +5.66 pp |
| 第 1 步即成功 | 3,263/7,560 = 43.16% | 441/840 = 52.50% | +9.34 pp |
| 第 2–75 步新增成功 | 719/7,560 = 9.51% | 49/840 = 5.83% | -3.67 pp |
| 初始 keypoint distance 中位数 | 16.87 mm | 14.13 mm | -2.74 mm |

这说明原始 `OOD > ID` 不仅主要由首步成功驱动，而且首步之外的控制贡献方向相反。逐 condition 也一致：七行的 Test10 后续成功率全部低于 ID90。

Test10 的选择目标是覆盖几何 cluster，而不是匹配 ID90 难度。九个论文代表任务的 specialist final train SR 为 80.2%–100%，其中多项接近 100%；“几何代表性”不等于“困难”。这个选择在训练前登记，未使用本轮 generalist SR，因此不是结果导向的后验挑选，但会自然形成 Test10 偏易的可能性。

## 3. Success predicate 的限制

当前官方判据只要求：

1. plug 的高度位于 socket 顶面与 `socket_z + disassembly_distance` 之间；
2. plug/socket keypoint 的平均距离小于 15 mm；
3. 任意单帧满足后即在 `ep_succeeded` 中锁存成功。

它不检查孔腔包含、接触、真实插入深度或持续稳定。评测端在 reset 后把 `ep_succeeded` 清零，所以初始 `task_success` 字段固定为 false；但第一条 action 后立即重新计算判据。这正是大量“第 1 步成功”的来源。成功 rollout 中，ID90 有 94.40%、Test10 有 92.65% 在初始状态已经满足 `inserted_height`；Test10 成功中的 90.00% 只执行了一个 step。

已有 `00320` 视频审计也观察到 peg 掠过孔口但未稳定插入时触发官方成功。因此当前数字应称为 official-predicate SR，而不是稳定物理插入率。

## 4. 额外协议混杂

`rgbd_colored_gp` 的 ID90 因显存调度使用了混合并行数：30 tasks 用 `num_envs=12`、4 个用 6、3 个用 4、1 个用 2、52 个用 1；Test10 十个 task 全部用 1。其他后续空间 condition 的 ID/Test 都统一为 1。并行数会改变 batch/seed 展开方式，因此 `rgbd_colored_gp` 的 +10.65 pp 尤其不能视为完全同协议差值。

每 task 只有 12 rollouts，Test10 每 condition 只有 120 次；例如 RGB Test10 的 rollout-level Wilson 95% 区间为 42.81%–60.42%。原预登记计划曾要求 Test10 每 task/seed 100 rollouts，本轮 12-rollout 是后来为快速验证采用的缩减口径，统计精度明显更低。

## 5. 建议的可信复测

在继续写论文结论前，建议保持 checkpoint 和 Test10 不变，另建一个不覆盖现有结果的复测：

1. ID90 与 Test10 全部固定 `num_envs=1`、同一组 rollout seeds；
2. 单独报告 reset 后第 1 步成功率，以及排除首步成功后的 conditional success；
3. 增加严格成功判据：至少连续 5–10 steps 满足、检查 cavity containment / contact / insertion depth，并保留官方 SR 作可比副指标；
4. 对 ID/Test 做 initial keypoint-distance 分层或匹配，避免重置难度差异冒充泛化差异；
5. 正式统计恢复到每个 Test task 至少 100 rollouts，并以 task 为 bootstrap 单位。

完整逐 condition、逐 Test10 task、Wilson 区间、task-bootstrap、首步/后续成功和 `num_envs` 调度表见本地原始审计输出：[`OOD_ID_RELIABILITY_AUDIT_0923.raw.md`](../logs/bch-4090-migration-0921/OOD_ID_RELIABILITY_AUDIT_0923.raw.md)。
