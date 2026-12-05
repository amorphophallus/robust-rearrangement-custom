# Joint90 与既有 AutoMate99 checkpoint 差异审计（2026-09-24）

## 结论

当前 Joint90 的 AutoMate 断崖式下降不能归因于 ID90/OOD10 汇总口径。把旧 AutoMate99
逐任务结果严格过滤到当前同一 Train90，八个 condition 的平均成功率仍从 **62.59%**
下降到 **15.22%**，平均差为 **-47.37 pp**。

旧、新评测在 rollout 层面的关键协议相同：12 rollouts/task、12 env、start seed
`9143000`、75 steps、`default1`、fixed hardest curriculum、SBC off、scripted annotation，
且 actor server 与 action adapter 的 SHA-256 完全相同。当前 client 相比旧 client 只有
`env_cfg.sim.use_fabric = False` 一处兼容性改动，用于 Isaac Sim 4.5；因此现有证据不支持
“当前结果低只是评测参数不同”。不过旧 checkpoint 尚未在同一 bch_4090 runtime 上复跑，
所以 USD/Fabric backend 仍是需要用同机 A/B 最终排除的残余混杂因素。

真正的训练输入并不相同。旧高分 checkpoint 是三域 joint training，而不是纯
FurnitureBench + AutoMate99：

- 旧：FurnitureBench / AutoMate / ManiSkill = `50% / 35% / 15%`，完整 AutoMate99；
- 当前：FurnitureBench / AutoMate = `50% / 50%`，通过外部 index 过滤为 Train90；
- 旧训练集为 6,600 episodes / 405,490 samples；当前为 5,100 episodes / 276,852 samples；
- train seed 从 `2026090601` 改为 `2026091801`；
- 当前显式增加 `image_spatial_transform=legacy-224`，并将 `demo_source` 从 `rollout`
  变为 `teleop`；
- 网络结构、学习率、batch 512、2-GPU DDP、100 steps/epoch、3,000 epochs、总计
  300,000 optimizer steps均一致。

最可能的解释是训练分布与优化稳定性，而不是 90/10 评测划分本身：当前移除了 15%
ManiSkill 的跨任务视觉/控制多样性，同时把很小的 AutoMate 数据域从 35% 提高到 50%，
在固定 300k steps 下增加了重复采样，可能显著放大过拟合。训练 seed 变化也可能放大
这一问题。作为旁证，`rgbd_colored_gp` 当前 final checkpoint 记录的 best test loss 为
`0.0112456`，旧 checkpoint 为 `0.00676824`（当前高约 66%）；但当前 best validation
action MSE 反而更低，说明 open-loop action MSE 没有预测 closed-loop AutoMate 成功率。

深度归一化统计也发生了大幅变化：旧 wrist depth mean/std 为
`0.1452 / 0.2888`，当前为 `0.1215 / 0.0872`。这更像是移除 ManiSkill 后训练分布改变的
结果，因为每个 actor 都使用自己 checkpoint 中的统计，并不是评测端漏载 normalizer；
但它进一步证明两轮 policy 接收到的联合训练分布并不等价。

## 同一 Train90、同一 default1 hardest 协议的结果

| Condition | 旧 AutoMate99 checkpoint | 当前 Joint90 | 差值 |
|---|---:|---:|---:|
| RGB | 665/1080 = 61.57% | 284/1080 = 26.30% | -35.27 pp |
| RGB-D | 686/1080 = 63.52% | 144/1080 = 13.33% | -50.19 pp |
| RGB-D + colored GP | 696/1080 = 64.44% | 162/1080 = 15.00% | -49.44 pp |
| RGB-D + GP | 683/1080 = 63.24% | 203/1080 = 18.80% | -44.44 pp |
| RGB-D + GP + skill | 638/1080 = 59.07% | 110/1080 = 10.19% | -48.88 pp |
| RGB-D + grasp part | 677/1080 = 62.69% | 126/1080 = 11.67% | -51.02 pp |
| RGB-D + colored grasp part | 678/1080 = 62.78% | 181/1080 = 16.76% | -46.02 pp |
| RGB-D + skill | 685/1080 = 63.43% | 105/1080 = 9.72% | -53.71 pp |
| **八条件平均** | **62.59%** | **15.22%** | **-47.37 pp** |

## 数据重建审计边界

当前 colored-GP AutoMate LMDB 是由 canonical base + sparse sidecar 重建。审计记录
4,950 episodes / 27,654 frames，episode index 与 payload 均通过，27,654 张 front frame
均与 base+sidecar 精确一致；但重建后的 `data.mdb` SHA-256 为 `3b5aea...`，旧发布 LMDB
为 `e768c2...`，文件级并非 byte-identical。因此可以说“语义重建审计通过”，不能说
“新旧 LMDB 文件逐字节相同”。如果要把数据实现完全排除，仍需从旧发布 LMDB 抽样做
逐 episode tensor 比较，或直接在同机复跑旧 checkpoint。

## 建议的最小因果排查

1. 在 bch_4090、同一 client、同一五个 ID90 task 和同一 reset seed 上复跑旧
   `paired_rgb/rgbd/rgbd_colored_gp` checkpoint；这一步可把 runtime 与 training 原因分开。
2. 若旧 checkpoint 在当前 runtime 仍保持高成功率，优先做两个同 seed 对照训练：
   `50/35/15 + Train90` 与 `50/50 + Train90`，只改变是否保留 ManiSkill/domain weights。
3. 同时固定 train seed，核验 `demo_source` 与 `image_spatial_transform` 是否只改变元数据，
   并以 closed-loop SR 而不是 validation action MSE 选择诊断 checkpoint。

## 2026-09-24 后台任务登记

- FurnitureBench `rgbd_grasp_part`：tmux
  `rr_bch4090_joint90_fb_rgbd_grasp_part_validation36_0924`，每 task 36 rollouts
  （seed0×12 + seed12×24），带 10 GiB GPU-free gate。
- ID90 policy videos：tmux `rr_bch4090_joint90_id90_policy_videos6_0924`；随机抽样 seed
  `20260924`，tasks=`00480, 01102, 01026, 00308, 00138`；RGB、RGB-D、
  RGB-D+colored GP 各 6 rollouts，固定 start seed `9143000`，在 FB 完成后串行运行。
