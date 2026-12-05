# Joint90/10 final checkpoint 评测登记

更新时间：2026-09-18 05:04 CST。

本报告只登记 `reports/automate_90_10_holdout_training_plan_0917.md` 冻结的24个
epoch-3000 final checkpoint。中途 checkpoint 不进入主结果，也不使用评测结果选择
checkpoint、训练 seed、超参数或任务划分。

## 冻结协议

| 域 | 任务与次数 | 随机性与口径 | 主要输出 |
|---|---|---|---|
| FurnitureBench | `one_leg, round_table, lamp`，每任务36 rollouts | low；seed 0；3 env；scripted annotation | SR、成功计数、skill/assembly-step分步成功率、tracking统计 |
| AutoMate ID90 | Train90每任务12 rollouts | training 2× default；官方success predicate | task-macro、rollout-micro、逐任务SR及stage SR |
| AutoMate Test10 | 每任务、每train seed共100 rollouts | training 2× default；官方success predicate | task-macro、rollout-micro、task bootstrap 95% CI、逐任务SR |

Test10 的100次分为5个预登记组，每组20次。为在任何Joint90 final结果产生前冻结
reset随机性，组起始seed登记为：`9171000, 9172000, 9173000, 9174000, 9175000`。
所有checkpoint复用相同任务×组seed；不得根据结果替换seed。每个组的实际vector-env
reset序列、`num_envs`与runner commit必须随结果登记。

## FurnitureBench 队列

`rr_joint90_0918_fb36_queue_r218` 已于05:04启动，只等待NAS completion receipt，当前
不占GPU。队列覆盖8 conditions × 3 train seeds = 24 checkpoints，共
`24 × 3 × 36 = 2,592` rollouts。它使用
`logs/joint-eval-0906/completed_checkpoint_queue.lock`，与Main补训及既有Joint eval严格
串行；只有取得共享锁后才使用r218 GPU0。

每个entry启动前必须通过：completion receipt schema、checkpoint bytes/SHA-256、
epoch=`2999`、global step=`300000`、train seed、50:50 source weights、observation type及
六个condition flags。每个task summary还必须证明36/36完成、low/scripted、policy输入
annotation与checkpoint一致、保存图像不带policy marker。

| Condition | seed1801 | seed1802 | seed1803 |
|---|---|---|---|
| RGB | 等待final receipt | 等待训练 | 等待训练 |
| RGB-D | 等待final receipt | 等待训练 | 等待训练 |
| RGB-D + colored GP | 等待final receipt | 等待训练 | 等待训练 |
| RGB-D + GP | 等待训练 | 等待训练 | 等待训练 |
| RGB-D + GP + skill | 等待训练 | 等待训练 | 等待训练 |
| RGB-D + skill | 等待训练 | 等待训练 | 等待训练 |
| RGB-D + grasp part | 等待训练 | 等待训练 | 等待训练 |
| RGB-D + colored grasp part | 等待训练 | 等待训练 | 等待训练 |

## AutoMate 队列状态

05:22 已在243部署并启动等待调度器 `rr_joint90_243_automate_eval_dispatcher`。当前没有
final receipt，调度器只轮询、不占GPU。243 GPU0/6/7当时均约20 MiB且无CUDA PID；每次
实际job启动前仍重新要求单卡显存低于5%、无CUDA PID、无真实`--gpu`/
`CUDA_VISIBLE_DEVICES`绑定及task-local flock，不以历史空闲状态覆盖他人任务。

部署链没有经r218转发大文件。236先把冻结评测infra发布到NAS
`/mnt/nas/datasets_tmp/rr_joint_training_automate90_0917/eval-staging/infra-v1/`，243再从
NAS拉到`/data/hy/rr_joint90_eval_0918`。源端receipt与243目标端全树hash终验均PASS：

- frozen RR base commit `e517111...`与materialized critical SHA `5e60813...`；
- IsaacLab commit `94f0571...`；
- actor/action-adapter/client SHA分别为`ee90b621...`、`ecc9716c...`、`15c15497...`；
- 100套AutoMate资产（包括evaluation-only `00755`）及90/10 split；
- 目标端ready时间`2026-09-18 05:18:54 CST`，总占用约2.5 GB。

新runner只接受`rr-joint90-completion-v1` final receipt并复核checkpoint SHA、condition、
train seed、epoch2999/step300000与代码身份。ID90固定12 rollouts/12 env；Test10每个预
登记组固定20 rollouts/10 env。显式传入`randomness_profile=training2x`和
`curriculum_mode=training`，审计要求结果为`training_2x_sbc`，禁止 hardest init。
`00755`仅当任务属于冻结Test10时附加`--allow-excluded-assembly`；split membership双向
检查确保它不能进入ID90、训练或数采。主SR继续使用官方AutoMate success predicate，
同时保存`aligned_close/approach_2x_close/engaged_height/inserted_height/task_success`
分步指标。
