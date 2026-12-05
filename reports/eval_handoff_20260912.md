# Joint train / main supplement eval 交接说明

更新时间：2026-09-12（Asia/Shanghai）。本文件用于把 eval 审计交给另一个 agent；不要把其中的“等待”误判为训练失败，也不要重复启动已经在队列中的任务。

## 0. 不可违反的运行约束

- 当前主机是 r218：`lht-3060-12G`，用户 `hy`，本地 GPU 为 RTX 3060 12GB。
- 本地 GPU0 当前有用户的 VLM+DiT eval，最近观测约 2.8/2.6 GiB 两个 CUDA worker。绝对不能与它重叠，也不能杀它。
- 我已暂停自己的 main FB eval tmux：`rr_main0906_eval_future_checkpoints_fb36_r218`。
- 保护性恢复守护：`rr_main0906_eval_resume_guard_r218`。它等待 VLM eval 进程消失且 `nvidia-smi --query-compute-apps` 为空后，自动恢复 main 队列。接手前先检查该 guard 和 GPU，不要再启动第二个 main queue。
- 只允许停止/恢复自己的精确 tmux/session；不要按用户名批量 kill，不要覆盖其他用户的 4090 任务。
- 新 eval 必须 `--annotation-source scripted`；不要使用 VLM 标注作为 ground truth。
- 暂不 commit/push。只更新本地报告和 `logs/` 运行记录。

## 1. `0/108` 的含义

`0/108` 是成功数/总 rollout 数，不是完成进度。FurnitureBench 评估为 3 个 task（`one_leg`、`round_table`、`lamp`）× 每 task 36 次 rollout，总计 108。单个 task 的结果是 `n_success/36`。

例如 `rgbd` seed1 的 `one_leg=0/36`、`round_table=0/36`、`lamp=0/36`，合计 `0/108`，表示该 checkpoint 已经完成评估但成功率为 0%。

## 2. 训练闭集状态

### Joint train（正式）

- formal：8/8 condition 已完成，epoch 2999 / global_step 300000，W&B finished，completion audit PASS。
- paired：6/7 condition 已完成；唯一未闭合的是 paired `rgbd_grasp_part`，其训练暂停，保留 resume checkpoint（约 epoch 1689）。
- batch-256 对照：2/2 已完成。
- 正确的未完成项是 `paired rgbd_grasp_part`，不是 `rgbd_gp`。

### Main supplement

- 新训练共 7 个 condition × 2 个 seed = 14 个 checkpoint，14/14 training receipts 完成。
- `rgbd_gp` 已经有历史 3 个 train seed，直接复用，没有重复训练。
- 因此实验总 condition 仍是 8；“7”只表示本次新训练的 condition 数。

训练 receipts：
`/mnt/nas/datasets_tmp/rr_main_supplement_0906_scripted_100per_task_v1/manifests/training/`

## 3. Joint eval 现状

本地 FurnitureBench JSON：

- formal：8 checkpoints × 3 tasks = 24 task JSON，已闭合。
- paired：6 checkpoints × 3 tasks = 18 task JSON，已闭合。
- batch256：2 checkpoints × 3 tasks = 6 task JSON，已闭合。
- 共 16 个已验证 checkpoint，即 16 × 3 × 36 = 1728 FB rollouts。
- paired `rgbd_grasp_part` 尚未产生终态 eval，因为训练没有终态 checkpoint。

Joint 结果目录：

- `logs/joint-eval-0906/formal/`
- `logs/joint-eval-0906/paired/`
- `logs/joint-eval-0906/batch256/`
- cross-simulator 最新审计快照：`logs/joint-eval-0906/crosssim_queue_audit/latest.json`

最新审计快照显示 `16 verified / 1 waiting / all_checks_pass=true`。已验证 checkpoint 的 ManiSkill/AutoMate 结果由 236 服务器队列维护；不要重复启动其 crosssim queue。

已观察到的 FB 现象：formal/paired/batch256 的 `rgb` 有成功，其余 RGB-D 条件很多是 `0/108`。这不是完成度字段。

## 4. Main supplement FB eval 现状

队列脚本：
`logs/main-supplement-0906/tools/queue_main_supplement_fb36.sh`

单 checkpoint 执行脚本：
`logs/main-supplement-0906/tools/run_main_supplement_fb36_checkpoint.sh`

当前已闭合 12 个 checkpoint-level marker（12 × 3 × 36 = 1296 rollout）。`rgbd_gp` 的历史 3 seed 不在该 14-entry 新队列中。

剩余 `rgbd_grasp_part` 状态：

- seed `2026090701`：`one_leg.json=0/36`、`round_table.json=0/36` 已写入，`lamp.json` 尚未完成。
- seed `2026090702`：尚无 task summary，等待 seed1 完成后执行。

main eval JSON 根目录：
`logs/main-supplement-0906/eval/seed202609070{1,2}/<condition>/`

当前队列暂停是显存保护，不是 eval 崩溃；`--if-exists append` 和 summary contract 允许安全续跑。

## 5. Condition 输入审计结论

已对现有 main summary 的 checkpoint config、命令和 condition 逐项核对：

| condition | checkpoint `observation_type` | 关键训练标注配置 |
|---|---|---|
| `rgb` | `image` | 无 guidance/grasp/skill-one-hot |
| `rgbd` | `rgbd` | 无 guidance/grasp/skill-one-hot |
| `rgbd_colored_gp` | `rgbd` | `annotate_guidance_point=true`, colored=true |
| `rgbd_gp_skill` | `rgbd` | guidance point=true, `annotate_skill_one_hot=true` |
| `rgbd_skill` | `rgbd` | `annotate_skill_one_hot=true` |
| `rgbd_grasp_part` | `rgbd` | `annotate_grasp_part=true` |
| `rgbd_grasp_part_colored` | `rgbd` | grasp-part=true, guidance/grasp colored=true |

每个 summary 的 checkpoint path 都指向对应 condition 的 `actor_chkpt_last.pt`；命令统一包含 `--randomness low`、`--annotation-source scripted`、`--save-depth-image`。已完成条目的 summary contract gate PASS。

命令里的 `--observation-space image` 是当前 eval 入口的约定，不代表 RGB-D policy 被改成 RGB：`evaluate_model.py` 从 checkpoint 恢复真正的 `cfg.observation_type`；`save-depth-image` 会让环境提供 `depth_image1/2`。RGB-D actor 在 `src/behavior/base.py` 中若缺 depth 会直接抛错，不会静默使用零深度。

因此目前“RGB 有成功、RGB-D 全零”更像 RGB-D policy/数据分布的执行质量问题，而不是 condition 串错。已完成的 RGB-D one-leg summary 通常能完成部分前置 pick/push，但在后续 leg-top 阶段归零。不要在没有 smoke evidence 前修改结果或重跑全部实验。

## 6. 接手后的推荐顺序

1. 先检查：

   ```bash
   hostname; whoami; nvidia-smi
   pgrep -af 'src\.eval\.evaluate_model.*--annotation-source vlm|gpu-snatcher/auto_eval\.sh.*--steps eval'
   tmux ls | rg 'rr_main0906_eval|rr_main0906_eval_resume_guard|rr_vlm'
   ```

   VLM worker 存在或 GPU compute app 非空时，不启动本地 FB eval。

2. 观察 `logs/main-supplement-0906/eval_queue/resume_guard.log`。guard 自动恢复后，只检查原队列是否已经存在，不要再启动第二个 queue。

3. VLM 结束、GPU 空闲后，对一个 RGB-D checkpoint 做单独 smoke rollout（使用独立输出目录，不覆盖正式 summary）：

   - 推荐 `seed2026090701/rgbd_colored_gp/actor_chkpt_last.pt`。
   - `n_envs=1`、`n_rollouts=1`、`randomness=low`、`annotation-source=scripted`、`save-depth-image`。
   - stdout 中必须看到 `RGBD observation contract: depth_image1=..., depth_image2=...`；检查首步动作和 loss/异常。
   - 不要把 smoke 结果写入正式 `one_leg.json`，也不要覆盖已有 36-rollout summary。

4. 若 smoke contract 正常，恢复 main queue，先完成 seed1 `lamp`，再完成 seed2 `rgbd_grasp_part` 三个 task。每个 task 完成后检查 `n_success/n_rollouts`、annotation source、tracking contract。

5. 对 joint/main 的 condition 映射和 RGB-D 输入均通过后，再调查模型质量：比较 train/test loss、checkpoint depth normalizer buffers、LMDB metadata 和 per-skill failure stage。不要仅因 `0/108` 重采样。

6. 主实验三 seed 统计：当前只有 `rgbd_gp` 的三 seed mean±std 可直接使用：

   - one_leg `82.41 ± 4.24%`
   - round_table `41.67 ± 12.11%`
   - lamp `33.33 ± 7.35%`
   - macro `52.47 ± 4.66%`

   其他 7 个 condition 的历史 seed 原始 JSON 尚未与 0906 新 eval 放入同一闭集；在确认旧报告使用同一 low/36/scripted 协议前，不要伪造三 seed mean±std。

## 7. 需要维护的报告

- 主计划/训练审计：`reports/joint_training_full_experiment_plan_0821.md`
- Joint + main eval 汇总：`reports/joint_and_main_supplement_eval_0906.md`
- 本交接说明：`reports/eval_handoff_20260912.md`

所有新诊断转储放到对应 `logs/<task>/`，不要把临时脚本放进 `scripts/`，不要修改或删除现有 checkpoint/data。 
