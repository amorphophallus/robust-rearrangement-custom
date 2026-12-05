# FurnitureBench Main Experiment RGB-only Condition Extension

> 2026-09-22 资源调度修订：当前正式目标缩减为每个保留 condition 的 `2026091801/02` 两个 train seed。`2026091803` 已完成者保留为额外结果，未完成者降为低优先级可恢复队列；可在核验 checkpoint、W&B ID 并安排好最高优先级任务接力后停止。下文的三 seed/18-run 矩阵是原扩展目标，不再是当前优先交付门槛。Main 新 seed `rgbd_gp`、`rgbd_colored_gp` 两项训练和正确 lineage 评测排在最前。

Status: queued and entering pilot on 2026-09-19. This plan does not authorize
a Git commit or push.

## Scope, lineage, and priority

- Only FurnitureBench `one_leg`, `round_table`, and `lamp` are in scope.
- Use the current main-supplemental canonical center-crop-224 lineage: 100
  demonstrations per task, 300 episodes and 125,307 frames total.
- Never use the rejected old RGB/RGB-D checkpoints, the old 96-episode LMDB,
  `rgbd-5.lmdb`, or historical 0610 raw data.
- Do not collect, relabel, or rebuild LMDBs. All annotations must be
  scripted/geometry ground truth; VLM labels are forbidden.
- Priority is lower than every Joint90 seed `2026091801` run, higher than
  Joint90 seeds `2026091802` and `2026091803`, and unrelated experiments must
  not be launched from this queue.

The immutable NAS backup is:

`/mnt/nas/datasets_tmp/rr_main_supplement_0906_scripted_100per_task_v1`

ModelScope dataset `huyue233/furniture-bench-main-100rollout` is a recovery
source, not a training mount. Every run reads a hash-verified local SSD/NVMe
copy. Before a new placement, inspect free space and active readers; if space
is insufficient, remove only an old user-owned, unreferenced local dataset and
record a deletion receipt, then stage from NAS with resumable rsync. This is
the same NAS-canonical/local-training lifecycle used by the current scheduler.

## Formal matrix

All conditions use train seeds `2026091801`, `2026091802`, and `2026091803`,
for 18 formal runs. Run names are
`fb_main_rgbext_<condition>_seed<seed>_formal`.

| condition | physical source LMDB | image_annotation_mode | skill | GP | colored GP | colored grasp | grasp part |
|---|---|---|---:|---:|---:|---:|---:|
| `rgb_skill` | `rgbd-skill` | `none` | true | false | false | false | false |
| `rgb_gp` | `rgbd-gp-skill` | `guidance-point` | false | true | false | false | false |
| `rgb_gp_skill` | `rgbd-gp-skill` | `guidance-point` | true | true | false | false | false |
| `rgb_colored_gp` | `rgbd-colored-gp` | `guidance-point-colored` | false | true | true | false | false |
| `rgb_grasp_part` | `rgbd-grasp-part` | `grasp-part` | false | false | false | false | true |
| `rgb_grasp_part_colored` | `rgbd-grasp-part-colored` | `grasp-part-colored` | false | false | true | true | true |

`annotate_grasp=false` for every row. `rgb_gp` and `rgb_gp_skill` share one
physical LMDB, so the campaign stages at most five physical LMDBs, never 18
copies.

Each staged LMDB must match the asset registry SHA-256 and pass all of these
gates before GPU handoff: main-supplemental lineage, 300 episodes, 125,307
frames, task counts 100/100/100, `annotation_source=scripted`, exact image
annotation mode, and equality of episode order, actions, robot state, skill,
split, and other non-image fields across conditions. Only the intended RGB
annotation patch may differ.

## Model and training contract

- Compose from the current valid supplemental RGB-D resolved configuration,
  changing only the observation path to `image/dit` and the encoder to the
  existing RGB ResNet.
- `observation_type=image`; `ImageDataset`; no `depth_image1`, `depth_image2`,
  depth tensor, or depth-normalizer statistics.
- DiT actor; ResNet18 with `pretrained=false`, `freeze=false`, and current
  GroupNorm behavior.
- `action_horizon=8`, `pred_horizon=32`, `obs_horizon=1`.
- Two-GPU DDP, global batch 512, 3,000 epochs, 100 steps per epoch, 300,000
  optimizer steps, save every 500 epochs, no early stopping.
- Actor and encoder learning rates are both `1e-4`; retain the current
  supplemental cosine schedule, warmup, image augmentation, min-max
  normalization, `pad_after`, control representation, sampler, and all other
  unspecified fields.
- `randomness=low`. The epoch-3000 final/last checkpoint is the primary
  artifact; no mid-run evaluation selects a checkpoint.

Every launch first archives a resolved Hydra configuration and proves the
exact flags above. A real single-batch audit must instantiate `ImageDataset`,
show two three-channel RGB cameras, robot state and action, a 5-D skill only
for skill conditions, and no depth data. A two-rank global-batch-512
forward/backward optimizer-step smoke must pass with finite loss and without
OOM before formal training may start.

The first run is `rgb_colored_gp` seed `2026091801`. Its one-epoch plumbing
pilot must pass the data/hash/metadata gates, ImageDataset/no-depth gate, both
DDP ranks, finite loss, normal throughput, W&B identity, checkpoint/log, and
complete host/GPU/commit/environment/command metadata. It then continues as
the same formal 3,000-epoch run. The other 17 runs are blocked on its atomic
epoch-0 gate. Interrupted runs resume only their own checkpoint and W&B run ID
without changing data, seed, condition, batch, or budget.

## Evaluation contract

Evaluate only the 18 epoch-3000 checkpoints: 18 checkpoints x 3 tasks x 36
rollouts = 1,944 rollouts. Use `n_envs=12`, `n_rollouts=36`, eval seed 0,
`randomness=low`, `max_rollout_steps=1000`, image observation,
`center-crop-224`, scripted annotation plus verification, and reward-only
physics success. Resolve policy condition flags from each checkpoint's
resolved config rather than hand editing flags.

Every result JSON records checkpoint hash, train seed, condition, task,
complete command, resolved annotation flags, scripted provenance,
`success_criterion=physics_reward`, wrist transform, RGB input size, and root
and FurnitureBench commits. Report each train seed's pooled result out of 108,
each condition's three-seed mean ± sample standard deviation, and each task's
success count out of 36.

## Runtime records

Operational manifests and live state are under
`logs/fb-main-rgbext-0918/`: `asset_registry.tsv`, `condition_contract.tsv`,
`run_queue.tsv`, `eval_queue.tsv`, fail-closed staging/launch/audit tools, and
the detailed runtime `plan.md`. Terminal checkpoints and receipts are written
under `/mnt/nas/datasets_tmp/rr_fb_main_rgbext_0918/training/`.
