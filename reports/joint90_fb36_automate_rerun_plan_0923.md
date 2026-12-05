# Joint90 FB36 + AutoMate formal rerun plan (2026-09-23)

> **2026-09-25 camera-sync audit:** the replacement AutoMate run described
> below is also invalid for visual-policy metrics because its bch_4090
> compatibility workaround disabled Fabric and froze rendered RGB-D geometry
> while physics advanced. See
> [the camera-sync audit](automate_eval_camera_sync_audit_0925.md). The
> FurnitureBench panel remains valid.

## Status and disposition

- The former AutoMate run root `joint90-automate-validation12-0922` is globally invalid because it used `training2x + curriculum_mode=training + SBC-on`. Its 700 JSON files remain diagnostic-only and its formal completion marker is retired.
- FurnitureBench is extending every one of the 21 condition-task cells from 12 to 36 rollouts in `joint90-fb-validation36-joint-protocol-v2-0923`.
- The replacement AutoMate run is queued behind FB at `joint90-automate-validation12-default1-hardest-0923`. It will not overlap FB and will not dynamically alter parallelism.

## Frozen FurnitureBench protocol

| Field | Fixed value |
|---|---|
| Matrix | 7 conditions × 3 tasks |
| Existing cohort | 12 rollouts, seed 0 |
| Supplement cohort | 24 rollouts, seed 12 |
| Combined budget | 36 rollouts/cell; 756 total |
| Environments | 12 |
| Randomness | `low` |
| Max steps | 1000 |
| Annotation | `scripted`, verification enabled |
| Success | `physics_reward` |
| Front camera | `original` |
| Wrist preprocessing | raw 240×320 → synchronized center crop 224×224, no interpolation |
| Depth | RGB=`not_applicable`; RGB-D=`positive_meters` through verified `abs()` code path |
| Root commit | `9dff9a4f8d9287345511a287a4ba88ff80954fda` |
| FurnitureBench commit | `7d57047689fe86f24ad3ba362693ce3d34b19e9d` |
| tmux | `rr_bch4090_joint90_fb_validation36_0923` |

Every combined JSON must preserve both source paths/counts and pass the checkpoint, camera, depth, annotation-policy, tracking and rollout-count contract before it is admitted to the final table.

## Frozen AutoMate protocol

| Field | Fixed value |
|---|---|
| Matrix | 7 conditions × (Train90 + Test10) = 700 cells |
| Rollouts | 12/cell; 8,400 total |
| `num_envs` | 12 for every cell; one vector batch |
| `start_seed` | `9143000` for every cell |
| Max steps | 75 |
| Randomness | `default1` |
| Resolved reset noise | fixed asset position 0.05 m; orientation 10°; held asset position 0.01 m; observation position 0.001 m |
| Curriculum | `hardest`; each asset fixed at curriculum upper bound |
| SBC | disabled (`if_sbc=false`) |
| Annotation | `scripted` |
| Success | AutoMate/IsaacLab official predicate; stage metrics retained |
| Split order | each condition: ID90 in frozen-file order, then Test10 in frozen-file order |
| Train90 SHA-256 | `e804fa0dd91e81a5bf261836de08006873cc65503e931d132edc8e340f79c61a` |
| Test10 SHA-256 | `4ccf9ed4e97df0cb1f3945494e4bd6437ff6205bf38a7bf5e643cb672c0c8d90` |
| RR commit | `9dff9a4f8d9287345511a287a4ba88ff80954fda` |
| IsaacLab commit | `94f05712105c3fd1458a66a120bbb98ebb53deaa` |
| Eval client SHA-256 | `9e64b96c3f2ae62cd5db666f6a6e3a16af604fb652c27ba02cce48baace88c3d` |
| Actor server SHA-256 | `ee90b621929143ae4f5dabe95bb97bcf6e7ac9b6208944bb3fbd34969052dbb2` |
| Action adapter SHA-256 | `ecc9716c65ad6ca919a32ce328a52edfffbd77d087b8fc311dd4b35eb7822d9c` |

The queue starts only after the FB global completion marker exists and GPU free memory is at least 20,000 MiB for three consecutive checks. If memory is lower, it waits; it never reduces `num_envs`. All tasks run sequentially on GPU0 under a dedicated lock.

### Per-cell fail-closed gate

Each result must satisfy all of the following before its `COMPLETE` marker is written:

```text
complete == true
n_rollouts == 12
num_envs == 12
start_seed == 9143000
max_steps == 75
randomness_profile == default1
randomness_semantics == automate_paper_default1_hardest_curriculum
resolved_curriculum.mode == hardest
sbc_enabled == false
curr_max_disp_m == upper_bound_m
initial_stage_success_rates.task_success == 0
initial_stage_success_rates.inserted_height == 0
annotation_source == scripted
rollout errors == 0
checkpoint path and SHA match the frozen manifest
```

The global marker additionally requires exactly 700 result JSON files and 700 validated per-cell completion markers.

## ETA basis

- FB observed rate after the first seven completed cells: approximately 3.1 minutes/cell including model/simulator startup. Fourteen cells remained at 16:56, giving a central completion estimate around **17:40 on 2026-09-23**, with a conservative window of **17:35–18:00**.
- The correct historical `default1 + hardest` panel used the same 12 environments and seed for every cell. Its mean rollout phase was 33.6 seconds/cell. On bch_4090, the earlier 12-env run measured approximately 15.5 seconds/cell of actor/Isaac startup and teardown overhead, implying about 49 seconds/cell.
- For 700 AutoMate cells this gives 9.5 hours of central wall time. Including cache variance, task difficulty and retry margin, budget **10–12 hours after FB completes**.
- Central AutoMate completion estimate: **04:00 on 2026-09-24**. Conservative window: **03:30–06:00 on 2026-09-24**.
