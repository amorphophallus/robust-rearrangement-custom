# Joint90 AutoMate eval protocol audit (2026-09-23)

## 结论

当前 `joint90-automate-validation12-0922` 的 700 个 task-condition 结果使用了错误的评测初始化协议，不能进入正式 Joint90 ID/OOD 表格。错误不是 checkpoint、split 或 annotation provenance，而是把 AutoMate joint-training 数据采样合同 `training2x + training/SBC` 错当成了正式评测合同。规定的正式协议是 `default1 + hardest`：default ×1 reset noise、每个 asset 固定 curriculum upper bound、SBC 关闭。

因此，现有 AutoMate ID90/Test10 成功率以及基于它们得到的 `OOD > ID`、首步/后续成功分解只能保留为错误协议诊断，不能作为模型泛化结果。此前的数据集 task-level 泄露检查仍然有效，但它不能挽救错误 reset protocol 下的性能数字。

## 规定协议与实际协议

| 项目 | 规定的 formal eval | 实际运行 |
|---|---|---|
| client 参数 | `--randomness-profile default1` | `--randomness-profile training2x` |
| fixed asset position noise | `[0.05, 0.05, 0.05]` m | `[0.10, 0.10, 0.10]` m |
| fixed asset orientation range | `10°` | `20°` |
| held asset position noise | `[0.01, 0.01, 0.01]` m | `[0.02, 0.02, 0.02]` m |
| observation position noise | `[0.001, 0.001, 0.001]` m | `[0.002, 0.002, 0.002]` m |
| curriculum 参数 | `--curriculum-mode hardest` | `--curriculum-mode training` |
| curriculum 状态 | 每个 asset 固定 upper bound | progressive SBC state |
| `if_sbc` | `false` | `true` |
| 结果语义 | `automate_paper_default1_hardest_curriculum` | `training_2x_sbc` |
| annotation | scripted | scripted |
| success predicate | AutoMate official predicate | AutoMate official predicate |

规定来源：

- [`automate_multitask_generalist_comparison_0914.md`](automate_multitask_generalist_comparison_0914.md) 第 26、71、233、256 行明确规定 default ×1、fixed-hardest、SBC-off 和 `automate_paper_default1_hardest_curriculum`。
- [`iclr2026_experiment_results_story.md`](iclr2026_experiment_results_story.md) 第 240 行再次登记 AutoMate 使用 default ×1、fixed-hardest、SBC-off。
- `automate_eval_client.py` 自身的 CLI help 也明确说明 `hardest` 才是匹配 AutoMate paper evaluation 的模式；`training` 保留 progressive SBC。

实际运行证据：

- `run_bch_joint90_automate_validation12.sh` 第 69–71 行把审计硬编码为 `training2x`、`training_2x_sbc`、`curriculum.mode=training`、`sbc_enabled=true`。
- 同一脚本第 98 行把错误设置写入 run metadata，第 131 行显式传入 `--randomness-profile training2x --curriculum-mode training`。
- 700 个结果 JSON 的全量扫描只出现一个配置元组：`('training2x', 'training_2x_sbc', 75)`。

## First-step success 实证核对

| 面板 | 结果文件 | Rollouts | Success | Step-1 success | 初始 task_success | 初始 inserted_height |
|---|---:|---:|---:|---:|---:|---:|
| 本次错误 Joint90 ID90/Test10 | 700 | 8,400 | 4,472 | 3,704（44.10% of all；82.83% of successes） | reset 后锁存值被清零，不能作为物理初态证明 | 成功样本中 94.2% 初态已满足 height 条件 |
| 既有正确 default1+hardest 面板 | 800 | 9,600 | 6,048 | 8（0.083% of all；0.132% of successes） | 0 | 0 |

正确面板为 `logs/automate-paper-hardest-eval-0914/paper_default1_all_conditions/`，800/800 JSON 均解析为 `default1`、`automate_paper_default1_hardest_curriculum`、`curriculum.mode=hardest`、`sbc_enabled=false`。它使用历史 checkpoint/100-task 面板，因此这里不拿成功率与当前 Joint90 checkpoint 作直接比较；它只用于验证正确 reset protocol 下不应大规模出现 first-step success。

当前错误 client 在 reset 后执行了 `raw_env.ep_succeeded.zero_()`，然后在第一条 action 后重新计算官方判据。训练期 SBC 初始化会让大量样本在 reset 时已经满足 `inserted_height` 或非常靠近 alignment threshold，于是第一条 action 后立即锁存 success。官方 predicate 的宽松性会放大这个问题，但不是主要协议根因：正确 default1+hardest 面板使用同一类 predicate，step-1 success 仍只有 8/9600。

## 对现有结论的影响

1. 当前表中的 14 行 AutoMate ID90/Test10 aggregate 必须标记为 `invalid protocol`，原始计数只作为诊断保留。
2. `OOD > ID` 不能继续解释为 Test10 更容易或模型具有更强 OOD 泛化；首先必须用正确协议重跑。
3. Train90/Test10 的冻结 split、episode-selection index 和 checkpoint episode count 仍支持“未发现 task-level 数据泄露”，但这是数据审计结论，不是性能结论。
4. `rgbd_colored_gp` 曾使用混合 `num_envs`，也是次级混杂；正式重跑应在 ID/Test 间固定相同并行数和 rollout seed 展开方式。

## 正确重跑合同

每个 AutoMate cell 至少要求：

```text
--randomness-profile default1
--curriculum-mode hardest
annotation_source == scripted
randomness_semantics == automate_paper_default1_hardest_curriculum
resolved_curriculum.mode == hardest
sbc_enabled == false
resolved_curriculum.curr_max_disp_m == resolved_curriculum.upper_bound_m
initial_stage_success_rates.task_success == 0
initial_stage_success_rates.inserted_height == 0
n_rollouts == 12
complete == true
rollout errors == 0
```

ID90 与 Test10 还必须固定相同 `num_envs` 和 seed schedule。任何一项不满足都不得写入正式汇总表。
