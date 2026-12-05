# Noisy-training robustness：最终图表方案

日期：2026-09-26

当前图对应单 checkpoint 实验：full rollout 每个 `Train×Eval×Task` 12 次，state bank 为 `n=24,m=1`。横轴按照真实的逐轴噪声标准差（0、3、6、12、24、48、96 mm）线性放置，以保留不同扰动等级之间的物理间隔。

## 最终保留图

四项指标分别绘制，便于在正文排版时独立调整尺寸与组合方式：

**A. Full-rollout success rate**

![Full-rollout success rate](./figures/noisy_train_noisy_eval/separate_curves/01_full_rollout_success.png)

**B. Clean-target error**

![Clean-target error](./figures/noisy_train_noisy_eval/separate_curves/02_e_gt.png)

**C. Behavioral displacement**

![Behavioral displacement](./figures/noisy_train_noisy_eval/separate_curves/03_delta_x.png)

**D. Signed guidance response**

![Signed guidance response](./figures/noisy_train_noisy_eval/separate_curves/04_g.png)

四张图分别回答任务结果、clean-target error、行为偏移和有符号响应：

- A，full-rollout overall task SR：直接展示 noisy training 的端到端抗噪收益以及 clean-performance trade-off。N3–N6 mean SR 从 Train N0 的 50.0% 提高到 Train N2/N4 的 60.4%/62.5%；worst-case SR 从 38.9% 提高到 55.6%。
- B，state-bank `E_GT`：在相同 expert state 下测量 noisy rollout 终点到 clean GT 的距离。N0 随 eval noise 增大明显恶化，而 N2/N4 更稳定；高噪声平均相对 N0 分别降低 9.4%/10.8%。
- C，state-bank `Δx`：测量 noisy rollout 和同 state clean rollout 的行为终点位移。高噪声平均相对 N0 分别降低 21.4%/18.0%，说明 noisy training 降低了动作对错误 guidance 的敏感度。
- D，state-bank `G`：报告沿 guidance perturbation 方向的有符号行为位移，并令横轴穿过 `G=0`，从而直接显示策略响应的方向和幅度。该指标作为补充行为证据，不单独承担鲁棒性结论。

这四个 panel 对应一条由行为到任务结果的论证链：`E_GT` 衡量动作终点相对 clean target 的误差，`Δx` 衡量 corrupted guidance 引起的行为偏移，`G` 补充该偏移沿扰动方向的有符号响应，full-rollout SR 则检验这些局部变化是否转化为长时程任务表现。

## 建议图注

> Noisy training reshapes the action expert's response to corrupted guidance. From fixed expert states, $E_{\mathrm{GT}}$, $\Delta x$, and the signed response $G$ characterize endpoint accuracy, behavioral displacement, and response direction as evaluation noise increases; full-rollout success measures the resulting long-horizon task outcome. Curves denote policies trained with 0, 6, or 24 mm per-axis target noise, and the horizontal axis preserves the physical spacing between evaluation-noise levels.

## 结论边界

- 当前是单 checkpoint/condition，full rollout 每 task 12 次、state bank `m=1`，图中是点估计；三 seed 版本应改为 mean 和跨 seed 区间。
- Overall full-rollout 收益主要由 round table 驱动；one leg 接近饱和，lamp 没有提升。这个 task heterogeneity 必须在正文或附录中说明。
- Stage SR 有 ceiling effect；`E_input` 不进入当前图组。`G` 的信号较弱，因此应作为 `E_GT` 与 `Δx` 的补充描述，而不单独支持机制性结论。

## 可追溯性

- 当前四张独立曲线由工作脚本生成，并输出至 `reports/figures/noisy_train_noisy_eval/separate_curves/`；整合排版确定后再并入正式可复现绘图脚本。
- 图中逐点数值及全部输入文件 SHA-256：`reports/figures/noisy_train_noisy_eval/noisy_training_robustness_curves_data.json`
- PNG：`reports/figures/noisy_train_noisy_eval/noisy_training_robustness_curves.png`
- PDF：`reports/figures/noisy_train_noisy_eval/noisy_training_robustness_curves.pdf`
- Full-rollout 输入：`logs/noisy-train-noisy-eval-20260925/full-rollout-pilot12/summaries/<train>/<seed>/<eval>/<task>.json`
- State-bank 输入：`logs/noisy-train-noisy-eval-20260925/state-bank-n24-m1-combined-v1/paired_summary.json`
