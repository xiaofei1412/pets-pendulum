# 实验数据 · Experiment data

在仓库根目录运行 `python reproduce.py`，可从这四张表重算主要统计量，并生成 [四张图](figures/)。每一行来自已经完成的模拟实验。空白表示该项不适用或未记录。<br>
Run [reproduce.py](../reproduce.py) at the repository root to recompute headline statistics and redraw the [figures](figures/). All rows come from completed simulations. Blank fields are inapplicable or unrecorded.

| 文件 / File | 记录内容 | What each row represents |
|---|---|---|
| [episodes.csv](episodes.csv) | 1,480 个回合，每回合 200 步。M3 有 320 个，M4 新增 520 个，M5-E1 新增 640 个。 | One 200-step episode. M3 includes training, checkpoints, calibration and evaluation. M4 and M5-E1 add evaluations. |
| [diagnostics.csv](diagnostics.csv) | 5 次独立训练 × 3 档增益。每行汇总 B 的 8 个回合。 | One training seed and fixed gain, pooling eight B episodes. |
| [example.csv](example.csv) | B 在增益 0.8、训练种子 101、初态 3100 下的 200 步。 | One step from a single 80% torque episode. |
| [predictions.csv](predictions.csv) | M5-E1 的 160 个 B 回合。各方法在同一组状态和命令上预测下一步角速度。 | Errors for one B episode, comparing all methods on the same state and command sequence. |

## 怎样配对 · Pairing

- **固定增益 / Fixed gain**　选 `phase=eval`，按训练种子、规划种子、初态和 `gain` 配对。M4 主流直接复用 M3 的 B。第二条随机流只改变规划随机数。<br>
  Match on `train_seed`, `planner_seed`, `reset_seed` and `gain`. Use M3's B for the main comparison. The second stream reuses the same trained ensembles.
- **时变增益 / Varying gain**　M5-E1 每回合各有 100 步增益 1 和 0.6。`block` 每 50 步切换，`mix` 打乱顺序。按训练种子、初态、顺序和开局配对。<br>
  Match on training seed, reset, `order` and `start`. Both schedules have 100 steps at each gain. Average the two starts first, then eight resets per model, then five models. The contrast is **(A − M) in blocks minus (A − M) shuffled**.

## 怎样读数 · Reading the numbers

| 字段 / Field | 含义 | Meaning |
|---|---|---|
| `method` | U 随机，B 基线 PETS，K 告知真实增益，A 有条件就拟合，D 看成员分歧，R 看预测残差，M 有条件就用 0.8。 | U random, B PETS baseline, K known gain, A fit whenever eligible, D spread trigger, R residual trigger, M use 0.8 when eligible. |
| `return_cmd`, `return_env` | 前者按发出的命令计费，是主指标。后者按实际力矩计费。越高越好。 | Undiscounted return charged for the command or the applied torque, respectively. Higher is better. |
| `success`, `hold_step`, `stable_last50` | 执行后角度偏差 ≤15° 且角速度绝对值 ≤1 rad/s 算稳定。依次记录有无连续稳定 20 步、首次完成步数和最后 50 步稳定占比。 | A 20-step hold, its first completion step (one-based), and the stable fraction of the last 50 steps. |
| `bottom_count`, `saturation`, `*_ms` | 穿越最低点次数，命令绝对值 ≥1.99 的比例，本机每步决策耗时。 | Bottom crossings, fraction of near-limit commands, local decision time in ms. |
| `eligible`, `triggered`, `estimated`, `corrected` | 依次为过去 10 步命令均方根 ≥0.25、触发、实际拟合、规划增益偏离 1 的步数。 | Counts of eligible windows, triggers, fits and steps where the planner used a gain other than 1. |
| `identical_to_A` | R 和 A 在每一步的规划增益、命令、后继状态和命令奖励是否完全一致。 | Exact R/A agreement on gain, action, next state and command reward for all 200 steps. |
| `d`, `e`, `low_large` | 成员预测限幅后求标准差与集成绝对误差。两者分别 ≤ 校准中位数且 > 校准第 95 百分位时计一次。 | Spread and absolute error for next angular velocity. Count low spread and high error jointly using the normal calibration thresholds. |
| `D`, `R`, `C` | 过去 10 步的分歧、误差、命令均方根。预警统计限于合格窗口，目标是本步大误差。 | Ten-step RMS spread, error and command. Confusion counts and average precision use eligible windows only. |
| `h`, `exact`, `mae_*`, `mse_*` | 估计增益，估计值等于真实增益的次数，角速度预测的平均绝对误差与均方误差。仅评分第 10–199 步（从 0 开始）。 | Fitted gain, exact matches, mean absolute and squared errors at steps 10–199. For pooled RMSE take the square root after averaging MSE. |

这里保留了汇总计数和每个模型的平均精度（AP）。重新标定阈值或从逐步分数重算 AP 需要完整轨迹。<br>
The CSVs preserve counts and per-model AP. Recalibrating thresholds or rebuilding AP from individual scores requires the full trajectories.
