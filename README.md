# PETS 控制 Pendulum-v1

只给出摆杆的角度观测、角速度和过去发出的力矩，能否学会从下方起摆并停在竖直向上位置？这个 PyTorch 实验把 [Chua 等的 PETS](https://arxiv.org/abs/1805.12114) 迁移到 Gymnasium 单摆。先和同初态的均匀随机控制比较，再观察执行器变弱时，提前知道真实增益能否改善回报。

## 开发结果

开发训练种子 11，固定 2,000 步模型。评估初态 1100–1107，两个方法各 8 回合，每回合 200 步。命令回报越高越好。稳定要求执行后 |θ| ≤ 15° 且 |ω| ≤ 1 rad/s。

| 方法 | 平均回报 | 连续稳定 20 步的回合 | 末 50 步稳定比例中位数 |
|---|---:|---:|---:|
| 均匀随机力矩 | −1196.65 | 0/8 | 0% |
| PETS PE-TS₁ | −136.89 | 8/8 | 100% |

8 对回报都提高，平均差 +1059.76。初态 1100 从 −110.3° 起摆，第 45 步完成第一次连续 20 步稳定，第 200 步角度 −1.1°。独立训练种子 12 的 PETS 与随机控制平均回报分别为 −137.98 和 −1259.33，8 对均改善，连续稳定分别为 8/8 和 0/8。

在 RTX 5080 Laptop GPU 上，预热后的 1,600 次完整决策平均 53.94 ms，中位 53.60 ms，p95 为 56.75 ms。计时包含返回动作和 CUDA 同步，排除渲染、环境步进、单独的诊断预测和写盘。超过单摆的 50 ms 仿真步长。稳定时力矩仍有明显波动，不能据此宣称实时或平滑控制。

### 增益降至 0.8 时，等 10 步还来得及吗？

B 继续按正常电机规划。K 和 K10 分别从第 0 和第 10 个决策时刻起获知真实增益。以下为每个模型在相同 8 个初态上的平均命令回报，三个方法全部完成连续稳定 20 步。

| 训练种子 | B | K | K10 | K−B | K10−B | K−K10 |
|---|---:|---:|---:|---:|---:|---:|
| 11 | −201.79 | −184.84 | −169.41 | +16.95 | +32.38 | −15.42 |
| 12 | −187.59 | −169.68 | −169.83 | +17.91 | +17.76 | +0.16 |

16 对中 K10 有 15 对优于 B，两个种子的配对差中位数只有 +0.57 和 +0.41。按全部配对差求和，初态 1101 和 1104 贡献了约 98.7% 的净改善。开发结果表明等 10 步后仍有干预空间。两个种子的 K−K10 方向不同，不能推断推迟获知更好。

### 从实际反馈估计，收益还在吗？

A 每次在历史合格时估计，R 仅在历史残差超阈时估计。正常与衰减工况均独立跑完整回合。下表按两个模型各 8 对先求均值，再等权平均。

| 工况 | 训练 11 的 R−B | 训练 12 的 R−B | 平均 R−B | 16 对中位数 | 平均 R−A |
|---|---:|---:|---:|---:|---:|
| 增益 0.8 | +32.70 | +17.67 | +25.18 | +0.32 | 0 |
| 正常 | +0.099 | 0 | +0.049 | 0 | −0.004 |

衰减时 16 对 R−B 均为正。其中 3 对少穿过一次最低点，合计贡献 98.04% 的净差。R 在 3,040 个合格窗口全部触发，实际使用非 1 增益 3,020 次，动作与 A 逐步相同。正常时 R 触发 144 次，实际修正 15 次。当前两份开发模型支持历史修正带来收益，尚未观察到残差门控的额外控制收益。窗口相互重叠，不能当作独立重复实验。

固定权重，仅交换规划流，K10−B 的平均差在模型 11 从 +32.38 变为 +16.84，在模型 12 从 +17.76 变为 +1.08。大幅改善对搜索随机性敏感。换流只检查了 B/K10。另在正常工况将粒子传播替换为集成均值传播 PE-E，16 对中 10 对改善、6 对下降，平均差 −0.34，两个模型决策耗时中位数约 43 ms。

## 本机复跑

在仓库目录运行。下面使用 Windows PowerShell、Python 3.14 和 [PyTorch 2.10 的 CUDA 12.8 安装源](https://pytorch.org/get-started/previous-versions/)。CPU 环境将 cu128 换成 cpu。已有匹配环境可从检查命令开始。

```powershell
py -3.14 -m venv ..\.venv
$python = '..\.venv\Scripts\python.exe'
& $python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
& $python -m pip install -r requirements.txt
$stamp = Get-Date -Format yyyyMMdd_HHmmss
$run = "../runs/${stamp}_M1_seed11"
& $python experiment.py check "../runs/${stamp}_M0_checks"
& $python experiment.py run $run
& $python experiment.py plot $run
```

`check` 在真实环境检查时序、渲染、封装，再用可控的假模型检查规划。未训练网络的 CPU/GPU 计时只用于选设备。若检测到 CUDA，`run` 默认使用 GPU，可附加 `--device cpu`。两个命令各自创建新目录，拒绝覆盖旧运行。`plot` 只读取既有回合和帧，重画到 `figures/`。跨设备、驱动和软件版本的随机流及浮点结果可能不同。

### 执行器衰减的开发对照

接上面的种子 11 基线目录。先核验增益为 1 的 B、K 与旧 B 逐步一致，再确认种子 12 正常评估至少 6 对改善且末 50 步稳定比例中位数 ≥80%。若检查失败先查原因。后两组衰减评估复用各自的最终权重。各次运行使用新目录。

```powershell
$normal12 = "../runs/${stamp}_normal12"
$weak11 = "../runs/${stamp}_shift11"
$weak12 = "../runs/${stamp}_shift12"
& $python experiment.py equivalence "../runs/${stamp}_equiv" --baseline $run
& $python experiment.py run $normal12 --train-seed 12
& $python experiment.py plot $normal12
& $python experiment.py shift $weak11 --train-seed 11 --baseline $run
& $python experiment.py shift $weak12 --train-seed 12 --baseline $normal12
& $python experiment.py report "../runs/${stamp}_pairs" --inputs $run $normal12 $weak11 $weak12
```

执行器只施加 0.8 倍命令。B 全程假设增益为 1，K 从 t=0 获知 0.8，K10 从 t=10 才获知，三者的规划预算一致。只在预测动力学时缩放模型输入。命令回报按原始命令计费，另存按执行力矩计费的环境奖励。K 与 K10 直接获知真实增益，仅作诊断参照。每个训练种子与初态组合共享同一组 CEM、模型分派和粒子噪声随机流。控制决策改变后，候选动作和真实轨迹可以分叉。

`report` 离线读取两个正常、两个衰减目录，输出每个初态的 `metrics.csv`、`paired.csv`，按训练种子汇总的 `groups.csv`、`by_seed.csv` 及 `figures/paired.png`。全程与 t=0–9、10–49、50–199 分开列。饱和率按 |u|≥1.99，动作变化按 |uₜ−uₜ₋₁| 的平均值，归入 t 所在时段。首次稳定记录连续 20 步完成时的步数，未达成留空。计时保留全部决策，另给每回合去掉首步的均值。逐个去掉一个初态只用于检查均值对单个回合的敏感性。

### 从历史反馈估计增益

接上面的四个基线目录，在同一个父目录下为新批次取名。按下面的顺序运行，先用独立正常初态 1200–1209 取得阈值，再用 1100–1107 做配对。所有评估都加载各自的 2,000 步权重与归一化器。

```powershell
$prefix = "../runs/$(Get-Date -Format yyyyMMdd_HHmmss)"
& $python experiment.py verify "${prefix}_verify" --device cpu
$normal = @{11=$run; 12=$normal12}
foreach ($s in 11,12) {
    & $python experiment.py calibrate "${prefix}_cal$s" --train-seed $s --baseline $normal[$s]
}
$diag = "${prefix}_diagnose"
& $python experiment.py diagnose $diag --inputs $run $normal12 $weak11 $weak12 "${prefix}_cal11" "${prefix}_cal12"
foreach ($s in 11,12) {
    & $python experiment.py adaptive "${prefix}_adaptive$s" --train-seed $s --baseline $normal[$s] --diagnosis $diag
}
foreach ($mode in 'swap','expect') {
    foreach ($s in 11,12) {
        & $python experiment.py $mode "${prefix}_$mode$s" --train-seed $s --baseline $normal[$s]
    }
}
& $python experiment.py control "${prefix}_control" --inputs $run $normal12 $weak11 $weak12 `
    "${prefix}_adaptive11" "${prefix}_adaptive12" "${prefix}_swap11" "${prefix}_swap12" "${prefix}_expect11" "${prefix}_expect12"
```

- [adapt.py](adapt.py) 在决策 t 仅查看已完成的 t−10 至 t−1。用原命令预测下一角速度，各成员先限幅到 ±8 rad/s，再算分歧 d 和绝对残差 e。D、R、C 分别是窗口内 d、e、命令的均方根。C ≥ 0.25 N·m 才能估计。A 在历史完整后常开，R 还要求历史残差严格超过该模型的正常合格窗口第 95 百分位。
- 估计器已知偏移类型为乘性衰减。它在 0.50 至 1.00、步长 0.05 的网格上最小化过去十步的角速度预测均方误差加 0.001(h−1)²，平分时取更接近 1 的值。真实增益恰好在网格内。未估计时回退为 1。只将 h 乘到规划模型的动作输入中。
- `diagnose` 对同一 B 轨迹输出独立校准、事件、预警及反事实一步预测。单步 d 不高于正常中位数且 e 高于正常第 95 百分位记为低分歧大误差。分位数采用线性插值。预警比较用历史 D、R、C 预测当前 e 是否超界。PR-AUC 用梯形积分，另列平均精确率，分数相同的一起纳入。无正例时召回和 PR-AUC 留空。主结果用 `bounded=True`，未限幅敏感性另行校准。
- `adaptive` 各自从 reset 开始执行 A 和 R。逐步记录 `eligible`、`triggered`、`estimated` 和 `corrected`，分别表示激励合格、门控打开、实际估计、规划增益偏离 1。回合门控率分母为 200。两组决策开销包含处理反馈、原命令预测和实际拟合，`prediction_ms` 已计入 `monitor_ms` 和 `latency_ms`。
- `swap` 固定模型，交换 CEM、成员分派和高斯噪声三条流，只跑衰减下的 B/K10。`expect` 在正常条件下运行 PE-E，每候选只传播一个状态，取五成员增量均值，无采样噪声。与 B 共用 CEM 初始分布、随机流和搜索预算，选择不同精英后候选可以分叉。
- `control` 只读回放。主表 `paired.csv` 保留逐对与分段命令回报差，`by_seed.csv` 按模型汇总，`pooled.csv` 对模型等权。交换流和 PE-E 单列在 `swap_*`、`expect_*`。过底指相邻角度在 ±π 处跨界，先核对每步短弧小于 π。过底和连续稳定记完成步数，首次报警和修正记从 0 开始的决策 t。过底分类仅用于事后描述。

### v1.0 正式入口与 M3 回放

[formal.py](formal.py) 要求本地有经核对的 v1.0 协议原件 `../internal/PLAN.md` 和上文开发回合。该协议未随代码发布。运行前检查协议 SHA-256、开发回归、源码快照及配对清单，沿用同一软件与硬件环境。示例使用 PowerShell，命令失败时停止，保留本轮目录。

```powershell
$m3 = "../runs/$(Get-Date -Format yyyyMMdd_HHmmss)_M3"
$dev = @($run, $normal12, $weak11, "${prefix}_cal11", "${prefix}_cal12", $diag, "${prefix}_adaptive11", "${prefix}_swap11")
& $python experiment.py preflight "${m3}_preflight" --inputs @dev
if ($LASTEXITCODE) { throw 'preflight' }
& $python experiment.py matrix "${m3}_matrix" --inputs "${m3}_preflight"
if ($LASTEXITCODE) { throw 'matrix' }
$batches = @()
foreach ($seed in 101..105) {
    $folder = "${m3}_seed$seed"
    & $python experiment.py m3 $folder --train-seed $seed --inputs "${m3}_matrix"
    if ($LASTEXITCODE) { throw "m3 $seed" }
    $batches += $folder
}
& $python experiment.py m3-report "${m3}_report" --inputs "${m3}_matrix" @batches
```

- `preflight` 在开发数据上重训种子 11，对照四个快照和整回合记录。CUDA 版本用 CUDA Graph 重放固定形状的粒子传播，随机采样、精英筛选和更新仍在图外。`matrix` 只生成配置、随机流和任务键。只有 `keys.csv` 进入本阶段运行。
- 每个模型训练 2,000 步。早期快照仅评估 3100–3103，最终快照的正常 B 复用这四个初态画学习曲线。正常校准用 2100–2109。最终评估用 3100–3107，在正常条件跑 U，在 1.0、0.8、0.6 跑 B。U 仅随机选动作，旁路记录末模型的预测。五批共 64,000 环境步，独立记录开发和接口测试预算。
- `m3-report` 只读上述目录。[回报与配对](m3_report.py)输出 `learning.png`、`groups.csv` 和 `paired.csv` 等。[离线诊断](diagnosis.py)输出 `thresholds.json`、`steps.csv`、`events.csv`、`posture.csv`、`warnings.csv` 和 `scatter.png` 等。按模型和工况计算预警，主口径为 `bounded=True`、`subset=eligible`。前十步没有完整历史。拟合增益只对原命令做一步预测，不改变已执行的动作，不能据此推算闭环回报。

### v1.0 闭环评估与 M4 回放

[M4 入口](m4.py)使用已归档的 M3 数据。需保留原协议、`7219485` 版 M3 的源码快照、五个模型目录、清单、离线报告及同目录的 `audit.json`。检查会绑定原版源码哈希和阈值文件，另核验当前版本；这些本机归档未随代码发布。下例沿用上文变量，其中 `$m3` 指向原始 M3 路径前缀，`$weak11` 指向开发期的 0.8 评估。若已收集数据，只需按原目录顺序向最后一条命令传入检查目录、五批结果并使用新的输出目录。

```powershell
$m4 = "../runs/$(Get-Date -Format yyyyMMdd_HHmmss)_M4"
$gate = "${m4}_check"
& $python experiment.py m4-check $gate --baseline $weak11 --inputs "${m3}_matrix" "${m3}_report"
if ($LASTEXITCODE) { throw 'm4-check' }
$runs = @()
foreach ($s in 101..105) {
    $out = "${m4}_seed$s"
    & $python experiment.py m4 $out --train-seed $s --inputs $gate
    if ($LASTEXITCODE) { throw "m4 $s" }
    $runs += $out
}
& $python experiment.py m4-report "${m4}_report" --inputs $gate @runs
```

主规划流复用 M3 的 120 回合 B。新增三种增益下的 A、D、R，两档衰减的知情 K，以及 0.8 下第二规划流的 B、R，共 520 个 200 步回合。K 从 t=0 起在模型预演中使用真实增益，命令在环境端只缩放一次。正常 K 引用 B，0.8 的 F 引用 A，引用均记零新增步。第二流只更换 CEM、成员分派和采样噪声，同一模型只算一次训练。

[离线报表](m4_report.py)的主终点在 `paired.csv` 取 `stream=main, gain=0.8, contrast=R-B, period=all`。先对同一训练种子的 8 个固定初态求均值，再对 5 个种子等权平均。`streams.csv`、`bottoms.csv` 和 `leave_one_out.csv` 分别记录换流、过底和逐一留出结果。[配对图和各组控制图](m4_plots.py)只读回合汇总表。

### M5-E1 时间结构探索

本地复核在已冻结的模型、阈值和正式实验之外另记步数。需要原协议、探索方案和运行存档。命令使用未占用的输出名，`$dev11` 为原开发回归目录，`$matrix`、`$report3`、`$report4` 依次为 M3 锁定清单、M3 离线报告、M4 离线报告。旧阶段的复跑需使用各自源码版本及同环境存档。

```powershell
$e1 = "../runs/$(Get-Date -Format yyyyMMdd_HHmmss)_E1"
& $python experiment.py m5-check "${e1}_check" --baseline $dev11 --inputs $matrix $report3 $report4
if ($LASTEXITCODE) { throw 'm5-check' }
$batches = @()
foreach ($s in 101..105) {
    $out = "${e1}_seed$s"
    & $python experiment.py m5 $out --train-seed $s --inputs "${e1}_check"
    if ($LASTEXITCODE) { throw "m5 $s" }
    $batches += $out
}
& $python experiment.py m5-report "${e1}_report" --inputs "${e1}_check" @batches
```

[入口](m5.py)在开发验收后冻结 160 条序列和 640 个回合键。每条序列包含 100 步正常、100 步 60% 力矩，按 50 步分块或固定首步后打乱。两个开局互补。每回合重置历史，切换时继续用已有历史。B 不补偿，M 在十步命令 RMS 达标时固定用先验均值 0.8，A 用历史估计，R 另需残差超阈。M 的固定赋值不算拟合。

[闭环表](m5_report.py)的探索量 T 为分块的 A−M 减打乱的 A−M，先平均两个开局，再依次平均八个初态和五个模型。见 `t_components.csv` 和 `pooled.csv` 中的 `block-mix / both / A-M / all`。[机制表](m5_mechanism.py)的 `b_` 列仅比较原版 B 相同状态和命令上的预测，汇总从 t=10 开始。两类结果分开解释。

## 复现范围

1. 第一回合均匀随机采样 200 步。每个训练回合结束后，用目前为止所有训练转移更新模型。后九回合由 PETS 控制。最终用第 2,000 步更新后的固定快照评估，评估轨迹不参与训练。
2. [model.py](model.py) 用 5 个独立初始化的三隐藏层网络，每层 128 单元，SiLU 激活。输入为 cos θ、sin θ、ω、u，学习短弧 Δθ 和 Δω 的对角高斯分布。输入和目标都用训练数据归一化。高斯负对数似然省略常数和 1/2，带平滑 log 方差边界及正则。每次更新每成员有放回抽取等长数据，10 轮内只洗牌。Adam 学习率 0.001，批量 64，权重和优化器热启动。
3. [planner.py](planner.py) 全程只用学到的动力学做预测。每条候选序列 20 个粒子，每个预测步重新均衡随机分配，5 个网络各处理 4 个。粒子共享候选动作，独立采样增量。按 25 项未折扣奖励的粒子均值最大化。CEM 每轮 200 个候选、20 个精英，保留旧均值与方差的 0.1，固定迭代 4 轮。截断高斯限制在 ±2 标准差，靠近边界时缩小采样方差。只执行最终均值序列首项，余项左移补零，下一步从新观测重规划，初始方差重置为 1。
4. [experiment.py](experiment.py) 统一管理配置、随机流、环境与训练评估。依 [Gymnasium 1.3.0 的单摆实现](https://github.com/Farama-Foundation/Gymnasium/blob/v1.3.0/gymnasium/envs/classic_control/pendulum.py) 在动作前计分，奖励为 −(θ² + 0.1ω² + 0.001u²)，θ 回绕至 ±π 内。无额外终端项。动作限幅 ±2 N·m，角速度限幅 ±8 rad/s。

论文图 3 使用 PE-TS₁，作者代码[默认配置](https://github.com/kchua/handful-of-trials/blob/77fd8802cc30b7683f0227c90527b5414c0df34c/dmbrl/config/default.py)选 TS∞。这里取前者。作者的 [Cartpole 配置](https://github.com/kchua/handful-of-trials/blob/77fd8802cc30b7683f0227c90527b5414c0df34c/dmbrl/config/cartpole.py) 使用小车起摆、3×500 单元、5 轮训练和 400/40/5 的 CEM 预算。本实验改变了任务、奖励时序、网络宽度、初始化、目标标准化、批量、训练与搜索预算。结果只描述该单摆上的算法迁移。作者实现参考版本为 [77fd880，MIT](https://github.com/kchua/handful-of-trials/blob/77fd8802cc30b7683f0227c90527b5414c0df34c/LICENSE)，环境遵循 [Gymnasium MIT 许可](https://github.com/Farama-Foundation/Gymnasium/blob/v1.3.0/LICENSE)。

## 如何核对一次运行

- `manifest.json` 保留配置、种子映射、源码哈希、环境、设备、训练耗时和计时统计。`source/` 是运行时源码副本。
- `episodes.csv` 按 train / eval 区分。U 表示随机控制，B 表示 PETS。`checkpoint_step` 是回合开始时的模型训练步数，U 记 0。`trajectory` 指向包含模型种子、快照、增益、方法和初态的轨迹。
- `checkpoints/` 在 200、600、1,000、2,000 步保存成员权重、方差边界和归一化器。`train/` 与 `eval/` 分开存放 NPZ。按步保存观测、命令、后继观测、两种奖励和终止标志。所有规划组的 `delta_mean` 和 `delta_var` 均按未修正命令计算，维度为 [步, 成员, 2]，单位按物理增量及其平方恢复。`omega_bounded` 将 `omega_raw` 的每个成员下一角速度先限幅再供聚合。`model_gain` 是实际用于规划的增益，`effective_correction_rate` 记录其偏离 1 的比例。
- `frames/` 保存固定初态 1100 的两组 Gymnasium RGB 原帧，从 reset 到第 200 步共 201 帧。图中间时刻取 B 首次从 |θ| > 60° 进入 |θ| ≤ 60°，两组帧号相同。[plots.py](plots.py) 同时输出配对结果、角度、角速度及命令曲线。
