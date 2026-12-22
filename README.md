# PETS 控制 Pendulum-v1

只给出摆杆的角度观测、角速度和过去发出的力矩，能否学会从下方起摆并停在竖直向上位置？这个 PyTorch 实验把 [Chua 等的 PETS](https://arxiv.org/abs/1805.12114) 迁移到 Gymnasium 单摆，用相同初态下的均匀随机控制作参照。当前只测正常执行器。

## 开发结果

开发训练种子 11，固定 2,000 步模型。评估初态 1100–1107，两个方法各 8 回合，每回合 200 步。命令回报越高越好。稳定要求执行后 |θ| ≤ 15° 且 |ω| ≤ 1 rad/s。

| 方法 | 平均回报 | 连续稳定 20 步的回合 | 末 50 步稳定比例中位数 |
|---|---:|---:|---:|
| 均匀随机力矩 | −1196.65 | 0/8 | 0% |
| PETS PE-TS₁ | −136.89 | 8/8 | 100% |

8 对回报都提高，平均差 +1059.76。初态 1100 从 −110.3° 起摆，第 45 步完成第一次连续 20 步稳定，第 200 步角度 −1.1°。这是单次训练在多个初态上的开发结果，跨训练种子稳定性及执行器衰减尚待验证。

在 RTX 5080 Laptop GPU 上，预热后的 1,600 次完整决策平均 53.94 ms，中位 53.60 ms，p95 为 56.75 ms。计时包含返回动作和 CUDA 同步，排除渲染、环境步进、单独的诊断预测和写盘。超过单摆的 50 ms 仿真步长。稳定时力矩仍有明显波动，不能据此宣称实时或平滑控制。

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

## 复现范围

1. 第一回合均匀随机采样 200 步。每个训练回合结束后，用目前为止所有训练转移更新模型。后九回合由 PETS 控制。最终用第 2,000 步更新后的固定快照评估，评估轨迹不参与训练。
2. [model.py](model.py) 用 5 个独立初始化的三隐藏层网络，每层 128 单元，SiLU 激活。输入为 cos θ、sin θ、ω、u，学习短弧 Δθ 和 Δω 的对角高斯分布。输入和目标都用训练数据归一化。高斯负对数似然省略常数和 1/2，带平滑 log 方差边界及正则。每次更新每成员有放回抽取等长数据，10 轮内只洗牌。Adam 学习率 0.001，批量 64，权重和优化器热启动。
3. [planner.py](planner.py) 全程只用学到的动力学做预测。每条候选序列 20 个粒子，每个预测步重新均衡随机分配，5 个网络各处理 4 个。粒子共享候选动作，独立采样增量。按 25 项未折扣奖励的粒子均值最大化。CEM 每轮 200 个候选、20 个精英，保留旧均值与方差的 0.1，固定迭代 4 轮。截断高斯限制在 ±2 标准差，靠近边界时缩小采样方差。只执行最终均值序列首项，余项左移补零，下一步从新观测重规划，初始方差重置为 1。
4. [experiment.py](experiment.py) 统一管理配置、随机流、环境与训练评估。依 [Gymnasium 1.3.0 的单摆实现](https://github.com/Farama-Foundation/Gymnasium/blob/v1.3.0/gymnasium/envs/classic_control/pendulum.py) 在动作前计分，奖励为 −(θ² + 0.1ω² + 0.001u²)，θ 回绕至 ±π 内。无额外终端项。动作限幅 ±2 N·m，角速度限幅 ±8 rad/s。

论文图 3 使用 PE-TS₁，作者代码[默认配置](https://github.com/kchua/handful-of-trials/blob/77fd8802cc30b7683f0227c90527b5414c0df34c/dmbrl/config/default.py)选 TS∞。这里取前者。作者的 [Cartpole 配置](https://github.com/kchua/handful-of-trials/blob/77fd8802cc30b7683f0227c90527b5414c0df34c/dmbrl/config/cartpole.py) 使用小车起摆、3×500 单元、5 轮训练和 400/40/5 的 CEM 预算。本实验改变了任务、奖励时序、网络宽度、初始化、目标标准化、批量、训练与搜索预算。结果只描述该单摆上的算法迁移。作者实现参考版本为 [77fd880，MIT](https://github.com/kchua/handful-of-trials/blob/77fd8802cc30b7683f0227c90527b5414c0df34c/LICENSE)，环境遵循 [Gymnasium MIT 许可](https://github.com/Farama-Foundation/Gymnasium/blob/v1.3.0/LICENSE)。

## 如何核对一次运行

- `manifest.json` 保留配置、种子映射、源码哈希、环境、设备、训练耗时和计时统计。`source/` 是运行时源码副本。
- `episodes.csv` 按 train / eval 区分。U 表示随机控制，B 表示 PETS。`checkpoint_step` 是回合开始时的模型训练步数，U 记 0。每个评估初态各一条 U 和 B。
- `checkpoints/` 在 200、600、1,000、2,000 步保存成员权重、方差边界和归一化器。`train/` 与 `eval/` 分开存放 NPZ。按步保存观测、命令、后继观测、两种奖励和终止标志。B 的 `delta_mean` 和 `delta_var` 维度为 [步, 成员, 2]，单位按物理增量及其平方恢复。无门控或修正，相关比率记 0。
- `frames/` 保存固定初态 1100 的两组 Gymnasium RGB 原帧，从 reset 到第 200 步共 201 帧。图中间时刻取 B 首次从 |θ| > 60° 进入 |θ| ≤ 60°，两组帧号相同。[plots.py](plots.py) 同时输出配对结果、角度、角速度及命令曲线。
