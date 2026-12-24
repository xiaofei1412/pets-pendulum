# PETS 单摆实验 ｜ 电机变弱，摆杆还能站住吗？

**中文** · [English](README.en.md)　｜　[交互回放 ↗](https://xiaofei1412.github.io/pets-pendulum/) · [技术报告](docs/report-zh.pdf) · [数据与图表](results/)

控制器要求电机出 2 N·m，实际只得到 1.6。它看不到电机变弱了，只能看见摆杆没到预想的位置。**用最近十步的反馈修正下一次规划，有多大用？**

[![在第 64 步，一根摆杆离竖直还差 86°，另一根只差 2°。点击回放。](results/figures/replay-zh.png)](https://xiaofei1412.github.io/pets-pendulum/?case=turn)

图中是改善最大的一局。点击图片可以播放、拖动时间轴，或切换到[预选样本](https://xiaofei1412.github.io/pets-pendulum/?case=main)、[先稳后倒](https://xiaofei1412.github.io/pets-pendulum/?case=stress)和[修正后更慢](https://xiaofei1412.github.io/pets-pendulum/?case=mix)。六组均来自已记录的仿真。下载后双击 `docs/index.html` 也能离线看。

## 我们看到了什么

在 [Gymnasium 单摆](https://gymnasium.farama.org/environments/classic_control/pendulum/)里，用 2,000 步经验训练一套 [PETS](https://arxiv.org/abs/1805.12114) 动力学模型。原版一直按正常电机规划。修正组在预测偏差持续偏大、动作足够强时，用过去十步估计实际力矩比例，再重新规划。两组能发出的最大命令一样。

| 问题 | 结果 |
|---|---|
| 只剩 80% 力矩时，修正有用吗？ | 40 对中 39 对得分提高。平均 **+3.91**，中位数 **+0.16**。图中一局贡献约 85% 的净提升。 |
| 只剩 60% 时还能保持平衡吗？ | 最后 50 步全程稳定的回合从 **13/40** 增至 **40/40**。这是单列的压力测试。 |
| 报警挑对了修正时机吗？ | 仍无独立证据。两档衰减下，报警后估计与只要条件允许就估计，有 **79/80** 对轨迹完全一致。 |
| 预测越准，控制一定越好吗？ | 后续分块变力矩实验中，与固定均值补偿相比，历史估计在 **80/80** 对同轨迹测试里预测更准，实际接管后赢了 **46/80** 对。 |

每种固定条件用 5 套独立训练的模型，各测相同的 8 个初态。每局 200 步，回报越接近 0 越好。稳定要求与竖直方向相差不超过 15°，且角速度绝对值不超过 1 rad/s。所有结果限于仿真。

## 怎么验证

只看结果，安装 NumPy 和 Matplotlib 后运行 `python reproduce.py`。脚本从四张公开表复算主要数字并重绘四张图。详见[字段与配对方式](results/README.md)。

从零训练一套模型并跑完对应的固定、时变评估，可在本仓库根目录运行以下命令。原实验采用 Python 3.14、PyTorch 2.10 和 CUDA 12.8。

```sh
python -m pip install -r requirements.txt
python -m unittest discover
python rerun.py runs/replica --seed 101
```

去掉 `--seed 101` 会训练全部 5 套模型。使用新输出目录，查看其中的 `results.json`。CPU 也能执行，耗时较长。设备和数值库变化可能影响轨迹。历史分阶段脚本依赖原始运行存档，公开重训请使用 [rerun.py](rerun.py)。

[动力学模型](model.py) · [滚动规划](planner.py) · [增益估计](adapt.py) · [实验循环](experiment.py) · [时变设置](m5.py)
