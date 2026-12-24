# PETS Pendulum | Can a weaker motor still hold the pendulum upright?

[中文](README.md) · **English**　｜　[Interactive replay ↗](https://xiaofei1412.github.io/pets-pendulum/?lang=en) · [Technical report in Chinese](docs/report-zh.pdf) · [Data and figures](results/)

The controller asks for 2 N·m. The motor delivers 1.6. The controller only sees the pendulum fall short of its prediction. **How much can ten steps of feedback help?**

[![At step 64, one pendulum is 86 degrees from upright and the other is only 2 degrees away. Click to replay.](results/figures/replay-en.png)](https://xiaofei1412.github.io/pets-pendulum/?lang=en&case=turn)

This is the largest improvement. Click to play, scrub or switch to the [preselected pair](https://xiaofei1412.github.io/pets-pendulum/?lang=en&case=main), [late loss of balance](https://xiaofei1412.github.io/pets-pendulum/?lang=en&case=stress) or [an extra swing after correction](https://xiaofei1412.github.io/pets-pendulum/?lang=en&case=mix). All six pairs replay recorded simulations. Open `docs/index.html` and select EN for offline use.

## What happened?

We trained each [PETS](https://arxiv.org/abs/1805.12114) dynamics ensemble on 2,000 steps in [Gymnasium Pendulum](https://gymnasium.farama.org/environments/classic_control/pendulum/). The original planner assumes full torque. When recent prediction errors are large and commands are strong enough, the correction uses ten completed steps to estimate how much torque gets through. Both controllers have the same command limits.

| Question | Result |
|---|---|
| Does correction help at 80% torque? | Returns rose in 39 of 40 pairs. The mean gain was **+3.91**, the median **+0.16**. One pair accounted for about 85% of the net gain. |
| Can it stay upright at 60%? | In this separate stress test, **13/40** original and **40/40** corrected episodes stayed stable throughout the final 50 steps. |
| Did the alarm pick better moments? | Inconclusive. Across both reduced gains, triggering on error and estimating whenever eligible produced identical trajectories in **79/80** pairs. |
| Do better predictions guarantee better control? | In an exploratory test with blocks of changing torque, history beat fixed mean compensation on prediction error in **80/80** matched replays. It won **46/80** pairs when each controller took over. |

Each constant condition pairs 5 independently trained ensembles with the same 8 starting states. Each episode lasts 200 steps. Returns closer to zero are better. Stability requires tilt within 15° and absolute angular speed at most 1 rad/s. These results apply to simulation.

## Check the results

With NumPy and Matplotlib installed, run `python reproduce.py`. It recomputes the main comparisons from four public tables and redraws four figures. See the [data dictionary and pairing rules](results/README.md).

To train one ensemble from scratch and evaluate both constant and changing torque, run the following from the repository root. The original setup used Python 3.14, PyTorch 2.10 and CUDA 12.8.

```sh
python -m pip install -r requirements.txt
python -m unittest discover
python rerun.py runs/replica --seed 101
```

Omit `--seed 101` for all five ensembles. Use a new output directory and inspect `results.json` there. CPU runs take longer. Hardware and numerical libraries can change trajectories. The historical stage scripts depend on archived runs. Use [rerun.py](rerun.py) for a fresh run.

[Dynamics](model.py) · [Planner](planner.py) · [Gain estimation](adapt.py) · [Experiment loop](experiment.py) · [Switching schedules](m5.py)
