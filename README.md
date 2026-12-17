# Oracle GCRL · 动力学消融与迷宫基线

## 图 2 单步标量 Q 对照实验

[完整矩阵、参数与日志说明](ABLATIONS.md)覆盖 **HumanoidMaze Medium 和 Puzzle 3×3 Play**。每个环境重跑 E0 并运行 7 个变体，共 16 个作业。八卡分两轮，每卡一个作业。新矩阵使用独立的 `ablations` 命令。原有 `matrix`、`dynamics` 和 `combined` 仍只包含原来的两个迷宫。

```bash
export DATA=/path/to/ogbench-data
export OUTPUT=runs/ablations
bash run_ablations_8gpu.sh --dry-run
bash run_ablations_8gpu.sh
```

训练期间在另一终端运行以下命令，查看中间成功率并更新含五个目标与梯度范数的 CSV。

```bash
python oracle.py ablations --output runs/ablations --progress
```

## 原有实验 · AntMaze Giant 和 HumanoidMaze Medium

两个环境共有 **40 个作业**。原基线矩阵保留 16 个作业，新增的[动力学预测实验](DYNAMICS.md)有 24 个作业。每个作业训练一个策略，覆盖所在环境的五个评估目标。

## 新增实验 · 两种预测式 PAC-FQL 架构

图 1 的 `shared` 在两条路径间共享 Transformer，图 2 的 `state` 用 32 个可学习的 latent 编码状态。两种架构都用完整动作向量生成一个 query，分别测试标量 Q、51 原子、201 原子，各配 1 步与 4 步 TD。两个环境都跑这 12 种配置。

**前向目标**为单步状态变化量 `Δs = s[t+1] − s[t]`，每维 64 个分位数桶。TD、前向和逆向的权重分别为 1、1 和 0.1。变化量版使用独立输出目录，旧版绝对状态预测的 checkpoint 不可混用。

按[安装与数据说明](ORACLE.md#内网运行)准备好环境后，单机 8 卡分三轮启动。每轮同时跑两个环境的 8 个作业。

```bash
export DATA=/path/to/ogbench-data
export OUTPUT=runs/dynamics-delta
bash run_dynamics_8gpu.sh --dry-run
bash run_dynamics_8gpu.sh
```

在另一个终端查看 24 个作业每 100k 的五目标平均成功率。

```bash
python oracle.py dynamics --env both --output runs/dynamics-delta --progress
```

[逐组命令、损失函数和评估设置](DYNAMICS.md)列出了新实验的全部细节。下方第 1–3 节说明原有的 16 个作业。

## 1. 原基线实验矩阵

表中每个环境列各有 8 个作业。编号 01–16 仅用于对照，启动时使用方法名和环境名。两轮都将 GPU 0–3 分给 AntMaze，GPU 4–7 分给 HumanoidMaze。

| 轮次 | 方法 | 命令参数 | AntMaze Giant | HumanoidMaze Medium | 主要区别 |
|---|---|---|---|---|---|
| 1 | Scaling CRL | `scaling_crl` | 01 · GPU 0 | 05 · GPU 4 | 4 层残差双塔，二元对比学习 |
| 1 | LAC-L | `lac` | 02 · GPU 1 | 06 · GPU 5 | 32 层残差 Critic，4 步，51 个回报原子 |
| 1 | PAC-FQL | `pac_fql` | 03 · GPU 2 | 07 · GPU 6 | Perceiver Critic，1 步，201 个回报原子 |
| 1 | PAC-FQL 4 步版 | `pac_fql_4` | 04 · GPU 3 | 08 · GPU 7 | 仅将 PAC-FQL 的 TD 步长改为 4 |
| 2 | CRL | `crl` | 09 · GPU 0 | 13 · GPU 4 | MLP 双塔，二元对比学习 |
| 2 | IQL | `iql` | 10 · GPU 1 | 14 · GPU 5 | GCIQL，单步 TD，V 使用 expectile 0.9 |
| 2 | TRL | `trl` | 11 · GPU 2 | 15 · GPU 6 | 两段价值相乘，蒸馏到 XY 目标 Critic |
| 2 | DCRL | `dcrl` | 12 · GPU 3 | 16 · GPU 7 | 递归分解与 25 步价值传播 |

`oracle.py` 的分组参数中，`all`（默认）只选第一轮，`new` 只选第二轮，**`matrix --env both` 才包含完整的 16 个作业**。直接调用 Python 训练入口会串行执行，八卡并行请用第 3 节的命令。

## 2. 统一实验设置

| 环境参数 | OGBench 数据集 | 状态维度 | 动作维度 | 评估回合上限 |
|---|---|---:|---:|---:|
| `antmaze` | `antmaze-giant-navigate-oraclerep-v0` | 29 | 8 | 1,000 步 |
| `humanoidmaze` | `humanoidmaze-medium-navigate-oraclerep-v0` | 69 | 21 | 2,000 步 |

| 设置 | 全部 16 个正式作业 |
|---|---|
| 训练预算 | seed 0，每个作业更新 1,000,000 次，batch size 1024，γ = 0.995 |
| 训练目标 | 离线轨迹动态重标记，Actor 从同轨迹未来均匀采样，输入二维 Oracle XY 目标 |
| 评估目标 | 每个环境的 5 个官方任务，每局使用 reset 返回的 `info['goal']`，评估温度 0 |
| 评估与保存 | 每 100,000 次更新评估并保存 checkpoint，每个目标 50 局，每次共 250 局 |
| 中间成功率 | 每个检查点取五个目标成功率的算术平均，保留从 100k 到 1M 的全部 10 个点 |
| 最终成绩 | 800k、900k、1M 三次五目标均值的平均值 |

原始 `eval.csv` 还包含第 1 步评估，进度表只展示每 100k 的结果。各方法的 Critic 采样、损失和优化器见[第一轮方法说明](ORACLE.md)和[第二轮方法说明](BASELINES.md)。

## 3. 八卡分两轮启动

### 准备数据和输出目录

在仓库根目录执行。首次运行请按[安装与数据说明](ORACLE.md#内网运行)准备 Python 3.11、CUDA 版 JAX 和两个环境的训练集及验证集。将 `DATA` 改为存放四个 NPZ 文件的目录。每轮使用 8 个独立进程，每个作业占一张卡。

```bash
git pull --ff-only
export DATA=/path/to/ogbench-data
export OUTPUT=runs-1024
python oracle.py matrix --env both --dataset-dir "$DATA" --output "$OUTPUT" --dry-run
```

预览应列出 16 条训练命令，不会启动训练。两轮共用同一个 `OUTPUT`。旧版 LAC 和两个 PAC-FQL 的 batch 为 256，更新代码不会改变已启动的进程。可核对各作业 `flags.json` 中的 `agent.batch_size`。请用新目录隔离旧结果，启动器会拒绝覆盖已有作业。

### 一次启动两轮

在完成上述准备的同一终端复制整个代码块。第一轮的 8 个作业全部成功后自动启动第二轮。任一作业失败时会等待同轮其他作业结束，再退出并保留日志。两轮日志分别写入输出目录下不同的 `launch-*` 子目录。

```bash
bash <<'BASH'
set -euo pipefail
: "${DATA:?请先导出 DATA}" "${OUTPUT:?请先导出 OUTPUT}"
for file in {antmaze-giant,humanoidmaze-medium}-navigate-v0{,-val}.npz; do
  [[ -s "$DATA/$file" ]] || { echo "缺少 $DATA/$file" >&2; exit 1; }
done
export JAX_PLATFORMS=cuda,cpu
mkdir -p "$OUTPUT"
logs=$(mktemp -d "$OUTPUT/launch-XXXXXXXX")
echo "第一轮日志 $logs"

gpu=0
pids=()
for env in antmaze humanoidmaze; do
  for method in scaling_crl lac pac_fql pac_fql_4; do
    CUDA_VISIBLE_DEVICES=$gpu python oracle.py "$method" --env "$env" \
      --dataset-dir "$DATA" --output "$OUTPUT" >"$logs/$env-$method.log" 2>&1 &
    pids+=("$!")
    gpu=$((gpu + 1))
  done
done

failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
if (( failed )); then
  echo "第一轮有作业失败，请检查 $logs" >&2
  exit 1
fi

# 第二轮复用 GPU 0–7
bash run_new_8gpu.sh
BASH
```

若第一轮已完成，只需在设置好相同的 `DATA` 和 `OUTPUT` 后运行 `bash run_new_8gpu.sh`。如果只运行第一轮，可删去上面代码块中的 `bash run_new_8gpu.sh` 这一行。

## 4. 查看每 100k 的中间成功率

训练中在另一个终端进入同一仓库，激活相同的 Python 环境。下例使用第 3 节的输出目录。若作业写在默认的 `runs` 目录，请将 `OUTPUT` 改为 `runs`。

**立即查看一次**，只读取已有日志，不启动训练。

```bash
export OUTPUT=runs-1024
python oracle.py matrix --env both --output "$OUTPUT" --progress
```

**每 60 秒自动刷新**，按 Ctrl+C 停止查看，不影响训练。

```bash
export OUTPUT=runs-1024
watch -n 60 'python oracle.py matrix --env both --output "$OUTPUT" --progress'
```

每个环境显示一张表，8 列方法，10 行更新步数（100k、200k、300k、400k、500k、600k、700k、800k、900k、1000k）。`—` 表示尚无该检查点的完整评估，`0.00%` 表示已评估且没有成功回合。逐目标成功率见下列文件。

- AntMaze Giant 用 `$OUTPUT/oracle-1m/OGBench/<方法>/sd000_*/eval.csv`
- HumanoidMaze Medium 用 `$OUTPUT/humanoidmaze-medium-navigate-oraclerep-v0/oracle-1m/OGBench/<方法>/sd000_*/eval.csv`

**全部 16 个作业完成后**，检查评估记录是否齐全并生成每个作业的 JSON 汇总。

```bash
export OUTPUT=runs-1024
python oracle.py matrix --env both --output "$OUTPUT" --summary-only
```

以下保留 OGBench 上游说明。

---

<div align="center">
<img src="assets/ogbench.svg" width="300px"/>

<div id="user-content-toc">
  <ul align="center" type="none">
    <summary>
      <h1>OGBench: Benchmarking Offline Goal-Conditioned RL</h1>
    </summary>
  </ul>
</div>

<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.8%2B-598BE7?style=for-the-badge&logo=python&logoColor=598BE7&labelColor=F0F0F0"/></a> &emsp;
<a href="https://pypi.org/project/ogbench/"><img src="https://img.shields.io/pypi/v/ogbench?style=for-the-badge&labelColor=F0F0F0&color=598BE7"/></a> &emsp;
<a href="https://docs.astral.sh/ruff/"><img src="https://img.shields.io/badge/Code style-ruff-598BE7?style=for-the-badge&labelColor=F0F0F0"/></a> &emsp;
<a href="https://github.com/seohongpark/ogbench/blob/master/LICENSE"><img src="https://img.shields.io/badge/License-MIT-598BE7?style=for-the-badge&labelColor=F0F0F0"/></a>


![image](assets/env_teaser.png)

<div id="toc">
  <ul align="center" type="none">
    <summary>
      <h2><a href="https://arxiv.org/abs/2410.20092">Paper</a> &emsp; <a href="https://seohong.me/projects/ogbench/">Project page</a></h2>
    </summary>
  </ul>
</div>


</div>

# Overview

OGBench is a benchmark designed to facilitate algorithms research in offline goal-conditioned reinforcement learning (RL),
offline unsupervised RL, and offline RL.
See the [project page](https://seohong.me/projects/ogbench/) for videos and more details about the environments, tasks, and datasets.

### Features

- **8 types** of realistic and diverse environments ([videos](https://seohong.me/projects/ogbench/)):
  - **Locomotion**: PointMaze, AntMaze, HumanoidMaze, and AntSoccer.
  - **Manipulation**: Cube, Scene, and Puzzle.
  - **Drawing**: Powderworld.
- **85 datasets** covering various challenges in offline goal-conditioned RL.
- **410 tasks** for standard (i.e., non-goal-conditioned) offline RL.
- Support for both **pixel-based** and **state-based** observations.
- **Clean, well-tuned reference implementations** of 6 offline goal-conditioned RL algorithms
(GCBC, GCIVL, GCIQL, QRL, CRL, and HIQL) based on JAX.
- **Fully reproducible** scripts for [the entire benchmark table](impls/hyperparameters.sh)
and [datasets](data_gen_scripts/commands.sh).
- `pip`-installable, easy-to-use APIs based on Gymnasium.
- No major dependencies other than MuJoCo.

# Quick Start

### Installation

OGBench can be easily installed via PyPI:

```shell
pip install ogbench
```

It requires Python 3.8+ and has only three dependencies: `mujoco >= 3.1.6`, `dm_control >= 1.0.20`,
and `gymnasium`.

To use OGBench for **offline goal-conditioned RL**,
go to [this section](#usage-for-offline-goal-conditioned-rl).
To use OGBench for **standard (non-goal-conditioned) offline RL**,
go to [this section](#usage-for-standard-non-goal-conditioned-offline-rl).

### Usage for offline goal-conditioned RL

After installing OGBench, you can create an environment and datasets using `ogbench.make_env_and_datasets`.
The environment follows the [Gymnasium](https://gymnasium.farama.org/) interface.
The datasets will be automatically downloaded during the first run.

Here is an example of how to use OGBench for offline goal-conditioned RL:

> [!CAUTION]
> Do **not** use `gymnasium.make` to create an environment. Use `ogbench.make_env_and_datasets` instead.
> To create an environment without loading datasets, use `env_only=True` in `ogbench.make_env_and_datasets`.

```python
import ogbench

# Make an environment and datasets (they will be automatically downloaded).
dataset_name = 'humanoidmaze-large-navigate-v0'
env, train_dataset, val_dataset = ogbench.make_env_and_datasets(dataset_name)

# Train your offline goal-conditioned RL agent on the dataset.
# ...

# Evaluate the agent.
for task_id in [1, 2, 3, 4, 5]:
    # Reset the environment and set the evaluation task.
    ob, info = env.reset(
        options=dict(
            task_id=task_id,  # Set the evaluation task. Each environment provides five
                              # evaluation goals, and `task_id` must be in [1, 5].
            render_goal=True,  # Set to `True` to get a rendered goal image (optional).
        )
    )

    goal = info['goal']  # Get the goal observation to pass to the agent.
    goal_rendered = info['goal_rendered']  # Get the rendered goal image (optional).

    done = False
    while not done:
        action = env.action_space.sample()  # Replace this with your agent's action.
        ob, reward, terminated, truncated, info = env.step(action)  # Gymnasium-style step.
        # If the agent reaches the goal, `terminated` will be `True`. If the episode length
        # exceeds the maximum length without reaching the goal, `truncated` will be `True`.
        # `reward` is 1 if the agent reaches the goal and 0 otherwise.
        done = terminated or truncated
        frame = env.render()  # Render the current frame (optional).

    success = info['success']  # Whether the agent reached the goal (0 or 1).
                               # `terminated` also indicates this.
```

You can find a complete example of a training script for offline goal-conditioned RL in the `impls` directory.
See the next section for more details on the reference implementations.

### Usage for standard (non-goal-conditioned) offline RL

OGBench also provides single-task variants of the environments for standard (reward-maximizing) offline RL.
Each locomotion and manipulation environment provides five different single-task tasks corresponding to the five evaluation goals,
and they are named with the suffix `singletask-task[n]` (e.g., `scene-play-singletask-task2-v0`),
where `[n]` denotes a number between 1 and 5 (inclusive).
Among the five tasks in each environment,
the most representative one is chosen as the "default" task,
and is *aliased* by the suffix `singletask` without a task number.
Default tasks can be useful for reducing the number of benchmarking environments
or for tuning hyperparameters.


<details>
<summary><b>Click to see the list of default tasks</b></summary>

|     Environment     | Default Task |
|:-------------------:|:------------:|
|    `pointmaze-*`    |   `task1`    |
|     `antmaze-*`     |   `task1`    |
|  `humanoidmaze-*`   |   `task1`    |
|    `antsoccer-*`    |   `task4`    |
|      `cube-*`       |   `task2`    |
|      `scene-*`      |   `task2`    |
| `puzzle-{3x3, 4x4}` |   `task4`    |
| `puzzle-{4x5, 4x6}` |   `task2`    |

</details>

Here is an example of how to use OGBench for standard (non-goal-conditioned) offline RL:

> [!CAUTION]
> Do **not** use `gymnasium.make` to create an environment. Use `ogbench.make_env_and_datasets` instead.
> To create an environment without loading datasets, use `env_only=True` in `ogbench.make_env_and_datasets`.

> [!NOTE]
> Offline RL datasets contain both the `terminals` and `masks` fields.
> 
> * `masks` denotes whether the agent should get a Bellman backup from the next observation.
> It is 0 only when the task is complete (and 1 otherwise).
> In this case, the agent should set the target Q-value to 0,
> instead of using the next observation's target Q-value.
> * `terminals` simply denotes whether the dataset trajectory is over,
> regardless of task completion.
>
> For example, in `antmaze-large-navigate-singletask-v0`, the dataset contains 1M transitions,
> with each trajectory having a length of 1000.
> Hence, `sum(dataset['terminals'])` is exactly 1000 (i.e., 1 at the end of each trajectory),
> whereas `sum(dataset['masks'])` can vary
> depending on how many times the agent reaches the goal.
> Note that dataset trajectories do not terminate even when the agent reaches the goal,
> as they are collected by a scripted policy that is not task-aware.
> 
> For standard Q-learning, you likely only need `masks`,
> but for other trajectory-aware algorithms (e.g., hierarchical RL or trajectory modeling-based approaches),
> you may need both `masks` and `terminals`.
> See [the IQL implementation in the FQL repository](https://github.com/seohongpark/fql/blob/master/agents/iql.py)
> for an example of how to use `masks`.

```python
import ogbench

# Make an environment and datasets (they will be automatically downloaded).
# In `cube-double`, the default task is `task2`, and it is also callable by
# `cube-double-play-singletask-v0`.
dataset_name = 'cube-double-play-singletask-task2-v0'
env, train_dataset, val_dataset = ogbench.make_env_and_datasets(dataset_name)

# Train your offline RL agent on the dataset.
# ...

# Evaluate the agent.
ob, info = env.reset()  # Reset the environment.

done = False
while not done:
    action = env.action_space.sample()  # Replace this with your agent's action.
    ob, reward, terminated, truncated, info = env.step(action)  # Gymnasium-style step.
    # If the agent achieves the task, `terminated` will be `True`. If the episode length
    # exceeds the maximum length without achieving the task, `truncated` will be `True`.
    done = terminated or truncated
    frame = env.render()  # Render the current frame (optional).

success = info['success']  # Whether the agent achieved the task (0 or 1).
```

For standard offline RL, we do not provide official reference implementations or benchmarking results.
However, you may find implementations of some offline RL algorithms (e.g., IQL, ReBRAC, and FQL) with partial benchmarking results
in [this repository](https://github.com/seohongpark/fql).

### Dataset APIs

OGBench provides several APIs to download and load datasets.
The simplest way is to use `ogbench.make_env_and_datasets` as shown above,
which creates an environment and loads training and validation datasets.
The datasets will automatically be downloaded to the directory specified by `dataset_dir` during the first run
(default: `~/.ogbench/data`).
`ogbench.make_env_and_datasets` also provides the `compact_dataset` option,
which returns a dataset without the `next_observations` field (see below).
For example:
```python
import ogbench

# Make an environment and load datasets.
dataset_name = 'antmaze-large-navigate-v0'
env, train_dataset, val_dataset = ogbench.make_env_and_datasets(
    dataset_name,  # Dataset name.
    dataset_dir='~/.ogbench/data',  # Directory to save datasets (optional).
    compact_dataset=False,  # Whether to use a compact dataset (optional; see below).
)

# Assume each dataset trajectory has a length of 4, and (s0, a0, s1), (s1, a1, s2),
# (s2, a2, s3), (s3, a3, s4) are the transition tuples.
# If `compact_dataset` is `False`, the dataset will have the following structure:
#                       |<- traj 1 ->|  |<- traj 2 ->|  ...
# ----------------------------------------------------------
# 'observations'     : [s0, s1, s2, s3, s0, s1, s2, s3, ...]
# 'actions'          : [a0, a1, a2, a3, a0, a1, a2, a3, ...]
# 'next_observations': [s1, s2, s3, s4, s1, s2, s3, s4, ...]
# 'terminals'        : [ 0,  0,  0,  1,  0,  0,  0,  1, ...]

# If `compact_dataset` is `True`, the dataset will have the following structure, where the
# `next_observations` field is omitted. Instead, it includes a `valids` field indicating
# whether the next observation is valid:
#                       |<--- traj 1 --->|  |<--- traj 2 --->|  ...
# ------------------------------------------------------------------
# 'observations'     : [s0, s1, s2, s3, s4, s0, s1, s2, s3, s4, ...]
# 'actions'          : [a0, a1, a2, a3, a4, a0, a1, a2, a3, a4, ...]
# 'terminals'        : [ 0,  0,  0,  1,  1,  0,  0,  0,  1,  1, ...]
# 'valids'           : [ 1,  1,  1,  1,  0,  1,  1,  1,  1,  0, ...]
```

To download multiple datasets at once, you can use `ogbench.download_datasets`:
```python
import ogbench

dataset_names = [
    'humanoidmaze-medium-navigate-v0',
    'visual-puzzle-3x3-play-v0',
    'powderworld-easy-play-v0',
]
ogbench.download_datasets(
    dataset_names,  # List of dataset names.
    dataset_dir='~/.ogbench/data',  # Directory to save datasets (optional).
)
```

# Reference Implementations

OGBench also provides JAX-based reference implementations of six offline goal-conditioned RL algorithms
(GCBC, GCIVL, GCIQL, QRL, CRL and HIQL).
They are provided in the `impls` directory as a **standalone** codebase.
You can safely remove the other parts of the repository if you only need the reference implementations
and do not want to modify the environments.

### Installation

Our reference implementations require Python 3.9+ and additional dependencies, including `jax >= 0.4.26`.
To install these dependencies, run:

```shell
cd impls
pip install -r requirements.txt
```

By default, it uses the PyPI version of OGBench.
If you want to use a local version of OGBench (e.g., for training methods on modified environments),
run instead `pip install -e ".[train]"` in the root directory.

### Running the reference implementations

Each algorithm is implemented in a separate file in the `agents` directory.
We provide implementations of the following offline goal-conditioned RL algorithms:

- `gcbc.py`: Goal-Conditioned Behavioral Cloning (GCBC)
- `gcivl.py`: Goal-Conditioned Implicit V-Learning (GCIVL)
- `gciql.py`: Goal-Conditioned Implicit Q-Learning (GCIQL)
- `qrl.py`: Quasimetric Reinforcement Learning (QRL)
- `crl.py`: Contrastive Reinforcement Learning (CRL)
- `hiql.py`: Hierarchical Implicit Q-Learning (HIQL)

To train an agent, you can run the `main.py` script.
Training metrics, evaluation metrics, and videos are logged via `wandb` by default.
Here are some example commands (see [hyperparameters.sh](impls/hyperparameters.sh) for the full list of commands):

```shell
# antmaze-large-navigate-v0 (GCBC)
python main.py --env_name=antmaze-large-navigate-v0 --agent=agents/gcbc.py
# antmaze-large-navigate-v0 (GCIVL)
python main.py --env_name=antmaze-large-navigate-v0 --agent=agents/gcivl.py --agent.alpha=10.0
# antmaze-large-navigate-v0 (GCIQL)
python main.py --env_name=antmaze-large-navigate-v0 --agent=agents/gciql.py --agent.alpha=0.3
# antmaze-large-navigate-v0 (QRL)
python main.py --env_name=antmaze-large-navigate-v0 --agent=agents/qrl.py --agent.alpha=0.003
# antmaze-large-navigate-v0 (CRL)
python main.py --env_name=antmaze-large-navigate-v0 --agent=agents/crl.py --agent.alpha=0.1
# antmaze-large-navigate-v0 (HIQL)
python main.py --env_name=antmaze-large-navigate-v0 --agent=agents/hiql.py --agent.high_alpha=3.0 --agent.low_alpha=3.0
```

Each run typically takes 2-5 hours (on state-based tasks)
or 5-12 hours (on pixel-based tasks) on a single A5000 GPU.
For large pixel-based datasets (e.g., `visual-puzzle-4x6-play-v0` with 5M transitions),
up to 120GB of RAM may be required.

> [!NOTE]
> If you are running on a remote/headless server without a display, you can use EGL for rendering by setting the `MUJOCO_GL` environment variable:
> ```shell
> MUJOCO_GL=egl python main.py --env_name=antmaze-large-navigate-v0 --agent=agents/gcbc.py
> ```

### Tips for hyperparameters and flags

To reproduce the results in the paper, you need to use the hyperparameters provided.
We provide a complete list of the exact command-line flags used to produce the main benchmark table
in the paper in [hyperparameters.sh](impls/hyperparameters.sh).
Below, we highlight some important hyperparameters and common pitfalls:

- Regardless of the algorithms, one of the most important hyperparameters is `agent.alpha` (i.e., the temperature (AWR) or the BC coefficient (DDPG+BC))
for the actor loss. It is crucial to tune this hyperparameter when running an algorithm on a new environment.
In the paper, we provide a separate table of the policy extraction hyperparameters,
which are individually tuned for each environment and dataset category.
- By default, actor goals are uniformly sampled from the future states in the same trajectory.
We found this works best in most cases, but you can adjust this to allow random actor goals
(e.g., by setting `--agent.actor_p_trajgoal=0.5 --agent.actor_p_randomgoal=0.5`).
This is especially important for datasets that require stitching.
See the hyperparameter table in the paper for the values used in benchmarking.
- For GCIQL, CRL, and QRL, we provide two policy extraction methods: AWR and DDPG+BC.
In general, DDPG+BC works better than AWR (see [this paper](https://arxiv.org/abs/2406.09329) for the reasons),
but DDPG+BC is usually more sensitive to the `alpha` hyperparameter than AWR.
As such, in a new environment, we recommend starting with AWR to get a sence of the performance
and then switching to DDPG+BC to further improve the performance.
- Our QRL implementation provides two quasimetric parameterizations: MRN and IQE.
We found that IQE (default) works better in general, but it is almost twice as slow as MRN.
- In CRL, we found that using `--agent.actor_log_q=True` (which is set by default) is important for strong performance, especially in locomotion environments.
We found this doesn't help much with other algorithms.
- In HIQL, setting `--agent.low_actor_rep_grad=True` (which is `False` by default) is crucial in pixel-based environments.
This allows gradients to flow from the low-level actor loss to the subgoal representation, which helps maintain better representations.
- In pixel-based environments, don't forget to set `agent.encoder`. We used `--agent.encoder=impala_small` across all pixel-based environments.
- In discrete-action environments (e.g., Powderworld), don't forget to set `--agent.discrete=True`.
- In Powderworld, use `--eval_temperature=0.3`, which helps prevent the agent from getting stuck in certain states.

# Reproducing Datasets

We provide the full scripts and exact command-line flags used to produce all the datasets in OGBench.
The scripts are provided in the `data_gen_scripts` directory.

### Installation

Data-generation scripts for locomotion environments require Python 3.9+ and additional dependencies,
including `jax >= 0.4.26`, to train and load expert agents.
For manipulation and drawing environments, no additional dependencies are required.
To install the necessary dependencies for locomotion environments, run the following command in the root directory:
```shell
pip install -e ".[train]"
```

This installs the same dependencies as the reference implementations, but in the editable mode (`-e`).

### Reproducing datasets

To reproduce datasets, you can run the scripts in the `data_gen_scripts` directory.
For locomotion environments, you need to first download the expert policies.
We provide the exact command-line flags used to produce the datasets in [commands.sh](data_gen_scripts/commands.sh).
Here is an example of how to reproduce a dataset for the `antmaze-large-navigate-v0` task:

```shell
cd data_gen_scripts
# Download the expert policies for locomotion environments (not required for other environments).
wget https://rail.eecs.berkeley.edu/datasets/ogbench/experts.tar.gz
tar xf experts.tar.gz && rm experts.tar.gz
# Create a directory to save datasets.
mkdir -p data
# Add the `impls` directory to PYTHONPATH.
# Alternatively, you can move the contents of `data_gen_scripts` to `impls` instead of setting PYTHONPATH.
export PYTHONPATH="../impls:${PYTHONPATH}"  
# Generate a dataset for `antmaze-large-navigate-v0`.
python generate_locomaze.py --env_name=antmaze-large-v0 --save_path=data/antmaze-large-navigate-v0.npz
```

### Reproducing expert policies

If you want to train your own expert policies from scratch, you can run the corresponding commands in [commands.sh](data_gen_scripts/commands.sh).
For example, to train an Ant expert policy, you can run the following command in the `data_gen_scripts` directory after setting `PYTHONPATH` as above:
```shell
python main_sac.py --env_name=online-ant-xy-v0
```

# Additional Features

- We support `-oraclerep` variants, which provide ground-truth goal representations
(e.g., in `antmaze-large-navigate-oraclerep-v0`,
the goal is defined only by the x-y position, not including the agent's proprioceptive states).
- We also provide the `cube-octuple` task, which involves eight cubes.
While we do not provide a default dataset for this task, you may download the 100M-sized dataset below.
- For some tasks, we provide larger datasets with 100M transitions, collected by the same scripted policy as the original datasets.
They can be manually downloaded from the following links (see [this repository](https://github.com/seohongpark/horizon-reduction) for examples of how to load these datasets):
  - `humanoidmaze-giant-navigate-100m-v0`: https://rail.eecs.berkeley.edu/datasets/ogbench/humanoidmaze-giant-navigate-100m-v0
  - `cube-double-play-100m-v0`: https://rail.eecs.berkeley.edu/datasets/ogbench/cube-double-play-100m-v0
  - `cube-triple-play-100m-v0`: https://rail.eecs.berkeley.edu/datasets/ogbench/cube-triple-play-100m-v0
  - `cube-quadruple-play-100m-v0`: https://rail.eecs.berkeley.edu/datasets/ogbench/cube-quadruple-play-100m-v0
  - `cube-quadruple-noisy-100m-v0`: https://rail.eecs.berkeley.edu/datasets/ogbench/cube-quadruple-noisy-100m-v0
  - `cube-octuple-play-100m-v0`: https://rail.eecs.berkeley.edu/datasets/ogbench/cube-octuple-play-100m-v0
  - `scene-play-100m-v0`: https://rail.eecs.berkeley.edu/datasets/ogbench/scene-play-100m-v0
  - `puzzle-3x3-play-100m-v0`: https://rail.eecs.berkeley.edu/datasets/ogbench/puzzle-3x3-play-100m-v0
  - `puzzle-4x4-play-100m-v0`: https://rail.eecs.berkeley.edu/datasets/ogbench/puzzle-4x4-play-100m-v0
  - `puzzle-4x5-play-100m-v0`: https://rail.eecs.berkeley.edu/datasets/ogbench/puzzle-4x5-play-100m-v0
  - `puzzle-4x6-play-100m-v0`: https://rail.eecs.berkeley.edu/datasets/ogbench/puzzle-4x6-play-100m-v0

# Caveats

- Starting from OGBench 1.2.0, `singletask` environments compute `reward`, `terminated`, and `info['success']`
based on the current state (i.e., compute `r(s)` instead of `r(s')` for an `(s, a, s')` tuple)
to be consistent with the dataset reward structure.
In earlier versions, they were computed based on the next state (`s'`),
so this change may lead to slight differences in evaluation results (though we expect the differences to be negligible).
You can set `success_timing='post'` in `ogbench.make_env_and_datasets` to restore the previous behavior if needed.
We also note that this change only affects `singletask` environments; goal-conditioned environments remain unchanged
(they always compute `terminated` and `info['success']` based on `s'` even in the latest version).

# Acknowledgments

This codebase is inspired by or partly uses code from the following repositories:
- [D4RL](https://github.com/Farama-Foundation/D4RL) for the dataset structure and the AntMaze environment.
- [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) and [dm_control](https://github.com/google-deepmind/dm_control) for the agents (Ant and Humanoid) in the locomotion environments.
- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) for the robot descriptions (Universal Robots UR5e and Robotiq 2F-85) in the manipulation environments.
- [jaxlie](https://github.com/brentyi/jaxlie) for Lie group operations in the manipulation environments.
- [Meta-World](https://github.com/Farama-Foundation/Metaworld) for the objects (drawer, window, and button) in the manipulation environments.
- [Powderworld](https://github.com/kvfrans/powderworld) for the Powderworld environment.
- [NumPyConv2D](https://github.com/99991/NumPyConv2D) for the NumPy Conv2D implementation in the Powderworld environment.
- [jaxrl_m](https://github.com/dibyaghosh/jaxrl_m), [rlbase](https://github.com/kvfrans/rlbase_stable),
[HIQL](https://github.com/seohongpark/HIQL), and [cmd-notebook](https://github.com/vivekmyers/cmd-notebook)
for JAX-based implementations of RL algorithms.

Special thanks to [Kevin Zakka](https://kzakka.com/) for providing the initial codebase for the manipulation environments.

# Citation

```bibtex
@inproceedings{ogbench_park2025,
  title={OGBench: Benchmarking Offline Goal-Conditioned RL},
  author={Park, Seohong and Frans, Kevin and Eysenbach, Benjamin and Levine, Sergey},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025},
}
```
