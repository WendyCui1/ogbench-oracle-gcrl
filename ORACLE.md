# Oracle GCRL · AntMaze Giant 与 HumanoidMaze Medium

本文说明默认的原四组实验。每个环境包含三个基线和一个四步消融，共 8 个独立训练作业。另有 [CRL、IQL、TRL 和 DCRL](BASELINES.md) 共 8 个作业，完整矩阵为 16 个。每项训练一套策略覆盖本环境的五个目标。切换环境时每个 Agent 的超参数均保持不变，包括 γ=0.995。环境本身决定状态维度、动作维度和回合上限。

| 启动参数 | 官方数据集 | 状态 | 动作 | Oracle 目标 | 回合上限 |
|---|---|---:|---:|---:|---:|
| `--env antmaze`（默认） | `antmaze-giant-navigate-oraclerep-v0` | 29 | 8 | XY | 1000 步 |
| `--env humanoidmaze` | `humanoidmaze-medium-navigate-oraclerep-v0` | 69 | 21 | XY | 2000 步 |

也可向 `--env` 传入完整数据集名。`--env both` 先跑 AntMaze，再跑 HumanoidMaze。已有 AntMaze 结果时只启动 HumanoidMaze，避免重复训练。

## 内网运行

在仓库根目录运行。使用 Python 3.11，以下为 Linux CUDA 12 命令。CPU 验证时删除 JAX 的 CUDA extra 和设备检查。训练脚本从当前 checkout 导入 OGBench，记录本地 CSV，不连接 W&B。

```bash
git clone https://github.com/WendyCui1/ogbench-oracle-gcrl.git
cd ogbench-oracle-gcrl
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-oracle.txt 'jax[cuda12]==0.6.0'
python -c "import jax; print(jax.devices()); assert jax.default_backend() == 'gpu'"
export DATA=/path/to/ogbench-data
python oracle.py --env both --dry-run
python oracle.py --env humanoidmaze --dataset-dir "$DATA" --smoke
```

预先将所选环境的训练集和验证集放入同一目录，保留文件名和 qpos。默认目录为 ~/.ogbench/data。缺文件时上游会尝试联网下载，首次下载请串行完成。

| 环境 | 官方训练集 | 官方验证集 |
|---|---|---|
| HumanoidMaze Medium | [humanoidmaze-medium-navigate-v0.npz](https://rail.eecs.berkeley.edu/datasets/ogbench/humanoidmaze-medium-navigate-v0.npz) | [humanoidmaze-medium-navigate-v0-val.npz](https://rail.eecs.berkeley.edu/datasets/ogbench/humanoidmaze-medium-navigate-v0-val.npz) |
| AntMaze Giant | [antmaze-giant-navigate-v0.npz](https://rail.eecs.berkeley.edu/datasets/ogbench/antmaze-giant-navigate-v0.npz) | [antmaze-giant-navigate-v0-val.npz](https://rail.eecs.berkeley.edu/datasets/ogbench/antmaze-giant-navigate-v0-val.npz) |

冒烟模式保留网络尺寸，每组 batch 8，更新 2 次，每次评估五任务各一局，单独保存到 smoke 目录。短跑分数没有性能含义。

**正式训练任选一种启动方式**。下例只增加 HumanoidMaze，在新目录中从头跑两个环境时可把 humanoidmaze 换成 both。

单卡串行运行四组

```bash
python oracle.py --env humanoidmaze --dataset-dir "$DATA"
```

四卡并行，每个作业一张卡

```bash
set -e
ENV_NAME=humanoidmaze
CUDA_VISIBLE_DEVICES=0 python oracle.py scaling_crl --env "$ENV_NAME" --dataset-dir "$DATA" & p1=$!
CUDA_VISIBLE_DEVICES=1 python oracle.py lac         --env "$ENV_NAME" --dataset-dir "$DATA" & p2=$!
CUDA_VISIBLE_DEVICES=2 python oracle.py pac_fql     --env "$ENV_NAME" --dataset-dir "$DATA" & p3=$!
CUDA_VISIBLE_DEVICES=3 python oracle.py pac_fql_4   --env "$ENV_NAME" --dataset-dir "$DATA" & p4=$!
wait "$p1" "$p2" "$p3" "$p4"
python oracle.py --env "$ENV_NAME" --summary-only
```

## 每 100k 查看成功率

每次评估立即打印各目标成功率和五目标均值。训练中在另一个终端运行以下命令，可随时查看两个环境的四组均值，未完成的评估显示为 —。这个命令只读取已有日志，支持旧 AntMaze 作业。

```bash
python oracle.py --env both --progress
```

结果表按 100k、200k、300k、400k、500k、600k、700k、800k、900k、1M 逐行显示。每次五个任务各 50 局。原始 eval.csv 另含官方第 1 步评估，每组共 2750 局。正式训练完成后，`--summary-only` 会检查评估完整性，打印各阶段均值并写入每组的 JSON。另保留 800k、900k 和 1M 三次均值的平均作为 final_success。仅 seed 0。

- AntMaze 目录保留为 `runs/oracle-1m/`。
- HumanoidMaze 目录为 `runs/humanoidmaze-medium-navigate-oraclerep-v0/oracle-1m/`。
- 两个目录下均有 `OGBench/<agent>/sd000_*/`，包含 flags.json、train.csv、eval.csv 和每 100k 保存的 params_*.pkl。汇总文件 `<agent>.json` 的 success_by_step 和 final_success 均在 0 到 1 之间。
- 指定 `--output runs2` 可开新一轮，查看和汇总时传相同参数。程序拒绝覆盖旧作业，不自动续训。

## 可核查的实验协议

- 直接调用 [OGBench 训练入口](impls/main.py)。保留原始 [评估函数](impls/utils/evaluation.py) 和 [环境](ogbench/locomaze/maze.py)，关闭视频。本地日志开关、数据目录和 Oracle 维度检查在入口层。固定环境与动作空间种子，分开保存训练和评估的 NumPy RNG 状态，让不同 batch 大小的作业使用相同的评估随机序列。每局 reset 都重新生成目标。
- 官方加载器按 `oraclerep` 选择对应环境并设置 `use_oracle_rep=True`。训练样本保留各环境的原始观测，Actor 与 Critic 分别使用所采目标的二维 XY。评估直接使用当局 `info['goal']`。成功由环境在动作后检查 XY 距离 ≤ 0.5，回合上限由各环境决定。训练不读取五个测试坐标，不保存目标向量，无 singletask 分支。
- [GCDataset](impls/utils/datasets.py) 沿用官方索引采样，在 Oracle 分支按这些索引读取 [oracle_reps](ogbench/relabel_utils.py)。所有 Actor 独立均匀采同轨迹未来目标。CRL Critic 按官方配置 100% 采几何未来目标，用批内负样本。TD 方法直接读取 [GCIQL 配置](impls/agents/gciql.py) 的当前、几何未来、随机比例 20%、50%、30%。折扣均为 0.995。
- [TD 奖励](impls/utils/oracle.py) 沿用 GCIQL 动作前索引命中判据，命中得 0 并关闭 bootstrap，其余得 −1。Oracle 只改变目标表示。四步版本锁定同一目标，累加至多四个逐步折扣奖励。未命中时加 γ^h 乘以同一目标下第 h 步后继的完整回报分布，再做 C51 投影。h 受轨迹有效剩余动作数限制，超时在最后一个观测 bootstrap，不跨轨迹。目标恰为 t+4 时由后继价值处理。
- [PAC-FQL 四步版](impls/agents/pac_fql_4.py) 继承 [单步版](impls/agents/pac_fql.py)，只改变注册名和 horizon。相同初始化、网络、训练预算、目标索引抽样、动作噪声、蒸馏、优化器和评估。每步仍执行一个动作。两个 PAC 作业都保留 FQL 高斯潜变量，评估 temperature=0 不会消除潜变量采样。

| Agent | 主干与损失 | 正式 batch | 学习率 |
|---|---|---:|---:|
| scaling_crl | Actor 和双 Critic 的两座塔各用 4 层残差块，宽 512，原 CRL 的二元对比损失、DDPG+BC，α=0.1 | 1024 | 3e-4 |
| lac | LAC-L，32 层 256 宽 Critic，4×512 确定性 Actor，4 步，51 原子，BC 权重 10 | 1024 | 3e-4 |
| pac_fql | Perceiver 宽 64，16 个 latent，2 层 4 头，201 原子，1 步，4×512 流网络，蒸馏权重 10，Euler 10 步 | 1024 | 1e-4 峰值 |
| pac_fql_4 | 与上一行相同，TD 改为 4 步 | 1024 | 1e-4 峰值 |

LAC 和两个 PAC-FQL 组的正式 batch 从上游默认的 256 统一为 1024，学习率保持不变。两类分布式 Critic 支撑均为 [−200, 0]，目标网络 τ=0.005。PAC 使用两组网络相同的 AdamW 调度，预热 10k，沿用上游 decay_steps=总步数−预热步数。对应 1M 次更新的学习率计划对两个版本保持相同。

## 来源和适配范围

1. [OGBench 6eda274](https://github.com/seohongpark/ogbench/tree/6eda27402c69681cfe584cc9f3a3fe2a24ec9163) 为本仓库的 fork 起点。[原论文附录 E](https://arxiv.org/html/2410.20092v2) 描述 Oracle 表示与评估口径。
2. [Scaling CRL 17acb51](https://github.com/wang-kevin3290/scaling-crl/blob/17acb519ddc4325c8662b1f8c68ed6a5f31857fc/train.py) 提供四层残差块、LayerNorm、Swish 和初始化设计。[接入代码](impls/agents/scaling_crl.py) 保留 OGBench 原 CRL 的双塔内积、策略输出头与损失。论文图 18 离线配置无法从其公开入口核实。这是指定的骨干迁移实验。[Apache 2.0](licenses/scaling-crl-Apache-2.0.txt)
3. [LAC a2c9039](https://github.com/9hyeon1225/LAC/tree/a2c9039d4f925963fab987b0602222709a6a6462) 的 [ResMLP](impls/agents/lac_resmlp.py) 保留原残差计算，调整 Flax scan 兼容选项、导入及排版。[Agent](impls/agents/lac.py) 复用 OGBench MLP，按 [论文表 5](https://arxiv.org/html/2608.26659#S6.T5) 选择 AntMaze 配置，按代码 clip 动作，沿用目标 Actor 与目标 Critic。[MIT](licenses/LAC.txt)
4. [TQL 官方 PAC-FQL 430e0a4](https://github.com/pd-perry/TQL/blob/430e0a4e7d3396b5439349cce0b0905a1bd09150/agents/pac_fql_learner.py) 是 PAC 方法参考。用 Flax 和 OGBench MLP 重新实现有效的 Perceiver 价值路径与 FQL 损失，省去上游未用于动作或损失的离散策略头。宽度、latent 数和蒸馏系数取该文件默认值，未使用论文另列的 scaling sweep。LAC 和 PAC-FQL 原版使用单任务奖励，这里的 Oracle 接口与采样属于迁移。
5. 单元测试覆盖目标索引、二维目标、跨轨迹边界、分布投影、四组梯度更新、配对初始化与成绩统计。运行 `PYTHONPATH=impls python -m unittest discover -s tests -v`。
