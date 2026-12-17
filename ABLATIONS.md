# 图 2 单步标量 Q 对照实验

在两个 Oracle GCRL 环境分别跑 E0–E7。每个作业训练一个覆盖五个任务的策略。E0 重新训练以补齐梯度记录。配置见 [ablations.py](impls/agents/ablations.py)，共享网络见 [dynamics.py](impls/agents/dynamics.py)。

| 作业 / GPU | 状态编码器 | 价值学习 | 策略 | 价值 / 前向 / 逆向 |
|---|---|---|---|---|
| E0 / 0 | 图 2 Transformer | 标量 TD-1 | FQL | 1 / 1 / 0.1 |
| E1 / 1 | 图 2 Transformer | 标量 TD-1 | LAC 确定性 + BC | 1 / 1 / 0.1 |
| E2 / 2 | 图 2 Transformer | 标量 TD-1 | OGBench DDPG+BC | 1 / 1 / 0.1 |
| E3 / 3 | 图 2 Transformer | 双塔 CRL | FQL | 1 / 1 / 0.1 |
| E4 / 4 | 图 2 Transformer | 双塔 CRL | FQL | 1 / 1 / 1 |
| E5 / 5 | 图 2 Transformer | 标量 TD-1 | FQL | 1 / 1 / 1 |
| E6 / 6 | Scaling CRL 残差块 | 标量 TD-1 | FQL | 1 / 1 / 0.1 |
| E7 / 7 | Scaling CRL 残差块 | 双塔 CRL | FQL | 1 / 1 / 0.1 |

| 轮次 | 数据集 | 状态 / 动作 / 目标维度 | γ | E2 的 BC 系数 |
|---|---|---|---:|---:|
| 1 | `humanoidmaze-medium-navigate-oraclerep-v0` | 69 / 21 / 2 | 0.995 | 0.1 |
| 2 | `puzzle-3x3-play-oraclerep-v0` | 55 / 5 / 9 | 0.99 | 3.0 |

折扣和 E2 系数取自 OGBench 的状态版 [HumanoidMaze 命令](impls/hyperparameters.sh#L257) 和 [Puzzle 命令](impls/hyperparameters.sh#L738)。Puzzle 使用 [CRL 默认折扣](impls/agents/crl.py#L303)。使用 Oracle 目标，分别为 XY 与 9 个按钮状态。目标取自数据集动态重标记，评估时使用每次 reset 的 goal。

## 各组的差异

- 共同设置为 seed 0、batch 1024、1M 次更新，沿用 PAC 的 AdamW、峰值学习率 1e-4、预热 10k、权重衰减 0.001。Actor 目标均为同轨迹未来均匀采样。前向预测单步有符号状态变化量，训练集逐维 64 个分位数桶，使用交叉熵。逆向预测动作，使用对角高斯负对数似然。
- E0 的 32 个 latent 先编码状态与目标，再用一个完整动作 query 读取。TD 组均使用单个标量 critic、一步 MSE 与目标 critic。目标采样为当前 20%、几何未来 50%、全数据随机 30%。沿用 GCDataset 索引相等命中，命中得 0 并关闭 bootstrap，否则为 −1。Puzzle 中按钮相同且索引不同仍记作未命中。评估由环境判定成功。
- E1 沿用 LAC 的四层 512 确定性策略和目标策略，用 10 倍动作均方误差减 Q。E2 沿用 OGBench 的三层 512 固定标准差 GCActor，使用裁剪均值动作，优化按平均绝对 Q 归一化的负 Q 和加权行为负对数似然。保留 E0 的单 critic，E2 无双 Q 取小。其余组均为 FQL，蒸馏系数 10。
- E3/E4/E7 采用 OGBench 二元对比损失，Critic 的正目标 100% 取同轨迹几何未来。状态动作塔只读状态与动作，目标走独立 MLP。对 512 维向量做内积并除以 √512，用批内单位矩阵作为 BCE 标签。FQL 使用配对 logit。保留单对塔，不做 TD 或目标网络更新。γ 只用于几何采样。Puzzle 的重合目标仍按官方批内对角线规则标注。与 TD 组比较时，价值目标、采样和目标编码同时改变。
- E6/E7 共享宽 512、深度参数 4 的 [ResidualTower](impls/agents/scaling_crl.py)。动作读出和逆动力学读出使用拼接与 MLP，移除所有注意力。E6 状态编码包含目标，E7 分离目标塔。未对齐两类网络参数量。
- E0/E5 与 E3/E4 各自只改变逆向权重。所有作业均使用动力学辅助损失，单种子结果不能单独证明辅助任务有益。

## 运行

按 [Oracle 环境安装说明](ORACLE.md#内网运行) 准备 Python 3.11 和 JAX CUDA。数据目录下放入四个原始文件，保留 qpos 和 button_states。数据文件名不带 oraclerep。

| 数据 | 训练 | 验证 |
|---|---|---|
| HumanoidMaze | [humanoidmaze-medium-navigate-v0.npz](https://rail.eecs.berkeley.edu/datasets/ogbench/humanoidmaze-medium-navigate-v0.npz) | [humanoidmaze-medium-navigate-v0-val.npz](https://rail.eecs.berkeley.edu/datasets/ogbench/humanoidmaze-medium-navigate-v0-val.npz) |
| Puzzle | [puzzle-3x3-play-v0.npz](https://rail.eecs.berkeley.edu/datasets/ogbench/puzzle-3x3-play-v0.npz) | [puzzle-3x3-play-v0-val.npz](https://rail.eecs.berkeley.edu/datasets/ogbench/puzzle-3x3-play-v0-val.npz) |

```bash
export DATA=/path/to/ogbench-data
export OUTPUT=runs/ablations
bash run_ablations_8gpu.sh --dry-run
bash run_ablations_8gpu.sh
```

首轮成功后自动运行第二轮，输出路径已存在时脚本拒绝覆盖。可在脚本后加 `humanoidmaze` 或 `puzzle` 单独启动一轮。单卡示例与短跑示例如下，`--smoke` 仅做两次更新，batch 8，每个目标一局，使用独立的 smoke 目录。

```bash
MUJOCO_GL=disable python oracle.py e0 --env puzzle --dataset-dir "$DATA" --output "$OUTPUT" --smoke
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=disable python oracle.py e0 --env puzzle --dataset-dir "$DATA" --output "$OUTPUT"
```

## 日志与汇总

```bash
export OUTPUT=runs/ablations
python oracle.py ablations --output "$OUTPUT" --progress
watch -n 60 "python oracle.py ablations --output '$OUTPUT' --progress"
# 全部 16 个作业结束后严格检查完整性
python oracle.py ablations --output "$OUTPUT" --summary-only
```

进度命令和最终检查均在 OUTPUT 下更新三张表。每轮结束后脚本也会自动更新。原始日志保存在 `<OUTPUT>/<数据集>/oracle-1m/OGBench/e*/sd000_*/`。

| 汇总文件 | 完整行数 | 内容 |
|---|---:|---|
| `ablations-success-every-100k.csv` | 160 | 100k 至 1M 的 task1–task5 成功率及平均值，单位为百分数。每目标 50 局。额外的第 1 步只在 eval.csv 中 |
| `ablations-final.csv` | 16 | 每个任务及总体的 800k、900k、1M 三次均值 |
| `ablations-gradients.csv` | 3216 | 每个作业初始化及每 5000 次更新的梯度，共 201 个时间点 |

`gradients.csv` 的 value_l2 是 TD 或 CRL 损失的梯度 L2 范数。fwd_l2、inv_l2 为未加权值，weighted_fwd_l2、weighted_inv_l2 为加权值。aux_over_value 是加权前向和逆向梯度**向量之和的范数**除以价值梯度范数（分母下限 1e-12），为比值。诊断只计算共享状态编码器参数，Transformer 组包含 tokenizer 与 Transformer，残差组为状态残差塔。各自的读出、目标塔、Actor 和目标网络均排除。在同一个训练批次上计算三个损失的梯度，恢复 NumPy 采样状态并保持 JAX 随机数状态不变。梯度反映优化器更新前的原始导数。

汇总时请保留各次运行的原始子目录和 `flags.json`。汇总程序会检查种子、环境、作业名、batch 和评估数量。相同环境与方法下的评估和梯度必须来自同一个运行目录。请勿将多次训练复制到同一作业目录。

### Puzzle 数据解释

按钮状态在机械臂移动时可以连续多帧保持不变。使用索引命中时，这些帧可能拥有相同的 Oracle 目标向量，又被赋予不同的 TD 奖励。CRL 的同一批次也可能包含按钮状态完全相同的多个目标。保留官方采样和标签后，分析梯度与成功率时应考虑这两种现象。
