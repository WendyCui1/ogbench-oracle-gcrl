# 预测式 PAC-FQL · 单步状态变化量

[Agent 实现](impls/agents/dynamics.py)沿用 [PAC-FQL](impls/agents/pac_fql.py) 的策略、优化器和目标网络更新，替换 Critic，并加入前向、逆向动力学监督。每个环境有 12 个配置，合计 24 个独立作业。原有 16 个作业的名称和输出目录保持不变。

## 单机 8 卡运行

先完成[环境安装与数据准备](ORACLE.md#内网运行)。在仓库根目录运行下列命令。每轮每卡一个进程，当前轮全部成功并完成汇总后进入下一轮。

```bash
git pull --ff-only
export DATA=/path/to/ogbench-data
export OUTPUT=runs/dynamics-delta
bash run_dynamics_8gpu.sh --dry-run
bash run_dynamics_8gpu.sh
```

| 轮次 | 价值头 | 图 1 · TD 1 | 图 1 · TD 4 | 图 2 · TD 1 | 图 2 · TD 4 |
|---|---|---|---|---|---|
| 1 · `q` | 标量 Q | `shared_q1` | `shared_q4` | `state_q1` | `state_q4` |
| 2 · `c51` | 51 个回报原子 | `shared_c51_1` | `shared_c51_4` | `state_c51_1` | `state_c51_4` |
| 3 · `c201` | 201 个回报原子 | `shared_c201_1` | `shared_c201_4` | `state_c201_1` | `state_c201_4` |
| AntMaze Giant | | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
| HumanoidMaze Medium | | GPU 4 | GPU 5 | GPU 6 | GPU 7 |

单独跑一轮可以用 `bash run_dynamics_8gpu.sh q`、`bash run_dynamics_8gpu.sh c51` 或 `bash run_dynamics_8gpu.sh c201`。脚本会拒绝覆盖已有作业。重跑请指定新的 `OUTPUT`。日志位于 `$OUTPUT/launch-*/`。

只测试一个配置时，用表中任意一个方法名和对应环境。下列短跑每个作业更新两步，batch 为 8，每个目标各评估一局，结果写入独立的 `smoke` 目录。去掉 `--smoke` 即为单个正式作业。

```bash
CUDA_VISIBLE_DEVICES=0 python oracle.py shared_q4 --env antmaze --dataset-dir "$DATA" --output "$OUTPUT" --smoke
CUDA_VISIBLE_DEVICES=0 python oracle.py state_c201_1 --env humanoidmaze --dataset-dir "$DATA" --output "$OUTPUT" --smoke
```

## 中间成功率和最终成绩

另开终端，在仓库根目录设置相同的输出根目录。第一条查询命令在训练过程中可反复执行，缺失点显示为横线。最后一条在 24 个作业完成后执行，会校验每项成绩并写入各方法的 JSON。

```bash
export OUTPUT=runs/dynamics-delta
python oracle.py dynamics --env both --output "$OUTPUT" --progress
python oracle.py dynamics --env both --output "$OUTPUT" --summary-only
```

- 只查看一轮时，把 `dynamics` 换成 `dyn_q`、`dyn_c51` 或 `dyn_c201`。Python 启动器直接训练多个作业时会串行执行。
- 原有 16 个作业使用 `matrix`，全部 40 个使用 `combined`。如需一起查看，启动新实验前就将 `OUTPUT` 指向原矩阵所在根目录，例如 `runs-1024`，再用 `python oracle.py combined --env both --output runs-1024 --progress`。
- AntMaze 的结果在 `$OUTPUT/oracle-1m/`，HumanoidMaze 在 `$OUTPUT/humanoidmaze-medium-navigate-oraclerep-v0/oracle-1m/`。各目录下 `OGBench/<方法名>/sd*/eval.csv` 保留逐目标成功率，`train.csv` 记录 `td`、`forward_ce`、`inverse_nll`、`flow_loss`、`distill`、`q` 和梯度统计。

## 网络与监督信号

两个环境都用完整状态和二维 Oracle XY 目标拼接作为输入。AntMaze 是 29 维状态、8 维动作，HumanoidMaze 是 69 维状态、21 维动作。当前状态与下一状态共用逐维 Dense 编码器和可学习的位置向量。动作各维经 Dense 后展平，再投影成**一个** query。注意力块复用 PAC-FQL 的残差、LayerNorm 和 FFN，宽度 64、4 个注意力头、2 个自注意力块。

| 路径 | 图 1 · `shared` | 图 2 · `state` |
|---|---|---|
| 状态表示 | 当前与下一状态分别编码为坐标 token | 同一个 Perceiver 分别编码两帧，每次用 32 个可学习的 latent 查询坐标 token |
| 价值与前向预测 | 动作 query 读取当前 token，再经过自注意力 | 动作 query 读取当前状态的 32 个 latent |
| 逆动力学 | 用下一帧 token 查询当前帧，与动作路径共享交叉注意力和自注意力参数 | 用下一帧 latent 查询当前帧 latent，读取层与动作读取层独立 |
| 解码 | Q 和前向预测共用动作路径的表示，逆向输出先沿 token 维平均 | 同左 |

图 1 动作路径的自注意力只有一个位置，注意力权重恒为 1，无法在不同动作 token 之间交互。逆向路径有多个位置，会训练共享的自注意力 Q/K 投影。两张图的价值和前向预测都看不到真实后继状态，逆向路径看不到真实动作。评估时只调用 FQL 策略。

### 训练目标

全部 24 个预测式作业的 Critic 损失为 `TD + 1.0 × forward_ce + 0.1 × inverse_nll`。日志记录加权前的分项。辅助权重和前向分桶数见 [get_config](impls/agents/dynamics.py)。对照版本 [240b5b2](https://github.com/WendyCui1/ogbench-oracle-gcrl/tree/240b5b2) 使用相同权重和绝对下一状态标签。

### 单步变化量标签

前向头对每一维预测 `Δs[t] = s[t+1] − s[t]` 所在的桶。目标是原始 29 或 69 维观测的逐坐标差，使用有符号变化量，排除另行拼接的二维目标。输出为每维 64 个 logits，标签是小于该变化量的分位数边界个数。先逐维计算分类交叉熵，再对样本和状态维度取平均。

训练开始时，在训练集有效动作行中等间隔选取最多 65,536 条单步转移，分别估计各维变化量的 63 个分位点。保留片段最后一个动作到末观测的转移，排除末观测到下一段起点的跳变。验证集复用训练边界。配置文件 `flags.json` 中的 `forward_target` 为 `state_delta`，checkpoint 中的字段为 `delta_edges`。沿用旧版方法名称，建议从头训练并使用默认的 `runs/dynamics-delta` 目录，避免混入旧结果。

### 各分支训练细节

- **TD** 使用 [Oracle 采样器](impls/utils/oracle.py) 的 1 步或 4 步累计奖励。每步折扣 0.995，按重标记的轨迹索引判定命中，命中后停止累计并关闭 bootstrap。窗口到达轨迹末端时缩短，用实际步数计算折扣。后继动作由 FQL 策略采样，后继价值由目标 Critic 计算并停止梯度。
- **标量 Q** 用均方误差。**51/201 原子**都将完整的后继概率通过 Bellman 更新投影到均匀支撑区间 `[-200, 0]`，用交叉熵训练，策略优化时取期望。
- **逆动力学** 始终由当前状态、下一环境步状态及同一目标预测当前动作。输出对角高斯的均值和 log 标准差，后者截断到 `[-5, 2]`，负对数似然在动作维和样本间平均。
- **策略** 复用 4×512 的 FQL 网络、10 步 Euler 积分、权重为 10 的蒸馏和 Q 最大化。AdamW 峰值学习率 1e-4，预热 10k 步，权重衰减 0.001，目标网络更新系数 0.005。

改变 TD 步长时只改变价值目标。采样器始终保留 `dynamics_next = s[t+1]`。四步 TD 可以使用 `s[t+4]`，前向标签仍为 `s[t+1] − s[t]`，逆向输入仍是原始的 `s[t]` 和 `s[t+1]`。

## 统一协议

- 数据集为 `antmaze-giant-navigate-oraclerep-v0` 和 `humanoidmaze-medium-navigate-oraclerep-v0`。每个配置每个环境只训练一个策略，seed 0，batch 1024，共 1M 次更新。
- 沿用 PAC-FQL 的 GCDataset 动态重标记。Critic 按 20% 当前、50% 同轨迹几何采样未来、30% 全数据集随机状态取目标。Actor 从同轨迹未来均匀采样。训练不缓存评估目标。
- 评估使用每局 reset 的 `info['goal']`。五个官方任务各 50 局，每 100k 评估并保存，进度表显示 100k 至 1M 的十个点。原始 CSV 另有第 1 步评估。最终成绩为 800k、900k 和 1M 三次五目标平均成功率的均值。
- 比较两个架构时固定环境、价值头与 TD 步长。与原 PAC-FQL 比较时，图 2 的 latent 数从基线的 16 改成了 32，还增加了两项辅助损失，不能把差异单独归因于辅助损失。
