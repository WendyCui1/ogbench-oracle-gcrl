# Oracle GCRL 新增对照实验

新增两个环境各四组，共 8 个独立作业。原四组的命令和输出路径保留。每个作业从头训练一个策略，五个任务共享参数。可与旧作业放在同一个输出目录。

## 内网启动

先按 [安装和数据说明](ORACLE.md#内网运行) 准备 Python 环境和两个环境的四个 NPZ 文件。以下命令在仓库根目录执行。已克隆仓库时先更新。

```bash
git pull --ff-only
export DATA=/path/to/ogbench-data
bash run_new_8gpu.sh --dry-run
bash run_new_8gpu.sh
```

脚本按 CRL、IQL、TRL、DCRL 的顺序分配 GPU。0–3 跑 AntMaze Giant，4–7 跑 HumanoidMaze Medium。每个进程独占一张可见卡，训练用 GPU，评估沿用 CPU。默认数据目录为 `~/.ogbench/data`，输出目录为 `runs`。脚本在启动前检查数据文件和已有作业，控制台日志在 `runs/launch-*/`。任一进程失败会返回非零退出码。可以设置 `OUTPUT` 改变根目录，后续查询须带上同一个 `--output`。

也可选用下面的串行命令。请避免和上面的八卡脚本重复执行同一作业。冒烟测试使用单独的 smoke 目录，缩小为 batch 8，更新两次，每次五任务各一局。

```bash
python oracle.py new --env both --dry-run
python oracle.py new --env both --dataset-dir "$DATA" --smoke
python oracle.py new --env both --dataset-dir "$DATA"
```

只补跑某个缺失作业可用 `python oracle.py trl --env antmaze --dataset-dir "$DATA"`。已有同名输出时指定新目录。训练中查看所有作业用第一条命令，缺失项显示为横线。后两条严格检查对应作业是否齐全并生成 JSON。

```bash
python oracle.py matrix --env both --progress
python oracle.py new --env both --summary-only
python oracle.py matrix --env both --summary-only
```

## 统一协议

- 两个数据集为 `antmaze-giant-navigate-oraclerep-v0` 和 `humanoidmaze-medium-navigate-oraclerep-v0`。状态和动作分别为 29/8 维与 69/21 维。训练用离线轨迹动态重标记，所有策略输入环境状态和二维 XY 目标，Actor 目标按同轨迹未来均匀采样。训练不使用五个测试坐标或缓存目标。
- 共用 [OGBench 入口](impls/main.py) 与 [评估函数](impls/utils/evaluation.py)。每局从 reset 读取当局的 `info['goal']`。评估温度 0，保留各方法的动作生成方式。每次评估 5 × 50 局。仅 seed 0，γ=0.995，每 100k 评估和保存一次直到 1M。另保留第 1 步评估。逐目标成功率见 eval.csv，主表保留十个 100k 间隔的五目标均值，最终分数取 800k、900k、1M 三次均值。
- [TRL 附录 C.3 和表 4、5](https://arxiv.org/pdf/2510.22512#page=18) 的标准状态任务设置是新增组的依据。这里改为单种子、每目标 50 局，原文每目标 15 局。HumanoidMaze Medium 有对应配置。状态版 AntMaze Giant 未列出，按 AntMaze Large 迁移并将 γ 从 0.99 改为 0.995。后者也会改变几何采样的未来步长。
- 四个新增组使用 3×512 MLP、batch 1024、Adam、学习率 3e-4，有目标网络时 τ=0.005。对照时统一的是更新数和评估预算。batch 256 的作业每次抽取的主批样本数为其四分之一。DCRL 还会采独立子批，各组总计算量不同。

## 与原四组的区别

| 作业 | 价值学习及目标 | 策略 | batch |
|---|---|---|---:|
| 原 scaling_crl | 4 层残差双塔，批内二元对比 | DDPG+BC | 1024 |
| 原 lac | 32 层残差 Critic，4 步 51 原子回报分布 | 确定性 Actor + MSE BC | 256 |
| 原 pac_fql | Perceiver，1 步 201 原子回报分布 | Flow BC + 单步策略蒸馏 | 256 |
| 原 pac_fql_4 | 仅将上一行 TD 改为 4 步 | 同上 | 256 |
| 新 crl | 普通 MLP 双塔，批内二元对比，潜变量 512 维 | DDPG+BC | 1024 |
| 新 iql | GCIQL，双标量 Q、单步 TD，V 做 expectile 0.9 回归 | DDPG+BC | 1024 |
| 新 trl | 随机中间点两段价值相乘，完整观测目标的教师蒸馏到 XY Critic | 重参数化梯度 + BC | 1024 |
| 新 dcrl | 直接用 XY，递归分解与独立的 25 步价值传播 | 重参数化梯度 + BC | 1024 |

新四组均未使用 C51。TRL 和 DCRL 的二元交叉熵拟合标量可达性。CRL 与 Scaling CRL 的损失形式相近，但采样器和动作预处理也有差别。要单独判断 TD 步长的影响，可比较原来的 PAC-FQL 配对。

## 代码来源与采样细节

[配置与数据适配](impls/agents/references.py) 只用于新增组。以下 α 按 AntMaze Giant / HumanoidMaze Medium 排列。

| 方法 | 价值目标采样与参数 | α |
|---|---|---|
| CRL | 100% 同轨迹几何未来，批内负样本 | 0.1 / 0.1 |
| IQL | 当前 20%、同轨迹几何未来 50%、随机 30%，按索引命中给 0 并停止 bootstrap，未命中给 −1 | 0.3 / 0.1 |
| TRL | 100% 同轨迹几何未来，区间内随机选中间点，κ=0.7，λ=0，开启 oracle_distill | 0.7 / 0.1 |
| DCRL | 128 个并行递归槽，按中点拆分，先子段后父段，第一因子用在线网络、第二因子用目标网络，dc_expectile=0.5，传播 expectile=0.7，ensemble_op=mean | 0.7 / 0.1 |

- [TRL 作者代码 adfec6f](https://github.com/aoberai/trl/tree/adfec6f2493146bca268f08feaf571765534cc03) 提供 [CRL、GCIQL、TRL 和采样器](impls/reference/trl/)。TRL 按[作者命令](https://github.com/aoberai/trl/blob/adfec6f2493146bca268f08feaf571765534cc03/hyperparameters.sh) 配置。表 5 未列 CRL/IQL 的 α，采用 [OGBench 的对应任务配置](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/hyperparameters.sh)。IQL 在训练日志内的名称为 gciql。
- DCRL 来自[独立论文](https://arxiv.org/abs/2609.02237)，按[作者脚本 3e33d18](https://github.com/yeonsumia/dcrl/blob/3e33d188abc260600fd765e084d95941730fe07c/scripts/train_ogbench.sh) 选择 [DCRLNStepAgent](impls/reference/dcrl/dcrl_nstep.py)，训练日志名为 dcrl_nstep。25 步只用于价值传播，每个环境步仍执行一次动作。论文表 19 将传播目标的同轨迹 50% 列为几何采样。[作者实际实现](impls/reference/dcrl/datasets.py#L1269-L1301) 在固定 25 步分支采用从当前到轨迹末端均匀插值后取整，另有当前 20% 和随机 30%。此处保留代码行为。
- 两套上游代码各自保留 MIT 许可。迁入文件只调整模块导入路径和行尾空白，复用本仓库的 Flax 状态工具。新增组按上游把数据动作裁剪到 ±(1−1e−5)。TRL 仓库的采样器按终止标记排除末端索引，和原四组直接按 valids 选取的范围略有差别。TRL 逐样本损失仅在写日志时求均值。训练数据、验证集、评估和 checkpoint 均由本仓库入口管理。
