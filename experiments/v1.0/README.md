# Sim V1.0　目标条件引导与闭环纠偏

[立项与验收](PROTOCOL.md) · [冻结配置](configs/v10.json) · [实验报告](../../reports/v1.0/V10.md) · [逐项统计](../../reports/v1.0/V10_tables.md)

## 运行条件

使用独立 Linux 副本。保留 [V0.3 关节几何](../../v03/README.md)、[V0.5 缓存](../../v05/README.md)、V0.7 和 V0.8 的代码及 [V0.9](../../v09/README.md) 的 D 权重、训练记录和执行结果。本轮固定真实上游输入的摘要，在有权限的原实验副本中可回放。公开仓库不含数据、模型、原始输出和凭据。重新生成的输入需先单独检查版本与数值差异，不要跳过冻结检查。仅运行合成测试无需旧权重和示范。

实测版本为 Python 3.11.6、NumPy 2.4.6、SciPy 1.17.1、PyTorch 2.6.0、MuJoCo 3.2.7 和根分析依赖。若复用已有的只读 MuJoCo 目录，环境变量 `MUJOCO_LIB_DIR` 指向包含 mujoco 包的目录。否则使用当前解释器已安装的库。程序不需要渲染、GPU、相机流或 Isaac Sim。运行期间不改启动器和被执行的源码。

## 顺序与断点

在独立项目根目录开始。以下流程使用固定终点，没有依据复核成绩选模型的步骤。

```bash
python -B -m unittest experiments.test_layout
cd experiments/v1.0
bash run10.sh test
bash run10.sh freeze
bash run10.sh train pilot
bash run10.sh run pilot
bash run10.sh train
bash run10.sh run
bash run10.sh verify
bash run10.sh report
bash run10.sh report --check
```

冻结和拟合流程均在版本内部运行。试跑只评估第一个起点的 18 个分支，计分文件独立。首对模型按同一完整预算训练，正式阶段检查后复用。训练、执行与局部复核也支持命令后追加任务名 `blocks`、`fruit` 或 `buttons`。分任务运行完后须执行不带任务参数的 verify 做全量核对。本次按任务分流，每个进程单线程，最多两个低优先级 CPU 工作进程。

- `data/frozen.json` 在计分前记录配置、协议、输入与预期分支的 SHA-256。每个起点仅提供观测和初始夹爪信息。输入清单还保留调度字段和不重叠的第二起点，两者逐次分开送入模型。
- `weights/` 和 `data/train_*.json` 记录配对模型、初始和终点参数摘要、训练矩阵与采样次序。只有通过核对的完整对才复用。
- 每任务每种子产生一份含 18 个分支每轨实测值的 JSONL、一份完整执行与指令位置 NPZ 和一个完成记录。未写入完成记录时先核查现场，保留原始异常，禁止直接拼接、覆盖或剔除。完整分片按摘要校验后跳过。
- `verify` 重建输入、训练张量、配对参数和逐拍分数，检查 V0.9 同起点对照，核对 38,808 项后生成 `data/summary.json` 与 `data/scored.jsonl`。评分过程使用示范后续，策略回调只接收当前状态、启动参考、阶段和本次冻结目标。
- `report` 根据汇总和报告正文生成附表和本地 HTML。以 `report --check` 核对内容一致性。正式主张见正文，附表包含补充起点、初速、资源和异常注入对照。

## 文件分工

| 模块 | 核心职责 |
|---|---|
| [base10](src/base10.py)、[freeze10](src/freeze10.py) | 版本与划分检查、固定整轨与配对分支 |
| [head10](src/head10.py)、[train10](src/train10.py) | 目标记忆、残差训练样本、带目标与去目标的配对重训 |
| [control10](src/control10.py)、[run10](src/run10.py) | 关节反馈、四类工况和六种控制方案、扰动和评分隔离 |
| [verify10](src/verify10.py)、[report10](src/report10.py) | 从执行轨迹重算误差、配对统计和图文输出 |

本实验没有物体、夹持接触和任务评分。目标是模型从本体状态推断的一秒末端位置，不能代表视觉规划器、官方闭环或真机性能。
