# Sim V1.1　视觉目标估计与闭环轨迹纠偏

[主报告](../../reports/v1.1/V11.md) · [附表](../../reports/v1.1/V11_tables.md) · [冻结协议](PROTOCOL.md) · [参数](configs/v11.json) · [工作流](workflow.json)

## 如何读这个对照

把每条示范起点复制给两种目标估计器。它们都接收同一套当前本体信息与冻结的 V0.9 D 模型预测位移。其中一套还接收当前前视图，另一套将图像槽置零并从相同初值重新训练。两套估计器各自输出一个双臂一秒末端位置。两种控制器都先执行 D 的首包，此后接收各分支固定的目标并根据实际状态更新动作。

| 问题 | 固定量 | 变化量 | 主判据 |
|---|---|---|---|
| 图像是否改善目标 | 状态、种子、网络规模、样本和更新顺序 | 当前图像或零槽 | 真机训练范围内留出示范的一秒末点误差变化 |
| 学习型纠偏能否超过线性引导 | 同一视觉目标、首包、反馈频率和限幅 | 冻结 V1.0 纠偏头或线性引导 | 无扰动执行相对示范的整秒平均误差变化 |
| 受扰后是否更靠近原路径 | 同一视觉目标、起点、方向和扰动时刻 | 同上 | 末十拍相对各自无扰动执行的平均残差变化 |

三项各自按积木、水果、按钮的配对区间判断。复用的 V1.0 学习头训练时接收 D 目标。这里测量的是换用新目标时既有纠偏器的能力。视觉只在启动时输入一次，闭环反馈使用执行状态。真机数据仅为记录好的示范，独立 MuJoCo 的一秒无接触试验不提供整局分数。

## 运行和断点

在有授权记录的独立 Linux 副本根目录使用[统一入口](../shared/README.md)。第二行用于启动或接续，已完成的训练和回放分片按哈希复用。完成后查询可检查回执、预算、假设和证据完整性。

```bash
bash run.sh sim v1.1 --status
bash run.sh sim v1.1
bash run.sh sim v1.1 --status
```

- 依赖 Python 3.11.6、NumPy 2.4.6、PyTorch 2.6.0、MuJoCo 3.2.7、PyAV 18.1.0、OpenCV 4.14.0、markdown-it-py 4.3.0 和原分析依赖。复用只读的 MuJoCo 时，用 `MUJOCO_LIB_DIR` 指向包含该包的目录。启动器禁用 GPU，视频预处理至多两个单线程进程。训练和控制按任务、种子串行执行。
- 依赖既有 V0.2 视频索引与官方视频、训练区真机视频、划分和训练统计、V0.3 几何、V0.5 缓存、V0.9 D 权重、V1.0 权重与原始分片，以及三个本地检查器。公开仓库只含代码和报告。独立目录缺少原始证据时应检查授权和版本，禁止替换摘要或重新划分。45 条验证与 45 条盲测均保持封存。
- [入口适配器](flow.py) 串接 50 个阶段。没有可用图像缓存时先由 [cache11.py](src/cache11.py) 运行单帧探测与分片提取。正在运行时仅查询状态。缓存与已冻结计划绑定，不要单独重开缓存任务或改写回执。
- [study11.py](src/study11.py) 复核整轨、时间戳对应关系和权重，自动运行专项合成测试，冻结 19,071 个取样点、30,667 个评分 ID 和文档检查要求。首个积木起点先做四次 V1.0 对照。每对目标头共 4,800 步，每组控制执行 8 倍任务轨迹数加四次历史复现。预算账本含 100,800 次更新、17,248 个新分支、84 次复现和 4 次预试。
- [train11.py](src/train11.py) 重载终点权重并复算每个估计值。[control11.py](src/control11.py) 只给策略提供当前可用信息，写出执行位置和名义指令。[stats11.py](src/stats11.py) 使用不同插值与计算方式复核逐拍误差，并核对 8,624 个同起点历史分支。[report11.py](src/report11.py) 从复核结果生成并读回主报告、附表和三幅配对区间图。
- 私有运行目录为 `.sim-work/runs/sim11_front_01/`。使用 `plan.json`、`state.json` 和 `heartbeat.json` 检查计划、预算与当前进程。用 `source.json`、`input.jsonl`、`cohort.json`、`shards.json` 追踪来源，用 `training.json`、`science.json`、`acceptance.json`、`ops.json`、`decision.json` 和 `handoff.md` 追踪验收与结论。图文页为 `V11.html`。发布回执在 `.sim-work/receipts/v1.1.json`，只在独立副本使用。
- 出现异常先保存运行记录与失败件。恢复可验证的原件，再从统一入口接续。禁止手工补齐分数、重复消耗训练或回放预算、用新种子替换旧结果或依据评估表现挑选检查点。

## 只跑合成测试

这些测试使用原分析环境，不读取原始轨迹或执行物理分支。正式入口会自动准备导入路径并运行。也可从独立项目根目录单独检查。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/experiments/v1.1/src:$PWD/experiments/shared:$PWD/experiments/v1.0/src"
for v in v09 v08 v07 v05 v04 v03 v02 .; do export PYTHONPATH="$PYTHONPATH:$PWD/$v/src"; done
nice -n 15 ionice -c 3 python -B -m unittest discover -s experiments/v1.1/tests -v
```

## 补充诊断　视觉特征的截断比例

以下为主协议之外的描述性检查。仿真拟合集确定每列的均值与标准差，模型将标准化后绝对值大于 3 的分量截断。按**图像数 × 192** 统计实际会改变数值的分量。每帧只计一次，不按种子重复。各格为截断数 / 总分量数及百分比。

| 任务 | 仿真拟合 | 仿真留出 | 真机示范复核 |
|---|---:|---:|---:|
| 积木 | 18,026 / 1,179,648（1.53%） | 277 / 19,008（1.46%） | 903 / 13,824（6.53%） |
| 水果 | 18,134 / 1,179,648（1.54%） | 241 / 19,200（1.26%） | 2,555 / 24,768（10.32%） |
| 按钮 | 11,933 / 1,179,648（1.01%） | 233 / 25,344（0.92%） | 2,683 / 20,544（13.06%） |

三项任务的真机示范都有更多特征超出仿真拟合范围，按钮最明显。这说明输入分布有差异。由于相邻格和通道相关、轨迹与场景组成也不同，不能把分量数当独立样本数，或把性能变化归因于截断。未使用本表选参数或确定检查点。可在独立项目根目录仅用已验收的图像特征复算。

```python
from pathlib import Path
import numpy as np
work = Path(".sim-work/runs/sim11_front_01")
for task in ("blocks", "fruit", "buttons"):
    for tag in ("new_fit", "new_check", "real_check"):
        with np.load(work/f"frames_{task}_{tag}.npz", allow_pickle=False) as f:
            x = f["x"].reshape(-1, 48, 4)
        a = (x-x.mean(1, keepdims=True)).reshape(-1, 192)
        if tag == "new_fit":
            mu = a.mean(0, dtype=float).astype("f")
            sd = np.maximum(a.std(0, dtype=float), 1e-4).astype("f")
        z = (a-mu)/sd
        print(task, tag, len(z), np.count_nonzero(np.abs(z) > 3), z.size)
```

## 下轮复用

保留每段视频的来源哈希、整轨内状态行与时间戳。真机前视视频比状态序列多一帧，按时间戳定位，不能将尾帧对齐到最后一个状态反推起点。所有分支先比较首包，确认新目标只在首次反馈之后生效。对发生分布变化的目标单独考察视觉估计和低层训练匹配，继续分开报告示范跟踪、名义指令跟随与扰动恢复。
