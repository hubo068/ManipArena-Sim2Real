# Sim V0.3　复现与使用

[实验报告](reports/Sim_V0.3.md) · [分组与实测附录](reports/tables03.md)

本轮使用 [Sim V0.1](https://github.com/hubo068/ManipArena-Sim2Real/blob/main/README.md) 核验过的真机训练示范、[Sim V0.2](https://github.com/hubo068/ManipArena-Sim2Real/blob/main/v02/README.md) 固定的 1,662 条仿真示范。只做离线研究，没有向机器人发送指令的代码。

## 复现

在 Linux 独立环境安装仓库根目录的依赖。进入 `v03`，先运行合成测试。公开副本需要与前两轮相同的 `MANIPARENA_DATA` 和 `HJEPA_ROOT`，分别指向原始数据与主项目的只读根目录。合成测试无须数据。脚本关闭 GPU，使用低优先级单线程 CPU 和空闲 I/O 调度。

```bash
cd v03
bash run03.sh test
```

在单独的 OpenUSD 环境执行一次静态几何提取。该环境需能导入 `pxr`。切回安装了科学计算依赖的环境后运行其余步骤。

```bash
bash run03.sh usd
# 切回分析环境
bash run03.sh run
bash run03.sh report --write-tables
bash run03.sh report --check
```

- 先复现 V0.1 的 `audit`、`camera_usd` 与相关检查，保留 `data/v01/episodes.csv` 和 `data/v01/usd.json`。V0.2 需已有锁定清单和 `download --check` 成功的本地结果。版本、文件内容、轨迹分区、训练归一化文件或几何不一致时先排查来源。
- `study03.py` 经 V0.1 读取边界获取训练文件，核对每份轨迹表的身份、时间、标签与列布局。真实积木只取训练 361 条。原验证与 45 条盲测均不读。独立摘要排序只在本研究内划分拟合、复核组。
- 可用 `bash run03.sh run coords clock` 单独复算指定模块。发布前完整执行全部模块，避免同分区不同代码的遗留输出混用。结果保存在本地 `data/`。报告程序检查分组摘要、统计数量与关键条件，生成 `reports/tables03.md` 和 `reports/Sim_V0.3.html`。正文是研究记录，重新运行程序不会自动改写结论。
- 本地缓存、逐轨文件、训练参数、日志、几何资产及 HTML 不进入公开仓库。Markdown 附录只含汇总统计。数值细节可能随解码和光流软件版本变化。

## 接口

| 模块 | 输入和约定 | 输出 |
|---|---|---|
| `coords03.align_proprioception` | 单条轨迹 N×28，左右末端各 7，左右关节各 7。真机的右关节位置从原列 35 起。域取 `new` 或 `real` | 新仿真去首行，仅将 12 个转轴换成上一行。真机原样复制。标签及时间戳需按保留行同步切片 |
| `coords03.convert` | 基座到夹爪基座的位姿、参考位姿、正旋转和以米计的局部工具偏移 | 记录坐标或其逆变换。仅适用于已核对的坐标定义 |
| `jaw03.map_jaw` | 由 `fit_maps` 拟合的分侧读数映射，模式为 raw、fixed、robust、quantile、reverse | 返回真机读数代理和截断掩码。物理开距需另测 |
| `clock03.resample_packet` | 同系锚点 14 维、已到达的五行绝对目标和从零开始的连续包号 | 相对时间及 7 或 8 行目标，夹爪可用 linear 或 hold。无迟到补偿或硬件安全策略 |
| `sampling03.WindowSampler` | 同一任务的新版拟合轨迹，策略 window、episode、segment_order、order | `draw(数量, 种子)` 返回轨迹列表下标和窗起点。每窗含五个转移，不能跨轨 |
| `wrist03` 与 `aperture03` | 从训练范围独立选片，腕部 640×480 视频 | 对应点几何及指间距的离线代理，检测未通过的帧无法提供开度 |

动作记录对应下一状态。不得将其拼入当前输入。若应用对齐后还要监督下一步关节，须从同一对齐序列重新构造目标。最后一行没有下一状态可供复核。不要把新版离线文件的列时移强加给在线观测。
