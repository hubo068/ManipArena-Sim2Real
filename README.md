# ManipArena Sim-to-Real

[自动执行与接续](experiments/shared/README.md) · [V1.0 工作流升级及故障验收](reports/v1.0/V10_workflow.md)

在有授权数据和冻结记录的独立项目根目录运行 `bash run.sh sim v1.5 --status` 查看状态，运行 `bash run.sh sim v1.5` 启动或接续。历史回归入口为 `bash run.sh sim v1.0`。两组各 45 条验证与盲测轨迹继续封存。

研究积木颜色匹配、水果入篮和顺序按钮三项任务，从模拟示范、官方仿真控制到真机评测逐层核对。该仓库包含 CPU 分析代码、离线适配器和研究报告，没有机器人控制发送端。

| 版本 | 分析范围 | 报告 |
|---|---|---|
| Sim V0.1 | 真机和旧版仿真共 1,749 条轨迹，核查时钟、动作、相机、判分 | [实验报告](reports/Sim_V0.1.md) |
| Sim V0.2 | 新版 1,662 条仿真、旧版 160 条仿真与 1,544 条真机训练示范的时序、运动和三路图像对照 | [实验报告](v02/reports/Sim_V0.2.md) |
| Sim V0.3 | 3,206 条整轨的坐标与关节时移核查、腕部手眼和夹爪映射、20→30 Hz 时钟与分层采样 | [实验报告](v03/reports/Sim_V0.3.md) |
| Sim V0.4 | 54 个等预算模型，比较仅末端、对齐关节和未对齐关节，冻结权重核查信息泄漏 | [实验报告](v04/reports/Sim_V0.4.md) |
| Sim V0.5 | 夹爪域差异及 50–1,000 ms 多步预测，比较仅末端、对齐关节和匀速外推 | [实验报告](v05/reports/Sim_V0.5.md) |
| Sim V0.6 | 分任务夹爪、短程匀速与模型组合、逐步切换误差及水果关节退化排查 | [实验报告](v06/reports/Sim_V0.6.md) |
| Sim V0.7 | 关节角差稳定性、速度连续的 30 Hz 回放、按钮异常读数和水果右臂正运动学 | [实验报告](v07/reports/Sim_V0.7.md) |
| Sim V0.8 | 七个新种子复核、延迟与缺包回放、按钮回退和水果右臂姿态覆盖 | [实验报告](v08/reports/Sim_V0.8.md) |
| Sim V0.9 | 双臂 MuJoCo 状态反馈、积木大角差、低频姿态补样与按钮故障恢复 | [实验报告](v09/reports/Sim_V0.9.md) |
| Sim V1.0 | 首包末端目标、配对纠偏头与双臂受扰恢复 | [实验报告](reports/v1.0/V10.md) |
| Sim V1.1 | 单帧视觉目标与冻结控制器交叉比较，七种子独立 MuJoCo 局部反馈 | [实验报告](reports/v1.1/V11.md) |
| Sim V1.2 | 单帧、多帧和物体候选估计，匹配与未匹配纠偏训练，线性引导对照 | [实验报告](reports/v1.2/V12.md) |
| Sim V1.3 | 原 D、视觉残差和置信度融合目标，线性引导、学习纠偏与扰动恢复 | [实验报告](reports/v1.3/V13.md) |
| Sim V1.4 | 视觉修正收益预测、固定原 D 下的五种脉冲及恢复损失消融 | [实验报告](reports/v1.4/V14.md) |
| Sim V1.5 | D 目标预测、B 视觉表征、E 跨域差异，方向判断与两种初速下的限幅感知训练 | [实验报告](reports/v1.5/V15.md) |

**Sim V1.5 结果**　原 D 在三项真机示范复核中均优于匀速外推。水果的视觉修正相对 D 在仿真降低 1.712 mm，转到真机示范增加 5.194 mm。方向判断未稳定优于原 D。独立 MuJoCo 中，限幅感知头相对配对头的恢复差异区间均覆盖零，恢复残差比线性引导高 15.795 至 19.607 mm。继续保留原 D 和线性引导。没有评测官方整局或真机成功率。

[逐种子与分工况统计](reports/v1.5/V15_tables.md) · [复现、速度分层与故障记录](experiments/v1.5/README.md) · [冻结协议](experiments/v1.5/PROTOCOL.md)

**Sim V1.4 结果**　增加配对恢复损失后，积木、水果和按钮的平均恢复残差比仅跟踪训练分别降低 3.723、4.016、3.418 mm，仍比线性引导高 2.780、6.759、5.333 mm。水果真机示范上，视觉修正收益平均高估 7.126 mm。视觉离线估计与独立 MuJoCo 一秒回放分开验证。保留原 D 与线性引导。

[逐种子与分工况统计](reports/v1.4/V14_tables.md) · [复现、视觉失败与指令偏移诊断](experiments/v1.4/README.md) · [冻结协议](experiments/v1.4/PROTOCOL.md)

**Sim V1.3 结果**　置信度融合使积木、水果、按钮真机示范的一秒目标误差比直接使用视觉残差分别降低 2.737、3.509、2.297 mm。相对原 D，水果误差增加 1.686 mm，另两项区间跨零。固定融合目标后，自适应纠偏的扰动恢复残差比线性引导分别增加 7.999、15.342、10.225 mm。保留原 D 和线性引导。闭环证据限于独立 MuJoCo 一秒无接触片段。

[置信度分箱和逐种子对照](reports/v1.3/V13_tables.md) · [复现与固定权重诊断](experiments/v1.3/README.md) · [冻结协议](experiments/v1.3/PROTOCOL.md)

**Sim V1.2 结果**　物体候选让水果任务的真机示范末点误差比单帧降低 7.133 mm，但仍比原 D 高 6.086 mm。匹配训练让积木、水果的无扰跟踪比未匹配训练更接近示范，未达到跨三任务超过线性引导的标准。三个任务上，匹配头受扰后的残差都高于线性引导。保留原 D 和线性引导作为后续对照。闭环仅使用独立 MuJoCo 一秒无接触片段。

[训练与逐种子对照](reports/v1.2/V12_tables.md) · [复现与目标修正幅度诊断](experiments/v1.2/README.md) · [冻结协议](experiments/v1.2/PROTOCOL.md)

**Sim V1.1 结果**　同一视觉目标下，学习型纠偏未超过线性引导。积木、水果、按钮相对示范的平均跟踪误差分别增加 2.534、1.686、1.185 mm，按钮的 95% 区间覆盖零。三项的扰动恢复残差均增加。只在起点加入当前前视图，也增加了三项真机示范的一秒末端估计误差。保留线性引导与原 D 目标作为对照。本轮没有测量整局或真机成功率。

[复现与视觉分布诊断](experiments/v1.1/README.md) · [配对区间和逐种子结果](reports/v1.1/V11_tables.md) · [冻结协议](experiments/v1.1/PROTOCOL.md)

**V1.0 范围。** 从首包的预测终点提取目标，配对重训带目标和去目标的残差网络。在独立 MuJoCo 中分开衡量执行偏离示范的程度，以及受扰后与自身无扰动轨迹的距离。

[代码索引](experiments/README.md) · [报告索引](reports/README.md) · [V1.0 复现与测试](experiments/v1.0/README.md) · [逐项统计](reports/v1.0/V10_tables.md)

**V0.9 结果。** 在七个新种子上，积木大角差层的真机示范误差平均下降 0.512 mm，区间跨零。水果低频补样改善了仿真未命中组，但真机快速层七个种子均退化。独立 MuJoCo 实验比较了示范刷新、执行状态反馈、连续丢包和限速。

[独立闭环与训练复现](v09/README.md) · [配对、覆盖、执行与恢复明细](v09/reports/tables09.md)

**V0.8 结果。** 加入关节角差后，三项仿真复核的七个新种子均改善。真机示范的半秒位置误差平均下降 0.097–0.163 mm，同时重采样种子和整轨后三项区间都跨零。混合延迟与丢包下，100 ms 接续将位置二阶差分 P95 降低约 58%，跟踪误差增加 2.55–3.33 mm。

[复现与接口](v08/README.md) · [逐种子、送达时钟与姿态覆盖明细](v08/reports/tables08.md)

**V0.7 结果。** 真机示范中加入关节角差后，三项任务半秒位置误差平均下降，但每项均有一个种子退化。100 ms 跨包接续将输出二阶差分 P95 降低约 60%，跟踪误差增加约 2.3–3.1 mm。水果右臂均值平移会破坏关节与末端的一致性。

[训练与回放复现](v07/README.md) · [分层区间、异常注入与逐轴明细](v07/reports/tables07.md)

**V0.6 训练结果。** 在三项真机示范复核中，匀速与模型在 250 ms 各占一半，前五步位置误差比单用模型低 14%–19%，第五步的二阶差分误差增大。水果仅加入关节角差使半秒误差下降 0.587 mm，加入角度及角差则增加 1.530 mm。

[训练与复现](v06/README.md) · [逐步位置误差、配对区间与关节诊断](v06/reports/tables06.md)

**V0.5 训练结果。** 在按钮真机示范复核中，冻结仅末端模型、只平移夹爪初值，就能将半秒位置误差从 99.959 降至 51.486 mm。积木和水果遮蔽当前夹爪值后，位置误差略降，明显开合时的夹爪误差反而上升。

[训练与复现](v05/README.md) · [四时域误差、配对区间与开合统计](v05/reports/tables05.md)

**V0.4 训练结果。** 含帧间差分时，未对齐组在仿真上的一步位置误差比对齐组低 33.59%–62.35%。仅将关节差分换回对齐时间，优势就消失了。真机示范的离线复核没有稳定复现这项优势。

[训练与复现](v04/README.md) · [配对统计和输入交换](v04/reports/tables04.md)

**V0.3 关键发现。** 在已核验的新版离线文件中，末端位姿与前一行六轴关节角一致，夹爪与当行读数一致。真机关节角与当行末端更匹配。未对齐的仿真关节角可能提前透露下一步末端目标。未将文件时移或拟合外参写入在线控制。

[离线适配与复现](v03/README.md) · [坐标、手眼、开度、时间与采样明细](v03/reports/tables03.md)

**V0.2 已完成。** 新版 6,660 个文件通过核验。1,030,195 对相邻记录的动作均逐列等于下一状态，官方逐轨统计只覆盖 28 维中的前 14 维。4,986 段视频的显示帧数均与状态行数一致。抽样前视图像仍比真机亮约 66–74 个灰度级。本轮仅作离线分析。

[逐任务对照](v02/reports/tables02.md) · [整轨重采样区间](v02/reports/intervals02.md)

## 阅读入口

- [观测与动作适配](reports/adapter.md) · [相机、夹爪和时钟](reports/cameras.md) · [官方评分与反例](reports/rules.md)
- [示范版本记录](reports/releases.md) · [旧版仿真与真机基线](v02/reports/baseline02.md) · [V0.2–V1.0 路线](reports/roadmap.md)
- [新版文件清单、下载与验证](v02/README.md)

## 在没有数据时运行测试

使用 Python 3.11 或更新版本，在独立虚拟环境安装依赖。建议在 Linux 上运行。Shell 脚本限制 CPU 并行度并隐藏 GPU。

```bash
python -m pip install -r requirements.txt
bash run.sh test
bash v02/run02.sh profile --self-test
bash v03/run03.sh test
```

依次测试观测与动作适配、新版文件分析流程，以及 V0.3 的坐标、腕视、夹爪、时钟和采样模块。V0.4 至 V0.8 另需安装支持 CPU 的 PyTorch，再运行 `bash v04/run04.sh test`、`bash v05/run05.sh test`、`bash v06/run06.sh test`、`bash v07/run07.sh test` 和 `bash v08/run08.sh test`。这些测试均不需要访问训练数据。 V0.9 完整合成测试另需 MuJoCo 3.2.7，运行 `bash v09/run09.sh test`。

## 在本地复现实验

需要按授权自行准备 [ManipArena 数据](https://huggingface.co/datasets/ManipArena/maniparena-dataset) 和主项目的只读参考文件。仓库不提供原始数据、逐轨结果、权重、访问令牌、私有服务器配置或主项目副本。报告中的本地生成文件通过以下命令产生。

```bash
export MANIPARENA_DATA=/path/to/original/maniparena
export HJEPA_ROOT=/path/to/read-only/H-JEPA+INTACT
bash run.sh audit
bash run.sh vision
bash run.sh sourcecheck
bash run.sh camera_usd
bash run.sh verify
bash run.sh render
```

- `MANIPARENA_DATA` 为初版快照根目录，含 `real/` 和 `sim/`。版本与统计口径见 [V0.1 配置](configs/v01.json)。新版单独放在 `v02/raw/<revision>/sim/`。
- `HJEPA_ROOT/artifacts/v01/` 需提供原始整轨分区和训练集统计量。积木使用 361 条训练、45 条验证，45 条测试一直封存。程序检查固定摘要，缺失或不符时停止。不能用全数据重建归一化参数。
- `sourcecheck` 和 `camera_usd` 读取 `HJEPA_ROOT/runtime/isaac04/sim/` 中的[固定仿真源码与资产](https://github.com/maniparena/maniparena-sim/tree/8b1b53ddeec188da527e8004b0ecc9745b6469fb)。后者需要能导入 `pxr` 的 OpenUSD 环境，H 型机器人 USD 必须是完整资产。读取静态参数不启动模拟器。
- `data/v01/` 和 `logs/` 存放本地结果。验证通过后可执行 [V0.2 复现流程](v02/README.md)。Markdown 是本次实验记录，HTML 渲染器只合并正文、附录和数据图，不会自动更新研究结论。

## 解释边界

示范时钟、在线控制周期和真实设备的反馈延迟分别核查。仿真终止标志、研究代理分数和官方真机得分分别报告。适配器只进行离线数值转换。实际设备的坐标变换、工具偏移、夹爪开度和相机标定需要独立验证。
