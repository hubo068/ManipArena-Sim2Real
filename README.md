# ManipArena Sim-to-Real

研究积木颜色匹配、水果入篮和顺序按钮三项任务，从模拟示范、官方仿真控制到真机评测逐层核对。该仓库包含 CPU 分析代码、离线适配器和研究报告，没有机器人控制发送端。

| 版本 | 分析范围 | 报告 |
|---|---|---|
| Sim V0.1 | 真机和旧版仿真共 1,749 条轨迹，核查时钟、动作、相机、判分 | [实验报告](reports/Sim_V0.1.md) |
| Sim V0.2 | 新版 1,662 条仿真、旧版 160 条仿真与 1,544 条真机训练示范的时序、运动和三路图像对照 | [实验报告](v02/reports/Sim_V0.2.md) |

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
```

前一项测试多路观测时序、刚体变换、夹爪标定和动作包重采样。后一项用合成的 Parquet、视频和双臂序列检查新版分析流程。均不需要访问训练数据。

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
