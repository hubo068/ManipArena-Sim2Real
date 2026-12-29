# Sim V0.7　关节角差、连续回放和初值异常

[实验报告](reports/Sim_V0.7.md) · [配对与回放明细](reports/tables07.md) · [锁定配置](configs/v07.json)

## 复现

使用独立 Linux 副本，按 [V0.3](../v03/README.md) 从指定 USD 生成关节几何和范围摘要，再按 [V0.5](../v05/README.md) 完成数据准备。需要原 V0.5 配置、代码、只读缓存和 `v03/data/{geometry,scope}.json`。无需旧模型或真机盲测文件。沿用根依赖、支持 CPU 的 PyTorch 和原分析环境。实验使用 Python 3.11、PyTorch 2.6.0、NumPy 2.4.6、SciPy 1.17.1。单测只使用合成输入。

```bash
cd v07
bash run07.sh test
bash run07.sh train
bash run07.sh evaluate
bash run07.sh replay
bash run07.sh buttons
bash run07.sh fallback
bash run07.sh kinematics
bash run07.sh verify
bash run07.sh report --write-tables
bash run07.sh report --check
```

脚本隐藏 GPU，限制单线程并设置低优先级和空闲 I/O 调度。所有输出在 v07 下，重跑会更新同名结果，保存多份记录需使用独立目录。缓存来自既有整轨白名单，程序核验输入摘要。不得改划分、用全量数据重估原归一化量或读取保留轨迹。

- `train07` 只用 `new_fit`，按任务、种子从头训练，复用 V0.5 结构和优化器。终点模型保存到 `weights/`，训练摘要保存到 `data/training.json`。复核全程只加载这些终点。
- `evaluate07` 和 `strata07` 在 `new_check`、`real_check`、`real_fit` 分别评价四个时域。真机两组沿用原训练范围，后者只供补充和描述统计。主指标为十步位置误差。配对区间按整轨重采样，固定三个新种子。
- `curve07` 和 `replay07` 分别评估单次一秒预测和每 250 ms 更新参考的 30 Hz 离线回放。后者用示范反馈重新锚定，没有设备发送端。C¹ 连续只约束 XYZ。姿态沿短弧插值，夹爪线性插值。所有回放使用原分任务输入，按钮取首帧，单独的异常处理不并入回放结果。
- `buttons07` 使用冻结权重，在首帧、多帧参考、过滤三种条件下测试无扰动和异常输入。`fallback07` 为查看持续偏移结果后的追加诊断，只在过滤后的当前相对读数过大时改用已训练的遮蔽模型。
- `kinematics07` 和 `pose07` 对水果右臂使用 V0.3 官方关节链，检验时移、均值平移和姿态匹配。仿真以首个关节姿态为参考，真机以零关节姿态为参考。
- `verify07` 复算初始化和批次摘要，核对参数文件、评价输入、分层均值和回放时钟。`report07` 生成 Markdown 附录和本机图文报告。完整运行时数据和模型保持私有。

## 模型与时域

`ee` 保留每帧双臂末端 14 维和过去 50 ms 的变化。`dq` 只再提供双臂十二个对齐角差，不提供绝对关节角。`aligned` 同时提供角度和角差。仿真角差来自 q[t−1]−q[t−2]，真机来自 q[t]−q[t−1]，逐轴按最短角回绕。积木和水果用当前夹爪原值，按钮当前值减首帧。`mask_ee` 与 `mask_dq` 在训练和预测时遮蔽当前夹爪列，均保留上一间隔的变化。

`linear`、`hermite`、`carry`、`short` 的位置预测均以当前点和 1、5、10、20 步四个未来锚点为基础，未来四点匀速权重依次为 1、0.5、0、0。前两项分别线性插值和分段三次插值，后两项在三次曲线上附加 250 ms、100 ms 的跨包位置和速度修正。额外的 100 ms 方案用于描述跟踪与连续性的取舍，未据此改变训练或选取权重。
