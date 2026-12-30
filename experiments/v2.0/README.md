# Sim V2.0　纯真机训练基线与感知、控制解耦

[主报告](../../reports/v2.0/V20.md) · [配对与分相位附表](../../reports/v2.0/V20_tables.md) · [协议](PROTOCOL.md) · [冻结计划](workflow.json) · [配置](configs/v20.json) · [上一轮](../v1.9/README.md)

## 研究问题与边界

本版把目标预测当作可替换的上层。原 D 是历史预测器。字母 D 在六组中另指八成真机的混合训练。六组不用历史预测、视觉网络、权重或统计量。所有新分支均以中性首包和相同线性控制器执行。历史四个分支只在固定原 D 条件下相互比较。控制器保留限幅、时钟、运动学逆解等工程规则，视觉候选来自色度分割。全程不接入硬件。

|比较|固定项|可回答的问题|
|---|---|---|
|B、C、D、E、F 各对 A|总训练量、种子、架构、控制与评估|用仿真替换真机样本的效果|
|E 对 C|两域轨数及呈现量、训练总量|先仿真后真机与交错混合有何差异|
|A 物体对 A 本体或网格，E 物体对 E 本体|同一权重与控制器|改变输入视图后的增量，不等同于分别训练的模型消融|
|历史原 D 的四种控制|目标、首包、工况与起点|线性、运动学、自适应和固定增益的相对表现|
|补充 F 对 D|两域呈现量均相等|第二阶段合成恢复与交错训练的合并差异，不能分离顺序和扰动|

## 入口与复验

在有授权数据、V1.9 只读复核目录与既有配置的独立项目中运行。继续封存原 45 条验证和 45 条盲测。只读历史划分清单与训练统计，不能用公开代码代替受限数据、权重或历史回执。

```bash
bash run.sh sim v2.0 --status
bash run.sh sim v2.0
```

准备环境时，若尚未冻结且缺少真机训练区的三帧缓存，在已配置的项目 CPU 环境运行以下命令。按视频分片复用，先核查训练整轨清单和旧复核集互斥。运行冻结后应从可信原件恢复缺失缓存，禁止重抽。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for task in blocks fruit buttons; do
  nice -n 15 ionice -c 3 python -B -c 'import sys, runpy; sys.path.insert(0,"experiments/v2.0"); import flow; runpy.run_module("shots20",run_name="__main__")' "$task"
done
```

|文件|职责|证据|
|---|---|---|
|[流程](flow.py)、[来源](src/base20.py)、[研究入口](src/study20.py)|预检、无更新反传、复现、训练、仿真、验收|冻结的原始输入、分片、预算和回执|
|[取帧](src/shots20.py)、[外观干预](src/appearance20.py)|训练补样和双域点标复核|36 条整轨的 2304 个窗口与原清单的 19071 行分别核对|
|[统一观测](src/interface20.py)、[训练](src/train20.py)|从头训练、模态切换和权重重放|域掩码、批次、目标、每域独立轨数和实际呈现量|
|[控制](src/control20.py)|新组中性首包与线性控制、历史分支复核|44 个起点的 13 条分支与 6 种工况|
|[双遍统计](src/stats20.py)、[独立复算](src/independent20.py)|逐拍核对、配对重抽、首包和目标传递|73227 条评分、216 个区间、234 个控制单元|
|[报告](src/report20.py)、[专项测试](tests/)|复核图表数值、训练量、分支及负面结论|图文版在授权运行目录，公开版只含代码与汇总|

## 接入完整网络之前

前视图与本体的共同基准是轨内时间。仿真关节对齐时钟比当前末端早 50 ms。预测器只能取当前及历史观测。轨号与时钟用来核查边界，不进入训练矩阵。接口预留未来状态预测和动作分段生成的类型约定，尚无完整 H-JEPA 或 INTACT 权重对接。

|字段|形状与含义|缺失或坐标约定|
|---|---|---|
|seconds、joint_seconds|每样本 3 个帧时刻及 1 个关节时刻，单位秒|20 Hz 示范名义时钟|
|robot|52 维，左、右末端各 7 维，关节 12 维，后接各自增量|沿用 V0.5 双臂坐标、米与弧度，夹爪为既有记录量|
|grid|48 格，每格 RGB 均值与灰度对比度|只取当前前视|
|objects、bounds|最多 12 个候选，每个 16 维及归一化 xyxy 边界|位置、宽高和速度在图像平面，短长速度分别用 50 和 100 ms，缺失置零并用有效位和连续性区分|
|relation_valid|每候选对两臂各一位|当前全部为假，不能从相机像素虚构公制距离|
|goal|双臂各 3 维的绝对目标|以各臂当前位姿叠加预测位移，控制器只接收 XYZ，不预测接触或任务得分|

## 实测补充结果

主分析的真机示范目标上，B 和 F 在三项任务均劣于 A。E 与 C 使用相同的两个域、每域各 12 轨、各 102400 次呈现。相对 C，E 在水果和按钮上分别减少 4.942 mm 和 6.603 mm 目标误差。E 在这两个任务上相对 A 的区间仍包含零。训练顺序可能影响最后保留的能力。两方案抽中的具体行和每域视图序列也可能不同。

### 相同配比下比较恢复训练

以下是正式主检验外的全任务诊断。F 是先真机后仿真偏轨恢复，D 是交错混合。表内为 F 减 D 的配对差及 95% 区间，单位 mm，负值有利于 F。真机示范分母为 72、129、107 轨，独立闭环为 11、18、15 个起点。恢复残差取末十拍。

|任务|真机示范目标|无扰示范跟踪|受扰恢复|目标改善轨数|
|---|---|---|---|---|
|积木|+9.020 [3.949, 14.108]|+1.361 [−1.878, 4.798]|−0.199 [−0.541, 0.053]|26/72|
|水果|+25.559 [17.872, 33.466]|+2.570 [−1.566, 6.424]|+0.169 [−0.039, 0.380]|28/129|
|按钮|+36.381 [25.081, 47.998]|+7.829 [0.335, 14.666]|+0.170 [−0.007, 0.351]|25/107|

F 的目标误差在三个任务上都更高，三项恢复区间都包含零。训练只模拟运动学偏轨，保持相机输入不变。现有证据无法分辨末段仿真覆盖了真机能力、观测不一致和扰动分布不匹配各自的贡献。下一步应加入相同阶段顺序的无扰仿真对照。

### 线性更新触限

每任务每组分母为起点数 × 7 种子 × 6 工况 × 3 次反馈。任一手臂达到 50 mm 上限时计一次。无论触限与否均参与评分。

|任务|每组更新次数|A|B|C|D|E|F|
|---|---|---|---|---|---|---|---|
|积木|1386|330|256|273|257|316|280|
|水果|2268|447|866|349|403|401|724|
|按钮|1890|1346|894|1111|1215|1290|782|

按钮 A 的触限比例为 71.2%。首包保持、反馈步长限制和一秒窗口都会约束目标差异在执行中的表现。离线目标差不能直接换算成跟踪或恢复收益。

### 双臂与前视的接口复核

每行均使用 12 条拟合轨、768 个窗口。用已有几何链从关节角及历史差分重建前一拍到当前拍的位姿变化。以下为差分与记录的单臂残差 P95。位置单位 mm，旋转单位度。视觉速度为所有有效短时匹配的图像平面速度模长 P95，横纵分别按画面宽高归一化，每秒计。候选含背景和手臂，不能解读为物体公制速度。

|任务|域|左位置|右位置|左旋转|右旋转|空候选窗口|有效短时匹配|速度 P95|
|---|---|---|---|---|---|---|---|---|
|积木|真机|0.06938|0.07397|0.00509|0.00153|0|2898|0.4249|
|积木|仿真|0.00025|0.00026|0.00006|0.00006|0|3632|0.2405|
|水果|真机|0.04449|0.03215|0.00515|0.00207|11|2774|0.4469|
|水果|仿真|0.00024|0.00029|0.00005|0.00006|0|3931|0.2609|
|按钮|真机|0.04744|0.05834|0.00461|0.00469|0|2409|0.2532|
|按钮|仿真|0.00023|0.00025|0.00006|0.00006|0|2824|0.3425|

这是同一坐标约定下的局部增量一致性检查。它不能验证绝对基座位置、相机外参或实体工具中心。本版未重新标定。水果真机有 11 个训练窗口无候选，缺失标记随输入保留。

## 运行与发布记录

预实验首次对账在训练前拦截了轨内索引错误。按照当前行所属轨迹的起点恢复局部时钟，核对新增 2304 个窗口并通过三任务预实验。正式运行 `sim20_interface_01` 的 50 个阶段全部通过，完成 43 个计费单元，预算 117520，余额 0。

发布前 Git 检查发现统计脚本一处空行尾空格。保留原运行、冻结包与回执，[只读复验](src/repair20.py) 校验 203 项原输出后再生成独立评分。当前 `sim20_interface_01_verify` 的预算为 0，入口不会重新训练。除独立运行标识外，两个清单的每一行和科学统计必须一致。原实验配置保留在私有冻结包中，公开 [workflow.json](workflow.json) 登记原始预算和复验身份。

## 补充诊断的复算

以下脚本仅在正式验收后读取已认证文件，补充比较 F 与 D。沿用主分析重抽方式，并用独立实现复算及与两组对 A 的差相减核对。该对比不属于 13 项主检验，不影响原判定。后半段用既有运动学链复算训练窗口 50 ms 增量，并核查视觉速度与缺失值。

```python
import sys
from pathlib import Path
sys.path.insert(0, "experiments/v2.0")
import flow
import stats20 as s
import independent20 as check
import numpy as np

w = Path(".sim-work/runs/sim20_interface_01").resolve()
doc = s.read(w/"science.json")
assert s.sha(w/"scored.jsonl")==doc["score_sha256"]
assert s.read(w/"state.json")["status"]=="PASS"
for task in s.REAL:
    records = []
    ref = s.reference(task,"real",True)
    for seed in s.SEEDS:
        goals,z = s.raw(w,task,seed)
        g = np.stack([goals["real_"+k] for k in "ADEF"],axis=1)
        goal = check.mm(g.reshape(len(ref),4,2,3)-ref[:,None,-1])
        pos = z["pos"]
        take = s.selection(task)
        tracking = check.mm(pos[:,:,::2]-ref[take,None,None]).mean((2,3))
        residual = check.mm(pos[:,:,1::2,-10:]-pos[:,:,::2,-10:]).mean((2,3))
        caps = z["caps"].sum(axis=2)
        records.append((goal,tracking[:,[4,7,8,9]],residual[:,[4,7,8,9]],caps[:,4:10]))
    print(task)
    for label,arr in zip(["","tracking_","recovery_","caps"],zip(*records)):
        matrix = np.stack(arr)
        if label=="caps":
            print("A B C D E F",matrix.sum((0,1)), "out of",matrix.shape[0]*matrix.shape[1]*18)
            continue
        a,d,e,f = matrix.transpose(2,0,1)
        result = s.compare(f,d,s.draw(d.shape[1]))
        check.interval(f,d,result)
        pairs = doc["tasks"][task]["paired"]
        check.close(result["diff"],pairs[label+"F_A"]["diff"]-pairs[label+"D_A"]["diff"])
        print(label or "goal", round(result["diff"],3),np.round(result["ci"],3),
              "wins",int(((f-d).mean(0)<0).sum()),"of",len(d.T))

from coords03 import fk,geometry,SIDES
from train20 import observation,upstream,cache
from scipy.spatial.transform import Rotation
meta,_ = upstream()
chains = geometry()
for task in s.REAL:
    for tag in ("real_fit","new_fit"):
        ix,obs = observation(w,task,tag,cache(task,tag,meta))
        assert len(ix)==768 and not obs.relation_valid.any()
        x = obs.robot.astype(float)
        out = []
        for j,side in enumerate(SIDES):
            q = x[:,14+6*j:20+6*j]
            last = q-x[:,40+6*j:46+6*j]
            first,second = np.split(fk(chains[side+"_arm"],np.vstack([last,q])),2)
            delta = second[:,:3,3]-first[:,:3,3]
            rot = second[:,:3,:3] @ first[:,:3,:3].transpose(0,2,1)
            r = Rotation.from_rotvec(x[:,29+7*j:32+7*j])
            angle = (Rotation.from_matrix(rot)*r.inv()).magnitude()
            residual = np.linalg.norm(x[:,26+7*j:29+7*j]-delta,axis=1)
            assert np.isfinite(angle+residual).all()
            out.extend([1000*np.percentile(residual,95),np.degrees(np.percentile(angle,95))])
        count = obs.objects[:,:,0].sum(1)
        linked = obs.objects[:,:,10]>0
        speed = np.linalg.norm(obs.objects[:,:,11:13],axis=2)[linked]
        print(task,tag,np.round(out,5),int((count==0).sum()),int(linked.sum()),round(float(np.percentile(speed,95)),4))
```
