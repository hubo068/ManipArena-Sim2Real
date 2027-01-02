# Sim V2.6　低运动拒绝、目标交换与 INTACT 动作生成

[主报告](../../reports/v2.6/V26.md) · [消融、概率与目标干预附表](../../reports/v2.6/V26_tables.md) · [冻结协议](PROTOCOL.md) · [配置](configs/v26.json)

## 研究判断

**优先保留 INTACT 首包分支、三个固定视觉基线和轻量动态对照。** 十项跨任务主判据均未获支持。下述分任务差值取前者减后者，负差有利。所有区间均使用整轨与种子配对的 95% 区间，没有多重性校正。水果只有三个种子，另两任务各两个。

### 哪些变化值得保留

- **按钮**　仿真预训练后真机微调的 E 组，INTACT 首包误差 11.648 mm。相对同监督轻量动态头为 −2.558 [−3.040, −2.059] mm，相对双腕为 −1.261 [−1.715, −0.819] mm。这是本轮最明确的动作收益。位置预测没有检验按压顺序。
- **积木**　INTACT 相对轻量动态头为 −1.315 [−1.902, −0.808] mm，相对固定三视角为 −0.377 [−1.047, 0.236] mm。动态监督本身使轻量头相对固定三视角退化 0.938 mm。对较弱基线的收益不能代替对强对照的检验。
- **水果**　INTACT 相对轻量动态头的三个种子差分别为 −1.661、+0.198、−0.648 mm，配对均值 −0.704 [−1.651, 0.340] mm。与前视的差仅 −0.011 [−0.579, 0.709] mm。对这两组比较，尚不能认定收益稳定。

**归因限制**　预实验用相同网络核对首包，最大差为 0。动作损失向 0.1、0.5、1 秒目标回传的梯度范数约为 0.01295、0.01462、0.01354。三个时距都接通，但梯度存在并不保证预测更准。训练后，全部 21 个 INTACT 检查点的动作编码器和意图动作头均相对初始值发生变化。该分支包含适配层和停用的旧头，共 3,512,232 个参数，轻量分支为 241,906 个。容量和历史编码同时改变，不能将差值只归因于 INTACT 结构。

### 仿真数据贡献

只比较 INTACT 分支。E−A 匹配总更新步数，E−R 匹配真机呈现量。下表为五拍误差，单位 mm。

|任务|E−A [95%]|E−R [95%]|
|---|---:|---:|
|积木|−0.417 [−1.191, 0.334]|−1.934 [−2.576, −1.401]|
|水果|−0.095 [−0.731, 0.511]|−0.955 [−1.460, −0.455]|
|按钮|−0.589 [−1.232, 0.013]|−1.534 [−1.942, −1.100]|

三个任务的 E−R 区间均低于零，而 E−A 均覆盖零。前者说明在相同真机呈现量上增加仿真预训练后得到的结果更好，不能排除多出 200 步更新的影响。水果一秒目标 E−A 为 −5.995 [−10.140, −1.887] mm，同结构的远期改善没有延续到固定总步数的首包误差。

### 水果远期目标与短程动作

**独立消融**　E 组相对固定三视角，单独增加分类和单独增加回归分别使一秒目标误差下降 4.949 和 2.945 mm。两者结合比单独分类低 0.937 mm，区间 [−2.760, 1.000] mm。两项监督分别有效的局部结果不能证明叠加后有额外收益。积木和按钮单加分类的五拍误差分别增大 0.554 和 0.752 mm。

**时距核查**　下表为同一批水果评分片段中 E 组轻量动态减固定三视角。0.1 与 0.5 秒为验收后只读补充。20 Hz 示范中第 2 拍对应 0.1 秒，第 5 拍是 0.25 秒，后两个预测时距均在首包之外。

|指标|配对差与区间（mm）|
|---|---:|
|0.1 秒目标|+0.209 [−0.540, 0.864]|
|0.5 秒目标|−2.680 [−4.956, −0.666]|
|1 秒目标|−5.886 [−9.967, −2.179]|
|五拍动作|−0.135 [−0.614, 0.367]|

**冻结干预**　固定三视角模型的接收端，只把一秒目标换成动态预测，目标位置平均移动 41.971 mm，动作位置移动 2.485 mm，动作误差变化为 −0.073 [−0.254, 0.060] mm。只交换 0.1 秒目标，动作误差变化为 −0.112 [−0.204, −0.040] mm。仅置零一秒目标则使五拍误差上升 3.663 mm。网络依赖目标，局部目标改进却未必沿降低动作误差的方向传递。干预一次更换该时距的 14 个通道，主评分只测 XYZ。置零包括夹爪，不能理解为执行保持指令。

**补充干预**　同时替换三个预测时距，保留接收模型的当前隐状态、历史和参数。表内为五拍误差的变化，单位 mm。没有未来示范输入。本项仅作探索。

|接收端|目标来源|动作位移|动作误差变化 [95%]|
|---|---|---:|---:|
|固定三视角|动态|4.053|−0.363 [−0.757, −0.029]|
|动态|固定三视角|3.725|+0.279 [0.042, 0.535]|
|INTACT|动态|1.237|+0.072 [−0.121, 0.324]|
|动态|INTACT|2.043|+0.166 [0.053, 0.274]|

在固定三视角接收端，换入全部动态目标后误差下降 0.363 mm，换成完整动态模型比这个中间结果高 0.228 [−0.278, 0.763] mm。后一项还包含当前表征和解码器差异。这个分解依赖交换顺序，不能证明哪一层抵消了收益。它提示应分别检验目标组合、直接状态通道和执行时长。

### 静止拒绝的代价

水果轻量动态 E 的一秒关系共 38 个，其中低运动 18 个，运动 20 个。校准区有 19 个有效关系。三个种子都选中温度 8。Brier 从 0.362 降至 0.259，仍高于固定输出 0.5 的 0.250。温度网格只允许不变或降低置信度，保持 0.5 分类决策。T 为 8 时，校准后达到 0.75 要求原概率约为 0.99985。不要把拒绝率增加解释为识别能力提高。

|条件|零变化|原始软预测|校准软预测|仅拒绝|校准后拒绝|
|---|---:|---:|---:|---:|---:|
|低运动|2.989|24.739|29.255|21.807|8.109|
|运动|40.482|38.721|34.593|40.495|41.206|
|全部|22.722|32.098|32.065|31.643|25.528|

单位 px。拒绝后仍保留全部关系作为分母。校准后保留比例从未校准拒绝时的 62.3% 降到 21.1%。在运动子集，校准软预测比零变化好，追加拒绝后这项优势消失。仅凭当前结果不宜把这个阈值接入动作控制。积木的一秒运动只有 3 个关系，按钮有 12 个，不能按独立轨迹解释这些分母。

**下一轮**　加入与首包终点对齐的 0.25 秒目标，分别训练容量匹配的动作头、显式历史通道和固定预测器。继续把低运动拒绝留在离线诊断，优先验证运动风险与保留比例的权衡。

## 对照与边界

|分支|视觉输入|新增关系监督|动作路径|
|---|---|---|---|
|full|三视角|无|V2.2 轻量动作头|
|face|前视|无|V2.3 去掉腕视后重训|
|dual|双腕|无|V2.4 去掉前视和候选输入后重训|
|motion|三视角|运动分类、条件位移|V2.5 轻量动作头，无梯度投影|
|cls|三视角|仅运动分类|重新训练轻量动作头|
|reg|三视角|仅条件位移|重新训练轻量动作头|
|actor|三视角|运动分类、条件位移|训练 INTACT 动作编码器与意图动作头|

保留所有基础损失。分类和回归单独重训，未激活读出不参与相应评分。A 使用纯真机 400 步，R 使用其 200 步中点，E 使用仿真预训练 200 步再真机 200 步。各任务所有分支配对。同一训练组的样本流相同，E 与 R 的真机呈现逐项相同。E−R 的差异含额外仿真和优化步。比较不同容量模型时只匹配更新步、批量和数据权限。

**分区**　三个任务各取原训练分区内部复核轨迹的前 8 条做温度校准，后 16 条统一复核。温度只依据前 8 条的有效关系拟合，不能用后 16 条选择阈值、温度、种子或分支。旧模型在历史上用 24 条做过离线复核。对整组重放是为了核对旧权重、时钟和均值。本轮复核仍不构成独立盲测。原 45 条验证和 45 条盲测继续封存。

**使用限制**　相机输入为原三视角网格及历史差分，物体关系是二维弱标注。静止拒绝只改变辅助预测，未反馈给动作网络。五拍表示 20 Hz 示范中的 250 ms。指令历史缺失，使用测得的状态表达和示范代理。没有在仿真或真实设备运行。

## 实现与复验

|环节|核查内容|文件|
|---|---|---|
|冻结与入口|版本、资源、依赖、分片、预算和统一验收|[工作流](workflow.json) · [阶段注册](flow.py) · [范围](src/scope26.py)|
|预检与复放|三视角、前视、双腕、动态的历史来源，连续帧、掩码和因果性|[阶段逻辑](src/study26.py)|
|动作生成|固定相同的 H-JEPA 子网络初值和关系读出，检查动作编码器与意图动作头的签名变化|[训练代码](src/fit26.py)|
|关系估计|独立按标量复核每个温度、Brier 分数、位移和拒绝比例|[校准与拒绝](src/cal26.py)|
|信息传递|在同一窗口更换预测目标，保持接收模型参数和当前编码不变|[目标干预](src/path26.py)|
|评分与发布|双臂几何、逐轨配对、图表复算、篡改测试|[评分](src/score26.py) · [统计](src/stats26.py) · [图表](src/report26.py) · [测试](tests/)|

在具备授权数据、历史权重和已冻结代码的独立项目根目录使用下列命令。

```bash
bash run.sh sim v2.6 --status
bash run.sh sim v2.6
```

运行号为 `sim26_transfer_01`。私有记录位于 `.sim-work/runs/sim26_transfer_01/`。检查 `plan.json`、`state.json`、`probe.json`、`training.json`、`science.json`、`acceptance.json`、`ops.json`、`handoff.md` 和 `.sim-work/receipts/v2.6.json`。公开仓库不含原始标注、缓存、逐窗结果和模型。正式流程按已扣账训练单元接续，禁止对同一已完成单元重新训练。

<details>
<summary>展开补充的水果三时距交换与只读复验脚本</summary>

在独立 A10 项目根目录执行，使用统一入口的低优先级单线程 CPU 环境。保留原始结果。每项差值同时用两种配对统计实现复核。

```python
"""After acceptance only. No model updates and no calibration samples."""
import sys
sys.path.insert(0,"experiments/v2.6")
import flow,fit22,fit25,fit26,path26
import torch
import numpy as np
from scope26 import ROOT, PLAN, OLD22, OLD25, VERSIONS
from data22 import read, sha, load, S
from stats26 import paired, check

w = ROOT/".sim-work/runs"/PLAN["run_id"]
state = read(w/"state.json")
receipt = read(ROOT/".sim-work/receipts/v2.6.json")
assert receipt["status"]==state["status"]=="PASS" and state["spent"]==16800
assert receipt["study"]==sha(w/"science.json")
ref = read(w/"science.json")["tasks"]["fruit"]
high,low = fit22.setup()
archives = dict(state["external"])
for stage in state["completed"].values():
    archives.update(stage["outputs"])


def verified(path):
    assert archives[str(path)]==sha(path)
    return path


def run(seed):
    prefix = f"fruit_{seed}"
    x = torch.zeros(384,344)
    cache = verified(OLD22/"fruit.npz")
    with np.load(cache,allow_pickle=False) as z:
        x[128:] = torch.from_numpy(z["real_check_obs"][128:])
    models = {"full":fit22.Heads(high),"motion":fit25.MotionHeads(high),
              "actor":fit26.Model(high,low,"actor")}
    reps,goals,packets = {},{},{}
    for name,folder,suf in (("full",OLD22,""),("motion",OLD25,"_motion"),("actor",w,"_actor")):
        m = models[name].eval()
        file = verified(folder/(prefix+suf+"_E.pt"))
        m.load_state_dict(torch.load(file,weights_only=True,map_location="cpu"))
        rep,sg,packet = path26._capture(m,x,name)
        reps[name],goals[name],packets[name] = rep,sg,packet[128:].numpy()*S
        with np.load(verified(folder/(prefix+suf+".npz")),allow_pickle=False) as q:
            np.testing.assert_array_equal(q["E_full_packet"][128:],packets[name])
            np.testing.assert_array_equal(q["E_full_sg"][128:],sg[128:].numpy()*S)
    combos = [("full","motion"),("motion","full"),("actor","motion"),("motion","actor")]
    swapped = {(a,b):fit26.decode(models[a],x,reps[a],goals[b])[128:].numpy()*S for a,b in combos}
    with np.load(cache,allow_pickle=False) as z:
        y = z["real_check_packet"][128:]
        g = z["real_check_sg"][128:]
    dist = path26.distance
    out = {}
    for name in models:
        for j,ms in enumerate((100,500,1000)):
            out[name+"_"+str(ms)] = dist(goals[name][128:,j:j+1].numpy()*S,g[:,j:j+1])
        out[name+"_packet"] = dist(packets[name],y)
    for a,b in combos:
        key = a+"_"+b
        change = dist(swapped[a,b],y)-dist(packets[a],y)
        out[key+"_change"] = change
        out[key+"_move"] = dist(swapped[a,b],packets[a])
        out[key+"_rest"] = dist(packets[b],y)-dist(swapped[a,b],y)
        np.testing.assert_allclose(change+out[key+"_rest"],dist(packets[b],y)-dist(packets[a],y))
    return out


with torch.no_grad():
    data = [run(seed) for seed in VERSIONS["fruit"]]
for key in data[0]:
    x = np.stack([q[key] for q in data])
    result = paired(x)
    check(x,result)
    name,tag = key.split("_",1)
    if tag in ("1000","packet"):
        field = "goal" if tag=="1000" else "packet"
        assert abs(result["diff"]-ref["scores"][field][name][2])<1.e-8
    print(key,*(round(v,5) for v in [result["diff"],*result["ci"]]))
for key in ("100","500","1000","packet"):
    x = np.stack([q["motion_"+key]-q["full_"+key] for q in data])
    result = paired(x)
    check(x,result)
    print("dynamic minus full",key,*(round(v,5) for v in [result["diff"],*result["ci"]]))
```

</details>
