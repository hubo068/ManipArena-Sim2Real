# Sim V2.3　去腕视、去显式关系损失、去动作代理的重训

[主报告](../../reports/v2.3/V23.md) · [配对与关系明细](../../reports/v2.3/V23_tables.md) · [预先冻结的协议](PROTOCOL.md) · [配置](configs/v23.json) · [前版基线](../v2.2/README.md)

## 实验结论与联训决策

**腕视**　水果去腕视重训后，纯真机 A 一秒目标误差下降 9.016 mm，仿真预训练 E 下降 4.990 mm。五拍动作也分别下降 0.958 和 0.808 mm。两组均受益。前版固定权重屏蔽腕视会损害预测，说明已有网络依赖这些通道，但允许重新学习时，其他特征能补偿。两版种子分母不同，不能把两个干预的幅度直接相减。去腕视后水果的 E−A 为 +0.582 [−2.292, +3.458] mm，尚无证据表明仿真内容是腕视问题的唯一原因。积木 E 的五拍动作反而退化 0.554 [0.210, 0.928] mm，不宜全局去腕视。

**运动史**　去历史后的水果 E−R 比完整模型低 4.719 mm。E 一秒目标误差的点估计增加 2.848 mm，区间覆盖零。R 增加 7.567 [4.704, 10.414] mm。相对差改善主要源自对照组退化。三个任务的 A 和 E 五拍动作均明确退化。后续应保留实测历史并将独立实发通道设置为可缺失字段。

**显式关系**　移除相对运动损失后，水果 E−R 的变化为 +0.303 [−2.099, +2.575] mm，证据不足。这里测的是首帧前两槽组成的二维代理，未移除所有物体信息。下表以同一秒的前视像素为单位，对真机复核窗口按可用掩码评分。

|任务|有效对|严格对|严格对中运动数|严格对静止预测|严格对完整 A|严格对完整 E|
|---|---:|---:|---:|---:|---:|---:|
|积木|274|134|82|5.007|9.765|7.852|
|水果|345|243|55|1.485|2.610|2.303|
|按钮|323|200|4|0.240|0.948|1.235|

三任务严格对上，预测相对向量保持不变的平均误差均更低。严格筛选丢掉了部分运动实例，例如水果从 114 对减到 55 对。该检查适合发现跟踪不稳定，单独作为训练筛选规则可能引入静态偏差。下一步应按任务语义标识手、物体和目标区，并分别评分运动与静止片段，保留零变化基线。

**联合训练决策**　先保留纯真机完整基线、去腕视基线和同预算仿真预训练，验证腕部图像的时序、外观和门控。未取得可靠三维关系或实发反馈前，不将色块槽号和示范代理写成完整网络的语义真值。

## 如何读这些差值

完整模型与三项消融各有 R、A、E。R 是 A 训练的中点。以下均为同一任务同一初值、同一批真机轨迹上的离线误差，越低越好。

|比较|保持一致|能回答的问题|仍然混合的因素|
|---|---|---|---|
|E−A|400 步，批量 256|用仿真替代前一半真机呈现的效果|顺序、样本域和真机重复次数|
|E−R|51200 次真机呈现，逐窗同序|在已有真机呈现量上追加仿真预训练是否有效|额外 200 步与优化器历史|
|A−R|同一条纯真机训练路径|追加 200 步重复真机训练的效果|步数和重复呈现|
|去除后 E−R 减完整 E−R|以上真机呈现量、配对轨迹及初值|去除该因素是否改变两组的相对差|E 和 R 均可能改变，须分别看组内差|

完整模型复现原七个种子。重训只比较原顺序的前两个种子，水果增加第三个。完整模型与每个消融条件的配对种子严格相同。不能把七种子均值与消融均值直接相减。每项重训只有一个因素变化。所有未获得支持的假设照常结束。

## 监督链与消融边界

|证据|如何判读|实现与回归|
|---|---|---|
|三视角和历史通道|两腕的当前值、100 ms 差分共 144 维。过去五行示范动作共 70 维。移除时训练和推理均隔离对应通道|[训练](src/fit23.py) · [测试](tests/test_fit23.py)|
|二维相对运动|只去除相对向量变化的两个损失分量。保留个体位移和从下游回传的间接梯度。原掩码仍参与分母|[单元预检](src/study23.py) · [前版标签](../v2.2/src/object22.py)|
|身份与关系可靠性|原始身份掩码与严格一致性分开记录。严格掩码不改变训练和主评价分母。静止预测用于识别低运动伪优势|[一致性](src/reliable23.py) · [回归](tests/test_reliable23.py)|
|时序与来源|单独验证示范代理、仿真实测和仿真实发。手臂按左、右排列。末端指令并非真实机器人回执|[来源](src/diagnostics23.py) · [测试](tests/test_semantics23.py)|
|配对推断|先对单轨的 16 窗口等权，再对整轨和种子配对重抽。逐窗几何、评分账本、两种实现的区间与表图相互核对|[计分](src/score23.py) · [重抽](src/pairs23.py) · [测试](tests/test_pairs23.py) · [报告](src/report23.py)|

### 时钟和动作来源

- 示范两域合计 74607 对相邻记录。过去五个动作标签等于从当前往回五个已观测状态的末端字段。不能用这一列构造真实机器人跟踪误差。
- 主项目仿真 10 个训练布局、1140 个包。上一包指令与下一包历史可逐项对齐的有 1130 对。每个布局末包没有后继。按同一拍、同一臂将投影后的实发指令与实测位置相减，11400 个臂时刻平均距离 7.985 mm。该量不同于相对示范的预测误差。
- 本轮未输入真实下发日志，未更新完整 INTACT，不包含扰动恢复、独立闭环、官方整局或真机执行。若后续只有示范，应显式标记实发通道缺失，不能用未来帧、计划指令或逆推量填成实发。

## 水果补充复核

以下为独立描述性复核，单列在主协议之外。未改变方案、训练、分母、标注或阈值。

### 1. 水果、筐与候选排序

第一份点标在查看检测输出前完成，每轨至多取一颗两帧均可辨认的水果。另一独立 Agent 没有看到第一份点标或候选输出，重新查看相同的无标记图，列出能识别的全部水果。两次均按同轨同类别匹配。首轮 18 个标注都在第二份中找到，真机 20 个端点的中心差中位数 1.000 px，仿真 16 个端点为 0.000 px，两域最大差均为 3.606 px。按 16 px 邻近规则，重合样本的首帧命中和双端命中计数与主报告相同。两次均为模型目视估读，不属于独立人工真值。

第二次读图扩大到全部可见水果。每域 12 条拟合轨，按轨内可识别水果计数，同一轨可有多个，不能当作独立样本。筐按轨计数。两端要求同一候选 ID，水果和筐不得共用 ID。四槽检查允许任意两槽，未进入主检验或训练流程。

|域|确认水果数|首帧有近邻|双端同 ID|筐双端有近邻 / 轨|前两槽构成水果筐对|任选四槽构成水果筐对|
|---|---:|---:|---:|---:|---:|---:|
|真机|23|7|6|6/12|0/23|1/23|
|仿真|30|18|14|7/12|0/30|8/30|

**推断**　排序限制会丢失部分可用配对，尤其在仿真。即使取消排序限制，真机首帧 23 颗水果也只有 7 颗能在四槽内找到近邻，提示还存在候选覆盖不足。筐中心可能靠近已入筐的其他水果，二维近邻不保证实例类别或抓取意图。几何连续也不等于语义正确。需要有身份、有目标区、有遮挡标记的时序数据再验证。

### 2. 用七种子完整基线定位退化

本表独立复算原 V2.2 七个种子，包含全部 24 条水果复核轨、每轨 16 窗口。按臂展开的一秒误差使用对应单臂，其他行均为每窗双臂最大值。误差单位为 mm，负差表示改善。不可直接与三种子消融差相减。

|时距和口径|R|A|E|
|---|---:|---:|---:|
|0.1 秒|14.793|12.985|12.728|
|0.5 秒|40.910|42.877|41.735|
|1 秒|74.319|80.139|78.119|
|1 秒左臂|56.523|59.691|58.576|
|1 秒右臂|44.341|50.039|45.310|

按示范的一秒双臂较大位移在轨内平均后排序，对半分组。这个分组只用于评分后描述，不送入网络。末列计数按种子与窗口平均后比较。

|组别|轨数|平均位移 mm|R|A|E|E 比 R 差的轨数|
|---|---:|---:|---:|---:|---:|---:|
|位移较小|12|93.055|67.727|74.135|73.094|10|
|位移较大|12|117.434|80.911|86.144|83.143|7|

**推断**　E 相对 R 的均值从 0.1 秒改善，到 0.5 秒和 1 秒退化。纯真机 A 也有同向变化。两臂一秒误差均出现退化，较小位移组更明显。仅凭这些描述性均值无法归因到右臂、大运动或仿真内容。后续可检查较远时距的目标损失是否与短程动作目标竞争。

### 3. 补充复算代码

从独立项目根目录按工作流的单线程 CPU 环境执行，依赖前版私有验收记录。第二份点标是独立文件，每轨保存筐中心与可辨认水果的类别、初末帧坐标。两份标注按相同顺序读取。下列代码只读，未写入主实验目录。

```python
from pathlib import Path
import hashlib,json
import numpy as np

root=Path(".sim-work/runs/sim22_supervision_01").resolve()
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert digest(root/"state.json")=="bcd1a7f74d6cb0009cc412579c0e9de93cfc24e50c7199376f2a5d742b63567e"
state=json.loads((root/"state.json").read_bytes())
def certified(stage,name):
    p=root/name
    assert digest(p)==state["completed"][stage]["outputs"][str(p)]
    return p

with np.load(certified("labels_fruit","fruit.npz"),allow_pickle=False) as f:
    truth=f["real_check_sg"][...,:3]
    movement=np.linalg.norm(truth[:,2],axis=-1).max(-1)*1000
    groups=np.argsort(movement.reshape(24,16).mean(1),kind="stable").reshape(2,12)

errors=[]
for s in range(261270,261277):
    name=f"fruit_{s}"
    with np.load(certified("train_"+name,name+".npz"),allow_pickle=False) as f:
        errors.append([np.linalg.norm(f[a+"_full_sg"][...,:3]-truth,axis=-1)*1000
                       for a in "RAE"])
e=np.array(errors)
assert e.shape==(7,3,384,3,2) and np.isfinite(e).all()
ref=json.loads(certified("science","science.json").read_bytes())["tasks"]["fruit"]
for j,k in enumerate(("short","half","goal")):
    v=e[:,:,:,j].max(-1)
    for i,a in enumerate("RAE"):
        assert abs(v[:,i].mean()-ref["scores"][k][a])<1e-8
    print(k,v.mean((0,2)).round(3))
for j,k in enumerate(("left","right")):
    v=e[:,:,:,2,j]
    for i,a in enumerate("RAE"):
        assert abs(v[:,i].mean()-ref["scores"][k][a])<1e-8
    print(k,v.mean((0,2)).round(3))
goal=e[:,:,:,2].max(-1).reshape(7,3,24,16).mean((0,3))
for ix in groups:
    print(len(ix),round(movement.reshape(24,16)[ix].mean(),3),
          goal[:,ix].mean(1).round(3),int((goal[2,ix]>goal[0,ix]).sum()))

import sys
sys.path.insert(0,"experiments/v2.3")
import flow
from data22 import record,episode,read
from diagnostics23 import label
from scope23 import CONFIG, MARKS
note=MARKS.with_name("second23.json")
assert digest(note)=="c18262bfed200b7e0bd61880a59c2cf6eef9e0c2e38b746e3d2d54033c167598" and digest(MARKS)==CONFIG["anchors"]
for domain in ("real_fit","new_fit"):
    rows=[r for r in read(certified("preflight","source.json"))
          if r["task"]=="fruit" and r["tag"]==domain]
    offsets,flags,shared=[],[],[]
    pair4,tray,distinct=0,0,0
    for row,m,(x,y,points) in zip(rows,read(MARKS)[domain],read(note)[domain],strict=True):
        c=record(row)
        z=episode(c,domain=="new_fit")
        i=int(c["t"][7]//2)
        def near(a,b,u,v):
            def at(t,x0,y0):
                distance=np.linalg.norm(z["objects"][t,:,1:3]*[320,180]-[x0,y0],axis=1)
                return set(z["ids"][t][(distance<=16)&(z["ids"][t]>=0)])
            return at(i,a,b) & at(i+10,u,v)
        tubs=near(x,y,x,y)
        tray+=bool(tubs)
        for p in points:
            fruit=near(*p[1:])
            distinct+=int(np.linalg.norm(np.array(p[1:3])-[x,y])>32)
            pair4+=int(any(f!=b for f in fruit for b in tubs))
            result=label(z,c,[*p,x,y])
            flags.append([int(result[k]) for k in ("hit","matched","top","durable")])
            if p[0]==m[0]:
                offsets.extend(np.linalg.norm((np.array(m[1:5])-p[1:]).reshape(2,2),axis=-1))
                shared.append(flags[-1])
    print(domain,len(shared),np.median(offsets),max(offsets),np.sum(shared,0),
          len(flags),np.sum(flags,0),tray,pair4,distinct)
```

## 复现方法

先在已获准的独立环境核验 [V2.2](../v2.2/README.md) 数据和回执，按 [共享流程](../shared/README.md) 准备检查器。在独立项目根目录执行下列命令。已通过的运行优先读回，不要清空目录或更换种子。

```bash
bash run.sh sim v2.3 --status
bash run.sh sim v2.3
```

[工作流](workflow.json) 和 [入口](flow.py) 固定了运行标识与输入。[范围定义](src/scope23.py) 只接受已登记源摘要。单次点标文件为私有缓存 `.sim-work/cache/anchors23.json`。样例图来自水果两域拟合轨按原顺序的第八个起点及一秒后的前视帧，各帧为 320×180 显示坐标。两份点标均不得投入优化。公开仓库不包含这些数据、视频、原始输出或权重。

私有证据位于 `.sim-work/runs/sim23_ablate_01/`。查看 `state.json` 和 `events.jsonl` 核对扣账与恢复，`diagnostics.json` 查身份和动作来源，`training.json` 查模型与呈现流，`shards.json` 和 `science.json` 查重算，`acceptance.json`、`ops.json`、`handoff.md` 与 `.sim-work/receipts/v2.3.json` 查交付。
