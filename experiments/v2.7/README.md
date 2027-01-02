# Sim V2.7　执行时距与 INTACT 动作机制

[实验报告](../../reports/v2.7/V27.md) · [完整附表](../../reports/v2.7/V27_tables.md) · [冻结协议](PROTOCOL.md) · [实验设置](configs/v27.json)

## 科研判断

**暂时保留原 INTACT 首包和固定前视基线。** 五个跨任务主判据均未得到支持。新时距方案在按钮任务的首包误差上升。容量匹配后，保留显式乘积的头在三个任务上都没有可靠超过加宽对照。以下是本轮数据支持的选择和仍需排查的原因。

### 动作通道的贡献因任务而异

仿真预训练再真机微调的 E 组。每项为保留全部通道的 250 ms 方案减去指定对照的五拍误差，负差有利。区间按整轨和种子配对重抽，单位 mm。每任务 16 条训练区内部复核轨迹，每轨 16 窗。积木、按钮各一个种子，仅反映轨迹差异。水果两个种子。未校正多重比较。

|任务|相对原头 [95%]|相对去历史 [95%]|相对去目标 [95%]|相对去状态 [95%]|
|---|---|---|---|---|
|积木|+0.188 [−0.140, +0.468]|−1.669 [−2.288, −1.099]|−0.083 [−0.478, +0.270]|−1.939 [−2.610, −1.299]|
|水果|+0.214 [−0.847, +1.343]|+0.402 [−0.045, +0.848]|+0.254 [+0.017, +0.481]|−0.219 [−1.446, +1.116]|
|按钮|+0.356 [+0.089, +0.631]|−0.165 [−0.687, +0.338]|−1.292 [−1.726, −0.916]|−0.827 [−1.280, −0.402]|

- **积木**　直接历史和当前通道各有收益。加入独立目标条件的差异不明确。
- **水果**　前视首包 9.909 mm，对齐方案 10.311 mm。对齐头在推理时把中间目标置零，误差上升 0.782 mm。重新训练去目标的模型，误差反而比保留条件低 0.254 mm。前者说明已训模型会用中间目标，后者检验有无直接通道时能学到的性能。两者回答不同问题。增加第三个时距复核种子后，对齐减原头为 +0.160 [−0.549, +1.027] mm，仍未显示稳定改善。
- **按钮**　保留目标通道有利，同时把中间目标提前到包末会退化。应独立比较目标的时距、内容和损失权重，不能从这一轮推导按钮顺序准确率。

### 数据贡献、低运动和多包风险

**相同总更新**　对齐方案首包 E−A 仅积木的区间低于零。水果一秒目标 E−A 为 −5.875 [−12.716, −1.399] mm，首包仅 −0.272 [−1.400, +0.808] mm，重现远期收益没有稳定传到首包。按钮 250 ms 目标 E−A 上升 2.412 mm。**相同真机呈现**　三个任务首包 E−R 的区间均低于零，E 多训练了 200 步，不能归为纯数据来源优势。

**低运动**　对齐 E 组的新拒绝机制相对旧校准阈值降低了三任务的低运动误差。积木 17 个有效关系对全部被拒，运动对仅 3 个，不能记作成功。水果保留率提高，但 38 对总体误差 22.783 px 仍略高于零位移基线 22.722 px。按钮 31 对总体误差从校准拒绝的 15.357 降到 13.862 px，零位移为 14.829 px。标签太少，暂不将这一规则用于动作。

**自回归**　对齐方案在积木、水果、按钮的首包误差为 10.648、10.311、12.034 mm，第四包为 77.133、80.934、106.457 mm。递推末点在三个任务上都劣于直接一秒目标。该离线对照固定了视觉和关节，训练损失只监督首包。需要将输入陈旧和误差反馈的影响拆开。

**独立 MuJoCo**　水果 A 组对齐方案相对原头的无扰指令误差变化为 −0.062 [−0.196, +0.036] mm，示范误差变化为 −2.885 [−8.521, +1.585] mm，恢复残差变化为 −0.537 [−1.819, +0.654] mm。三者区间均覆盖零。对齐方案自身的无扰指令误差为 0.667 mm，无扰示范误差为 31.386 mm。即使物理模型紧跟参考指令，参考指令仍可能偏离示范。

**下一步假设**　优先用首包、两包、四包损失交叉对比保持观测与因果刷新，检查能否在不牺牲首包的条件下降低第四包误差。另保留同宽非乘性动作头，检查当前状态和目标交互。使用原 A、E、R 预算并增加配对种子前应先确定要缩减的其他分支。

## 复验记录

统一入口通过 31 个阶段。逐权重复放 63 份新检查点和五种历史对照，核对 56 份首包分片、43008 条逐窗结果、三任务合计 693 个配对诊断，以及 64 个独立物理分支。导出后核对 12 张表、7214 个单元格和 9 组区间图坐标。另按下方脚本重放 12288 组四包序列。后续三包与保存结果逐值相等，另一种旋转运算的预测最大绝对差为 0，未观察到递推位姿触及输入裁剪边界。报告中的主检验均未通过科研支持门槛，未追加训练。

## 归因与工程边界

1. **对齐只改变位姿监督**。预测槽对应 100、250、1000 ms。中间视觉与关系监督仍取 500 ms，同一隐表示有多重时距语义。历史头的 250 ms 数字来自预测位置插值。若要验证更细的视觉时间表征，还需要输入时间戳或独立的时距编码。
2. **三种重训切断的是直接通道**。历史仍可能经过规划器传到动作头。以 z 表示当前投影、g 表示目标投影、h 表示历史编码，去目标使用 z、−z、−z²、h。去状态使用 0、g、0、h。后者同时移除了乘积，不能单独解释成当前信息的价值。推理时将一个时距的目标置零仍保留投影偏置和其余目标，和去目标重训分开解释。
3. **拒绝只覆盖二维关系预测**。增益和温度只用内部校准轨拟合，单独计算误差和保留率。预测夹爪、接触真值或实发动作都没有被该规则覆盖。低运动标签受读点误差限制，布尔运动标签不是接触判据。
4. **独立物理每四分之一秒反馈**。每个包内动作都相对包起点，在 30 Hz 上按时间插值。积分状态按 60 Hz 取样。两次半拍交接会迟 1/60 秒。加的是逆运动学参考目标脉冲，未模拟外力。任一手臂关节增量受限即计一次，比例合并无扰动与受扰动 960 拍。初始关节速度归零，第一包历史取示范代理，后续改用积分状态。传感闭环只更新本体状态。没有官方环境整局或真机控制。

## 运行与接续

在具备已授权数据、已签收缓存、原始只读依赖、MuJoCo 3.2.7 和技能检查器的独立副本运行。公开仓库不含私有数据、权重、逐轨结果或回执。环境变量沿用独立项目部署的 CPU 解释器和只读库目录。日常入口和中断接续相同。

```bash
bash run.sh sim v2.7 --status
bash run.sh sim v2.7
```

[流程](flow.py)登记来源与各阶段输入输出，[训练器](src/fit27.py)负责五种重训，[四包递推](src/pack27.py)和[物理接入](src/plant27.py)分开记账。[拒绝模块](src/reject27.py)复算有效标签分母，[评分](src/score27.py)逐窗计算后按整轨配对，[报告程序](src/report27.py)核对所有表格及图形。私有工作目录由 [workflow.json](workflow.json) 的 run_id 确定。故障先查 state.json、events.jsonl 和对应命令回执。禁止绕开锁重做已扣费单元。

启动准备阶段的清单测试捕获了历史分支列表未导入的问题。保留初稿后补入导入项，通过完整专项测试再启动唯一正式运行。该故障发生于训练前，没消耗优化预算。预算测试固定检查训练、物理执行、原始分片和成品四项计数。

<details>
<summary>四包递推的只读复验脚本</summary>

在项目根目录、单线程低优先级 CPU 环境用 Python 执行。先核对最终验收、权重和原始序列摘要。再对原始实现逐值重放，用另一路四元数旋转复算历史并检验后续三包。只读权重和冻结观测，不访问原始封存轨迹，不执行新的物理分支。

```python
import sys
sys.path.insert(0,"experiments/v2.7")
import flow
import numpy as np
from scipy.spatial.transform import Rotation as R
from scope27 import ROOT,PLAN,BASE,UNITS,OLD22,OLD26,ARMS
from data22 import load,read,sha,S
from pack27 import model,advance

w = ROOT/".sim-work/runs"/PLAN["run_id"]
receipt = read(ROOT/".sim-work/receipts/v2.7.json")
state = read(w/"state.json")
assert receipt["status"]==state["status"]=="PASS" and state["spent"]==16864
assert receipt["study"]==sha(w/"science.json")
archive = dict(state["external"])
for stage in state["completed"].values():
    archive.update(stage["outputs"])


def checked(file):
    assert archive[str(file)]==sha(file)
    return file


def refresh(x,y):
    out = x.copy()
    pose = out[:,:14].reshape(-1,2,7)
    tip = y[:,-1]
    pose[...,:3] = pose[...,:3].astype(float)+4*tip[...,:3]
    final = R.from_rotvec(tip[...,3:6].reshape(-1,3))
    before = R.from_euler("xyz",pose[...,3:6].reshape(-1,3))
    pose[...,3:6] = (final*before).as_euler("xyz").reshape(-1,2,3)
    pose[...,6] = tip[...,6]
    hist = out[:,26:96].reshape(-1,5,2,7)
    for j in range(5):
        h = y[:,j].copy()
        h[...,:3] -= tip[...,:3]
        rel = R.from_rotvec(h[...,3:6].reshape(-1,3))*final.inv()
        h[...,3:6] = rel.as_rotvec().reshape(-1,2,3)
        hist[:,j] = h/S
    return np.clip(out,-5,5)


n,err,clips = 0,0.,0
for t,s,v in BASE+UNITS:
    if v not in ("actor","aligned","matched"):
        continue
    folder = OLD26 if v=="actor" else w
    tag = f"{t}_{s}_{v}"
    raw = load(checked(w/f"series_{tag}.npz"))
    z = load(checked(OLD22/f"{t}.npz"))["real_check_obs"]
    for a in ARMS:
        checked(folder/f"{tag}_{a}.pt")
        checked(folder/f"{tag}.json")
        infer = model(w,t,s,v,a)
        p = raw[a+"_ar"]
        x = np.zeros_like(z)
        x[128:] = z[128:]
        natural,removed = infer(x,True)
        np.testing.assert_array_equal(natural[128:],p[:,0])
        np.testing.assert_array_equal(removed[128:],raw[a+"_off"])
        x = x[128:]
        for j in range(1,4):
            alt = refresh(x,p[:,j-1])
            x = advance(x,p[:,j-1])
            np.testing.assert_allclose(alt,x,rtol=0,atol=1.e-6)
            np.testing.assert_array_equal(infer(x),p[:,j])
            clips += int(np.any(np.abs(x[:,:14])>=5.,axis=1).sum())
            np.testing.assert_array_equal(x[:,96:],z[128:,96:])
            np.testing.assert_array_equal(x[:,14:26],z[128:,14:26])
            delta = np.abs(infer(alt)-p[:,j])
            assert np.isfinite(delta).all() and delta.max()<1.e-6
            err = max(err,float(delta.max()))
        n += len(p)
assert n==12288
print("verified 4 packets per window",n,"max absolute discrepancy",err,"pose limit hits",clips)
```

</details>
