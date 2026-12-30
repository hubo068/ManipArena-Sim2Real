# Sim V1.6　视觉有效信息提取与闭环指令稳定性

[六节主报告](../../reports/v1.6/V16.md) · [逐种子和工况附表](../../reports/v1.6/V16_tables.md) · [冻结协议](PROTOCOL.md) · [执行计划](workflow.json) · [配置](configs/v16.json) · [前版诊断](../v1.5/README.md)

## 实验与复现

沿用前一版的整轨分区、种子和预算。优先复核水果，再对照积木和按钮。原 45 条验证和 45 条盲测保持封存。训练和复核只用已在独立服务器归档的授权缓存。过去几版重复使用相同内部复核轨迹，区间描述该研究流程下的不确定性，无法替代新样本的外部验证。原 D 沿用历史训练范围，独立根布局标识不可得。

|阶段|实现|检查和对应产物|
|---|---|---|
|执行计划|[流程](flow.py)、[输入](src/base16.py)、[预检](src/study16.py)|追溯 V1.2 和 V1.5 的回执、整轨角色、原始窗口、时钟、模型与限额。重建的 19,071 个窗口与 V1.5 清单逐项及摘要一致|
|计费前的视觉诊断|[输入干预](src/attribution16.py)|优先水果。三路冻结预测逐项比对 V1.2。原图、错配、置零对照复现 V1.5。记录 `priority.json` 后才进入计费阶段|
|监督与训练|[方向标签及匹配训练](src/train16.py)|方向只改训练标签。复现上一版配对头，核对初始化、批次和终点参数。新头的干净张量与配对头完全一致|
|独立闭环|[运动学与变速响应](src/control16.py)|固定原 D。保存初值、名义指令、滤波驱动、外部注入和执行位置。原响应下线性引导和原配对头的 5,670 条回放与 V1.5 逐拍核对|
|评分与科学复验|[逐项对账](src/stats16.py)|逐轨重算 14 个目标、3 个控制器、6 个工况。分开计算示范误差、指令跟随、名义指令偏移和实际位置恢复。按整轨、种子重抽 4,000 次|
|报告与验收|[生成器](src/report16.py)、[回归测试](tests/)|从头读回正文、附表与网页，核验区间方向、计数、图形和表格。使用共享检查器验证分片、进度、正文、附表及发布内容|

在有历史权重、只读缓存、运行回执、Python 依赖及技能的独立项目根目录使用统一入口。公开副本不含这些私有输入。第二条命令自动检查已有阶段并接续。不得通过更换编号重复运行。

```bash
bash run.sh sim v1.6 --status
bash run.sh sim v1.6
python -B -m unittest experiments.test_layout
python -B -m unittest discover -s experiments/shared
```

专项测试由统一入口按阶段声明的模块路径执行。私有运行目录为 `.sim-work/runs/sim16_stable_01/`。核对 `plan.json`、`state.json`、`events.jsonl`、`cohort.json`、`shards.json`、`science.json`、`acceptance.json` 和 `decision.json`。自动发布检查使用 `.sim-work/receipts/v1.6.json`。硬件、官方整局评测及真实任务成功率均不在本轮证据范围。

## 如何理解对照

1. **原图与置零。** 对每个视觉头分别保留本体、原 D 和全部权重，仅将原先按训练统计标准化的 192 个图像维度置零。这可能产生分布外输入。整体对照衡量冻结网络对该干预的响应。错配依赖另一轨的特征，重抽时不重新错位，仅作描述。
2. **有限步监督。** 真实末点只参与拟合标签和事后评分。门控拟合的软标签均值等于正向严格最优的概率加一半中性概率。输出接近 0.5 既可能来自保持最优，也可能来自正反不确定，不应当作三分类置信度。
3. **运动学与速度。** 两种增强的观测和受扰标签分布不同。变速采用持续变化的平移响应系数，兼有平滑和相位滞后，旋转与底层时钟未改变。扰动叠加在滤波之后。按相同响应的无扰轨迹逐一配对，不能把受扰位置直接与另一速度组的无扰结果相比。
4. **诊断边界。** 以下补充分析在协议冻结后开展，不新增训练、模拟执行或参数选择。补充区间未校正多重比较，不能替代正文的八项主检验。新方向没有接入底层，所有闭环均使用原 D。

## 水果特征为何值得分开检查

沿用 V1.2 训练统计并核对各种子一致性，对每个视觉头分别计算截断前绝对标准分大于 3 的特征比例。单帧和多帧对应 48 个网格、每格 4 个通道，物体候选对应 12 个槽位、每槽 16 维。单帧第四通道为局部亮度标准差，多帧第四通道为当前亮度相对前两帧的变化，不宜横向混用。水果仿真 100 轨、真机训练范围复核 129 轨，每轨一个起点。

|统计量|仿真示范|真机示范|
|---|---:|---:|
|单帧 RGB 截断占比|1.44%|7.87%|
|单帧亮度标准差截断占比|0.98%|17.55%|
|多帧 RGB 截断占比|1.42%|7.90%|
|多帧亮度变化截断占比|1.81%|0.84%|
|物体候选特征截断占比|0.92%|6.58%|
|平均非空候选数|5.26|3.09|

单帧亮度统计与两种网格的颜色特征都显示分布偏移。多帧亮度变化的截断率较低。非空候选不保证是水果。仅凭截断率不能确定哪路输入造成决策损失。

## 两种训练增强的实际幅度

按登记的三次更新时刻从训练缓存重建原配对头和运动学增强头的受扰输入。每任务 1,024 个窗口 × 3 个更新相位 × 7 种子，共 21,504 对。下表取受扰输入相对干净输入的双臂较大位移模长，单位 mm。最后两列为 50 ms 末端位移差的改变量，未除以时间。

|任务|原配对位置均值|运动学位置均值|原配对位置 P95|运动学位置 P95|原配对差分均值|运动学差分均值|
|---|---:|---:|---:|---:|---:|---:|
|积木|15.02|11.57|30.87|25.96|5.86|4.52|
|水果|15.02|12.00|30.87|26.56|5.86|4.69|
|按钮|15.02|10.93|30.87|23.58|5.86|4.28|

运动学增强同步了两拍的关节与位姿，平均扰动幅度也更小。下一轮若要分离运动学一致性的独立贡献，应仅用拟合轨迹预先匹配两组末端扰动幅度与方向分布，再冻结新对照。

## 水果的三路视觉贡献

沿用正文中的 V、Z 和原 D。以下直接利用已保存的三头末点，依次把每头置零输出替换为原图输出，始终等权平均三个末点。每次加入一路，都重新计算双臂中较大的末点误差。对全部六种替换顺序取平均，即三路输出的 Shapley 分解。三项边际贡献逐轨逐种子精确相加等于 V 减 Z。这个问题与单头单独使用时的原图减置零不同，特别是其他两头可能抵消一部分偏差。

下表单位为 mm。负的域内值表示降低误差，负的跨域值表示转至真机示范时收益下降。补充区间以固定的独立随机序列 261286 整轨、种子重抽 4,000 次。两域共用种子抽样，轨迹独立。正文的预注册主分析使用 261285。两者点估计相同，区间会轻微不同。区间端点不相加。

|加入的视觉输入|仿真贡献|真机示范贡献|仿真减真机 [95% 区间]|
|---|---:|---:|---:|
|单帧|−3.333|+1.978|−5.311 [−7.149, −3.414]|
|多帧|−2.710|+2.602|−5.312 [−7.284, −3.307]|
|物体候选|−1.474|−1.156|−0.318 [−2.147, +1.526]|
|合计 V−Z|−7.517|+3.424|−10.941 [−15.292, −6.449]|
|置零相对原 D，即 Z−D|+5.805|+1.770|+4.035 [−0.422, +8.180]|
|总体 V−D|−1.712|+5.194|−6.906 [−11.321, −2.621]|

**实测。** 水果任务中，单帧和多帧相对置零的边际贡献出现方向反转。物体候选跨域差的区间覆盖零。V−D 的跨域差是 V−Z 与 Z−D 两项之和，后者部分抵消了前者。

**推断。** 值得先在保持状态和场景几何不变的条件下，独立干预网格的颜色和局部对比度。没有足够依据直接删除某个视觉头，或把物体候选解释成已识别的水果。

## 变速响应是否真正改变了后段运动

从相邻位置差乘 30 得每拍实际速度。先在同控制、同起点、同扰动下计算两响应组的速度向量差，再取两臂模长较大者，最后平均所有轨迹、种子、控制器和工况。第 30 拍积木、水果、按钮分别为 54.65、53.45、72.22 mm/s。这是速度向量差的大小，不给出快慢方向。

对同一控制器，计算变速组减直接组的末段指标增量。两个受扰工况等权。下表交互差为运动学增强头的增量减配对头的增量，单位 mm。负值表示从直接响应转到变速响应时，运动学增强头的误差增幅较小。置信区间使用与上述补充分析相同的抽样方案。绝对优劣仍以正文四个受扰工况的主检验为准。

|指标|任务|线性增量|配对增量|运动学增量|交互差 [95% 区间]|
|---|---|---:|---:|---:|---:|
|名义指令偏移|积木|−1.053|+5.579|+2.416|−3.163 [−5.446, −1.136]|
|名义指令偏移|水果|−0.790|+4.587|+1.687|−2.900 [−5.115, −1.227]|
|名义指令偏移|按钮|−1.031|+4.928|+4.215|−0.713 [−2.886, +1.263]|
|位置恢复残差|积木|−0.570|+5.603|+2.442|−3.161 [−5.166, −1.279]|
|位置恢复残差|水果|−0.280|+4.690|+1.887|−2.803 [−4.899, −1.183]|
|位置恢复残差|按钮|−0.614|+4.457|+4.062|−0.395 [−2.386, +1.452]|

**实测。** 相对配对头，运动学增强减轻了积木和水果对变速响应的敏感性。按钮的交互差区间覆盖零。线性引导本身在变速响应下的两项指标都略有下降，不能把这种变化记为学习模型的贡献。

**适用范围。** 正文的恢复改善是四个受扰工况的等权平均。直接响应下的短脉冲，运动学增强相对配对头的恢复残差在积木为 +0.089 [−4.320, +3.433] mm，在按钮为 +1.662 [−1.272, +3.903] mm，均未显示可靠改善。必须保留这些工况，不能据均值宣称每种扰动下都更稳定。详见[附表](../../reports/v1.6/V16_tables.md)。

## 执行记录与“通过”的含义

- 统一入口的 51 个执行阶段均完成。训练预算为 63 个网络、100,800 次更新。正式回放 17,010 条，另有 4 次首轨预试与 84 次历史比较，计费合计 117,898。版本不增加 GPU 占用。
- 首次部署预检在报告测试中发现旧分支名残留，修正测试引用后重放。修复发生在正式预算冻结前，未修改判据。回归同时覆盖首次张量重排、独立评分和缺失、重复、篡改的阻断。后续版本变更分支名时应同时检查模板、测试、附表与实际分片。
- 62,622 个目标和 17,010 个回放按 ID 全部对账。另用独立插值和直接索引重抽，核对 54 种任务、控制、工况组合及 126 组域内或闭环对照、6 组跨域差值。评分最大绝对差小于 0.000000001 mm。全部比较按预设方向和原分母保留。
- 冻结主检验中，只有运动学增强相对配对头的指令偏移与位置恢复两项获得跨三任务支持。三项任务对线性引导仍有明显差距。新监督未稳定超过旧方向方案或原 D。以水果为例，903 项中预测反向 2 次、保持 317 次、正向 584 次，严格优于原 D 的只有 251 项。这提示应检验学习到的方向偏置以及门控是否能主动拒绝有害修正。
- 运行证据的验收摘要为 `399fa77c1649c50a005bc02dbf66ce1b4c9a352f3e075011751626fa5b7d9f1a`，科学汇总摘要为 `1f78a88edf6340a91ecd5491610e9d1d49b5c13ddff4b77cca4c2784927d01fe`。两者与逐条评分清单的摘要含义不同。

## 补充分析的复算代码

下列脚本只读冻结数据，按顺序分别复核视觉特征、训练增强及两组补充统计。在独立项目根目录运行，使用同一 Python 环境，保存为私有工作目录下同名脚本即可。第三个脚本同时检查三头贡献逐项加和。输出按水果、积木、按钮排列。末段交互量的顺序为线性、配对、运动学、运动学减配对，先输出名义指令指标，再输出实际位置指标。

```bash
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
w=.sim-work/runs/sim16_stable_01
export PYTHONPATH="$(python -B -c 'import runpy,os;print(os.pathsep.join(map(str,runpy.run_path("experiments/v1.6/flow.py")["LIBS"])))')"
for f in feature16 magnitude16 explain16; do
    nice -n 15 ionice -c 3 python -B ".sim-work/staging/$f.py" "$w"
done
```

<details><summary>feature16.py</summary>

```python
"""Fruit only. Retain the V1.2 fitting statistics and inspect the input to clipping."""
import sys
from pathlib import Path
import numpy as np

w=Path(sys.argv[1])
z=w.parent/"sim12_goals_01"
for tag in ("new_check","real_check"):
    with np.load(w/f"frames_fruit_{tag}.npz",allow_pickle=False) as f:
        features=f["x"].astype("f")
    with np.load(z/"goals_fruit_261270.npz",allow_pickle=False) as h:
        for j,k in enumerate(("single","multi","object")):
            mu,sd=h[k+"_scale"]
            x=features[:,j]
            if j<2:
                x=x.reshape(-1,48,4)
                x=(x-x.mean(1,keepdims=True)).reshape(-1,192)
            clipped=np.abs((x-mu)/sd)>3
            print(tag,k,len(x),round(100*clipped.mean(),5))
            if j<2:
                a=clipped.reshape(-1,48,4)
                print("RGB and fourth",100*a[:,:,:3].mean(),100*a[:,:,3].mean())
            else:
                print("occupied slots",x[:,::16].sum(1).mean())
            for seed in range(261271,261277):
                with np.load(z/f"goals_fruit_{seed}.npz",allow_pickle=False) as q:
                    np.testing.assert_array_equal(q[k+"_scale"],h[k+"_scale"])
```

</details>

<details><summary>magnitude16.py</summary>

```python
"""Measure the two actual augmentation distributions without updating any model."""
import sys,json
from pathlib import Path
import numpy as np
from coords03 import geometry
from control16 import XYZ, augment, history
from control15 import history as old
w = Path(sys.argv[1])
records = list(map(json.loads,(w/"input.jsonl").read_bytes().splitlines()))
chains = geometry()
for task in ("blocks","fruit","buttons"):
    ix = np.array([r["row"] for r in records if r["task"]==task and r["role"]=="controller"])
    assert len(ix)==1024
    rows = (ix[:,None]+np.array([5,10,15])).ravel()
    with np.load(f"v05/cache/{task}_new_fit.npz",allow_pickle=False) as z:
        x=z["x"]
        current,prior=x[rows],x[rows-1]
    metrics=[]
    for seed in range(261270,261277):
        shifted = augment(current,prior,history(len(ix),seed),chains)
        dp,dd = old(len(ix),seed)
        nominal = current.copy()
        nominal[:,XYZ] += dp
        nominal[:,XYZ+26] += dd
        axes=[XYZ,XYZ+26]
        metrics.append(np.stack([1000*np.linalg.norm(
            (sample[:,a]-current[:,a]).reshape(-1,2,3),axis=-1).max(-1)
            for a in axes for sample in (nominal,shifted)],1))
    z=np.concatenate(metrics)
    print(task,len(z),"pair,kine position and delta",z.mean(0),np.percentile(z,95,axis=0))
```

</details>

<details><summary>explain16.py</summary>

```python
"""Post hoc decompositions on archived outputs. No model inference, training or simulation."""
import itertools
import sys
from pathlib import Path
import numpy as np

folder = Path(sys.argv[1])
heads = ("single","multi","object")
orders = list(itertools.permutations(range(3)))
def distance(x):
    return np.linalg.norm(x, axis=-1).max(-1)*1000

def split(task, dom):
    tag = "real_check" if dom == "real" else "new_check"
    with np.load(f"v05/cache/{task}_{tag}.npz",allow_pickle=False) as f:
        size = f["sizes"]
        ids = np.r_[0,np.cumsum(size[:-1])] + np.random.default_rng(261279).integers(size-20)
        y = f["x"][ids+20][:,[0,1,2,7,8,9]].astype(float)
    result = []
    for seed in range(261270,261277):
        with np.load(folder/f"goals_{task}_{seed}.npz",allow_pickle=False) as f:
            get = lambda k:f[dom+"_"+k]
            np.testing.assert_array_equal(ids, get("rows"))
            high, low = (np.stack([get(prefix+k) for k in heads]) for prefix in ("","zero_"))
            err = lambda x:distance((x-y).reshape(-1,2,3))
            parts = np.zeros((3,len(y)))
            for order in orders:
                state = low.copy()
                for j in order:
                    old = err(state.mean(0))
                    state[j] = high[j]
                    parts[j] += (err(state.mean(0))-old)/6
            response = err(get("visual"))-err(get("blank"))
            base = err(get("blank"))-err(get("d"))
            np.testing.assert_allclose(parts.sum(0),response,atol=1.e-10,rtol=0)
            result.append(np.column_stack([*parts,response,base,response+base]))
    return np.array(result)

def loops(task):
    pieces=[]
    velocity=[]
    for seed in range(261270,261277):
        with np.load(folder/f"loop_{task}_{seed}.npz",allow_pickle=False) as f:
            p,c=f["pos"],f["cmd"]
            init=f["start_xyz"][:,None,None,None]
            series=np.concatenate([np.broadcast_to(init,p[:,:,:,:1].shape),p],axis=3)
            v=np.diff(series,axis=3)*30
            velocity.append(distance(v[:,:,:3]-v[:,:,3:]).mean((0,1,2)))
            cols=[]
            for z in (c,p):
                a=z[...,20:,:,:]
                delta=distance(a-a[:,:,[0,0,0,3,3,3]]).mean(-1)
                direct=delta[:,:,[1,2]].mean(-1)
                slew=delta[:,:,[4,5]].mean(-1)
                diff=slew-direct
                cols.extend([diff[:,0],diff[:,1],diff[:,2],diff[:,2]-diff[:,1]])
            pieces.append(np.column_stack(cols))
    return np.array(pieces),np.mean(velocity,axis=0)

def draws(n, seed):
    ix=np.random.default_rng(seed).integers(n,size=(4000,n))
    return np.stack([np.bincount(a,minlength=n) for a in ix])/n

def bootstrap(x, source):
    return np.einsum("bet,be->bt", np.einsum("bs,set->bet",sw,x,optimize=True),
                     draws(x.shape[1],source))

def summary(value, sample):
    print(np.column_stack([value,np.percentile(sample,[2.5,97.5],axis=0).T]).round(5))

for task in ("fruit","blocks","buttons"):
    k,a,b,c=np.random.SeedSequence(261286).spawn(4)
    sw=draws(7,k)
    sim,real=split(task,"sim"),split(task,"real")
    A,B=bootstrap(sim,a),bootstrap(real,b)
    print(task,"rows=single,multi,object,V-Z,Z-D,V-D; estimate,low,high")
    print("sim")
    summary(sim.mean((0,1)),A)
    print("real")
    summary(real.mean((0,1)),B)
    print("sim - real")
    summary(sim.mean((0,1))-real.mean((0,1)),A-B)
    x,v=loops(task)
    print("velocity delta mm/s at 1,8,16,24,30",v[[0,7,15,23,29]])
    print("slew minus direct; command then recovery; linear,pair,kine,interaction")
    summary(x.mean((0,1)),bootstrap(x,c))
```

</details>
