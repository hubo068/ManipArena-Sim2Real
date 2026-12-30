# Sim V1.8　视觉语义解耦与线性引导上的自适应残差控制

[六节主报告](../../reports/v1.8/V18.md) · [逐种子与分相位对照](../../reports/v1.8/V18_tables.md) · [冻结协议](PROTOCOL.md) · [执行计划](workflow.json) · [配置和点标](configs/v18.json) · [V1.7](../v1.7/README.md)

## 实验与接续

实验限定为内部离线诊断与独立 MuJoCo 一秒无接触回放。原 45 条验证和 45 条盲测继续封存。内部复核集在多个版本中重复使用，原 D 沿用历史训练范围，根布局标识不可得。不能据此推断初次遇到新布局时的表现、官方整局成绩或真机成功率。

在具备授权数据、历史缓存、依赖、验收记录和检查器的独立项目根目录使用统一入口。入口绑定原实验和唯一的零预算复验。先查运行状态，使用同一复验记录接续。公开版本不含私有视频、分片、模型与回执。

```bash
bash run.sh sim v1.8 --status
bash run.sh sim v1.8
```

原实验预先用下列命令提取标注面板，写入独立缓存。已有面板保持只读。复验依赖原实验文件与指纹，不能仅凭公开仓库生成私有证据。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 15 ionice -c 3 python -B -c 'import sys,runpy; sys.path.insert(0,"experiments/v1.8"); import flow; runpy.run_module("panel18",run_name="__main__")'
```

|环节|代码|复核内容|
|---|---|---|
|输入与运行|[入口](flow.py)、[版本](src/base18.py)、[阶段检查](src/study18.py)|历史回执、配置及模型指纹、隔离、19,071 个窗口逐项比对。仅更新闭环入选标志|
|水果干预|[面板](src/panel18.py)、[等面积试验](src/attribution18.py)|两域各 32 个等距中点，按原顺序读回视频及时间戳。核对原图特征和三头预测。拟合前生成 1,736 个诊断值，复验时逐项重放并独立重算区间|
|固定预算拟合|[排序、校准、控制门](src/train18.py)|按整轨隔离排序与校准。四个门共用初始化和批次，各自独立训练。冻结运动学增强头的输入、标签及权重对齐历史指纹|
|独立闭环|[控制器](src/control18.py)|固定原 D，同一起点交叉六种方法、三种相位和两种扰动条件，重用线性引导与运动学增强头的零相位结果|
|结果与成品|[评分](src/stats18.py)、[报告](src/report18.py)、[测试](tests/)|从逐拍分片复算 50,211 项主账评分，检查完整性、历史基线、概率、增益和 126 组差值与区间。读回正文、附表、网页和图形|

## 预算与故障接续

1. `.sim-work/runs/sim18_semantic_01/` 保留原始前瞻实验。46 个阶段完成，其中 43 个计费。训练 100,800 步，新增闭环 16,800 条，历史对照 84 条，探针 4 条。共 117,688，剩余 0。[入口](flow.py) 中的 `prospective` 保留阶段定义。本轮使用的原始 16 个文件存于私有 `.sim-work/staging/frozen18.tar.gz`，协议和配置原样保留。
2. 原流程在复核训练和水果干预时，同一进程两次调用 PyTorch 的并行线程设置，连续两次报错后按规则阻断。原 `state.json` 保留 BLOCKED 与全部失败记录。修复仅将水果干预的线程设置移到独立进程入口，联合复核由训练审计初始化一次。[回归测试](tests/test_repair18.py) 覆盖嵌套调用。
3. [恢复程序](src/repair18.py) 的独立复验目录为 `.sim-work/runs/sim18_semantic_01_verify/`。它核验原始代码包、计划、状态、事件、671 个外部输入、204 个输出及 43 次计费。预检与试运行重建输入清单，比较全部条目、阈值、八项假设和文档标准。仅对复验记录另设标识和路径，计费为零，禁止训练与执行新轨迹。接续依赖证据如有缺失或损坏，应从可信备份恢复后按原入口复核。
4. 复验目录中，`provenance.json` 对接原始指纹与预算，`shards.json` 索引 21 组评分，`fruit.npz`、`priority.json` 和 `training.json` 留存水果干预数据与复核结果。[独立复算程序](src/independent18.py) 不导入项目评分函数，在生成报告后核验逐项分数与配对统计。核查 `science.json`、`acceptance.json`、`decision.json` 和 `.sim-work/receipts/v1.8.json` 即可对照原始结论和发布依据。[共享工作流](../shared/README.md) 执行三个个人技能的适用检查。

## 补充诊断

以下分析在协议冻结后开展，均只读既有结果。保留原估计总体、随机种子和各工况。补充区间按种子与整轨配对重抽 4,000 次，未校正多重比较。它们不替代主报告的八项假设，不据此选择阈值或模型。

### 1. 预测移动量与目标误差

本次授权视频元数据仅提供任务级标签。研究 Agent 根据起点前视图选择一处能辨认的水果和一处背景，另一 Agent 独立看图核查。配置中每项依次为可见类别、物体横纵坐标、背景横纵坐标，单位为 320×180 预览像素。数组按每域两张 4×4 面板的行优先顺序排列。仿真第 23 项、真实示范第 1 项标记为空，均有明显遮挡。点标只用于干预，未进入拟合。两域物体类别构成和局部纹理不同，每张图只标一个目标，不能把标注次数理解为场景物体总量。

两个窗口均为原图 32×32 像素，只占一帧面积的 0.111%。表中移动量为干预前后预测目标的双臂较大距离，单位 mm。差值为同轨同种子遮物体减遮背景。正差轨数先按轨平均七个种子再计数。

|域|苹果 / 梨 / 香蕉 / 葡萄|遮物体|遮背景|移动量差 [95% 区间]|正差轨数|
|---|---:|---:|---:|---:|---:|
|仿真|18 / 6 / 7 / 0|3.573|2.768|+0.804 [-0.549, +2.272]|13/31|
|真机示范|11 / 11 / 3 / 6|1.333|0.381|+0.952 [+0.295, +1.848]|25/31|

真实示范中的遮物体干预比遮背景多移动 0.952 mm，平均差区间位于零上方。相对示范的误差差只有 +0.010 mm，区间包含零。两种干预的响应幅度可以区分，准确度差异尚不确定。仿真中的移动量差区间也包含零。两域标注类别构成不同，不能把域间差单独归因于相机或物体语义。

### 2. 概率校准改变了哪些选择

固定 0.6 阈值，列出从排序头到校准头跨过阈值的决定。末列为全体样本校准后减校准前的末点误差，含所有未改变决定的起点。每种子单独核对概率次序。正斜率校准保持排序，改动的是数值和是否越过阈值。

|任务|域|决策数|排序接受|新增接受|转为拒绝|校准接受|目标误差差，mm|
|---|---:|---:|---:|---:|---:|---:|---:|
|积木|仿真|693|315|80|0|395|-0.060|
|积木|真机示范|504|99|33|0|132|-0.068|
|水果|仿真|700|267|42|0|309|-0.072|
|水果|真机示范|903|476|66|0|542|0.042|
|按钮|仿真|924|157|0|56|101|0.156|
|按钮|真机示范|749|205|0|45|160|0.032|

真实水果示范新增 66 次接受，平均目标误差增加 0.042 mm，95% 区间为 [−0.071, +0.173] mm。Brier 分数上升 0.0053，95% 区间为 [+0.0017, +0.0096]。这说明仿真上拟合的概率在这组真实示范中更不准确。单调校准不能修复接近随机的收益排序。

### 3. 增益是否会随反馈改变

各任务按 0.25、0.50、0.75 s 顺序列出自适应门增益，其取值 0 至 1 表示从线性引导到完整运动学残差的缩放比例。绝对变化先在同种子、同轨、同相位、同反馈时刻计算连续波与无扰增益之差的绝对值，再取平均。有向变化用连续波减无扰，按三个更新时刻和相位等权平均，再配对重抽。两种量均无单位。

|任务|无扰三次增益|连续波三次增益|平均绝对变化|有向变化 [95% 区间]|
|---|---:|---:|---:|---:|
|积木|0.629 / 0.648 / 0.671|0.610 / 0.642 / 0.667|0.053|-0.010 [-0.039, +0.015]|
|水果|0.676 / 0.709 / 0.726|0.673 / 0.713 / 0.731|0.050|+0.002 [-0.009, +0.013]|
|按钮|0.671 / 0.718 / 0.721|0.637 / 0.706 / 0.722|0.039|-0.015 [-0.027, -0.004]|

积木和水果的增益随样本变化，扰动后平均有向变化的区间均包含零。按钮的平均增益下降 0.015。三个任务的平均增益都远离零，受扰时仍保留大部分运动学修正。当前没有等均值的固定增益对照，尚不能把相对完整运动学头的改善归因于按状态调整增益。

以下仅计连续波下，合并修正后任一臂位移大于 49.999 mm 的更新比例。每控制器的分母为起点数 × 7 个种子 × 3 个相位 × 3 次更新。控制器均保留同一 50 mm 上限。

|任务|每控制器更新次数|线性引导|运动学增强头|自适应|
|---|---:|---:|---:|---:|
|积木|1134|3.17%|0.71%|0.44%|
|水果|1953|0.31%|2.61%|1.33%|
|按钮|1638|3.24%|8.24%|3.24%|

自适应门在三个任务上触及限幅的比例都低于完整运动学头。按钮上与线性引导触及限幅的比例相同，恢复残差仍多 5.777 mm。仅用限幅次数无法解释差距。下一轮宜预注册仿真训练集固定增益与反馈增益对照，记录限幅前后沿扰动方向的分量。

<details>
<summary>补充诊断的只读复算代码</summary>

在独立服务器项目根目录、全部回放验收后，以单线程低优先级 Python 运行。脚本核对分片摘要，仅使用已生成的目标与轨迹，不更新权重或执行控制。

```python
"""Post-protocol diagnostics: paired local sensitivity and changes in deployed gains."""
import hashlib
import json
from pathlib import Path
import numpy as np

w = Path(".sim-work/runs/sim18_semantic_01").resolve()
ledger = json.loads((w/"state.json").read_bytes())["completed"]
cfg = json.loads(Path("experiments/v1.8/configs/v18.json").read_bytes())


def read(stage,name):
    p = w/name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==ledger[stage]["outputs"][str(p)]
    return np.load(p,allow_pickle=False)


def interval(x):
    s,t = np.random.SeedSequence(261285).spawn(2)
    i = np.random.default_rng(s).integers(7,size=(4000,7))
    j = np.random.default_rng(t).integers(x.shape[1],size=(4000,x.shape[1]))
    z = x[i[:,:,None],j[:,None,:]].mean((1,2))
    a,b = np.percentile(z,[2.5,97.5])
    return f"{x.mean():+.3f} [{a:+.3f}, {b:+.3f}]"


def fruit():
    with read("attribution","fruit.npz") as raw:
        for d in ("sim","real"):
            pts = np.array([p for p in cfg["annotation"][d] if p is not None],object)
            x = raw[d+"_pred"]
            assert len(pts)==31 and x.shape==(7,4,31,6)
            dist = np.linalg.norm((x[:,1:]-x[:,:1]).reshape(7,3,31,2,3),axis=-1).max(-1)*1000
            ref = json.loads((w/"priority.json").read_bytes())[d]["edits"]
            np.testing.assert_allclose(dist.mean((0,2)),[ref[k]["move"] for k in
                                       ("object","background","swap")],rtol=0,atol=1e-10)
            delta = dist[:,0]-dist[:,1]
            yield dict(domain=d,classes=[int(sum(pts[:,0]==c)) for c in
                       ("apple","pear","banana","grape")],difference=interval(delta),
                       positive=int((delta.mean(0)>0).sum()),avg=dist.mean((0,2)).tolist())


def effects(task):
    samples,decisions,clamps = [],{"real":[],"sim":[]},[]
    for s in cfg["seeds"]:
        k = f"{task}_{s}"
        with read("loop_"+k,"loop_"+k+".npz") as a:
            samples.append(a["gain"][:,2].reshape(-1,3,2,3))
            clamps.append(a["caps"][:,[0,1,2],1::2].mean((0,2))/3)
        with read("train_"+k,"goals_"+k+".npz") as a:
            for d in decisions:
                p,q = a[d+"_raw"],a[d+"_cal"]
                assert np.array_equal(p.argsort(),q.argsort())
                entered = (p<.6)&(q>=.6)
                exited = (p>=.6)&(q<.6)
                decisions[d].append([len(p),entered.sum(),exited.sum()])
    g = np.array(samples)
    assert g.shape == (7,cfg["closed"][task],3,2,3)
    change = g[:,:,:,1]-g[:,:,:,0]
    return dict(decisions={d:np.sum(v,0).tolist() for d,v in decisions.items()},
                clean=g[:,:,:,0].mean((0,1,2)).tolist(),
                wave=g[:,:,:,1].mean((0,1,2)).tolist(),
                absolute=float(np.mean(abs(change))),contrast=interval(change.mean((2,3))),
                clamps=np.mean(clamps,0).tolist())


print(json.dumps({"fruit":list(fruit()),"effects":{t:effects(t) for t in cfg["tasks"]
      if all(f"loop_{t}_{s}" in ledger for s in cfg["seeds"])}},allow_nan=False))
```

</details>
