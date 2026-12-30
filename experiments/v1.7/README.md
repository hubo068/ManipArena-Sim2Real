# Sim V1.7　视觉域不变性与运动学增强的独立贡献

[六节主报告](../../reports/v1.7/V17.md) · [配对结果和逐工况明细](../../reports/v1.7/V17_tables.md) · [冻结协议](PROTOCOL.md) · [执行计划](workflow.json) · [参数和数据指纹](configs/v17.json) · [V1.6](../v1.6/README.md)

## 复现和接续

在具备授权数据、运行回执、依赖、技能及 V1.6 已验收记录的独立项目根目录使用统一入口。公开仓库不包含这些私有材料。原 45 条验证和 45 条盲测保持封存。内部复核集在历史版本间复用，不能视作新的外部验证。原 D 沿用历史训练范围，根布局标识不可得。

```bash
bash run.sh sim v1.7 --status
bash run.sh sim v1.7
```

统一入口验证原计划并接续。已经计费的单元以原收据为准，不换种子、不重复扣费。历史模型、缓存、原始数据与仿真环境只读。正式运行目录为 `.sim-work/runs/sim17_matched_01/`。查阅 `state.json`、`events.jsonl` 和 `plan.json` 可定位已验收分片、失败证据与余额。

|环节|实现|复核内容|
|---|---|---|
|版本与窗口|[入口](flow.py)、[版本](src/base17.py)、[阶段](src/study17.py)|V1.6 回执、模型、分片及两域相机来源。逐项复原 19,071 个输入窗口，清单摘要与上版相同|
|像素干预|[预处理](src/pixels17.py)、[冻结头复算](src/attribution17.py)|先水果再积木与按钮。639 个起点共 1,917 帧，保留空掩码。原图三头复算与历史预测逐项一致。计费前保存的两域效应必须与最终统计一致|
|固定预算|[接受头与控制训练](src/train17.py)|保留全部种子、初始化与批次。核对运动学增强头 V1.6 样本、损失及终点指纹。只在仿真拟合组生成接受标签|
|独立 MuJoCo|[控制与匹配消融](src/control17.py)|每起点 4 种控制 × 9 种工况。线性、原配对、运动学增强三组的直接和持续变速沿用 V1.6 分片并逐字段复验。新增恒定滞后和幅度匹配头，目标固定用原 D|
|独立复验|[评分](src/stats17.py)、[报告](src/report17.py)、[测试](tests/)|按种子和整轨配对。检查逐拍因果性、基线、预测、置信区间、表格和图形。名义指令跟随、相对示范误差、受扰指令偏移和位置恢复分开报告|

首次准备六份像素缓存时，用独立环境的 Python 在项目根目录执行以下只读提取命令。仅向本版私有缓存写入特征，正式流程将核对六个摘要。已有缓存可直接使用统一入口。单线程数、低优先级和禁用 GPU 与主流程一致。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 15 ionice -c 3 python -B -c 'import sys,runpy; sys.path.insert(0,"experiments/v1.7"); import flow; runpy.run_module("pixels17",run_name="__main__")'
```

核查 `source.json`、`cohort.json`、`priority.json`、`training.json`、`shards.json`、`science.json`、`acceptance.json`、`decision.json` 和 `.sim-work/receipts/v1.7.json`。三个个人技能由[共享流程](../shared/README.md)调用。发布前在独立目录运行 `python -B -m unittest experiments.test_layout`、`python -B -m unittest discover -s experiments/shared` 和版本专项测试。公开材料不包含逐轨记录、权重、图像或本机回执。

## 补充诊断

以下为协议冻结后的只读分析，保留全部任务、种子和工况。没有增加训练、回放或阈值搜索。区间未校正多重比较，不改变八项主检验的判定。

### 1. 干预后，模型改变了多少预测

在相同运动输入下，计算每种干预的目标与原图目标 V 之间的距离。每次取双臂中较大值，再对轨迹和种子求均值，单位 mm。这个量衡量输出变化幅度。主报告中相对示范的误差差值才衡量这些变化是否有益。

|任务|域|轨迹与种子组合|遮候选区|遮背景|去色|调暗|
|---|---:|---:|---:|---:|---:|---:|
|积木|仿真|693|28.743|22.965|27.669|18.134|
|积木|真机示范|504|20.949|26.272|18.772|18.515|
|水果|仿真|700|38.800|36.590|23.318|27.330|
|水果|真机示范|903|22.061|34.818|18.021|20.556|
|按钮|仿真|924|33.487|32.629|28.737|26.499|
|按钮|真机示范|749|19.636|30.892|20.351|20.763|

水果真实示范中，遮背景使预测平均移动 34.818 mm，但相对示范的平均误差只变化 −0.802 mm。正负影响会相互抵消，平均误差接近原图不能作为域不变的证据。遮候选区使预测在仿真移动 38.800 mm，在真实示范移动 22.061 mm。两域的候选面积也不同，不能把响应差完全归因于水果本身。

### 2. 主动拒绝的收益和代价

每项都以全部决策数为分母，单位 mm。把固定正向相对 D 降低的误差记为收益，增加的误差记为损失。按接受或拒绝拆分，两组差分别等于全体样本的接受损失减接受收益、错过收益减避免损失。负值为改善。所有核对均在舍入前进行。

|任务|域|决策数|接受收益|接受损失|错过收益|避免损失|相对 D|相对固定正向|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|积木|仿真|693|1.514|0.407|0.542|0.417|-1.107|0.125|
|积木|真机示范|504|0.475|0.282|1.314|1.051|-0.192|0.263|
|水果|仿真|700|1.807|0.543|0.822|0.680|-1.264|0.142|
|水果|真机示范|903|0.922|1.234|0.632|0.743|0.313|-0.112|
|按钮|仿真|924|0.669|0.215|1.695|0.934|-0.454|0.761|
|按钮|真机示范|749|1.112|0.819|0.880|0.818|-0.293|0.062|

固定决策阈值 0.6，另检查概率排序。每个任务、域和种子内，枚举有益与无益样本对，计算有益样本预测概率更大的比例，同分计一半，最后等权平均七个种子的 AUC。0.5 表示排序与随机相当。实际有益率以全体固定正向修正为准，不限于接受样本。Brier 越低越好。以下仅作描述，不据此另选阈值。

|任务|域|决策数|预测概率均值|实际有益率|平均 AUC|Brier|
|---|---:|---:|---:|---:|---:|---:|
|积木|仿真|693|0.611|0.633|0.610|0.226|
|积木|真机示范|504|0.496|0.542|0.545|0.258|
|水果|仿真|700|0.590|0.591|0.593|0.236|
|水果|真机示范|903|0.611|0.441|0.512|0.283|
|按钮|仿真|924|0.522|0.584|0.575|0.245|
|按钮|真机示范|749|0.609|0.530|0.542|0.261|

水果门控从仿真到真实示范，平均 AUC 从 0.593 降至 0.512。真实示范中的平均输出为 0.611，实际有益率为 0.441。接受带来的损失比收益多 0.313 mm。对全体样本而言，主动拒绝相对始终正向的误差差为 −0.112 mm，相对原 D 为 +0.313 mm。两项配对区间都包含零。下一轮应先检验排序是否可迁移，再研究概率校准和不同修正代价。

### 3. 逐样本检查增强幅度

从每任务的 1,024 个训练窗口还原三个更新时点和七个种子。以未扰输入为参照，分别算受扰 XYZ 和受扰位置差分的变化量，取两臂三维距离较大者，再平均，单位 mm。逐项核对两种增强生成的十二个笛卡尔分量，并验证匹配对照中其余分量与未扰输入完全一致。

|任务|更新时点数|位置变化|50 ms 差分变化|逐元素不匹配数|
|---|---:|---:|---:|---:|
|积木|21,504|11.566|4.518|0|
|水果|21,504|11.997|4.694|0|
|按钮|21,504|10.926|4.276|0|

### 4. 恒定滞后和持续变速分别带来多少变化

每行固定一个控制器，比较其末十拍位置恢复残差，单位 mm。各响应内对脉冲和连续波等权平均，同轨同种子求差，按原协议重抽 4,000 次。正值表示残差上升。积木、水果、按钮每种响应分别含 32、56、47 个起点，每起点 7 个种子。区间对应同一个控制器的响应变化。主报告的交互项进一步比较了两种控制器的变化量。

|任务|控制|直接|恒定滞后|持续变速|恒定减直接 [95% 区间]|变速减恒定 [95% 区间]|
|---|---:|---:|---:|---:|---:|---:|
|积木|线性引导|10.499|10.238|9.930|-0.261 [-0.405, -0.135]|-0.308 [-0.478, -0.130]|
|积木|原配对头|26.172|26.497|31.776|+0.325 [-0.160, +0.833]|+5.278 [+3.512, +7.221]|
|积木|运动学增强头|19.550|19.422|21.992|-0.129 [-0.471, +0.170]|+2.571 [+1.695, +3.579]|
|积木|幅度匹配头|28.217|28.662|35.065|+0.445 [-0.193, +0.983]|+6.403 [+4.667, +8.082]|
|水果|线性引导|10.963|10.762|10.682|-0.201 [-0.302, -0.107]|-0.079 [-0.223, +0.087]|
|水果|原配对头|30.547|30.782|35.236|+0.235 [-0.399, +0.904]|+4.455 [+3.249, +5.852]|
|水果|运动学增强头|21.811|21.506|23.698|-0.304 [-0.565, -0.074]|+2.191 [+1.551, +2.864]|
|水果|幅度匹配头|31.962|32.061|37.456|+0.099 [-0.480, +0.593]|+5.395 [+3.877, +6.753]|
|按钮|线性引导|9.514|9.280|8.900|-0.235 [-0.420, -0.074]|-0.379 [-0.546, -0.150]|
|按钮|原配对头|29.322|29.324|33.779|+0.001 [-0.554, +0.521]|+4.456 [+2.639, +6.621]|
|按钮|运动学增强头|21.389|21.275|25.451|-0.114 [-0.662, +0.313]|+4.176 [+3.153, +5.149]|
|按钮|幅度匹配头|30.415|30.524|36.205|+0.109 [-0.622, +0.782]|+5.681 [+4.148, +7.325]|

恒定响应增益从 1 降至 0.65 时，运动学增强头在三任务的残差均值变化不超过 0.31 mm。保持相同平均增益并叠加周期变化后，残差分别增加 2.571、2.191、4.176 mm。幅度匹配头受影响更大。运动学增强缓解了附加波动造成的退化，未消除退化。这里只检验一种周期和相位，尚不能推广到其他延迟过程。

<details>
<summary>只读复算代码</summary>

在私有项目根目录以相同的低优先级单线程 CPU 环境运行。检查代码只读已验收的训练分区和内部复核分片，不调用控制执行或优化器。需等待三任务全部完成。

```python
"""V1.7 descriptive checks. Read only, no model selection or simulation."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "experiments/v1.7")
import flow
import control16 as old
import control17 as new
from coords03 import geometry
from base17 import CFG, ROOT, TASKS, SEEDS, PREV, cache_path, digest

w = ROOT/".sim-work/runs/sim17_matched_01"
state = json.loads((w/"state.json").read_bytes())
assert digest(w/"input.jsonl") == CFG["input16"]
inputs = list(map(json.loads,(w/"input.jsonl").read_bytes().splitlines()))
chains = geometry()


def trace(kind, key, path):
    record = state["completed"][kind+"_"+key]["outputs"]
    assert digest(path) == record[str(path)]
    return path


def distance(x):
    return 1000*np.linalg.norm(x.reshape(*x.shape[:-1],2,3), axis=-1).max(-1)


def interval(x):
    s,t = np.random.SeedSequence(261285).spawn(2)
    i = np.random.default_rng(s).integers(7,size=(4000,7))
    j = np.random.default_rng(t).integers(x.shape[1],size=(4000,x.shape[1]))
    z = x[i[:,:,None],j[:,None,:]].mean((1,2))
    a,b = np.percentile(z,[2.5,97.5])
    return f"{x.mean():+.3f} [{a:+.3f}, {b:+.3f}]"


def task_summary(task):
    ix = np.array([v["row"] for v in inputs if v["task"]==task and v["role"]=="controller"])
    assert ix.shape == (1024,)
    rows = (ix[:,None]+[5,10,15]).ravel()
    with np.load(cache_path(task,"new_fit"),allow_pickle=False) as f:
        current,prior = f["x"][rows],f["x"][rows-1]
    amplitudes,control = [],[]
    edits = ("region","background","gray","light")
    output = {}
    for seed in SEEDS:
        key = f"{task}_{seed}"
        meta = json.loads(trace("train",key,w/f"train_{key}.json").read_bytes())
        assert meta["controller_rows"] == hashlib.sha256(ix.tobytes()).hexdigest()
        original = json.loads((PREV/f"train_{key}.json").read_bytes())
        assert original["models"]["kine"]["terminal"] == meta["models"]["kine"]["terminal"]
        shift = old.history(len(ix), seed)
        a = old.augment(current,prior,shift,chains)
        b = new.matched(current,prior,shift,chains)
        np.testing.assert_array_equal(a[:,new.CARTESIAN],b[:,new.CARTESIAN])
        np.testing.assert_array_equal(b[:,new.REST],current[:,new.REST])
        amplitudes.append([distance(a[:,k].astype(float)-current[:,k]) for k in (old.XYZ,old.XYZ+26)])
        with np.load(trace("loop",key,w/f"loop_{key}.npz"),allow_pickle=False) as f:
            p = f["pos"][:,:,:,-10:].reshape(-1,4,3,3,10,6)
            control.append(distance(p[:,:,:,1:]-p[:,:,:,:1]).mean((-1,-2)))
    amp = np.array(amplitudes)
    output["updates"] = int(amp.size/2)
    output["amplitude"] = np.round(amp.mean((0,2)),3).tolist()
    recovery = np.stack(control)
    for j,c in enumerate(CFG["controllers"]):
        x = recovery[:,:,j]
        output[c] = [interval(x[:,:,i]-x[:,:,i-1]) for i in [1,2]]
    for dom,tag in (("sim","new_check"),("real","real_check")):
        with np.load(cache_path(task,tag),allow_pickle=False) as z:
            index = [v["row"] for v in inputs if v["task"]==task and v["fold"]==tag]
            truth = z["x"][np.array(index)+20][:,old.XYZ].astype(float)
        effect,accept,move = [],[],[]
        auc,forecast = [],[]
        for seed in SEEDS:
            key = f"{task}_{seed}"
            with np.load(trace("train",key,w/f"goals_{key}.npz"), allow_pickle=False) as z:
                d,v,q,prob = [z[dom+"_"+k] for k in ("d","visual","quarter","prob")]
                np.testing.assert_array_equal(index,z[dom+"_rows"])
                move.append([distance(z[dom+"_"+k]-v) for k in edits])
                effect.append(distance(q-truth)-distance(d-truth))
                accept.append(prob>=.60)
                label = effect[-1]<0
                diff = prob[label,None]-prob[None,~label]
                assert diff.size
                auc.append((np.sum(diff>0)+.5*np.sum(diff==0))/diff.size)
                forecast.append(prob.mean())
        delta,take = np.stack(effect),np.stack(accept)
        win,loss = np.maximum(0,-delta),np.maximum(0,delta)
        output[dom] = dict(auc=float(np.mean(auc)),forecast=float(np.mean(forecast)),
            actual=float((delta<0).mean()),move=np.round(np.mean(move,(0,2)),3).tolist(),
            gain=float((win*take).mean()),harm=float((loss*take).mean()),
            missed=float((win*~take).mean()),saved=float((loss*~take).mean()))
    return output


for task in TASKS:
    if all("loop_"+task+"_"+str(s) in state["completed"] for s in SEEDS):
        print(task,json.dumps(task_summary(task),allow_nan=False))
```

</details>
