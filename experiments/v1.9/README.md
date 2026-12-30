# Sim V1.9　视觉决策价值与残差控制增益归因

[六节报告](../../reports/v1.9/V19.md) · [逐种子、逐周期与相位明细](../../reports/v1.9/V19_tables.md) · [协议](PROTOCOL.md) · [前瞻计划](workflow.json) · [配置](configs/v19.json) · [V1.8](../v1.8/README.md)

## 如何读本轮结果

视觉头只负责在原 D 和四分之一步的视觉修正之间选择。收益单位为 mm，表示相对 D 减少的末点误差。即使排序正确，少数高代价误判也可能抵消多数小收益。报告同时列出接受数、实际净收益、收益预测误差及事后最优差距。所有比较都包含未修正样本。

控制器使用原 D，固定增益和自适应门共享同一个运动学残差头。比较固定增益与完整运动学头可以估计统一缩放的作用。比较固定增益和自适应门可检验是否值得保留在线调节。固定值取仿真训练输入的均值，两者在内部复核轨迹上的平均增益未必一致，不能把全部差异归因于反馈。无接触回放只覆盖一秒，不代表整局成功率。

## 执行和接续

在具备授权数据、历史缓存、回执、软件和检查器的独立项目根目录运行。公开仓库省略原始视频、轨迹、模型、缓存、私有连接和执行回执。原 45 条验证与 45 条盲测继续封存。不能仅凭公开仓库重建受限数据。历版模型按原范围沿用，内部复核样本曾用于前轮分析，未验证独立根布局泛化。

```bash
bash run.sh sim v1.9 --status
bash run.sh sim v1.9
```

准备新环境时，先恢复原始授权数据、历史依赖与 V1.8 的只读复验目录。首次缺少本版逐帧缓存时，在已配置的独立 CPU 环境执行下列命令。已存在的分片按摘要复用，每个视频单独存档，历史帧按显示时间戳核对。正式运行的版本指纹固定后，缺失输入应从原件或可信副本恢复，不改变协议。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for tag in real_check new_check new_fit; do
  for task in fruit blocks buttons; do
    nice -n 15 ionice -c 3 python -B -c 'import sys, runpy; sys.path.insert(0,"experiments/v1.9"); import flow; runpy.run_module("tracks19",run_name="__main__")' "$task" "$tag"
  done
done
```

|阶段|实现|证据与检查|
|---|---|---|
|运行与数据|[入口](flow.py)、[范围](src/base19.py)、[预检](src/study19.py)|V1.8 复验回执、训练分区、输入指纹、19,071 个窗口、模型和七种子|
|图像与跟踪|[逐帧定位](src/tracks19.py)|当前及前两帧的时钟和视频指纹，逐帧框及关联，两域各 31 个水果点对诊断|
|收益决策|[拟合与审计](src/train19.py)|六个输入或监督方案，训练和部署特征、参数、标签、批次、终点权重重放|
|闭环|[控制](src/control19.py)|44 个起点，四方法、三周期、三相位、无扰及连续扰动。原 D 逐项核对，15 拍同源分支逐字段复用|
|复算|[双遍评分](src/stats19.py)、[独立实现](src/independent19.py)|从原始分片核对逐项误差、收益、时钟、轨迹、147 组配对差及判定|
|交付|[报告](src/report19.py)、[测试](tests/)|从数据重新生成正文和附表，校验页面、图中坐标、表格单元格及私有发布回执|

在 `.sim-work/runs/sim19_value_01_verify/` 查看 `plan.json`、`state.json`、`events.jsonl` 和 `handoff.md`。评分依据为 `source.json`、`input.jsonl`、`cohort.json`、`training.json`、`shards.json` 与原始逐拍分片。结论和验收见 `science.json`、`decision.json`、`acceptance.json` 及 `.sim-work/receipts/v1.9.json`。同一入口接续时保留已扣费分支。历史结果与可能的失败记录不得清除。

## 工程复核

首次隔离试运行发现周期变量覆盖了配对结果字典，分周期报告校验因此中止。修复后，故障测试又发现只核表格无法检测正文中的种子数字变化。专项测试将表格数据损坏与正文改动分开注入，验证两条检查路径。两次问题都发生在正式冻结前，未更新模型或执行新轨迹。对齐时钟、输入掩码、干预、缺失候选、缓存变更、固定增益、脉冲和区间也有相应反例。

正式前瞻实验 `sim19_value_01` 在完成 45 个阶段后，训练审计因缺少项目根目录变量 ROOT 的导入而失败。原流程按两次相同错误的限制中止，保留 BLOCKED 状态、事件及全部 43 次计费记录。原始 16 个文件固定在私有 `.sim-work/staging/frozen_value19.tar.gz`，阶段定义见 [prospective](flow.py)。已补齐导入及[入口测试](tests/test_audit19.py)。

日常入口改为单独的零预算复验 `sim19_value_01_verify`。[恢复程序](src/repair19.py) 固定原计划、原状态、事件和代码包，核对 628 个外部输入、202 个输出、每一阶段的依赖、计费与权重。重新生成相同的输入清单和验收规范，仅对复验目录及运行标识作区分。训练步数、原假设、判定规则、种子与统计实现均保持不变。两份记录由 `provenance.json` 关联。接续时须保留原实验和复验两份记录。

## 补充诊断

以下分析在实验协议冻结后单独登记。只读全部已验收的分片，不参与训练、阈值选择和主检验。区间与主报告同样按整轨和种子配对重抽 4,000 次。未校正多重比较。

### 1. 哪些决策因加入运动而改变

完整幅度头和加定位头使用同样的历史视觉信号，前者额外使用显式候选运动。两者分别训练。新增表示从拒绝变为接受，撤回表示从接受变为拒绝。两列贡献均按全部决策数平均，单位 mm，正值表示减少目标误差。末列为两项贡献之和，使用未舍入值。

|任务|域|决策数|新增|撤回|新增贡献|撤回贡献|净变化 [95% 区间]|
|---|---:|---:|---:|---:|---:|---:|---:|
|积木|真机示范|504|55|36|+0.117|-0.021|+0.096 [-0.111, +0.347]|
|积木|仿真示范|693|41|67|+0.044|-0.074|-0.030 [-0.158, +0.098]|
|水果|真机示范|903|67|67|-0.075|-0.026|-0.101 [-0.295, +0.089]|
|水果|仿真示范|700|55|84|+0.029|-0.195|-0.166 [-0.410, +0.050]|
|按钮|真机示范|749|38|54|-0.006|-0.070|-0.076 [-0.234, +0.088]|
|按钮|仿真示范|924|62|102|+0.075|-0.043|+0.032 [-0.181, +0.231]|

真实水果示范上的总接受数不变，仍有 134 次判断发生变化。67 次新增决策和 67 次撤回都拉低了平均收益。净变化区间跨零，尚无可靠的增益或退化证据。只观察接受率会漏掉这类变化。

### 2. 收益预测与定位、运动的交互

完整幅度头与仅判正负头使用相同特征。第五列为完整幅度头相对原 D 减少的误差。第六列统计两个头决策不同的次数。末列以目标误差计算完整头减加定位、减加运动、再加回原信号的差值。负值表示两组特征联合使用时的误差下降超过单独下降之和。除计数外单位均为 mm，平均绝对误差记为 MAE。

|任务|域|幅度 MAE|零预测 MAE|净收益|与正负头不同|交互差 [95% 区间]|
|---|---:|---:|---:|---:|---:|---:|
|积木|真机示范|4.281|3.122|+0.209|121/504|+0.038 [-0.249, +0.311]|
|积木|仿真示范|2.764|2.881|+1.097|125/693|+0.022 [-0.138, +0.180]|
|水果|真机示范|5.912|3.531|-0.200|171/903|+0.153 [-0.128, +0.446]|
|水果|仿真示范|3.919|3.853|+1.101|166/700|+0.025 [-0.176, +0.228]|
|按钮|真机示范|5.186|3.628|+0.158|170/749|+0.048 [-0.196, +0.297]|
|按钮|仿真示范|3.682|3.513|+0.948|183/924|-0.030 [-0.236, +0.186]|

在三个任务的真实示范上，完整幅度头的预测 MAE 均高于零预测。三任务两域的交互差区间均跨零，定位与运动的组合尚未体现可靠的协同收益。试验使用平方损失训练，MAE 是独立的诊断口径。水果有 171 次决策与正负头不同，但两者目标误差差的区间覆盖零。

### 3. 对运动学残差的缩放与在线调节

把相对运动学增强头 K 的改善按同一批轨迹分成两段。第一段从 K 到训练均值固定增益 F，第二段从 F 到自适应门 A。正值表示恢复残差降低。两段点估计相加等于总改善，区间不可直接相加。均以 mm 计，方括号为配对 95% 区间。

|任务|固定缩放 K−F|在线调节 F−A|总改善 K−A|
|---|---:|---:|---:|
|积木|+4.162 [+2.816, +5.687]|-0.044 [-0.429, +0.392]|+4.118 [+2.785, +5.739]|
|水果|+4.204 [+3.318, +5.475]|-0.770 [-1.552, -0.237]|+3.434 [+2.824, +4.380]|
|按钮|+4.874 [+3.794, +6.013]|-0.014 [-0.526, +0.557]|+4.861 [+3.659, +6.216]|

下列为连续波分支的增益，按起点、三相位、三周期和种子等权平均。末列为自适应三次更新均值减固定值。增益无量纲。

|任务|固定值|0.25 s|0.50 s|0.75 s|平均增益差|
|---|---:|---:|---:|---:|---:|
|积木|0.676|0.630|0.656|0.677|-0.022|
|水果|0.653|0.677|0.709|0.725|+0.050|
|按钮|0.686|0.636|0.699|0.723|≈0.000|

三任务的固定缩放都降低了恢复残差，额外采用在线调节没有进一步稳定降低残差。水果的三个时刻平均增益均高于固定值，末段指令偏移比固定增益多 0.835 mm，95% 区间为 [+0.255, +1.767] mm。训练均值到闭环均值的偏移值得优先核查，还不能确定哪个反馈时刻造成了差异。按钮的平均增益差绝对值不足 0.001。

### 4. 每个起点的最不利周期

对每种子和每轨，按周期先平均三个相位的恢复残差，再取三周期中的最大值和极差。表中前四列数值是各自最大值的均值，末两列按自适应减固定比较最大值与极差。单位 mm，负差表示自适应更低。相同起点的各控制器可能在不同周期取到最大值。仅限预设的三个周期，不能外推至任意频率。

|任务|线性|运动学|自适应|固定|最不利周期差 [95% 区间]|极差之差 [95% 区间]|
|---|---:|---:|---:|---:|---:|---:|
|积木|6.737|15.870|11.516|11.483|+0.033 [-0.432, +0.470]|-0.039 [-0.204, +0.097]|
|水果|6.618|16.327|12.768|11.955|+0.813 [+0.265, +1.628]|+0.103 [+0.034, +0.193]|
|按钮|6.835|17.553|12.345|12.333|+0.012 [-0.579, +0.549]|-0.028 [-0.138, +0.111]|

水果在最不利周期的恢复残差多 0.813 mm，周期极差多 0.103 mm。积木和按钮的两个差值均无法排除零。下一轮可用训练区各时刻的均值作为固定时间表对照，再检验在线反馈是否在相同预算下带来增量贡献。

<details>
<summary>补充诊断复算代码</summary>

在 A10 独立项目根目录，以低优先级、单线程、未禁用断言的 Python 运行。依赖正式验收后的只读分片。

```python
"""Post-freeze V1.9 diagnostics. No new fit, trajectory generation or subset tuning."""
import hashlib
import json
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError("assertions required")
o = Path(".sim-work/runs/sim19_value_01").resolve()
w = o.parent/(o.name+"_verify")
origin = json.loads((o/"state.json").read_bytes())
assert origin["status"]=="BLOCKED" and origin["stage"]=="verify" and origin["spent"]==117520
proof = json.loads((w/"provenance.json").read_bytes())
assert proof["charged"]==origin["charged"] and len(proof["charged"])==43
state = json.loads((w/"state.json").read_bytes())
assert state["run_id"]==w.name and state["status"]=="PASS" and state["spent"]==0 and not state["charged"]
ledger = state["completed"]


def verified(stage, name):
    p = w/name
    assert p.resolve()==p and hashlib.sha256(p.read_bytes()).hexdigest()==ledger[stage]["outputs"][str(p)]
    if stage=="pilot":
        assert proof["outputs"][str(o/name)]==ledger[stage]["outputs"][str(p)]
    return p


def interval(x):
    assert x.ndim==2 and len(x)==7 and np.isfinite(x).all()
    s,t = np.random.SeedSequence(261285).spawn(2)
    i = np.random.default_rng(s).integers(7,size=(4000,7))
    j = np.random.default_rng(t).integers(x.shape[1],size=(4000,x.shape[1]))
    z = x[i[:,:,None],j[:,None,:]].mean((1,2))
    return [float(x.mean()),*np.percentile(z,[2.5,97.5]).tolist()]


def dist(x):
    return 1000*np.sqrt(np.sum(x*x,axis=-1)).max(-1)


def task_result(task,n,nr,ns):
    y = {"real":[],"sim":[]}
    choices = {"real":[],"sim":[]}
    recovery,drive = [],[]
    for seed in range(261270,261277):
        stem = f"{task}_{seed}"
        lines = verified("verify",f"rows_{stem}.jsonl").read_text().splitlines()
        scores = np.array([json.loads(s)["score"] for s in lines])
        assert len(scores)==(nr+ns)*10+n*72
        with np.load(verified("pilot",f"goals_{stem}.npz"),allow_pickle=False) as g:
            for dom,index,size in (("real",0,nr),("sim",nr,ns)):
                sc = scores[index*10:(index+size)*10].reshape(size,10)
                y[dom].append(sc)
                decision = np.column_stack([g[dom+"_"+k+"_value"]>0
                                            for k in ("signal","static","motion","full","sign")])
                np.testing.assert_allclose(sc[:,5:],np.where(decision,sc[:,2:3],sc[:,0:1]),rtol=0,atol=1e-8)
                choices[dom].append(decision)
        with np.load(verified("pilot",f"loop_{stem}.npz"),allow_pickle=False) as z:
            pos = z["pos"]
            diff = pos[:,:,1::2,20:] - pos[:,:,::2,20:]
            recovery.append(dist(diff).mean(-1).reshape(n,4,3,3).mean(-1))
            drive.append(z["gain"][:,:,1::2].mean(2))
    result = {}
    for dom in ("real","sim"):
        g = np.array(y[dom])
        d = np.array(choices[dom])
        old,new = d[...,1],d[...,3]
        a,b = (~old & new),(old & ~new)
        gain = g[...,0]-g[...,2]
        effect = gain*(a.astype(float)-b.astype(float))
        np.testing.assert_allclose(effect,g[...,6]-g[...,8],rtol=0,atol=1e-8)
        result[dom] = dict(count=int(a.size), enter=int(a.sum()), exit=int(b.sum()),
            enter_gain=float((gain*a).mean()),exit_gain=float((-gain*b).mean()),
            total=interval(effect),interaction=interval(g[...,8]-g[...,6]-g[...,7]+g[...,5]),
            changed=int((d[...,3]!=d[...,4]).sum()))
    r = np.array(recovery)
    assert r.shape==(7,n,4,3)
    linear,kine,adaptive,fixed = r.mean(-1).transpose(2,0,1)
    high = r.max(-1)
    advantage = high[...,2]-high[...,3]
    gain = np.array(drive)
    return dict(vision=result,worst=high.mean((0,1)).tolist(),tail=interval(advantage),
        average=r.mean((0,1,3)).tolist(),shrink=interval(kine-fixed),feedback=interval(fixed-adaptive),
        difference=interval(kine-adaptive),profile=gain.mean((0,1)).tolist(),
        variation=interval(np.ptp(r[:,:,2],axis=-1)-np.ptp(r[:,:,3],axis=-1)),
        sensitive=int((advantage.mean(0)>0).sum()))


print(json.dumps({t:task_result(t,*dims) for t,dims in
      zip(("blocks","fruit","buttons"),((11,72,99),(18,129,100),(15,107,132)))},allow_nan=False))
```

</details>
