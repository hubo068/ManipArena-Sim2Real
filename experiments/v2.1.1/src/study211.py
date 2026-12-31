"""Zero-update audit integrated with the Sim replay supervisor and publication gates."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

import probe211 as p
from ports211 import require

PLAN = json.loads((p.HERE/"workflow.json").read_bytes())
D = "publish/reports/v2.1.1/V211.md"
GROUPS = ("main","paired")
IDS = dict(main=["main_%02d"%i for i in range(10)],
           paired=[f"{t}_{fold}_{j}" for t in p.prior.TASKS for fold in p.prior.FOLDS for j in range(2)])


def dump(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf8") as f:
        f.write(obj if type(obj)==str else dump(obj))


def preflight(w):
    p.sources()
    high,low,pins = p.prior.kernels()
    receipt = p.ROOT/".sim-work/receipts/v2.1.json"
    require(sha(receipt)=="4e0f8c7601a22fe52454c7f17118c23587bfcee24f9f10d3c31aa3eafe6be542"
            and read(receipt)["valid"]==101780 and read(receipt)["status"]=="PASS"
            and list(high.H)==[5,30,115,270] and p.CFG["training_steps"]==PLAN["budget"]==0,
            "upstream or budget drift")
    write(w/"source.json",dict(settings=p.CFG,pins=pins,split="train00+fit_only",old=sha(receipt)))


def pilot(w):
    subprocess.run([sys.executable,"-B","-m","unittest","discover","-s",str(p.HERE/"tests")],check=True)
    c,s,d = p.readers(p.sources())
    print("preflight examples",next(p.main_cases(p.main_sample(),s,d)),next(p.fit_cases(c)))
    ids = IDS["main"]+IDS["paired"]
    manifest = w/"input.jsonl"
    write(manifest,"".join(dump(dict(id=k,source=sha(w/"source.json"))) for k in ids))
    exp = dict(run_id=PLAN["run_id"], input=str(manifest),input_sha256=sha(manifest),expected_ids=ids,
               results=str(w/"scored.jsonl"),shards=str(w/"shards.json"),min_score=0,max_score=10000)
    doc = dict(file=str(w/D), required=["Sim V2.1.1","摘要","实验目的","整体结论","实验方法","实验结果",
               "问题分析","下一步计划","45 条验证","45 条盲测","梯度","实发","INTACT","20 Hz","30 Hz"],
               forbidden=["TODO","待填写"])
    write(w/"cohort.json",dict(experiment=exp,documents={"study":doc}))


def score(g,r):
    keys = ("transform","feedback","issued","decode") if g=="main" else ("linear","angle","jaw","clock")
    return max(r[k] for k in keys)


def verify(w):
    data = p.audit()
    write(w/"raw.json",data)
    exp = read(w/"cohort.json")["experiment"]
    merged = ""
    shards = {}
    for g in GROUPS:
        f = w/(g+".jsonl")
        rows = "".join(dump(dict(id=k,score=score(g,record),run_id=PLAN["run_id"],status="ok",
                                  input_sha256=exp["input_sha256"]))
                       for k,record in zip(IDS[g],data[g],strict=True))
        write(f,rows)
        shards[f.name] = sha(f)
        merged += rows
    write(w/"shards.json",dict(shards=shards))
    write(w/"scored.jsonl",merged)


def summarize(data):
    stat = dict(reversible={g:max(score(g,r) for r in data[g]) for g in GROUPS},
                causal={g:max(r["future"] for r in data[g]) for g in GROUPS},
                conditioned={k:min(min(r[k+"s"]) for r in data["main"]) for k in ("gradient","effect")})
    decisions = {k:all(v<rule["threshold"] if rule["direction"]=="lt" else v>rule["threshold"]
                       for v in stat[k].values()) for k,rule in PLAN["rules"].items()}
    return stat,decisions


def science(w):
    raw = read(w/"raw.json")
    require(raw==p.audit(),"raw replay")
    exp = read(w/"cohort.json")["experiment"]
    order = [json.loads(k)["id"] for k in (w/"input.jsonl").read_bytes().splitlines()]
    require(len(set(order))==len(order)==22 and order==exp["expected_ids"]==IDS["main"]+IDS["paired"],
            "cohort integrity")
    ledger = b""
    for g in GROUPS:
        path = w/(g+".jsonl")
        require(sha(path)==read(w/"shards.json")["shards"][path.name],"shard")
        ledger += path.read_bytes()
        rows = map(json.loads,path.read_bytes().splitlines())
        for key,r,actual in zip(IDS[g],raw[g],rows,strict=True):
            require(actual["id"]==key and actual["input_sha256"]==sha(w/"input.jsonl"),"association")
            if g=="main":
                require(len(r["effects"])==len(r["gradients"])==4,"horizons")
                nums = [r[x] for x in ("issued","feedback","decode","transform")]
            else:
                require(r["joint_lag"]==int("new_fit" in key) and 0<=r["velocity"]<=r["visible"]<=12,
                        "time or missing masks")
                nums = [r[x] for x in ("clock","angle","linear","jaw")]
            require(np.isfinite(nums).all() and min(nums)>=0 and max(nums)==actual["score"],"score")
    require(ledger==(w/"scored.jsonl").read_bytes(),"duplicate ledger")
    # Orthogonal identity from the raw cache, independent of the TCP adapter.
    z = p.main_sample()
    last = z["prev"][:,1].astype(float)*([.15,.26,.16,1,1,1,1]*2)
    err = abs(z["y"][:,0]-last).max((1,2))
    np.testing.assert_array_equal(err,[r["issued"] for r in raw["main"]])
    stats,answers = summarize(raw)
    write(w/"science.json",dict(level="offline",metrics=PLAN["metrics"],decisions=answers,statistics=stats,
                                 raw=sha(w/"raw.json"),score_sha256=sha(w/"scored.jsonl")))
    print("replayed",len(order),stats,answers)


def render(data,doc):
    main,paired = data["main"],data["paired"]
    hi = lambda rows,k: max(x[k] for x in rows)
    tests = "、".join(k+" "+("满足" if v else "未满足") for k,v in doc["decisions"].items())
    rows = []
    for j,h in enumerate((5,30,115,270)):
        v,g = (np.array([x[k][j] for x in main]) for k in ("effects","gradients"))
        rows.append(f"|{h}|{h/30:.4f}|{min(v):.8g}|{max(v):.8g}|{min(g):.8g}|")
    table = "\n".join(rows)
    return f"""# Sim V2.1.1　H-JEPA、INTACT 与 Sim-to-Real 接口复验

## 摘要

**实测范围**　10 个主项目仿真训练布局，12 个 Sim 拟合窗口。{tests}。本轮只验证离线接口。未加载训练权重，未更新参数，未执行任何控制。直接共用权重仍缺少输入语义、输出单位和训练统计一致性的证据。

## 一、实验目的

检查两个项目之间观测、物体关系、子目标、动作及物理时间接口。重点核对同一片段从实测与实发历史到候选、规划、首包动作的路径。保留 [V2.1 纯真机学习曲线](../v2.1/V21.md)。

## 二、整体结论

**实测**　往返判据 reversible，因果判据 causal，子目标响应判据 conditioned 的结果分别为 {tests}。主项目实发回读最大绝对偏差为 {hi(main,'issued'):.9g}。替换未来观测和监督后，主项目首包最大绝对变化为 {hi(main,'future'):.9g}。Sim 独立检查当前特征。

**接口判断**　可在明确类型和单位后共用时间索引与包编解码。两个项目的 215 维上下文、96 维视觉和 70 维动作有不同物理含义。Sim 仅有前视候选，不能把预测位移回填为实发记录。主项目旧权重不能直接用于三任务比较。[版本化字段、差异、权重清单与最小样例](../../experiments/v2.1.1/README.md)

## 三、实验方法

按[预设方案](../../experiments/v2.1.1/PROTOCOL.md)读取主项目仿真训练缓存首批全部 10 个布局，不按成败筛选。交叉检查第一包标签和第二次决策前的实发反馈，独立核对主项目坐标函数。只给首决策提供当前和历史量。实际三路视觉特征按原函数压缩，基于末次实发生成保持和匀速两项待选。规划器读取真实格式的上下文，未用拟合均值方差。为单测将 96 维视觉复制拼成 192 维状态输入，沿用 V2.1 预测和目标投影，历史按固定绝对通道尺度编码。单独用已知统计与参考往返验证绝对和残差解码。

子目标干预从同一预测开始，每次只在对应时距给两个候选的第一个子目标通道加 0.1，保持其他预测及候选评分固定。通过原版 INTACT 计算归一化首包。干预量无物理单位。用首包与实发标签的 Smooth L1 损失求梯度，另验子目标输出层权重梯度非零。独立检查用已知尺度反解右指尖位置与闭合度，未将其当作已标定目标。

Sim 使用积木、水果、按钮两个域各两条既有拟合轨迹。逐段核对历史、夹爪、缺失掩码、关节滞后和计划插值。原 45 条验证与 45 条盲测始终封存。20 Hz 历史和 30 Hz 决策按整数 60 Hz 时间轴对齐。未来实测只在隔离的监督插值核对中使用。

## 四、实验结果

各行均为同一批 10 个布局，数值为归一化动作通道最大绝对变化及子目标梯度范数。两候选取较大梯度范数，再跨布局取最小。全部四时距与全部布局均计入。

|主项目拍数|秒|首包变化最小|首包变化最大|梯度范数最小|
|---|---|---|---|---|
{table}

下表每项先取片段内最大绝对偏差，再对该组所有片段取最大值。各分量在原单位检查，混合单位仅作数值一致性验收。

|核查项|样本数|最大绝对偏差|
|---|---|---|
|仿真世界腕部与指尖往返，位置 m、旋转 rad、夹爪记录尺度|10|{hi(main,'transform'):.9g}|
|实测与实发历史，缩放后|10|{hi(main,'feedback'):.9g}|
|绝对、残差及重置解码|10|{hi(main,'decode'):.9g}|
|夹爪正反算及两域闭合定义|12|{hi(paired,'jaw'):.9g}|
|监督重采样位置 m 与夹爪|12|{hi(paired,'linear'):.9g}|
|监督重采样旋转 rad|12|{hi(paired,'angle'):.9g}|
|历史索引与未来替换后的当前特征|12|{max(hi(paired,'clock'),hi(paired,'future')):.9g}|

12 个正面图像窗口共 144 个候选槽，当前有效 {sum(r['visible'] for r in paired)} 个，速度有效 {sum(r['velocity'] for r in paired)} 个。未给任何候选假定 3D 关系或概率置信度。仿真 6 个窗口的关节均滞后一行，真机 6 个均当行。对齐时同源历史索引相对当前为 −3、−2、−2、−1、0。重复索引不代表新观测。

## 五、问题分析

**推断**　动作变化和梯度只能说明存在计算依赖。正确的抓取方向、关系语义和任务成功仍需监督和闭环评价。这里的世界坐标往返来自主项目仿真。Sim 数据的相对参考点和真实指尖外参尚未贯通。两域套用同一夹爪值也不能保证开度相同。

**工程复验**　预检查发现子目标输出头为顺序容器，直接读取容器权重失败。将检查定位到末层线性权重后重放原样例，保留原梯度判据。另在预检中发现旧版缓存助手不接受 real_fit，按 V2.1 的路径单独登记已获准真机拟合缓存，未改动旧函数或划分。全量复验从相同来源重建，另按通道尺度独立核对实发反馈。账本摘要为 `{doc['score_sha256']}`。

## 六、下一步计划

**待验证假设**　同一训练分区补齐三视角、目标身份和实发链后，物体关系监督及目标条件能改善跨任务动作。先固定时间和标定，比较全真机、仿真预训练后微调，分别替换高层、目标转换和低层，再比较直接提案、线性引导与残差纠偏。未运行独立物理闭环、官方整局或实体机器人。
"""


def report(w):
    doc = read(w/"science.json")
    raw = read(w/"raw.json")
    require(doc["raw"]==sha(w/"raw.json") and summarize(raw)==(doc["statistics"],doc["decisions"]),
            "summary mismatch")
    write(w/D,render(raw,doc))
    text = (w/D).read_text(encoding="utf8")
    require(text==render(read(w/"raw.json"),read(w/"science.json")),"report drift")
    table = [row.split("|") for row in text.splitlines() if row.startswith("|")]
    require(len(table)==15 and all(len(x)==7 for x in table[:6]) and all(len(x)==5 for x in table[6:]),
            "tables")
    for j,cols in enumerate(table[2:6]):
        observed = np.array(cols[3:6],float)
        a = [r["effects"][j] for r in raw["main"]]
        b = [r["gradients"][j] for r in raw["main"]]
        np.testing.assert_allclose(observed,[min(a),max(a),min(b)],rtol=1e-7,atol=0)
    write(w/"checks.json",read(w/"cohort.json"))
    print("two tables, four interventions, 22 samples",sha(w/D))


if __name__=="__main__":
    steps = {fn.__name__:fn for fn in (preflight,pilot,verify,science,report)}
    steps[sys.argv[1]](Path(sys.argv[2]).resolve())
