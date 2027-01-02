# Sim V2.5　动态手物关系与多时距梯度协调

[主报告](../../reports/v2.5/V25.md) · [梯度、分层与配对差](../../reports/v2.5/V25_tables.md) · [冻结协议](PROTOCOL.md) · [参数](configs/v25.json)

## 研究判断

**保留三个固定视角对照，暂不将组合方案设为统一默认。** 十项预先指定的跨任务判据均未获得支持。下列差值取 E 组前者减后者，单位 mm，方括号为种子与整轨配对的 95% 区间。负差有利。种子少、未校正多重比较，各任务局部结果用于判断下一步研究方向。

- **水果**　动态减固定三视角的一秒目标差为 −5.270 [−8.834, −1.963]。组合减动态只有 −0.187 [−1.235, 0.891]。组合减固定三视角在三个种子上分别为 −6.155、−3.967、−6.249。远期改善的证据主要来自动态监督。与前视相比，组合的一秒差为 −0.468 [−3.811, 2.614]，五拍差为 +0.628 [0.040, 1.389]。前视仍是必要的短程对照。
- **积木**　组合减固定三视角的五拍差为 +0.970 [0.735, 1.231]，两个种子均退化。动态单独引入时已增加 0.917 mm。仅投影的区间覆盖零。积木一秒运动关系只有 3 条，不能从这个分母推断动态标签的泛化能力。
- **按钮**　仅投影相对三视角的五拍误差下降 0.305 [0.073, 0.592]，其均值为 13.022 mm，仍高于双腕的 12.887 mm。组合减投影的五拍误差增加 1.278 [1.031, 1.539]。按压顺序和成功与否均未测试。

**仿真贡献**　在水果组合方案内部，E 相对 A 的一秒差为 −3.752 [−6.590, −0.759]，E 相对 R 为 −1.840 [−4.881, 1.622]。纯真机前视 A 的一秒误差为 71.532 mm，组合 E 为 71.646 mm。固定步数下同结构的提升仍不足以说明相对强纯真机对照的收益。按钮组合 E 相对 A 的五拍差为 +0.524 [0.200, 0.821]，相对 R 为 −1.174 [−1.536, −0.809]，两种预算口径方向相反。

**关系预测**　水果组合 E 在 57 个有效一秒关系上的运动 Brier 分数为 0.379，优于常判静止的 0.509，但高于固定输出 0.5 概率的 0.250。后者是补充的算术参考。概率乘位移误差达到 30.173 px，零变化基线为 20.687 px。运动子集两者为 38.280 和 38.177 px，低运动子集为 21.776 和 2.572 px。主要差距来自低运动片段。软预测在部分遮挡与清晰片段分别为 32.119 和 26.574 px，各自零变化基线为 23.784 和 14.957 px。两组的原始运动难度也不同，不能把均值差直接归因于遮挡。

## 怎样读这组实验

在同一个固定三视角主干上，分别开关动态辅助监督和目标梯度投影。每个任务、种子和训练组均有四种配对结果。前视、双腕额外保留作视角对照。运动标签、位移、接触和框内信息均不输入动作网络。实发信息继续单列缺测，不能用示范代理推断执行结果。

|比较|可回答的问题|不能由该差单独解释的因素|
|---|---|---|
|动态减三视角|增加运动分类和条件位移这两项监督的合计变化|分类与回归各自的贡献|
|投影减三视角|原损失下加入投影的变化|AdamW 最终更新是否始终保护动作|
|组合减动态|保留动态监督再加投影的变化|其他梯度处理方式能否取得相同结果|
|组合减投影|保留投影再加动态监督的变化|更换相机或引入三维监督的影响|
|E−A|固定总步数下，前半程仿真替代真机的效果|浮点计算量和墙钟时间完全相等|
|E−R|固定真机样本呈现量后增加仿真训练的效果|用额外算力训练其他数据的机会成本|

## 水果标注的补充核查

在本轮两次读图互不查看对方答案的条件下，另按每份原始读点单独计算一次一秒运动判定，检查两者是否在 8 px 阈值两侧。只对正式规则下可用的同一关系集合做描述性检查，未改变训练标签、评分阈值或样本。每段为第八个窗口起的一秒，包含 11 个连续缓存帧。两次读图均由模型完成，可能共享历史上下文与偏差。

|分区|一致支持的对象类别段数|一秒可用关系|其中运动|两份读点判定不一致|逐帧疑似接触|逐帧部分遮挡|
|---|---:|---:|---:|---:|---:|---:|
|真机拟合|9/12|26|14|1/26|56/132|56/132|
|仿真拟合|11/12|26|12|6/26|107/132|108/132|
|真机内部复核|23/24|57|29|4/57|150/264|150/264|

**实测**　两域拟合的一秒可用关系总数相同。仿真对画面左手、右手分别只有 5、10 条，真机为 8、9 条。仿真有更多疑似接触与部分遮挡帧，两次读图对运动的判断也更常出现分歧。0.1 秒真机拟合的 26 个有效关系中没有达到运动标准的正例，仿真拟合有 2/27 个，真机内部复核有 8/65 个。三时距共用读出层，不能据此主张短程运动已学会。

**解释限制**　接触、遮挡和入框按果实状态分层，覆盖片段内全部可用关系。它们没有指明真正施力的手。筐在片段内使用固定矩形，计算相对向量的时间差时筐中心会消掉，该通道监督的是物体图像位移。是否入框单独统计，未监督离筐距离或入筐成功。中间帧分别检查各点的可见比例，不能证明整段同时可见或身份始终正确。帧数与关系数都不能作为独立轨迹数。

补充复核可按下式重建。对每条有效一秒关系，用两次读数分别求物体终点减起点，再减参照终点与起点的差。对两个向量分别求欧氏长度，与 8 px 比较。两项布尔值不同即计一次分歧。正式分类先将两份合格点取平均再求位移。

## 补充分析　逐轨梯度是否更一致

正式训练按批记录内积，验收后只读 E 组 28 份权重，在每份权重所属任务的 12 条真机拟合轨迹上逐轨复算。各轨含 16 窗。表中为三个预测时距各自与动作损失在共享编码器上的负余弦次数，每列每方案总分母 84。最后一列按积木、水果、按钮顺序列出一秒的分任务结果。分母分别为 24、36、24，因轨迹和种子复用，计数并非独立样本。

|方案|0.1 秒|0.5 秒|1 秒|一秒分任务|
|---|---:|---:|---:|---|
|固定三视角|6|11|24|4 / 11 / 9|
|仅投影|9|11|24|8 / 6 / 10|
|仅动态|16|16|37|18 / 10 / 9|
|组合|19|24|41|16 / 11 / 14|

在一秒预测上，仅投影相对固定三视角有 10 对从负变为非负，也有 10 对反向改变。组合相对仅动态有 10 对从负变为非负，14 对反向改变。投影作用于训练批的共享编码器梯度，在训练后的单条轨迹上没有观察到整体冲突减少。这里比较归一化 14 通道损失的梯度，无法据此推出 XYZ 预测误差、实发指令表现或任务成功率。

**下一轮建议**　把动态分类和条件位移拆成单独的训练对照，先验证小位移拒绝、静止样本和类别差异对位移放大的影响。保留零变化和常概率参考，按新场景标注后单独审计。验证逐轨梯度处理前，保留无投影分支。

<details>
<summary>展开只读逐轨梯度复核代码</summary>

在有授权缓存的独立项目根目录执行，使用与统一入口相同的低优先级单线程 CPU 环境。

```python
"""Offline supplement. Requires the passed run and its private input archive."""
import sys, json
sys.path.insert(0, "experiments/v2.5")
import flow
import numpy as np
import torch
from torch.nn import functional as F
from scope25 import ROOT, PLAN, OLD22, VERSIONS
from data22 import sha, read, load, subset
from fit22 import setup, Heads, features
from fit25 import MotionHeads

w = ROOT/".sim-work/runs"/PLAN["run_id"]
receipt = read(ROOT/".sim-work/receipts/v2.5.json")
state = read(w/"state.json")
assert receipt["status"] == state["status"] == "PASS"
assert state["spent"] == 16800 and state["remaining"] == 0
assert receipt["study"] == sha(w/"science.json")
ref = read(w/"science.json")["tasks"]
high,_ = setup()
rows = []
for task,seeds in VERSIONS.items():
    cache = OLD22/f"{task}.npz"
    assert sha(cache) == state["external"][str(cache)]
    y = features(subset(load(cache),"real_fit"))
    for i,s in enumerate(seeds):
        for variant in ("full","motion","coord","joint"):
            base = variant == "full"
            tag = f"{task}_{s}" + ("" if base else "_"+variant)
            path = (OLD22 if base else w)/(tag+"_E.pt")
            hashes = state["external"] if base else state["completed"]["train_"+tag]["outputs"]
            assert hashes[str(path)] == sha(path)
            net = (Heads(high) if base else MotionHeads(high)).eval()
            net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
            params = tuple((net if base else net.base).encoder.parameters())
            pred = net(y["obs"]) if base else net(y["obs"],variant)
            def g(loss):
                parts = torch.autograd.grad(loss,params,retain_graph=True)
                return torch.cat([d.detach().flatten() for d in parts]).double()
            def cosines(ix):
                action = g(F.smooth_l1_loss(pred["packet"][ix],y["packet"][ix]))
                angles = []
                for j in range(3):
                    goal = g(F.smooth_l1_loss(pred["sg"][ix,j],y["sg"][ix,j]))
                    angles.append(float((action@goal)/(goal.norm()*action.norm())))
                assert np.isfinite(angles).all()
                return angles
            overall = cosines(slice(None))
            if not base:
                assert abs(overall[-1]-ref[task]["heads"][variant]["cos"]["E"][i])<1e-8
            per = [cosines(slice(16*j,16*j+16)) for j in range(12)]
            rows.append((task,variant,s,overall,per))
assert len(rows)==28
for t in (*VERSIONS,"all"):
    for v in ("full","motion","coord","joint"):
        a = np.array([p for k,n,s,c,p in rows if n==v and (k==t or t=="all")]).reshape(-1,3)
        print(t,v,len(a),(a<0).sum(0).tolist(),np.round(np.median(a,axis=0),4).tolist())
print("Matched ordering by task, seed and trajectory")
for left,right in (("coord","full"),("joint","motion")):
    a,b = [np.array([p for k,n,s,c,p in rows if n==v]).reshape(-1,3) for v in (left,right)]
    print(left,right,"negative to nonnegative",((a>=0)&(b<0)).sum(0).tolist(),
          "nonnegative to negative",((a<0)&(b>=0)).sum(0).tolist())
```

</details>

## 运行和验收

在已配置授权缓存的独立 A10 项目根目录使用下列入口。首次正式执行前必须有原始标注、固定视频派生帧、历史权重及回执。公开仓库不包含上述材料。

```bash
bash run.sh sim v2.5 --status
bash run.sh sim v2.5
```

|环节|入口与核查|
|---|---|
|版本与预算|[工作流](workflow.json) · [派发脚本](flow.py) · [样本和顺序](src/scope25.py)|
|输入与标注|[预检与复核](src/study25.py) · [逐帧点位、一致性与掩码](src/dense25.py)|
|重新训练|[三时距共享读出、损失、投影与回放](src/fit25.py)|
|独立评分|[两种几何复算、语义和分层](src/score25.py) · [配对区间](src/stats25.py)|
|文档核查|[生成报告与复核图表](src/report25.py) · [专项测试](tests/)|

运行号为 `sim25_motion_01`。只读复核时在 `.sim-work/runs/sim25_motion_01/` 查看 `plan.json`、`state.json`、`probe.json`、`diagnostics.json`、`training.json`、`science.json`、`acceptance.json`、`ops.json`、`handoff.md`。发布前核对 `.sim-work/receipts/v2.5.json`。逐步内积记录按 R、A 后半、E 仿真、E 真机四阶段排列，各 200 行，每行对应 0.1、0.5、1 秒。校验投影恒等式、权重摘要和预测复放，未额外重训以重演优化器。仅从可信源恢复缺失派生件，不能重新计费或改变判据。

发布前修正了预检夹具中的过时分支名与比较计数，并增加直接对前视、双腕的组合差和报告篡改用例。上述修正在训练冻结前完成。
