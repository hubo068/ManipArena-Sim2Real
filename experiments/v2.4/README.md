# Sim V2.4　视角选择与稀疏语义关系

[主报告](../../reports/v2.4/V24.md) · [逐种子配对、门控与梯度](../../reports/v2.4/V24_tables.md) · [协议](PROTOCOL.md) · [配置](configs/v24.json)

## 结论与建议

**保留前视、双腕和三视角的独立对照。** 六项主检验均未达到三任务的跨任务标准。下面列出仿真预训练后真机微调的 E 组结果。每个任务均使用同一批轨迹和种子。位置误差单位 mm，越低越好，按预先给定的视角顺序排列。

|任务及指标|三视角|前视|双腕|门控|门控加语义|
|---|---:|---:|---:|---:|---:|
|积木一秒目标|76.379|79.381|76.292|78.481|78.694|
|积木五拍动作|11.710|12.264|12.037|11.950|11.923|
|水果一秒目标|77.103|72.114|76.606|75.025|75.595|
|水果五拍动作|11.238|10.430|11.329|11.038|11.187|
|按钮一秒目标|81.667|78.384|77.854|80.784|81.552|
|按钮五拍动作|13.328|13.219|12.887|13.137|13.569|

- **积木**　E 组的门控比前视少 0.314 mm 五拍动作误差，但比固定三视角多 0.240 mm，后者配对区间为 [0.039, 0.472]。单用双腕的一秒均值与三视角很近，五拍却退化 0.327 [0.099, 0.555] mm。
- **水果**　E 组门控相对前视的一秒误差增加 2.912 [−0.739, 6.456] mm，五拍增加 0.608 [0.251, 0.967] mm。纯真机 A 的对应增量为 10.801 [6.127, 15.893] 和 0.964 [0.578, 1.357] mm。两域方案均有短程退化，仅靠仿真域差异不足以解释。
- **按钮**　双腕相对三视角的 E 组一秒误差下降 3.813 [1.656, 6.269] mm，五拍下降 0.440 [0.237, 0.696] mm。这里仍有本体及历史输入。预测位置更准无法证明按压次序正确。额外语义监督使门控 E 的动作误差上升 0.432 [0.243, 0.649] mm。

### 如何解释仿真贡献

门控组 E−A 一秒目标差在积木、水果、按钮分别为 −5.922、−7.307、−4.476 mm，三项配对区间均低于零。这是门控架构内的比较。以水果为例，门控 A 误差达 82.333 mm，E 降至 75.025 mm，而纯真机前视 A 已有 71.532 mm。将门控 E 与门控 A 的差宣称为相对最强纯真机基线的收益会夸大结果。水果门控 E−R 的一秒差为 +1.297 [−1.664, 4.016] mm，也不支持追加仿真必然改善远期预测。

### 显式语义关系

三任务门控加语义在 E 组的一秒目标均未稳定超过单独门控。对已标二维关系，运动与低运动样本应分开读。

|任务|关系总数|运动数|运动零变化 / E，px|静止或低运动零变化 / E，px|
|---|---:|---:|---:|---:|
|积木|24|3|34.653 / 43.976|0.640 / 7.287|
|水果|56|20|30.081 / 28.849|1.230 / 13.716|
|按钮|45|20|35.597 / 27.266|0.778 / 11.955|

水果和按钮的运动子集均值优于静止预测，但在低运动片段的误差很大。三任务全部有效关系上的整体均值均落后于零变化基线。稀疏标签限制很强。12 条水果仿真拟合轨中，仅 8 条物体与筐、0 条物体与画面左手、2 条物体与画面右手的关系满足要求。积木内部复核只有 3 个动态关系，不能据此判断可靠的动态泛化。

**下一轮**　优先补齐左右夹爪接触点、遮挡和目标区的动态标注，按任务分别保留上述固定输入对照。把是否运动和运动后位移分开监督，并保留静止基线。先查相机时序、共享表征和梯度处理，再决定是否启动完整网络联训。

## 方法与数据边界

|问题|核查方式|代码|
|---|---|---|
|哪种视角有用|原三视角和前视模型只读重放。双腕、门控、门控加语义分别从相同基础初值重训|[模型和优化](src/fit24.py) · [专项测试](tests/test_fit24.py)|
|物体与参考点如何匹配|独立读图两次。按轨内类别和两端位置确认同一目标，参照为目标区或可见夹爪接触端|[监督构建](src/semantic24.py) · [帧序复核](src/recover24.py)|
|如何区分实发历史|实测与实发分列，缺失、迟到、错误时钟单独处理，无效处必须使用掩码|[历史接口](src/feedback24.py) · [回归](tests/test_channels24.py)|
|收益如何计量|每轨等权，种子和整轨配对。独立索引法复算所有区间|[复算](src/score24.py) · [统计](src/stats24.py) · [反例](tests/test_stats24.py)|

**输入流**　基线从 [V2.2](../v2.2/README.md) 与 [V2.3](../v2.3/README.md) 重放。保留 26 维本体与关节、70 维五拍运动史、216 维三路当前网格及差分、32 维前视候选。仅双腕时同步关闭前视网格和候选输入，但训练损失仍含前视辅助监督。各分区共用物理文件，拟合只索引指定分区，A 不从仿真估计统计或初始化。复核窗口只前向评分。示范历史保留此前已验证的状态表达，另设的实发字段和缺失标记只做接口测试。

**关系表达**　两次标注为隔离上下文的模型读图。每张图包含 12 对画面，先读左侧六行再读右侧六行。每轨仅第八个窗口，取初帧和一秒后前视帧。双臂名称按画面伸入侧定义，未验证机器人基坐标下的解剖侧别。局部类别与双端点不足以证明中间帧身份连续。目标区为色垫或篮筐。按钮关系只评估画面左侧按钮对手的相对运动，未推断指令次序。全部 288 个画面按原缓存顺序逐像素比对。

每一参考点给出水平、垂直两个变化量。两次估读的同一端点距离均不超过 16 px 时取平均。身份不确定的窗口仍计入所有目标和动作指标。读出只对预测隐藏状态施加辅助损失，没有提供物体 ID 查询或将答案送入动作头。静动分界 8 px 小于端点容差，临界片段可能受读图误差影响。不得把稀疏覆盖率当成物体检测精度。

**比较范围**　E−A 匹配总步数和批量，E−R 匹配真机呈现量。R 是纯真机中点，不是独立追加的模型。门控改变了少量参数和运算量，不能按同样墙钟成本理解。运动与静止关系误差以标注有效的关系为分母，主检验按整轨配对。六项检验未作多重性校正。

## 补充复核　预测时距与共享梯度

正式协议记录三个新分支的一秒余弦。以下在训练结束后追加，只读所有五种方案的 105 份配对权重，分别比较 0.1、0.5、1 秒目标损失与五拍动作损失的共享编码器梯度。使用全量真机拟合窗口，梯度来自归一化双臂 14 通道 Smooth L1，与只用 XYZ 的毫米主评分有不同含义。新分支的一秒结果与主实验逐项核对，其他时距和历史模型供诊断。无新增训练或主假设。

每格给出余弦小于零的次数和余弦中位数。先把 12 条真机拟合轨迹的窗口一起求梯度，再单独按轨迹计算，每轨 16 窗。两种汇总的分母不同。每份权重仅使用所属任务的拟合轨迹，分任务行是逐轨结果的拆分。

|梯度计算范围|分母|0.1 秒|0.5 秒|1 秒|
|---|---:|---:|---:|---:|
|每份权重汇总|105|1 / 0.7930|1 / 0.6178|1 / 0.4468|
|权重与轨迹逐对计算|1260|166 / 0.4556|188 / 0.3307|327 / 0.1700|
|其中积木|360|33 / 0.5661|32 / 0.3934|76 / 0.1961|
|其中水果|540|64 / 0.4715|132 / 0.2357|154 / 0.1407|
|其中按钮|360|69 / 0.2974|24 / 0.3830|97 / 0.1954|

**实测**　63 份新权重的一秒汇总梯度没有负余弦。加入 42 份历史对照后，一秒汇总仅水果前视有 1 次负余弦。逐轨核对时，一秒负余弦占 327/1260，约 26.0%，高于 0.1 秒的 166/1260，约 13.2%。复用轨迹和权重使这些计数彼此相关，水果还多一个种子。

**解释边界**　汇总梯度可能掩盖单条轨迹上的方向冲突。这里观察的是检查点处的梯度方向，不能代表整个训练过程，也无法单独解释水果退化或证明改变梯度合并方法会改善控制。

<details>
<summary>展开零更新梯度复核脚本</summary>

在具备授权缓存的独立项目根目录，保持工作流的低优先级单线程 CPU 环境。

```python
"""Read-only, post hoc gradient diagnostic. Requires the already accepted private A10 run."""
import sys
sys.path.insert(0,"experiments/v2.4")
import flow
import numpy as np
import torch
from torch.nn import functional as F
from data22 import read, sha, load, subset, ROOT
from scope24 import PLAN, VIEWS, VERSIONS, OLD22, OLD23
from fit22 import setup, Heads, features, intervention
from fit24 import MultiView

w = ROOT/".sim-work/runs"/PLAN["origin_run_id"]
replay = ROOT/".sim-work/runs"/PLAN["run_id"]
state = read(w/"state.json")
receipt = read(ROOT/".sim-work/receipts/v2.4.json")
assert read(replay/"state.json")["status"]==receipt["status"]=="PASS"
assert receipt["study"]==sha(replay/"science.json")
assert read(replay/"provenance.json")["pins"][str(w/"state.json")]==sha(w/"state.json")
assert read(replay/"science.json")["tasks"]==read(w/"science.json")["tasks"]
doc = read(w/"science.json")["tasks"]
high,_ = setup()
rows,local = [],[]
for task,seeds in VERSIONS.items():
    data = OLD22/f"{task}.npz"
    assert sha(data)==state["external"][str(data)]
    sample = features(subset(load(data),"real_fit"))
    for seed_i,seed in enumerate(seeds):
        for view in VIEWS:
            previous = view in ("full","face")
            suffix = {"full":"","face":"_wrist"}.get(view,"_"+view)
            unit = f"{task}_{seed}{suffix}"
            root = {"full":OLD22,"face":OLD23}.get(view,w)
            hashes = state["external"] if previous else state["completed"]["train_"+unit]["outputs"]
            for arm in "RAE":
                path = root/f"{unit}_{arm}.pt"
                assert sha(path)==hashes[str(path)]
                net = (Heads(high) if previous else MultiView(high)).eval()
                net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
                theta = tuple((net if previous else net.base).encoder.parameters())
                def grad(loss):
                    xs = torch.autograd.grad(loss,theta,retain_graph=True)
                    return np.concatenate([x.numpy().ravel().astype(float) for x in xs])
                x = sample["obs"]
                if previous:
                    pred = net(intervention(x,"no_wrist" if view=="face" else "full"))
                else:
                    pred = net(x,view)
                packet = grad(F.smooth_l1_loss(pred["packet"],sample["packet"]))
                values = []
                for j in range(3):
                    v = grad(F.smooth_l1_loss(pred["sg"][:,j],sample["sg"][:,j]))
                    values.append(float(v@packet/(np.linalg.norm(v)*np.linalg.norm(packet))))
                assert np.isfinite(values).all()
                if not previous:
                    assert abs(values[2]-doc[task]["heads"][view][arm]["cos"][seed_i])<1e-8
                rows.append((task,view,arm,values))
                for j in range(12):
                    block = slice(16*j,16*j+16)
                    ga = grad(F.smooth_l1_loss(pred["packet"][block],sample["packet"][block]))
                    cos = []
                    for h in range(3):
                        gy = grad(F.smooth_l1_loss(pred["sg"][block,h],sample["sg"][block,h]))
                        cos.append(float(ga@gy/(np.linalg.norm(ga)*np.linalg.norm(gy))))
                    assert np.isfinite(cos).all()
                    local.append((task,view,arm,cos))

assert len(rows)==105 and len(local)==1260
for group in (*VIEWS,*VERSIONS,"all"):
    g = np.array([v for t,k,a,v in rows if group in (t,k,"all")])
    print(group,len(g),(g<0).sum(0).tolist(),np.round(np.median(g,axis=0),4).tolist())
    v = np.array([v for t,k,a,v in local if group in (t,k,"all")])
    print("by trajectory",group,len(v),(v<0).sum(0).tolist(),np.round(np.median(v,axis=0),4).tolist())
```

</details>

## 接续与失败处理

本轮训练使用 [原始协议](PROTOCOL.md) 与 [统一入口](flow.py)。工作流第一次登记附表时误写成前一个版本的文件名。报告程序已按正确版本生成，验收器因此阻断。原始预算、输出、错误和失败回执均保留。没有在旧版本文件名下补造附表。

- 训练来源为 `sim24_views_01`。计费 21 单元，16800 步。首次运行的计划、训练产物、事件、指标、源码包及失败状态由 [来源复核](src/recover24.py) 校验。检查入账次数、105 份新训练工件和 8 份前置工件。核对上游依赖后再读取。
- 验收使用独立的 `sim24_views_01_verify`，可执行预算为零。[当前工作流](workflow.json) 保留原始来源和预算，实际派发阶段中没有训练命令。旧计划的假设、阈值、种子、数据、模型与计分方式不变，修正附表登记，增加[输出登记回归](tests/test_report_contract24.py)。恢复前后逐条核对 40320 行目标评分，去掉运行号差异。动作误差从预测归档另行复算。所有统计、科学判定和模型记录必须相同。
- 在已有授权的独立运行环境执行以下命令。先读状态，仅用统一入口接续。未取得私有依赖时应停止，禁止凭公开副本重新扣账。

```bash
bash run.sh sim v2.4 --status
bash run.sh sim v2.4
```

原始证据位于 `.sim-work/runs/sim24_views_01/`。验收证据位于 `.sim-work/runs/sim24_views_01_verify/`，核对 `provenance.json`、`training.json`、`science.json`、`acceptance.json`、`ops.json` 与 `handoff.md`。发布回执为 `.sim-work/receipts/v2.4.json`。标注、图片、轨迹、模型和逐窗输出仅保存在授权环境。
