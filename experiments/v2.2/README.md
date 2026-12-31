# Sim V2.2　联合训练前的监督链验证

[主报告](../../reports/v2.2/V22.md) · [配对附表](../../reports/v2.2/V22_tables.md) · [协议](PROTOCOL.md) · [配置](configs/v22.json) · [统一接口](../v2.1.1/README.md)

## 研究结论与边界

**主检验**　固定 400 步，仿真预训练后真机微调相对纯真机，在积木和按钮的一秒目标、积木和水果的五拍动作上误差下降。固定 51,200 次真机呈现，追加仿真后五拍动作在三任务均改善，水果一秒目标误差却增加 3.800 mm。结果来自离线示范。原版 INTACT 只做零更新接入。 以上改善和退化均按种子与整轨配对的 95% 区间判定。四项跨任务主检验仅五拍动作 E−R 达到预设标准。

|真机内部复核|一秒目标 E−A，mm|一秒目标 E−R，mm|五拍动作 E−A，mm|五拍动作 E−R，mm|
|---|---:|---:|---:|---:|
|积木|−6.958|−3.485|−0.475|−2.167|
|水果|−2.021|+3.800|−0.384|−1.406|
|按钮|−2.704|−4.601|+0.180|−1.523|

A 和 E 都训练 400 步。R 为 A 的 200 步中点。E 先用 12 条仿真轨训练 200 步，再接收与 R 相同的 12 条真机轨、相同的真机窗口序列。以上各轨反复采样。固定真机呈现时训练步数翻倍。A−R 的五拍动作误差在三个任务也均下降，不能把 E−R 的改善全部归因于仿真内容。

**任务差异**　积木在两种预算、两项指标上均有收益。水果在 E−R 的一秒目标上退化 3.800 [0.687, 6.913] mm，而 A−R 也退化 5.820 [3.199, 8.638] mm。因此需要检验训练时长、损失权重和轨迹数量，不能仅由水果退化判定仿真有害。按钮 E−A 的五拍动作区间覆盖零。三个任务在 A 下移除腕视后均出现误差上升。这只说明该权重依赖这些输入，不等同于重训后腕视相对单视角的增益。

本轮把三路视觉、二维轨迹、动作史、双臂目标与动作监督放在同一批窗口。原版 INTACT 只做接入检查。正式训练组包括主项目 H-JEPA 的编码器和前三段预测网络，另有新建的观测、关系、子目标和动作头。训练组没有加载旧权重。未来网格仅监督前视。以下两条数据通路分开计数。

|通路|数据|能核验的内容|仍缺的证据|
|---|---|---|---|
|三任务训练和内部复核|两域官方示范、三路 RGB、状态与示范动作|整轨划分、帧时钟、历史差分、多时距、连续候选和五拍动作代理|实发回执、相机硬同步、实例类别、外参和三维关系|
|主项目仿真训练缓存|train00 全部 10 个布局的三路 DINO、实测、投影后指令和时序条件|相邻包标签与实发历史、触发指令、末端位姿和时间换算|真实设备执行、在线重放、跨任务实发覆盖|

## 接入约定

|字段|定义及单位|检查|
|---|---|---|
|当前和历史图像|按前、左腕、右腕顺序。每路取当前及前 100 ms，4×3 RGB 网格。每路 72 维为当前值和差分|每帧用 PTS 校验 20 Hz。原始长宽比保留至下采样，禁止缺腕视时复制前视|
|机器人观测|14 维记录末端，左右各含 XYZ 米、外旋 xyz 弧度、夹爪。关节 12 维，仿真滞后一行。历史 5×14 在当前位姿下重表达|t−5 至 t−1 的示范动作恰好等于 t−4 至 t 的实测状态。动作史干预同时移除了运动史，无法分离实发指令的独立作用|
|身份与关系|每个前视帧最多四个候选，临时编号仅在同一段连续匹配中有效。基础位置、面积、颜色等进入策略，编号不输入网络|预测四槽位移和起点前两槽相对向量变化。无匹配则屏蔽，无有效关系不视为零误差。只对连续可见样本计分，有可见性选择偏差|
|左右臂目标|0.1、0.5、1 秒各输出 2×7。位置为相对当前记录位置的位移。旋转为 Log(R未来 R当前ᵀ)。夹爪为换算后的未来绝对读数|不同于主项目原来的单臂积木时距。20 Hz 取 2、10、20 拍，30 Hz 取 3、15、30 拍。旋转按群运算重建后比较|
|动作|目标条件头读取预测目标和当前编码，监督为 20 Hz 五个记录点相对当前的双臂目标|第二拍和 0.1 秒子目标同源，指标相关。未把此 250 ms 包解释为 30 Hz 五拍包|
|梯度|两域三任务各 16 个拟合窗口，分别改变左右臂三个时距的子目标|固定投影将随机初始化网络的输出接到原版 INTACT。只检查响应和反传，未训练原版低层、生成执行请求或接入真机|

## 补充诊断　色块候选与独立点标

此项在训练启动后单列，只使用既有 [V1.8](../v1.8/README.md) 水果复核点标，未作拟合、选模、阈值选择或主检验。每域 32 张历史面板，其中各 1 张没有可用点标，剩余各 31 张均存在候选。按 320×180 标注坐标计算手工水果点和背景点各自到最近候选中心的欧氏距离。

|域|水果点距离中位数，像素|背景点距离中位数，像素|水果点距离严格更近|
|---|---:|---:|---:|
|仿真|7.552|46.280|31/31|
|真机|26.189|58.496|29/31|

真机水果点距离中位数大于仿真。点标只提供单帧位置，不证明跨帧身份正确、目标物体类别可用或背景无干扰。两域面板不成对。这里从已解码的 RGB 面板双线性缩放，训练缓存则在视频解码时缩放。

以下两项补充复核从已配置 V2.2 模块查找路径的独立项目根目录运行。仅需已授权的本机材料。

```python
import cv2, hashlib, numpy as np
import appearance20 as a
from object22 import extract

cv2.setNumThreads(1)
old = a.json.loads(a.pinned(a.tracks.PREV/"state.json",a.tracks.STATE).read_bytes())
src = a.json.loads(a.pinned(a.RUN19/"state.json",a.SHA19).read_bytes())
assert old["status"]==src["status"]=="PASS"
labels = a.json.loads(a.pinned(a.LABELS,old["external"][str(a.LABELS)]).read_bytes())["annotation"]
for domain,tag in a.TAGS.items():
    file = a.tracks.CACHE/f"fruit_{tag}.npz"
    cache = a.tracks.read(a.pinned(file,src["external"][str(file)]))
    distances, empty = [],0
    for j,i in enumerate(a.midpoint(len(cache["rows"]),32)):
        path = a.PANELS/f"{domain}_{j}.npz"
        with np.load(a.pinned(path,old["external"][str(path)]),allow_pickle=False) as f:
            rgb=f["rgb"]
            assert f["anchor"].item()==i and f["video"].item()==cache["sha256"][i]
            assert f["key"].item()==hashlib.sha256(rgb.tobytes()).hexdigest()
        point = labels[domain][j]
        if point is None:
            continue
        image = cv2.resize(rgb[2],(160,90),interpolation=cv2.INTER_LINEAR)
        current = extract(image[None])["object"][0]
        xy = current[current[:,0]>0,1:3]*[320,180]
        _,x,y,u,v = point
        if not len(xy):
            empty += 1
            continue
        distances.append([float(np.linalg.norm(xy-c,axis=1).min()) for c in ([x,y],[u,v])])
    assert len(distances)+empty==31
    d = np.asarray(distances)
    print(domain,empty,np.median(d,axis=0).round(3),int((d[:,0]<d[:,1]).sum()),len(d))
```

144 份 Parquet 的列名均为 `action`、`observation.state`、`timestamp`、`frame_index`、`episode_index`、`index` 和 `task_index`。任务编号无法提供逐帧物体身份，未发现独立实发确认列。

## 补充诊断　夹爪尺度

下表只检查本轮冻结标签，不参与训练、判定或样本筛选。每行包含 12 条拟合轨 × 16 个窗口 × 3 个时距 × 2 臂，共 1152 个值。列中真机与仿真分别为小于 0 和大于 1 的数量。

|任务|真机低于 0|真机高于 1|仿真低于 0|仿真高于 1|
|---|---:|---:|---:|---:|
|积木|61|979|0|792|
|水果|89|988|0|799|
|按钮|0|1152|0|1152|

沿用 [V2.1.1 换算](../v2.1.1/src/ports211.py)，真机为 (2.8−读数)/1.28，仿真为 (4.5−读数)/2.6。0 和 1 为名义点。保留外推值，既不裁剪也不重新标定。按钮两域读数主要集中在高闭合一侧，目标差异可能反映编码偏移。[早期腕视核查](../../v03/reports/Sim_V0.3.md)表明读数具有方向性，物理开度仍需独立校准。现有证据不允许把闭合度解释为抓取概率。

复算方法在项目根目录对已验收分片运行。原始工件仅保存在授权环境。

```python
from pathlib import Path
import hashlib,json
import numpy as np

w = Path(".sim-work/runs/sim22_supervision_01")
for task in ("blocks","fruit","buttons"):
    p=w/(task+".npz")
    assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads((w/f"audit_{task}.json").read_bytes())["sha"]
    with np.load(p, allow_pickle=False) as z:
        for tag in ("real_fit","new_fit","real_check"):
            a=z[tag+"_sg"][:,:,:,6]
            print(task,tag,a.size,int((a<0).sum()),int((a>1).sum()),
                  np.quantile(a,[0,.05,.5,.95,1]).round(3), int((a>1.5).sum()))
```

## 复现和接续

先在独立项目检查已有运行。已经验收的版本应读回证据。缺少源摘要、整轨授权或固定缓存时停止有关分支，禁止改抽其他轨迹。

```bash
bash run.sh sim v2.2 --status
bash run.sh sim v2.2
```

在首次准备且尚未冻结的授权环境中，按 V2.1 的依赖配置建立三路缓存。程序独占准备锁，对已有轨迹核验摘要后跳过。被冻结后应按原始指纹恢复。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 15 ionice -c 3 python -B -c 'import sys,runpy;sys.path.insert(0,"experiments/v2.2");import flow;runpy.run_module("images22",run_name="__main__")'
```

|步骤|代码|证据|
|---|---|---|
|核对原始数据|[图像与动作缓存](src/images22.py)、[标签](src/data22.py)、[候选](src/object22.py)|来源摘要、时钟、历史和逐轨窗口|
|接入和预实验|[历史复现与梯度](src/chain22.py)、[实发回读](src/native22.py)|旧版 63 组权重的 6468 个预测、原版 INTACT 的双臂响应及实发历史|
|训练|[训练](src/fit22.py)、[调度](flow.py)|每任务种子一个计费单元，权重、呈现序列及完整和屏蔽输入预测|
|独立复算|[标签重建](src/independent22.py)、[计分](src/score22.py)、[重抽](src/paired22.py)|重建所有监督。检测器共享，独立检查跟踪结果与关系掩码、姿态和配对差|
|交付|[阶段入口](src/study22.py)、[报告](src/report22.py)、[回归测试](tests/)|冻结清单、评分分片、两份 Markdown 和含区间图的本地 HTML|

私有运行目录为 `.sim-work/runs/sim22_supervision_01/`，核对 `state.json`、`training.json`、`science.json`、`acceptance.json`、`handoff.md` 与 `.sim-work/receipts/v2.2.json`。三路视频缓存、轨迹清单、权重、实测逐窗口预测和验收证据均不公开。
