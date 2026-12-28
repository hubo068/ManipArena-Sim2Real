# Sim V0.1 附录　官方仿真成功条件与真机计分

## 1　目的

核对桌面双臂 `bimanual` 在积木、水果、按钮上的终止事件，与官方真机分项得分之间的差异。这里的实测仅限 CPU 上的判定函数测试。没有运行 Isaac Sim、向真机发送命令或读取盲测轨迹。

## 2　整体结论

**三个仿真任务都可能在撤臂前成功。** 对桌面双臂，积木和水果只检查目标物体相对位置及速度，按钮只要求各按钮曾受到足够的接触力。按钮逆序、面包入篮均可满足对应仿真判据。真机需要另记操作顺序、非水果错误和双臂撤回。仅凭一个仿真成功位，无法恢复真机得分。

[官方论文 v2 §3.4 与附录 K](https://arxiv.org/html/2603.28545v2#S3.SS4) 的真机口径为每任务 10 局，每局满分 10，单局达到 9 分计入成功率。前 4 局为域内，第 5–8 局为视觉或布局变化，第 9–10 局为该任务最强的留出条件。**满分率、达到 9 分的比例、分项总分和撤臂率应同时保留。** 这些是公开论文的指标。线上裁判采用的具体阈值与事件定义仍需主办方确认。

## 3　实验方法

1. 固定 [ManipArena-Sim 提交 8b1b53d](https://github.com/maniparena/maniparena-sim/commit/8b1b53ddeec188da527e8004b0ecc9745b6469fb)（2026-10-23）。从 [评测入口](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/scripts/eval.py#L363-L489) 沿 [机器人分派](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/environment/builder.py#L165-L192)、[场景构造](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/environment/scene_builder.py#L102-L175)、任务构造器和 [终止函数](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/terms/terminations.py#L18-L100) 逐级检查。采用构造器传入的参数，防止把函数默认值当成实际配置。
2. 对照 [论文 v2 版本记录](https://arxiv.org/abs/2603.28545v2)（2026-07-01）、[附录 L 表 14](https://arxiv.org/html/2603.28545v2#A12)、[官网文档第 23 页](https://maniparena.com/maniparena.pdf#page=23) 与 [第 24 页](https://maniparena.com/maniparena.pdf#page=24)。版本间存在差异时分别记录。
3. 从上述提交抽出终止函数，在本地 CPU 用 NumPy 代替张量基本运算，以合成位置、速度和接触力测试 11 个输入。完整脚本见文末。该方法检验布尔逻辑，不覆盖真实传感器、接触动力学、复位时序和运行时集成。

## 4　结果

### 4.1　官方代码和规则的直接证据

| 真机任务 / 仿真标识 | 官方桌面双臂仿真判据 | 公开真机评分与待核事项 |
|---|---|---|
| 积木颜色匹配 `put_blocks_to_color` / `sort_blocks` | [构造器](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/task/builders/sort_blocks_builder.py#L18-L42) 依列表顺序逐对检查。三个积木相对纸张的根位置各轴绝对差均须严格小于 80、120、40 mm，积木线速度范数小于 0.5 m/s。场景按黄、绿、红配黄、绿、粉，红块对应 `pink_paper`。 | 公开表列红、黄、绿各放到同色区各 3 分，双臂撤回 1 分。公开说明未给出精确压线容差，也未明确交换放置次序是否扣分。应保存各色放置事件及时间。 |
| 水果入篮 `pick_fruits_into_basket` / `fruits_to_basket` | [构造器](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/task/builders/fruits_to_basket_builder.py#L18-L43) 仅检查 [带 collect_target 的苹果、香蕉、梨](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/assets/objects/tabletop_objects.py#L110-L145)。相对篮根位置逐轴绝对差严格小于 140、140、120 mm，线速度范数小于 0.5 m/s。面包不在成功或掉落检查列表。 | 官网第 24 页给出三果各 3 分、撤臂 1 分，两果各 4 分、撤臂 2 分。每放入一件非水果扣 1 分。v2 表 14 按目标数调整权重，使用误抓扣 1 分的表述，未重列两果权重。拿起后放回桌面的情况需分别报告，不能断言最终线上判罚。 |
| 顺序按钮 `press_button_in_order` / `buttons_contact` | [构造器](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/task/builders/buttons_contact_builder.py#L20-L42) 在夹爪连杆上按按钮安装传感器。每个按钮的接触力向量范数最大值曾严格大于 1.0 N 即记为接触，历史取逻辑或，绿、粉、蓝均命中即通过。无顺序、按键行程或松开条件。 | 按提示色序完成第一、第二、第三次按键各 3 分，双臂撤回 1 分。官网文档要求读色卡。错按后能否补救、长按是否重复计数以及判定按下的具体标准尚未公开核实。 |

积木、水果的速度使用各物体世界线速度。位置按世界坐标各轴比较，未旋转到纸或篮的局部坐标。两项另有目标物体低于场景最低高度的终止项。三项均有超时机制，评测脚本根据 `success` 项统计。上述积木和水果成功条件不检验夹爪释放、物体整体轮廓、稳定保持时长或双臂撤回。[积木指令](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/task/sort_blocks.py#L52-L53) 和 [水果指令](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/task/fruits_to_basket.py#L51-L52) 虽含归位要求，成功函数没有对应参数。

**适用范围。** 同一仓库的 [QUANTA_X1 桌面任务](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/task/builders/quanta_tabletop_builders.py#L59-L140) 对积木和水果调用 [place_then_retract](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/terms/terminations.py#L221-L252)，要求物体仍在目标内、手臂关节回到默认值附近。[该分支参数](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/task/quanta_tabletop_layouts.py#L79) 为关节容差 0.15、连续 10 步。它们不适用于本次 `bimanual` 或真机评分。

**指令与任务标识分开核对。** [官方数据卡](https://huggingface.co/datasets/ManipArena/maniparena-dataset) 列出仿真按钮示范的 11 类色序。当前 [桌面场景](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/environment/scene_builder.py#L167-L175) 只构造绿、粉、蓝三个按钮。[评测示例配置](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/configs/eval/robot.yaml#L5-L15) 的指令固定为积木任务，[评测入口](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/scripts/eval.py#L318-L341) 直接向策略传该配置。切换任务必须在独立配置中填写相应指令，并记录实际请求。遇到场内没有的颜色应单列为不支持，不能替色后计入同一成功率。

### 4.2　实测　CPU 合成判据复核

位置测试中其余目标均与目的地重合，未列速度为零。A、B、C 只表示三个不同按钮。每个用例代表合成输入，不代表独立物理回合。

| 测试 | 输入 | 实际函数输出 |
|---|---|---|
| 积木，3 例 | 横差 79 mm 且速度 0.49 m/s，横差 80 mm 且速度 0.49 m/s，横差 79 mm 且速度 0.50 m/s | 通过、失败、失败 |
| 水果，3 例 | 一果横差 139 mm，面包先设在篮心、再设在 1 m 外。第三例把水果移至 140 mm | 通过、通过、失败 |
| 按钮，5 例 | 1.1 N 顺序 ABC，逆序 CBA，同步三键，重复 ABA。最后一例 ABC 均为 1.0 N | 通过、通过、通过、失败、失败 |

以上 11 例的输出全部符合源码预期。所有模拟输入均未提供手臂关节状态。由此可检验三个终止函数不依赖撤臂状态，无法据此判定实体机械臂已撤回。

### 4.3　外部研究参考

[官方论文 v2 附录 H 表 11](https://arxiv.org/html/2603.28545v2#A8) 对 π₀.₅ 的三种训练数据来源做了真机评测。下表每格为总分（满分 100）及成功率。这些数据属于论文作者，与本项目的 H-JEPA + INTACT 实验分开。

| 任务 | 真机数据训练 | 仿真数据训练 | 各半联合训练 |
|---|---:|---:|---:|
| 积木 | 83 / 70% | 85 / 70% | 85 / 70% |
| 水果 | 78 / 50% | 51 / 30% | 68 / 50% |
| 按钮 | 31 / 0% | 65 / 50% | 40 / 20% |

## 5　问题分析

- **推断。** 如果三次匹配或按键均正确，按公开权重即使缺少最后 1 分仍可能达到 9 分。按官网两果规则，两果均入篮但不撤臂只有 8 分。任务间同样的撤臂故障对成功率的影响不同。
- **推断。** 仿真在成功步自动复位，若日志到该步即止，后续的撤臂结果属于缺失值。复位后的初始姿态不能用于补分。
- **待验证。** 官方在线裁判对非水果拿起、放回与入篮的区分，按钮多按、错按、重按如何处理，是否要求积木严格按红黄绿顺序放置，撤回范围与保持时间，均需主办方的最新细则或已判分样例确认。

## 6　下一步计划

1. 保留未改动的官方 `success`、掉落和超时标记。在独立实验副本中另做延迟结束诊断，记录成功后的放手、撤臂和物体最终位置。延长后的结果单列。
2. 为按钮保存目标序列、接触上升沿、释放、首次错序和重复按压，另算严格正确前缀及全序列匹配。同步多键标记为歧义。水果分别记录非水果接触、抓起、放回、入篮事件，按误抓与误入篮两种口径分别估算，避免重复扣分。
3. 所有自建评分标为代理分。双臂撤回保留每臂关节偏差、末端偏差、夹爪状态和连续时长，阈值只在训练集上估计并在验证集核对。封存测试不参与。真机得分只报官方返回值。

<details>
<summary>复核 CPU 用例的 Python 脚本</summary>

将下段存为独立实验目录内的 `check_rules.py`，在装有 NumPy 的环境执行 `python -B check_rules.py /path/to/maniparena-sim/src/maniparena_sim/terms/terminations.py`。使用上文固定提交的只读文件，脚本在执行前检查第 18 至 100 行按 LF 拼接后的 SHA-256。只对目标函数做计算，不导入 Isaac 运行时。

```python
import sys, hashlib, numpy as np
from pathlib import Path
from types import SimpleNamespace as NS
source = Path(sys.argv[1]).read_text(encoding='utf-8') if len(sys.argv) > 1 else sys.stdin.read()
excerpt = '\n'.join(source.splitlines()[17:100])
digest = hashlib.sha256(excerpt.encode('utf-8')).hexdigest()
print('excerpt_sha256', digest)
if digest != '2edf092f58c4b2f46d2c0b461b3d8f3a555b6d7c63994138fd5a50ad27bb9e76':
    raise ValueError('Confirm pinned source revision before running')
# Only the numeric operations used by these three success functions.
torch = NS(bool=bool, abs=np.abs, any=np.any,
           zeros=lambda n, **kw: np.zeros(n, bool),
           ones=lambda n, **kw: np.ones(n, bool),
           norm=lambda x, dim: np.linalg.norm(x, axis=dim),
           amax=lambda x, dim: np.amax(x, axis=dim),
           all=lambda x, dim: np.all(x, axis=dim))
exec('from __future__ import annotations\n' + excerpt)
def obj(p=(0., 0., 0.), v=0.):
    return NS(data=NS(root_pos_w=np.array([p]), root_lin_vel_w=np.array([[v, 0., 0.]])))
def env():
    return NS(num_envs=1, device='cpu', episode_length_buf=np.array([1]),
              reset_buf=np.array([0]), scene=type('Scene', (dict,), {'env_origins': np.zeros((1,3))})())
e = env()
names = [NS(name=s) for s in 'abc']
dests = [NS(name=s) for s in 'xyz']
for c in names+dests:
    e.scene[c.name] = obj()
def blocks(x, v):
    e.scene['a'] = obj((x, 0., 0.), v)
    return bool(all_objects_on_destinations(e, names, dests, .08, .12, .04, .5)[0])
assert blocks(.079, .49) and not blocks(.080, .49) and not blocks(.079, .50)
def fruit(x, bread_x):
    e.scene['a'] = obj((x, 0., 0.))
    e.scene['bread'] = obj((bread_x, 0., 0.))
    return bool(all_objects_in_basket(e, names, dests[0], .14, .14, .12, .5)[0])
assert fruit(.139, 0.) and fruit(.139, 1.) and not fruit(.14, 0.)
def press(order, force=1.1):
    e = env()
    result = []
    for hits in order:
        for c in names:
            f = force if c.name in hits else 0.
            e.scene[c.name] = NS(data=NS(force_matrix_w=np.array([[[[f, 0., 0.]]]])))
        result.append(bool(contacts_all_buttons_once(e, names, 1.)[0]))
    return result
assert press('abc') == press('cba') == [False, False, True]
assert press(['abc']) == [True] and press('aba')[-1] is False
assert press('abc', 1.)[-1] is False
print('all checks passed')
```

</details>
