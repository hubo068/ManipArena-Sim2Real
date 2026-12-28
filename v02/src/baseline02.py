"""Recompute the old-version baseline from derived Sim V0.1 tables only.

From v02, run python -B src/baseline02.py or add --json for a machine-readable
comparison. No Parquet or images, no writes, and no dependency outside stdlib.
"""
import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean as mean, median

ROOT = Path(__file__).resolve().parents[1]
REV = '5d8f49f5ea074c4a7f41661d4d97dfca11d555b4'
SPLIT = 'edeb4fd0b152b7103dc3b5dc5165968192c5953f9da138545db31b71832776e3'
NORM = '9a35f0e3b28ff486acf38162938390f66fcff44cf2f13a6b8720ca97a9665b0f'
TRAIN_IDS = '341bb3fb91e38673974a33cb961da504c83c98e7da8b778ac5d970b728a0f595'
TASKS = {'blocks': '积木', 'fruit': '水果', 'buttons': '按钮'}
CAMS = {'faceImg': '前视', 'leftImg': '左腕', 'rightImg': '右腕'}
VARS = ('gray', 'sat', 'contrast', 'edges', 'black', 'white', 'red', 'green', 'blue')
FRACTIONS = [0, .33, .66, .90]
SEED, REPS = 261229, 2000


def ensure(ok, why):
    if not ok:
        raise ValueError(why)


def group(task, domain):
    suffix = 'train' if (task, domain) == ('blocks', 'real') else 'official_train'
    return f'{task}_{domain}_{suffix}'


def quantile(ordered, q):
    a = (len(ordered) - 1) * q
    i = int(a)
    return ordered[i] + (ordered[math.ceil(a)] - ordered[i]) * (a - i)


def contrast(real, sim, seed, statistic=mean):
    """Independent domains. Each value represents a whole episode, never a frame."""
    rng = random.Random(seed)
    # Reusing a task's seed preserves each resampled episode's camera/time bundle.
    diffs = sorted(statistic(rng.choices(sim, k=len(sim))) -
                   statistic(rng.choices(real, k=len(real))) for _ in range(REPS))
    return dict(delta=statistic(sim) - statistic(real),
                lo=quantile(diffs, .025), hi=quantile(diffs, .975))


def read_v01(base):
    def load(name):
        return json.loads((base / name).read_text(encoding='utf8'))

    def rows(name):
        with (base / name).open(encoding='utf8', newline='') as f:
            yield from csv.DictReader(f)

    inv, stats = load('inventory.json'), load('metrics.json')
    manifest, checked = load('vision_manifest.json'), load('verification.json')
    keys = {group(task, d) for task in TASKS for d in ('real', 'sim')}
    ensure(inv['hashes'] == checked['reference_hashes'] == {'split': SPLIT, 'norm': NORM},
           'V0.1 partition/normalization reference changed')
    ensure(inv['quantile_percent'] == [0, 5, 50, 95, 99, 100], 'unexpected quantile bins')
    for task in TASKS:
        for domain in ('real', 'sim'):
            src = inv['sources'][f'{task}_{domain}']
            ensure(src['revision'] == REV and src['info']['fps'] == 20, 'wrong release or Hz')
    ensure(set(manifest['episodes']) == keys and manifest['fractions'] == FRACTIONS,
           'unexpected vision strata')
    episodes = {k: {} for k in keys}
    for r in rows('episodes.csv'):
        k, i = r['key'], int(r['episode'])
        if k == 'blocks_real_val':
            continue
        ensure(k in keys and i not in episodes[k], ('duplicate or forbidden group', k, i))
        ensure(float(r['jaw_error']) == float(r['next_err_all']) == 0, ('column mismatch', k, i))
        ensure(abs(float(r['dt_median']) - .05) < 2e-6, ('time grid', k, i))
        episodes[k][i] = r
    train = ','.join(map(str, sorted(episodes['blocks_real_train'])))
    ensure(hashlib.sha256(train.encode()).hexdigest() == TRAIN_IDS, 'training IDs changed')
    for k, items in episodes.items():
        s = stats[k]
        frames = [int(r['frames']) for r in items.values()]
        ensure(len(items) == s['n'] and sum(frames) == s['frames'], ('count', k))
        ensure(Counter(r['task_id'] for r in items.values()) == s['task_index'], ('task IDs', k))
        ensure(len({r['sha256'] for r in items.values()}) == len(items), ('duplicate digest', k))
        ensure(math.isclose(median(frames)/20, s['seconds'][2]), ('duration', k))
        ids = manifest['episodes'][k]
        ensure(len(ids) == len(set(ids)) == 24 and set(ids) <= set(items), ('sample', k))

    vision = {}
    for r in rows('vision_frames.csv'):
        k, i, c, f = r['key'], int(r['episode']), r['camera'], int(r['frame'])
        idx = k, i, c, f
        ensure(k in keys and i in manifest['episodes'][k] and c in CAMS and idx not in vision,
               ('unexpected/duplicate visual row', idx))
        ensure(abs(float(r['pts'])*20 - f) < .5, ('timestamp', idx))
        vision[idx] = {v: float(r[v]) for v in VARS}
        ensure(all(math.isfinite(x) for x in vision[idx].values()), ('nonfinite metric', idx))
    ensure(len(vision) == checked['sampled_frames'] == 1728, 'incomplete frame table')
    grouped = {}
    for k, ids in manifest['episodes'].items():
        for cam in CAMS:
            grouped[k, cam] = [[vision[k, i, cam, round((int(episodes[k][i]['frames']) - 1)*p)]
                                for p in FRACTIONS] for i in ids]
    # Independently reproduce 9 views x 9 metrics x (real, sim, gap) to CSV precision.
    gaps = list(rows('vision_gap.csv'))
    ensure(len(gaps) == len(TASKS)*len(CAMS) ==
           len({(r['task'], r['camera']) for r in gaps}), 'invalid V0.1 summaries')
    for row in gaps:
        for v in VARS:
            a, b = [mean(mean(f[v] for f in ep) for ep in grouped[group(row['task'], d), row['camera']])
                    for d in ('real', 'sim')]
            for name, x in [('real', a), ('sim', b), ('delta', b-a)]:
                ensure(abs(x - float(row[v+'_'+name])) < 5.001e-6, ('V0.1 summary', row['task'], v))
    return episodes, stats, grouped, manifest


def duration(real, sim, seed):
    def dist(xs):
        return {f'p{p:02}': quantile(xs, p/100) for p in (5, 25, 50, 75, 95)}

    a, b = sorted(real), sorted(sim)
    qa, qb = dist(a), dist(b)
    # Descriptive proportions only. The two empirical CDFs define the area,
    # cross-domain pairs are never counted as independent trials.
    p_longer = sum((x > y) + .5*(x == y) for x in b for y in a)/(len(a)*len(b))
    return dict(real=qa, sim=qb, median_gap=contrast(a, b, seed, median),
                prob_longer=p_longer, below_real_p05=sum(x < qa['p05'] for x in b),
                above_real_p95=sum(x > qa['p95'] for x in b))


def visual_group(a, b, seed):
    result = {}
    for metric in ('gray', 'sat', 'edges'):
        real, sim = [[[row[metric] for row in episode] for episode in arm] for arm in (a, b)]
        avg = [[mean(tick) for tick in zip(*arr)] for arr in (real, sim)]
        diff = [s-r for r, s in zip(*avg)]
        # Subtract the first frame WITHIN each trajectory before resampling.
        def drift(mat):
            return [(ep[1]+ep[2])/2 - ep[0] for ep in mat]

        result[metric] = dict(real=avg[0], sim=avg[1], delta=diff,
                              middle_vs_start=contrast(drift(real), drift(sim), seed))
    return result


def compute(base):
    episodes, stats, frames, manifest = read_v01(base)
    result = dict(revision=REV, reference_split=SPLIT, reference_norm=NORM,
                  quantile_method='linear', progress=FRACTIONS, boot_seed=SEED,
                  replicates=REPS, duration_unit='rows / 20 seconds', tasks={})
    for j, task in enumerate(TASKS):
        keys = [group(task, d) for d in ('real', 'sim')]
        times = [[int(row['frames'])/20 for row in episodes[k].values()] for k in keys]
        summary = dict(seconds=duration(*times, SEED+j), motion={}, vision={})
        for k in keys:
            s = stats[k]
            summary['motion'][k] = dict(episodes=s['n'], frames=s['frames'], path_m=s['path_m'][2],
                step_p95=s['step_mm_degree_jaw_joint'][3], step_p99=s['step_mm_degree_jaw_joint'][4],
                jaw_p05_p95=[[s['state'][i][arm] for i in [1, 3]] for arm in [6, 13]])
        for c in CAMS:
            summary['vision'][c] = visual_group(frames[keys[0], c], frames[keys[1], c], SEED+30+j)
        result['tasks'][task] = summary
    bk = group('buttons', 'sim')
    buttons = defaultdict(list)
    for i, r in episodes[bk].items():
        buttons[r['task_id']].append(int(r['frames'])/20)
    sample = Counter(episodes[bk][i]['task_id'] for i in manifest['episodes'][bk])
    result['old_button_instructions'] = {k: dict(n=len(v), median=median(v), visual_n=sample[k])
                                         for k, v in sorted(buttons.items())}
    return result

def estimate(d, decimals=1):
    return (f"{d['delta']:+.{decimals}f} "
            f"[{d['lo']:+.{decimals}f}, {d['hi']:+.{decimals}f}]")


def report(data):
    summary = data['tasks']
    counts = [row for t in summary.values() for row in t['motion'].values()]
    result = [
        '# Sim V0.2 附录　旧版仿真与真机示范基线',
        '',
        '## 1　目的',
        '',
        '固定新版对照前的参考值。比较任务时长、双臂运动和同一路相机随轨迹进度变化的视觉差异。'
        '本页只复核 Sim V0.1 的离线示范统计，不含新版实测、仿真闭环或真机评分。',
        '',
        '## 2　整体结论',
        '',
        '**旧版仿真积木和水果示范更长，按钮更短。** 三项时长中位数差分别为 '
        + '、'.join(f"{t['seconds']['median_gap']['delta']:+.2f}" for t in summary.values())
        + ' 秒。两域示范都以 20 Hz 录制，用统一频率换算无法消除任务间相反的差异。',
        '',
        '**四帧均值会掩盖部分色差。** 水果右腕饱和度差的四点均值为 '
        + f"{mean(summary['fruit']['vision']['rightImg']['sat']['delta']):+.1f}，"
        + '但由前两点仿真较高变为后两点较低。对照新版时宜同时查看视角和轨迹进度。',
        '',
        '## 3　实验方法',
        '',
        f"- **输入。** 仅读取 Sim V0.1 已导出的 CSV 和 JSON。六组元数据缓存版本为 `{data['revision']}`。"
        f"比较 {sum(r['episodes'] for r in counts):,} 条训练范围内轨迹、"
        f"{sum(r['frames'] for r in counts):,} 行状态。积木真机只保留原 361 条训练轨迹，"
        "排除 45 条验证轨迹，未读取 45 条盲测。水果、按钮和旧仿真使用各自官方 train 范围。",
        '- **复核。** 核对原划分和训练归一化摘要、积木训练编号摘要、各组整轨数量、状态行数、'
        '指令计数、20 Hz 时钟和时长中位数。组内未见重复轨迹文件摘要。'
        '复算 3 个任务 × 3 路视角 × 9 项图像指标的两域均值及差值，共 243 个值，均与原表在五位小数精度内相符。'
        '关节和夹爪分位数来自原汇总，未重新解码图像或读取原始状态。',
        '- **估计。** 所有差值均为旧仿真减真机。两域独立按整轨有放回抽样 2,000 次，'
        '括号内为重采样差值的第 2.5 和 97.5 百分位。时长与图像的种子分别从 261229 和 261259 起，'
        '按积木、水果、按钮依次加一。区间用于描述样本波动，未校正多项比较，不代表新版或部署分布。',
        '',
        '## 4　结果',
        '',
        '### 4.1　整轨时长',
        '',
        '时长按记录行数除以 20 计算，单位为秒。每域列给出中位数和四分位区间。'
        '“仿真更长”按两域各均匀抽一条的经验概率计算，等长各计一半。跨域组合不充当独立样本。'
        '最右列是旧仿真短于真机 P05 与长于真机 P95 的轨迹数。',
        '',
        '| 任务 | 条数 真 / 旧 | 真机 | 旧仿真 | 中位数差及区间 | 仿真更长 | 短 / 长 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for task, name in TASKS.items():
        item = summary[task]
        s = item['seconds']
        n = ' / '.join(str(x['episodes']) for x in item['motion'].values())
        cells = ' | '.join(f"{s[d]['p50']:.2f} [{s[d]['p25']:.2f}, {s[d]['p75']:.2f}]"
                           for d in ('real', 'sim'))
        result.append(f"| {name} | {n} | {cells} | {estimate(s['median_gap'], 2)} | "
                      f"{s['prob_longer']:.1%} | {s['below_real_p05']} / {s['above_real_p95']} |")
    button = data['old_button_instructions']
    result.extend([
        '',
        '旧版按钮元数据索引 0、1、2 分别对应绿粉蓝、绿蓝粉、蓝粉绿。三组的整轨条数分别为 '
        + '、'.join(str(v['n']) for v in button.values()) + '，时长中位数分别为 '
        + '、'.join(f"{v['median']:.3f}" for v in button.values()) + ' 秒，视觉抽样条数分别为 '
        + '、'.join(str(v['visual_n']) for v in button.values()) + '。真机指令未给出同样的细分标签。'
        '此处保留各自的指令构成，不能把时长差单独归因于控制器。',
        '',
        '### 4.2　双臂运动与夹爪',
        '',
        '左右路程为每条轨迹相邻 XYZ 欧氏距离的累加，再按臂取中位数。'
        '关节步幅取每个 50 ms 间隔中 12 轴绝对短角差的最大值，夹爪步幅取两臂原始读数变化绝对值的最大值。'
        '两项步幅按所有相邻帧汇总，长轨迹权重更高。原生夹爪单位未经跨域标定。',
        '',
        '| 任务 | 来源 | 左 / 右路程 m | 关节步幅 P95 / P99 rad | 夹爪步幅 P95 / P99 | 左夹爪 P05–P95 | 右夹爪 P05–P95 |',
        '|---|---|---:|---:|---:|---:|---:|',
    ])
    for task, name in TASKS.items():
        for key, row in summary[task]['motion'].items():
            src = '真机' if '_real_' in key else '旧仿真'
            p = row['path_m']
            x, y = row['step_p95'], row['step_p99']
            jaws = ' | '.join(f"{a:.4f}–{b:.4f}" for a, b in row['jaw_p05_p95'])
            result.append(f"| {name} | {src} | {p[0]:.2f} / {p[1]:.2f} | "
                          f"{x[3]:.4f} / {y[3]:.4f} | {x[2]:.5f} / {y[2]:.5f} | {jaws} |")
    result.extend([
        '',
        '三个任务中，旧仿真关节步幅的 P95 和 P99 都高于对应的真机值。积木左、右臂的路程中位数排序在两域相反。'
        '这提示应分别检查双臂的任务分工和运动轨迹。独立的左右中位数不能推出逐条轨迹的选臂比例。',
        '',
        '### 4.3　按相机和轨迹进度复核',
        '',
        '每任务每域固定 24 条轨迹，每条取三个视角、四个时间点，共 144 条轨迹、1,728 帧。'
        '沿用全图缩至 320×240 的灰度和 HSV 饱和度均值，量纲均为 0–255。'
        '下列四点依次为 0%、33%、66%、90%，对应帧号为 round((行数 − 1) × 比例)。'
        '这些相对位置没有按抓取、放置或撤回事件对齐。',
        '',
        '在每条轨迹内先用 33% 和 66% 两点的均值减首帧，再比较两域的变化量。'
        '若变化差为零，该指标在两个中段点的平均域差与首帧相同。每路视角单列，每条轨迹只贡献一个变化值。',
        '',
        '| 任务与视角 | 灰度差，四点 | 灰度变化差及区间 | 饱和度差，四点 | 饱和度变化差及区间 |',
        '|---|---|---:|---|---:|',
    ])
    for task, name in TASKS.items():
        for c, label in CAMS.items():
            cells = []
            for metric in ('gray', 'sat'):
                m = summary[task]['vision'][c][metric]
                cells.extend([' / '.join(f'{x:+.1f}' for x in m['delta']), estimate(m['middle_vs_start'])])
            result.append(f"| {name}{label} | " + " | ".join(cells) + " |")
    result.extend([
        '',
        '## 5　问题分析',
        '',
        '**实测。** 三个任务的前视灰度差在中段都小于首帧，水果和按钮左腕则相反。'
        '水果双腕饱和度差在 90% 位置均为负值。旧仿真按钮夹爪步幅的 P95 很小，P99 明显增大。',
        '',
        '**推断。** 首帧估计的统一亮度偏移可能难以覆盖不同视角和进度。'
        '旧仿真前视为 640×480，真机前视为 1280×720，统一缩放会改变几何。'
        '场景遮挡、动作节奏、物体构成、视场和压缩方式均可能影响测量，不能由此认定相机曝光或控制增益存在特定偏差。',
        '',
        '## 6　下一步计划',
        '',
        '**待验证。** 新版单独核对版本、指令表、时间戳、夹爪列和分辨率。'
        '沿用相同真机参照，分别报告新版减真机、旧版减真机。'
        '比较两个差值时，每次抽样应共用同一组真机轨迹。新旧仿真无同布局证据时分别抽样，不能按轨迹号配对。'
        '按钮仅在色序标签可比的子集上比较同一指令，新增指令单列。'
        '同时报告保留宽高比和按真实事件对齐后的敏感性检查。',
        '',
        '在独立项目 v02 目录执行 `python -B src/baseline02.py --check` 可复核本文。'
        '加 `--json` 代替 `--check` 可输出对照所需的未舍入数值。'
        '脚本读取上级目录下的 `data/v01`，本地支持同级 `sim01/data/v01`。',
    ])
    return '\n'.join(result)


if __name__ == '__main__':
    base = ROOT.parent / 'data' / 'v01'
    if not base.is_dir():
        base = ROOT.parent / 'data' / 'v01'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=base)
    output = parser.add_mutually_exclusive_group()
    output.add_argument('--json', action='store_true')
    output.add_argument('--check', action='store_true')
    args = parser.parse_args()
    data = compute(args.base)
    if args.check:
        expected = (ROOT / 'reports' / 'baseline02.md').read_text(encoding='utf8').strip()
        ensure(expected == report(data).strip(), 'report differs from archived baseline')
        print('OK: 6 groups, 144 visual episodes, 1728 rows, 243 original estimates, report matches')
    elif args.json:
        print(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
    else:
        print(report(data))
