"""Five-transition windows. Weights use only V0.2 simulation fit lengths and labels."""
from collections import Counter, defaultdict

import numpy as np

STEPS = 5
BUDGET = 1024
SEED = 261229
REPEATS = 32
METHODS = ("window", "episode", "segment_order", "order")


def _lengths(episodes):
    n = np.array([len(e.s) - STEPS for e in episodes], dtype=np.int64)
    if not n.size or (n < 1).any():
        raise ValueError("each episode must contain a full window")
    return n


class WindowSampler:
    """Indices refer to the supplied fit list. Starts i use states i through i+5."""

    def __init__(self, fit, method):
        if len({e.task for e in fit}) != 1 or any(
                e.fold != "fit" or e.domain != "new" or e.segment not in ("early", "late")
                for e in fit):
            raise ValueError("expected one simulation fit task")
        self.lengths = n = _lengths(fit)
        self.early = np.array([e.segment == "early" for e in fit])
        self.orders = labels = np.array([e.order if e.task == "buttons" else 0 for e in fit])
        if labels.dtype.kind not in "iu" or labels.min() < 0 or labels.max() > 10:
            raise ValueError("invalid instruction index")
        if method == "window":
            p = n / n.sum()
        elif method == "episode":
            p = np.full(len(n), 1 / len(n))
        elif method == "order":
            counts = Counter(labels)
            p = np.array([1 / (len(counts) * counts[k]) for k in labels])
        elif method == "segment_order":
            # Each segment gets equal mass, then each observed order in it, then each episode.
            cells = defaultdict(Counter)
            for g, k in zip(self.early, labels):
                cells[g][k] += 1
            p = np.array([1 / (len(cells) * len(cells[g]) * cells[g][k])
                          for g, k in zip(self.early, labels)])
        else:
            raise ValueError("unknown sampling method")
        self.mass = p / p.sum()
        self.per_start = self.mass / n

    def draw(self, count, seed):
        """With replacement. All valid start positions within a selected trajectory are equiprobable."""
        rng = np.random.Generator(np.random.PCG64(seed))
        ids = rng.choice(len(self.mass), size=count, p=self.mass)
        return ids, rng.integers(0, self.lengths[ids])


def _motion(episodes):
    # End-to-end translation over 250 ms, not accumulated path. Take the larger arm in mm.
    chunks = []
    for e in episodes:
        s = e.s
        if s.ndim != 2 or s.shape[1] != 28:
            raise ValueError("expected canonical state")
        d = [np.linalg.norm(s[STEPS:, j:j+3] - s[:-STEPS, j:j+3], axis=1) for j in (0, 7)]
        chunks.append(np.maximum(*d) * 1000)
    result = np.concatenate(chunks)
    if not np.isfinite(result).all():
        raise ValueError("non-finite displacement")
    return result


def _describe(x, p):
    # Left inverse of the empirical CDF. Repeated positions can share a distance.
    ix = x.argsort()
    return dict(mean_mm=float(np.sum(p * x)),
                p95_mm=float(x[ix[np.searchsorted(np.cumsum(p[ix]), 0.95)]]))


class _Gap:
    """Exact 1-D Wasserstein distance via the integral between weighted empirical CDFs."""

    def __init__(self, sim, real, real_mass):
        both = np.concatenate((sim, real))
        self.index = both.argsort()
        self.dx = np.diff(both[self.index])
        self.n = sim.size
        self.equal = self.cdf(real_mass)
        self.window = self.cdf(np.full(real.size, 1 / real.size))

    def cdf(self, mass):
        p = np.concatenate((np.zeros(self.n), mass))
        return np.cumsum(p[self.index])[:-1]

    def distance(self, sim_mass, by_window=False):
        support = np.zeros(len(self.index))
        support[:self.n] = sim_mass
        delta = np.cumsum(support[self.index])[:-1]
        delta -= self.window if by_window else self.equal
        return float(np.sum(np.abs(delta) * self.dx))


def _coverage(p, k):
    return float(np.sum(1 - (1 - p)**k))


def _summarize(plan, motion, gap):
    p, n = plan.mass, plan.lengths
    window_mass = np.repeat(plan.per_start, n)
    by_order = np.bincount(plan.orders, weights=p)
    starts = np.cumsum(n) - n
    runs = defaultdict(list)
    for seed in range(SEED, SEED + REPEATS):
        ids, t = plan.draw(BUDGET, seed)
        idx = starts[ids] + t
        empirical = np.bincount(idx, minlength=motion.size) / BUDGET
        runs["early_pct"].append(100 * plan.early[ids].mean())
        runs["episodes"].append(np.unique(ids).size)
        runs["windows"].append(np.count_nonzero(empirical))
        runs["w1_mm"].append(gap.distance(empirical))
        runs["orders_first32"].append(np.unique(plan.orders[ids[:32]]).size)
    # These percentiles describe sampler variation with fixed episodes in both domains.
    return dict(**_describe(motion, window_mass),
                early_pct=float(p[plan.early].sum() * 100),
                order_pct=(by_order * 100).tolist(),
                episode_ess=float(1 / np.sum(p**2)),
                window_ess=float(1 / np.sum(p**2 / n)),
                expected_episodes=_coverage(p, BUDGET),
                expected_orders_32=_coverage(by_order, 32),
                w1_mm=gap.distance(window_mass),
                w1_window_ref_mm=gap.distance(window_mass, by_window=True),
                draws={k: np.percentile(v, [5, 50, 95]).tolist() for k, v in runs.items()})


def _task(fit, reference):
    plans = {m: WindowSampler(fit, m) for m in METHODS}
    base = plans["episode"]
    if not base.early.any() or base.early.all():
        raise ValueError("one segment missing")
    labels = set(base.orders)
    if fit[0].task == "buttons" and labels != set(range(11)):
        raise ValueError("missing instruction in fit")
    n = _lengths(reference)
    real_mass = np.repeat(1 / (len(n) * n), n)
    sim, real = _motion(fit), _motion(reference)
    gap = _Gap(sim, real, real_mass)
    shared = set(base.orders[base.early]) & set(base.orders[~base.early])
    return dict(fit_episodes=len(fit), fit_windows=int(sim.size),
                real_check_episodes=len(reference), real_check_windows=int(real.size),
                orders=len(labels), shared_orders_between_segments=len(shared),
                real_check=_describe(real, real_mass),
                methods={k: _summarize(v, sim, gap) for k, v in plans.items()})


def run(episodes):
    tasks = {}
    for task in ("blocks", "fruit", "buttons"):
        fit = [e for e in episodes if e.task == task and e.domain == "new" and e.fold == "fit"]
        check = [e for e in episodes if e.task == task and e.domain == "real" and e.fold == "check"]
        tasks[task] = _task(fit, check)
    return dict(steps=STEPS, draws_per_task=BUDGET, repeats=REPEATS,
                first_seed=SEED, draws_percentiles=[5, 50, 95],
                metric="larger arm XYZ chord in mm per five transitions",
                reference="real check equal episodes, then equal starts; alternate equal starts globally",
                tasks=tasks)
