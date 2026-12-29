"""Fixed-origin XYZ interpolation and switch diagnostics on the V0.5 grid."""
import numpy as np

_H = np.array([1, 5, 10, 20])
# Evaluate the four piecewise-linear basis functions once.
_BASIS = np.column_stack([np.interp(np.arange(1, 21), _H, e) for e in np.eye(4)])


def _sum_mm(err):
    """Sum the larger-arm XYZ distance over starts, separately at each horizon."""
    sq = np.einsum("...i,...i->...", err, err)
    return 1000. * np.sqrt(sq.max(axis=-1)).sum(axis=0)


def dense(z, pred, cv):
    """Return per-episode errors for one forecast issued at each eligible start.

    Inputs are unscaled [N,56] displacements in V0.5 order. Only the first N_i-19
    starts of a cached episode of length N_i have all 20 one-step labels available.
    Return retained episodes in order, skipping shorter episodes. Curves cover
    h=1..20. Kinks measure the XYZ error of centered second differences at h=1,5
    in mm, without converting to acceleration. No feedback or online replanning.
    """
    sizes = np.asarray(z["sizes"])
    if sizes.ndim != 1 or sizes.dtype.kind not in "iu" or not sizes.size or (sizes < 1).any():
        raise ValueError("positive integer episode sizes required")
    count = sum(map(int, sizes))
    fields = []
    for value in (z["y"], pred, cv):
        a = np.asarray(value)
        if a.shape != (count, 56) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
            raise ValueError("expected finite [sum(sizes),56] displacements")
        fields.append(a.reshape(count, 4, 2, 7)[..., :3])
    y, p, v = fields
    n = int((sizes >= 20).sum())
    result = {name: dict(curve=np.zeros((n, 20)), kink=np.zeros((n, 2)))
              for name in ("model", "cv", "hard", "blend")}
    row = windows = end = 0
    for size in map(int, sizes):
        start, end = end, end+size
        eligible = size-19
        if eligible <= 0:
            continue
        for lo in range(start, end-19, 2048):
            hi = min(lo+2048, end-19)
            one = np.lib.stride_tricks.sliding_window_view(y[lo:hi+19, 0], 20, axis=0)
            truth = np.cumsum(np.moveaxis(one, -1, 1), axis=1, dtype=np.float64)
            if not np.allclose(truth[:, _H-1], y[lo:hi], atol=2e-7, rtol=2e-6):
                raise ValueError("inconsistent dense and anchor labels")
            model, speed = (f[lo:hi].astype(np.float64) for f in (p, v))
            hard = model.copy()
            hard[:, 0] = speed[:, 0]
            blend = hard.copy()
            blend[:, 1] = .5*(model[:, 1] + speed[:, 1])
            for name, knots in (("model", model), ("cv", speed), ("hard", hard), ("blend", blend)):
                error = (_BASIS @ knots.reshape(-1, 4, 6)).reshape(-1, 20, 2, 3) - truth
                result[name]["curve"][row] += _sum_mm(error)
                # At h=0 both displacements are zero. Difference the signed
                # residual vectors before taking distances or selecting an arm.
                jump = np.stack([error[:, 1] - 2*error[:, 0],
                                 error[:, 5] - 2*error[:, 4] + error[:, 3]], axis=1)
                result[name]["kink"][row] += _sum_mm(jump)
        for stats in result.values():
            stats["curve"][row] /= eligible
            stats["kink"][row] /= eligible
        row += 1
        windows += eligible
    return dict(n=n, windows=windows, skipped=len(sizes)-n, methods=result)
