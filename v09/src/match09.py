"""Right-arm coverage with bounded reuse of simulation training points."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from support08 import _sample, _EPS, _RADIUS, _ROT_SCALE2


def _edges(pool, query):
    """V0.8 motion gate as a sparse adjacency matrix, plus its nearest matches."""
    p = query["p"]
    tree = cKDTree(pool["p"])
    nearest = np.full(len(p), -1, dtype=np.int32)
    counts = np.zeros(len(p), dtype=np.int64)
    rows = []
    for start in range(0, len(p), 32):
        neighbours = tree.query_ball_point(p[start:start+32], _RADIUS*(1+_EPS),
                                           workers=1, return_sorted=True)
        for i, candidates in enumerate(neighbours, start):
            if not candidates:
                continue
            j = np.asarray(candidates)
            dots = np.einsum("ij,j->i", pool["rot"][j], query["rot"][i])
            angle = np.maximum(0., 1.-dots**2)/_ROT_SCALE2
            ok = (angle <= 1.+2*_EPS) & (pool["moving"][j] == query["moving"][i])
            if query["moving"][i]:
                cosine = np.einsum("ij,j->i", pool["unit"][j], query["unit"][i])
                ok &= cosine >= .5-_EPS
            if not ok.any():
                continue
            j = j[ok].astype(np.int32)
            delta = pool["p"][j]-p[i]
            cost = np.einsum("ij,ij->i", delta, delta)/_RADIUS**2+angle[ok]
            if query["moving"][i]:
                cost += 2.*(1.-np.minimum(1., cosine[ok]))
            nearest[i] = j[cost.argmin()]
            # Each training index occurs once, in ascending sample order.
            rows.append(j)
            counts[i] = len(j)
    indices = np.concatenate(rows) if rows else np.empty(0, np.int32)
    ptr = np.r_[0, np.cumsum(counts)]
    graph = csr_matrix((np.ones(len(indices), np.int8), indices, ptr),
                       shape=(len(p), len(pool["p"])))
    return graph, nearest


def _limited(graph, cap):
    """Maximum cardinality, with one node per training-point slot.

    Keep the original query order and ascending training-point/slot order.
    This is one optimal assignment for total hits, not a cost optimum or a
    separate optimization of each subgroup. A point is one sampled window.
    """
    if cap not in (1, 5):
        raise ValueError("expected capacity 1 or 5")
    if not graph.has_canonical_format:
        graph = graph.copy()
        graph.sum_duplicates()
    if graph.nnz == 0:
        return np.full(graph.shape[0], -1, dtype=np.int32)
    if cap > 1:
        if cap*max(graph.nnz, graph.shape[1]) >= np.iinfo(np.int32).max:
            raise ValueError("expanded graph exceeds index range")
        idx = np.repeat(graph.indices, cap)
        idx *= cap
        idx.reshape(-1, cap)[:] += np.arange(cap, dtype=idx.dtype)
        graph = csr_matrix((np.ones(len(idx), np.int8), idx, cap*graph.indptr),
                           shape=(graph.shape[0], cap*graph.shape[1]))
    matched = maximum_bipartite_matching(graph, perm_type="column")
    # Unmatched queries stay -1 under floor division.
    return matched//cap


def _row(matched, mask):
    j = matched[mask & (matched >= 0)]
    count = np.unique(j, return_counts=True)[1]
    total = int(mask.sum())
    return dict(total=total, n=len(j), pct=100*len(j)/total if total else None,
                distinct=len(count), max_reuse=int(count.max()) if len(count) else 0)


def coverage(fit, z, domain, chains):
    """Return original V0.5 window indices, sampled masks and aggregate counts.

    Fit is the simulation training group. Solve each capacity once across
    the entire query group before slicing by past motion. Only current and
    previous observations enter the graph. No forecast or label is needed.
    """
    if domain not in ("new", "real"):
        raise ValueError("unknown domain")
    chain = chains["right_arm"]
    pool = _sample(fit, chain, True)
    query = _sample(z, chain, domain == "new")
    graph, nearest = _edges(pool, query)
    moving = query["moving"]
    groups = dict(all=np.ones_like(moving), still=~moving, moving=moving, fast=query["fast"])
    masks = groups.copy()
    summary = dict(samples=query["count"], pool_samples=pool["count"], pool=len(pool["ix"]),
                   episodes=len(z["sizes"]), n=len(moving), edges=int(graph.nnz))
    for name, prefix, cap in (("unlimited", "", None), ("cap5", "cap5_", 5),
                              ("cap1", "unique_", 1)):
        matched = nearest if cap is None else _limited(graph, cap)
        hit = matched >= 0
        if np.any(hit & (nearest < 0)):
            raise ValueError("match without eligible neighbour")
        masks[prefix+"hit"] = hit
        masks[prefix+"miss"] = ~hit
        stats = {g: _row(matched, mask) for g, mask in groups.items()}
        if cap and stats["all"]["max_reuse"] > cap:
            raise ValueError("training point capacity exceeded")
        summary[name] = stats
    for group in ("moving", "still"):
        for outcome in ("hit", "miss"):
            masks[group+"_"+outcome] = masks[group] & masks[outcome]
    if not summary["cap1"]["all"]["n"] <= summary["cap5"]["all"]["n"] <= summary["unlimited"]["all"]["n"]:
        raise ValueError("inconsistent cardinality")
    return query["ix"], masks, summary
