import unittest
from unittest.mock import patch
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation
from match09 import _edges, _limited, coverage
from support08 import _matches


def _points(mm, angles, vectors, fast=None):
    n = len(mm)
    u = np.asarray(vectors, float)
    return dict(ix=np.arange(n)*2+1, count=n,
                p=np.column_stack([np.asarray(mm)*.001, np.zeros((n, 2))]),
                rot=Rotation.from_euler("z", np.asarray(angles)[:, None], degrees=True).as_quat(),
                moving=np.linalg.norm(u, axis=1) > 0, unit=u,
                fast=np.zeros(n, bool) if fast is None else np.asarray(fast, bool))


class MatchTest(unittest.TestCase):
    def test_v08_gate_and_boundaries(self):
        zero, x, y = [0, 0, 0], [1, 0, 0], [0, 1, 0]
        sixty = [.5, np.sqrt(.75), 0]
        pool = _points([0, 0, 0, 10], [0, 0, 0, 0], [zero, x, x, y])
        query = _points([25, 25.01, 0, 0, 0, 0], [15, 0, 15.01, 0, 0, 0],
                        [zero, zero, zero, sixty, x, y])
        graph, nearest = _edges(pool, query)
        np.testing.assert_array_equal(nearest, _matches(pool, query)["motion"])
        np.testing.assert_array_equal(nearest, [0, -1, -1, 3, 1, 3])
        np.testing.assert_array_equal(graph.getnnz(axis=1), [1, 0, 0, 3, 2, 1])
        self.assertTrue(graph.has_canonical_format)

    def test_augmenting_path_and_duplicate_edges(self):
        # Greedy in training-index order would strand the second query.
        graph = csr_matrix((np.ones(5), [1, 0, 1, 0, 0], [0, 3, 5, 5]), shape=(3, 2))
        np.testing.assert_array_equal(_limited(graph, 1), [1, 0, -1])
        for cap in (1, 5):
            result = _limited(graph, cap)
            np.testing.assert_array_equal(_limited(graph, cap), result)
            self.assertEqual(int((result >= 0).sum()), 2)
        np.testing.assert_array_equal(_limited(csr_matrix((3, 1)), 5), [-1, -1, -1])
        with self.assertRaises(ValueError):
            _limited(graph, 0)

    def test_small_graph_against_exhaustive(self):
        rng = np.random.default_rng(7)
        for _ in range(10):
            adj = rng.random((7, 3)) < .4
            for cap in (1, 5):
                def search(i, counts):
                    if i == len(adj):
                        return 0
                    best = search(i+1, counts)
                    for j in np.flatnonzero(adj[i]):
                        if counts[j] < cap:
                            counts[j] += 1
                            best = max(best, 1+search(i+1, counts))
                            counts[j] -= 1
                    return best
                result = _limited(csr_matrix(adj), cap)
                rows = np.flatnonzero(result >= 0)
                self.assertTrue(adj[rows, result[rows]].all())
                self.assertEqual(len(rows), search(0, [0]*3))
                self.assertTrue((np.bincount(result[rows]) <= cap).all())

    def test_capacity_shared_across_subgroups(self):
        zero, x = [0, 0, 0], [1, 0, 0]
        pool = _points([0, 0], [0, 0], [x, zero])
        query = _points([0]*7+[50], [0]*8, [x]*6+[zero, zero], [0]*3+[1]*3+[0, 0])
        with patch("match09._sample", side_effect=[pool, query]):
            ix, masks, rec = coverage({}, {"sizes": [18]}, "real", {"right_arm": None})
        np.testing.assert_array_equal(ix, query["ix"])
        self.assertEqual(rec["edges"], 7)
        for key, n in (("unlimited", 6), ("cap5", 5), ("cap1", 1)):
            self.assertEqual(rec[key]["all"], dict(total=8, n=n+1, pct=100*(n+1)/8,
                                                   distinct=2, max_reuse=n))
            self.assertEqual(rec[key]["moving"]["n"], n)
            self.assertLessEqual(rec[key]["fast"]["n"], n)
        for prefix in ("", "unique_", "cap5_"):
            self.assertTrue(np.all(masks[prefix+"hit"] ^ masks[prefix+"miss"]))
        self.assertEqual(int(masks["moving_hit"].sum()), 6)
        self.assertEqual(int(masks["still_miss"].sum()), 1)

    def test_empty_subgroup(self):
        pool = _points([30], [0], [[0, 0, 0]])
        query = _points([0], [0], [[0, 0, 0]])
        with patch("match09._sample", side_effect=[pool, query]):
            _, masks, rec = coverage({}, {"sizes": [3]}, "new", {"right_arm": None})
        self.assertFalse(masks["hit"].any())
        self.assertIsNone(rec["cap5"]["moving"]["pct"])
        self.assertEqual(rec["cap1"]["all"]["max_reuse"], 0)
        with self.assertRaises(ValueError):
            coverage({}, {}, "invalid", {})
