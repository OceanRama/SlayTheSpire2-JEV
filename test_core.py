import unittest
from ranker import class_targets, rows


class Tests(unittest.TestCase):
    def test_panel_accounting(self):
        from benchmarks import check_attempt

        row = dict(p_outcome="unresolved", p_stop="over_limit", p_floor="38",
                   p_boss_entries="2", p_boss_kills="2", p_actions="477")
        self.assertEqual(check_attempt(row, "p"), ("unresolved", 2, 477))
        for change in [{"p_outcome": "death"}, {"p_stop": "terminal"},
                       {"p_stop": "terminal", "p_outcome": "win"}, {"p_boss_entries": "1"}]:
            with self.assertRaises(ValueError):
                check_attempt({**row, **change}, "p")

    def test_benchmark_drift(self):
        from unittest.mock import patch
        import benchmarks

        benchmarks.verify_table()
        changed = benchmarks.table().replace("28,800", "28,801")
        with patch.object(benchmarks, "table", return_value=changed):
            with self.assertRaises(ValueError):
                benchmarks.verify_table()

    def test_merge(self):
        self.assertEqual(class_targets([[0, 2], [1]], [.25, .5, .25]), [.5, .5])
        with self.assertRaises(ValueError):
            class_targets([[0, 1], [1]], [.1, .2, .7])

    def test_shared_gradient(self):
        import torch
        from prefix9b import _BranchState9B

        cache = _BranchState9B(0, 3)
        k = torch.ones(1, 2, 4, 8, requires_grad=True)
        cache.update(k, k, 0)
        cache.continuing = True
        s = torch.zeros(3, 2, 2, 8)
        keys, _ = cache.update(s, s, 0)
        self.assertEqual(tuple(keys.shape), (3, 2, 6, 8))
        keys.sum().backward()
        torch.testing.assert_close(k.grad, torch.full_like(k, 3.))

    def test_tiling(self):
        import torch
        from distill import backward, loss

        for obj in ["full", "committed_smith"]:
            r = next(x for x in rows("pilot") if x["objective"] == obj)
            z = torch.linspace(-1, 1, len(r["target"]), requires_grad=True)
            direct = loss(z, r) * r["weight"] / 4
            direct.backward()
            expected = z.grad.clone()
            if obj == "committed_smith":
                self.assertEqual(expected[r["classes"].index(r["banned_rows"])].item(), 0)
            for width in [1, 3, len(z)]:
                z.grad = None
                value = backward(r, lambda a,b: z[a:b], width)
                self.assertAlmostEqual(value, direct.item(), places=6)
                torch.testing.assert_close(expected, z.grad)


if __name__ == "__main__":
    unittest.main()
