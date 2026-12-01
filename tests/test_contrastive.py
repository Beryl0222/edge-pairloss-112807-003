"""对照独立小矩阵与稠密参考，核对双向多正样本对比损失算子。"""
import math
import unittest

import numpy

import materials
import replay
from contrastive import (
    COMMITTABLE,
    DEPRECATED,
    MIXED,
    UNSEALED,
    ContrastiveOperator,
    SealedSourceError,
    ViewConflictError,
    WindowNotCommittableError,
    WorkspaceOverflowError,
    plan_blocks,
)


def dense_reference(views, aliases, exclusions, tau):
    """独立稠密对照：按定义直接两重循环，不做分块。"""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in aliases:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    gid = {vid: find(part) for vid, (mode, part, vec) in views.items()}
    unit, norm = {}, {}
    for vid, (mode, part, vec) in views.items():
        n = float(numpy.linalg.norm(vec))
        norm[vid] = n
        unit[vid] = numpy.asarray(vec, dtype=numpy.float64) / n if n > 0 else None
    participable = {vid for vid in views if unit[vid] is not None}
    forbidden = {frozenset(p) for p in exclusions}

    def candidates(a):
        return [c for c in participable
                if views[c][0] != views[a][0] and c != a
                and frozenset((a, c)) not in forbidden]

    valid, excluded, anchor_losses = [], {}, {}
    for vid in views:
        if vid not in participable:
            excluded[vid] = "不可对齐"
        elif not any(gid[c] == gid[vid] for c in candidates(vid)):
            excluded[vid] = "无正样本"
        else:
            valid.append(vid)
    grads = {vid: numpy.zeros_like(numpy.asarray(views[vid][2], dtype=numpy.float64))
             for vid in views}
    loss_sum = 0.0
    tau_sum = 0.0
    for a in valid:
        cands = candidates(a)
        pos = {c for c in cands if gid[c] == gid[a]}
        s = {c: float(unit[a] @ unit[c]) / tau for c in cands}
        mc = max(s.values())
        den = sum(math.exp(v - mc) for v in s.values())
        mp = max(s[c] for c in pos)
        num = sum(math.exp(s[c] - mp) for c in pos)
        anchor_losses[a] = (mc + math.log(den)) - (mp + math.log(num))
        loss_sum += anchor_losses[a]
        ga = numpy.zeros_like(unit[a])
        ws_sum = 0.0
        for c in cands:
            w = math.exp(s[c] - mc) / den - (math.exp(s[c] - mp) / num if c in pos else 0.0)
            ga += w * unit[c]
            ws_sum += w * s[c]
            gc = w * unit[a] / tau
            grads[c] += (gc - (gc @ unit[c]) * unit[c]) / norm[c]
        ga /= tau
        grads[a] += (ga - (ga @ unit[a]) * unit[a]) / norm[a]
        tau_sum += -ws_sum / tau
    n = len(valid)
    for vid in grads:
        grads[vid] /= n
    return {"loss": loss_sum / n, "grads": grads, "tau_grad": tau_sum / n,
            "valid": sorted(valid), "excluded": excluded, "anchor_losses": anchor_losses}


def make_operator(views, aliases, exclusions, tau, read_rows=4, scratch=1 << 16):
    op = ContrastiveOperator(read_rows=read_rows, scratch_bytes=scratch, temperature=tau)
    op.add_exclusions(exclusions)
    by_mode = {}
    for vid, (mode, part, vec) in views.items():
        by_mode.setdefault(mode, []).append((vid, part, vec))
    for mode, rows in by_mode.items():
        op.deliver([mode] * len(rows), [r[0] for r in rows], [r[1] for r in rows],
                   numpy.stack([numpy.asarray(r[2], dtype=numpy.float64) for r in rows]))
    for a, b in aliases:
        op.confirm_alias(a, b)
    for mode in by_mode:
        op.seal(mode)
    return op


def capture_views():
    """时间线实际读到的分片所交付的视角（d5 跨分片重传只取首次）。"""
    cap = materials.manifest()
    read_shards = {ev[1] for ev in cap["timeline"] if ev[0] == "read"}
    views = {}
    for vid, part, mode, shard, row in cap["observations"]:
        if shard not in read_shards or vid in views:
            continue
        views[vid] = (mode, part, numpy.asarray(materials.read(shard)[row],
                                                dtype=numpy.float64))
    return cap, views


class HandBuiltTest(unittest.TestCase):
    def test_hand_computed_loss(self):
        # a=p=[1,0]，q=[0,1]，τ=0.5：L_a = log(e²+1)−2，L_p = 0，均值为一半
        views = {"a": ("image", "P", numpy.array([1.0, 0.0])),
                 "p": ("depth", "P", numpy.array([1.0, 0.0])),
                 "q": ("depth", "Q", numpy.array([0.0, 1.0]))}
        op = make_operator(views, [], [], 0.5)
        part = op.export_window(1)
        expect = (math.log(math.exp(2.0) + 1.0) - 2.0) / 2
        self.assertAlmostEqual(part.loss, expect, places=12)
        self.assertEqual(set(part.valid_anchors), {"a", "p"})
        self.assertIn("无正样本", part.excluded["q"])

    def test_multiple_positive_views(self):
        views = {"a": ("image", "P", [0.2, 0.8, 0.1]),
                 "x": ("image", "Q", [0.5, 0.3, 0.4]),
                 "p1": ("depth", "P", [0.7, 0.1, 0.6]),
                 "p2": ("depth", "P", [0.1, 0.9, 0.3]),
                 "q": ("depth", "Q", [0.4, 0.4, 0.2])}
        op = make_operator(views, [], [], 0.08)
        part = op.export_window("w")
        ref = dense_reference(views, [], [], 0.08)
        self.assertEqual(set(part.valid_anchors), set(ref["valid"]))
        self.assertAlmostEqual(part.loss, ref["loss"], places=10)
        self.assertAlmostEqual(part.grad_temperature, ref["tau_grad"], places=9)
        for vid, g in ref["grads"].items():
            numpy.testing.assert_allclose(part.grad[views[vid][0]][vid], g,
                                          rtol=1e-9, atol=1e-11)
        # 同件的两个视角是两个相似度项：去掉 p2 损失必变
        fewer = {k: v for k, v in views.items() if k != "p2"}
        self.assertNotAlmostEqual(part.loss, dense_reference(fewer, [], [], 0.08)["loss"])

    def test_cross_shard_duplicate_and_conflict(self):
        op = ContrastiveOperator(read_rows=2, scratch_bytes=4096, temperature=0.1)
        op.deliver(["depth"], ["d1"], ["p1"], [[1.0, 2.0]])
        report = op.deliver(["depth"], ["d1"], ["p1"], [[1.0, 2.0]])
        self.assertEqual(report["accepted"], [])
        self.assertEqual(report["deduplicated"], ["d1"])
        with self.assertRaises(ViewConflictError):
            op.deliver(["depth"], ["d1"], ["p1"], [[1.0, 2.000001]])
        with self.assertRaises(ViewConflictError):
            op.deliver(["image"], ["d1"], ["p1"], [[1.0, 2.0]])
        # 跨分片重复交付与一次交付的数值完全一致
        views = {"i": ("image", "P", [0.3, 0.9]), "d1": ("depth", "P", [1.0, 2.0]),
                 "d2": ("depth", "Q", [0.5, 0.5])}
        once = make_operator(views, [], [], 0.1).export_window(1)
        twice_op = ContrastiveOperator(read_rows=2, scratch_bytes=4096, temperature=0.1)
        twice_op.deliver(["image"], ["i"], ["P"], [[0.3, 0.9]])
        twice_op.deliver(["depth", "depth"], ["d1", "d2"], ["P", "Q"],
                         [[1.0, 2.0], [0.5, 0.5]])
        twice_op.deliver(["depth"], ["d1"], ["P"], [[1.0, 2.0]])  # 重传去重
        twice_op.seal("image")
        twice_op.seal("depth")
        twice = twice_op.export_window(1)
        self.assertEqual(once.loss, twice.loss)
        self.assertEqual(once.digest, twice.digest)

    def test_no_positive_anchor_excluded_but_still_candidate(self):
        views = {"a": ("image", "P", [0.6, 0.8]),
                 "b": ("image", "R", [0.9, 0.1]),
                 "p": ("depth", "P", [0.7, 0.7]),
                 "z": ("depth", "P", [0.0, 0.0])}  # 零向量不可对齐
        op = make_operator(views, [], [], 0.2)
        part = op.export_window(1)
        self.assertEqual(set(part.valid_anchors), {"a", "p"})
        self.assertIn("无正样本", part.excluded["b"])
        self.assertIn("不可对齐", part.excluded["z"])
        numpy.testing.assert_array_equal(part.grad["depth"]["z"], numpy.zeros(2))
        ref = dense_reference(views, [], [], 0.2)
        self.assertAlmostEqual(part.loss, ref["loss"], places=12)
        # b 不是有效锚点但仍是 p 的候选：删掉 b 损失会变
        fewer = {k: v for k, v in views.items() if k != "b"}
        self.assertNotAlmostEqual(part.loss, dense_reference(fewer, [], [], 0.2)["loss"])
        # 无正样本锚点不以零损失计入：分母是 2 不是 4
        self.assertAlmostEqual(part.loss,
                               (ref["anchor_losses"]["a"] + ref["anchor_losses"]["p"]) / 2,
                               places=12)

    def test_low_temperature(self):
        views = {"a": ("image", "P", [0.3, 0.7, 0.2, 0.1]),
                 "b": ("image", "Q", [0.6, 0.1, 0.5, 0.4]),
                 "p1": ("depth", "P", [0.9, 0.2, 0.1, 0.3]),
                 "p2": ("depth", "P", [0.2, 0.5, 0.8, 0.1]),
                 "q": ("depth", "Q", [0.4, 0.6, 0.2, 0.7])}
        tau = float(materials.read("temperature")[1])  # 0.0006
        self.assertLess(tau, 0.001)
        op = make_operator(views, [], [], tau)
        part = op.export_window(1)
        ref = dense_reference(views, [], [], tau)
        self.assertTrue(math.isfinite(part.loss))
        self.assertTrue(math.isfinite(part.grad_temperature))
        self.assertAlmostEqual(part.loss, ref["loss"], places=8)
        self.assertAlmostEqual(part.grad_temperature, ref["tau_grad"], places=4)
        for vid, g in ref["grads"].items():
            self.assertTrue(numpy.isfinite(part.grad[views[vid][0]][vid]).all())
            numpy.testing.assert_allclose(part.grad[views[vid][0]][vid], g,
                                          rtol=1e-6, atol=1e-8)

    def test_finite_difference(self):
        rng = numpy.random.default_rng(7)
        dim = 4
        views = {"a": ("image", "P", rng.normal(size=dim)),
                 "b": ("image", "Q", rng.normal(size=dim)),
                 "c": ("image", "R", rng.normal(size=dim)),
                 "p": ("depth", "P", rng.normal(size=dim)),
                 "q": ("depth", "Q", rng.normal(size=dim)),
                 "r": ("depth", "S", rng.normal(size=dim)),
                 "s": ("depth", "P", rng.normal(size=dim))}
        exclusions = [("b", "r")]
        tau = 0.5
        eps = 1e-6

        def loss_of(views2, tau2):
            return make_operator(views2, [], exclusions, tau2).export_window("w").loss

        part = make_operator(views, [], exclusions, tau).export_window("w")
        for vid in ("a", "p", "c"):
            for j in range(dim):
                plus = {k: (m, pp, numpy.array(v)) for k, (m, pp, v) in views.items()}
                minus = {k: (m, pp, numpy.array(v)) for k, (m, pp, v) in views.items()}
                plus[vid][2][j] += eps
                minus[vid][2][j] -= eps
                fd = (loss_of(plus, tau) - loss_of(minus, tau)) / (2 * eps)
                self.assertAlmostEqual(fd, part.grad[views[vid][0]][vid][j], delta=1e-5)
        fd_tau = (loss_of(views, tau + eps) - loss_of(views, tau - eps)) / (2 * eps)
        self.assertAlmostEqual(fd_tau, part.grad_temperature, delta=1e-5)

    def test_temperature_must_be_positive(self):
        with self.assertRaises(ValueError):
            ContrastiveOperator(read_rows=1, scratch_bytes=1024, temperature=0.0)
        with self.assertRaises(ValueError):
            ContrastiveOperator(read_rows=1, scratch_bytes=1024, temperature=-0.1)

    def test_sealed_source_rejects_deliver(self):
        op = ContrastiveOperator(read_rows=2, scratch_bytes=4096, temperature=0.1)
        op.deliver(["image"], ["i"], ["P"], [[1.0, 0.0]])
        op.seal("image")
        with self.assertRaises(SealedSourceError):
            op.deliver(["image"], ["j"], ["P"], [[0.0, 1.0]])


class CaptureTraceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.outcome = replay.run_trace(log=lambda *_: None)
        cls.op = cls.outcome["operator"]
        cls.cap, cls.views = capture_views()
        cls.ref = dense_reference(cls.views, [cls.cap["delta_alias"]],
                                  cls.cap["exclude"], 0.08)

    def test_offer_before_seal_is_trial(self):
        offer = self.outcome["offers"][4]
        self.assertFalse(offer.sealed)
        self.assertIsNone(offer.denominator)
        self.assertEqual(offer.anchor_count, 4)  # 别名前有效锚点 i1,i2,d2,d3
        self.assertEqual(offer.version, 0)
        self.assertEqual(offer.anchors, ("i1",))
        self.assertIsNotNone(offer.loss)

    def test_stale_window_rejected_with_basis(self):
        reject = self.outcome["rejects"][4]
        self.assertEqual(reject.state, UNSEALED)
        text = "；".join(reject.basis)
        self.assertIn("未结批", text)
        self.assertIn("失效", text)      # 别名更名，旧引用弃用
        self.assertIn("缺少锚点", text)  # 上游未合并完整窗口
        with self.assertRaises(WindowNotCommittableError):
            self.op.commit(4)

    def test_sealed_window_commits_with_fixed_denominator(self):
        receipt = self.outcome["commits"][5]
        self.assertEqual(receipt.denominator, 5)  # i1,i2,d1,d2,d3
        self.assertEqual(set(receipt.anchors), {"i1", "i2", "d1", "d2", "d3"})
        self.assertEqual(receipt.version, 1)
        self.assertAlmostEqual(receipt.loss, self.ref["loss"], places=9)
        self.assertAlmostEqual(receipt.grad_temperature, self.ref["tau_grad"], places=8)
        for vid, g in self.ref["grads"].items():
            numpy.testing.assert_allclose(receipt.grad[self.views[vid][0]][vid], g,
                                          rtol=1e-8, atol=1e-10)

    def test_cross_shard_duplicate_counts_once(self):
        # d5 在 dep_b 与 dep_retry 各出现一次，只贡献一次
        self.assertEqual(self.op.progress()["depth"]["views"], 5)
        again = self.op.export_window(90)
        self.assertEqual(again.loss, self.outcome["commits"][5].loss)

    def test_partial_window_merge_matches_full(self):
        op = make_operator(self.views, [self.cap["delta_alias"]], self.cap["exclude"],
                           0.08, read_rows=3, scratch=576)
        p1 = op.export_window(8, anchors=["i1", "i2", "d1"])
        p2 = op.export_window(8, anchors=["d2", "d3"])
        self.assertEqual(op.window_status(8).state, COMMITTABLE)
        receipt = op.commit(8)
        op.export_window(9)
        full = op.commit(9)
        self.assertAlmostEqual(receipt.loss, full.loss, places=12)
        self.assertAlmostEqual(p1.loss + p2.loss, receipt.loss, places=12)
        for m in ("image", "depth"):
            for vid in receipt.grad[m]:
                numpy.testing.assert_allclose(receipt.grad[m][vid], full.grad[m][vid],
                                              rtol=1e-10, atol=1e-12)
        # 未请求锚点的上游量为零，仍保留封批时全局归约分母
        only = op.export_window(10, anchors=["i1"])
        self.assertEqual(tuple(only.anchor_losses), ("i1",))
        numpy.testing.assert_array_equal(only.grad["image"]["i2"], numpy.zeros(6))
        self.assertAlmostEqual(only.loss, self.ref["anchor_losses"]["i1"] / 5, places=12)

    def test_mixed_versions_cannot_assemble(self):
        op = make_operator(self.views, [self.cap["delta_alias"]], self.cap["exclude"], 0.08)
        op.export_window(7, anchors=["i1", "i2", "d1"])
        op.confirm_alias("p5", "p50")  # 更名到达时窗口只导出一部分
        op.export_window(7, anchors=["d2", "d3"])
        status = op.window_status(7)
        self.assertEqual(status.state, MIXED)
        text = "；".join(status.basis)
        self.assertIn("不一致", text)
        self.assertIn("失效", text)
        with self.assertRaises(WindowNotCommittableError):
            op.commit(7)

    def test_late_alias_cannot_rewrite_committed(self):
        op = self.op
        before = self.outcome["commits"][5]
        op.confirm_alias("p5", "p50")  # 确认封批后迟来的别名
        after = op.committed(5)
        self.assertIs(after, before)
        self.assertEqual(after.digest, before.digest)
        self.assertEqual(op.window_status(4).state, UNSEALED)
        with self.assertRaises(WindowNotCommittableError):
            op.commit(4)
        part6 = op.export_window(6)
        self.assertEqual(part6.version, 2)
        self.assertEqual(part6.denominator, 7)  # i3,d5 因新等价关系成为有效锚点
        receipt6 = op.commit(6)
        self.assertEqual(receipt6.denominator, 7)
        self.assertNotEqual(receipt6.digest, before.digest)


class BlockedKernelTest(unittest.TestCase):
    def test_read_block_and_workspace_limits(self):
        cap, views = capture_views()
        op = make_operator(views, [cap["delta_alias"]], cap["exclude"], 0.08,
                           read_rows=3, scratch=576)
        op.export_window(1)
        self.assertLessEqual(op.last_reader.max_rows, 3)
        self.assertLessEqual(op.last_workspace.peak, 576)
        self.assertEqual(plan_blocks(3, 6, 576), (2, 1))
        with self.assertRaises(WorkspaceOverflowError):
            make_operator(views, [cap["delta_alias"]], cap["exclude"], 0.08,
                          read_rows=3, scratch=200).export_window(1)

    def test_large_matrix_matches_dense_reference(self):
        rng = numpy.random.default_rng(11)
        dim = 16
        parts = [f"p{i}" for i in range(40)]
        views = {}
        for i in range(120):
            views[f"i{i}"] = ("image", parts[rng.integers(40)], rng.normal(size=dim))
        for i in range(100):
            views[f"d{i}"] = ("depth", parts[rng.integers(40)], rng.normal(size=dim))
        views["d0"] = ("depth", "p0", numpy.zeros(dim))  # 不可对齐
        aliases = [("p1", "p2")]
        exclusions = [("i3", "d4"), ("i7", "d9")]
        op = make_operator(views, aliases, exclusions, 0.08,
                           read_rows=8, scratch=1 << 15)
        part = op.export_window("big")
        ref = dense_reference(views, aliases, exclusions, 0.08)
        self.assertEqual(set(part.valid_anchors), set(ref["valid"]))
        self.assertAlmostEqual(part.loss, ref["loss"], places=8)
        self.assertAlmostEqual(part.grad_temperature, ref["tau_grad"], places=6)
        for vid in ref["valid"]:
            numpy.testing.assert_allclose(part.grad[views[vid][0]][vid], ref["grads"][vid],
                                          rtol=1e-7, atol=1e-9)
        self.assertLessEqual(op.last_reader.max_rows, 8)
        self.assertLessEqual(op.last_workspace.peak, 1 << 15)


if __name__ == "__main__":
    unittest.main()
