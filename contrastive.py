"""双向多正样本对比损失算子：微批接收、分块计算、窗口提交协议。

训练端反复接收微批（模态、物件、视角、向量），在来源密封与等价版本确定的
基线上导出损失与梯度；训练器据此判断一批梯度能否提交。

约定
----
- 相似度 = 单位向量点积 / 正温度；质量 = 相似度的指数。
- 锚点 a 的候选 = 另一模态可参与（非零向量）的视角，明确排除与锚点同视角、
  禁配（无向视角对）与不可对齐（零向量）的样本。
- 锚点 a 的正样本 = 候选中与 a 同件（按批次固定的等价闭包）的视角；
  同件的多个视角各占一个相似度项。
- 锚点损失 L_a = log Σ_{候选} 质量 − log Σ_{正样本} 质量（正样本质量相对全部
  可参与候选质量归一）；总损失 = 有效锚点的均值，分母在封批时固定。
- 有效锚点 = 可参与且有正样本的锚点；无正样本的封批锚点明确排除，
  不以零损失计入有效锚点均值。
- 两路来源（默认 image/depth）都密封后才有可确认梯度；此前的导出只是试算，
  分母记为未定。确认封批后到达的别名（更名）不能改写已提交梯度，
  但会让已导出未确认的窗口可识别地失效（弃用）。
- 梯度按逻辑视角归属；窗口可以分部分导出（未请求锚点的上游量为零，
  仍保留封批时全局归约分母），但只有上游合并出完整、同版本、同分母的
  窗口时才可提交。
- 大嵌入矩阵：相似度与梯度按读块（read_rows）分块计算，命名工作区缓冲
  不超过 scratch_bytes；解释器临时量不超过一个读块行。
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy

_NEG = -1.0e300  # 不可达相似度（被排除项），取指数后精确为 0

# 窗口状态
UNKNOWN = "unknown"            # 窗口不存在
UNSEALED = "unsealed"          # 未结批：含密封前导出的试算部分
MIXED = "mixed"                # 部分之间等价版本或分母不一致
DEPRECATED = "deprecated"      # 弃用：等价关系已更新，旧引用失效
INCOMPLETE = "incomplete"      # 上游未合并完整窗口
COMMITTABLE = "committable"    # 可提交
COMMITTED = "committed"        # 已提交


class ViewConflictError(ValueError):
    """同一视角的重传与首次成功接纳的内容不一致。"""


class SealedSourceError(ValueError):
    """来源已密封，拒绝再接收微批。"""


class WorkspaceOverflowError(RuntimeError):
    """读块/工作区上限不足以容纳最小分块。"""


class WindowNotCommittableError(RuntimeError):
    """提交被拒绝；status 给出未结批、弃用等依据。"""

    def __init__(self, status):
        self.status = status
        super().__init__(
            f"窗口 {status.window} 不可提交（{status.state}）：{'；'.join(status.basis)}")


class Workspace:
    """命名缓冲记账：跟踪算子分配的全部分块缓冲的峰值字节数。"""

    def __init__(self, limit_bytes):
        self.limit = int(limit_bytes)
        self.used = 0
        self.peak = 0
        self._buffers = {}

    def alloc(self, name, shape, dtype="float64"):
        if name in self._buffers:
            raise RuntimeError(f"工作区缓冲重名 {name}")
        buf = numpy.zeros(shape, dtype=dtype)
        self.used += buf.nbytes
        self.peak = max(self.peak, self.used)
        if self.used > self.limit:
            raise WorkspaceOverflowError(
                f"工作区超限：{self.used} > {self.limit}（分配 {name} {buf.shape} 时）")
        self._buffers[name] = buf
        return buf

    def free(self, name):
        self.used -= self._buffers.pop(name).nbytes


class BlockReader:
    """按读块上限读取嵌入行；记录最大块行数供调用方核对。"""

    def __init__(self, store, read_rows):
        self._store = store
        self.read_rows = int(read_rows)
        self.max_rows = 0
        self.blocks = 0

    def read(self, view_ids, out):
        if len(view_ids) > self.read_rows:
            raise ValueError(f"读块超限：{len(view_ids)} > {self.read_rows}")
        self.max_rows = max(self.max_rows, len(view_ids))
        self.blocks += 1
        numpy.stack([self._store[v] for v in view_ids], out=out)
        return out


def _pass1_bytes(r, k, d):
    # U, na, acc(r,5), vt, ws | B, nb, S, W1 | M, P（布尔）
    return 8 * (r * d + 8 * r + k * d + k + 2 * r * k) + 2 * r * k


def _pass2_bytes(r, k, d):
    # U, na, acc(r,5), vt | G, Tc | B, nb, S, E, T1, H, MT | M, P（布尔）
    return 8 * (3 * r * d + 8 * r + 2 * k * d + k + 3 * r * k) + 2 * r * k


def plan_blocks(read_rows, dim, budget_bytes):
    """在给定读块与工作区上限内选择（锚点块行数, 候选块行数）。"""
    best = None
    for r in range(1, read_rows + 1):
        for k in range(1, read_rows + 1):
            need = max(_pass1_bytes(r, k, dim), _pass2_bytes(r, k, dim))
            if need <= budget_bytes:
                key = (r * k, r)
                if best is None or key > best[0]:
                    best = (key, (r, k))
    if best is None:
        raise WorkspaceOverflowError(
            f"工作区上限 {budget_bytes} 字节装不下最小分块（1×1，维度 {dim}，"
            f"至少 {max(_pass1_bytes(1, 1, dim), _pass2_bytes(1, 1, dim))} 字节）")
    return best[1]


def _chunks(ids, n):
    for i in range(0, len(ids), n):
        yield ids[i:i + n]


def _masks(ablock, cblock, gid, forbidden_of, adm, pos):
    """逐对计算可参与（非禁配、非锚点同视角）与同件掩码。"""
    for i, a in enumerate(ablock):
        fa = forbidden_of.get(a, ())
        ga = gid[a]
        for j, c in enumerate(cblock):
            ok = c != a and c not in fa
            adm[i, j] = ok
            pos[i, j] = ok and gid[c] == ga


def _side_gradients(*, anchor_ids, cand_ids, dim, store, reader, gid, forbidden_of,
                    tau, denominator, block_rows, cand_rows, ws,
                    grad_anchor, grad_cand):
    """一侧锚点的损失与两侧嵌入、温度梯度（分块两遍扫描）。

    第一遍在线归约每个锚点的候选分母、正样本分子与正样本 Σq·s；
    第二遍重算相似度并累积锚点/候选嵌入梯度。所有归约先做最大值平移，
    温度再低也不会溢出。
    """
    anchor_losses = {}
    tau_part = 0.0
    for ablock in _chunks(anchor_ids, block_rows):
        r = len(ablock)
        U = ws.alloc("U", (r, dim))
        na = ws.alloc("na", r)
        acc = ws.alloc("acc", (r, 5))
        vt = ws.alloc("vt", r)
        wsum = ws.alloc("ws", r)
        try:
            reader.read(ablock, out=U)
            na[...] = numpy.linalg.norm(U, axis=1)
            U /= na[:, None]
            acc[:] = 0.0
            acc[:, 0] = _NEG  # m_c：候选最大值
            acc[:, 2] = _NEG  # m_p：正样本最大值
            # —— 第一遍：分母/分子/正样本 Σq·s 的在线归约 ——
            for cblock in _chunks(cand_ids, cand_rows):
                k = len(cblock)
                B = ws.alloc("B", (k, dim))
                nb = ws.alloc("nb", k)
                S = ws.alloc("S", (r, k))
                W1 = ws.alloc("W1", (r, k))
                M = ws.alloc("M", (r, k), bool)
                P = ws.alloc("P", (r, k), bool)
                try:
                    reader.read(cblock, out=B)
                    nb[...] = numpy.linalg.norm(B, axis=1)
                    B /= nb[:, None]
                    _masks(ablock, cblock, gid, forbidden_of, M, P)
                    numpy.matmul(U, B.T, out=S)
                    S /= tau
                    S[~M] = _NEG
                    # 正样本归约（先算，S 尚未被覆盖）
                    W1[...] = S
                    W1[~P] = _NEG
                    numpy.max(W1, axis=1, out=vt)
                    numpy.maximum(acc[:, 2], vt, out=wsum)
                    vt[...] = acc[:, 2]
                    vt -= wsum
                    numpy.exp(vt, out=vt)          # e^{旧mp−新mp}
                    acc[:, 3] *= vt
                    acc[:, 4] *= vt
                    W1 -= wsum[:, None]
                    numpy.exp(W1, out=W1)
                    W1[~P] = 0.0                   # 尚未见正样本时 NEG−NEG 会假阳性
                    numpy.sum(W1, axis=1, out=vt)
                    acc[:, 3] += vt                # Ñ = Σ_P e^{s−mp}
                    W1 *= S                        # 非正样本处为 0
                    numpy.sum(W1, axis=1, out=vt)
                    acc[:, 4] += vt                # Š_p = Σ_P e^{s−mp}·s
                    acc[:, 2] = wsum
                    # 候选归约（S 可被覆盖）
                    numpy.max(S, axis=1, out=vt)
                    numpy.maximum(acc[:, 0], vt, out=wsum)
                    vt[...] = acc[:, 0]
                    vt -= wsum
                    numpy.exp(vt, out=vt)          # e^{旧mc−新mc}
                    acc[:, 1] *= vt
                    S -= wsum[:, None]
                    numpy.exp(S, out=S)
                    S[~M] = 0.0
                    numpy.sum(S, axis=1, out=vt)
                    acc[:, 1] += vt                # D̃ = Σ_C e^{s−mc}
                    acc[:, 0] = wsum
                finally:
                    for name in ("B", "nb", "S", "W1", "M", "P"):
                        ws.free(name)
            ws.free("ws")
            # —— 第二遍：重算相似度，累积两侧嵌入梯度与温度量 ——
            G = ws.alloc("G", (r, dim))
            Tc = ws.alloc("Tc", r)
            try:
                G[:] = 0.0
                Tc[:] = 0.0
                for cblock in _chunks(cand_ids, cand_rows):
                    k = len(cblock)
                    B = ws.alloc("B", (k, dim))
                    nb = ws.alloc("nb", k)
                    S = ws.alloc("S", (r, k))
                    E = ws.alloc("E", (r, k))
                    T1 = ws.alloc("T1", (r, k))
                    M = ws.alloc("M", (r, k), bool)
                    P = ws.alloc("P", (r, k), bool)
                    H = ws.alloc("H", (k, dim))
                    MT = ws.alloc("MT", (r, dim))
                    try:
                        reader.read(cblock, out=B)
                        nb[...] = numpy.linalg.norm(B, axis=1)
                        B /= nb[:, None]
                        _masks(ablock, cblock, gid, forbidden_of, M, P)
                        numpy.matmul(U, B.T, out=S)
                        S /= tau
                        S[~M] = _NEG
                        E[...] = S
                        E -= acc[:, 0:1]
                        numpy.exp(E, out=E)        # e^{s−mc}
                        T1[...] = E
                        T1 *= S                    # e^{s−mc}·s
                        numpy.sum(T1, axis=1, out=vt)
                        Tc += vt                   # Š_c = Σ_C e^{s−mc}·s
                        E /= acc[:, 1:2]           # π = q/Σ_C q
                        S -= acc[:, 2:3]
                        numpy.exp(S, out=S)
                        S /= acc[:, 3:4]           # ρ = q/Σ_P q
                        S *= P                     # 非正样本置零
                        E -= S                     # W = π − ρ·1_P
                        numpy.matmul(E, B, out=MT)
                        G += MT                    # Σ_c w·ĉ
                        numpy.matmul(E.T, U, out=H)  # Σ_a w·û
                        for j, cid in enumerate(cblock):
                            gv = H[j] / tau
                            gv = (gv - float(gv @ B[j]) * B[j]) / nb[j]
                            grad_cand[cid] += gv / denominator
                    finally:
                        for name in ("B", "nb", "S", "E", "T1", "M", "P", "H", "MT"):
                            ws.free(name)
                for i, aid in enumerate(ablock):
                    anchor_losses[aid] = ((acc[i, 0] + math.log(acc[i, 1]))
                                          - (acc[i, 2] + math.log(acc[i, 3]))) / denominator
                    tau_part += (-(Tc[i] / acc[i, 1] - acc[i, 4] / acc[i, 3])
                                 / tau) / denominator
                    gu = G[i] / tau
                    grad_anchor[aid] += (gu - float(gu @ U[i]) * U[i]) / na[i] / denominator
            finally:
                ws.free("G")
                ws.free("Tc")
        finally:
            for name in ("U", "na", "acc", "vt"):
                ws.free(name)
    return anchor_losses, tau_part


def _digest(version, denominator, anchors, loss, tau_grad, grad):
    """窗口内容摘要：版本、分母、锚点、损失与全部梯度行的指纹。"""
    h = hashlib.sha256()
    h.update(repr((version, denominator, tuple(anchors))).encode("utf-8"))
    for value in (loss, tau_grad):
        h.update(b"none" if value is None else numpy.float64(value).tobytes())
    for mode in sorted(grad):
        h.update(mode.encode("utf-8"))
        for vid in sorted(grad[mode]):
            h.update(vid.encode("utf-8"))
            h.update(numpy.ascontiguousarray(grad[mode][vid], dtype=numpy.float64).tobytes())
    return h.hexdigest()[:16]


@dataclass
class ExportPart:
    """一次导出的窗口部分：数值连同其基线（版本、分母、密封）。"""
    window: object
    index: int
    version: int
    sealed: bool
    denominator: int | None     # 未密封时为 None（试算，分母未定）
    anchor_count: int           # 导出基线下的有效锚点数（试算时为暂定值）
    anchors: tuple              # 本部分实际计算的锚点
    valid_anchors: tuple        # 导出基线下的有效锚点全集
    excluded: dict              # 视角 -> 排除原因（不可对齐 / 无正样本）
    loss: float | None
    anchor_losses: dict
    grad: dict                  # {模态: {视角: 梯度行}}，未请求锚点的上游量为零
    grad_temperature: float
    digest: str


@dataclass
class WindowStatus:
    """窗口状态与依据（未结批 / 弃用 / 不完整 / 可提交……）。"""
    window: object
    state: str
    basis: tuple
    digest: str | None


@dataclass
class CommitReceipt:
    """已提交批次：确认封批后的快照，迟来别名不能改写。"""
    window: object
    version: int
    denominator: int
    anchors: tuple
    loss: float
    anchor_losses: dict
    grad: dict
    grad_temperature: float
    digest: str


@dataclass
class _Basis:
    version: int
    sealed: bool
    participable: dict
    valid: list
    excluded: dict
    gid: dict
    forbidden_of: dict


def _merge_parts(parts):
    grad = {m: {vid: numpy.zeros_like(vec) for vid, vec in parts[0].grad[m].items()}
            for m in parts[0].grad}
    loss = 0.0
    tau = 0.0
    anchor_losses = {}
    anchors = []
    for p in parts:
        for m in grad:
            for vid, vec in p.grad[m].items():
                grad[m][vid] += vec
        if p.loss is not None:
            loss += p.loss
        tau += p.grad_temperature
        anchor_losses.update(p.anchor_losses)
        anchors += p.anchors
    return grad, loss, tau, anchor_losses, anchors


class ContrastiveOperator:
    """可反复接收微批的双向多正样本对比损失算子。"""

    def __init__(self, *, read_rows, scratch_bytes, temperature, modes=("image", "depth")):
        if int(read_rows) < 1:
            raise ValueError("读块至少一行")
        if int(scratch_bytes) < 1:
            raise ValueError("工作区上限必须为正")
        if not (float(temperature) > 0.0):
            raise ValueError("温度必须为正")
        if len(modes) != 2:
            raise ValueError("双向算子需要恰好两个模态")
        self.read_rows = int(read_rows)
        self.scratch_bytes = int(scratch_bytes)
        self.temperature = float(temperature)
        self.modes = tuple(modes)
        self._views = {}          # 视角 -> {mode, part, checksum, alignable}
        self._store = {}          # 视角 -> 原始向量（float64）
        self._dim = None
        self._sealed = {m: False for m in self.modes}
        self._parent = {}         # 物件等价并查集
        self._version = 0
        self._exclusions = set()  # 禁配：无向视角对
        self._frozen_config = False
        self._windows = {}        # 窗口 -> {"parts": [...], "receipt": ...}
        self.last_workspace = None
        self.last_reader = None

    # —— 接收 ——

    def deliver(self, modes, view_ids, part_ids, vectors):
        """接收一个微批；同一视角重传按校验值去重，不一致报冲突。"""
        vecs = numpy.asarray(vectors)
        if vecs.ndim != 2:
            raise ValueError("向量必须是二维数组（每行一个视角）")
        if not (len(modes) == len(view_ids) == len(part_ids) == vecs.shape[0]):
            raise ValueError("模态、视角、物件与向量行数不一致")
        if self._dim is None:
            self._dim = vecs.shape[1]
        if vecs.shape[1] != self._dim:
            raise ValueError(f"嵌入维度不符：{vecs.shape[1]} != {self._dim}")
        report = {"accepted": [], "deduplicated": []}
        for mode, vid, part, row in zip(modes, view_ids, part_ids, vecs):
            if mode not in self._sealed:
                raise ValueError(f"未知模态 {mode}")
            if self._sealed[mode]:
                raise SealedSourceError(f"来源 {mode} 已密封，拒绝接收视角 {vid}")
            vec = numpy.ascontiguousarray(row, dtype=numpy.float64)
            checksum = hashlib.sha256(vec.tobytes()).hexdigest()
            existing = self._views.get(vid)
            if existing is not None:
                if (existing["checksum"] != checksum or existing["part"] != part
                        or existing["mode"] != mode):
                    raise ViewConflictError(
                        f"视角 {vid} 重传不一致：首次 {existing['mode']}/{existing['part']}/"
                        f"{existing['checksum'][:12]}，本次 {mode}/{part}/{checksum[:12]}")
                report["deduplicated"].append(vid)
                continue
            self._views[vid] = {
                "mode": mode,
                "part": part,
                "checksum": checksum,
                "alignable": bool(numpy.linalg.norm(vec) > 0.0),
            }
            self._store[vid] = vec
            report["accepted"].append(vid)
        return report

    def confirm_alias(self, part_a, part_b):
        """确认同件（更名）：等价版本递增，已导出未确认的旧引用随之失效。"""
        ra, rb = self._find(part_a), self._find(part_b)
        if ra == rb:
            return self._version
        self._parent[ra] = rb
        self._version += 1
        return self._version

    def seal(self, mode):
        """密封一路来源；两路密封后有效锚点全集与全局分母才固定。"""
        if mode not in self._sealed:
            raise ValueError(f"未知模态 {mode}")
        self._sealed[mode] = True

    def add_exclusions(self, pairs):
        """登记禁配（无向视角对）；首个导出后不可再改。"""
        if self._frozen_config:
            raise RuntimeError("已有导出，禁配不可再改")
        for pair in pairs:
            xs = tuple(pair)
            a, b = (xs[0], xs[0]) if len(xs) == 1 else xs
            self._exclusions.add(frozenset((a, b)))

    # —— 状态 ——

    @property
    def sealed(self):
        return all(self._sealed.values())

    @property
    def version(self):
        return self._version

    def progress(self):
        """发布进度：每路来源的视角数与密封状态、当前等价版本。"""
        info = {m: {"views": sum(1 for r in self._views.values() if r["mode"] == m),
                    "sealed": self._sealed[m]} for m in self.modes}
        info["version"] = self._version
        info["both_sealed"] = self.sealed
        return info

    def _find(self, part):
        self._parent.setdefault(part, part)
        root = part
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[part] != root:
            self._parent[part], part = root, self._parent[part]
        return root

    def _current_basis(self):
        gid = {vid: self._find(rec["part"]) for vid, rec in self._views.items()}
        participable = {m: [vid for vid, rec in self._views.items()
                            if rec["mode"] == m and rec["alignable"]] for m in self.modes}
        excluded = {vid: "不可对齐（零向量）"
                    for vid, rec in self._views.items() if not rec["alignable"]}
        forbidden_of = {}
        for pair in self._exclusions:
            a, b = tuple(pair)
            forbidden_of.setdefault(a, set()).add(b)
            forbidden_of.setdefault(b, set()).add(a)
        valid = []
        for m in self.modes:
            other = self.modes[1] if m == self.modes[0] else self.modes[0]
            for a in participable[m]:
                fa = forbidden_of.get(a, ())
                if any(c != a and c not in fa and gid[c] == gid[a]
                       for c in participable[other]):
                    valid.append(a)
                else:
                    excluded[a] = "无正样本（封批锚点明确排除）"
        return _Basis(version=self._version, sealed=self.sealed,
                      participable=participable, valid=valid, excluded=excluded,
                      gid=gid, forbidden_of=forbidden_of)

    # —— 导出与提交 ——

    def export_window(self, window, anchors=None):
        """按当前基线导出窗口（的一部分）梯度；密封前仅为试算。"""
        basis = self._current_basis()
        if not basis.valid:
            raise ValueError("没有有效锚点（可参与且有正样本），无法导出")
        self._frozen_config = True
        valid = set(basis.valid)
        chosen = list(basis.valid) if anchors is None else [a for a in anchors if a in valid]
        denominator = len(basis.valid)
        grad = {m: {vid: numpy.zeros(self._dim)
                    for vid, rec in self._views.items() if rec["mode"] == m}
                for m in self.modes}
        anchor_losses = {}
        tau_grad = 0.0
        ws = Workspace(self.scratch_bytes)
        reader = BlockReader(self._store, self.read_rows)
        r, k = plan_blocks(self.read_rows, self._dim, self.scratch_bytes)
        if chosen:
            for ma, mc in ((self.modes[0], self.modes[1]), (self.modes[1], self.modes[0])):
                side = [a for a in chosen if self._views[a]["mode"] == ma]
                if not side:
                    continue
                losses, tau_part = _side_gradients(
                    anchor_ids=side, cand_ids=basis.participable[mc], dim=self._dim,
                    store=self._store, reader=reader, gid=basis.gid,
                    forbidden_of=basis.forbidden_of, tau=self.temperature,
                    denominator=denominator, block_rows=r, cand_rows=k, ws=ws,
                    grad_anchor=grad[ma], grad_cand=grad[mc])
                anchor_losses.update(losses)
                tau_grad += tau_part
        loss = sum(anchor_losses.values()) if anchor_losses else None
        self.last_workspace = ws
        self.last_reader = reader
        part = ExportPart(
            window=window, index=len(self._parts(window)), version=basis.version,
            sealed=basis.sealed, denominator=denominator if basis.sealed else None,
            anchor_count=denominator, anchors=tuple(chosen),
            valid_anchors=tuple(basis.valid), excluded=dict(basis.excluded),
            loss=loss, anchor_losses=anchor_losses, grad=grad,
            grad_temperature=tau_grad,
            digest=_digest(basis.version, denominator if basis.sealed else None,
                           chosen, loss, tau_grad, grad))
        self._parts(window).append(part)
        return part

    def window_status(self, window):
        """窗口状态与依据：未结批 / 弃用 / 不一致 / 不完整 / 可提交 / 已提交。"""
        rec = self._windows.get(window)
        receipt = rec.get("receipt") if rec else None
        if receipt is not None:
            return WindowStatus(window, COMMITTED,
                                ("已提交：确认封批后的梯度不可再改写",), receipt.digest)
        if rec is None or not rec["parts"]:
            return WindowStatus(window, UNKNOWN,
                                ("窗口不存在：上游没有已导出的部分",), None)
        parts = rec["parts"]
        basis = []
        state = None
        if any(not p.sealed for p in parts):
            state = UNSEALED
            basis.append("包含来源密封前导出的试算部分（未结批），只能试算不能提交")
        if len({p.version for p in parts}) > 1 or len({p.denominator for p in parts}) > 1:
            state = state or MIXED
            basis.append("各部分等价版本或封批分母不一致，不能凑成可提交的一批")
        if any(p.version != self._version for p in parts):
            state = state or DEPRECATED
            basis.append("物件等价关系已更新（别名更名），旧引用可识别地失效")
        current = self._current_basis()
        got = [a for p in parts for a in p.anchors]
        if len(got) != len(set(got)):
            state = state or MIXED
            basis.append("锚点在多个部分中重复，存在重复计数风险")
        elif set(got) != set(current.valid):
            state = state or INCOMPLETE
            missing = sorted(set(current.valid) - set(got))
            basis.append(f"上游未合并完整窗口：缺少锚点 {missing}")
        digest = None
        if state is None:
            state = COMMITTABLE
            basis.append("来源已密封、版本当前、窗口完整，可以提交")
            grad, loss, tau, _, anchors = _merge_parts(parts)
            digest = _digest(self._version, len(current.valid), anchors, loss, tau, grad)
        return WindowStatus(window, state, tuple(basis), digest)

    def commit(self, window):
        """提交窗口梯度；不满足条件时抛出 WindowNotCommittableError。"""
        status = self.window_status(window)
        if status.state == COMMITTED:
            return self._windows[window]["receipt"]
        if status.state != COMMITTABLE:
            raise WindowNotCommittableError(status)
        rec = self._windows[window]
        grad, loss, tau, anchor_losses, anchors = _merge_parts(rec["parts"])
        denominator = len(self._current_basis().valid)
        receipt = CommitReceipt(
            window=window, version=self._version, denominator=denominator,
            anchors=tuple(anchors), loss=loss, anchor_losses=anchor_losses,
            grad=grad, grad_temperature=tau,
            digest=_digest(self._version, denominator, anchors, loss, tau, grad))
        rec["receipt"] = receipt
        return receipt

    def committed(self, window):
        """已提交批次的快照；未提交返回 None。"""
        rec = self._windows.get(window)
        return rec.get("receipt") if rec else None

    def _parts(self, window):
        return self._windows.setdefault(window, {"parts": [], "receipt": None})["parts"]
