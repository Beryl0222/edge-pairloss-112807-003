"""回放 samples/capture.json 的时间线，展示试算、弃用与可提交的依据。

轨迹事件约定：
- ["read", 分片]：把该分片映射到的观察行作为一个微批交付算子；
- ["offer-gradient", 窗口, 锚点]：按当前基线导出该窗口的一个部分（只算给定锚点）；
- ["delta_alias", 标签]：确认 capture 中登记的同件关系（标签为轨迹编号）；
- ["seal", 模态]：密封一路来源；
- ["accept-gradient", 窗口]：尝试提交；窗口不存在时按当前基线整窗导出后再提交
  （训练器重新请求），存在时直接校验已导出的部分。
"""
from __future__ import annotations

import json
from pathlib import Path

import materials
from contrastive import UNKNOWN, ContrastiveOperator, WindowNotCommittableError

SAMPLES = Path(__file__).resolve().parent / "samples"


def run_trace(temperature=0.08, log=print):
    cap = json.loads((SAMPLES / "capture.json").read_text(encoding="utf-8"))
    op = ContrastiveOperator(read_rows=cap["read_rows"],
                             scratch_bytes=cap["scratch_bytes"],
                             temperature=temperature)
    op.add_exclusions(cap["exclude"])
    outcome = {"operator": op, "offers": {}, "rejects": {}, "commits": {}}

    for event in cap["timeline"]:
        kind = event[0]
        if kind == "read":
            shard = event[1]
            table = materials.read(shard)
            rows = [obs for obs in cap["observations"] if obs[3] == shard]
            report = op.deliver([r[2] for r in rows], [r[0] for r in rows],
                                [r[1] for r in rows], table[[r[4] for r in rows]])
            log(f"读取分片 {shard}：接纳 {report['accepted']}，重传去重 {report['deduplicated']}")
        elif kind == "offer-gradient":
            _, window, anchor = event
            part = op.export_window(window, anchors=[anchor])
            outcome["offers"][window] = part
            log(f"导出窗口 {window}（锚点 {anchor}）："
                f"{'可确认' if part.sealed else '试算（未结批）'}，等价版本 {part.version}，"
                f"有效锚点 {part.anchor_count} 个，"
                f"分母 {part.denominator if part.denominator is not None else '未定（未密封）'}，"
                f"试算损失 {part.loss}")
        elif kind == "delta_alias":
            pair = cap["delta_alias"]
            version = op.confirm_alias(*pair)
            outcome["alias_version"] = version
            log(f"确认同件 {pair[0]} ≡ {pair[1]}（事件 {event[1]}）：等价版本 → {version}，"
                "已导出未确认的旧引用随之失效")
        elif kind == "seal":
            op.seal(event[1])
            log(f"密封来源 {event[1]}：进度 {op.progress()[event[1]]}")
        elif kind == "accept-gradient":
            window = event[1]
            status = op.window_status(window)
            if status.state == UNKNOWN:
                log(f"窗口 {window} 不存在：按当前基线整窗导出后再提交")
                op.export_window(window)
                status = op.window_status(window)
            try:
                receipt = op.commit(window)
                outcome["commits"][window] = receipt
                log(f"窗口 {window} 可提交并已提交：损失 {receipt.loss:.8f}，"
                    f"分母 {receipt.denominator}，摘要 {receipt.digest}")
            except WindowNotCommittableError as exc:
                outcome["rejects"][window] = exc.status
                log(f"窗口 {window} 不可提交（{exc.status.state}）："
                    f"{'；'.join(exc.status.basis)}")
    return outcome


def main():
    run_trace()


if __name__ == "__main__":
    main()
