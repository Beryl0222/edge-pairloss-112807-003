"""读取离线采集样本，不解释算子结果。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy


SAMPLE = Path(__file__).resolve().parent / "samples"


def manifest():
    """读取标定参数、布局和生产者事件。"""
    return json.loads((SAMPLE / "capture.json").read_text(encoding="utf-8"))


def read(name, *, directory=SAMPLE):
    """读取一个张量并核对线上的负载形状、类型和摘要。"""
    path = directory / (name + ".json")
    doc = json.loads(path.read_text(encoding="utf-8"))
    payload = json.dumps(doc["values"], separators=(",", ":"), allow_nan=False).encode("ascii")
    if hashlib.sha256(payload).hexdigest() != doc["sha256"]:
        raise ValueError(f"数据摘要不符 {name}")
    result = numpy.asarray(doc["values"], dtype=doc["dtype"])
    if result.shape != tuple(doc["shape"]):
        raise ValueError(f"数据维度不符 {name}")
    return result


def main():
    parser = argparse.ArgumentParser(description="查看采集样本的张量身份和布局")
    parser.add_argument("name", nargs="?", help="仅检查指定的张量名")
    args = parser.parse_args()
    names = [args.name] if args.name else manifest()["tensors"]
    for name in names:
        value = read(name)
        print(name, value.dtype, value.shape, value.nbytes)


if __name__ == "__main__":
    main()
