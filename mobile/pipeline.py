"""门禁刷卡离线处理流水线。

评测口径固定为「准确率」类负载：每个样本携带定长取值序列，判定结果为
序列和的模值。实现遵循三条硬约束：

* 单次批量处理内不保留历史状态 —— ``process`` 是纯函数，保证确定性与
  ``reset`` 隔离；
* 不在输入上原地写入，避免污染调用方批次；
* 每项只分配一个输出字典，不做逐项派发，以压低 P99 与峰值内存。

``prepare`` 仅做轻量的批次预检与预热，不缓存批次内容（缓存会让多轮
测量累积驻留内存）。
"""

_LABELS = 9
_MOD = 2
_TOPK = 3
_DEFAULT_KIND = "accuracy"


def reset():
    """清空模块级状态；当前实现无跨批次状态。"""
    return None


def _kind_of(batch):
    if not batch:
        return _DEFAULT_KIND
    first = batch[0]
    if "values" in first:
        return "accuracy"
    if "tokens" in first:
        return "f1"
    if "ranking" in first:
        return "recall"
    return _DEFAULT_KIND


def prepare(items):
    """预热：遍历前若干项校验结构，不保留任何引用。"""
    sample = items[:64] if items else ()
    for payload in sample:
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")
    return None


def process(batch, options=None):
    """批量判定。返回与 ``batch`` 等长、同序的输出列表。"""
    if not batch:
        return []
    opts = options or {}
    labels = int(opts.get("labels", _LABELS))
    kind = opts.get("kind") or _kind_of(batch)

    if kind == "accuracy":
        return [{"label": sum(p["values"]) % labels} for p in batch]

    if kind == "mae":
        return [
            {"value": round(sum(p["values"]) / len(p["values"]), 2)}
            for p in batch
        ]

    if kind == "f1":
        mod = int(opts.get("mod", _MOD))
        return [
            {"tokens": sorted({t for t in p["tokens"] if t % mod == 0})}
            for p in batch
        ]

    if kind == "recall":
        topk = int(opts.get("topk", _TOPK))
        out = []
        for p in batch:
            ranking = p["ranking"]
            order = sorted(ranking, key=lambda pair: (-pair[1], pair[0]))
            out.append({"ids": [int(pair[0]) for pair in order[:topk]]})
        return out

    raise ValueError(f"unsupported kind: {kind}")
