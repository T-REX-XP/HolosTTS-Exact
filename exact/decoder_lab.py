"""Experiment with the pinned HolosTTS 0.4 decoder on RTX 3090.

Build a separate file and validate the reference and candidate sessions. Never
use the generated graph with the default CUDA provider settings: in particular
TF32 must be disabled on this decoder. No edits to the live service.
"""

import hashlib
import numpy as np

SOURCE = "8de4592bea18d15398a949a60ea794c3affec31845623179f5245d48e301c800"
TARGET = "a4205a7c9540c3223ce4bc1cd873bfc6574f83d4b3881ab9374a24d304efca5a"


def check(value, reason):
    if not value:
        raise ValueError(reason)


# Minimal wire helpers for the exact, hash-pinned graph. All other nodes are
# copied as serialized protobuf fields. No ONNX Python package is required.
def var(d, p):
    v = 0
    for n in range(10):
        a = d[p]
        p += 1
        v |= (a & 127) << (7 * n)
        if a < 128:
            return v, p
    raise ValueError


def fields(d, lo, hi):
    p = lo
    while p < hi:
        t, p = var(d, p)
        a = p
        k = t & 7
        if k == 0:
            _, p = var(d, p)
        elif k == 1:
            p += 8
        elif k == 2:
            n, p = var(d, p)
            a = p
            p += n
        elif k == 5:
            p += 4
        else:
            raise ValueError
        assert p <= hi
        yield t >> 3, a, p


def enc(n):
    if n < 0:
        n += 1 << 64
    return bytes([n]) if n < 128 else bytes([128 | (n & 127)]) + enc(n >> 7)


def kv(k, v):
    if isinstance(v, int):
        return enc(k * 8) + enc(v)
    if isinstance(v, str):
        v = v.encode()
    return enc(k * 8 + 2) + enc(len(v)) + v


def rec(k, x):
    return b"".join(kv(k, y) for y in x)


def vi(n, dims=(1, 1090, "T"), dt=1):
    shape = rec(1, [kv(1, d) if isinstance(d, int) else kv(2, d) for d in dims])
    return kv(1, n) + kv(2, kv(1, kv(1, dt) + kv(2, shape)))


def slices(d, lo, hi):
    p = lo
    for f, a, b in fields(d, lo, hi):
        yield f, p, a, b
        p = b


def getname(d, a, b, key=3):
    return next((d[l:h].decode() for k, l, h in fields(d, a, b) if k == key), "")


def node(op, ins, outs, **attrs):
    r = rec(1, ins) + rec(2, outs) + kv(3, "test_" + outs[0]) + kv(4, op)
    for k, v in attrs.items():
        r += kv(
            5,
            kv(1, k)
            + (kv(3, v) + kv(20, 2) if isinstance(v, int) else rec(8, v) + kv(20, 7)),
        )
    return kv(1, r)


def init(name, x):
    x = np.array(x)
    dt = {"float32": 1, "float64": 11, "int64": 7}[str(x.dtype)]
    return kv(5, rec(1, list(x.shape)) + kv(2, dt) + kv(8, name) + kv(9, x.tobytes()))


def parts(d):
    lo, hi = next((a, b) for f, a, b in fields(d, 0, len(d)) if f == 7)
    small = b"".join(d[s:b] for f, s, a, b in slices(d, 0, len(d)) if f in (1, 8))
    toks = []
    weights = {}
    for k, s, a, b in slices(d, lo, hi):
        if k == 1 and getname(d, a, b) in ("node_conv1d_15", "node_conv1d_16"):
            toks.append(d[s:b])
        if k == 5:
            name = getname(d, a, b, 8)
            if name.startswith("decoder.decode.3.pool.convs."):
                x = next(d[l:h] for j, l, h in fields(d, a, b) if j == 9)
                weights[name] = (
                    np.frombuffer(x, "<f4").reshape(1090, 1, -1)
                    if name.endswith("weight")
                    else np.frombuffer(x, "<f4")
                )
    check(len(toks) == 2 and len(weights) == 4, "Missing target layers")
    return small, toks, weights


def window(w):
    # w0 and w1: [1090, 1, 3]. Map three neighboring samples to two
    # independent outputs, keeping the original channel and tap order.
    names = ["decoder.decode.3.pool.convs." + str(i) + "." for i in range(2)]
    kernel = np.stack([w[k + "weight"][:, 0, :] for k in names], axis=-1)
    bias = np.stack([w[k + "bias"] for k in names], axis=-1).reshape(1090, 1, 2)
    check(kernel.shape == (1090, 3, 2), "Unexpected shape")
    nodes, weights = [], []

    def add(name, x):
        weights.append(init("pw_" + name, x))
        return "pw_" + name

    def put(op, inputs, out, **attr):
        nodes.append(node(op, inputs, [out], **attr))
        return out

    x = "leaky_relu_8"
    pad = put("Pad", [x, add("pad", [0, 0, 1, 0, 0, 1])], "pw_padded")
    ax = add("axis", [2])
    unsq = add("outaxis", [3])
    left = put("Slice", [pad, add("zero", [0]), add("minus2", [-2]), ax], "pw_x0")
    right = put("Slice", [pad, ax, add("max", [9223372036854775807]), ax], "pw_x2")
    taps = [
        put("Unsqueeze", [z, unsq], "pw_s" + str(i))
        for i, z in enumerate([left, x, right])
    ]
    stack = put("Concat", taps, "pw_win", axis=3)
    # Small GEMMs otherwise selected a different reduction for 3 and 10
    # frames in this environment. Only the temporary matrix gets extra rows.
    stack = put("Pad", [stack, add("tail", [0, 0, 0, 0, 0, 0, 32, 0])], "pw_plus")
    full = put("MatMul", [stack, add("kern", kernel)], "pw_plus_out")
    proj = put("Slice", [full, add("start", [0]), add("stop", [-32]), ax], "pw_mul")
    put("Add", [proj, add("bias", bias)], "stack")
    return b"".join(nodes), b"".join(weights)


def folded(data):
    check(
        hashlib.sha256(data).hexdigest() == SOURCE,
        "Expected the pinned original decoder",
    )
    h0, _, w = parts(data)
    packed, weights = window(w)
    lo, hi = next((a, b) for f, a, b in fields(data, 0, len(data)) if f == 7)
    pieces = []
    for f, s, a, b in slices(data, lo, hi):
        if f == 1:
            k = getname(data, a, b)
            if k == "node_conv1d_15":
                pieces.append(packed)
            if k in (
                "node_conv1d_15",
                "node_conv1d_16",
                "node_Unsqueeze_77",
                "node_Unsqueeze_79",
                "node_stack",
            ):
                continue
        if f == 5 and getname(data, a, b, 8) in w:
            continue
        if f == 13 and getname(data, a, b, 1) in (
            "conv1d_15",
            "conv1d_16",
            "val_95",
            "val_97",
        ):
            continue
        pieces.append(data[s:b])
    return h0 + kv(7, b"".join(pieces) + weights)
