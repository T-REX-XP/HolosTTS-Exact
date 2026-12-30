"""Prepare an in-memory ONNX model, retaining the original input and output contract."""

from decoder_lab import fields, getname, kv, rec, init, node, slices
from graph_meta import graph
import numpy as np
from pathlib import Path
from stft import rewrite

HERE = Path(__file__).parent


def custom(op, ins, out, **attrs):
    body = (
        rec(1, ins) + kv(2, out) + kv(3, "gpu_" + out) + kv(4, op) + kv(7, "lab.holos")
    )
    for key, value in attrs.items():
        body += kv(5, kv(1, key) + kv(3, int(value)) + kv(20, 2))
    return kv(1, body)


def patch(
    data, conv=True, point=True, stft=True, ups=True, one=True, edges=(1, 2, 3, 4)
):
    ops, dims = graph(data)
    replace = {}
    packed = {}
    pack_up = {}
    discard = set()
    extra = []
    padbias = set()
    for i, (name, op, inp, out, attr) in enumerate(ops):
        if 1 in edges and out[0] in ("conv1d", "conv1d_1"):
            replace[i] = custom("Edge", inp + [inp[2]], out[0], dilation=1)
            continue
        if 2 in edges and out[0] == "conv1d_20":
            replace[i] = custom("Edge", inp + inp, out[0], dilation=2)
            continue
        if 3 in edges and out[0] in ("convolution_2", "convolution_3"):
            replace[i] = custom("Edge", inp + inp, out[0], dilation=3)
            continue
        if 4 in edges and out[0] == "conv1d_21":
            packed[inp[1]] = dims[inp[1]]
            replace[i] = custom("Ckt", inp, out[0], dilation=1)
            continue
        if 5 in edges and out[0] == "conv1d_71":
            packed[inp[1]] = dims[inp[1]]
            padbias.add(inp[2])
            extra.extend(
                [
                    init("crop_start", [0]),
                    init("crop_end", [42]),
                    init("crop_axis", [1]),
                ]
            )
            replace[i] = custom("Ckt", inp, "pad_post", dilation=1) + node(
                "Slice", ["pad_post", "crop_start", "crop_end", "crop_axis"], out
            )
            continue
        if point and op == "Sin" and i > 250 and i < 875:
            first = ops[i - 3]
            last = ops[i + 3]
            assert [x[1] for x in ops[i - 3 : i + 4]] == [
                "Mul",
                "Add",
                "Mul",
                "Sin",
                "Pow",
                "Mul",
                "Add",
            ]
            gamma, x = first[2]
            bias = ops[i - 2][2][1]
            alpha = ops[i - 1][2][0]
            beta = ops[i + 2][2][0]
            assert alpha in dims and beta in dims
            for j in range(i - 3, i + 4):
                replace[j] = b""
                if j < i + 3:
                    discard.update(ops[j][3])
            replace[i + 3] = custom(
                "AffineSin", [x, gamma, bias, alpha, beta], last[3][0]
            )
        if ups and op == "ConvTranspose" and len(inp) == 3:
            C, M, K = dims[inp[1]]
            stride = attr["strides"][0]
            assert (
                K == 2 * stride
                and stride in (5, 6)
                and attr["pads"] == [stride // 2] * 2
            )
            assert attr["group"] == [1] and attr["output_padding"] == [0]
            pack_up[inp[1]] = stride
            packed[inp[1]] = dims[inp[1]]
            replace[i] = custom("Ckt", inp, out[0], dilation=stride)
        if conv and op == "Conv" and len(inp) == 3:
            shape = dims[inp[1]]
            if len(shape) != 3:
                continue
            M, C, K = shape
            if (
                M % 64
                or K not in ((1, 3, 7, 11) if one else (3, 7, 11))
                or attr.get("strides", [1]) != [1]
            ):
                continue
            if isinstance(conv, (tuple, list, set)) and C not in conv:
                continue
            dil = attr["dilations"][0]
            assert (
                attr["pads"] == [K // 2 * dil] * 2 and attr["group"] == [1] and dil <= 5
            )
            packed[inp[1]] = shape
            replace[i] = custom("Ckt", inp, out[0], dilation=dil)
    if point:
        assert len(discard) == 48 * 6
    start, end = next((a, b) for f, a, b in fields(data, 0, len(data)) if f == 7)
    head = b"".join(data[s:b] for f, s, a, b in slices(data, 0, len(data)) if f != 7)
    if conv or point or ups:
        head += kv(8, kv(1, "lab.holos") + kv(2, 1))
    pieces = []
    i = -1
    for f, s, a, b in slices(data, start, end):
        if f == 1:
            i += 1
            if i in replace:
                pieces.append(replace[i])
                continue
        if f == 5:
            key = getname(data, a, b, 8)
            if key in padbias:
                r = next(data[l:h] for j, l, h in fields(data, a, b) if j == 9)
                pieces.append(init(key, np.pad(np.frombuffer(r, "<f4"), (0, 22))))
                continue
            if key in packed:
                raw = next(data[l:h] for j, l, h in fields(data, a, b) if j == 9)
                w = np.frombuffer(raw, "<f4").reshape(packed[key])
                if key in pack_up:
                    C, M, K = packed[key]
                    packed_w = (
                        w.reshape(C, M, 2, K // 2)
                        .transpose(0, 2, 1, 3)
                        .reshape(C, 2, M * (K // 2))
                    )
                else:
                    packed_w = w.transpose(1, 2, 0)
                if packed_w.shape[2] == 42:
                    packed_w = np.pad(packed_w, ((0, 0), (0, 0), (0, 22)))
                pieces.append(init(key, packed_w))
                continue
        if f == 13 and getname(data, a, b, 1) in discard | set(packed) | padbias:
            continue
        pieces.append(data[s:b])
    blob = head + kv(7, b"".join(pieces + extra))
    if stft and 3 not in edges:
        blob = rewrite(blob, (2, 0))
    return blob
