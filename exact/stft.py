"""Polyphase experiments for the two stride-10 inverse STFT ConvTranspose nodes.

Modes 1..7 are mathematical candidates. Require raw float32 equality before use.
0 original, 1 channel then descending taps, 2 channel then ascending taps,
3/4 ascending/descending taps then channel, 5/6/7 channel projections followed
by forward/reverse/pairwise overlap-add. Pass a pair for separate modes.
"""

from decoder_lab import fields, slices, kv, node, init, getname
import numpy as np


def _polyphase(x, w, output, mode, channels):
    # y[10*q+r] = sum(c,j) x[c,q-j] * W[c,0,10*j+r].
    # Keep weight preparation in ONNX so non-initializer inputs remain valid.
    prefix = "phase_" + output + "_"
    nodes, constants = [], []

    def ints(name, values):
        n = prefix + name
        constants.append(init(n, np.asarray(values, dtype=np.int64)))
        return n

    def emit(op, name, *inputs, **attrs):
        n = prefix + name
        nodes.append(node(op, list(inputs), [n], **attrs))
        return n

    def shift(value, j):
        pads = ints("pads" + str(j), [0, 0, j, 0, 0, 3 - j])
        return emit("Pad", "shift" + str(j), value, pads)

    def reverse(value, name):
        return emit(
            "Slice",
            name,
            value,
            ints(name + "lo", [-1]),
            ints(name + "hi", [-(2**63) + 1]),
            ints(name + "ax", [2]),
            ints(name + "step", [-1]),
        )

    taps = emit("Reshape", "taps", w, ints("tapDims", [channels, 4, 10]))
    if mode in (1, 2):
        # CK order. Reverse the time dimension to swap the tap reduction.
        kernel = emit("Transpose", "tconv", taps, perm=[2, 0, 1])
        if mode == 1:
            kernel = emit("Gather", "revk", kernel, ints("desc", [3, 2, 1, 0]), axis=2)
        else:
            x = reverse(x, "revx")
        z = emit("Conv", "conv4", x, kernel, pads=[3, 3], strides=[1], kernel_shape=[4])
        if mode == 2:
            z = reverse(z, "revout")
    elif mode in (3, 4):
        # KC order. Every channel has the same shift within one group.
        order = list(range(4)) if mode == 3 else [3, 2, 1, 0]
        delayed = emit("Concat", "delayed", *(shift(x, j) for j in order), axis=1)
        matrix = emit("Transpose", "kc", taps, perm=[2, 1, 0])
        if mode == 4:
            matrix = emit("Gather", "revk", matrix, ints("desc", order), axis=1)
        kernel = emit("Reshape", "kc1", matrix, ints("kdim", [10, 4 * channels, 1]))
        z = emit("Conv", "conv1", delayed, kernel, kernel_shape=[1])
    elif mode in (5, 6, 7):
        # Each channel dot product rounds before overlap-add.
        matrix = emit("Transpose", "jrc", taps, perm=[1, 2, 0])
        kernel = emit("Reshape", "jrc1", matrix, ints("kdim", [40, channels, 1]))
        proj = emit("Conv", "project", x, kernel, kernel_shape=[1])
        axis = ints("axis", [1])
        phases = [
            shift(
                emit(
                    "Slice",
                    "take" + str(j),
                    proj,
                    ints("a" + str(j), [10 * j]),
                    ints("b" + str(j), [10 * j + 10]),
                    axis,
                ),
                j,
            )
            for j in range(4)
        ]
        a, b, c, d = phases[::-1] if mode == 6 else phases
        ab = emit("Add", "ab", a, b)
        if mode == 7:
            z = emit("Add", "sum", ab, emit("Add", "cd", c, d))
        else:
            z = emit("Add", "sum", emit("Add", "abc", ab, c), d)
    else:
        raise ValueError("Expected mode 0 through 7")
    interleaved = emit("Transpose", "frames", z, perm=[0, 2, 1])
    nodes.append(node("Reshape", [interleaved, ints("last", [1, 1, -1])], [output]))
    return b"".join(nodes), b"".join(constants)


def rewrite(data, mode):
    """Return a modified ONNX blob. No other graph nodes or metadata are edited."""
    modes = (mode, mode) if isinstance(mode, int) else tuple(mode)
    if len(modes) != 2 or any(m not in range(8) for m in modes):
        raise ValueError("Use 0..7 or (numerator_mode, denominator_mode)")
    if modes == (0, 0):
        return data
    targets = {"convolution_2": (modes[0], 42), "convolution_3": (modes[1], 1)}
    pending = {name for name, (m, _) in targets.items() if m}
    outer = []
    for f, s, a, b in slices(data, 0, len(data)):
        if f != 7:
            outer.append(data[s:b])
            continue
        graph, constants = [], []
        for k, t, p, q in slices(data, a, b):
            if k == 1 and getname(data, p, q, 4) == "ConvTranspose":
                out = getname(data, p, q, 2)
                if out in pending:
                    m, c = targets[out]
                    inputs = [
                        data[l:h].decode() for j, l, h in fields(data, p, q) if j == 1
                    ]
                    if len(inputs) != 2:
                        raise ValueError("Unexpected STFT filter inputs")
                    nodes, weights = _polyphase(*inputs, out, m, c)
                    graph.append(nodes)
                    constants.append(weights)
                    pending.remove(out)
                    continue
            graph.append(data[t:q])
        outer.append(kv(7, b"".join(graph + constants)))
    if pending:
        raise ValueError("Missing STFT output(s): " + repr(pending))
    return b"".join(outer)
