"""Fuse only verified subgraphs in a byte-pinned copy of the batch-one decoder."""

import hashlib, numpy as np
from collections import defaultdict, Counter
from decoder_lab import fields, getname, kv, rec, init, slices
from graph_meta import graph
from heapq import heapify, heappop, heappush

PIN = "7e160e987686eade64ad2377b3ab18138298d4c80cc2a11f11280aad5992788c"


def unpack(data):
    start, end = next((a, b) for f, a, b in fields(data, 0, len(data)) if f == 7)
    head = b"".join(data[s:b] for f, s, a, b in slices(data, 0, len(data)) if f != 7)
    nodes = []
    rest = []
    for f, s, a, b in slices(data, start, end):
        (nodes if f == 1 else rest).append(data[s:b])
    return head, nodes, rest


def ordered(rows):
    # Inputs to merged operations sometimes come from later nodes. Restore topological order.
    produced = {o: k for k, (_, _, outs) in rows.items() for o in outs}
    needed = {
        i: set(produced[s] for s in inp if s in produced)
        for i, (_, inp, _) in rows.items()
    }
    users = defaultdict(list)
    for i, ks in needed.items():
        for k in ks:
            users[k].append(i)
    todo = [i for i, ks in needed.items() if not ks]
    heapify(todo)
    out = []
    while todo:
        i = heappop(todo)
        out.append(rows[i][0])
        for j in users[i]:
            needed[j].remove(i)
            if not needed[j]:
                heappush(todo, j)
    if len(out) != len(rows):
        raise ValueError("Graph cycle")
    return out


def change(data, mode):
    if hashlib.sha256(data).hexdigest() != PIN:
        raise ValueError("Decoder hash")
    if mode == "base":
        return data
    ops, dims = graph(data)
    head, nodes, rest = unpack(data)
    assert len(ops) == len(nodes) == 611
    rows = {i: (x, ops[i][2], ops[i][3]) for i, x in enumerate(nodes)}
    counts = Counter()

    def put(key, op, inputs, outputs, drop, dil=1):
        assert len(outputs) == len(set(outputs))
        for j in drop:
            del rows[j]
        payload = (
            rec(1, inputs)
            + rec(2, outputs)
            + kv(3, "merged_" + str(key))
            + kv(4, op)
            + kv(7, "lab.holos")
        )
        payload += kv(5, kv(1, "dilation") + kv(3, dil) + kv(20, 2))
        rows[key] = (kv(1, payload), inputs, outputs)
        counts[op] += 1

    groups = [(260,), (300, 339, 379), (431,), (471, 510, 550)]
    for branches in groups:
        together = "group" in mode and len(branches) == 3
        for j, offset in enumerate((0, 6, 13, 19, 26, 32)):
            ids = [start + offset for start in branches]
            add = j % 2 == 1
            dil = [1, 1, 3, 1, 5, 1][j]
            for i in ids:
                assert (
                    ops[i][1] == "Ckt"
                    and ops[i][4]["dilation"] == [dil]
                    and ops[i - 1][1] == "AffineSin"
                )
                if add:
                    assert ops[i + 1][1] == "Add" and ops[i + 1][2][0] == ops[i][3][0]
            if together:
                ins = []
                outs = []
                drop = []
                for i in ids:
                    ins += ops[i][2]
                    if add:
                        ins.append(ops[i + 1][2][1])
                    outs += ops[i + int(add)][3]
                    drop += [i, i + 1] if add else [i]
                put(ids[0], "TripAdd" if add else "Trip", ins, outs, drop, dil)
                if "plain" not in mode:
                    put(
                        ids[0] - 1,
                        "TripleAct",
                        sum((ops[i - 1][2] for i in ids), []),
                        [ops[i - 1][3][0] for i in ids],
                        [i - 1 for i in ids],
                    )
                continue
            for i in ids:
                ins = ops[i][2].copy()
                out = ops[i + int(add)][3]
                removed = [i]
                if add:
                    ins.append(ops[i + 1][2][1])
                    removed.append(i + 1)
                if ("full" in mode or ("act" in mode and not add)) and j < 5:
                    after = i + 5 + int(add)
                    assert ops[after][1] == "AffineSin" and ops[after][2][0] == out[0]
                    put(
                        i,
                        "ConvAddAct" if add else "ConvAct",
                        ins + ops[after][2][1:],
                        ops[after][3] + (out if add else []),
                        removed + [after],
                        dil,
                    )
                elif add and mode != "point":
                    put(i, "Residual", ins, out, removed, dil)
    if "plain" not in mode and mode != "res":
        for i, op in enumerate(ops):
            if i in rows and op[1] == "AffineSin" and rows[i][0] == nodes[i]:
                put(i, "SingleAct", op[2], op[3], [i])
    if "window" in mode:
        assert ops[136][3] == ["stack"] and ops[126][2][0] == "leaky_relu_8"
        put(
            126,
            "BranchFinish",
            ["leaky_relu_8", "pw_kern", "pw_bias"],
            ops[136][3],
            list(range(126, 137)),
            3,
        )
    if "blend" in mode:
        for first, last, dl in [(373, 413, 1), (544, 584, 2)]:
            assert [ops[i][1] for i in (first, last, last + 1, last + 2)] == [
                "Add",
                "Add",
                "Div",
                "LeakyRelu",
            ]
            assert ops[last][2][0] == ops[first][3][0]
            put(
                first,
                "BranchFinish",
                ops[first][2] + ops[last][2][1:],
                ops[last + 2][3],
                [first, last, last + 1, last + 2],
                dl,
            )
    if "proj" in mode:
        for i in [33, 60, 86, 112, 152]:
            x, key = ops[i][2]
            m, c, k = dims[key]
            assert k == 1 and m % 64 == 0
            blob = next(
                t
                for t in rest
                if any(
                    f == 5 and getname(t, a, b, 8) == key
                    for f, a, b in fields(t, 0, len(t))
                )
            )
            a, b = next((a, b) for f, a, b in fields(blob, 0, len(blob)) if f == 5)
            raw = next(blob[x0:y0] for f, x0, y0 in fields(blob, a, b) if f == 9)
            values = np.frombuffer(raw, "<f4").reshape(m, c, 1).transpose(1, 2, 0)
            rest.remove(blob)
            rest.extend(
                [
                    init(key, values),
                    init(key + ".zero", np.full((m,), -0.0, dtype=np.float32)),
                ]
            )
            put(i, "Ckt", [x, key, key + ".zero"], ops[i][3], [i])
    print("fusion", mode, len(rows), dict(counts), flush=True)
    return head + kv(7, b"".join(ordered(rows) + rest))
