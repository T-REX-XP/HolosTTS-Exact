"""Split independent side branches only at known decoder tensors."""

from extra_graph import unpack
from graph_meta import graph
from core import opts, session, D
from labops import HERE
from decoder_lab import fields, getname, kv, vi, slices
from concurrent.futures import ThreadPoolExecutor


def split(raw, data):
    original, _ = graph(raw)
    anchors = [original[i][3][0] for i in (253, 293, 464)]
    ops, w = graph(data)
    start, end = next((a, b) for f, a, b in fields(data, 0, len(data)) if f == 7)
    pts = [(f, s, a, b) for f, s, a, b in slices(data, start, end)]
    head, nodes, rest = unpack(data)

    def sub(inputs, targets):
        wanted = set(targets)
        keep = []
        for i in reversed(range(len(ops))):
            if wanted.intersection(ops[i][3]):
                keep.append(i)
                wanted.difference_update(ops[i][3])
                wanted.update(op for op in ops[i][2] if op not in inputs)
        serial = [nodes[i] for i in reversed(keep)]
        for f, s, a, b in pts:
            if (
                (f == 5 and getname(data, a, b, 8) in wanted)
                or (f == 11 and getname(data, a, b, 1) in wanted)
                or (f == 12 and getname(data, a, b, 1) in targets)
                or f == 2
            ):
                serial.append(data[s:b])
        for j, name in enumerate(anchors):
            dims = (1, 128 if j == 2 else 256, "stage_" + str(j))
            if name in inputs:
                serial.append(kv(11, vi(name, dims)))
            if name in targets:
                serial.append(kv(12, vi(name, dims)))
        print("split", len(keep), targets, flush=True)
        return head + kv(7, b"".join(serial))

    return (
        sub([], anchors[:1]),
        sub([], anchors[1:]),
        sub(anchors, ["audio", "audio_lengths"]),
    )


class Joined:
    def __init__(self, raw, data):
        import torch

        self.streams = [torch.cuda.Stream() for _ in range(2)]

        def build(data, i):
            settings = opts()
            settings.register_custom_ops_library(str(HERE / "epilogue.so"))
            return session(
                D,
                settings,
                data,
                use_tf32="0",
                arena_extend_strategy="kNextPowerOfTwo",
                user_compute_stream=str(self.streams[i].cuda_stream),
            )

        a, b, c = split(raw, data)
        self.a = build(a, 0)
        self.b = build(b, 1)
        self.c = build(c, 0)
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="excitation")

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
