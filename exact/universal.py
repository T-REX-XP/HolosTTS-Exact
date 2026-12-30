"""One shared HolosTTS decoder; two CUDA streams, exact voice LRU, no cached speech."""

from join import Joined
from extra_graph import change, unpack
from graph_meta import graph
from core import D, session
from time import perf_counter as now
import numpy as np
from decoder_lab import fields, getname, kv, slices
from collections import OrderedDict
from threading import Lock
from decoder_lab import vi


def partition(data):
    ops, w = graph(data)
    head, nodes, rest = unpack(data)
    idx = set()
    deps = {"voice"}
    touched = set()
    for i, (name, op, ins, outs, attr) in enumerate(ops):
        if all(s in deps or s in w for s in ins) and any(s in deps for s in ins):
            assert op in ("Slice", "Gemm", "Unsqueeze", "Split", "Add"), (op, i)
            idx.add(i)
            deps.update(outs)
            touched.update(x for x in ins if x in w)
    active = {x for i, r in enumerate(ops) if i not in idx for x in r[2]}
    names = sorted(deps & active)
    assert len(idx) == 233 and len(names) == 116 and "voice" not in names, (
        len(idx),
        len(names),
    )
    voicenodes = [nodes[i] for i in sorted(idx)]
    finalnodes = [n for i, n in enumerate(nodes) if i not in idx]
    left, right = next((a, b) for f, a, b in fields(data, 0, len(data)) if f == 7)
    for f, s, a, b in slices(data, left, right):
        if f == 1:
            continue
        if f == 5:
            key = getname(data, a, b, 8)
            if key in touched:
                voicenodes.append(data[s:b])
            if key in active:
                finalnodes.append(data[s:b])
        elif f == 11 and getname(data, a, b, 1) == "voice":
            voicenodes.append(data[s:b])
        else:
            finalnodes.append(data[s:b])
            if f == 2:
                voicenodes.append(data[s:b])
    voicenodes += [
        kv(12, vi(name, (1, "chan" + str(i), 1))) for i, name in enumerate(names)
    ]
    s = session(
        D,
        model=head + kv(7, b"".join(voicenodes)),
        use_tf32="0",
        arena_extend_strategy="kNextPowerOfTwo",
    )
    # The zeros probe determines fixed shapes only. No voice parameters are frozen.
    probe = s.run(names, {"voice": np.zeros((1, 256), np.float32)})
    shapes = {}
    for name, x in zip(names, probe):
        assert x.ndim == 3 and x.shape[0] == x.shape[2] == 1 and x.dtype == np.float32
        shapes[name] = tuple(x.shape)
        finalnodes.append(kv(11, vi(name, shapes[name])))
    assert sum(x.nbytes for x in probe) == 149584
    return s, shapes, head + kv(7, b"".join(finalnodes))


def checked(v):
    if (
        not isinstance(v, np.ndarray)
        or v.dtype != np.float32
        or v.shape != (1, 256)
        or not np.isfinite(v).all()
    ):
        raise ValueError("Expected a finite [1,256] FP32 voice")
    return v.tobytes()


class Shared(Joined):
    def __init__(self, raw, capacity=8):
        if type(capacity) != int or not 1 <= capacity <= 256:
            raise ValueError("Invalid voice capacity")
        self.weights, self.shapes, data = partition(
            change(raw, "groupvoicewindowblendproj")
        )
        super().__init__(raw, data)
        self.lock = Lock()
        self.capacity = capacity
        self.entries = OrderedDict()
        self.hits = self.misses = self.evictions = self.switches = 0
        self.miss_ms = []
        self.active = None
        self.closed = False
        self.sessions = (self.a, self.b, self.c)
        self.parts = {
            s: (
                [t.name for t in s.get_inputs() if t.name in self.shapes],
                [t.name for t in s.get_inputs() if t.name not in self.shapes],
                [t.name for t in s.get_outputs()],
            )
            for s in self.sessions
        }
        assert set().union(*(set(x[0]) for x in self.parts.values())) == set(
            self.shapes
        )
        self.bindings = {}

    def fill(self, key):
        start = now()
        io = self.weights.io_binding()
        v = np.frombuffer(key, dtype=np.float32).reshape(1, 256)
        io.bind_cpu_input("voice", v)
        for n in self.shapes:
            io.bind_output(n, "cuda", 0)
        self.weights.run_with_iobinding(io)
        io.synchronize_outputs()
        values = dict(zip(self.shapes, io.get_outputs(), strict=True))
        for n, y in values.items():
            if (
                tuple(y.shape()) != self.shapes[n]
                or y.data_type() != "tensor(float)"
                or y.device_name() != "cuda"
            ):
                raise RuntimeError("Unexpected weight output")
        self.miss_ms.append(round(1000 * (now() - start), 5))
        return values

    def select(self, key):
        if self.closed:
            raise RuntimeError("Closed decoder")
        if key == self.active:
            self.hits += 1
            return
        if key not in self.entries:
            block = self.fill(key)
            self.misses += 1
        else:
            block = self.entries[key]
            self.hits += 1
        # Only the active voice owns IOBindings. Do not pin intermediate audio per cached voice.
        ios = {}
        for s, (stat, dyn, outs) in self.parts.items():
            io = s.io_binding()
            for n in stat:
                io.bind_ortvalue_input(n, block[n])
            ios[s] = io
        self.bindings = ios
        self.active = key
        self.entries[key] = block
        self.entries.move_to_end(key)
        self.switches += 1
        if len(self.entries) > self.capacity:
            self.entries.popitem(last=False)
            self.evictions += 1

    def preload(self, voice):
        with self.lock:
            self.select(checked(voice))

    def first(self, s, x):
        io = self.bindings[s]
        stat, dyn, outs = self.parts[s]
        for n in dyn:
            io.bind_cpu_input(n, x[n])
        io.clear_binding_outputs()
        for n in outs:
            io.bind_output(n, "cuda", 0)
        s.run_with_iobinding(io)
        io.synchronize_outputs()
        return dict(zip(outs, io.get_outputs(), strict=True))

    def run(self, names, x):
        with self.lock:
            self.select(checked(x["voice"]))
            fut = self.pool.submit(self.first, self.b, x)
            try:
                a = self.first(self.a, x)
            finally:
                b = fut.result()
            a.update(b)
            io = self.bindings[self.c]
            for n in self.parts[self.c][1]:
                if n in a:
                    io.bind_ortvalue_input(n, a[n])
                else:
                    io.bind_cpu_input(n, x[n])
            io.clear_binding_outputs()
            for n in names:
                io.bind_output(n, "cpu")
            self.c.run_with_iobinding(io)
            return io.copy_outputs_to_cpu()

    def info(self):
        with self.lock:
            return dict(
                hits=self.hits,
                misses=self.misses,
                switches=self.switches,
                evictions=self.evictions,
                size=len(self.entries),
                capacity=self.capacity,
                payload=len(self.entries) * 149584,
                miss_ms=list(self.miss_ms),
            )

    def clear(self):
        with self.lock:
            self.bindings.clear()
            self.active = None
            self.entries.clear()

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            super().close()
            self.bindings.clear()
            self.active = None
            self.entries.clear()


def register(synth, name, voice):
    """Add a local alias. Never edit a service, checkpoint or voice registry on disk."""
    checked(voice)
    if not isinstance(name, str) or not name:
        raise ValueError("Invalid voice name")
    with synth.lock:
        if name in synth.model._voices or name in synth.voices:
            raise ValueError("Duplicate voice")
        synth.model._voices[name] = voice.reshape(-1).copy()
        synth.voices.append(name)
        assert checked(synth.model._voice_array(name)) == checked(voice)
