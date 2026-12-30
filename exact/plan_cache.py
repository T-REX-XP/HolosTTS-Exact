from core import ROOT
from graph_meta import graph
from decoder_lab import fields, kv, slices, rec
from pathlib import Path
from ipa_uk import ipa
import hashlib, numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = {
    "encoder": "948e4ebcc0fac1c8a31f5804d65459275a841cffff78e75d11b4fb14ae183060",
    "prosody": "ac5ca06e46b4e4c44670ecb94744e4f5d4214931bfb070b1c63e9f50dbe5e901",
}


def plans(stage, limit, which="all"):
    d = (ROOT / (stage + ".onnx")).read_bytes()
    if hashlib.sha256(d).hexdigest() != SOURCE[stage]:
        raise ValueError(stage)
    graph_nodes, w = graph(d)
    start, end = next((a, b) for f, a, b in fields(d, 0, len(d)) if f == 7)
    h = b"".join(d[s:b] for f, s, a, b in slices(d, 0, len(d)) if f != 7)
    h += kv(8, kv(1, "lab.plans") + kv(2, 1))
    import secrets

    base = secrets.randbits(49) * 1024
    families = {}
    changed = {}
    for i, (name, op, ins, out, attr) in enumerate(graph_nodes):
        if op != "Conv":
            continue
        if which == "wide" and attr["group"] != [1]:
            continue
        assert (
            attr["strides"] == [1]
            and attr["dilations"] == [1]
            and sum(attr["pads"]) == w[ins[1]][-1] - 1
        )
        # Up to one shared bank per session and exact filter geometry.
        family = (tuple(w[ins[1]]), len(ins), attr["group"][0], attr["pads"][0])
        fid = families.setdefault(family, base + len(families))
        attrs = dict(
            family=fid,
            width_factor=1,
            max_length=limit,
            pad=attr["pads"][0],
            groups=attr["group"][0],
        )
        body = (
            rec(1, ins)
            + rec(2, out)
            + kv(3, "cached_" + name)
            + kv(4, "PlanConv" + str(len(ins)))
            + kv(7, "lab.plans")
        )
        for key, value in attrs.items():
            body += kv(5, kv(1, key) + kv(3, int(value)) + kv(20, 2))
        changed[i] = kv(1, body)
    parts = []
    i = -1
    for f, s, a, b in slices(d, start, end):
        if f == 1:
            i += 1
            if i in changed:
                parts.append(changed[i])
                continue
        parts.append(d[s:b])
    return h + kv(7, b"".join(parts))


def make(data, **kwargs):
    from core import session, H, opts

    o = opts()
    o.register_custom_ops_library(str(HERE / "compact.so"))
    return session(H, o, data, **kwargs)


def fake(m, n):
    f = m.tokenizer.encode_with_boundaries(
        ipa("Сього́дні я переві́рив, як звучи́ть украї́нська мо́ва.")
    )
    rng = np.random.default_rng(n)
    tokens = np.ascontiguousarray(rng.choice(f, size=(1, n)))
    v = m._voice_array("Speaker_1")
    return {
        "encoder": (
            ["acoustic_tokens", "prosodic_tokens", "durations"],
            {"tokens": tokens, "voice": v, "speed": np.array([1.0], "f")},
        ),
        "prosody": (
            ["f0", "energy"],
            {
                "prosodic_tokens": rng.standard_normal((1, 60, 512), dtype=np.float32),
                "voice": v,
                "frame_to_token": (np.arange(n) * 60 // n).astype("int64"),
            },
        ),
    }
