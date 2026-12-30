"""Build once per process. All requests use this one initialized engine."""

import types, os, hashlib, subprocess
from time import perf_counter as now
from pathlib import Path


def self_mem():
    result = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,nounits,noheader",
        ],
        text=True,
    )
    return sum(
        int(v.strip())
        for ln in result.splitlines()
        if ln.strip()
        for k, v in [ln.split(",")]
        if k.strip() == str(os.getpid())
    )


def usage():
    mib = int(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
        ).splitlines()[0]
    )
    rss = (
        int(
            next(
                x
                for x in Path("/proc/self/status").read_text().splitlines()
                if x.startswith("VmRSS:")
            ).split()[1]
        )
        // 1024
    )
    return [mib, rss]


def ready():
    from core import ROOT, EP, HolosTTS
    import pos_env

    pos_env.init()
    import pools, ram_policy, torch

    pools.setup()
    import service as svc
    from labops import patch
    from decoder_lab import folded
    from plan_cache import plans, make, fake
    from pipeline import Ahead
    from twin import Pair
    from fast_ipa import compiled_ipa
    from universal import Shared

    log = []

    def status(label):
        ram_policy.compact(torch)
        log.append([label, ram_policy.ram(), self_mem()])

    status("import")
    # Temporary CPU storage for graph transformations is highest before the first GPU session.
    data = patch(folded((ROOT / "decoder.onnx").read_bytes()))
    if (
        hashlib.sha256(data).hexdigest()
        != "7e160e987686eade64ad2377b3ab18138298d4c80cc2a11f11280aad5992788c"
    ):
        raise ValueError("decoder version")
    decoder = Shared(data, capacity=8)
    del data
    status("decoder")
    decoder.get_providers = decoder.a.get_providers
    sessions = {"decoder": decoder}
    for stage, n in [("encoder", 208), ("prosody", 768)]:
        sessions[stage] = make(plans(stage, n), arena_extend_strategy="kNextPowerOfTwo")
        status(stage)

    def use_ready(path, **kw):
        path = Path(path)
        assert path.parent.resolve() == ROOT.resolve() and path.suffix == ".onnx"
        assert all(
            s.get_providers()[0] == EP
            for s in (decoder.a, decoder.b, decoder.c, decoder.weights)
        )
        return sessions.pop(path.stem)

    # Keep the installed manifest and tokenizer code. Only this private
    # constructor resolves the three prebuilt sessions in place of opening new ones.
    init = HolosTTS.__init__
    custom = types.FunctionType(
        init.__code__,
        dict(init.__globals__, ort=types.SimpleNamespace(InferenceSession=use_ready)),
        init.__name__,
        init.__defaults__,
        init.__closure__,
    )

    class Prepared(HolosTTS):
        __init__ = custom

    old = svc.HolosTTS
    try:
        svc.HolosTTS = Prepared
        s = svc.Synthesizer()
    finally:
        svc.HolosTTS = old
    assert not sessions
    from host import to_host

    to_host(s)
    status("stanza")
    pipe = Ahead(s)
    pipe.ahead = 6
    oldclose = pipe.close

    def close():
        try:
            oldclose()
        finally:
            decoder.close()

    pipe.close = close
    svc.ipa = compiled_ipa(svc.ipa)
    pipe.pair = Pair(s.stress.nlp.processors["pos"].trainer.model)
    pipe.pair.state = True
    from packaudio import bind

    bind(pipe)
    meta = {"steps": log}
    for stage, n in [("encoder", 208), ("prosody", 384)]:
        session = getattr(s.model, stage + "_session")
        start = now()
        for i in range(n, 0, -1):
            if (n - i) % 96 == 0:
                if usage()[0] < 2600:
                    raise RuntimeError("GPU guard")
            session.run(*fake(s.model, i)[stage])
        meta[stage + "_ms"] = round(1000 * (now() - start), 3)
        status("prepared " + stage)
    pipe.synthesize(
        "Вітаю, це перевірка мовлення.\nЯк приємно чути рідну мову!",
        voice="Speaker_1",
        speed=1.0,
    )
    status("ready")
    return s, pipe, meta
