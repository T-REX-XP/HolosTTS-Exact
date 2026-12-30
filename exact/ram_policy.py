"""Pinned ORT and Linux. The sessions are used eagerly and NEVER reconfigured after construction."""

import ctypes, tempfile, gc
from pathlib import Path

events = []


def trim():
    gc.collect()
    libc = ctypes.CDLL(None)
    libc.malloc_trim(0)


def create_session(ort, model, options, providers):
    if not isinstance(model, bytes):
        return ort.InferenceSession(model, sess_options=options, providers=providers)
    kind = (
        "front"
        if b"lab.plans" in model
        else "branch"
        if b"epilogue" in model
        or any(b in model for b in (b"TripleAct", b"BranchFinish", b"SingleAct"))
        else "weights"
    )
    cfg = providers[0][1]
    if kind != "branch":
        cfg["arena_extend_strategy"] = "kSameAsRequested"
    events.append([kind, len(model), cfg.get("arena_extend_strategy")])
    # Bytes live only through InferenceSession construction. Retire the temporary
    # file immediately. Provider changes require a fresh process.
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="holos-session-") as folder:
        path = Path(folder) / "model.onnx"
        with path.open("xb") as f:
            f.write(model)
        assert path.stat().st_size == len(model)
        session = ort.InferenceSession(
            str(path), sess_options=options, providers=providers
        )
        session.disable_fallback()
    return session


def compact(torch):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    trim()


def ram():
    status = Path("/proc/self/status").read_text().splitlines()
    return {
        line.split(":")[0]: int(line.split()[1])
        for line in status
        if line.startswith(("VmHWM:", "VmRSS:", "RssAnon:"))
    }
