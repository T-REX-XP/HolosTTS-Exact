"""Only sequential sessions share an arena. B has an independent allocator. One model per process."""

import ctypes
from pathlib import Path


def setup():
    from core import EP
    import ram_policy as pol

    name = str(Path(__file__).resolve().parent / "arenas.so")
    from core import opts

    key = opts()
    key.register_custom_ops_library(name)
    u = ctypes.CDLL(name).unregister_pool
    u.restype = ctypes.c_char_p
    u.argtypes = []
    streams = []
    old = pol.create_session

    def build(ort, data, opt, providers):
        if not isinstance(data, bytes):
            raise ValueError("Expected generated ONNX")
        info = ort.OrtMemoryInfo(
            "Cuda", ort.OrtAllocatorType.ORT_ARENA_ALLOCATOR, 0, ort.OrtMemType.DEFAULT
        )
        cfg = ort.OrtArenaCfg(
            {
                "arena_extend_strategy": 0,
                "max_power_of_two_extend_bytes": 16 << 20,
                "max_dead_bytes_per_chunk": 64 << 10,
            }
        )
        i = len(pol.events)
        # Only sequential usage in this exact graph and engine. Reject a different topology.
        expected = (19551522, 131042978, 18314776, 42881595)
        if i < 4:
            if len(data) != expected[i]:
                raise ValueError("Unexpected decoder graph")
            if i in (1, 2, 3):
                streams.append(providers[0][1]["user_compute_stream"])
                if i == 3 and (streams[0] != streams[2] or streams[0] == streams[1]):
                    raise ValueError("Unsupported CUDA streams")
        elif i >= 6 or b"lab.plans" not in data:
            raise ValueError("Unexpected graph order")
        if i in (0, 4):
            ort.create_and_register_allocator_v2(EP, info, {}, cfg)
        opt.add_session_config_entry(
            "session.use_device_allocator_for_initializers", "1"
        )
        if i != 2:
            opt.add_session_config_entry("session.use_env_allocators", "1")
        result = old(ort, data, opt, providers)
        if i in (3, 5):
            err = u()
            if err:
                raise RuntimeError(err)
        return result

    pol.create_session = build
