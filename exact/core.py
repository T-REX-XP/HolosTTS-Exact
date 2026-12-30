"""Fixed CUDA provider settings shared by the graph builders."""

import subprocess
from importlib.metadata import version
from bundle import model_path

if not __debug__:
    raise RuntimeError("Do not disable graph checks with -O")
ROOT = model_path()


def memory_guard():
    mib = int(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
        ).splitlines()[0]
    )
    if mib < 2400:
        raise RuntimeError("Not enough GPU headroom")


memory_guard()

import onnxruntime as ort
from holos_onnx import HolosTTS

H, D, X = "HEURISTIC", "DEFAULT", "EXHAUSTIVE"
if version("holos-tts-onnx") != "0.4" or ort.__version__ != "1.32.0":
    raise RuntimeError("Expected holos-tts-onnx 0.4 and ONNX Runtime GPU 1.32.0")
EP = "CUDAExecutionProvider"
ort.set_default_logger_severity(3)
HolosTTS._preload_gpu_libraries([EP])


def opts():
    o = ort.SessionOptions()
    o.intra_op_num_threads = 2
    o.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return o


def provider(algo, **kwargs):
    config = dict(
        device_id=0,
        cudnn_conv_algo_search=algo,
        cudnn_conv_use_max_workspace="0",
        arena_extend_strategy="kSameAsRequested",
    )
    config.update(kwargs)
    return [(EP, config)]


def session(algo, options=None, model=None, **kwargs):
    from ram_policy import create_session

    s = create_session(
        ort,
        model or str(ROOT / "decoder.onnx"),
        options or opts(),
        provider(algo, **kwargs),
    )
    assert (
        s.get_providers()[0] == EP
        and s.get_provider_options()[EP]["cudnn_conv_algo_search"] == algo
    )
    return s
