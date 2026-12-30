"""Build the four shared libraries for HolosTTS Exact on Linux x86-64.

Run with the Python environment containing NVIDIA CUDA 13 and cuDNN 9.
The default build downloads only three pinned ONNX Runtime C headers.
HOLOS_ORT_INCLUDE points to a directory containing all three for offline builds.
HOLOS_NVIDIA_DIR overrides the Python environment's site-packages/nvidia root.
"""

import argparse
import ctypes as ct
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sysconfig
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent
ORT_URL = "https://raw.githubusercontent.com/microsoft/onnxruntime/v1.32.0/include/onnxruntime/core/session/"
HEADERS = {
    "onnxruntime_c_api.h": "4a8df643e1667147db6a9de16570aac452cc17fb2423984530c964363d6ff5f8",
    "onnxruntime_ep_c_api.h": "7ca769301114baeb8cb7e0aed901b44a0b3726079fd908daada68fb47bd33bb2",
    "onnxruntime_error_code.h": "5ce3b054e798eced8d14f5b86e98692fd33470463f96194ce0700a2d53dd8721",
}


def stage_headers(work):
    cache = os.environ.get("HOLOS_ORT_INCLUDE")
    for name, expected in HEADERS.items():
        if cache:
            data = (Path(cache) / name).read_bytes()
        else:
            with urllib.request.urlopen(ORT_URL + name, timeout=30) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(
                f"Header checksum mismatch: {name} (expected ONNX Runtime 1.32.0)"
            )
        (work / name).write_bytes(data)


def compile_cuda(cuda):
    """Compile only sm_86, using the same NVRTC flags as the reference build."""
    lib = ct.CDLL(str(cuda / "lib/libnvrtc.so.13"))
    program = ct.c_void_p()
    lib.nvrtcGetErrorString.restype = ct.c_char_p

    def check(code):
        if code:
            raise RuntimeError(lib.nvrtcGetErrorString(code).decode(errors="replace"))

    def output(name):
        size = ct.c_size_t()
        check(getattr(lib, "nvrtcGet" + name + "Size")(program, ct.byref(size)))
        buf = ct.create_string_buffer(size.value)
        check(getattr(lib, "nvrtcGet" + name)(program, buf))
        return buf.raw

    source = (ROOT / "epilogue.cu").read_bytes()
    check(lib.nvrtcCreateProgram(ct.byref(program), source, b"exact.cu", 0, None, None))
    try:
        flags = (
            b"--gpu-architecture=sm_86",
            b"--std=c++17",
            b"--ftz=false",
            b"--ptxas-options=-v",
        )
        result = lib.nvrtcCompileProgram(
            program, len(flags), (ct.c_char_p * len(flags))(*flags)
        )
        if result:
            print(output("ProgramLog").rstrip(b"\0").decode(errors="replace"))
            check(result)
        return output("CUBIN")
    finally:
        lib.nvrtcDestroyProgram(ct.byref(program))


def build():
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise SystemExit(
            "HolosTTS Exact requires Linux x86-64 with AVX2 and an sm_86 GPU"
        )
    nvidia = Path(
        os.environ.get(
            "HOLOS_NVIDIA_DIR", Path(sysconfig.get_path("purelib")) / "nvidia"
        )
    ).resolve()
    cuda, cudnn = nvidia / "cu13", nvidia / "cudnn"
    for path in (
        cuda / "include/cuda.h",
        cuda / "lib/libnvrtc.so.13",
        cudnn / "include/cudnn_ops.h",
        cudnn / "lib/libcudnn.so.9",
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Check NVIDIA wheels or HOLOS_NVIDIA_DIR."
            )
    targets = {
        "epilogue": ["-l:libcuda.so.1"],
        "compact": [
            "-I" + str(cudnn / "include"),
            "-L" + str(cudnn / "lib"),
            "-l:libcudnn.so.9",
        ],
        "arenas": [],
        "pcm": ["-mavx2", "-ffp-contract=off"],
    }
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        work = Path(tmp)
        stage_headers(work)
        print("Compiling sm_86 kernels with NVRTC", flush=True)
        cubin = compile_cuda(cuda)
        (work / "epilogue.inc").write_text(",".join(map(str, cubin)), encoding="ascii")
        # Isolate generated includes from stale builds in the source directory.
        for name, flags in targets.items():
            print(f"Building {name}.so", flush=True)
            source = name + ".cc"
            shutil.copyfile(ROOT / source, work / source)
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-shared",
                    "-O3",
                    "-fPIC",
                    "-I" + str(cuda / "include"),
                    source,
                    *flags,
                    "-o",
                    name + ".so",
                ],
                check=True,
                cwd=work,
            )
        for name in targets:
            (work / (name + ".so")).replace(ROOT / (name + ".so"))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    build()
