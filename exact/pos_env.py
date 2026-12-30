"""Load the same CUDA libraries as TTS and a locally installed CUDA build of torch."""

from pathlib import Path
import sys, os, ctypes


def init():
    if "torch" in sys.modules:
        raise RuntimeError("Import before torch")
    import sysconfig

    root = Path(
        os.environ.get(
            "HOLOS_NVIDIA_DIR", Path(sysconfig.get_path("purelib")) / "nvidia"
        )
    ).resolve()
    a = root / "cu13/lib"
    b = root / "cudnn/lib"
    global libs
    libs = [
        ctypes.CDLL(str(x), mode=ctypes.RTLD_GLOBAL)
        for x in (
            a / "libcudart.so.13",
            a / "libnvJitLink.so.13",
            a / "libcublasLt.so.13",
            a / "libcublas.so.13",
            a / "libcufft.so.12",
            a / "libcurand.so.10",
            a / "libnvrtc.so.13",
            b / "libcudnn.so.9",
        )
    ]
    if not os.environ.get("HOLOS_TORCH_DIR"):
        raise RuntimeError(
            "Set HOLOS_TORCH_DIR to the CUDA torch site-packages directory."
        )
    extra = Path(os.environ["HOLOS_TORCH_DIR"]).resolve()
    if not (extra / "torch" / "__init__.py").is_file():
        raise RuntimeError("HOLOS_TORCH_DIR must contain the CUDA torch package.")
    sys.path.insert(0, str(extra))
    try:
        import torch
    finally:
        sys.path.remove(str(extra))
    if torch.__version__ != "2.9.1+cu130" or not torch.cuda.is_available():
        raise RuntimeError("Unexpected torch")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if any(
        str(root) not in row
        for row in Path("/proc/self/maps").read_text().splitlines()
        if "/libcublas" in row or "/libcudnn" in row
    ):
        raise RuntimeError("Mixed CUDA libraries")
