"""Prepare Holos assets for ARM64 CPU and RK3588 acoustic streaming."""

import argparse
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jetson.prepare import (
    DEFAULT_CACHE, MODEL_REV, WINDOW_SHA256, asset, prepare_decoder, prepare_frontend,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--frontend", choices=("int8", "fp32"), default="int8")
    parser.add_argument("--reuse-research", type=Path, help="existing nv-jetson-tts checkout")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--reuse-split", type=Path, metavar="DIRECTORY",
                        help="copy the acoustic.rknn and vocoder.onnx from prepare-cm5-holos.sh")
    choice.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() != "aarch64":
        parser.error("prepare the runtime on Linux ARM64")

    cache = args.cache.resolve()
    research = args.reuse_research.resolve() / ".cache" if args.reuse_research else None
    prepare_frontend(cache, args.frontend, research)
    prepare_decoder(cache, research)
    names = ("acoustic.rknn", "vocoder.onnx")
    if args.cpu_only or all((cache / name).is_file() for name in names):
        return
    with tempfile.TemporaryDirectory(dir=cache) as work:
        work = Path(work)
        if args.reuse_split is not None:
            for name in names:
                shutil.copyfile(args.reuse_split / name, work / name)
        else:
            from jetson.convert import convert

            source = cache / "decoder_window.onnx"
            asset(source, f"https://huggingface.co/patriotyk/HolosTTS/resolve/{MODEL_REV}/onnx/decoder_window.onnx",
                  sha256=WINDOW_SHA256)
            fixed = work / "window.onnx"
            convert(source, fixed, frames=80)
            for script, model in (("split.py", fixed), ("compile.py", fixed.with_suffix(".acoustic.onnx"))):
                subprocess.run([sys.executable, str(Path(__file__).with_name(script)), str(model)], check=True)
            fixed.with_suffix(".acoustic.rknn").rename(work / names[0])
            fixed.with_suffix(".vocoder.onnx").rename(work / names[1])
        for name in names:
            (work / name).replace(cache / name)
    print(f"Prepared RK3588 acoustic graph and FP32 vocoder in {cache}")


if __name__ == "__main__":
    main()
