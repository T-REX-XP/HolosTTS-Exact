"""Prepare pinned Holos streaming assets and build the Jetson decoder bridge."""

import argparse
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT / ".jetson-cache"
MODEL_REV = "5d40fbaa99e55ebd3359a161bc86728ffdbd5c5f"
LILTTS_REV = "d8733ce1f804728e520334f62e468b21a3ba8883"
STRESS_REV = "b90c3b40bf8aa8c42d68a0ba4537e8d06c985d84"
ORT_DIR = "onnxruntime-linux-aarch64-gpu-1.11.0"
ORT_SHA256 = "36eded935551e23aead09d4173bdf0bd1e7b01fdec15d77f97d6e34029aa60d7"
WINDOW_SHA256 = "d75b9820a694a8bd6468aa6925817603f0853e2f906afd34cb3723772f65ee64"
LEGACY_WINDOW_SHA256 = "33661520fd6c12f47c2e2694aa3a81c308359fb5677ac805dfcc241cf393530e"
STRESS_SHA256 = "49c4f452e063183c12859caf546d447ddd9268a83146a974c0f2205858cd3e39"
FRONTEND_FILES = ("holos_onnx.json", "voices.npz", "encoder.onnx", "prosody.onnx", "source.onnx")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, sha256):
    if sha256 is not None and digest(path) != sha256:
        raise ValueError(f"SHA-256 mismatch: {path}")


def asset(path, url, *, existing=None, sha256=None):
    if path.is_file():
        verify(path, sha256)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if existing is not None and existing.is_file():
        verify(existing, sha256)
        path.symlink_to(existing)
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        staged = Path(work) / path.name
        print(f"Downloading {path.name}", flush=True)
        with urllib.request.urlopen(url, timeout=60) as response, staged.open("wb") as stream:
            length = response.headers.get("Content-Length")
            shutil.copyfileobj(response, stream)
        if length is not None and staged.stat().st_size != int(length):
            raise RuntimeError(f"Incomplete download: {url}")
        verify(staged, sha256)
        staged.replace(path)


def prepare_frontend(cache, frontend, research=None):
    cache.mkdir(parents=True, exist_ok=True)
    model_url = f"https://huggingface.co/patriotyk/HolosTTS/resolve/{MODEL_REV}"
    folder = "onnx-int8" if frontend == "int8" else "onnx"
    for name in FRONTEND_FILES:
        asset(
            cache / frontend / name, f"{model_url}/{folder}/{name}",
            existing=research / f"models/holos-{frontend}" / name if research else None,
        )
    asset(
        cache / "stress.bin.gz",
        f"https://huggingface.co/skypro1111/liltts/resolve/{STRESS_REV}/web/stress.bin.gz",
        existing=research / "models/liltts/stress.bin.gz" if research else None,
        sha256=STRESS_SHA256,
    )
    liltts = cache / "liltts"
    if not liltts.exists():
        cached_liltts = research / "liltts" if research else None
        if cached_liltts and (cached_liltts / ".git").exists():
            revision = subprocess.check_output(
                ["git", "-C", str(cached_liltts), "rev-parse", "HEAD"], text=True
            ).strip()
            if revision != LILTTS_REV:
                raise ValueError(f"Unexpected liltts checkout revision: {revision}")
            liltts.symlink_to(cached_liltts, target_is_directory=True)
        else:
            with tempfile.TemporaryDirectory(dir=cache) as work:
                clone = Path(work) / "liltts"
                subprocess.run(
                    ["git", "clone", "--no-checkout", "https://github.com/skypro1111/liltts.git", str(clone)],
                    check=True,
                )
                subprocess.run(["git", "-C", str(clone), "checkout", "--detach", LILTTS_REV], check=True)
                clone.replace(liltts)

def prepare_decoder(cache, research=None):
    decoder = cache / "decoder-legacy.onnx"
    existing = research / "holos-accelerator/decoder_cuda.onnx" if research else None
    if decoder.is_file():
        return decoder
    if existing and existing.is_file():
        verify(existing, LEGACY_WINDOW_SHA256)
        decoder.symlink_to(existing)
    else:
        source = cache / "decoder_window.onnx"
        model_url = f"https://huggingface.co/patriotyk/HolosTTS/resolve/{MODEL_REV}"
        asset(source, f"{model_url}/onnx/decoder_window.onnx", sha256=WINDOW_SHA256)
        if __package__:
            from .convert import convert
        else:
            from convert import convert

        with tempfile.TemporaryDirectory(dir=cache) as work:
            staged = Path(work) / decoder.name
            convert(source, staged)
            staged.replace(decoder)
    return decoder


def prepare(cache, frontend, research):
    prepare_frontend(cache, frontend, research)
    runtime = cache / ORT_DIR
    if not (runtime / "lib/libonnxruntime.so").is_file():
        archive = cache / "ort-gpu.tar.bz2"
        asset(
            archive, f"https://github.com/csukuangfj/onnxruntime-libs/releases/download/v1.11.0/{ORT_DIR}.tar.bz2",
            sha256=ORT_SHA256, existing=research / "ort111gpu/ort.tar.bz2" if research else None,
        )
        with tempfile.TemporaryDirectory(dir=cache) as work:
            subprocess.run(["tar", "-xjf", str(archive), "-C", work], check=True)
            (Path(work) / ORT_DIR).replace(runtime)

    prepare_decoder(cache, research)

    binary = cache / "holos_window"
    with tempfile.TemporaryDirectory(dir=cache) as work:
        staged = Path(work) / binary.name
        subprocess.run(
            [
                os.environ.get("CXX", "g++"), "-std=c++14", "-O3",
                str(Path(__file__).with_name("window.cpp")),
                "-I", str(runtime / "include"), "-L", str(runtime / "lib"),
                "-lonnxruntime", "-o", str(staged),
            ],
            check=True,
        )
        staged.replace(binary)
    print(f"Prepared {frontend} frontend and FP32 decoder in {cache}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--frontend", choices=("int8", "fp32"), default="int8")
    parser.add_argument("--reuse-research", type=Path, metavar="CHECKOUT",
                        help="use prepared assets from an nv-jetson-tts checkout")
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() != "aarch64":
        parser.error("build the native bridge on Linux ARM64")
    prepare(args.cache.resolve(), args.frontend,
            args.reuse_research.resolve() / ".cache" if args.reuse_research else None)


if __name__ == "__main__":
    main()
