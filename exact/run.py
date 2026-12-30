"""Synthesize a WAV in one process or compare DEFAULT and Exact in two fresh processes."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import io
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import wave


def render(args):
    os.environ.update(
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        OMP_WAIT_POLICY="PASSIVE",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    with ExitStack() as stack:
        start = perf_counter()
        if args.mode == "exact":
            from runtime import ready

            _, synth, _ = ready()
            stack.callback(synth.close)
        else:
            import core
            import torch
            import service

            if torch.__version__ != "2.9.1+cpu":
                raise RuntimeError(
                    "The reference uses CPU Stanza. Install exact/requirements.txt in the main environment."
                )
            synth = service.Synthesizer()
            if args.mode == "default":
                synth.model.decoder_session = core.session(core.D)
                synth.synthesize("Добрий день!")
        init = perf_counter() - start
        elapsed = 0.0
        for index in range(args.repeat):
            start = perf_counter()
            data = synth.synthesize(args.text, voice=args.voice, speed=args.speed)
            elapsed += perf_counter() - start
            if index == 0:
                first = data
            elif data != first:
                raise SystemExit(
                    f"{args.mode} changed the WAV on repetition {index + 1}"
                )
        with wave.open(io.BytesIO(first), "rb") as wav:
            duration = wav.getnframes() / wav.getframerate()
        mean = elapsed / args.repeat
        print(
            f"{args.mode} | setup {init:.3f} s | {args.repeat} calls | mean {mean * 1000:.3f} ms | audio {duration:.3f} s | {duration / mean:.2f}x real time"
        )
        print("WAV SHA-256", sha256(first).hexdigest())
        return first


def compare(args):
    with TemporaryDirectory() as tmp:

        def child(mode):
            path = Path(tmp) / f"{mode}.wav"
            subprocess.run(
                [
                    sys.executable,
                    "-s",
                    "-B",
                    str(Path(__file__).resolve()),
                    "--mode",
                    mode,
                    "--output",
                    str(path),
                    f"--text={args.text}",
                    f"--voice={args.voice}",
                    "--speed",
                    str(args.speed),
                    "--repeat",
                    str(args.repeat),
                ],
                check=True,
            )
            return path.read_bytes()

        reference = child("default")
        candidate = child("exact")
        if candidate != reference:
            offset = next(
                (i for i, (a, b) in enumerate(zip(candidate, reference)) if a != b),
                min(len(candidate), len(reference)),
            )
            raise SystemExit(
                f"WAV mismatch at byte {offset}. DEFAULT {len(reference)} bytes, Exact {len(candidate)} bytes."
            )
        print(f"PASS. All {len(reference)} WAV bytes match DEFAULT for this input.")
        return candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("exact", "default", "heuristic", "compare"), default="exact"
    )
    parser.add_argument("--text", required=True)
    parser.add_argument("--voice", default="Speaker_1")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Compare repeated full syntheses within each process.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New WAV file. Existing files are never replaced.",
    )
    args = parser.parse_args()
    if not args.text.strip() or args.repeat < 1 or not 0.7 <= args.speed <= 1.3:
        parser.error(
            "Supply non-empty text, a positive repeat count and speed from 0.70 to 1.30."
        )
    if args.output.exists():
        parser.error(f"{args.output} already exists")
    if not __debug__:
        parser.error("Assertions are required. Run without -O.")
    data = compare(args) if args.mode == "compare" else render(args)
    with args.output.open("xb") as wav:
        wav.write(data)


if __name__ == "__main__":
    main()
