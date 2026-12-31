"""Synthesize a Ukrainian utterance on a Jetson Nano with streamed Holos audio."""

import argparse
from contextlib import contextmanager, nullcontext
import gzip
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np
import onnxruntime as ort

if __package__:
    from .prepare import DEFAULT_CACHE, ORT_DIR, ROOT
else:
    from prepare import DEFAULT_CACHE, ORT_DIR, ROOT

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def holos_model_class():
    # The app can have the upstream Holos package loaded for its legacy engines.
    name = "_holos_exact_onnx"
    if name not in sys.modules:
        path = ROOT / "holos_onnx/python/src/holos_onnx/__init__.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            del sys.modules[name]
            raise
    return sys.modules[name].HolosTTS


class WindowSession:
    """Adapt upstream ORT-style window requests to the ARM64 decoder process."""

    def __init__(self, cache, backend, profile=None):
        lib = str(cache / ORT_DIR / "lib")
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (lib, env.get("LD_LIBRARY_PATH"))))
        command = [str(cache / "holos_window"), str(cache / "decoder-legacy.onnx"), backend]
        if profile is not None:
            command.append(str(profile.resolve()))
        self.backend = backend
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        if self.process.stdout.readline() != b"READY\n":
            self.close()
            raise RuntimeError(f"Native {backend} window decoder failed to initialize")

    def get_providers(self):
        return ["CUDAExecutionProvider"] if self.backend == "cuda" else ["CPUExecutionProvider"]

    def run(self, outputs, feed):
        if outputs != ["audio"]:
            raise ValueError(f"Unknown decoder outputs: {outputs}")
        frame_indices = feed["frame_to_token"]
        frames = frame_indices.size
        aligned = np.take(feed["acoustic_tokens"], frame_indices, axis=2)
        writer = self.process.stdin
        reader = self.process.stdout
        writer.write(f"{frames}\n".encode("ascii"))
        for value in (aligned, feed["f0"], feed["energy"], feed["source"], feed["voice"]):
            writer.write(np.ascontiguousarray(value, dtype="<f4").tobytes())
        writer.flush()
        samples = frames * 600
        if reader.readline() != f"OK {samples}\n".encode("ascii"):
            raise RuntimeError("The native window decoder rejected the request")
        data = reader.read(samples * 4)
        if len(data) != samples * 4:
            raise RuntimeError("The native window decoder returned truncated audio")
        return (np.frombuffer(data, dtype="<f4").reshape(1, samples),)

    def close(self):
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def build_text_frontend(cache, ipa_mode):
    sys.path.insert(0, str(cache / "liltts/src"))
    from liltts import stress_lite, ukrainian
    from ipa_uk import ipa

    if ipa_mode == "fast":
        from exact.fast_ipa import compiled_ipa

        ipa = compiled_ipa(ipa)
    with gzip.open(cache / "stress.bin.gz", "rb") as stream:
        stress = stress_lite.DictionaryStress(stress_lite.install(stream.read()), stress_symbol="´")

    def phonemize(text):
        return ipa(stress(ukrainian.normalize(text).replace("ˈ", "´")))

    return phonemize


def load_model(cache, frontend, window):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return holos_model_class()(
        cache / frontend, streaming=True, session_options=options, streaming_decoder=window
    )


class StreamingEngine:
    """Keep the text frontend and native window session resident between jobs."""

    rate = 24000
    max_chars = 240

    def __init__(self, cache, frontend, window_factory, voice_pack):
        self.cache = Path(cache)
        self.frontend = frontend
        self.window_factory = window_factory
        self.voice_pack = Path(voice_pack)
        self.window = None
        self.model = None

    def stream(self, text, speaker, speed=1.0):
        if self.model is None:
            self.phonemize = build_text_frontend(self.cache, "fast")
            with np.load(self.voice_pack, allow_pickle=False) as pack:
                self.voices = dict(zip(pack["names"].tolist(), pack["values"]))
            self.window = self.window_factory()
            try:
                self.model = load_model(self.cache, self.frontend, self.window)
            except Exception:
                self.close()
                raise
        phones = self.phonemize(text)
        if not phones.strip():
            raise ValueError("Text did not produce any phonemes")
        yield from self.model.stream(phones, voice=self.voices[speaker], speed=speed)

    def close(self):
        self.model = None
        if self.window is not None:
            self.window.close()
            self.window = None


def pcm16(audio):
    return np.rint(np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()


@contextmanager
def wav_writer(path, sample_rate):
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        staged = Path(work) / path.name
        with wave.open(str(staged), "wb") as wav:
            wav.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
            yield wav.writeframesraw
        staged.replace(path)


def discard(_):
    pass


def synthesize(model, frontend, text, voice, speed, write):
    start = time.perf_counter()
    phonemes = frontend(text)
    text_seconds = time.perf_counter() - start
    if not phonemes.strip():
        raise ValueError("Text did not produce any phonemes")
    first_pcm = None
    samples = chunks = 0
    for audio in model.stream(phonemes, voice=voice, speed=speed):
        write(pcm16(audio))
        if first_pcm is None:
            first_pcm = time.perf_counter() - start
        samples += audio.size
        chunks += 1
    if not samples:
        raise RuntimeError("No audio was synthesized")
    elapsed = time.perf_counter() - start
    duration = samples / model.sample_rate
    return {
        "first_pcm_seconds": round(first_pcm, 4), "synthesis_seconds": round(elapsed, 4),
        "text_seconds": round(text_seconds, 4), "audio_seconds": round(duration, 4),
        "real_time_factor": round(elapsed / duration, 4), "chunks": chunks,
    }


def main(window_factory=WindowSession, backends=("cuda", "cpu"), description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--text-file", type=Path, help="UTF-8 text file, or - for stdin")
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--wav", type=Path)
    output.add_argument("--pcm-stdout", action="store_true", help="raw signed 16-bit mono at 24 kHz")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--frontend", choices=("int8", "fp32"), default="int8")
    parser.add_argument("--backend", choices=backends, default=backends[0])
    parser.add_argument("--ipa", choices=("fast", "reference"), default="fast")
    parser.add_argument("--phonemes", action="store_true", help="input is already Holos phonemes")
    parser.add_argument("--voice", help="Holos preset name")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--runs", type=int, default=1, help="repeat in one process, writing the last pass")
    parser.add_argument("--profile", type=Path, help="native ORT JSON profile prefix")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least one")
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be a positive finite number")
    text = args.text
    if text is None:
        text = sys.stdin.read() if args.text_file == Path("-") else args.text_file.read_text(encoding="utf-8")
    if not text.strip():
        parser.error("Provide a non-empty utterance")

    def write_stdout(data):
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()

    def identity(text):
        return text

    try:
        started = time.perf_counter()
        cache = args.cache.resolve()
        phonemize = identity if args.phonemes else build_text_frontend(cache, args.ipa)
        with window_factory(cache, args.backend, args.profile) as window:
            model = load_model(cache, args.frontend, window)
            load_seconds = time.perf_counter() - started
            runs = []
            for index in range(args.runs):
                last = index == args.runs - 1
                sink = nullcontext(discard)
                if last:
                    sink = wav_writer(args.wav, model.sample_rate) if args.wav else nullcontext(write_stdout)
                with sink as write:
                    runs.append(synthesize(model, phonemize, text, args.voice, args.speed, write))
    except BrokenPipeError:
        return 1
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Holos Jetson: {error}\n")
    print(json.dumps({
        "backend": args.backend, "frontend": args.frontend,
        "sample_rate": model.sample_rate, "load_seconds": round(load_seconds, 4),
        "frontend_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "decoder_peak_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        "runs": runs,
    }), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
