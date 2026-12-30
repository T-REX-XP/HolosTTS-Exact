"""Use the same WAV parameters as the service. Fresh output bytes each call."""

import ctypes as ct
from pathlib import Path
import io, wave, contextlib
import numpy as np

conv = ct.CDLL(str(Path(__file__).resolve().parent / "pcm.so")).convert
conv.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
conv.restype = ct.c_int


def pcm(x):
    if x.dtype != np.float32 or not x.flags.c_contiguous:
        raise ValueError("Expected contiguous float32")
    out = np.empty(x.size, dtype="<i2")
    if conv(x.ctypes.data, out.ctypes.data, x.size) != 0:
        raise ValueError("Nonfinite audio or non-default rounding")
    return out


def bind(engine):
    import service as svc

    def synthesize(text, voice=svc.VOICE, speed=svc.SPEED):
        if not isinstance(voice, str) or voice not in engine.synth.voices:
            raise ValueError("Unknown voice")
        if type(speed) not in (float, int) or not 0.70 <= speed <= 1.30:
            raise ValueError("Invalid speed")
        parts = list(svc.phrases(svc.normalize_for_speech(svc.speech_text(text))))
        buf = io.BytesIO()
        with engine.synth.lock, wave.open(buf, "wb") as wav:
            wav.setparams((1, 2, svc.SAMPLE_RATE, 0, "NONE", "not compressed"))
            with contextlib.closing(engine._audio(parts, voice, speed)) as chunks:
                for audio in chunks:
                    wav.writeframesraw(memoryview(pcm(audio)).cast("B"))
            if not wav.getnframes():
                raise ValueError("No speech")
        return buf.getvalue()

    engine.synthesize = synthesize


if __name__ == "__main__":
    rng = np.random.default_rng(27)
    a = (np.arange(-32768, 32768, dtype=np.float32) + 0.5) / np.float32(32767.0)
    a = np.concatenate(
        (
            a,
            np.nextafter(a, np.float32(-np.inf)),
            np.nextafter(a, np.float32(np.inf)),
            rng.standard_normal(1048576, dtype=np.float32),
        )
    )
    for r in range(16):
        x = a[r:]
        assert (
            pcm(x).tobytes()
            == (np.clip(x, -1, 1) * 32767).round().astype("<i2").tobytes()
        )
    print("ok", a.size)
