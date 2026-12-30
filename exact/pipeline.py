"""One owner each for text preparation, encoder/prosody and decoding."""

from concurrent.futures import ThreadPoolExecutor
from collections import deque
import torch, numpy as np
import service as svc
from stress_only import optimized


class Pipeline:
    def __init__(self, synth):
        self.synth = synth
        self.stress = optimized(synth.stress)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts-phrases")
        self.encoder = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="tts-encoder"
        )
        self.prep_stream = torch.cuda.Stream(priority=-3)

    def prepare(self, phrase):
        with torch.cuda.stream(self.prep_stream), torch.inference_mode():
            return svc.ipa(svc.spoken_stress(self.stress(phrase)))

    def close(self):
        self.encoder.shutdown(wait=True, cancel_futures=True)
        self.pool.shutdown(wait=True, cancel_futures=True)

    def _encode(self, pending, voice, speed):
        phones = pending.result()
        if phones.strip():
            return self.synth.model._encode(phones, voice, speed)

    def _audio(self, parts, voice, speed):
        if not parts:
            return
        model = self.synth.model
        # Single phrase bypasses both pools. For a longer answer the worker
        # prepares at most two phrases ahead of the current audio.
        if len(parts) == 1:
            phones = self.prepare(parts[0])
            if phones.strip():
                yield model.generate(phones, voice=voice, speed=speed)
            return
        waiting = []
        try:
            pending = self.pool.submit(self.prepare, parts[0])
            waiting.append(pending)
            encoded = self.encoder.submit(self._encode, pending, voice, speed)
            waiting.append(encoded)
            for i in range(len(parts)):
                if i + 1 < len(parts):
                    following = self.pool.submit(self.prepare, parts[i + 1])
                    waiting.append(following)
                enc = encoded.result()
                if i + 1 < len(parts):
                    encoded = self.encoder.submit(self._encode, following, voice, speed)
                    waiting.append(encoded)
                waiting = [item for item in waiting if not item.done()]
                if enc is not None:
                    audio = model._decode_exact(enc)
                    if not np.isfinite(audio).all():
                        raise RuntimeError("HolosTTS ONNX decoder produced NaN or Inf")
                    yield np.ascontiguousarray(audio)
        finally:
            for item in waiting:
                if not item.cancel():
                    item.exception()


class Ahead(Pipeline):
    ahead = 6

    def _audio(self, parts, voice, speed):
        if len(parts) <= 1 or self.ahead < 2:
            yield from super()._audio(parts, voice, speed)
            return
        pending = deque()
        idx = 0

        def append(i):
            text = self.pool.submit(self.prepare, parts[i])
            try:
                enc = self.encoder.submit(self._encode, text, voice, speed)
            except BaseException:
                if not text.cancel():
                    text.exception()
                raise
            pending.append((text, enc))

        try:
            while pending or idx < len(parts):
                while idx < len(parts) and len(pending) < self.ahead:
                    append(idx)
                    idx += 1
                text, enc = pending.popleft()
                result = enc.result()
                if result is not None:
                    a = self.synth.model._decode_exact(result)
                    if not np.isfinite(a).all():
                        raise RuntimeError("Invalid signal")
                    yield np.ascontiguousarray(a)
        finally:
            for pair in reversed(pending):
                for task in reversed(pair):
                    if not task.cancel():
                        task.exception()
