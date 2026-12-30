"""Standalone Ukrainian frontend shared by the reference and optimized paths."""

import io, re, threading, textwrap, wave
import numpy as np
from holos_onnx import HolosTTS
from ipa_uk import ipa
from ukrainian_tn import NormalizeOptions, normalize_with
from ukrainian_word_stress import Stressifier, StressSymbol
from bundle import model_path

VOICE = "Speaker_1"
SPEED = 1.0
SAMPLE_RATE = 24000
PHRASE_LIMIT = 140
OPTS = NormalizeOptions("tts_friendly")


def speech_text(text):
    return text.strip()


def normalize_for_speech(text):
    return "\n".join(
        normalize_with(line, OPTS) for line in text.splitlines() if line.strip()
    )


def spoken_stress(stressed):
    return re.sub(r"\b(зали)́(ши́лося)\b", r"\1\2", stressed, flags=re.IGNORECASE)


def phrases(text):
    """Keep short sentences together and split long ones at a clause when possible."""
    for paragraph in text.splitlines():
        group = []
        for clause in re.split(r"(?<=[.!?…,;:])\s+|\s+(?=[—–]\s)", paragraph.strip()):
            for piece in textwrap.wrap(clause, width=PHRASE_LIMIT):
                if group and len(" ".join([*group, piece])) > PHRASE_LIMIT:
                    yield " ".join(group)
                    group.clear()
                group.append(piece)
        if group:
            yield " ".join(group)


class Synthesizer:
    def __init__(self):
        self.lock = threading.Lock()

        from core import opts, provider, H, EP

        self.stress = Stressifier(stress_symbol=StressSymbol.CombiningAcuteAccent)
        self.provider = EP
        self.model = HolosTTS(
            model_path(), providers=provider(H), session_options=opts()
        )
        self.voices = list(self.model.list_voices())
        if (
            VOICE not in self.voices
            or self.model.sample_rate != SAMPLE_RATE
            or self.model.streaming
        ):
            raise RuntimeError("Expected whole-wave 24 kHz ONNX bundle")
        for stage in (
            self.model.encoder_session,
            self.model.prosody_session,
            self.model.decoder_session,
        ):
            if stage.get_providers()[0] != EP:
                raise RuntimeError("CUDA provider unavailable")
        self.synthesize("Добрий день!")

    def synthesize(self, text, voice=VOICE, speed=SPEED):
        if not isinstance(voice, str) or voice not in self.voices:
            raise ValueError("Unknown Holos voice")
        if type(speed) not in (int, float) or not 0.70 <= speed <= 1.30:
            raise ValueError("Speed must be a number between 0.70 and 1.30")
        text = normalize_for_speech(speech_text(text))
        buffer = io.BytesIO()
        with self.lock, wave.open(buffer, "wb") as wav:
            wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            for phrase in phrases(text):
                phones = ipa(spoken_stress(self.stress(phrase)))
                if not phones.strip():
                    continue
                audio = self.model.generate(phones, voice=voice, speed=speed)
                pcm = (np.clip(audio, -1, 1) * 32767).round().astype("<i2")
                wav.writeframes(pcm.tobytes())
            if wav.getnframes() == 0:
                raise ValueError("Text did not produce speech")
        return buffer.getvalue()
