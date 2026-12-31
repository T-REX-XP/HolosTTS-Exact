"""Stream Holos speech with RK3588 acoustic acceleration and an FP32 vocoder."""

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jetson.run import main


class WindowSession:
    def __init__(self, cache, backend, profile=None):
        self.cache = Path(cache)
        self.fixed_width = backend == "npu"
        self.acoustic = self.vocoder = self.cpu = None
        self.options = ort.SessionOptions()
        self.options.intra_op_num_threads = 4
        self.options.inter_op_num_threads = 1
        self.options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        if profile is not None:
            self.options.enable_profiling = True
            self.options.profile_file_prefix = str(profile)
        if self.fixed_width:
            from rknnlite.api import RKNNLite

            self.acoustic = RKNNLite()
            try:
                status = self.acoustic.load_rknn(str(cache / "acoustic.rknn"))
                if status != 0:
                    raise RuntimeError(f"RKNN acoustic model could not load ({status})")
                status = self.acoustic.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)
                if status != 0:
                    raise RuntimeError(f"RKNN acoustic runtime could not initialize ({status})")
                self.vocoder = self.session("vocoder.onnx")
            except Exception:
                self.close()
                raise

    def get_providers(self):
        return ["RKNN", "CPUExecutionProvider"] if self.fixed_width else ["CPUExecutionProvider"]

    def session(self, name):
        return ort.InferenceSession(
            str(self.cache / name), sess_options=self.options, providers=["CPUExecutionProvider"]
        )

    def run(self, outputs, feed):
        if outputs != ["audio"]:
            raise ValueError(f"Unknown decoder outputs: {outputs}")
        aligned = np.take(feed["acoustic_tokens"], feed["frame_to_token"], axis=2)
        f0, energy, source, voice = (feed[name] for name in ("f0", "energy", "source", "voice"))
        if self.acoustic is not None and aligned.shape[-1] == 80:
            features = self.acoustic.inference(
                inputs=[np.ascontiguousarray(value, dtype=np.float32) for value in (aligned, f0, energy, voice)],
                data_format=["nchw"] * 4,
            )
            if not features or features[0].size != 512 * 160 or not np.isfinite(features[0]).all():
                raise RuntimeError("Invalid RKNN acoustic features")
            return self.vocoder.run(outputs, {"div_4": features[0].reshape(1, 512, 160),
                                              "source": source, "voice": voice})
        # Utterances shorter than 80 frames keep the original dynamic window.
        if self.cpu is None:
            self.cpu = self.session("decoder-legacy.onnx")
        return self.cpu.run(outputs, {"index_select": aligned, "f0": f0, "energy": energy,
                                      "source": source, "voice": voice})

    def close(self):
        if self.options.enable_profiling:
            for session in (self.vocoder, self.cpu):
                if session is not None:
                    session.end_profiling()
        self.vocoder = self.cpu = None
        if self.acoustic is not None:
            self.acoustic.release()
            self.acoustic = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


if __name__ == "__main__":
    sys.exit(main(WindowSession, ("npu", "cpu"), __doc__))
