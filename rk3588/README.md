# HolosTTS on RK3588

The Orange Pi CM5 port runs the fixed 80-frame acoustic window on the RK3588 NPU. The CPU runs the text frontend, encoder, prosody, source generation and FP32 vocoder. Windows shorter than 80 frames use the dynamic FP32 CPU decoder. Both paths use the same Holos weights and streaming crop and fade as the Jetson port.

Use Python 3.12 with `numpy==1.26.4`, `onnxruntime==1.22.1`, the pinned `ipa-uk` dependency from [jetson/requirements.txt](../jetson/requirements.txt), and Toolkit Lite2 2.5.0 with a compatible RKNN driver and runtime. Install `onnx`, `rknn-toolkit2==2.5.0` and `onnxsim==0.9.0` in a separate build environment to build assets from scratch.

```sh
# On the board, reuse the validated split from nv-jetson-tts when available.
python rk3588/prepare.py --reuse-split /opt/jetson-tts-worker/models/holos-rknn
python rk3588/run.py --text-file jetson/sample.uk.txt --wav sample.wav
python rk3588/run.py --text-file jetson/sample.uk.txt --backend cpu --wav reference.wav
```

Omit `--reuse-split` to compile the split in the build environment. Install `onnx` for the one-time dynamic CPU decoder conversion even when reusing the acoustic split. `--cpu-only` skips the split. Copy the completed `.jetson-cache` to the runtime installation if building separately. See the [Jetson guide](../jetson/README.md) for PCM and benchmarking options shared by both ports. RKNN inference uses reduced precision internally.

On an Orange Pi CM5 with RKNN Runtime 2.5.0 and driver 0.9.8, the
[sample](../jetson/sample.uk.txt) rendered 7.785 seconds of audio. The
second NPU-assisted pass took 5.57 seconds with first PCM at 1.07
seconds. A single CPU reference pass took 7.82 seconds after loading.
