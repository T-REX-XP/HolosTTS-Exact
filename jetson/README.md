# HolosTTS on Jetson Nano

The ARM64 port targets the original Jetson Nano 4 GB with JetPack 4.6.6, CUDA 10.2 and cuDNN 8.2. It streams Ukrainian speech as 24 kHz mono PCM or writes a WAV file. The main Python process runs the encoder, prosody and excitation stages on the CPU. A persistent native ONNX Runtime 1.11 process runs the FP32 acoustic and vocoder windows on the Maxwell GPU.

The port uses the original pinned Holos checkpoint, upstream windowing and fade-in, and [Exact's compiled IPA rules](../exact/fast_ipa.py). The default CPU frontend uses the published INT8 encoder and prosody models. The FP32 frontend is selectable. The lightweight Ukrainian normalizer uses the liltts stress lexicon. Its choice of stress in ambiguous words can differ from the desktop Stanza pipeline. The desktop Exact CUDA kernels and its bitwise benchmark apply to its separate RTX build.

## Install

Install Python 3.11, Git and G++ on the Nano and use the CUDA and cuDNN libraries supplied by JetPack. Run from the fork root.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r jetson/requirements.txt onnx==1.17.0
.venv/bin/python jetson/prepare.py
```

The setup fetches pinned assets, converts the FP32 streaming window graph from ONNX opset 20 to 16, and builds the native bridge. The default cache is `.jetson-cache/` in the checkout. To reuse a compatible `nv-jetson-tts` installation, pass `--reuse-research ~/nv-jetson-tts-research` to `prepare.py`. That option links existing files where available. To prepare the optional FP32 CPU frontend, rerun setup with `--frontend fp32` and also pass that option at runtime.

## Run

```sh
.venv/bin/python jetson/run.py --text-file jetson/sample.uk.txt --wav sample.wav
.venv/bin/python jetson/run.py --text 'Привіт! Як твої справи?' --pcm-stdout \
  | aplay -f S16_LE -c 1 -r 24000
```

Use `--backend cpu` to run the same converted decoder on the CPU, `--voice NAME` to select a preset from the model bundle, or `--speed` to adjust speaking rate. `--text-file -` reads a UTF-8 utterance to EOF. `--phonemes` accepts prepared Holos phonemes. Split audiobook text into utterances before submitting it to the model. Follow the [upstream voice-use notes](../exact/THIRD_PARTY.md) when using presets.

The CLI writes timings as JSON to stderr. `--runs 3` retains loaded sessions for repeated requests and writes audio from the final request. `--profile sample` creates an ORT JSON trace that records CPU and CUDA provider assignments. On the 4 GB board, use one decoder process at a time for predictable latency. Keep the process warm for repeated requests.

## Measured on the Nano

The [sample text](sample.uk.txt) produced 7.785 seconds of audio with the default preset and INT8 frontend. Both runs used the converted FP32 window decoder. These values are the last pass in each process after at least one previous utterance.

| Backend | First PCM | Synthesis time | Real-time factor |
| --- | ---: | ---: | ---: |
| CUDA | 2.29 s | 7.45 s | 0.96 |
| CPU | 3.68 s | 24.29 s | 3.12 |

A separate CUDA trace recorded 1,728 convolution events on the GPU across three passes. The CPU and CUDA WAVs had equal lengths, a sample correlation above 0.999999999 and a maximum difference of one 16-bit PCM count. In the clean install, model loading took 13.89 seconds and the first CUDA synthesis took another 12.84 seconds. The optional FP32 frontend also produced 7.785 seconds of raw PCM on the Nano.
