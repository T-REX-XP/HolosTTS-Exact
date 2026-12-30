# Build and compare HolosTTS Exact

[Українською](README.uk.md) · [Upstream HolosTTS](https://github.com/patriotyk/HolosTTS) · [Measured results](benchmarks/README.md) · [Credits and voice use](THIRD_PARTY.md)

This directory contains my experimental inference path for complete 24 kHz mono WAV files. The rest of the repository retains the original implementations. The [local prototype measurements](benchmarks/README.md) predate this extraction. A full GPU test of this standalone version is still pending.

## Target environment

I developed the prototype on Linux x86-64 with an AVX2 CPU, Python 3.12, one RTX 3090 (CUDA device 0), a CUDA 13 compatible driver, `nvidia-smi` and a C++17 compiler (`g++`). The build targets `sm_86` only. Use an idle GPU. The warm-up guard requires at least 2,600 MiB of free VRAM **after** allocating the model. Allow at least 512 MiB of free space in `/dev/shm` for temporary graphs.

Use two isolated Python environments. The main environment supplies ONNX Runtime GPU and the CPU PyTorch used for reference stress placement. Exact loads CUDA PyTorch from the second environment for Stanza. Both use CUDA for HolosTTS. Run all commands from the repository root, with Python assertions enabled.

```bash
python3.12 -m venv exact/.venv
python3.12 -m venv exact/.venv-cu
exact/.venv/bin/python -m pip install -r exact/requirements.txt
exact/.venv-cu/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.9.1
source exact/.venv/bin/activate
export HOLOS_TORCH_DIR="$(pwd)/exact/.venv-cu/lib/python3.12/site-packages"
export STANZA_RESOURCES_DIR="$(pwd)/exact/models/stanza"
```

Repeat the activation and both exports in each new shell. Keep the second environment off `PYTHONPATH`.

## Get the original files and build

Read the [upstream voice disclosure](https://github.com/patriotyk/HolosTTS#license) first. The first command gets only the five [original files](https://huggingface.co/patriotyk/HolosTTS/tree/5d40fbaa99e55ebd3359a161bc86728ffdbd5c5f/onnx) used for whole-wave inference. For an existing installation, set `HOLOS_MODEL_DIR` to the directory containing `holos_onnx.json` and omit `--download`. The [verifier](bundle.py) checks every file and refuses to overwrite a mismatch.

```bash
python -s -B exact/bundle.py --download
python -s -B exact/build.py
python -s -B exact/packaudio.py
python -s -B exact/check_text.py
```

The [build](build.py) verifies three ONNX Runtime 1.32.0 headers from Microsoft, compiles the CUDA kernels with NVRTC and builds four local shared libraries. To use local headers, set `HOLOS_ORT_INCLUDE` to their directory. `HOLOS_NVIDIA_DIR` can point to the main environment’s `nvidia` directory containing `cu13` and `cudnn`.

The PCM test checks clipping, rounding and byte conversion. The text test may download Ukrainian Stanza resources on first use. It compares stress and IPA output on CPU. My reference used `iu_nocharlm` tokenization, `iu` multi-word token expansion, `iu_charlm` part-of-speech tagging and the `conll17` character and pretrained models. Stanza resources are separate from the five pinned HolosTTS files.

## Compare a recording

```bash
python -s -B exact/run.py --mode compare \
  --text "Сьогодні ми перевіряємо, як звучить українська мова." \
  --voice Speaker_1 --speed 1.0 --repeat 2 --output check.wav
```

The two processes run one at a time. The reference uses the original ONNX graphs, `HEURISTIC` for encoder and prosody, and `DEFAULT` for the decoder. Exact uses the optimized path. Each process checks repeated calls for identical bytes. The parent compares the complete WAVs and writes `check.wav` only on success. Choose a new output name on each run. A mismatch reports the first differing byte and a nonzero exit status.

Use `--mode exact`, `--mode default` or `--mode heuristic` for a single pipeline. Each prints setup time, mean synthesis time, audio length, throughput and the WAV digest. The timer ends when all WAV bytes are ready in memory. Choose `--repeat` to reuse the same initialized process. Repeating a single input does not reproduce the mixed-input [benchmark](benchmarks/README.md).

## Source guide

| Stage | Code | How it works |
| --- | --- | --- |
| Ukrainian text | [service.py](service.py), [stress_only.py](stress_only.py), [twin.py](twin.py), [fast_ipa.py](fast_ipa.py) | Shared normalization and phrase splitting, selective tagging, parallel character models and compiled IPA substitutions. |
| Encoder and prosody | [plan_cache.py](plan_cache.py), [compact.cc](compact.cc), [pipeline.py](pipeline.py) | Reuse cuDNN plans and prepare upcoming phrases during decoding. |
| Decoder | [extra_graph.py](extra_graph.py), [epilogue.cu](epilogue.cu), [join.py](join.py), [universal.py](universal.py) | Fuse selected operations, overlap independent branches and cache the results of voice-only nodes by the full FP32 vector. |
| Memory | [host.py](host.py), [pools.py](pools.py), [ram_policy.py](ram_policy.py) | Keep the frozen Stanza lookup in RAM, share GPU memory between sequential sessions and release temporary graphs. |
| WAV | [packaudio.py](packaudio.py), [pcm.cc](pcm.cc) | Convert fresh samples to signed 16-bit PCM and write one complete WAV. |

Use one initialized engine per process. The runner accepts the preset voice names in the pinned bundle. The shared text frontend is included here to make the comparison explicit. It uses the public Ukrainian normalization package without my private application dictionary. Changes to inputs, text resources, hardware or libraries can change results.
