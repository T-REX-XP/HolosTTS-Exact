# Third-party notices for HolosTTS Exact

HolosTTS Exact is an independent inference optimization by Vasyl Sup. Serhiy Stetskovych (patriotyk) and the upstream contributors developed HolosTTS. The optimizations in this directory use the original model parameters.

## HolosTTS and voice use

This fork builds on [patriotyk/HolosTTS at 86c5b32](https://github.com/patriotyk/HolosTTS/tree/86c5b32cbb217ca030a15f8331f36ea9b85ff7d5), including [holos-tts-onnx 0.4](https://pypi.org/project/holos-tts-onnx/0.4/). The [repository license](../LICENSE) and the [ONNX package license](../holos_onnx/python/LICENSE) are MIT, copyright © 2026 Serhiy Stetskovych. Retain the full notice with copies or substantial portions of the upstream software.

The [official model card](https://huggingface.co/patriotyk/HolosTTS#license) identifies the models as MIT and separately discloses that the preset voices were collected without their owners' consent. Obtain the relevant permissions for your intended use, particularly for commercial use, and use reference recordings whose terms allow it. This directory does not distribute weights, voice embeddings or recordings.

## Adapted code

The code for running both character language models in parallel adapts `build_char_representation` in [Stanford Stanza 1.15.1](https://github.com/stanfordnlp/stanza/blob/v1.15.1/stanza/models/common/char_model.py). The adaptation runs the forward and backward models on separate CUDA streams and transfers index tensors asynchronously. The Stanza portions retain the [Stanford copyright and license notice](LICENSES/Stanza.txt) and the [Apache License 2.0](LICENSES/Apache-2.0.txt).

## External dependencies

| Component | How Exact uses it | License or terms |
| --- | --- | --- |
| [Stanza](https://github.com/stanfordnlp/stanza/tree/v1.15.1) and [Ukrainian resources](https://huggingface.co/stanfordnlp/stanza-uk) | Tokenization and grammatical analysis | [Apache-2.0](LICENSES/Apache-2.0.txt) |
| [ukrainian-word-stress](https://github.com/lang-uk/ukrainian-word-stress) and [ipa-uk](https://github.com/patriotyk/ipa-uk/tree/3faf05ec50fd4880965b6c76f8e479a4f82117f5) | Stress placement and phonetic transcription | [MIT, lang-uk](LICENSES/lang-uk.txt) |
| [ukrainian-tn 0.7.0](https://github.com/RustedBytes/ukrainian-tn/tree/e3f181a78da00059cbc2a553ad6cb9bb1ad559b4) | Text normalization | [MIT, Yehor Smoliakov](LICENSES/ukrainian-tn.txt) |
| [ONNX Runtime 1.32.0](https://github.com/microsoft/onnxruntime/tree/v1.32.0) | Inference and the three C headers checked by [the build script](build.py) | [MIT, Microsoft](LICENSES/onnxruntime.txt) |
| [PyTorch](https://github.com/pytorch/pytorch) and [NumPy](https://github.com/numpy/numpy) | Tensors and array processing | [PyTorch license](https://github.com/pytorch/pytorch/blob/main/LICENSE) and [NumPy license](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| NVIDIA CUDA, NVRTC and cuDNN | GPU kernels, compilation and neural network operations | [CUDA Toolkit terms](https://docs.nvidia.com/cuda/eula/) and [cuDNN terms](https://docs.nvidia.com/cudnn/reference/eula/) |

These dependencies are installed or fetched separately. Their licenses and any applicable third-party notices continue to apply to their own code, binaries and data.
