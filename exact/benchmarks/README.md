# HolosTTS Exact benchmark evidence

Vasyl Sup measured a local HolosTTS 0.4 prototype on Ubuntu with an NVIDIA RTX 3090 on 29 December 2026. These results describe that build and machine. Verification of a checkout of this repository requires a separate run.

Run `python3 exact/benchmarks/recompute.py` from the repository root with Python 3.9 or later. The script uses only the standard library. [The data](measurements.json) contain aggregate timings, memory snapshots and comparison counts. The private inputs and recordings are excluded, so the script reproduces the arithmetic only.

## Decoder repeatability

Before judging any optimization, I tested the original pipeline against itself. I synthesized each of 60 Ukrainian utterances twice per mode on the RTX 3090 with `Speaker_1` at 1.0×. I kept the original stress placement, weights, encoder and prosody settings. The only provider setting I changed between modes was `cudnn_conv_algo_search` on the decoder. I compared the two runs **within each mode**.

| Decoder mode | Identical decoder inputs | Identical FP32 outputs | Identical complete WAVs | Different PCM16 samples |
| --- | ---: | ---: | ---: | ---: |
| `HEURISTIC` | 60/60 | 0/60 | 50/60 | 16 of 16,464,000 |
| `DEFAULT` | 60/60 | 60/60 | 60/60 | 0 of 16,464,000 |

A pair counted as different if even one byte changed. Rounding removed most differences in the floating-point signal. The remaining 16 samples differed by one PCM16 unit each, spread across 10 WAV pairs. All WAV headers matched. The first difference I measured was at the decoder output. The test did not isolate a particular GPU operation.

I chose `DEFAULT` because it gave repeatable results on this setup. Switching modes can itself change the output. In a separate comparison of the same 60 utterances **across modes**, none of the 60 WAVs from `HEURISTIC` matched its `DEFAULT` counterpart. The audit below compares each pipeline with the fixed `DEFAULT` reference.

## Instrumented audit

Each run started a fresh process. Each pass through the 60 utterances reused that process and its loaded model. I ran HEURISTIC once for three passes (180 timed calls), DEFAULT once for one pass (60 timed calls) and Exact twice for three passes each (360 timed calls in total). The 27 additional checks per process count only toward the WAV and tensor comparisons.

| Configuration | Timed calls | Mean per call | Audio seconds per compute second | Complete WAV matches against DEFAULT |
| --- | ---: | ---: | ---: | ---: |
| Original pipeline, HEURISTIC decoder | 180 | 357.82 ms | 31.95 | 0/207 |
| Original pipeline, DEFAULT decoder | 60 | 344.88 ms | 33.15 | Reference |
| Exact, two independent processes | 360 | 48.83 ms | 234.12 | 207/207 in each process |

**7.33×** compares the mean time of the installed HEURISTIC pipeline with Exact across all three passes per process. HEURISTIC and DEFAULT are cuDNN convolution algorithm selection modes. The HEURISTIC decoder output differed from DEFAULT in this audit.

Both reference pipelines ran Stanza on the CPU and HolosTTS on the GPU. Exact ran the neural tagger on the GPU and kept its frozen embedding lookup in host memory. These ratios measure the entire text-to-WAV pipeline. They include changes to text processing as well as inference.

**7.04×** compares the DEFAULT reference with Exact on the same first pass of 60 inputs. DEFAULT ran once. The two Exact processes averaged 48.96 ms per call on their first passes. DEFAULT is the reference for every bitwise claim in this audit.

Each pass used 60 Ukrainian utterances (116 segments, 686 seconds of audio), Speaker_1 at 1.0×. The timer covered prepared text through a complete in-memory WAV, including normalization and stress placement. Initialization, warm-up, queuing, network transfer, playback and byte comparisons were outside the timer. Throughput divides total audio duration by total synthesis time.

Each process also ran 27 controls using three additional texts, three voices (Speaker_1, Speaker_30, Speaker_56) and three speaking rates (0.7×, 1.0×, 1.3×). These count toward equality checks only. Both Exact processes matched the reference at the text stages, at encoder, prosody and decoder input/output tensor boundaries, and across the entire WAV. The tests cover these samples and settings only.

I compared process memory at the end of the third timed pass in each run. DEFAULT completed only one pass, so I left it out of this comparison.

| Process | RAM (RSS) | VRAM |
| --- | ---: | ---: |
| HEURISTIC | 2,381.31 MiB | 2,144 MiB |
| Exact, run 1 | 2,136.48 MiB | 1,842 MiB |
| Exact, run 2 | 2,135.06 MiB | 1,842 MiB |

For each Exact metric I used the higher of the two readings. Using the unrounded measurements, that saved **10.3% RAM and 14.1% VRAM** compared with HEURISTIC at this checkpoint.

## One-time startup

The startup timer ran from the first application imports until the synthesizer was ready for a request. It covered model loading, graph preparation and warm-up. I did not time transfers to GPU memory separately.

| Configuration | Time to ready |
| --- | ---: |
| Original pipeline, HEURISTIC decoder | 4.35 s |
| Reference pipeline, DEFAULT decoder | 4.61 s |
| Previous optimized build | 14.42 s |
| Exact, two independent processes | 12.30 s and 12.34 s |

Exact needed 7.96–8.00 s more than HEURISTIC and 2.07–2.11 s less than the previous optimized build. I calculated these differences before rounding the displayed times. Each process paid the startup cost once.

## Separate steady-state test

The ordinary synthesis call ran without instrumentation for five passes, averaging **235.21× real time** across 300 calls. All 300 WAVs matched the previous optimized build byte for byte. That comparison used the previous optimized build as its reference. The 7.33× figure above uses the instrumented audit alone.
