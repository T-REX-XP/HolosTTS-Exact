"""Recompute the historical metrics from aggregate measurements, without a GPU."""

import json
from math import fsum
from pathlib import Path


def main():
    path = Path(__file__).with_name("measurements.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    calls = data["calls_per_pass"]
    audio_ms = data["audio_seconds_per_pass"] * 1000
    audit = data["audit"]
    steady = data["steady"]

    def summarize(label, passes):
        total = fsum(passes)
        n = calls * len(passes)
        mean = total / n
        speed = audio_ms * len(passes) / total
        print(
            f"{label:<25} {n:4d} calls   {mean:8.3f} ms/call   {speed:7.2f}x real time"
        )
        return mean

    print("Original pipeline, two syntheses per input within each decoder mode")
    repeat = data["repeatability"]
    for mode in ("heuristic", "default"):
        row = repeat[mode]
        n = row["pairs"]
        print(
            f"{mode.upper()}: identical inputs {row['decoder_input_match']}/{n}, "
            f"identical FP32 outputs {row['float_output_match']}/{n}, "
            f"identical WAVs {row['wav_match']}/{n}, different WAVs {n - row['wav_match']}/{n}, "
            f"different PCM16 samples {row['different_samples']}/{row['frames']}"
        )
    cross = repeat["across_modes"]
    print(
        f"Original HEURISTIC vs DEFAULT: {cross['wav_match']}/{cross['pairs']} identical WAVs"
    )

    print("\nInstrumented audit")
    heuristic = summarize("HEURISTIC", audit["heuristic"]["pass_ms"])
    reference = summarize("DEFAULT", audit["default"]["pass_ms"])
    runs = [audit["exact_1"]["pass_ms"], audit["exact_2"]["pass_ms"]]
    exact = summarize("Exact, both runs", runs[0] + runs[1])
    first = summarize("Exact, first passes", [run[0] for run in runs])
    print(f"All audit passes vs HEURISTIC: {heuristic / exact:.2f}x faster")
    print(f"First passes vs DEFAULT:      {reference / first:.2f}x faster")

    print("\nAudit snapshots after the last timed pass and reported matches vs DEFAULT")
    for label, run in audit.items():
        tested = len(run["pass_ms"]) * calls + data["extra_checks_per_audit"]
        matches = "reference"
        if label != "default":
            matches = (
                f"tensors {run['tensor_matches']}/{tested}, "
                f"WAV {run['wav_matches']}/{tested}"
            )
        print(
            f"{label:<10} init {run['init_ms'] / 1000:6.2f} s   "
            f"RSS {run['rss_kib'] / 1024:7.2f} MiB   "
            f"VRAM {run['vram_mib']:4d} MiB   {matches}"
        )

    print("\nMemory savings after three passes vs HEURISTIC")
    for key, unit, divisor in (("rss_kib", "RSS", 1024), ("vram_mib", "VRAM", 1)):
        baseline = audit["heuristic"][key]
        used = max(audit["exact_1"][key], audit["exact_2"][key])
        print(
            f"{unit}: {(baseline - used) / divisor:.2f} MiB ({100 * (baseline - used) / baseline:.1f}%)"
        )

    print("\nOne-time startup differences, seconds")
    for key in ("exact_1", "exact_2"):
        start = audit[key]["init_ms"]
        extra = (start - audit["heuristic"]["init_ms"]) / 1000
        saved = (data["previous_optimized_init_ms"] - start) / 1000
        print(
            f"{key}  {extra:.2f} s longer than HEURISTIC, {saved:.2f} s shorter than the previous optimized build"
        )

    print("\nSeparate steady-state test")
    summarize("Previous optimized", steady["previous"]["pass_ms"])
    summarize("Exact", steady["exact"]["pass_ms"])


if __name__ == "__main__":
    main()
