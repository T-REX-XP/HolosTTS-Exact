"""Compare the stress and IPA adapters against their reference functions on CPU."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"


def main():
    import service
    from fast_ipa import compiled_ipa
    from stress_only import optimized

    ref = service.Stressifier(stress_symbol=service.StressSymbol.CombiningAcuteAccent)
    candidate = optimized(ref)
    phonemes = compiled_ipa(service.ipa)
    tests = [
        "Привіт!",
        "Це мій дім. Тут тихо.",
        "Сьогодні о 14:30 на станцію приїде поїзд.",
        "Ми побачили старий замок. Він відкрив замок на дверях.",
        "На полиці стоять три банки меду.",
        "Мама мила раму, а я малював синє море.",
        "Дякую за допомогу!\nПочуємося завтра.",
        "Я люблю українську мову, бо вона звучить по-різному в кожному куточку України.",
    ]
    count = 0
    for text in tests:
        for phrase in service.phrases(service.normalize_for_speech(text)):
            a, b = ref(phrase), candidate(phrase)
            if a != b:
                raise ValueError(f"Stress mismatch for {phrase!r}: {a!r} vs {b!r}")
            if service.ipa(service.spoken_stress(a)) != phonemes(
                service.spoken_stress(b)
            ):
                raise ValueError(f"IPA mismatch for {phrase!r}")
            count += 1
    print(
        f"PASS. Stress and IPA match on {len(tests)} inputs ({count} phrases) on CPU."
    )


if __name__ == "__main__":
    main()
