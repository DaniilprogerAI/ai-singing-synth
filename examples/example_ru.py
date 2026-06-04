"""
example_ru.py
=============

Пример на русском языке: поём первую строчку «В лесу родилась ёлочка».
A short Russian-language example that sings the first line of a well-known
Russian children's song.

Запуск из корня проекта / run from the project root:

    python -m examples.example_ru

Создаёт файл ``yolochka_ru.wav``. / It creates ``yolochka_ru.wav``.
Используется любой доступный локальный движок TTS (Piper/Coqui или встроенный
espeak-ng как запасной вариант). / Uses any available local engine, falling back
to espeak-ng so it runs with no downloads.
"""

from singing_synth import Note, synthesize_song

# --- 1. Текст песни (по слогам разложит сам синтезатор) -------------------
LYRICS = "В лесу родилась ёлочка"

# --- 2. Мелодия -----------------------------------------------------------
# Простая нисходящая мелодия; для каждой ноты — своя длительность в секундах.
MELODY = [
    Note("E4", 0.4),
    Note("E4", 0.4),
    Note("D4", 0.4),
    Note("C4", 0.4),
    Note("D4", 0.4),
    Note("E4", 0.4),
    Note("C4", 0.6),
]


def main() -> None:
    # --- 3. Синтез: речь -> сдвиг высоты -> подгонка длительности ---------
    song = synthesize_song(
        LYRICS,
        MELODY,
        language="ru",        # русский язык
        emotion="neutral",
        strategy="per_syllable",
    )

    # --- 4. Экспорт результата в WAV -------------------------------------
    out_path = song.export("yolochka_ru.wav")
    print(f"Готово / Wrote {out_path}  ({len(song.samples) / song.sample_rate:.2f}s)")


if __name__ == "__main__":
    main()
