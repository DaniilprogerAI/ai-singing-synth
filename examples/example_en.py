"""
example_en.py
=============

A tiny end-to-end example: sing the first line of "Twinkle, Twinkle, Little
Star" in English.

Run it from the project root with:

    python -m examples.example_en

It will create ``twinkle_en.wav`` in the current directory.  It uses whatever
local TTS engine is available (Piper / Coqui if installed, otherwise the
built-in espeak-ng fallback), so it works with no model downloads.
"""

from singing_synth import Note, synthesize_song

# --- 1. The lyrics --------------------------------------------------------
# One syllable will be lined up with each note of the melody below.
LYRICS = "Twin kle twin kle lit tle star"

# --- 2. The melody --------------------------------------------------------
# "Twinkle Twinkle": C C G G A A G  (each a half-second long).
# Notes are written as (note_name, duration_in_seconds).  You could equally
# pass MIDI numbers (e.g. 60) or raw frequencies in Hz (e.g. 261.63).
MELODY = [
    Note("C4", 0.5),
    Note("C4", 0.5),
    Note("G4", 0.5),
    Note("G4", 0.5),
    Note("A4", 0.5),
    Note("A4", 0.5),
    Note("G4", 1.0),
]


def main() -> None:
    # --- 3. Synthesize: speech -> pitch-shift -> time-fit -> concatenate ---
    song = synthesize_song(
        LYRICS,
        MELODY,
        language="en",
        emotion="happy",      # try "sad" or "neutral" to hear the difference
        strategy="per_syllable",
    )

    # --- 4. Export the finished singing voice to a WAV file ---------------
    out_path = song.export("twinkle_en.wav")
    print(f"Wrote {out_path}  ({len(song.samples) / song.sample_rate:.2f}s)")


if __name__ == "__main__":
    main()
