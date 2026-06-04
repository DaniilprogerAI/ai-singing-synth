# ai-singing-synth 🎤🎶

**Experimental, 100% local AI *singing* synthesis in Python.**

This project takes **song lyrics** + a **melody** (a list of notes with
durations) and produces a **WAV file of a voice *singing* that melody** — all
offline, no cloud APIs.

> ⚠️ This is **not** a normal text-to-speech (TTS) system. A normal TTS just
> *speaks*. Here we deliberately bend ordinary speech onto a melody to get a
> *singing* effect. See [Why true singing synthesis is hard](#why-true-singing-synthesis-is-much-harder-than-tts)
> for the honest limitations of this approach.

---

## The core idea

We **cannot** ask a normal TTS to "sing" — it has no concept of pitch or rhythm.
So instead we do this:

```
            lyrics                         melody (notes + durations)
              │                                      │
   split into syllables ──────────────┬─────────────┘
                                      ▼
                       one (syllable, note) pair per note
                                      │
              ┌───────────────────────┴───────────────────────┐
              ▼  for every pair:                               │
   1. generate_tts(syllable)     → speak it normally           │
   2. pitch_shift_segment(...)   → retune it to the note's Hz  │  (the 4
   3. apply_note_timing(...)     → stretch it to the duration  │  building
   4. apply_fades(...)           → de-click the seam           │  blocks)
              └───────────────────────┬───────────────────────┘
                                      ▼
                          concatenate all segments
                                      ▼
                          export_song(...)  → song.wav
```

The magic ingredient is the **phase vocoder** (via `librosa`), which can change
**pitch without changing duration** and **duration without changing pitch**.
That independence is exactly what lets us set each note's pitch *and* length
separately.

---

## Features

- **Fully local / offline** — no cloud APIs.
- **Pluggable TTS engine** with automatic selection:
  - [Piper TTS](https://github.com/rhasspy/piper) — recommended (fast, natural).
  - [Coqui TTS](https://github.com/coqui-ai/TTS) — multilingual + multi-speaker.
  - **espeak-ng** fallback — always available, no model download, so the
    examples run out of the box.
- **Notes in any format**: note names (`"C4"`, `"A#4"`), MIDI numbers (`60`), or
  raw frequencies in Hz (`261.63`).
- **Russian language support** 🇷🇺 (and English, and anything your engine speaks).
- **Emotion control** (`neutral` / `happy` / `sad` / `angry`) — honoured as far
  as the chosen engine allows.
- **Clean, heavily-commented, modular code** — each step lives in its own file
  and is easy to swap out.
- **Two segmentation strategies**: `per_syllable` (robust, default) and `split`
  (render the whole line then slice it).

---

## The four requested building blocks

| Requested name        | Implemented as                                   | File              |
|-----------------------|--------------------------------------------------|-------------------|
| `Generate_tts()`      | `generate_tts()`                                 | `tts_engine.py`   |
| `Step_shift_segment()`| `pitch_shift_segment()`                           | `dsp.py`          |
| `Apply_note_timing()` | `apply_note_timing()`                             | `dsp.py`          |
| `Export_song()`       | `export_song()`                                  | `export.py`       |

Plus a high-level `synthesize_song()` that runs the whole pipeline for you.

---

## Project structure

```
ai-singing-synth/
├── singing_synth/
│   ├── __init__.py        # public API
│   ├── notes.py           # note name / MIDI / Hz conversions, Note dataclass
│   ├── tts_engine.py      # generate_tts() + Piper/Coqui/espeak engines
│   ├── segmentation.py    # syllable splitting + audio splitting
│   ├── dsp.py             # pitch_shift_segment(), apply_note_timing(), f0
│   ├── synth.py           # synthesize_song() orchestrator
│   └── export.py          # export_song() (pydub → WAV/mp3/...)
├── examples/
│   ├── example_en.py      # "Twinkle Twinkle" (English)
│   └── example_ru.py      # «В лесу родилась ёлочка» (Russian)
├── requirements.txt
└── README.md
```

---

## Installation

```bash
# 1. System dependencies (Debian/Ubuntu shown):
sudo apt-get install -y ffmpeg espeak-ng

# 2. Python dependencies:
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`numpy`, `librosa`, `pydub` and `soundfile` are required. `ffmpeg` is needed by
pydub. `espeak-ng` is the zero-config fallback voice.

**For more natural voices (optional):**

```bash
pip install piper-tts          # then download a voice model (.onnx)
export PIPER_MODEL=/path/to/en_US-amy-medium.onnx
# or
pip install TTS                # Coqui; multilingual models download on first use
```

---

## Quick start

```bash
# from the project root
python -m examples.example_en      # → twinkle_en.wav
python -m examples.example_ru      # → yolochka_ru.wav
```

Or in your own code:

```python
from singing_synth import Note, synthesize_song

song = synthesize_song(
    lyrics="Twin kle twin kle lit tle star",
    melody=[
        Note("C4", 0.5), Note("C4", 0.5),
        Note("G4", 0.5), Note("G4", 0.5),
        Note("A4", 0.5), Note("A4", 0.5),
        Note("G4", 1.0),
    ],
    language="en",
    emotion="happy",
)
song.export("twinkle.wav")
```

Using MIDI numbers or raw Hz works too:

```python
melody = [(60, 0.5), (62, 0.5), (64, 1.0)]            # MIDI
melody = [(261.63, 0.5), (293.66, 0.5), (329.63, 1.0)] # Hz
```

---

## How each step works (the "explain every step" part)

1. **`generate_tts(text)`** — Ask a local engine to *speak* the text. We always
   start from normal speech; we never ask the engine to sing. Output is a mono
   `float32` waveform in `[-1, 1]`.

2. **Segmentation** — A melody needs one audio piece per note. By default
   (`per_syllable`) we render each syllable as its own clean clip, which gives
   the most reliable pitch control. The alternative `split` strategy renders the
   whole line once and cuts it on silences (closer to the literal "split the
   audio into fragments" idea, but less reliable — see below).

3. **`pitch_shift_segment(...)`** — Measure the clip's current pitch with
   `librosa.pyin` (robust median of voiced frames), compute how many semitones
   away the target note is, and shift by exactly that much. The shift is clamped
   (default ±24 semitones) so a bad estimate can't produce chipmunk/monster
   artefacts. Pitch changes; **duration does not.**

4. **`apply_note_timing(...)`** — Time-stretch the clip so it lasts exactly the
   note's duration (`rate = current_len / target_len`). Duration changes;
   **pitch does not.** We then pad/trim to hit the exact sample count.

5. **`apply_fades(...)`** — A few ms of fade on each edge removes the clicks that
   appear when independently-processed segments are joined.

6. **`export_song(...)`** — Normalise, convert to 16-bit PCM, and write with
   pydub. Change the file extension to export `mp3`/`ogg` instead of `wav`.

---

## Limitations of this method

This is an **experimental DSP approach**, not a state-of-the-art singing voice
synthesizer. Be aware of the trade-offs:

- **Robotic / "auto-tuned" timbre.** Pitch-shifting speech does not reproduce
  the way a real singer's vocal tract changes when they sing. Large shifts sound
  artificial, and the result has an unavoidable "vocoder/auto-tune" character.
- **Formant distortion.** Naïve pitch shifting moves the *formants* (the
  resonances that define vowel identity and who the speaker is) along with the
  pitch. That is why heavily shifted voices sound like chipmunks/monsters. Proper
  singing synthesis preserves or independently models formants; we only clamp the
  shift to keep it tolerable.
- **No real legato, vibrato, or dynamics.** Real singers glide between notes,
  add vibrato, swell and fade, and change vowel shape over a sustained note. Here
  each note is a static, retuned speech fragment — no expressive contour.
- **Segmentation is approximate.** Splitting one speech recording into
  syllable-accurate chunks requires **forced alignment** (matching audio to a
  phoneme transcript). Our `split` strategy uses energy-based silence detection,
  which is crude; the default `per_syllable` strategy sidesteps this by rendering
  each syllable separately, at the cost of less natural co-articulation between
  syllables.
- **Naïve syllable splitter.** `split_into_syllables` is a vowel-group heuristic,
  not a real hyphenation dictionary; some words will be split oddly.
- **Time-stretching artefacts.** Stretching a short consonant to a long note (or
  squashing a long syllable into a short note) introduces phase-vocoder smearing.
- **Emotion is coarse.** With the espeak fallback, emotion is just pitch/speed
  nudges. Real emotional singing needs a model trained for it.

---

## Why true singing synthesis is much harder than TTS

Regular TTS only has to answer **"what should these words sound like when
spoken naturally?"** — the model itself decides pitch, rhythm and timing in one
shot.

**Singing synthesis has to satisfy hard external constraints simultaneously:**

- **Pitch is dictated by the score, not the model.** The voice must hit exact
  notes (often far outside the natural speaking range) and *hold* them steadily —
  while still sounding like a human, not a sine wave.
- **Rhythm is dictated by the score.** Each syllable must start and end on the
  beat and last a precise duration, so vowels are stretched far longer than they
  ever are in speech.
- **Formants must stay natural across a huge pitch range.** A real singer keeps a
  vowel recognisable whether sung low or high; the source pitch and the vocal
  tract resonances are controlled *independently*. Simple DSP pitch-shifting
  cannot do this — it drags formants along with the pitch.
- **Expression is essential.** Vibrato, portamento (sliding between notes),
  breathiness, dynamics and per-vowel timbre changes are what make singing sound
  alive. None of these come "for free" from speech.
- **Phoneme-to-note alignment.** You must know exactly which phoneme is sung on
  which note and for how long — a problem speech synthesis never faces.

Because of all this, modern, high-quality singing voice synthesizers (e.g.
NEUTRINO, DiffSinger, ENUNU/NNSVS, Synthesizer V, Vocaloid) are **dedicated
models trained on aligned singing data**, with explicit, independent control of
pitch, duration, vibrato and timbre. This project is a transparent, educational
DSP approximation of that — great for understanding the moving parts, but not a
replacement for a purpose-built singing model.

---

## License

MIT — see `LICENSE`.
