"""
synth.py
========

The orchestrator that wires every other module together into the full
**text + melody -> singing waveform** pipeline.

High-level flow (see the README for the diagram and the *why*):

    lyrics ──► split into syllables ─┐
                                     ├─► one (syllable, note) pair per note
    melody (notes + durations) ──────┘
                 │
                 ▼   for every pair:
        generate_tts(syllable)        # speak it normally        (tts_engine.py)
                 │
                 ▼
        pitch_shift_segment(...)      # bend it to the note      (dsp.py)
                 │
                 ▼
        apply_note_timing(...)        # stretch it to the length (dsp.py)
                 │
                 ▼
        apply_fades(...)              # de-click the seams       (dsp.py)
                 │
                 ▼
        concatenate all segments  ──► export_song(...)           (export.py)

Two segmentation strategies are offered:

* ``"per_syllable"`` (default): render a separate clean TTS clip for each
  syllable.  This gives the most reliable control because every note already has
  its own isolated audio.
* ``"split"``: render the whole line once and slice it into pieces.  This is the
  literal "generate then split the audio" approach from the task; it is included
  for experimentation but is less reliable (see README limitations).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

import librosa
import numpy as np

from .dsp import apply_fades, apply_note_timing, estimate_f0, pitch_shift_segment
from .export import export_song
from .notes import Note, PitchLike
from .segmentation import split_audio, split_into_syllables
from .tts_engine import TTSEngine, generate_tts, select_engine

# A melody can be supplied either as ready-made Note objects or as plain
# ``(pitch, duration)`` tuples — whichever is more convenient for the caller.
MelodyItem = Union[Note, Tuple[PitchLike, float]]


@dataclass
class SongResult:
    """The output of :func:`synthesize_song`: audio plus the notes that made it."""

    samples: np.ndarray   # mono float32 waveform of the whole song
    sample_rate: int      # sample rate in Hz
    notes: List[Note]     # the notes actually sung (with lyrics filled in)

    def export(self, path: str, **kwargs) -> str:
        """Convenience wrapper around :func:`singing_synth.export.export_song`."""
        return export_song(self.samples, self.sample_rate, path, **kwargs)


def _normalize_melody(melody: Sequence[MelodyItem]) -> List[Note]:
    """Turn a mixed list of Notes / tuples into a clean list of Notes."""
    notes: List[Note] = []
    for item in melody:
        if isinstance(item, Note):
            notes.append(item)
        else:
            pitch, duration = item
            notes.append(Note(pitch=pitch, duration=float(duration)))
    return notes


def _assign_lyrics(notes: List[Note], lyrics: Optional[str]) -> List[Note]:
    """Attach a syllable of ``lyrics`` to each note that does not already have one.

    If there are more notes than syllables, the extra notes reuse the last
    syllable (a sustained "aaah").  If there are more syllables than notes, the
    leftover syllables are merged onto the final note so no words are dropped.
    """
    # If every note already carries its own lyric, respect that and do nothing.
    if all(note.lyric for note in notes):
        return notes

    syllables = split_into_syllables(lyrics) if lyrics else []
    if not syllables:
        # No lyrics at all: sing a neutral vowel on every note.
        for note in notes:
            note.lyric = note.lyric or "la"
        return notes

    for i, note in enumerate(notes):
        if note.lyric:
            continue
        if i < len(syllables):
            note.lyric = syllables[i]
        else:
            note.lyric = syllables[-1]  # sustain the last syllable

    # If syllables outnumber notes, glue the remainder onto the last note.
    if len(syllables) > len(notes):
        leftover = "".join(syllables[len(notes):])
        notes[-1].lyric = (notes[-1].lyric + leftover)

    return notes


def _resample(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample if needed so every segment shares one sample rate before joining."""
    if src_sr == dst_sr:
        return samples
    return librosa.resample(samples, orig_sr=src_sr, target_sr=dst_sr)


def synthesize_song(
    lyrics: Optional[str],
    melody: Sequence[MelodyItem],
    *,
    language: str = "en",
    emotion: str = "neutral",
    speaker: Optional[str] = None,
    strategy: str = "per_syllable",
    gap_seconds: float = 0.02,
    engine: Optional[TTSEngine] = None,
    prefer_engine: Optional[str] = None,
    sample_rate: Optional[int] = None,
) -> SongResult:
    """Synthesize a singing performance of ``lyrics`` following ``melody``.

    Parameters
    ----------
    lyrics:
        The words to sing.  May be ``None`` if every Note already carries its own
        ``lyric`` (or you just want vowels).
    melody:
        A sequence of :class:`~singing_synth.notes.Note` objects or
        ``(pitch, duration_seconds)`` tuples.
    language:
        Language code passed to the TTS engine (``"en"``, ``"ru"`` ...).
    emotion:
        Coarse emotion passed to the TTS engine.
    speaker:
        Optional speaker id for multi-speaker engines.
    strategy:
        ``"per_syllable"`` (default, robust) or ``"split"`` (render whole line
        then slice).
    gap_seconds:
        Tiny silence inserted between notes to articulate them.  Set to ``0`` for
        a fully legato (connected) result.
    engine / prefer_engine:
        Explicit engine instance, or the name of a preferred engine to
        auto-select.
    sample_rate:
        Force an output sample rate.  Defaults to whatever the engine produces.

    Returns
    -------
    SongResult
        Containing the final waveform, its sample rate, and the sung notes.
    """
    notes = _assign_lyrics(_normalize_melody(melody), lyrics)
    if not notes:
        raise ValueError("melody is empty: nothing to sing")

    # Pick the engine once so every segment uses the same voice / sample rate.
    if engine is None:
        engine = select_engine(prefer=prefer_engine)

    if strategy == "per_syllable":
        segments, src_sr = _render_per_syllable(
            notes, engine, language, emotion, speaker
        )
    elif strategy == "split":
        segments, src_sr = _render_split(
            notes, lyrics or " ".join(n.lyric for n in notes),
            engine, language, emotion, speaker,
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy!r}")

    out_sr = sample_rate or src_sr

    # Build the final track: each note's audio, separated by an optional gap.
    gap = np.zeros(int(gap_seconds * out_sr), dtype=np.float32)
    pieces: List[np.ndarray] = []
    for seg in segments:
        seg = _resample(seg, src_sr, out_sr)
        pieces.append(seg.astype(np.float32))
        if gap.size:
            pieces.append(gap)

    song = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    return SongResult(samples=song, sample_rate=out_sr, notes=notes)


def _render_per_syllable(
    notes: List[Note],
    engine: TTSEngine,
    language: str,
    emotion: str,
    speaker: Optional[str],
) -> Tuple[List[np.ndarray], int]:
    """Render one isolated, retuned, time-fitted clip per note (default path)."""
    segments: List[np.ndarray] = []
    src_sr: Optional[int] = None

    for note in notes:
        # 1) Speak just this syllable.
        spoken, sr = generate_tts(
            note.lyric or "la",
            language=language,
            emotion=emotion,
            speaker=speaker,
            engine=engine,
        )
        src_sr = sr

        # 2) Bend its pitch to the target note.
        tuned = pitch_shift_segment(spoken, sr, note.pitch)

        # 3) Stretch it to the note's duration.
        timed = apply_note_timing(tuned, sr, note.duration)

        # 4) De-click the edges before it gets joined to its neighbours.
        segments.append(apply_fades(timed, sr))

    assert src_sr is not None
    return segments, src_sr


def _render_split(
    notes: List[Note],
    full_text: str,
    engine: TTSEngine,
    language: str,
    emotion: str,
    speaker: Optional[str],
) -> Tuple[List[np.ndarray], int]:
    """Render the whole line once, then slice it into one chunk per note."""
    # 1) Speak the entire line of lyrics in one go.
    spoken, sr = generate_tts(
        full_text, language=language, emotion=emotion, speaker=speaker, engine=engine
    )

    # 2) Cut the rendered speech into as many pieces as there are notes.
    chunks = split_audio(spoken, sr, len(notes))

    # 3) Retune + retime each chunk exactly like the per-syllable path.
    segments: List[np.ndarray] = []
    for note, chunk in zip(notes, chunks):
        f0 = estimate_f0(chunk, sr)
        tuned = pitch_shift_segment(chunk, sr, note.pitch, source_f0=f0)
        timed = apply_note_timing(tuned, sr, note.duration)
        segments.append(apply_fades(timed, sr))

    return segments, sr
