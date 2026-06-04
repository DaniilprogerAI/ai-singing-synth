"""
dsp.py
======

The actual digital-signal-processing heart of the project.  Given a small clip
of *spoken* audio, we need to:

* find out what pitch it is currently spoken at (:func:`estimate_f0`);
* shift that pitch to the musical note we want (:func:`pitch_shift_segment` —
  the ``Step_shift_segment()`` / ``pitch_shift_segment()`` building block);
* stretch or squeeze it in time so it lasts exactly as long as the note
  (:func:`apply_note_timing` — the ``Apply_note_timing()`` building block).

All of this is done with **librosa**, which provides high-quality
phase-vocoder–based pitch shifting and time stretching.  These algorithms change
pitch *without* changing duration (and vice-versa), which is exactly what lets us
control pitch and rhythm independently — the core trick of the whole project.
"""

from __future__ import annotations

import librosa
import numpy as np

from .notes import semitones_between, to_freq, PitchLike


def estimate_f0(samples: np.ndarray, sample_rate: int) -> float:
    """Estimate the fundamental frequency (perceived pitch) of a speech clip.

    We use librosa's ``pyin`` (probabilistic YIN) pitch tracker over the voiced
    region and return the **median** of the voiced frames.  The median is robust
    against the octave errors and unvoiced glitches that a mean would smear in.

    Returns ``0.0`` if no voiced pitch could be detected (e.g. the clip is just
    a consonant or silence), so callers can decide to skip pitch shifting.

    The search range (``fmin``/``fmax``) is set to roughly the human singing
    range so we do not waste time looking at impossible frequencies.
    """
    if len(samples) < sample_rate // 50:  # shorter than ~20 ms: too short to track
        return 0.0

    f0, voiced_flag, _ = librosa.pyin(
        samples,
        fmin=float(librosa.note_to_hz("C2")),   # ~65 Hz, a low male note
        fmax=float(librosa.note_to_hz("C6")),   # ~1047 Hz, a high female note
        sr=sample_rate,
    )

    voiced = f0[np.isfinite(f0)]
    if voiced.size == 0:
        return 0.0
    return float(np.median(voiced))


def pitch_shift_segment(
    samples: np.ndarray,
    sample_rate: int,
    target_pitch: PitchLike,
    *,
    source_f0: float | None = None,
    max_shift_semitones: float = 24.0,
) -> np.ndarray:
    """Shift one audio segment so its pitch matches ``target_pitch``.

    This is the ``Step_shift_segment()`` step from the task.  The logic is:

    1. Measure the segment's current pitch (or use the ``source_f0`` you pass
       in, to save recomputing it).
    2. Work out how many semitones separate the current pitch from the target
       note.
    3. Ask librosa to shift by exactly that many semitones.

    Because the phase vocoder preserves duration, the segment comes back the
    same length — only higher or lower.  We clamp the shift to
    ``max_shift_semitones`` so a bad pitch estimate cannot turn a voice into a
    chipmunk or a monster.

    Parameters
    ----------
    samples:
        Mono float waveform of the segment.
    sample_rate:
        Sample rate in Hz.
    target_pitch:
        Desired pitch as a note name, MIDI number or Hz (see :mod:`notes`).
    source_f0:
        Optional pre-measured pitch of the segment, in Hz.  If ``None`` it is
        estimated with :func:`estimate_f0`.
    max_shift_semitones:
        Safety clamp on how far we are willing to move the pitch.
    """
    target_hz = to_freq(target_pitch)

    if source_f0 is None:
        source_f0 = estimate_f0(samples, sample_rate)

    # If we could not detect a source pitch (e.g. an unvoiced consonant), there
    # is nothing meaningful to shift towards, so we leave the segment untouched.
    if source_f0 <= 0.0:
        return samples

    n_steps = semitones_between(source_f0, target_hz)

    # Clamp to keep the result natural and avoid extreme artefacts.
    n_steps = float(np.clip(n_steps, -max_shift_semitones, max_shift_semitones))

    if abs(n_steps) < 1e-3:
        return samples  # already in tune; skip the (lossy) processing

    # Too few samples for a meaningful STFT — leave them as-is to avoid noisy
    # librosa warnings and pointless processing of a click.
    if len(samples) < 512:
        return samples

    return librosa.effects.pitch_shift(
        samples, sr=sample_rate, n_steps=n_steps
    )


def apply_note_timing(
    samples: np.ndarray,
    sample_rate: int,
    target_duration: float,
    *,
    min_rate: float = 0.25,
    max_rate: float = 4.0,
) -> np.ndarray:
    """Stretch/squeeze a segment so it lasts exactly ``target_duration`` seconds.

    This is the ``Apply_note_timing()`` step.  We use librosa's phase-vocoder
    time-stretch, which changes duration **without** changing pitch — so it
    composes cleanly with :func:`pitch_shift_segment`.

    The ``rate`` passed to librosa is ``current_length / target_length``:

    * ``rate < 1`` slows the audio down (makes it longer);
    * ``rate > 1`` speeds it up (makes it shorter).

    We clamp the rate to a sane range and then trim/pad by a few samples so the
    output length matches the requested duration exactly (the phase vocoder is
    only approximate).
    """
    target_len = int(round(target_duration * sample_rate))
    if target_len <= 0:
        return np.zeros(0, dtype=samples.dtype)
    if len(samples) == 0:
        # Nothing to stretch — emit silence of the requested length.
        return np.zeros(target_len, dtype=np.float32)

    # Too few samples for a meaningful phase-vocoder pass: just pad/trim the raw
    # audio to the requested length instead of stretching (which would warn).
    if len(samples) < 512:
        if len(samples) < target_len:
            return np.pad(samples, (0, target_len - len(samples))).astype(np.float32)
        return samples[:target_len].astype(np.float32)

    rate = len(samples) / float(target_len)
    rate = float(np.clip(rate, min_rate, max_rate))

    stretched = librosa.effects.time_stretch(samples, rate=rate)

    # Force the length to match exactly: pad with silence or trim the tail.
    if len(stretched) < target_len:
        stretched = np.pad(stretched, (0, target_len - len(stretched)))
    else:
        stretched = stretched[:target_len]
    return stretched.astype(np.float32)


def apply_fades(samples: np.ndarray, sample_rate: int, fade_ms: float = 8.0) -> np.ndarray:
    """Apply short fade-in/out ramps to a segment.

    Concatenating independently processed segments can create clicks at the
    seams (because waveforms rarely meet at zero).  A few milliseconds of fade
    on each end removes those clicks and makes the joins sound smoother — a
    small but important touch for naturalness.
    """
    n = len(samples)
    fade = min(int(sample_rate * fade_ms / 1000.0), n // 2)
    if fade <= 0:
        return samples

    out = samples.copy()
    ramp = np.linspace(0.0, 1.0, fade, dtype=samples.dtype)
    out[:fade] *= ramp
    out[-fade:] *= ramp[::-1]
    return out
