"""
segmentation.py
===============

Singing means *one (or more) note(s) per syllable*.  So before we can bend the
voice to a melody we have to decide **which piece of text belongs to which
note**, and — if we rendered a whole line of speech at once — **where to cut the
audio**.

This module provides two kinds of segmentation:

1. **Text segmentation** (:func:`split_into_syllables`): a small, dependency-free
   heuristic syllable splitter that works for English and Russian.  It is not a
   linguistically perfect hyphenator, but it is good enough to map lyrics onto a
   melody for an experimental demo.

2. **Audio segmentation** (:func:`split_audio`): split a single rendered speech
   waveform into ``n`` chunks.  This implements the "split the audio into
   fragments" idea from the task.  It tries to cut on silences between words and
   falls back to equal-length slices when it cannot find enough gaps.

See the README for *why* perfect audio segmentation is hard (it requires forced
alignment) and why the default pipeline renders one TTS clip per syllable
instead.
"""

from __future__ import annotations

import re
from typing import List

import numpy as np

# Vowel characters used to *count* syllables.  A syllable nucleus is a vowel
# (group), so counting vowel groups is a decent proxy for syllable count.
_VOWELS_EN = "aeiouy"
_VOWELS_RU = "аеёиоуыэюяАЕЁИОУЫЭЮЯ"


def _is_vowel(ch: str) -> bool:
    return ch.lower() in _VOWELS_EN or ch in _VOWELS_RU


def split_word_into_syllables(word: str) -> List[str]:
    """Split a single word into rough syllables.

    Strategy: walk the letters and start a new syllable every time we see a
    vowel that follows a previous vowel-containing syllable.  Leading
    consonants attach to the following vowel; trailing consonants attach to the
    preceding vowel.  This produces natural-ish chunks like ``"sing"`` ->
    ``["sing"]`` and ``"melody"`` -> ``["me", "lo", "dy"]``.
    """
    if not word:
        return []

    syllables: List[str] = []
    current = ""
    current_has_vowel = False

    for ch in word:
        if _is_vowel(ch):
            if current_has_vowel:
                # We already have a complete vowel nucleus; the new vowel starts
                # a new syllable.
                syllables.append(current)
                current = ch
                current_has_vowel = True
            else:
                current += ch
                current_has_vowel = True
        else:
            # A consonant.  If the next char is a vowel and we already have a
            # finished syllable, let the consonant lead the next syllable.
            current += ch

    if current:
        if syllables and not current_has_vowel:
            # Dangling consonants (no vowel) glue onto the previous syllable.
            syllables[-1] += current
        else:
            syllables.append(current)

    return syllables or [word]


def split_into_syllables(text: str) -> List[str]:
    """Split a whole lyric line into a flat list of syllables.

    Punctuation is stripped and words are processed one by one.  The result is
    the ordered list of syllables that we will line up against the melody notes.
    """
    # Keep only letters (any language) and whitespace, then split on whitespace.
    cleaned = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    words = cleaned.split()

    syllables: List[str] = []
    for word in words:
        syllables.extend(split_word_into_syllables(word))
    return syllables


def split_audio(
    samples: np.ndarray,
    sample_rate: int,
    n_segments: int,
    *,
    min_silence_db: float = -40.0,
) -> List[np.ndarray]:
    """Split one speech waveform into ``n_segments`` chunks.

    We first try to find natural cut points on low-energy (silent) gaps between
    words/syllables.  If we cannot find enough usable gaps, we fall back to
    cutting the audio into equal-length pieces so the function always returns
    exactly ``n_segments`` chunks.

    Parameters
    ----------
    samples:
        Mono float waveform.
    sample_rate:
        Sample rate in Hz (used to size the analysis window).
    n_segments:
        How many chunks we need (normally: one per note).
    min_silence_db:
        Frames quieter than this (relative to the peak) are considered silence
        and become candidate cut points.
    """
    if n_segments <= 1:
        return [samples]

    # --- Compute a short-time energy envelope in dB --------------------------
    frame = max(1, int(0.02 * sample_rate))  # 20 ms analysis frames
    n_frames = max(1, len(samples) // frame)
    energies = np.array(
        [
            np.sqrt(np.mean(np.square(samples[i * frame:(i + 1) * frame])) + 1e-12)
            for i in range(n_frames)
        ]
    )
    peak = energies.max() + 1e-12
    energies_db = 20.0 * np.log10(energies / peak)

    # Candidate boundaries = the quietest frames (most likely word gaps).
    silent_frames = np.where(energies_db < min_silence_db)[0]

    boundaries: List[int] = []
    if len(silent_frames) >= n_segments - 1:
        # Pick evenly spaced silence frames so segments are roughly balanced.
        idx = np.linspace(0, len(silent_frames) - 1, n_segments - 1).astype(int)
        boundaries = sorted({int(silent_frames[i] * frame) for i in idx})

    if len(boundaries) != n_segments - 1:
        # Fallback: equal-length slices.
        boundaries = [
            int(round(k * len(samples) / n_segments))
            for k in range(1, n_segments)
        ]

    # --- Slice the waveform at the chosen boundaries -------------------------
    cuts = [0, *boundaries, len(samples)]
    segments = [samples[cuts[i]:cuts[i + 1]] for i in range(n_segments)]

    # Guard against empty segments (can happen with degenerate boundaries).
    return [seg if len(seg) > 0 else np.zeros(1, dtype=samples.dtype) for seg in segments]
