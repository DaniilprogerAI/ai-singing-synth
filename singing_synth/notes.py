"""
notes.py
========

Helpers for working with musical pitch.

A "note" in this project can be expressed in three different ways, because
different users think about melodies differently:

* a **note name** such as ``"C4"``, ``"A#4"`` or ``"Db5"``;
* a **MIDI number** such as ``60`` (which is middle C / C4);
* a **frequency in Hz** such as ``261.63``.

Everything in the synthesis pipeline ultimately works in **Hz**, because that
is what we need in order to compute how far (in semitones) we have to shift a
piece of audio.  This module is the single place that knows how to convert
between the three representations, so the rest of the code can stay simple.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Union

# A4 (the A above middle C) is the standard tuning reference: 440 Hz.
# In MIDI, A4 is note number 69.  Every other note is derived from this anchor.
A4_FREQ_HZ = 440.0
A4_MIDI = 69

# Semitone offset of each pitch class relative to C within an octave.
# (C=0, C#=1, ... B=11).  Both sharps (#) and flats (b) are supported.
_NOTE_OFFSETS = {
    "C": 0, "C#": 1, "DB": 1,
    "D": 2, "D#": 3, "EB": 3,
    "E": 4, "FB": 4,
    "F": 5, "F#": 6, "GB": 6,
    "G": 7, "G#": 8, "AB": 8,
    "A": 9, "A#": 10, "BB": 10,
    "B": 11, "CB": 11,
}

# Regex that splits a note name into (letter+accidental, octave),
# e.g. "A#4" -> ("A#", "4").
_NOTE_RE = re.compile(r"^([A-Ga-g][#b]?)(-?\d+)$")

# A pitch can be given to the public API as a string ("C4"), an int (MIDI 60)
# or a float (frequency in Hz).  This alias documents that intent.
PitchLike = Union[str, int, float]


def note_name_to_midi(name: str) -> int:
    """Convert a note name such as ``"C4"`` or ``"Db5"`` into a MIDI number.

    The convention used here is the common one where middle C is ``C4`` and has
    MIDI number 60 (this is the convention used by most DAWs).
    """
    match = _NOTE_RE.match(name.strip())
    if not match:
        raise ValueError(f"Unrecognised note name: {name!r}")

    letter, octave = match.group(1).upper(), int(match.group(2))
    if letter not in _NOTE_OFFSETS:
        raise ValueError(f"Unrecognised note letter: {letter!r}")

    # MIDI number = 12 * (octave + 1) + offset-within-octave.
    # The "+ 1" is what makes C4 == 60 instead of 48.
    return 12 * (octave + 1) + _NOTE_OFFSETS[letter]


def midi_to_freq(midi: float) -> float:
    """Convert a (possibly fractional) MIDI number into a frequency in Hz.

    Each semitone is a frequency ratio of the twelfth root of two, so the
    formula is ``f = 440 * 2 ** ((midi - 69) / 12)``.
    """
    return A4_FREQ_HZ * (2.0 ** ((midi - A4_MIDI) / 12.0))


def freq_to_midi(freq: float) -> float:
    """Inverse of :func:`midi_to_freq` — convert a frequency to a MIDI number.

    Returns a *float* because a measured pitch is rarely exactly in tune.
    """
    import math

    return A4_MIDI + 12.0 * math.log2(freq / A4_FREQ_HZ)


def to_freq(pitch: PitchLike) -> float:
    """Normalise any supported pitch representation into a frequency in Hz.

    * ``str``   -> parsed as a note name ("C4").
    * ``int``   -> interpreted as a MIDI number (60).
    * ``float`` -> assumed to already be a frequency in Hz (261.63).

    This is the function the rest of the pipeline calls so it never has to care
    about how the caller chose to describe the melody.
    """
    if isinstance(pitch, str):
        return midi_to_freq(note_name_to_midi(pitch))
    if isinstance(pitch, bool):  # bool is a subclass of int — guard against it
        raise TypeError("Pitch cannot be a boolean")
    if isinstance(pitch, int):
        return midi_to_freq(pitch)
    if isinstance(pitch, float):
        return float(pitch)
    raise TypeError(f"Unsupported pitch type: {type(pitch)!r}")


def semitones_between(from_freq: float, to_freq_hz: float) -> float:
    """Return how many semitones separate two frequencies.

    A positive result means ``to_freq_hz`` is higher than ``from_freq``.
    This is exactly the number we hand to the pitch-shifter.
    """
    import math

    return 12.0 * math.log2(to_freq_hz / from_freq)


@dataclass
class Note:
    """A single note of the melody.

    Attributes
    ----------
    pitch:
        The target pitch, in any supported representation (name / MIDI / Hz).
    duration:
        How long the note should last, in **seconds**.
    lyric:
        The syllable (or word) that should be sung on this note.  This is
        optional: if you build the melody separately from the lyrics, the
        :func:`singing_synth.synth.synthesize_song` helper will fill it in by
        splitting the lyrics into syllables for you.
    """

    pitch: PitchLike
    duration: float
    lyric: str = ""

    @property
    def freq_hz(self) -> float:
        """The target pitch of this note as a frequency in Hz."""
        return to_freq(self.pitch)
