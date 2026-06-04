"""
singing_synth
=============

Experimental, fully-local AI **singing** synthesis.

The idea in one sentence: generate ordinary speech with a local TTS engine, then
use DSP (pitch shifting + time stretching) to bend that speech onto a melody so
it *sings* instead of just talks.

Public building blocks (mirroring the functions requested in the task):

* :func:`generate_tts`         – speak text with a local engine (``Generate_tts``)
* :func:`pitch_shift_segment`  – retune a clip to a note (``Step_shift_segment``)
* :func:`apply_note_timing`    – fit a clip to a note's duration (``Apply_note_timing``)
* :func:`export_song`          – write the result to WAV (``Export_song``)

High-level convenience:

* :func:`synthesize_song`      – run the whole pipeline in one call
* :class:`Note`                – describe one note of the melody
"""

from .dsp import apply_fades, apply_note_timing, estimate_f0, pitch_shift_segment
from .export import export_song
from .notes import Note, freq_to_midi, midi_to_freq, note_name_to_midi, to_freq
from .segmentation import split_audio, split_into_syllables
from .synth import SongResult, synthesize_song
from .tts_engine import (
    CoquiTTSEngine,
    EspeakTTSEngine,
    PiperTTSEngine,
    TTSEngine,
    generate_tts,
    select_engine,
)

__all__ = [
    "Note",
    "to_freq",
    "midi_to_freq",
    "freq_to_midi",
    "note_name_to_midi",
    "generate_tts",
    "select_engine",
    "TTSEngine",
    "PiperTTSEngine",
    "CoquiTTSEngine",
    "EspeakTTSEngine",
    "pitch_shift_segment",
    "apply_note_timing",
    "estimate_f0",
    "apply_fades",
    "split_into_syllables",
    "split_audio",
    "synthesize_song",
    "SongResult",
    "export_song",
]

__version__ = "0.1.0"
