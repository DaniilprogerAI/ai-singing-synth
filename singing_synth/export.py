"""
export.py
=========

The final step of the pipeline: take the synthesized float waveform and write it
to disk as a real audio file.  As requested, this uses **pydub** (which in turn
uses ffmpeg), so the same code path can also export ``mp3``/``ogg``/... simply by
changing the file extension.

The single public function here is :func:`export_song` — the ``Export_song()``
building block from the task.
"""

from __future__ import annotations

import numpy as np
from pydub import AudioSegment


def float_to_audiosegment(samples: np.ndarray, sample_rate: int) -> AudioSegment:
    """Convert a mono float32 array in ``[-1, 1]`` into a pydub ``AudioSegment``.

    pydub works with integer PCM internally, so we:

    1. clip to ``[-1, 1]`` (defensive: prevents wrap-around distortion if some
       DSP step pushed a sample slightly out of range);
    2. scale up to signed 16-bit;
    3. hand the raw bytes to pydub together with the format description.
    """
    clipped = np.clip(samples, -1.0, 1.0)
    int16 = (clipped * np.iinfo(np.int16).max).astype(np.int16)

    return AudioSegment(
        data=int16.tobytes(),
        sample_width=2,        # 16-bit = 2 bytes per sample
        frame_rate=sample_rate,
        channels=1,            # mono
    )


def export_song(
    samples: np.ndarray,
    sample_rate: int,
    path: str,
    *,
    fmt: str | None = None,
    normalize: bool = True,
) -> str:
    """Write the final waveform to ``path`` as a WAV (or other) audio file.

    Parameters
    ----------
    samples:
        The finished mono float waveform of the whole song.
    sample_rate:
        Sample rate in Hz.
    path:
        Output file path.  The extension decides the format unless ``fmt`` is
        given (e.g. ``"song.wav"`` -> WAV).
    fmt:
        Explicit format override understood by ffmpeg (``"wav"``, ``"mp3"`` ...).
    normalize:
        If ``True`` (default) scale the audio so its loudest sample sits near
        full scale.  This makes the quiet, processed singing comfortably
        audible without clipping.

    Returns
    -------
    The ``path`` that was written, for convenience.
    """
    audio = samples.astype(np.float32)

    if normalize:
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 0.0:
            audio = audio / peak * 0.97  # leave a little headroom below clipping

    segment = float_to_audiosegment(audio, sample_rate)

    # Derive the format from the file extension when not explicitly provided.
    if fmt is None:
        fmt = path.rsplit(".", 1)[-1].lower() if "." in path else "wav"

    segment.export(path, format=fmt)
    return path
