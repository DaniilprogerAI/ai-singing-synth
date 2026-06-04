"""
tts_engine.py
=============

This module is responsible for step 2 of the pipeline: turning *text* into a
*speaking* (not yet singing) waveform, completely offline.

Why an abstraction layer?
-------------------------
The task asks for Piper TTS or Coqui TTS.  Both are excellent local engines but
they are heavy dependencies and need model files to be downloaded first.  To
keep the project usable out-of-the-box (and to keep the example runnable on a
machine with nothing downloaded yet) we define a tiny ``TTSEngine`` interface
and ship three implementations:

* :class:`PiperTTSEngine`  – uses Piper (recommended, very natural, fast).
* :class:`CoquiTTSEngine`  – uses Coqui 🐸TTS (also supports Russian, emotion).
* :class:`EspeakTTSEngine` – uses the lightweight ``espeak-ng`` CLI as a robust
  fallback that is always available and needs no model download.

``generate_tts()`` at the bottom is the public, engine-agnostic entry point
referenced in the task (the ``Generate_tts()`` function).  It auto-selects the
best engine that is actually installed, so the rest of the code never has to
care which one is in use.

All engines return the same thing: a tuple ``(samples, sample_rate)`` where
``samples`` is a mono ``float32`` numpy array in the range ``[-1, 1]``.  Working
in that one canonical format keeps the DSP code (pitch.py / timing.py) simple.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import wave
from typing import Optional, Tuple

import numpy as np

# Type alias: every engine yields raw mono float samples plus their sample rate.
Audio = Tuple[np.ndarray, int]


def _read_wav_mono_float(path: str) -> Audio:
    """Read a WAV file from disk into a mono float32 array in ``[-1, 1]``.

    We deliberately use the standard-library :mod:`wave` module here so this
    helper has no third-party dependency and works for any engine that can
    write a WAV file.
    """
    with wave.open(path, "rb") as wav:
        n_channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        raw = wav.readframes(wav.getnframes())

    # Map the WAV bit-depth to the matching numpy integer type.
    dtype = {1: np.int8, 2: np.int16, 4: np.int32}.get(sample_width)
    if dtype is None:
        raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes")

    data = np.frombuffer(raw, dtype=dtype).astype(np.float32)

    # Normalise integers to the [-1, 1] float range expected downstream.
    max_value = float(np.iinfo(dtype).max)
    data /= max_value

    # Down-mix to mono by averaging channels if the engine produced stereo.
    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)

    return data, sample_rate


class TTSEngine:
    """Minimal interface every TTS backend must implement.

    Subclasses only need to override :meth:`synthesize`.  ``emotion`` and
    ``speaker`` are accepted by every engine for a uniform call signature, even
    if a particular backend ignores them.
    """

    name = "base"

    def synthesize(
        self,
        text: str,
        *,
        language: str = "en",
        emotion: str = "neutral",
        speaker: Optional[str] = None,
    ) -> Audio:
        raise NotImplementedError

    @staticmethod
    def is_available() -> bool:
        """Whether this engine can actually run in the current environment."""
        return False


class EspeakTTSEngine(TTSEngine):
    """Fallback engine built on the ``espeak-ng`` command-line tool.

    espeak-ng is a small, classic *formant* synthesiser.  It does not sound as
    natural as Piper/Coqui, but it is tiny, always offline, ships Russian and
    dozens of other languages, and needs no model download — which makes it the
    perfect default so the example always produces sound.

    ``emotion`` is emulated crudely by nudging the speaking pitch and speed,
    just enough to demonstrate that the parameter flows through the system.
    """

    name = "espeak"

    # Map a friendly language code to espeak-ng's voice identifier.
    _LANG_TO_VOICE = {"en": "en", "ru": "ru"}

    # Very rough emotion presets: (pitch 0-99, words-per-minute, amplitude).
    _EMOTION_PRESETS = {
        "neutral": (50, 175, 100),
        "happy": (70, 200, 110),
        "sad": (30, 130, 80),
        "angry": (40, 190, 130),
    }

    @staticmethod
    def is_available() -> bool:
        return shutil.which("espeak-ng") is not None

    def synthesize(
        self,
        text: str,
        *,
        language: str = "en",
        emotion: str = "neutral",
        speaker: Optional[str] = None,
    ) -> Audio:
        voice = self._LANG_TO_VOICE.get(language, language)
        pitch, wpm, amplitude = self._EMOTION_PRESETS.get(
            emotion, self._EMOTION_PRESETS["neutral"]
        )

        # espeak-ng writes to a temp WAV file which we then read back as floats.
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        try:
            subprocess.run(
                [
                    "espeak-ng",
                    "-v", voice,
                    "-p", str(pitch),
                    "-s", str(wpm),
                    "-a", str(amplitude),
                    "-w", tmp.name,
                    text,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return _read_wav_mono_float(tmp.name)
        finally:
            os.unlink(tmp.name)


class PiperTTSEngine(TTSEngine):
    """Engine backed by `Piper <https://github.com/rhasspy/piper>`_.

    Piper is the recommended backend: it is fast, fully offline and sounds far
    more natural than espeak.  It needs a voice model (an ``.onnx`` file plus a
    ``.onnx.json`` config) which you download once.  Russian voices are
    available from the Piper voice catalogue.

    Set the model path either via the ``model_path`` argument or the
    ``PIPER_MODEL`` environment variable.
    """

    name = "piper"

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path or os.environ.get("PIPER_MODEL")
        self._voice = None  # lazily loaded on first use

    @staticmethod
    def is_available() -> bool:
        # Available only if the library imports *and* a model path is configured.
        try:
            import piper  # noqa: F401
        except Exception:
            return False
        return bool(os.environ.get("PIPER_MODEL"))

    def _load(self):
        if self._voice is None:
            # Imported lazily so the dependency is optional.
            from piper.voice import PiperVoice

            if not self.model_path:
                raise RuntimeError(
                    "PiperTTSEngine needs a model: pass model_path=... or set "
                    "the PIPER_MODEL environment variable to a .onnx voice file."
                )
            self._voice = PiperVoice.load(self.model_path)
        return self._voice

    def synthesize(
        self,
        text: str,
        *,
        language: str = "en",
        emotion: str = "neutral",
        speaker: Optional[str] = None,
    ) -> Audio:
        voice = self._load()

        # Piper streams raw 16-bit PCM chunks; we concatenate them all.
        pcm = bytearray()
        for chunk in voice.synthesize_stream_raw(text):
            pcm.extend(chunk)

        samples = np.frombuffer(bytes(pcm), dtype=np.int16).astype(np.float32)
        samples /= float(np.iinfo(np.int16).max)
        sample_rate = voice.config.sample_rate
        return samples, sample_rate


class CoquiTTSEngine(TTSEngine):
    """Engine backed by `Coqui TTS <https://github.com/coqui-ai/TTS>`_.

    Coqui supports many multilingual and multi-speaker models, some of which
    expose emotion/speaker controls directly.  It is heavier than Piper but very
    capable.  The default model name can be overridden via ``model_name`` or the
    ``COQUI_MODEL`` environment variable.
    """

    name = "coqui"

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = (
            model_name
            or os.environ.get("COQUI_MODEL")
            or "tts_models/multilingual/multi-dataset/your_tts"
        )
        self._tts = None

    @staticmethod
    def is_available() -> bool:
        try:
            import TTS  # noqa: F401
        except Exception:
            return False
        return True

    def _load(self):
        if self._tts is None:
            from TTS.api import TTS as CoquiTTS

            # gpu=False keeps everything on CPU so it runs anywhere.
            self._tts = CoquiTTS(self.model_name, progress_bar=False, gpu=False)
        return self._tts

    def synthesize(
        self,
        text: str,
        *,
        language: str = "en",
        emotion: str = "neutral",
        speaker: Optional[str] = None,
    ) -> Audio:
        tts = self._load()

        # Different Coqui models accept different kwargs; we pass language and
        # speaker only when the loaded model actually supports them.
        kwargs = {}
        if getattr(tts, "is_multi_lingual", False):
            kwargs["language"] = language
        if getattr(tts, "is_multi_speaker", False) and speaker:
            kwargs["speaker"] = speaker

        wav = tts.tts(text=text, **kwargs)
        samples = np.asarray(wav, dtype=np.float32)
        sample_rate = tts.synthesizer.output_sample_rate
        return samples, sample_rate


# Engines listed in order of preference: best-sounding first, fallback last.
_ENGINE_PRIORITY = (PiperTTSEngine, CoquiTTSEngine, EspeakTTSEngine)


def select_engine(prefer: Optional[str] = None) -> TTSEngine:
    """Return the best available :class:`TTSEngine`.

    Parameters
    ----------
    prefer:
        Optional engine name (``"piper"``, ``"coqui"`` or ``"espeak"``).  If the
        preferred engine is available it is used; otherwise we fall back to the
        first available engine by priority.
    """
    by_name = {cls.name: cls for cls in _ENGINE_PRIORITY}

    if prefer:
        cls = by_name.get(prefer)
        if cls is None:
            raise ValueError(f"Unknown TTS engine: {prefer!r}")
        if cls.is_available():
            return cls()
        # Fall through to auto-selection if the preferred one is not usable.

    for cls in _ENGINE_PRIORITY:
        if cls.is_available():
            return cls()

    raise RuntimeError(
        "No TTS engine available. Install 'piper-tts' or 'TTS', or make sure "
        "the 'espeak-ng' command-line tool is on your PATH."
    )


def generate_tts(
    text: str,
    *,
    language: str = "en",
    emotion: str = "neutral",
    speaker: Optional[str] = None,
    engine: Optional[TTSEngine] = None,
    prefer: Optional[str] = None,
) -> Audio:
    """Generate a plain (spoken) TTS waveform for ``text``.

    This is the ``Generate_tts()`` building block from the task.  It is the very
    first step of singing synthesis: we always start from ordinary speech and
    *then* bend it towards the melody.

    Parameters
    ----------
    text:
        The words to speak.
    language:
        Language code, e.g. ``"en"`` or ``"ru"`` (Russian).
    emotion:
        A coarse emotional colour (``"neutral"``, ``"happy"``, ``"sad"``,
        ``"angry"``).  How strongly it is honoured depends on the engine.
    speaker:
        Optional speaker id for multi-speaker models.
    engine:
        An explicit engine instance.  If omitted, the best available engine is
        selected automatically (optionally biased by ``prefer``).

    Returns
    -------
    (samples, sample_rate):
        Mono ``float32`` samples in ``[-1, 1]`` and their sample rate in Hz.
    """
    if engine is None:
        engine = select_engine(prefer=prefer)
    return engine.synthesize(
        text, language=language, emotion=emotion, speaker=speaker
    )
