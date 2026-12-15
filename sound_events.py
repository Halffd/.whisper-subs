"""Sound-event detection: the CNN stage of an ASR pipeline.

Speech recognition answers *what was said*; it says nothing about the audio
it could not transcribe. A music bed, a laugh track, a round of applause over
a talk show: whisper either drops them silently or invents text over them.
Neither is a subtitle.

A CNN audio-tagging model answers *what is happening*, which is the missing
third stage — Android's Live Caption builds its ``[APPLAUSE]`` cues from a
CNN sound-event classifier for exactly this reason. Here the model is a
Zipformer trained on AudioSet, exposing all 527 AudioSet classes.

The output is a list of ``(start, end, label, probability)`` windows, ready to
become subtitle cues. Two deliberate choices shape it:

- **One pass over the whole file, not per cue.** A classifier gives one set
  of labels per input window, so the audio is scanned in fixed windows and
  each window's labels become one cue. Overlapping windows cost CPU and buy
  nothing here, because a cue from a partially-matching window is noise.
- **Only non-speech classes are emitted.** ``Speech`` and its variants are
  what the transcription stage already covers; re-emitting them would
  duplicate dialogue as a ``[Speech]`` cue.
"""

from __future__ import annotations

import os
import subprocess
import wave
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

Region = Tuple[float, float]

# --- model provenance -----------------------------------------------------

MODEL_ID = "zipformer-audio-tagging-2024-04-15"
MODEL_NAME = "Zipformer audio tagging (AudioSet 527, int8)"
MODEL_SOURCE = (
    "https://huggingface.co/k2-fsa/sherpa-onnx-zipformer-audio-tagging-"
    "2024-04-15"
)
LABELS_SOURCE = (
    "https://huggingface.co/k2-fsa/sherpa-onnx-zipformer-audio-tagging-"
    "2024-04-09/resolve/main/class_labels_indices.csv"
)
MODEL_BYTES = 68_358_288

# Labels that are the transcriber's job, not the tagger's. Everything else in
# the 527-class set may become a cue.
_SPEECH_LABELS = frozenset(
    {
        "speech",
        "male speech, man speaking",
        "female speech, woman speaking",
        "child speech, kid speaking",
        "conversation",
        "narration, monologue",
        "babbling",
        "speech synthesizer",
        "shout",
        "bellow",
        "whoop",
        "yell",
        "battle cry",
        "children shouting",
        "screaming",
        "whispering",
        "rapping",
        "hubbub, speech noise, speech babble",
        "speech identification",
    }
)

# A window shorter than this cannot be labelled reliably: the model was
# trained on 10s clips, and a fragment is dominated by its edges.
_MIN_WINDOW_SECONDS = 1.0

Write = Callable[[str], None]


def cache_root() -> str:
    """Where the model and labels live, honouring the project's override."""
    root = os.environ.get("WHISPERSUBS_MODELS_DIR")
    if root:
        return root
    return os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "models", "audio-tagging")
    )


def model_path(model: Optional[str] = None) -> str:
    """Path to the tagging model.

    `model` names a sherpa-onnx model id; the model shipped with the
    project is used when it is not given.
    """
    if model:
        return _sherpa_model_path(model)
    return os.path.join(cache_root(), "model.int8.onnx")


def _sherpa_model_path(model_id: str) -> str:
    """Path to a sherpa-onnx model prepared by `sherpa_models`."""
    try:
        import sherpa_models

        directory = sherpa_models.ensure_model(model_id)
        return os.path.join(directory, "model.int8.onnx")
    except Exception:
        # Fall back to the shipped layout so a missing optional
        # dependency cannot crash the stage.
        return os.path.join(cache_root(), "model.int8.onnx")


def labels_path() -> str:
    return os.path.join(cache_root(), "class_labels_indices.csv")


def is_installed(model: Optional[str] = None) -> bool:
    """True when both the model and its label table are present."""
    if model:
        return os.path.exists(model_path(model))
    return os.path.exists(model_path()) and os.path.exists(labels_path())


@dataclass
class Event:
    """One labelled span of audio."""

    start: float
    end: float
    label: str
    prob: float

    @property
    def text(self) -> str:
        """The cue text, in the ``[LABEL]`` convention the SRT already uses."""
        return f"[{self.label.upper()}]"


# --- audio ----------------------------------------------------------------

def decode_pcm(path: str, sample_rate: int = 16000) -> Optional[Any]:
    """Decode any media file to mono float32 PCM at ``sample_rate``."""
    try:
        import numpy as np

        proc = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-v", "error",
                "-i", path, "-vn", "-ac", "1", "-ar", str(sample_rate),
                "-f", "f32le", "-",
            ],
            capture_output=True,
            check=False,
            timeout=1800,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if not proc.stdout:
        return None
    samples = np.frombuffer(proc.stdout, dtype=np.float32)
    return samples if samples.size else None


# --- detection ------------------------------------------------------------

def detect_events(
    audio_file: str,
    write: Write = print,
    window_seconds: float = 10.0,
    step_seconds: Optional[float] = None,
    threshold: float = 0.25,
    top_k: int = 3,
    include_speech: bool = False,
    model: Optional[str] = None,
) -> List[Event]:
    """Sound events over ``audio_file``, as ``[start, end, label, prob]``.

    The audio is scanned in ``window_seconds`` windows advancing by
    ``step_seconds`` (default: the window length, i.e. non-overlapping). Each
    window yields at most ``top_k`` labels above ``threshold``.

    `model` names the tagging model to load; the model shipped with the
    project is used when it is not given.

    Returns [] when the model is not installed, ffmpeg is missing, or the
    file cannot be decoded — sound events are an enrichment, and a missing
    one must not fail a transcription. That trade-off is stated here rather
    than discovered from a silent exception.
    """
    if not is_installed(model):
        write(
            "Sound-event detection skipped: model not installed "
            f"(expected {model_path(model)})"
        )
        return []
    samples = decode_pcm(audio_file)
    if samples is None:
        write(f"Sound-event detection skipped: could not decode {audio_file}")
        return []

    duration = samples.size / 16000.0
    if duration < _MIN_WINDOW_SECONDS:
        return []

    window = max(_MIN_WINDOW_SECONDS, float(window_seconds))
    step = window if step_seconds is None else float(step_seconds)
    if step <= 0:
        step = window

    try:
        import sherpa_onnx
    except Exception as e:
        write(f"Sound-event detection skipped: sherpa-onnx unavailable ({e})")
        return []

    try:
        config = sherpa_onnx.AudioTaggingConfig()
        config.model.zipformer.model = model_path(model)
        config.labels = labels_path()
        config.top_k = int(top_k)
        tagger = sherpa_onnx.AudioTagging(config)
    except Exception as e:
        write(f"Sound-event detection skipped: model failed to load ({e})")
        return []

    events: List[Event] = []
    start = 0.0
    while start < duration:
        end = min(duration, start + window)
        lo = int(start * 16000)
        hi = int(end * 16000)
        chunk = samples[lo:hi]

        if chunk.size < int(_MIN_WINDOW_SECONDS * 16000):
            break

        try:
            stream = tagger.create_stream()
            stream.accept_waveform(16000, chunk)
            results = tagger.compute(stream, top_k=int(top_k))
        except Exception as e:
            write(f"Sound-event tagging failed at {start:.0f}s ({e})")
            return events

        for event in results:
            label = str(event.name)
            if not include_speech and label.strip().lower() in _SPEECH_LABELS:
                continue
            if event.prob < threshold:
                continue
            events.append(Event(start, end, label, float(event.prob)))

        start += step

    write(
        f"Sound-event detection: {len(events)} event(s) over "
        f"{duration:.0f}s of audio"
    )
    return events


def merge_adjacent(events: List[Event]) -> List[Event]:
    """Coalesce repeats of one label in touching windows.

    A sustained music bed spans several windows; without merging it becomes
    a dozen identical ``[MUSIC]`` cues, which is worse than none. Adjacent
    windows of the same label merge when their timestamps meet, and the
    probability of the merged cue is the mean of its parts.
    """
    if not events:
        return []
    ordered = sorted(events, key=lambda e: (e.start, e.end))
    merged: List[Event] = [ordered[0]]
    for event in ordered[1:]:
        last = merged[-1]
        if (
            event.label == last.label
            and event.start <= last.end + 1e-6
        ):
            merged[-1] = Event(
                last.start,
                event.end,
                last.label,
                (last.prob + event.prob) / 2.0,
            )
        else:
            merged.append(event)
    return merged