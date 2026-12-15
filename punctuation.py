"""Punctuation and capitalisation restoration.

An acoustic model writes what was said, not how it was punctuated:
"so what do you think" comes out of faster-whisper without the question
mark, and a sentence that starts a paragraph comes out lower-case.
Restoring that is a separate model — a punctuation model — running over
the text, not the audio.

The model here is sherpa-onnx's English punctuation and capitalisation
model (Edge-Punct-Casing), which is fetched, hash-verified and cached by
the same machinery the sherpa recognisers use.

The stage is an *enrichment*: a missing model, an unsupported language or
a failure must never cost the user their transcript. Every entry point
degrades to "text unchanged" and says so.
"""

from __future__ import annotations

import os
from typing import Callable, List, Optional

# Model ids this module can drive. The catalogue lives in
# ``sherpa_models``; the names are repeated here so the stage does not
# depend on that module's import cost.
PUNCTUATION_MODEL_IDS = ("punct-en-2024-08-06",)

# The default model. English is the only language the shipped model
# covers, and it is the language the pipeline most often needs fixed up.
DEFAULT_MODEL = PUNCTUATION_MODEL_IDS[0]

# Cues shorter than this are left alone. A one-word cue has no internal
# structure to restore, and the model tends to attach a stray comma.
_MIN_CUE_CHARS = 12

_PUNCTUATORS: dict = {}


def available_models() -> List[str]:
    """Model ids that can drive the punctuation stage."""
    return list(PUNCTUATION_MODEL_IDS)


def is_installed(model_id: str = DEFAULT_MODEL) -> bool:
    """True when the model's files are present and verified."""
    try:
        import sherpa_models

        model = sherpa_models.get_model(model_id)
        return model is not None and model.installed()
    except Exception:
        return False


def _load(model_id: str, write: Callable = print):
    """Load (and cache) the punctuation model.

    Returns the sherpa-onnx object, or None when it cannot be loaded.
    """
    cached = _PUNCTUATORS.get(model_id)
    if cached is not None:
        return cached

    try:
        import sherpa_onnx

        import sherpa_models
    except Exception as e:
        write(f"Punctuation model unavailable ({e})")
        return None

    try:
        directory = sherpa_models.ensure_model(model_id, write=write)
    except Exception as e:
        write(f"Punctuation model could not be prepared ({e})")
        return None

    model = sherpa_models.get_model(model_id)
    if model is None:
        write(f"Unknown punctuation model '{model_id}'")
        return None

    try:
        config = sherpa_onnx.OnlinePunctuationConfig()
        config.model_config.bpe_vocab = os.path.join(directory, "bpe.vocab")
        config.model_config.cnn_bilstm = os.path.join(directory, "model.int8.onnx")
        punct = sherpa_onnx.OnlinePunctuation(config)
    except Exception as e:
        write(f"Punctuation model failed to load ({e})")
        return None

    _PUNCTUATORS[model_id] = punct
    write(f"Loaded punctuation model: {model.name}")
    return punct


def restore_text(text: str, model_id: str = DEFAULT_MODEL, write: Callable = print) -> str:
    """Restore punctuation and capitalisation in one string.

    Returns the text unchanged when the model cannot run.
    """
    stripped = (text or "").strip()
    if not stripped:
        return text or ""
    if len(stripped) < _MIN_CUE_CHARS:
        return text

    punct = _load(model_id, write=write)
    if punct is None:
        return text

    try:
        restored = punct.add_punctuation_with_case(stripped)
    except Exception as e:
        write(f"Punctuation restoration failed ({e})")
        return text

    return restored or text


def restore_cues(
    cues: List[dict],
    model_id: str = DEFAULT_MODEL,
    write: Callable = print,
) -> List[dict]:
    """Restore punctuation in every cue of a transcript.

    `cues` are mappings with a ``text`` key. The list is returned
    unchanged when the model cannot run, so the caller can always use the
    result.
    """
    if not cues:
        return cues

    punct = _load(model_id, write=write)
    if punct is None:
        return cues

    restored_count = 0
    for cue in cues:
        text = str(cue.get("text", "")).strip()
        if not text or len(text) < _MIN_CUE_CHARS:
            continue
        try:
            new_text = punct.add_punctuation_with_case(text)
        except Exception as e:
            write(f"Punctuation restoration failed ({e})")
            break
        if new_text and new_text != text:
            cue["text"] = new_text
            restored_count += 1

    if restored_count:
        write(f"Restored punctuation in {restored_count} cue(s)")
    return cues


def restore_srt(
    srt_path: str,
    model_id: str = DEFAULT_MODEL,
    write: Callable = print,
) -> bool:
    """Restore punctuation in an SRT file in place.

    Returns True when the file was rewritten. A failure leaves the file
    untouched: half-punctuated subtitles are worse than none.
    """
    try:
        with open(srt_path, "r", encoding="utf-8", errors="replace") as handle:
            content = handle.read()
    except OSError as e:
        write(f"Punctuation stage could not read {srt_path}: {e}")
        return False

    blocks = content.strip().split("\n\n")
    out_blocks: List[str] = []
    changed = False
    for block in blocks:
        lines = block.splitlines()
        if len(lines) < 3 or "-->" not in lines[1]:
            out_blocks.append(block)
            continue
        text = "\n".join(lines[2:]).strip()
        if not text:
            out_blocks.append(block)
            continue
        restored = restore_text(text, model_id=model_id, write=write)
        if restored != text:
            changed = True
            out_blocks.append("\n".join([lines[0], lines[1], restored]))
        else:
            out_blocks.append(block)

    if not changed:
        return False

    try:
        with open(srt_path, "w", encoding="utf-8") as handle:
            handle.write("\n\n".join(out_blocks) + "\n")
    except OSError as e:
        write(f"Punctuation stage could not write {srt_path}: {e}")
        return False

    write(f"Punctuation restored in {srt_path}")
    return True
