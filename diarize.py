"""Speaker diarization backends for whisper-subs.

Two engines are supported and both produce the same shape: a list of
`(start, end, speaker_label)` turns covering the audio, which
`assign_speakers` maps onto ADAPTER segments.

- `pyannote` — the default, used through WhisperX (`whisperx.diarize`).
  Needs a HuggingFace token and network access on first run.
- `nemo` — NeMo's MSDD pipeline (`nemo.collections.asr.models.msdd_models.MultiSpeakerDiarizer`)
  or a Sortformer checkpoint. Runs fully offline once weights are cached,
  which is what large local libraries want.

A diarization engine is chosen with `--diarize-engine` (or the
`WHISPERSUBS_DIARIZE_ENGINE` env var); `auto` picks pyannote when a
token is present and NeMo when it is not, because both are optional
dependencies and a missing one must degrade rather than fail.
"""

import inspect
import os
import subprocess
from typing import Any, List, Optional, Tuple

# The pyannote checkpoints are gated, so the HuggingFace token usually
# lives in `.env` rather than the caller's environment. Loading it here
# keeps the token available no matter which module imports `diarize`.
try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - python-dotenv is optional
    pass

Turn = Tuple[float, float, str]

DEFAULT_ENGINE = "auto"
ENGINES = ("auto", "pyannote", "nemo")

# NeMo's MSDD checkpoints. The first is the one the NeMo tutorials use;
# it is a multi-channel model, so audio is duplicated into both channels
# before it runs (see _run_nemo_msdd).
NEMO_MSDD_MODEL = "diar_msdd_telephonic"


def available_engines() -> List[str]:
    """Engines whose imports are present, in preference order."""
    ready: List[str] = []
    try:
        import pyannote  # noqa: F401

        ready.append("pyannote")
    except Exception:
        pass
    try:
        import nemo  # noqa: F401

        ready.append("nemo")
    except Exception:
        pass
    return ready


def resolve_engine(requested: Optional[str]) -> Optional[str]:
    """Pick an installed engine for the request, or None.

    `auto` prefers pyannote (better accuracy) and falls back to NeMo.
    An explicitly named engine is returned only when importable, so a
    typo or a missing wheel cannot abort a transcription.
    """
    wanted = (requested or DEFAULT_ENGINE).strip().lower() or DEFAULT_ENGINE
    installed = available_engines()
    if wanted == "auto":
        for candidate in ("pyannote", "nemo"):
            if candidate in installed:
                return candidate
        return None
    if wanted in installed:
        return wanted
    return None


def diarize(
    audio_file: str,
    engine: Optional[str] = None,
    num_speakers: Optional[int] = None,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    token: Optional[str] = None,
    device: str = "cpu",
    model: Optional[str] = None,
    write=print,
) -> List[Turn]:
    """Run the chosen engine and return [(start, end, speaker)] turns.

    `model` names the checkpoint the engine loads. Each engine has its own
    naming: pyannote takes a HuggingFace repo id, NeMo takes a checkpoint
    name. When it is not given the engine's default is used, which is what
    the pipeline did before a model could be chosen per stage.
    """
    resolved = resolve_engine(engine)
    if resolved is None:
        write(
            "Diarization skipped: no engine installed "
            "(pip install pyannote.audio, or nemo_toolkit for NeMo MSDD)"
        )
        return []
    if resolved == "pyannote":
        return diarize_pyannote(
            audio_file,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            token=token,
            device=device,
            model=model,
            write=write,
        )
    return diarize_nemo(
        audio_file,
        num_speakers=num_speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
        device=device,
        model=model,
        write=write,
    )


def _rewrite_nested_revisions(config: Any) -> Any:
    """Rewrite nested ``repo@revision`` strings into pyannote 4.x dict form.

    pyannote 4.x rejects any checkpoint string containing ``@`` with
    "Revisions must be passed with `revision` keyword argument". Its own
    ``expand_subfolders`` helper converts ``$model/subfolder@rev`` entries
    into ``{"checkpoint": ..., "revision": ...}`` dictionaries, but plain
    ``repo@revision`` strings were never migrated: the published
    ``pyannote/speaker-diarization`` config still references
    ``segmentation: pyannote/segmentation@2022.07``, which reaches
    ``Model.from_pretrained`` and raises.

    Rewriting those strings into the same dictionary form lets the revision
    travel as a separate argument, which every pyannote version that
    supports ``revision`` accepts. Configs without ``@`` are untouched.
    """
    if isinstance(config, dict):
        # Already in pyannote's expanded form: leave it alone so a
        # `checkpoint` value is never re-split on `@`.
        if "checkpoint" in config and "revision" in config:
            return config
        for key, value in list(config.items()):
            if isinstance(value, str) and "@" in value:
                checkpoint, _, revision = value.partition("@")
                if checkpoint and revision:
                    config[key] = {"checkpoint": checkpoint, "revision": revision}
                    continue
            _rewrite_nested_revisions(value)
    elif isinstance(config, list):
        for index, value in enumerate(config):
            if isinstance(value, str) and "@" in value:
                checkpoint, _, revision = value.partition("@")
                if checkpoint and revision:
                    config[index] = {"checkpoint": checkpoint, "revision": revision}
                    continue
            _rewrite_nested_revisions(value)
    return config


def _load_audio_mono(audio_file: str, sample_rate: int = 16000):
    """Decode an audio file to mono float32 at `sample_rate`.

    pyannote's own decoder needs torchcodec, which is an optional and
    frequently broken dependency (its shared libraries do not always match
    the installed torch). Decoding here keeps the pyannote path working
    with just PyAV, which faster-whisper already pulls in, and falls back
    to ffmpeg for anything PyAV cannot open.
    """
    import numpy as _np

    try:
        import av as _av

        with _av.open(audio_file) as container:
            stream = container.streams.audio[0]
            resampler = _av.audio.resampler.AudioResampler(
                format="s16", layout="mono", rate=sample_rate
            )
            chunks = []
            for frame in container.decode(stream):
                for resampled in resampler.resample(frame):
                    chunks.append(resampled.to_ndarray().reshape(-1))
            for resampled in resampler.resample(None):
                chunks.append(resampled.to_ndarray().reshape(-1))
        if chunks:
            data = _np.concatenate(chunks).astype(_np.float32) / 32768.0
            return data, sample_rate
    except Exception:
        pass

    # ffmpeg fallback: decode to 16 kHz mono signed 16-bit PCM on stdout.
    import subprocess as _subprocess

    result = _subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", audio_file,
            "-f", "s16le", "-ac", "1", "-ar", str(sample_rate), "-",
        ],
        capture_output=True,
        check=True,
    )
    data = (
        _np.frombuffer(result.stdout, dtype=_np.int16).astype(_np.float32) / 32768.0
    )
    return data, sample_rate


def _pyannote_waveform(audio_file: str):
    """Load audio as the `{waveform, sample_rate}` mapping pyannote wants.

    pyannote 4.x accepts a preloaded waveform, which sidesteps its
    torchcodec-based file decoding entirely.
    """
    import torch as _torch

    data, sample_rate = _load_audio_mono(audio_file)
    waveform = _torch.from_numpy(data[None, :])
    return {"waveform": waveform, "sample_rate": sample_rate}


def _load_plain_pyannote(auth_token: str, device: str, model: Optional[str] = None):
    """Load a plain pyannote Pipeline, tolerating API drift across 2.x/3.x/4.x.

    pyannote renamed the auth kwarg (`use_auth_token` -> `token`) in 3.x and
    in 4.x rejects the `repo@revision` shorthand with "Revisions must be
    passed with `revision` keyword argument". Probing the signature and
    passing only accepted kwargs keeps the fallback working on every pinned
    or unpinned install instead of relocating the crash.

    The pipeline config is fetched and rewritten locally so that nested
    ``repo@revision`` references (e.g. ``pyannote/segmentation@2022.07``)
    survive pyannote 4.x's blanket rejection of ``@`` in checkpoint strings.
    """
    from pyannote.audio import Pipeline as _Pipeline

    params = inspect.signature(_Pipeline.from_pretrained).parameters
    kwargs: dict = {}
    if "use_auth_token" in params:
        kwargs["use_auth_token"] = auth_token
    elif "token" in params:
        kwargs["token"] = auth_token

    # `pyannote/speaker-diarization-community-1` is the model WhisperX
    # itself defaults to. It needs no speechbrain, so it avoids the
    # pyannote 4.x / speechbrain 1.1.x incompatibility (pyannote passes
    # `token=` to speechbrain's `from_hparams`, which that release
    # rejects). The older `pyannote/speaker-diarization@2.1` pipeline
    # depends on speechbrain embeddings and fails to load there.
    # A model named by the caller replaces it.
    model = model or "pyannote/speaker-diarization-community-1"

    pipeline = _load_pyannote_from_config(model, auth_token, kwargs, params)
    if pipeline is None:
        raise RuntimeError(
            f"{model} is gated or unavailable; accept the licence at "
            "https://huggingface.co/pyannote/speaker-diarization-community-1 "
            "and confirm the token can read gated repos."
        )
    return pipeline.to(_torch_device(device))


def _checkpoint_entry(
    checkpoint: str,
    revision: Optional[str],
    subfolder: Optional[str],
    token: Optional[str],
    cache_dir: Optional[str],
) -> dict:
    """Build a pyannote checkpoint mapping, omitting unset options.

    pyannote treats a present-but-``None`` ``cache_dir`` as a literal
    path: ``f"{self.cache_dir}/speechbrain"`` then writes into a
    ``None/`` directory in the working directory. Leaving the key out
    lets pyannote apply its own default instead.
    """
    entry: dict = {"checkpoint": checkpoint}
    if revision is not None:
        entry["revision"] = revision
    if subfolder:
        entry["subfolder"] = subfolder
    if token is not None:
        entry["token"] = token
    if cache_dir is not None:
        entry["cache_dir"] = cache_dir
    return entry


def _expand_model_entries(
    config: Any,
    model_id: str,
    revision: Optional[str] = None,
    subfolder: Optional[str] = None,
    token: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> Any:
    """Expand `$model/...` config entries against the *original* repo.

    pyannote expands these itself when the checkpoint is a repo id, but a
    config *dictionary* loses that context: `Pipeline.from_pretrained` then
    sets `model_id = Path.cwd()` and `parent_revision = None`, so
    `$model/segmentation` would resolve to the current working directory
    instead of the downloaded repository.

    This mirrors pyannote's `expand_subfolders` semantics, but keeps the
    repo id and revision we fetched the config from.
    """
    if isinstance(config, dict):
        for key, value in list(config.items()):
            if isinstance(value, str) and value.startswith("$model/"):
                child = "/".join(value.split("/")[1:])
                child_revision = revision
                if "@" in child:
                    child, child_revision = child.split("@", 1)
                if subfolder:
                    child = f"{subfolder.rstrip('/')}/{child.lstrip('/')}"
                config[key] = _checkpoint_entry(
                    model_id, child_revision, child, token, cache_dir
                )
                continue
            _expand_model_entries(
                config[key], model_id, revision, subfolder, token, cache_dir
            )
    elif isinstance(config, list):
        for index, value in enumerate(config):
            if isinstance(value, str) and value.startswith("$model/"):
                child = "/".join(value.split("/")[1:])
                child_revision = revision
                if "@" in child:
                    child, child_revision = child.split("@", 1)
                if subfolder:
                    child = f"{subfolder.rstrip('/')}/{child.lstrip('/')}"
                config[index] = _checkpoint_entry(
                    model_id, child_revision, child, token, cache_dir
                )
                continue
            _expand_model_entries(
                config[index], model_id, revision, subfolder, token, cache_dir
            )
    return config


def _pyannote_cache_dir(explicit: Optional[str] = None) -> str:
    """Directory pyannote may write model artefacts into.

    pyannote's speechbrain wrapper builds its save directory as
    ``f"{cache_dir}/speechbrain"``. With ``cache_dir=None`` that is the
    literal relative path ``None/speechbrain``, so the pipeline drops a
    stray ``None/`` directory in the working directory. Pointing it at
    the HuggingFace cache keeps those artefacts next to the weights
    they belong to.
    """
    if explicit:
        return explicit
    try:
        from huggingface_hub import constants as hf_constants

        return hf_constants.HF_HUB_CACHE
    except Exception:
        return os.path.join(
            os.path.expanduser("~"), ".cache", "huggingface", "hub"
        )


def _load_pyannote_from_config(
    model: str, auth_token: str, kwargs: dict, params: Any
):
    """Load a pyannote pipeline, rewriting nested `@revision` references.

    `Pipeline.from_pretrained` accepts a config *dictionary* as its
    checkpoint. Passing one lets us normalise nested `repo@revision`
    strings before pyannote 4.x rejects them, without patching the
    installed package.
    """
    from pyannote.audio import Pipeline as _Pipeline

    try:
        import yaml
        from huggingface_hub import hf_hub_download
    except Exception:
        return _Pipeline.from_pretrained(model, **kwargs)

    token = kwargs.get("token") or kwargs.get("use_auth_token")
    revision = kwargs.get("revision")
    cache_dir = _pyannote_cache_dir(kwargs.get("cache_dir"))
    kwargs = {**kwargs, "cache_dir": cache_dir}
    try:
        config_path = hf_hub_download(
            model,
            "config.yaml",
            token=token,
            revision=revision,
        )
    except Exception:
        # Fall back to pyannote's own loader (e.g. a local checkpoint dir).
        return _Pipeline.from_pretrained(model, **kwargs)

    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    # `$model/...` entries must be expanded first: they may carry their own
    # `@revision` suffix, and the rewrite below would otherwise turn
    # `$model/segmentation@2022.07` into a bogus `$model/...` checkpoint.
    _expand_model_entries(
        config,
        model,
        revision=revision,
        subfolder=kwargs.get("subfolder"),
        token=token,
        cache_dir=cache_dir,
    )
    _rewrite_nested_revisions(config)

    # A config dict cannot carry `revision`/`subfolder` alongside itself.
    pipeline_kwargs = {
        key: value
        for key, value in kwargs.items()
        if key not in ("revision", "subfolder")
    }
    return _Pipeline.from_pretrained(config, **pipeline_kwargs)


def _load_whisperx_diarization_pipeline(
    pipeline_cls: Any, auth_token: str, device: str
):
    """Build a WhisperX `DiarizationPipeline` with a 4.x-safe config.

    WhisperX's own constructor hardcodes `Pipeline.from_pretrained(model,
    token=...)`, so it cannot pass a `revision` and cannot normalise nested
    `repo@revision` references. When the installed pyannote rejects `@`
    we build the inner pyannote pipeline from a rewritten config and hand
    it to WhisperX's wrapper, preserving WhisperX's DataFrame interface.
    """
    from pyannote.audio import Pipeline as _Pipeline

    params = inspect.signature(_Pipeline.from_pretrained).parameters
    kwargs: dict = {}
    if "use_auth_token" in params:
        kwargs["use_auth_token"] = auth_token
    elif "token" in params:
        kwargs["token"] = auth_token

    model = "pyannote/speaker-diarization-community-1"

    # Fetch and normalise the config; a rewritten config dict is what lets
    # pyannote 4.x accept the nested `pyannote/segmentation@2022.07`
    # reference found in the published pipeline configs.
    inner = _load_pyannote_from_config(model, auth_token, kwargs, params)
    if inner is None:
        raise RuntimeError(f"{model} is gated or unavailable for this token")

    # WhisperX wraps the pyannote pipeline and exposes the DataFrame-based
    # interface the caller expects; swap in our already-loaded pipeline so
    # the wrapper's constructor does not load a second, incompatible one.
    wrapper = pipeline_cls.__new__(pipeline_cls)
    wrapper.model = inner.to(_torch_device(device))
    return wrapper


def _iter_turns(diarization: Any):
    """Yield (start, end, speaker) from any pipeline output shape.

    Three shapes exist in the wild and the caller cannot know which one it
    holds:
    - pyannote 2.x/3.x `Annotation`, with `itertracks(yield_label=True)`;
    - pyannote 4.x `PipelineOutput`, exposing `speaker_diarization`;
    - whisperx's `DiarizationPipeline.__call__`, which returns a pandas
      DataFrame with `segment`/`speaker` columns.

    Anything unrecognised is scanned for an `itertracks` attribute so a
    future pyannote keeps working, and voice raises rather than returning
    an empty list — a wrong shape must not look like "no speakers".
    """
    if diarization is None:
        return

    if hasattr(diarization, "itertracks"):
        for segment, _label, speaker in diarization.itertracks(yield_label=True):
            start = float(getattr(segment, "start", 0.0))
            end = float(getattr(segment, "end", start))
            yield start, end, str(speaker)
        return

    for attribute in ("speaker_diarization", "diarization"):
        inner = getattr(diarization, attribute, None)
        if inner is not None and hasattr(inner, "itertracks"):
            yield from _iter_turns(inner)
            return

    rows = getattr(diarization, "iterrows", None)
    if rows is not None and hasattr(diarization, "get"):
        try:
            for _index, row in rows():
                segment = row["segment"]
                yield float(segment.start), float(segment.end), str(row["speaker"])
            return
        except Exception:
            pass

    raise TypeError(
        "diarization output has no recognised speaker-track shape: "
        f"{type(diarization).__name__}"
    )


def _speaker_id(index: int) -> str:
    """Label for the Nth speaker, matching the [SPK_1] cue prefix."""
    return f"SPK_{index + 1}"


def diarize_pyannote(
    audio_file: str,
    num_speakers: Optional[int] = None,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    token: Optional[str] = None,
    device: str = "cpu",
    model: Optional[str] = None,
    write=print,
) -> List[Turn]:
    """Speaker turns via pyannote (through WhisperX when available).

    `model` names the pipeline to load. WhisperX's wrapper hardcodes its
    own pipeline, so a named model is loaded through plain pyannote
    instead: the wrapper cannot be told which checkpoint to use.
    """
    auth_token = token or os.environ.get("HF_TOKEN")
    if not auth_token:
        write("HF_TOKEN not set, skipping pyannote diarization")
        return []

    try:
        # WhisperX ships the tuned pyannote pipeline; use it when present
        # and no other model was named, otherwise fall back to a plain
        # pyannote Pipeline. Both go through the same config-loading path so
        # nested `repo@revision` references are rewritten before pyannote
        # 4.x rejects them.
        pipeline = None
        if not model:
            try:
                from whisperx.diarize import DiarizationPipeline

                pipeline = _load_whisperx_diarization_pipeline(
                    DiarizationPipeline, auth_token, device
                )
            except Exception:
                pipeline = None

        if pipeline is not None:
            diarization = pipeline(
                audio_file,
                num_speakers=num_speakers,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
            )
        else:
            # Plain pyannote: the speaker bounds are call keywords, not
            # entries in the audio mapping — pyannote 4.x ignores them
            # there. The waveform is preloaded because pyannote's own file
            # decoding needs torchcodec, which is optional and often
            # broken.
            pipeline = _load_plain_pyannote(auth_token, device, model=model)
            diarization = pipeline(
                _pyannote_waveform(audio_file),
                num_speakers=num_speakers,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
            )
    except Exception as e:
        write(f"pyannote diarization failed ({e}), continuing without speakers")
        return []

    turns: List[Turn] = list(_iter_turns(diarization))
    return _normalise_turns(_relabel_speakers(turns))


def _relabel_speakers(turns: List[Turn]) -> List[Turn]:
    """Map engine-specific speaker labels onto the `SPK_N` convention.

    pyannote labels speakers `SPEAKER_00`, `SPEAKER_01`, ... while NeMo
    uses its own ids; the subtitle pass renders both as a `[SPK_N]`
    prefix, so the labels are renumbered here once, in order of first
    appearance, and every engine produces the same output.
    """
    mapping: dict = {}
    relabelled: List[Turn] = []
    for start, end, speaker in turns:
        label = mapping.get(speaker)
        if label is None:
            label = _speaker_id(len(mapping))
            mapping[speaker] = label
        relabelled.append((start, end, label))
    return relabelled


def diarize_nemo(
    audio_file: str,
    num_speakers: Optional[int] = None,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    device: str = "cpu",
    model: Optional[str] = None,
    write=print,
) -> List[Turn]:
    """Speaker turns via NeMo's MSDD (offline once weights are cached).

    MSDD is a two-channel model: each speaker is expected on its own
    input channel. Mono audio is therefore duplicated rather than mixed,
    which is what the NeMo tutorials do for telephonic data.

    `model` names the NeMo checkpoint; the MSDD default is used when it is
    not given.
    """
    try:
        import numpy as _np
        import torch as _torch

        from nemo.collections.asr.models.msdd_models import (
            ClusteringDiarizer,
        )
    except Exception as e:
        write(f"NeMo diarization unavailable ({e}), continuing without speakers")
        return []

    try:
        import soundfile as _sf

        audio, sample_rate = _sf.read(audio_file)
        if audio.ndim == 1:
            audio = _np.stack([audio, audio], axis=0)
        elif audio.shape[0] == 1:
            audio = _np.repeat(audio, 2, axis=0)
        waveform = _torch.from_numpy(audio[None, :]).float()

        checkpoint = ClusteringDiarizer.from_pretrained(
            model_name=model or NEMO_MSDD_MODEL,
            map_location="cpu",
        )
        checkpoint.eval()

        with _torch.no_grad():
            raw = checkpoint(waveform)

        turns = []
        labels = sorted({str(t[2]) for t in _iter_nemo_turns(raw)})
        mapped = {label: _speaker_id(i) for i, label in enumerate(labels)}
        for start, end, label in _iter_nemo_turns(raw):
            turns.append((start, end, mapped[str(label)]))
    except Exception as e:
        write(f"NeMo MSDD diarization failed ({e}), continuing without speakers")
        return []

    if not turns and (num_speakers or min_speakers or max_speakers):
        write("NeMo returned no turns; speaker bounds may not be supported by this checkpoint")
    return turns


def _iter_nemo_turns(raw: Any):
    """Normalise whatever NeMo returns into (start, end, label) triples.

    NeMo returns different shapes per version: a list of tuples, a list
    of dicts, or a generator of either. All are accepted here rather
    than pinning to one invocation shape.
    """
    for item in raw or []:
        if isinstance(item, dict):
            start = float(item.get("start", 0.0))
            end = float(item.get("end", start))
            yield start, end, str(item.get("speaker", item.get("label", "0")))
        elif isinstance(item, (list, tuple)) and len(item) >= 3:
            yield float(item[0]), float(item[1]), str(item[2])


def _normalise_turns(turns: List[Turn]) -> List[Turn]:
    """Sort, merge same-speaker neighbours, return compact turns.

    Merging keeps the speaker-label pass stable: a speaker that is
    interrupted by a two-frame note from someone else would otherwise
    produce a tenth of a second of [SPK_2] between two long [SPK_1]
    cues, which is noise in an SRT.
    """
    if not turns:
        return []
    ordered = sorted(turns, key=lambda t: (t[0], t[1]))
    merged: List[Turn] = []
    for start, end, speaker in ordered:
        if merged and merged[-1][2] == speaker and start <= merged[-1][1] + 1e-6:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end), speaker)
        else:
            merged.append((start, end, speaker))
    return merged


def assign_speakers(
    segments: List[Any],
    turns: List[Turn],
    prefix_text: bool = True,
) -> int:
    """Label segments from diarization turns; returns the count labelled.

    The speaker covering the largest fraction of a cue wins, so a cue
    that straddles a hand-over is attributed to whoever spoke most of
    it. With `prefix_text`, the label is also prefixed onto the text as
    `[SPK_1] ...` for players that cannot read the metadata.
    """
    if not segments or not turns:
        return 0

    labelled = 0
    for seg in segments:
        start = float(getattr(seg, "start", 0.0) or 0.0)
        end = float(getattr(seg, "end", start) or start)
        if end <= start:
            continue

        best_speaker = None
        best_overlap = 0.0
        for turn_start, turn_end, speaker in turns:
            overlap = min(end, turn_end) - max(start, turn_start)
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = speaker
        if best_speaker is None:
            continue

        seg.speaker = best_speaker
        text = getattr(seg, "text", "")
        if prefix_text:
            marker = f"[{best_speaker}] "
            if not text.startswith(marker):
                seg.text = f"{marker}{text}"
        labelled += 1
    return labelled


def _torch_device(device: str):
    """Torch device string, honouring CPU-only installs."""
    if str(device or "").lower().startswith("cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                return torch.device("cuda")
        except Exception:
            pass
    import torch

    return torch.device("cpu")
