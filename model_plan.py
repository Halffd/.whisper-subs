"""A plan describing which models run, and which pipeline stage each one owns.

The pipeline has five stages, and each may be driven by a different model:

- ``asr``         — speech recognition: the transcript itself
- ``vad``         — voice activity detection: which stretches hold speech
- ``diarize``     — speaker diarization: who is speaking when
- ``sound``       — sound-event tagging: ``[MUSIC]``, ``[APPLAUSE]``, ...
- ``punctuation`` — punctuation and capitalisation restoration

A *plan* names the models for those stages. It exists because the stages
have different model families and different model catalogues: a
faster-whisper checkpoint names an ASR model, a sherpa-onnx tagger names a
sound model, and the punctuation model is neither. Without a plan, "use
these models" has no representation, and each stage silently keeps its own
default — which is how a user asks for one thing and gets another.

The plan is also what makes *several* ASR models possible. Running two
recognisers over the same audio and keeping both outputs is a comparison
(`srt_compare` already scores them), not a merge: two transcripts of the
same words are not two versions of the same text. So the ASR stage holds a
*list*, and a separate **strategy** decides what happens to it:

``first``
    The first model that succeeds wins. This is the fallback chain the
    pipeline already had, made explicit.
``best``
    Every model runs; the resulting subtitles are scored and the best one
    is kept, the others saved beside it.
``merge``
    Every model runs; their cues are combined into one transcript. Useful
    when models disagree in different places — one handles a language the
    other mangles. Only the cues each model actually produced are used,
    so this never invents text.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

# The stages a model can own. "asr" is the transcript; the rest are
# enrichments that either consume the audio themselves (vad, diarize,
# sound) or post-process the text (punctuation).
STAGES = ("asr", "vad", "diarize", "sound", "punctuation")

# How the results of several ASR models are combined.
STRATEGIES = ("first", "best", "merge")

# A merged cue shorter than this flashes on screen and says nothing: it is
# the leftover sliver of a cue that another model won most of. Such a cue
# is folded into its neighbour instead.
_MIN_MERGED_CUE_SECONDS = 0.2

# Stage aliases, so the user can type the obvious word.
_STAGE_ALIASES = {
    "asr": "asr",
    "transcribe": "asr",
    "transcription": "asr",
    "stt": "asr",
    "speech": "asr",
    "vad": "vad",
    "voice": "vad",
    "diarize": "diarize",
    "diarization": "diarize",
    "speaker": "diarize",
    "sound": "sound",
    "events": "sound",
    "sound-events": "sound",
    "punct": "punctuation",
    "punctuation": "punctuation",
    "case": "punctuation",
}


class ModelPlanError(ValueError):
    """A plan could not be understood. The message names what is wrong."""


def canonical_stage(name: str) -> Optional[str]:
    """Canonical stage name for a user spelling, or None when unknown."""
    return _STAGE_ALIASES.get((name or "").strip().lower().replace("_", "-"))


@dataclass
class StageSpec:
    """One stage's configuration.

    ``model`` is the model that drives the stage. ``models`` is the
    full ASR list, which only the asr stage uses; for every other stage
    exactly one model applies, and the first entry of ``models`` is it.
    """

    stage: str
    model: Optional[str] = None
    models: List[str] = field(default_factory=list)
    enabled: bool = True

    def __post_init__(self) -> None:
        if not self.models and self.model:
            self.models = [self.model]
        if self.model is None and self.models:
            self.model = self.models[0]


@dataclass
class ModelPlan:
    """Which model drives each stage, and how several ASR models combine."""

    stages: Dict[str, StageSpec] = field(default_factory=dict)
    strategy: str = "first"

    def __post_init__(self) -> None:
        if self.strategy not in STRATEGIES:
            raise ModelPlanError(
                f"Unknown strategy '{self.strategy}'. Use one of: "
                + ", ".join(STRATEGIES)
            )
        for stage in STAGES:
            self.stages.setdefault(stage, StageSpec(stage=stage, enabled=False))

    # --- queries ---

    def model_for(self, stage: str) -> Optional[str]:
        """The model driving `stage`, or None when the stage is off."""
        spec = self.stages.get(stage)
        if spec is None or not spec.enabled:
            return None
        return spec.model

    def models_for(self, stage: str) -> List[str]:
        """Every model driving `stage`, in order."""
        spec = self.stages.get(stage)
        if spec is None or not spec.enabled:
            return []
        return list(spec.models)

    @property
    def asr_models(self) -> List[str]:
        return self.models_for("asr")

    @property
    def multi_model(self) -> bool:
        """True when more than one ASR model runs."""
        return len(self.asr_models) > 1

    def enabled_stages(self) -> List[str]:
        return [s for s in STAGES if self.stages[s].enabled]

    def describe(self) -> str:
        """One line per enabled stage, for the run log."""
        lines = []
        for stage in STAGES:
            spec = self.stages[stage]
            if not spec.enabled:
                continue
            models = ", ".join(spec.models) if spec.models else "(default)"
            lines.append(f"  {stage}: {models}")
        if self.multi_model:
            lines.append(f"  asr strategy: {self.strategy}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, object]:
        """Serialisable form, for job files and API payloads."""
        asr = self.stages.get("asr")
        return {
            "strategy": self.strategy,
            "asr_models": list(asr.models) if asr else [],
            "stages": {
                stage: {
                    "model": spec.model,
                    "models": list(spec.models),
                    "enabled": spec.enabled,
                }
                for stage, spec in self.stages.items()
                if spec.enabled
            },
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, object]]) -> "ModelPlan":
        """Rebuild a plan from `to_dict`, tolerating an older/partial form."""
        plan = cls()
        if not isinstance(data, dict):
            return plan
        strategy = data.get("strategy")
        if strategy in STRATEGIES:
            plan.strategy = str(strategy)
        stages = data.get("stages")
        if isinstance(stages, dict):
            for stage, spec in stages.items():
                canonical = canonical_stage(str(stage))
                if canonical is None or not isinstance(spec, dict):
                    continue
                models = spec.get("models") or []
                if isinstance(models, str):
                    models = [models]
                model = spec.get("model")
                if not models and model:
                    models = [str(model)]
                plan.stages[canonical] = StageSpec(
                    stage=canonical,
                    model=str(model) if model else None,
                    models=[str(m) for m in models],
                    enabled=bool(spec.get("enabled", True)),
                )
        return plan


def split_models(value: str) -> List[str]:
    """Split a comma-separated model list.

    Commas separate; spaces do not, because a model name may contain a
    space ("medium en") and the fuzzy matcher handles that better than a
    split ever could.
    """
    return [part.strip() for part in (value or "").split(",") if part.strip()]


def parse_stage_assignment(value: str) -> Tuple[str, str]:
    """Split ``stage=model`` into its parts.

    Accepts ``asr=large-v3``, ``asr:large-v3`` and ``asr large-v3``: the
    separators that read naturally differ, and rejecting two of them buys
    nothing.
    """
    text = (value or "").strip()
    if not text:
        raise ModelPlanError("Empty stage assignment")

    for separator in ("=", ":"):
        if separator in text:
            stage, _, model = text.partition(separator)
            return stage.strip(), model.strip()

    # "asr large-v3": split on the first run of whitespace.
    parts = text.split(None, 1)
    if len(parts) == 2:
        return parts[0], parts[1]
    raise ModelPlanError(
        f"Cannot read '{value}'. Use STAGE=MODEL, e.g. asr=large-v3."
    )


def build_plan(
    asr_models: Optional[Sequence[str]] = None,
    stage_models: Optional[Dict[str, str]] = None,
    strategy: str = "first",
    resolve: bool = True,
    known_models: Optional[Sequence[str]] = None,
) -> ModelPlan:
    """Build a plan from raw user input.

    `asr_models` is the list of speech-recognition models. `stage_models`
    maps a stage name to the model that drives it, for every stage other
    than ASR. `resolve` turns each name into a canonical one through the
    same fuzzy matcher the CLI already uses, so "lv3" and "large-v3" mean
    the same thing everywhere.
    """
    plan = ModelPlan(strategy=strategy)
    stage_models = stage_models or {}

    # Every stage named by `stage_models` first, so an explicit
    # "asr=..." in the stage map still lands on the ASR stage.
    resolved_stage_models: Dict[str, str] = {}
    for stage, model in stage_models.items():
        canonical = canonical_stage(stage)
        if canonical is None:
            raise ModelPlanError(
                f"Unknown stage '{stage}'. Known stages: " + ", ".join(STAGES)
            )
        if not (model or "").strip():
            raise ModelPlanError(f"No model given for stage '{canonical}'")
        resolved_stage_models[canonical] = model.strip()

    if asr_models:
        names = [m.strip() for m in asr_models if (m or "").strip()]
        if not names:
            raise ModelPlanError("No ASR model given")
        canonical_names = (
            [_resolve_model_name(name, known_models) for name in names]
            if resolve
            else names
        )
        plan.stages["asr"] = StageSpec(
            stage="asr", model=canonical_names[0], models=canonical_names
        )

    for stage, model in resolved_stage_models.items():
        # A stage model is not an ASR model: "silero" names a VAD engine and
        # a punctuation model names a sherpa bundle. Resolving them through
        # the ASR fuzzy matcher would turn "silero" into "small" and hand
        # the VAD stage a speech recogniser. Only the ASR stage is resolved.
        canonical_name = model
        if stage == "asr":
            canonical_name = (
                _resolve_model_name(model, known_models) if resolve else model
            )
            # An explicit asr= in the stage map joins the positional list
            # rather than replacing it: the user listed both, so both run.
            existing = plan.stages["asr"].models
            if canonical_name not in existing:
                existing = existing + [canonical_name]
            plan.stages["asr"] = StageSpec(
                stage="asr", model=existing[0], models=existing
            )
            continue
        plan.stages[stage] = StageSpec(
            stage=stage, model=canonical_name, models=[canonical_name]
        )

    return plan


def _resolve_model_name(name: str, known_models: Optional[Sequence[str]]) -> str:
    """Canonical name for a model, via the CLI's own resolver.

    A name that does not resolve is kept as typed: the transcription
    backend reports a precise error for an unknown model, and guessing
    here would hide the typo behind a different model.
    """
    if not known_models:
        return name
    try:
        import model_resolve

        resolved, _candidates = model_resolve.resolve_model(name, list(known_models))
        return resolved or name
    except Exception:
        return name


def default_plan(model_name: str) -> ModelPlan:
    """The plan a run gets when the user named only one model."""
    return build_plan(asr_models=[model_name], resolve=False)


def _single_stage_model(stage: str, value: str) -> str:
    """The one model a stage runs, or an error naming the stage.

    Every stage except ASR drives exactly one model, and none of them
    can run several. A comma-separated list therefore has no meaning
    here: taking the first would silently drop the rest, and passing the
    whole string on would reach the backend as one nonsense checkpoint
    name. Both are worse than saying so.
    """
    names = split_models(value)
    if not names:
        raise ModelPlanError(f"No model given for stage '{stage}'")
    if len(names) > 1:
        raise ModelPlanError(
            f"Stage '{stage}' runs one model, but {len(names)} were given: "
            + ", ".join(names)
            + ". Only the ASR stage accepts a list of models."
        )
    return names[0]


def plan_from_args(
    args,
    known_models: Optional[Sequence[str]] = None,
) -> ModelPlan:
    """Build a plan from parsed CLI arguments.

    The fast path keeps its shape: one positional model means one ASR
    model and nothing else changes. A model *list* means several ASR
    models run. The stage flags (`--vad-model`, `--diarize-model`, ...)
    assign a model to a stage, and `--punctuation-model` is the
    punctuation stage.
    """
    models: List[str] = []
    raw_model = getattr(args, "model", None)
    if raw_model:
        models = [m for m in split_models(raw_model) if m]
    extra = getattr(args, "extra_models", None) or []
    for group in extra:
        models.extend(split_models(group))

    stage_models: Dict[str, str] = {}
    for attribute, stage in (
        ("vad_model", "vad"),
        ("diarize_model", "diarize"),
        ("sound_model", "sound"),
        ("punctuation_model", "punctuation"),
    ):
        value = getattr(args, attribute, None)
        if value:
            stage_models[stage] = _single_stage_model(stage, value)

    # `--model-type STAGE=MODEL` assigns a model to a model type in one
    # argument. It joins the dedicated flags rather than replacing them:
    # the user listed both, so both apply. The last one given wins for
    # the same stage, which is the usual command-line reading.
    for assignment in getattr(args, "model_types", None) or []:
        stage, model = parse_stage_assignment(assignment)
        canonical = canonical_stage(stage)
        if canonical is None:
            raise ModelPlanError(
                f"Unknown model type '{stage}'. Known types: " + ", ".join(STAGES)
            )
        names = split_models(model)
        if not names:
            raise ModelPlanError(f"No model given for model type '{canonical}'")
        if canonical == "asr":
            # An explicit asr= joins the positional list.
            for name in names:
                if name not in models:
                    models.append(name)
            continue
        # A stage other than ASR runs one model.
        stage_models[canonical] = _single_stage_model(canonical, model)

    strategy = getattr(args, "model_strategy", None) or "first"
    if len(models) > 1 and strategy == "first":
        # Several models with no stated strategy: keep the first that
        # works, which is the behaviour the pipeline already had when a
        # model failed and a smaller one took over.
        strategy = "first"

    if not models and not stage_models:
        return ModelPlan()

    return build_plan(
        asr_models=models or None,
        stage_models=stage_models or None,
        strategy=strategy,
        known_models=known_models,
    )


def merge_cues(
    transcripts: List[Tuple[str, List[Dict[str, object]]]],
    write=print,
) -> List[Dict[str, object]]:
    """Combine several transcripts into one cue list.

    Each transcript is ``(model_name, cues)`` where a cue is a mapping
    with ``start``, ``end`` and ``text``. A stretch of audio is taken from
    the model that produced the most text there, so a model that only
    mangled that stretch does not overwrite a model that got it right.

    The result is a disjoint cover of the audio: every cue comes from one
    model and no two cues overlap, so no word is said twice. A cue that
    only partly won is clipped to the spans it won, so the text and the
    timestamps it carries always describe the same audio.
    """
    if not transcripts:
        return []

    # Bucket every cue by the audio span it covers. The buckets are the
    # unit of arbitration: two models disagreeing about one second of
    # audio is decided there, not cue by cue.
    boundaries = sorted(
        {
            float(cue["start"])
            for _name, cues in transcripts
            for cue in cues
            if cue.get("text", "").strip()
        }
        | {
            float(cue["end"])
            for _name, cues in transcripts
            for cue in cues
            if cue.get("text", "").strip()
        }
    )
    if not boundaries:
        return []

    owners: List[Optional[str]] = []
    for index in range(len(boundaries) - 1):
        start, end = boundaries[index], boundaries[index + 1]
        best_name: Optional[str] = None
        best_chars = 0
        for name, cues in transcripts:
            chars = sum(
                len(str(cue.get("text", "")))
                for cue in cues
                if float(cue.get("start", 0)) <= start
                and float(cue.get("end", 0)) >= end
            )
            if chars > best_chars:
                best_chars = chars
                best_name = name
        owners.append(best_name)

    # Re-derive cues from the winning model, clipped to the spans it won.
    # A cue is emitted once per contiguous run of spans it won, so two
    # models' cues never overlap: the result is a partition of the audio.
    merged: List[Dict[str, object]] = []
    for name, cues in transcripts:
        for cue in cues:
            text = str(cue.get("text", "")).strip()
            if not text:
                continue
            start = float(cue.get("start", 0))
            end = float(cue.get("end", 0))

            # The spans of this cue that the model won, as contiguous runs.
            runs: List[Tuple[float, float]] = []
            for index, owner in enumerate(owners):
                if owner != name:
                    continue
                span_start = boundaries[index]
                span_end = boundaries[index + 1]
                if span_start < start or span_end > end:
                    continue
                if runs and runs[-1][1] == span_start:
                    runs[-1] = (runs[-1][0], span_end)
                else:
                    runs.append((span_start, span_end))

            for run_start, run_end in runs:
                merged.append(
                    {
                        "start": run_start,
                        "end": run_end,
                        "text": text,
                        "model": name,
                    }
                )

    merged.sort(key=lambda c: (float(c["start"]), float(c["end"])))

    # Two models that said the same thing over the same audio produce the
    # same line twice, once per model. The winner owns the span, but both
    # copies still carry the text, so adjacent cues with the same text are
    # collapsed into one.
    collapsed: List[Dict[str, object]] = []
    for cue in merged:
        if collapsed:
            previous = collapsed[-1]
            if str(previous["text"]) == str(cue["text"]):
                previous["end"] = max(
                    float(previous["end"]), float(cue["end"])
                )
                continue
        collapsed.append(dict(cue))

    # A cue that lost all but a sliver of its span carries text for a
    # moment too short to read. Such a cue is folded into its neighbour
    # rather than shown: a 40ms cue flashes on screen and says nothing.
    minimum = _MIN_MERGED_CUE_SECONDS
    readable: List[Dict[str, object]] = []
    for cue in collapsed:
        duration = float(cue["end"]) - float(cue["start"])
        if duration < minimum and readable:
            previous = readable[-1]
            previous["end"] = max(float(previous["end"]), float(cue["end"]))
            continue
        readable.append(cue)

    write(
        f"Merged {len(transcripts)} transcript(s) into {len(readable)} cue(s)"
    )
    return readable
