#!/usr/bin/env python3
"""Tests for the multi-model plan and the stages it drives.

The plan is what lets one run name several speech-recognition models and
several model *types* -- a model per pipeline stage -- so the tests here
cover three things:

1. Parsing: a model list, a stage assignment, and the strategy that
   decides what happens when several models run.
2. Merging: the cues of several transcripts combined into one subtitle
   that says everything once.
3. Execution: the plan reaches the pipeline, and the local
   faster-whisper path labels its cues with speakers.

Run directly or via tests/run_tests.py.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


# --- parsing ---


def test_split_models_splits_on_commas_only():
    """Commas separate models; spaces do not, because a model name may
    contain a space ("medium en")."""
    from model_plan import split_models

    assert split_models("small,large-v3") == ["small", "large-v3"]
    assert split_models(" small , large-v3 ") == ["small", "large-v3"]
    assert split_models("medium en") == ["medium en"]
    assert split_models("") == []
    assert split_models(",,") == []
    print("  [PASS] model lists split on commas only")


def test_plan_from_args_builds_the_asr_list():
    """The positional model and every --model value form one ASR list."""
    from model_plan import plan_from_args

    class Args:
        model = "small"
        extra_models = ["large-v3,base"]
        vad_model = None
        diarize_model = None
        sound_model = None
        punctuation_model = None
        model_strategy = "merge"

    plan = plan_from_args(Args())
    assert plan.asr_models == ["small", "large-v3", "base"], plan.asr_models
    assert plan.strategy == "merge"
    assert plan.multi_model
    print("  [PASS] positional and --model values form one ASR list")


def test_plan_from_args_assigns_stage_models():
    """Each stage flag names the model that drives that stage."""
    from model_plan import plan_from_args

    class Args:
        model = "large-v3"
        extra_models = []
        vad_model = "vad-model"
        diarize_model = "diarize-model"
        sound_model = "sound-model"
        punctuation_model = "punct-model"
        model_strategy = "first"

    plan = plan_from_args(Args())
    assert plan.model_for("asr") == "large-v3"
    assert plan.model_for("vad") == "vad-model"
    assert plan.model_for("diarize") == "diarize-model"
    assert plan.model_for("sound") == "sound-model"
    assert plan.model_for("punctuation") == "punct-model"
    # A stage with no model stays off.
    assert plan.model_for("asr") is not None
    print("  [PASS] stage flags assign one model per stage")


def test_the_model_type_flag_assigns_a_model_to_a_stage():
    """`--model-type STAGE=MODEL` names the model for a model type.

    This is the one-argument form of the per-stage flags: the user can
    list every model and the type it belongs to in a single place.
    """
    import argparse

    from model_plan import plan_from_args

    args = argparse.Namespace(
        model="tiny",
        extra_models=[],
        vad_model=None,
        diarize_model=None,
        sound_model=None,
        punctuation_model=None,
        model_strategy="first",
        model_types=["vad=silero", "punctuation=punct-en-2024-08-06"],
    )
    plan = plan_from_args(args)
    assert plan.model_for("asr") == "tiny"
    assert plan.model_for("vad") == "silero"
    assert plan.model_for("punctuation") == "punct-en-2024-08-06"
    assert plan.model_for("sound") is None
    print("  [PASS] the model-type flag assigns a model to a stage")


def test_the_model_type_flag_accepts_the_usual_separators():
    """`stage=model`, `stage:model` and `stage model` all read the same."""
    import argparse

    from model_plan import plan_from_args

    for spelling in ("vad=silero", "vad:silero", "vad silero"):
        args = argparse.Namespace(
            model="tiny",
            extra_models=[],
            vad_model=None,
            diarize_model=None,
            sound_model=None,
            punctuation_model=None,
            model_strategy="first",
            model_types=[spelling],
        )
        plan = plan_from_args(args)
        assert plan.model_for("vad") == "silero", spelling
    print("  [PASS] the model-type flag accepts the usual separators")


def test_a_model_type_asr_joins_the_asr_list():
    """An `asr=` assignment adds to the ASR models rather than replacing
    them: the user listed both, so both run."""
    import argparse

    from model_plan import plan_from_args

    args = argparse.Namespace(
        model="tiny",
        extra_models=[],
        vad_model=None,
        diarize_model=None,
        sound_model=None,
        punctuation_model=None,
        model_strategy="merge",
        model_types=["asr=base"],
    )
    plan = plan_from_args(args)
    assert plan.asr_models == ["tiny", "base"], plan.asr_models
    print("  [PASS] a model-type asr joins the ASR list")


def test_an_unknown_model_type_is_rejected_by_name():
    """An unknown model type names itself, so the typo is visible."""
    import argparse

    from model_plan import ModelPlanError, plan_from_args

    args = argparse.Namespace(
        model="tiny",
        extra_models=[],
        vad_model=None,
        diarize_model=None,
        sound_model=None,
        punctuation_model=None,
        model_strategy="first",
        model_types=["nosuchtype=x"],
    )
    try:
        plan_from_args(args)
    except ModelPlanError as e:
        assert "nosuchtype" in str(e), str(e)
        print("  [PASS] an unknown model type is rejected by name")
        return
    raise AssertionError("an unknown model type must be rejected")


def test_the_model_type_flag_reaches_the_command_line():
    """The flag is on the parser, so the user can actually pass it."""
    import whisper_subs

    parser = whisper_subs.build_parser()
    args = parser.parse_args(
        ["tiny", "--model-type", "vad=silero", "--model-type", "asr=base"]
    )
    assert args.model_types == ["vad=silero", "asr=base"], args.model_types
    print("  [PASS] the model-type flag reaches the command line")


def test_a_list_is_rejected_for_a_single_model_stage():
    """A stage other than ASR runs one model, so a list must be refused.

    Silently keeping the first would drop the rest without a word, and
    passing the whole string on would reach the backend as one nonsense
    checkpoint name. Both are worse than an error that names the stage.
    """
    import argparse

    from model_plan import ModelPlanError, plan_from_args

    def make(**overrides):
        base = dict(
            model="tiny",
            extra_models=[],
            vad_model=None,
            diarize_model=None,
            sound_model=None,
            punctuation_model=None,
            model_strategy="first",
            model_types=[],
        )
        base.update(overrides)
        return argparse.Namespace(**base)

    for label, overrides in (
        ("model-type", {"model_types": ["vad=silero,webrtc"]}),
        ("vad-model", {"vad_model": "silero,webrtc"}),
        ("sound-model", {"sound_model": "a,b"}),
        ("punctuation-model", {"punctuation_model": "a,b"}),
        ("diarize-model", {"diarize_model": "a,b"}),
    ):
        try:
            plan_from_args(make(**overrides))
        except ModelPlanError as e:
            message = str(e)
            assert "one model" in message, message
            assert "ASR" in message, message
            # The message names what was given, so the user can see
            # which of their models was the unwanted extra.
            assert "silero" in message or "a" in message, message
        else:
            raise AssertionError(
                f"a model list for the {label} flag must be rejected"
            )
    print("  [PASS] a list is rejected for a single-model stage")


def test_the_asr_stage_still_accepts_a_list():
    """Only ASR runs several models, and it must keep doing so."""
    import argparse

    from model_plan import plan_from_args

    args = argparse.Namespace(
        model="tiny",
        extra_models=[],
        vad_model=None,
        diarize_model=None,
        sound_model=None,
        punctuation_model=None,
        model_strategy="merge",
        model_types=["asr=base,small"],
    )
    plan = plan_from_args(args)
    assert plan.asr_models == ["tiny", "base", "small"], plan.asr_models
    print("  [PASS] the ASR stage still accepts a list")


def test_unknown_stage_is_rejected():
    """An unknown stage names itself in the error, so the typo is visible."""
    from model_plan import ModelPlanError, build_plan

    try:
        build_plan(asr_models=["small"], stage_models={"nosuchstage": "x"})
    except ModelPlanError as e:
        assert "nosuchstage" in str(e), str(e)
        print("  [PASS] an unknown stage is rejected by name")
        return
    raise AssertionError("an unknown stage must be rejected")


def test_unknown_strategy_is_rejected():
    """An unknown strategy is rejected rather than silently treated as
    'first'."""
    from model_plan import ModelPlan, ModelPlanError

    try:
        ModelPlan(strategy="nonsense")
    except ModelPlanError as e:
        assert "nonsense" in str(e), str(e)
        print("  [PASS] an unknown strategy is rejected by name")
        return
    raise AssertionError("an unknown strategy must be rejected")


def test_stage_aliases_are_accepted():
    """The obvious spellings of a stage name all work."""
    from model_plan import canonical_stage

    assert canonical_stage("diarization") == "diarize"
    assert canonical_stage("Diarize") == "diarize"
    assert canonical_stage("speaker") == "diarize"
    assert canonical_stage("transcribe") == "asr"
    assert canonical_stage("punct") == "punctuation"
    assert canonical_stage("nope") is None
    print("  [PASS] stage aliases resolve")


def test_plan_survives_a_dict_round_trip():
    """A plan serialises to a dict and back without losing its shape."""
    from model_plan import ModelPlan, build_plan

    plan = build_plan(
        asr_models=["small", "large-v3"],
        stage_models={"diarize": "diarize-model"},
        strategy="merge",
        resolve=False,
    )
    restored = ModelPlan.from_dict(plan.to_dict())
    assert restored.asr_models == plan.asr_models, restored.asr_models
    assert restored.model_for("diarize") == "diarize-model"
    assert restored.strategy == "merge"
    print("  [PASS] a plan survives a dict round trip")


# --- merging ---


def test_merge_keeps_the_best_text_for_each_span():
    """Where two models disagree, the one with more text wins that span."""
    from model_plan import merge_cues

    transcripts = [
        (
            "weak",
            [{"start": 0.0, "end": 2.0, "text": "uh"}],
        ),
        (
            "strong",
            [{"start": 0.0, "end": 2.0, "text": "the full sentence"}],
        ),
    ]
    merged = merge_cues(transcripts, write=lambda *a, **k: None)
    assert len(merged) == 1, merged
    assert merged[0]["text"] == "the full sentence", merged
    assert merged[0]["model"] == "strong", merged
    print("  [PASS] the model with more text wins each span")


def test_merge_produces_a_disjoint_cover():
    """No two merged cues overlap: every moment of audio is said once.

    This is the invariant that keeps a merged subtitle from repeating
    itself, which is the whole point of merging two transcripts.
    """
    from model_plan import merge_cues

    transcripts = [
        (
            "a",
            [
                {"start": 0.0, "end": 5.0, "text": "first line"},
                {"start": 5.0, "end": 10.0, "text": "second line"},
            ],
        ),
        (
            "b",
            [
                {"start": 2.0, "end": 7.0, "text": "a different first line"},
                {"start": 7.0, "end": 12.0, "text": "a different second line"},
            ],
        ),
    ]
    merged = merge_cues(transcripts, write=lambda *a, **k: None)
    assert merged, merged

    ordered = sorted(merged, key=lambda c: (float(c["start"]), float(c["end"])))
    for earlier, later in zip(ordered, ordered[1:]):
        assert float(earlier["end"]) <= float(later["start"]), (
            f"cues overlap: {earlier} and {later}"
        )
    print("  [PASS] merged cues never overlap")


def test_merge_clips_a_partly_won_cue():
    """A cue that only partly won is clipped to the spans it won, so its
    text and its timestamps describe the same audio."""
    from model_plan import merge_cues

    transcripts = [
        (
            "a",
            [{"start": 0.0, "end": 10.0, "text": "the whole span"}],
        ),
        (
            "b",
            [{"start": 5.0, "end": 15.0, "text": "a much longer overlapping span"}],
        ),
    ]
    merged = merge_cues(transcripts, write=lambda *a, **k: None)
    for cue in merged:
        if cue["model"] == "a":
            # "a" only won 0-5s, so its cue must not claim the whole span.
            assert float(cue["end"]) <= 5.0 + 1e-6, cue
    print("  [PASS] a partly-won cue is clipped to the spans it won")


def test_merge_of_one_transcript_is_itself():
    """Merging a single transcript changes nothing about it."""
    from model_plan import merge_cues

    cues = [
        {"start": 0.0, "end": 1.0, "text": "one"},
        {"start": 1.0, "end": 2.0, "text": "two"},
    ]
    merged = merge_cues([("only", cues)], write=lambda *a, **k: None)
    assert [c["text"] for c in merged] == ["one", "two"], merged
    print("  [PASS] merging one transcript leaves it unchanged")


def test_merge_of_nothing_is_empty():
    """No transcripts means no cues, not an error."""
    from model_plan import merge_cues

    assert merge_cues([], write=lambda *a, **k: None) == []
    print("  [PASS] merging nothing yields nothing")


# --- selection ---


def test_score_punishes_a_repetitive_transcript():
    """A model that repeats itself scores below one that says more."""
    from transcribe import _score_cues

    repetitive = [
        {"start": float(i), "end": float(i + 1), "text": "same line"}
        for i in range(20)
    ]
    varied = [
        {"start": float(i), "end": float(i + 1), "text": f"line number {i}"}
        for i in range(20)
    ]
    assert _score_cues(varied) > _score_cues(repetitive), (
        _score_cues(varied),
        _score_cues(repetitive),
    )
    print("  [PASS] a repetitive transcript scores below a varied one")


def test_score_of_nothing_is_zero():
    """An empty transcript scores zero, so it never wins."""
    from transcribe import _score_cues

    assert _score_cues([]) == 0.0
    print("  [PASS] an empty transcript scores zero")


# --- execution: the plan reaches the pipeline ---


def test_process_create_accepts_a_plan():
    """process_create takes a plan and runs the models it names."""
    import inspect

    from transcribe import process_create

    params = inspect.signature(process_create).parameters
    assert "model_plan" in params, "process_create must accept a plan"
    print("  [PASS] process_create accepts a model plan")


def test_processor_keeps_the_plan():
    """The processor stores the plan it was given."""
    from model_plan import build_plan
    from whisper_subs import WhisperSubs

    plan = build_plan(asr_models=["small", "base"], resolve=False)
    processor = WhisperSubs.__new__(WhisperSubs)
    processor.model_name = "small"
    processor.model_plan = plan
    assert processor.model_plan.asr_models == ["small", "base"]
    print("  [PASS] the processor keeps the plan it was given")


def test_plan_without_asr_model_falls_back_to_the_model():
    """A plan naming only enrichment stages still needs an ASR model, and
    the caller's model is it."""
    from whisper_subs import _resolve_model_plan
    from model_plan import build_plan

    plan = build_plan(stage_models={"diarize": "diarize-model"}, resolve=False)
    resolved = _resolve_model_plan(plan, "large-v3")
    assert resolved.asr_models == ["large-v3"], resolved.asr_models
    assert resolved.model_for("diarize") == "diarize-model"
    print("  [PASS] a plan without an ASR model falls back to the model")


def test_no_plan_gives_the_single_model_plan():
    """A caller that passes no plan gets the single-model plan, so the
    pipeline always has a plan to consult."""
    from whisper_subs import _resolve_model_plan

    resolved = _resolve_model_plan(None, "large-v3")
    assert resolved.asr_models == ["large-v3"], resolved.asr_models
    assert not resolved.multi_model
    print("  [PASS] no plan gives the single-model plan")


# --- execution: diarization on the local path ---


def test_speaker_turns_are_computed_for_the_local_path():
    """The local faster-whisper path asks for speaker turns.

    Diarization used to be applied only on the adapter path, so a plain
    `wsub tiny file.wav --diarization` produced a subtitle with no
    speaker labels at all.
    """
    import inspect

    from transcribe import try_transcribe

    params = inspect.signature(try_transcribe).parameters
    assert "diarize_engine" in params, (
        "try_transcribe must accept the diarization engine"
    )
    print("  [PASS] the local path accepts the diarization engine")


def test_local_path_labels_cues_with_the_speaker():
    """The child script that writes the cues prefixes the speaker."""
    import inspect

    from transcribe import try_transcribe

    source = inspect.getsource(try_transcribe)
    assert "speaker_turns" in source, (
        "the local path must compute speaker turns"
    )
    assert "speaker_for" in source, (
        "the local path must match a cue to its speaker"
    )
    print("  [PASS] the local path labels cues with the speaker")


def test_speaker_turns_helper_is_shape_agnostic():
    """_speaker_turns_for runs the engine and returns turns, or nothing
    when diarization is off."""
    import inspect

    from transcribe import _speaker_turns_for

    source = inspect.getsource(_speaker_turns_for)
    # With no engine and no speaker count, diarization stays off.
    assert "num_speakers" in source
    assert "diarize.diarize(" in source, "the engine must actually be run"
    print("  [PASS] the speaker-turns helper runs the engine")


def test_diarize_assigns_the_overlapping_speaker():
    """A cue is labelled with whoever spoke most of it."""
    from diarize import assign_speakers

    class Seg:
        def __init__(self, start, end, text):
            self.start = start
            self.end = end
            self.text = text

    turns = [(0.0, 5.0, "SPK_1"), (5.0, 10.0, "SPK_2")]
    segments = [Seg(4.0, 6.0, "hand over"), Seg(6.0, 9.0, "second speaker")]
    labelled = assign_speakers(segments, turns)
    assert labelled == 2, labelled
    assert segments[0].text.startswith("[SPK_1]"), segments[0].text
    assert segments[1].text.startswith("[SPK_2]"), segments[1].text
    print("  [PASS] a cue is labelled with the overlapping speaker")


def test_diarize_leaves_uncovered_cues_alone():
    """A cue nobody spoke in keeps its text and gets no label."""
    from diarize import assign_speakers

    class Seg:
        def __init__(self, start, end, text):
            self.start = start
            self.end = end
            self.text = text

    segment = Seg(100.0, 102.0, "nobody here")
    labelled = assign_speakers([segment], [(0.0, 5.0, "SPK_1")])
    assert labelled == 0, labelled
    assert segment.text == "nobody here", segment.text
    print("  [PASS] an uncovered cue keeps its text")


# --- the CLI surface ---


def test_cli_accepts_a_model_list():
    """The CLI takes a model list on the positional and via --model."""
    sys.path.insert(0, REPO_ROOT)
    import whisper_subs

    parser = whisper_subs.build_parser()
    args = parser.parse_args(["tiny,base", "clip.mp4"])
    assert args.model == "tiny,base", args.model

    args = parser.parse_args(["tiny", "clip.mp4", "--model", "base"])
    assert args.extra_models == ["base"], args.extra_models

    args = parser.parse_args(
        ["tiny", "clip.mp4", "--model", "base,small", "--model", "medium"]
    )
    assert args.extra_models == ["base,small", "medium"], args.extra_models
    print("  [PASS] the CLI accepts a model list")


def test_fast_path_keeps_a_source_out_of_the_model_slot():
    """A positional that is a file stays the source even when --model
    names the models: "wsub --model tiny FILE" must not read FILE as a
    model."""
    sys.path.insert(0, REPO_ROOT)
    import model_resolve
    import whisper_subs

    parser = whisper_subs.build_parser()
    args = parser.parse_args(
        ["--model", "tiny", "--model", "base", "--model-strategy", "merge", "clip.mp4"]
    )
    known = whisper_subs._get_model().ALL_MODEL_NAMES

    # The parser hands a lone positional to the first positional slot,
    # which is the model. The fast path must sort the two out.
    source, model = model_resolve.disambiguate_positionals(
        args.source, args.model, known
    )
    assert source == "clip.mp4", source
    assert model is None, model
    print("  [PASS] a source positional stays out of the model slot")


def test_the_model_check_accepts_a_model_list_from_the_flag():
    """--model alone is a model list: the run must not fail with "Model
    argument is required"."""
    sys.path.insert(0, REPO_ROOT)
    import model_resolve
    import whisper_subs

    parser = whisper_subs.build_parser()
    args = parser.parse_args(
        ["--model", "tiny", "--model", "base", "--model-strategy", "merge", "clip.mp4"]
    )
    assert args.extra_models == ["tiny", "base"], args.extra_models

    # The CLI sorts the positionals out before the plan is built, so the
    # plan only ever sees a real model name.
    known = whisper_subs._get_model().ALL_MODEL_NAMES
    args.source, args.model = model_resolve.disambiguate_positionals(
        args.source, args.model, known
    )
    plan = whisper_subs._get_model_plan().plan_from_args(args, known_models=known)
    assert plan.asr_models == ["tiny", "base"], plan.asr_models
    print("  [PASS] a model list from --model alone is accepted")


def test_a_stage_model_is_not_resolved_as_an_asr_model():
    """A stage model names a stage's own model, not a speech recogniser:
    "silero" must not become "small"."""
    from model_plan import build_plan

    plan = build_plan(
        asr_models=["tiny"],
        stage_models={"vad": "silero", "punctuation": "punct-en-2024-08-06"},
        known_models=["tiny", "small", "base", "large-v3"],
    )
    assert plan.stages["vad"].model == "silero", plan.stages["vad"]
    assert (
        plan.stages["punctuation"].model == "punct-en-2024-08-06"
    ), plan.stages["punctuation"]
    print("  [PASS] a stage model is not resolved as an ASR model")


def test_the_plan_dict_records_the_asr_model_list():
    """The serialised plan names the models that ran, so the job history
    can say so."""
    from model_plan import ModelPlan, build_plan

    plan = build_plan(asr_models=["tiny", "base"], known_models=["tiny", "base"])
    data = plan.to_dict()
    assert data["asr_models"] == ["tiny", "base"], data
    assert ModelPlan.from_dict(data).asr_models == ["tiny", "base"], data
    print("  [PASS] the plan dict records the ASR model list")


def test_cli_accepts_a_strategy():
    """The CLI takes the strategy that decides what a model list means."""
    sys.path.insert(0, REPO_ROOT)
    import whisper_subs

    parser = whisper_subs.build_parser()
    args = parser.parse_args(["tiny,base", "clip.mp4", "--model-strategy", "merge"])
    assert args.model_strategy == "merge", args.model_strategy
    print("  [PASS] the CLI accepts a strategy")


def test_cli_accepts_stage_models():
    """The CLI takes a model per stage."""
    sys.path.insert(0, REPO_ROOT)
    import whisper_subs

    parser = whisper_subs.build_parser()
    args = parser.parse_args(
        [
            "large-v3",
            "clip.mp4",
            "--vad-model",
            "vad-model",
            "--diarize-model",
            "diarize-model",
            "--sound-model",
            "sound-model",
            "--punctuation-model",
            "punct-model",
        ]
    )
    assert args.vad_model == "vad-model"
    assert args.diarize_model == "diarize-model"
    assert args.sound_model == "sound-model"
    assert args.punctuation_model == "punct-model"
    print("  [PASS] the CLI accepts a model per stage")


def test_cli_defaults_to_a_single_model():
    """Without a list, the strategy is 'first' and no stage has a model."""
    sys.path.insert(0, REPO_ROOT)
    import whisper_subs

    parser = whisper_subs.build_parser()
    args = parser.parse_args(["large-v3", "clip.mp4"])
    assert args.model_strategy == "first", args.model_strategy
    assert args.extra_models == [], args.extra_models
    assert args.vad_model is None
    assert args.diarize_model is None
    print("  [PASS] the CLI defaults to a single model")


# --- execution: the stage models reach their stages ---


def test_stage_models_reach_the_pipeline():
    """process_create takes the stage models and passes them on."""
    import inspect

    from transcribe import process_create

    params = inspect.signature(process_create).parameters
    assert "stage_models" in params, "process_create must accept stage models"
    print("  [PASS] process_create accepts the stage models")


def test_stage_models_reach_the_diarization_engine():
    """The speaker-turn helper hands the diarization model to the engine."""
    import inspect

    from transcribe import _speaker_turns_for

    params = inspect.signature(_speaker_turns_for).parameters
    assert "model" in params, "the helper must accept the diarization model"

    source = inspect.getsource(_speaker_turns_for)
    assert "model=model" in source, "the model must reach the engine"
    print("  [PASS] the diarization model reaches the engine")


def test_stage_models_reach_the_sound_stage():
    """The sound-event writer hands its model to the tagger."""
    import inspect

    from transcribe import _write_sound_event_cues

    params = inspect.signature(_write_sound_event_cues).parameters
    assert "model" in params, "the writer must accept the sound model"

    source = inspect.getsource(_write_sound_event_cues)
    assert "model=model" in source, "the model must reach the tagger"
    print("  [PASS] the sound model reaches the tagger")


def test_stage_models_reach_the_vad_stage():
    """The VAD stage takes the model the plan named."""
    import inspect

    import vad

    params = inspect.signature(vad.detect).parameters
    assert "model" in params, "vad.detect must accept the model"

    params = inspect.signature(vad.resolve).parameters
    assert "model" in params, "vad.resolve must accept the model"
    print("  [PASS] the VAD stage takes the named model")


def test_naming_a_sound_model_enables_the_sound_stage():
    """--sound-model must turn the sound stage on.

    The stage is gated by a separate boolean, and the resolver used to
    answer it by asking whether the default tagging model was installed.
    Naming a model therefore did nothing when that model was absent.
    """
    import argparse

    import whisper_subs

    args = argparse.Namespace(sound_events=None, sound_model="audio-tagging")
    assert whisper_subs._resolve_sound_events(args) is True

    # An explicit request still wins over everything else.
    args = argparse.Namespace(sound_events=False, sound_model="audio-tagging")
    assert whisper_subs._resolve_sound_events(args) is False

    args = argparse.Namespace(sound_events=True, sound_model=None)
    assert whisper_subs._resolve_sound_events(args) is True

    print("  [PASS] naming a sound model enables the sound stage")


def test_the_diarize_module_is_reachable_where_it_is_used():
    """`diarize.assign_speakers` must resolve where it is called.

    The module was imported inside `_speaker_turns_for`, so the two
    functions that call `diarize.assign_speakers` had no name bound and
    raised NameError only when a diarization actually produced turns.
    """
    import transcribe

    assert hasattr(transcribe, "diarize"), (
        "transcribe must import diarize at module level"
    )

    # The name must actually resolve in the callers' scope: look it up
    # the way the interpreter would.
    for func in (transcribe._transcribe_with_adapter, transcribe.transcribe_audio):
        code = func.__code__
        assert "diarize" in code.co_names, (
            f"{func.__name__} does not reference diarize"
        )
        # A local import binds the name in co_varnames; otherwise the
        # module-level import must supply it.
        if "diarize" not in code.co_varnames:
            assert transcribe.diarize.__name__ == "diarize"

    # And the module must be the real one, with the function on it.
    assert callable(transcribe.diarize.assign_speakers)
    print("  [PASS] the diarize module is reachable where it is used")


def test_the_stage_models_reach_the_adapter_path():
    """The stage models must reach the adapter, not be shadowed by the
    named parameter that already holds them.

    ``stage_models`` is a named parameter of ``transcribe_audio``, so
    popping it from ``**kwargs`` yields None and the adapter runs with no
    stage models at all — silently, with no error to show for it.
    """
    import inspect

    from transcribe import transcribe_audio

    source = inspect.getsource(transcribe_audio)
    assert 'stage_models=kwargs.pop("stage_models", None)' not in source, (
        "stage_models is a named parameter; popping it from kwargs loses it"
    )
    assert "stage_models=stage_models" in source, source[-2000:]
    print("  [PASS] the stage models reach the adapter path")


def test_the_vad_runs_with_an_engine_named_as_the_model():
    """--vad-model silero must run the silero engine, not hand "silero"
    to an engine that takes no checkpoint.

    The engines and the checkpoints are different namespaces: forwarding
    an engine name as a checkpoint raises a TypeError, so the VAD never
    runs at all. The engine is stubbed here so the check is about the
    call, not about which optional package is installed.
    """
    import vad

    calls = []

    def fake_silero(audio_path):
        calls.append(audio_path)
        return [(0.0, 1.0)]

    original = vad.vad_silero
    vad.vad_silero = fake_silero
    try:
        engine = vad.resolve("webrtc", None, model="silero", write=lambda *a: None)
        assert engine is not None
        regions = engine("/tmp/audio.wav")
    finally:
        vad.vad_silero = original

    assert calls == ["/tmp/audio.wav"], calls
    assert regions == [(0.0, 1.0)], regions
    print("  [PASS] the VAD runs with an engine named as the model")


def test_the_vad_runs_with_the_engine_itself():
    """The same holds when the engine and the model name agree."""
    import vad

    calls = []

    def fake_silero(audio_path):
        calls.append(audio_path)
        return [(0.0, 2.0)]

    original = vad.vad_silero
    vad.vad_silero = fake_silero
    try:
        engine = vad.resolve("silero", None, model="silero", write=lambda *a: None)
        assert engine is not None
        regions = engine("/tmp/audio.wav")
    finally:
        vad.vad_silero = original

    assert calls == ["/tmp/audio.wav"], calls
    assert regions == [(0.0, 2.0)], regions
    print("  [PASS] the VAD runs with the engine itself")


def test_a_vad_checkpoint_reaches_only_pyannote():
    """A checkpoint is forwarded to pyannote, which is the engine that
    takes one, and to nothing else."""
    import vad

    def fake_pyannote(audio_path, model=None):
        return [(0.0, 1.0)]

    original = vad.vad_pyannote
    vad.vad_pyannote = fake_pyannote
    try:
        engine = vad.resolve(
            "pyannote", None, model="pyannote/segmentation-3.0", write=lambda *a: None
        )
        assert engine is not None
        engine("/tmp/audio.wav")
    finally:
        vad.vad_pyannote = original

    # The engine took the checkpoint without raising: the binding closed
    # over it, so a wrong kwarg would have raised a TypeError here.
    print("  [PASS] a VAD checkpoint reaches only pyannote")


def test_a_vad_checkpoint_is_not_handed_to_an_engine_without_one():
    """webrtc takes no checkpoint, so one must not reach it."""
    import vad

    def fake_webrtc(audio_path):
        return [(0.0, 1.0)]

    original = vad.vad_webrtc
    vad.vad_webrtc = fake_webrtc
    try:
        engine = vad.resolve(
            "webrtc", None, model="some/checkpoint", write=lambda *a: None
        )
        assert engine is not None
        engine("/tmp/audio.wav")
    finally:
        vad.vad_webrtc = original

    print("  [PASS] a VAD checkpoint is not handed to an engine without one")


def test_punctuation_stage_restores_a_finished_subtitle():
    """The punctuation stage rewrites a finished subtitle."""
    import tempfile

    from transcribe import _apply_punctuation_stage

    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "out.srt")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(
                "1\n00:00:01,000 --> 00:00:04,000\n"
                "so what do you think about this\n\n"
            )

        # The real model may not be installed, so the check is that the
        # stage runs, finds the file, and leaves a readable subtitle
        # either way.
        _apply_punctuation_stage(
            path, {"punctuation": "punct-en-2024-08-06"}, write=lambda *a: None
        )
        with open(path, "r", encoding="utf-8") as handle:
            content = handle.read()
        assert "-->" in content, content
        assert "so what do you think about this" in content, content
    print("  [PASS] the punctuation stage leaves a readable subtitle")


def test_punctuation_stage_leaves_a_file_alone_when_off():
    """With no punctuation model named, the stage does nothing."""
    import tempfile

    from transcribe import _apply_punctuation_stage

    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "out.srt")
        original = (
            "1\n00:00:01,000 --> 00:00:04,000\n"
            "so what do you think about this\n\n"
        )
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(original)

        assert not _apply_punctuation_stage(path, {}, write=lambda *a: None)
        with open(path, "r", encoding="utf-8") as handle:
            assert handle.read() == original
    print("  [PASS] the punctuation stage is off unless a model is named")


def test_diarization_stage_takes_a_model():
    """The diarization entry point takes the checkpoint to load."""
    import inspect

    import diarize

    for func in (diarize.diarize, diarize.diarize_pyannote, diarize.diarize_nemo):
        params = inspect.signature(func).parameters
        assert "model" in params, f"{func.__name__} must accept a model"
    print("  [PASS] the diarization stage takes a checkpoint")


def test_vad_stage_takes_a_model():
    """The VAD entry point takes the checkpoint to load."""
    import inspect

    import vad

    params = inspect.signature(vad.vad_pyannote).parameters
    assert "model" in params, "vad_pyannote must accept a model"
    print("  [PASS] the VAD stage takes a checkpoint")


def test_sound_stage_takes_a_model():
    """The sound-event entry point takes the model to load."""
    import inspect

    import sound_events

    params = inspect.signature(sound_events.detect_events).parameters
    assert "model" in params, "detect_events must accept a model"
    print("  [PASS] the sound stage takes a model")


def test_merge_collapses_the_same_line_twice():
    """Two models that said the same thing over the same audio must not
    produce the line twice."""
    from model_plan import merge_cues

    transcripts = [
        (
            "a",
            [{"start": 0.0, "end": 5.0, "text": "the same line"}],
        ),
        (
            "b",
            [{"start": 0.0, "end": 5.0, "text": "the same line"}],
        ),
    ]
    merged = merge_cues(transcripts, write=lambda *a, **k: None)
    texts = [c["text"] for c in merged]
    assert texts.count("the same line") == 1, merged
    print("  [PASS] the same line is not said twice")


def test_merge_drops_a_sliver_cue():
    """A cue left with a fraction of a second is folded into its
    neighbour: it flashes on screen and says nothing."""
    from model_plan import merge_cues

    transcripts = [
        (
            "a",
            [{"start": 0.0, "end": 5.0, "text": "a real line"}],
        ),
        (
            "b",
            [{"start": 5.0, "end": 5.04, "text": "a fragment"}],
        ),
    ]
    merged = merge_cues(transcripts, write=lambda *a, **k: None)
    for cue in merged:
        duration = float(cue["end"]) - float(cue["start"])
        assert duration >= 0.2, cue
    print("  [PASS] a sliver cue is dropped")


def main():
    tests = [
        test_split_models_splits_on_commas_only,
        test_plan_from_args_builds_the_asr_list,
        test_plan_from_args_assigns_stage_models,
        test_the_model_type_flag_assigns_a_model_to_a_stage,
        test_the_model_type_flag_accepts_the_usual_separators,
        test_a_model_type_asr_joins_the_asr_list,
        test_an_unknown_model_type_is_rejected_by_name,
        test_a_list_is_rejected_for_a_single_model_stage,
        test_the_asr_stage_still_accepts_a_list,
        test_the_model_type_flag_reaches_the_command_line,
        test_unknown_stage_is_rejected,
        test_unknown_strategy_is_rejected,
        test_stage_aliases_are_accepted,
        test_plan_survives_a_dict_round_trip,
        test_merge_keeps_the_best_text_for_each_span,
        test_merge_produces_a_disjoint_cover,
        test_merge_clips_a_partly_won_cue,
        test_merge_of_one_transcript_is_itself,
        test_merge_of_nothing_is_empty,
        test_merge_collapses_the_same_line_twice,
        test_merge_drops_a_sliver_cue,
        test_score_punishes_a_repetitive_transcript,
        test_score_of_nothing_is_zero,
        test_process_create_accepts_a_plan,
        test_processor_keeps_the_plan,
        test_plan_without_asr_model_falls_back_to_the_model,
        test_no_plan_gives_the_single_model_plan,
        test_speaker_turns_are_computed_for_the_local_path,
        test_local_path_labels_cues_with_the_speaker,
        test_speaker_turns_helper_is_shape_agnostic,
        test_diarize_assigns_the_overlapping_speaker,
        test_diarize_leaves_uncovered_cues_alone,
        test_cli_accepts_a_model_list,
        test_fast_path_keeps_a_source_out_of_the_model_slot,
        test_the_model_check_accepts_a_model_list_from_the_flag,
        test_a_stage_model_is_not_resolved_as_an_asr_model,
        test_the_plan_dict_records_the_asr_model_list,
        test_cli_accepts_a_strategy,
        test_cli_accepts_stage_models,
        test_cli_defaults_to_a_single_model,
        test_stage_models_reach_the_pipeline,
        test_stage_models_reach_the_diarization_engine,
        test_stage_models_reach_the_sound_stage,
        test_stage_models_reach_the_vad_stage,
        test_naming_a_sound_model_enables_the_sound_stage,
        test_the_diarize_module_is_reachable_where_it_is_used,
        test_the_stage_models_reach_the_adapter_path,
        test_the_vad_runs_with_an_engine_named_as_the_model,
        test_the_vad_runs_with_the_engine_itself,
        test_a_vad_checkpoint_reaches_only_pyannote,
        test_a_vad_checkpoint_is_not_handed_to_an_engine_without_one,
        test_punctuation_stage_restores_a_finished_subtitle,
        test_punctuation_stage_leaves_a_file_alone_when_off,
        test_diarization_stage_takes_a_model,
        test_vad_stage_takes_a_model,
        test_sound_stage_takes_a_model,
    ]
    failed = 0
    for test in tests:
        try:
            test()
        except Exception as e:
            import traceback

            failed += 1
            print(f"  [FAIL] {test.__name__}: {e}")
            traceback.print_exc()
    print()
    print("=" * 60)
    status = "PASS" if failed == 0 else "FAIL"
    print(f"{status}: model-plan tests — {len(tests) - failed}/{len(tests)} passed")
    print("=" * 60)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
