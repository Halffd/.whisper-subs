from __future__ import annotations

"""
WhisperSubs Transcribe Module

Core transcription functionality using faster-whisper and adapter-based services.
Routes prefixed models (e.g., 'groq:whisper-large-v3') through TranscriptionContext
which dispatches to the appropriate adapter. Bare model names use the subprocess-based
local faster-whisper pipeline for backward compatibility.
"""
import inspect
import model as _model_module
from model import Segment, TranscriptionContext, get_context
from adapters.faster_whisper_adapter import _resolve_fw_model
import app_meta
import diarize
import logging
import psutil
import time
import sys
import subprocess
import os
import json
import threading
import fcntl
import signal
import re
import datetime
import shutil
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Callable
from whisper_model_chooser import WhisperModelChooser
from helper_files import make_files, cleanup_unfinished

os.environ["PYDEVD_DISABLE_FILE_VALIDATION"] = "1"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
audiofile, modelname, langcode = "", "base", None

# Set by SIGINT/SIGTERM handlers. The segment-writing loop checks it
# between cues so a partial (but valid) .unfinished.srt is left on disk
# for resume.
_STOP_REQUESTED = False


def _handle_stop(signum, frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


# Identical consecutive cues at or above this count are treated as a whisper
# hallucination run (e.g. a whole OP of "次回予告") and dropped from the file.
_DUPLICATE_RUN_THRESHOLD = 5

# A hole between consecutive cues at or above this many seconds is reported.
# whisper's own timestamps are written verbatim, so a hole means no text was
# produced for that audio -- most often the VAD filter dropping it.
_GAP_REPORT_SECONDS = 3.0

# A hole that opens mid-sentence is the fingerprint of speech removed by the
# VAD filter: genuinely silent stretches fall between finished sentences.
# Enough of those together mean the transcript lost real dialogue.
_GAP_PROBLEM_COUNT = 4
_GAP_PROBLEM_SECONDS = 20.0

# After a hallucination loop is detected, skip a small buffer past its last
# cue on the retry. Re-transcribing the same silent stretch just reproduced
# the loop and lost every real cue after it.
_LOOP_SKIP_MARGIN_SECONDS = 2.0

# A resumed pass re-visits audio the transcript already covers, so a hole
# there is a deliberate skip, not a removed syllable: verification must not
# treat it as speech the pipeline lost.
_LOOP_HOLE_MAX_SECONDS = 60.0

# Verification insists a finished SRT covers a usable share of its audio.
# Truncating at a loop point is expected (audio past a hallucination run is
# unreachable), so the requirement is waived past the last skipped zone.
_COVERAGE_PROBLEM_RATIO = 0.2
_COVERAGE_WARN_RATIO = 0.9

# A hallucination loop is compared across retries by the audio it burned.
# Two loops are the "same" when their starts are this close, which lets a
# retry budget be spent per hot spot instead of per run: a third genuinely
# new loop still earns its own retries.
_LOOP_SPOT_TOLERANCE_SECONDS = 15.0
_MAX_LOOP_ATTEMPTS_PER_SPOT = 2

# A skip zone's edges do not have to land exactly on the cue they were
# recorded next to: the SRT trim keeps the last *complete* block, so the cue
# that starts the hole can sit up to a cue length either side. This margin
# absorbs that without excusing holes the zone does not actually contain.
_ZONE_MARGIN_SECONDS = 1.0

# A partial subtitle at or above this coverage of its reachable audio is
# adopted instead of being discarded when the model ladder starts. A smaller
# model re-transcribes from scratch, and the resume metadata no longer matches,
# so the 1530 cues a loop-truncated run already paid for would be erased.
_PARTIAL_KEEP_COVERAGE = 0.6

# Spoken cues found inside a span the audio detector called non-speech. One
# or two is whisper transcribing a song's intro riff; from here up it is
# inventing dialogue over a music bed, and no amount of duplication is needed
# to make that a defect.
_MUSIC_SPEECH_PROBLEM_COUNT = 3


def ends_sentence(text: str) -> bool:
    """True when a cue's text closes a thought, so a following hole is normal."""
    return bool(re.search(r"[.!?…:;\"'\)\]]\s*$", (text or "").strip()))


def effective_language(language: Optional[str], current_model: str) -> str:
    """Canonical language value used for both metadata and resume checks.

    ``_language_param`` forces ``en`` for ``*.en`` models and writes ``None``
    (Python null in JSON) when auto-detecting, while the adapter path records
    the string ``auto-detect``. Comparing those raw values made every live
    pass look like a language change and discard its progress.
    """
    if ".en" in current_model:
        return "en"
    lang = (language or "").strip().lower()
    if lang in _AUTO_LANGUAGE_SPELLINGS:
        return "auto-detect"
    return lang


def _normalize_metadata_language(value: Any) -> str:
    """Normalize any historical language spelling to the canonical form."""
    if value is None:
        return "auto-detect"
    normalized = str(value).strip().lower()
    if normalized in _AUTO_LANGUAGE_SPELLINGS:
        return "auto-detect"
    return normalized


def resume_mismatch(
    metadata: Dict[str, Any],
    current_model: str,
    language: Optional[str],
    vad_filter: bool,
) -> Optional[str]:
    """Why an unfinished subtitle must not be resumed, or None if it can be.

    Resuming keeps the segments already written, so a run made with different
    settings would re-use the very output that was wrong -- a retry with the
    VAD filter disabled would inherit the holes it exists to repair. The VAD
    setting is compared for exactly that reason; ``vad_enabled`` has been
    recorded in the metadata all along, it simply was not checked.
    """
    if metadata.get("model") != current_model:
        return (
            f"⚠️  Model changed "
            f"({metadata.get('model')} → {current_model}), starting fresh"
        )
    recorded_language = _normalize_metadata_language(metadata.get("language"))
    expected_language = effective_language(language, current_model)
    # Older .en metadata may say "auto-detect" even though the model always
    # forced English. Both describe the same effective setting.
    language_matches = (
        recorded_language in ("en", "auto-detect")
        if ".en" in current_model
        else recorded_language == expected_language
    )
    if not language_matches:
        return "⚠️  Language changed, starting fresh"
    if metadata.get("vad_enabled") != vad_filter:
        return (
            f"⚠️  VAD filter changed "
            f"({metadata.get('vad_enabled')} → {vad_filter}), starting fresh"
        )
    return None


class _DuplicateRunGuard:
    """Streaming guard against whisper's identical-cue hallucination runs.

    feed() is called once per incoming segment and returns the action for
    the cue:

    - "write"    - new text: write it (and remember where it starts)
    - "skip"     - identical to the current run: never written
    - "truncate" - the run reached the threshold: the caller truncates the
      file back to the run's first cue, removing every cue of the run;
      the text is banned until different speech arrives, so a hallucinated
      OP/ED mid-file does not cost the real dialogue after it

    start_cue() must be called with the file offset the next written cue
    will occupy (srt.tell() before writing).
    """

    def __init__(self, threshold: int = _DUPLICATE_RUN_THRESHOLD):
        self.threshold = threshold
        self.text = None
        self.count = 0
        self.start_offset = 0
        self.banned = set()
        self._pending_offset = 0

    def start_cue(self, offset: int) -> None:
        self._pending_offset = offset

    def feed(self, text):
        text = (text or "").strip()
        if text and text == self.text:
            self.count += 1
            if self.count >= self.threshold and text not in self.banned:
                self.banned.add(text)
                return "truncate"
            return "skip"
        # Different text: the run ends. The ban is lifted so a later,
        # unrelated repetition of the same line is judged on its own run.
        self.text = text
        self.count = 1
        self.banned.clear()
        self.start_offset = self._pending_offset
        return "write"
try:
    import torch.cuda as cuda
    import torch.backends.cudnn as cudnn

    cuda.empty_cache()
    cudnn.benchmark = False
    cudnn.deterministic = True
except ImportError:
    pass
logging.basicConfig()
logging.getLogger("faster_whisper").setLevel(logging.DEBUG)


class LoopDetectedError(Exception):
    def __init__(self, timestamp: float, message: str = ""):
        self.timestamp = timestamp
        super().__init__(message or f"Transcription loop detected at {timestamp:.1f}s")


class UnusableWindowError(Exception):
    """The requested --start/--end range holds no audio.

    Raised instead of handing an empty file to the ASR backend, where it
    surfaced as an opaque PyAV IndexError. Callers abort rather than
    retrying the same impossible range with smaller models.
    """


# Labels backends emit for non-speech audio. They are legitimate cues,
# not hallucinations, so they must not feed the loop detector.
def is_non_speech_label(text: str) -> bool:
    """True when a cue is a backend's non-speech marker, e.g. '[MUSIC]'.

    The pattern lives inside the function on purpose: the generated child
    script receives this function through ``inspect.getsource``, and a
    separate module-level pattern would not travel with it. The re module
    caches compiled patterns, so rebuilding it per call is a dict lookup.
    """
    pattern = re.compile(
        r"^\s*[\[\(](blank_audio|blank|music|silence|noise|applause|inaudible"
        r"|no speech|no_speech)[\]\)]\s*$",
        re.IGNORECASE,
    )
    return bool(pattern.match(text or ""))


def detect_segment_loop(
    window,
    exact_required: int = 10,
    fuzzy_required: int = 5,
    fuzzy_similarity: float = 0.75,
    span_seconds: float = 10.0,
):
    """Find the start timestamp of a whisper hallucination loop.

    window is a chronological list of (normalized_text, end_timestamp)
    tuples. Returns the timestamp of the earliest loop segment, or None.

    Two patterns are recognized:
    - exact: the last `exact_required` texts are identical
    - fuzzy: at least `fuzzy_required` near-duplicates of one text in the
      window. Near-duplicate = token-set containment
      len(A & B) / min(len(A), len(B)) >= fuzzy_similarity. This catches
      loops with slight rewording, e.g. the same clause repeated with a
      different tail ("a tua história do X é verdadeira" variants) that
      the exact-match detector misses. Fires when the cluster spans at
      least `span_seconds` or reaches 2 * fuzzy_required members.
    """
    if len(window) >= exact_required:
        recent = window[-exact_required:]
        if all(t == recent[0][0] for t, _ in recent):
            return recent[0][1]

    tokens = [set(text.split()) for text, _ in window]
    best_count = 0
    best_first_ts = None
    best_last_ts = 0.0
    for i, base in enumerate(tokens):
        if len(base) < 2:
            continue
        count = 0
        first_ts = None
        last_ts = 0.0
        for j in range(i, len(window)):
            other = tokens[j]
            if not other:
                continue
            common = len(base & other)
            if common and common / min(len(base), len(other)) >= fuzzy_similarity:
                count += 1
                if first_ts is None:
                    first_ts = window[j][1]
                last_ts = window[j][1]
        if count > best_count:
            best_count = count
            best_first_ts = first_ts
            best_last_ts = last_ts
    if best_count >= fuzzy_required and (
        best_last_ts - best_first_ts >= span_seconds or best_count >= 2 * fuzzy_required
    ):
        return best_first_ts
    return None


def count_phrase_repeats(text: str) -> int:
    """Count the most repeated phrase inside one segment's text.

    Catches whisper hallucinations where a phrase is echoed inside a
    single segment, comma-joined ("x, x, x, ...") or space-joined
    ("de luta de luta de luta ..."). Returns the highest occurrence
    count of any repeated phrase, 0 when there is none.
    """
    import re

    best = 0
    m = re.search(r"(.+?)(,\s*\1){2,}", text)
    if m:
        best = m.group(0).count(m.group(1))
    m2 = re.search(r"(\b\S+\s+\S+\b)(?:\s*\1){7,}", text)
    if m2:
        best = max(best, m2.group(0).count(m2.group(1)))
    return best


def _format_duration(audio_file: str) -> str:
    """Human-readable length of a media file, for error messages.

    Falls back to "(unknown length)" so a probe failure never masks the
    real problem being reported.
    """
    total = _audio_window_duration(audio_file)
    if not total:
        return "(unknown length)"
    minutes, seconds = divmod(int(total), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes}:{seconds:02d}"


# Spellings that mean "let the model detect the language". The child
# script needs Python None for all of them; anything else is a real code.
_AUTO_LANGUAGE_SPELLINGS = ("", "none", "auto", "auto-detect", "null")


def _language_param(language: Optional[str], current_model: str) -> str:
    """Render the `language` kwarg for the generated child script.

    Interpolating None directly produced the string 'None', which
    faster-whisper rejects: "'None' is not a valid language code". English-
    only models are forced to 'en' regardless of the request.
    """
    if ".en" in current_model:
        return "'en'"
    lang = (language or "").strip().lower()
    if lang in _AUTO_LANGUAGE_SPELLINGS:
        return "None"
    return repr(lang)


def _audio_window_duration(
    audio_file: str,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
) -> Optional[float]:
    """Duration in seconds of the audio window being transcribed.

    Returns None when the duration cannot be determined (probe failure,
    missing file, non-media input).
    """
    try:
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                audio_file,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if probe.returncode != 0:
        return None
    try:
        total = float(probe.stdout.strip())
    except ValueError:
        return None
    start = parse_time_to_seconds(start_time) or 0.0
    end = parse_time_to_seconds(end_time)
    if end is None or end > total:
        end = total
    return max(0.0, end - start)


def verify_srt_file(
    srt_path: str,
    expected_duration: Optional[float] = None,
    write: Callable = print,
    skipped_zones: Optional[List[Dict[str, float]]] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
) -> Dict[str, Any]:
    """Final verification before a transcription is marked complete.

    Checks the finished SRT against this list:
    - contents: parses as real SRT blocks, not an in-progress placeholder
    - size: exists and is not empty
    - corruption: incomplete trailing block (writer died mid-write),
      unparseable timestamps
    - hallucinations: a phrase repeated inside a segment, identical
      segments repeated in a row, over half the file duplicated, or a
      near-duplicate variant loop anywhere in the file
    - duration: how much of the audio the subtitles cover

    ``skipped_zones`` lists ``{"start", "end"}`` audio ranges the pipeline
    deliberately gave up on (a hallucination-loop resume point, or a
    truncated two-pass window). A hole opening inside one of them is the
    intended state — the cue before it was cut when the loop was trimmed —
    so it is neither a removed-speech problem nor counted against coverage.

    Returns a report dict:
        {"ok", "problems", "warnings", "segments", "last_end", "coverage"}
    ok is True only when problems is empty. Warnings never block completion.
    """
    # The transcription window itself is skipped audio: nothing outside it was
    # ever asked for, so it must not count as uncovered.
    zones: List[Dict[str, float]] = [
        {"start": float(z.get("start", 0.0)), "end": float(z.get("end", 0.0))}
        for z in (skipped_zones or [])
    ]
    window_start = parse_time_to_seconds(start_time) or 0.0
    window_end = parse_time_to_seconds(end_time)
    if window_end is not None and window_end > window_start:
        zones.append({"start": 0.0, "end": window_start})
    skipped_zones = zones

    report = {
        "ok": False,
        "problems": [],
        "warnings": [],
        "segments": 0,
        "last_end": 0.0,
        "coverage": None,
        "skipped_seconds": 0.0,
        "loop_gap_seconds": 0.0,
    }
    problems = report["problems"]
    warnings = report["warnings"]

    if not os.path.exists(srt_path):
        problems.append(f"file missing: {srt_path}")
        return report

    size = os.path.getsize(srt_path)
    if size == 0:
        problems.append("file is empty")
        return report

    with open(srt_path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    if content.strip() == "Transcription in progress...":
        problems.append("only contains the in-progress placeholder")
        return report

    full_ts_re = re.compile(
        r"(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})"
    )
    raw_blocks = [b for b in content.strip().split("\n\n") if b.strip()]

    # --- corruption: incomplete trailing block (killed mid-write)
    if raw_blocks:
        last_lines = [l for l in raw_blocks[-1].splitlines() if l.strip()]
        has_full_ts = any(full_ts_re.search(l) for l in last_lines)
        has_partial_ts = any("-->" in l for l in last_lines)
        if has_partial_ts and not has_full_ts:
            problems.append("corrupt tail block: incomplete timestamp line")

    segments = []
    numbers = []
    empty_blocks = 0
    for block in raw_blocks:
        lines = [l for l in block.splitlines() if l.strip()]
        if not lines:
            continue
        ts_match = None
        ts_index = -1
        for i, line in enumerate(lines):
            m = full_ts_re.search(line)
            if m:
                ts_match = m
                ts_index = i
                break
        if ts_match is None:
            continue
        text = "\n".join(l.strip() for l in lines[ts_index + 1 :])
        if text.startswith("TRANSCRIPTION METADATA"):
            continue  # adapter pseudo-block, not a cue
        if not text:
            empty_blocks += 1
            continue
        if lines[0].strip().isdigit():
            numbers.append(int(lines[0].strip()))
        segments.append(
            {
                "start": srt_time_to_seconds(ts_match.group(1)),
                "end": srt_time_to_seconds(ts_match.group(2)),
                "text": text,
            }
        )

    if not segments:
        problems.append(f"no valid subtitle blocks ({size} bytes)")
        return report

    # --- structure (warn only — players key on timestamps, not numbers)
    if len(numbers) >= 2 and numbers == sorted(numbers):
        expected_numbers = list(range(numbers[0], numbers[0] + len(numbers)))
        if numbers != expected_numbers:
            warnings.append("non-sequential block numbering")
    starts = [s["start"] for s in segments]
    if starts != sorted(starts):
        warnings.append("segments not sorted by start time")
    if empty_blocks:
        warnings.append(f"{empty_blocks} empty-text block(s) skipped")

    # --- absurd cue durations (merged hallucination runs, stuck decoder)
    for i, seg in enumerate(segments, 1):
        dur = seg["end"] - seg["start"]
        if dur > 600:
            problems.append(f"cue {i} spans {dur / 60:.0f} minutes")
        elif dur > 300:
            warnings.append(f"cue {i} spans {dur / 60:.1f} minutes")

    # --- hallucinations
    max_repeats = 0
    worst_segment = 0
    for i, seg in enumerate(segments, 1):
        if is_non_speech_label(seg["text"]):
            continue
        r = count_phrase_repeats(seg["text"])
        if r > max_repeats:
            max_repeats = r
            worst_segment = i
    if max_repeats >= 8:
        problems.append(
            f"hallucination: phrase repeated {max_repeats}x in segment {worst_segment}"
        )
    elif max_repeats >= 4:
        warnings.append(f"phrase repeated {max_repeats}x in segment {worst_segment}")

    spoken = [
        seg for seg in segments if not is_non_speech_label(seg["text"])
    ]
    norm = [seg["text"].strip().lower() for seg in spoken]
    best_run = 1
    run_text = ""
    run = 1
    for i in range(1, len(norm)):
        run = run + 1 if norm[i] == norm[i - 1] else 1
        if run > best_run:
            best_run = run
            run_text = norm[i]
    if best_run >= 5:
        problems.append(
            f"hallucination: '{run_text[:40]}' in {best_run} consecutive segments"
        )
    elif best_run >= 3:
        warnings.append(f"'{run_text[:40]}' in {best_run} consecutive segments")

    if len(spoken) >= 10 and len(set(norm)) * 2 < len(spoken):
        problems.append(
            f"hallucination: only {len(set(norm))} unique of {len(spoken)} segments"
        )

    # --- speech where the detector said there was none
    # A label cue repeating across a file is normal (whisper.cpp writes
    # [MUSIC] for every instrumental stretch). Spoken text inside a span the
    # speech detector called non-speech is not: it means whisper invented
    # dialogue over a music bed. Uniqueness cannot see this -- invented lines
    # are unique by definition -- so it is checked separately, against the
    # music zones.
    if skipped_zones:
        invented = [
            seg
            for seg in spoken
            if any(
                z["start"] <= seg["start"] < z["end"] for z in skipped_zones
            )
        ]
        if invented and len(invented) >= _MUSIC_SPEECH_PROBLEM_COUNT:
            first = invented[0]
            problems.append(
                f"hallucination: {len(invented)} spoken cue(s) inside "
                f"{sum(1 for z in skipped_zones)} music/non-speech region(s), "
                f"first at {first['start']:.0f}s "
                f"('{first['text'][:40]}')"
            )
        elif invented:
            warnings.append(
                f"{len(invented)} spoken cue(s) inside music/non-speech regions"
            )

    # near-duplicate variant loop anywhere in the file (sliding 20-block
    # window keeps the O(n^2) cluster scan bounded)
    window = [(t, seg["end"]) for t, seg in zip(norm, spoken)]
    loop_start = None
    for chunk in range(0, len(window), 10):
        loop_start = detect_segment_loop(window[chunk : chunk + 20])
        if loop_start is not None:
            problems.append(
                f"hallucination: near-duplicate loop from {loop_start:.1f}s"
            )
            break

    # --- duration coverage
    # Audio the pipeline deliberately skipped (a hallucination-loop resume
    # point, or a << start_time / end_time>> window) cannot be transcribed by
    # any model, so it is subtracted before judging how much of what *could*
    # be covered actually was.
    report["segments"] = len(segments)
    report["last_end"] = max(s["end"] for s in segments)
    report["skipped_seconds"] = round(
        sum(max(0.0, min(z["end"], expected_duration) - z["start"])
            for z in skipped_zones), 2
    )
    reachable = max(0.0, (expected_duration or 0.0) - report["skipped_seconds"])
    if reachable <= 0:
        # A window that started past a hallucination loop leaves nothing
        # reachable; coverage would be a division by zero.
        report["coverage"] = None
    else:
        report["coverage"] = min(1.0, report["last_end"] / reachable)
        if report["coverage"] < _COVERAGE_PROBLEM_RATIO:
            problems.append(
                f"transcript covers only {report['coverage']:.0%} of the "
                f"{reachable:.0f}s of audio it could transcribe"
            )
        elif report["coverage"] < _COVERAGE_WARN_RATIO:
            warnings.append(
                f"covers only {report['coverage']:.0%} of "
                f"{reachable:.0f}s transcribable audio"
            )

    # --- gaps: audio the transcript never covers.
    # The coverage figure below only measures how *far* the file reaches, so a
    # transcript missing its middle still scores 100%. A hole that opens
    # mid-sentence is speech the VAD filter removed, which no smaller model
    # can recover -- it needs the filter turned off, not a retry.
    gaps = []
    for i in range(1, len(segments)):
        prev, cur = segments[i - 1], segments[i]
        hole = cur["start"] - prev["end"]
        if hole >= _GAP_REPORT_SECONDS:
            gaps.append(
                {
                    "seconds": round(hole, 2),
                    "from": round(prev["end"], 2),
                    "to": round(cur["start"], 2),
                    "mid_sentence": not ends_sentence(prev["text"]),
                }
            )
    report["gaps"] = gaps
    report["total_gap_seconds"] = round(sum(g["seconds"] for g in gaps), 2)
    mid_sentence_gaps = [g for g in gaps if g["mid_sentence"]]
    report["mid_sentence_gap_seconds"] = round(
        sum(g["seconds"] for g in mid_sentence_gaps), 2
    )
    if gaps:
        largest = max(gaps, key=lambda g: g["seconds"])
        detail = (
            f"{len(gaps)} gap(s) totalling {report['total_gap_seconds']:.0f}s, "
            f"largest {largest['seconds']:.0f}s at {largest['from']:.0f}s"
        )
        # A hole inside a skip zone is a deliberate re-visit: the cue before it
        # was truncated mid-sentence when the hallucination run was trimmed, so
        # the punctuation that would close the thought was never written. That
        # is the pipeline's intended state, not speech the filter removed.
        # Containment only: a loose per-side tolerance would let one narrow
        # zone excuse every unrelated hole along the file, which defeats the
        # check. The margin only absorbs the trim landing a frame either side.
        hard_mid = []
        for gap in mid_sentence_gaps:
            skip = next(
                (
                    z
                    for z in skipped_zones
                    if gap["from"] >= z["start"] - _ZONE_MARGIN_SECONDS
                    and gap["to"] <= z["end"] + _ZONE_MARGIN_SECONDS
                ),
                None,
            )
            if skip is None:
                hard_mid.append(gap)
            else:
                report["loop_gap_seconds"] = round(
                    report.get("loop_gap_seconds", 0.0) + gap["seconds"], 2
                )
        if len(hard_mid) >= _GAP_PROBLEM_COUNT and (
            sum(g["seconds"] for g in hard_mid) >= _GAP_PROBLEM_SECONDS
        ):
            problems.append(
                f"speech likely removed: {len(hard_mid)} gap(s) open "
                f"mid-sentence, {sum(g['seconds'] for g in hard_mid):.0f}s total "
                f"({detail})"
            )
        else:
            warnings.append(detail)

    report["ok"] = not problems

    if report["ok"]:
        coverage = (
            f" ({report['coverage']:.0%} coverage)"
            if report["coverage"] is not None
            else ""
        )
        write(
            f"Verified {os.path.basename(srt_path)}: {len(segments)} segments, "
            f"ends at {report['last_end']:.1f}s{coverage}"
        )
    else:
        for p in problems:
            write(f"Verification problem: {p}")
    for w in warnings:
        write(f"Verification warning: {w}")
    return report


# ============ ADAPTER-BASED TRANSCRIPTION (for prefixed models) ============


def _speaker_turns_for(
    audio_file: str,
    engine: Optional[str],
    num_speakers: Optional[int],
    min_speakers: Optional[int],
    max_speakers: Optional[int],
    write: Callable,
    model: Optional[str] = None,
) -> List[Any]:
    """Speaker turns for an adapter transcription, or [] when disabled.

    Runs the chosen engine (or none) on whichever audio file the adapter
    is actually transcribing, so a two-pass run labels the window it is
    working on rather than the whole source.

    `model` names the checkpoint the engine loads.
    """
    try:
        import diarize
    except ImportError as e:  # pragma: no cover - module always ships
        write(f"Diarization unavailable ({e})")
        return []

    requested = engine or os.environ.get("WHISPERSUBS_DIARIZE_ENGINE")
    if requested and requested.strip().lower() in ("none", "off"):
        return []
    if not requested:
        # An explicit engine request is enough; otherwise a speaker count
        # is what turns diarization on.
        if not (num_speakers or min_speakers or max_speakers):
            return []

    resolved = diarize.resolve_engine(requested)
    if resolved is None:
        write(
            f"Requested diarization engine '{requested or diarize.DEFAULT_ENGINE}'"
            " is not installed; continuing without speaker labels"
        )
        return []

    write(f"Diarizing with {resolved}")
    return diarize.diarize(
        audio_file,
        engine=resolved,
        num_speakers=num_speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
        model=model,
        write=write,
    )


def _transcribe_with_adapter(
    audio_file: str,
    model_name: str,
    srt_file: str,
    language: Optional[str] = None,
    start_offset_seconds: float = 0.0,
    temperature: float = 0.0,
    write: Callable = print,
    device: str = "cpu",
    compute_type: str = "int8",
    cpu_threads: Optional[int] = None,
    vad_filter: bool = False,
    vad_params: Optional[Dict[str, Any]] = None,
    mpv_ipc_reload: Optional[Callable] = None,
    on_srt_created: Optional[Callable[[str, str], None]] = None,
    show_segments: bool = False,
    source_info: Optional[Dict[str, Any]] = None,
    keep_unfinished: bool = False,
    mpv_auto: bool = False,
    mpv_socket: str = "/tmp/mpvsocket",
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    num_speakers: Optional[int] = None,
    media_source: Optional[str] = None,
    diarize_engine: Optional[str] = None,
    vad_engine: Optional[str] = None,
    vad_params_extra: Optional[Dict[str, str]] = None,
    keep_labels: bool = False,
    sound_events: bool = False,
    audio_analysis: bool = False,
    stage_models: Optional[Dict[str, str]] = None,
    **kwargs,
) -> bool:
    """Transcribe using the adapter system (for all prefixed models).

    Dispatches through TranscriptionContext to the correct adapter,
    then writes the result as an SRT file.

    When mpv_auto is set the player opens here, right after the first
    cue lands in the in-progress file — the in-process equivalent of
    the subprocess flow's FIRST_SEGMENT_WRITTEN marker. mpv_lock keeps
    one window per media source across passes and fallbacks.

    Returns:
        bool: True if successful, False otherwise
    """
    real_srt = srt_file + ".unfinished"

    try:
        ctx = get_context()
        is_api, prefix, stripped_model = ctx.is_api_model(model_name)

        # The unfinished file is created and published *before* the model
        # runs, so clients (the api, the mpv plugin) can watch it grow
        # while the transcription is still going. Adapters that stream
        # (parakeet) produce their segments lazily - the loop below
        # consumes them as they arrive.
        os.makedirs(os.path.dirname(real_srt) or ".", exist_ok=True)
        srt = open(real_srt, "w", encoding="utf-8")
        lock_path = real_srt + ".lock"
        lock_fd = open(lock_path, "w")
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, BlockingIOError):
            lock_fd.close()
            srt.close()
            raise RuntimeError(
                f"another process is transcribing {srt_file}"
            )
        old_sigint = old_sigterm = None
        # signal handlers are main-thread-only; the API server runs this
        # function on ThreadPoolExecutor workers, where signal.signal()
        # raises ValueError. The _handle_stop path is a CLI-only concern.
        try:
            old_sigint = signal.getsignal(signal.SIGINT)
            old_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGINT, _handle_stop)
            signal.signal(signal.SIGTERM, _handle_stop)
        except ValueError:
            pass
        try:
            srt.write("1\n00:00:00,000 --> 00:00:00,000\n")
            srt.write("TRANSCRIPTION METADATA\n")
            srt.write(f"Model: {stripped_model}\n")
            srt.write(f"Provider: {prefix}\n")
            srt.write(f"Date: {datetime.datetime.now().isoformat()}\n")
            srt.write(f"Source: {os.path.basename(audio_file)}\n")
            srt.write("\n")
            srt.flush()

            if os.path.exists(srt_file) or os.path.islink(srt_file):
                os.remove(srt_file)
            try:
                os.symlink(os.path.basename(real_srt), srt_file)
                write(f"Created symlink: {srt_file} -> {os.path.basename(real_srt)}")
            except OSError:
                write(f"Could not create symlink, copying instead")
                shutil.copy2(real_srt, srt_file)

            write(f"Transcription in progress: {srt_file}")
            make_files(srt_file)

            # Register the in-progress subtitle with the api so the
            # growing file is reachable while the model is still running.
            if on_srt_created:
                try:
                    on_srt_created(srt_file, real_srt)
                except Exception as e:
                    write(f"Warning: on_srt_created callback failed: {e}")

            segments, info = ctx.transcribe(
                audio_file=audio_file,
                model_name=model_name,
                language=language,
                write=write,
                temperature=temperature,
                device=device,
                compute_type=compute_type,
                cpu_threads=cpu_threads,
                vad_filter=vad_filter,
                vad_params=vad_params,
                # Speaker bounds are named params here, so they would not
                # ride along in **kwargs; pass them explicitly or the
                # adapter never sees them.
                min_speakers=min_speakers,
                max_speakers=max_speakers,
                num_speakers=num_speakers,
                diarize_engine=diarize_engine,
                vad_engine=vad_engine,
                vad_params_extra=vad_params_extra,
                vad_model=(stage_models or {}).get("vad"),
                **kwargs,
            )

            loop_window = []
            loop_consecutive_required = 10
            loop_threshold_seconds = 10.0
            loop_detected = False
            loop_timestamp = 0.0
            segment_count = 0
            last_segment_end = 0.0
            mpv_launched = False

            def launch_live_preview():
                """Open the player once, after the first cue is on disk."""
                if not media_source:
                    return
                import mpv_lock

                try:
                    # launch() claims the single-instance lock itself and
                    # returns None when a window is already open for this
                    # media source.
                    process = mpv_lock.launch(
                        media_source,
                        srt_file=srt_file,
                        socket_path=mpv_socket,
                    )
                except Exception as e:
                    mpv_lock.release(media_source)
                    write(f"Warning: Failed to launch mpv: {e}")
                    return
                if process is None:
                    write(f"mpv already open for {media_source}, not reopening")
                    return
                write(f"Launched mpv for live preview: {media_source}")
                # Reap the player so it is not a zombie while we transcribe.
                threading.Thread(target=process.wait, daemon=True).start()

            # Speaker turns are computed before the cue loop so the labels
            # can ride on every written cue: the SRT streamed to the player
            # (and the live preview) shows who is speaking, not just what
            # was said.
            speaker_turns = _speaker_turns_for(
                audio_file,
                diarize_engine,
                num_speakers,
                min_speakers,
                max_speakers,
                write,
                model=(stage_models or {}).get("diarize"),
            )

            for segment in segments:
                if _STOP_REQUESTED:
                    break
                # Non-speech markers are dropped by default and kept by
                # --labels, matching the local path's behaviour.
                if not keep_labels and is_non_speech_label(segment.text):
                    continue
                # The offset is applied here, not before the loop: a
                # streaming adapter only produces segments while it runs.
                if start_offset_seconds > 0:
                    segment.start += start_offset_seconds
                    segment.end += start_offset_seconds

                text_normalized = segment.text.strip().lower()
                if text_normalized and not is_non_speech_label(segment.text):
                    loop_window.append((text_normalized, segment.end))
                    while len(loop_window) > loop_consecutive_required * 2:
                        loop_window.pop(0)
                    if len(loop_window) >= loop_consecutive_required:
                        recent = loop_window[-loop_consecutive_required:]
                        if all(t == recent[0][0] for t, _ in recent):
                            first_ts = recent[0][1]
                            last_ts = recent[-1][1]
                            if (
                                last_ts - first_ts >= loop_threshold_seconds
                                or len(loop_window) >= loop_consecutive_required * 2
                            ):
                                loop_detected = True
                                loop_timestamp = first_ts
                                write(
                                    f"Loop detected: '{recent[0][0][:40]}' repeated "
                                    f"{loop_consecutive_required}+ times from {first_ts:.1f}s"
                                )
                                break

                segment_count += 1
                last_segment_end = segment.end
                if speaker_turns:
                    diarize.assign_speakers([segment], speaker_turns)
                cue_start = format_timestamp(segment.start if segment.start > 0 else 0)
                cue_end = format_timestamp(segment.end if segment.end > 0 else 0)
                srt.write(f"{segment_count}\n")
                srt.write(f"{cue_start} --> {cue_end}\n")
                srt.write(f"{segment.text}\n\n")
                # Flush per cue: a reader (player, api) has to see the
                # file grow while the model is still running.
                srt.flush()
                if mpv_auto and not mpv_launched:
                    mpv_launched = True
                    launch_live_preview()
                if show_segments:
                    log_segment_line(write, cue_start, segment.text)
        finally:
            try:
                signal.signal(signal.SIGINT, old_sigint)
                signal.signal(signal.SIGTERM, old_sigterm)
            except (ValueError, OSError):
                pass
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                lock_fd.close()
            except OSError:
                pass
            try:
                os.remove(lock_path)
            except OSError:
                pass
            srt.close()

        # --- sound events (CNN stage) ---
        # Written after the speech loop so they share the file with cues the
        # transcriber produced, numbered after them, and are subject to the
        # same .unfinished -> final rename. Only when the caller asked for
        # them: they cost a whole extra pass over the audio plus 68MB.
        if sound_events and not _STOP_REQUESTED and not loop_detected:
            _write_sound_event_cues(
                audio_file,
                real_srt,
                write,
                start_offset_seconds,
                model=(stage_models or {}).get("sound"),
            )

        if _STOP_REQUESTED:
            write(
                "transcription interrupted — keeping .unfinished.srt for resume"
            )
            try:
                if os.path.islink(srt_file):
                    os.remove(srt_file)
            except OSError:
                pass
            return False
        if loop_detected:
            write(
                f"Loop detected at {loop_timestamp:.1f}s, stopping. SRT saved up to loop point."
            )
            _trim_srt_to_timestamp(real_srt, loop_timestamp)
            raise LoopDetectedError(
                loop_timestamp,
                f"Loop detected at {loop_timestamp:.1f}s during adapter transcription",
            )

        try:
            metadata_file = app_meta.write_metadata(
                srt_file,
                {
                    "model": stripped_model,
                    "provider": prefix,
                    "source_file": os.path.basename(audio_file),
                    "language": effective_language(language, model_name),
                    "segments_count": segment_count,
                    "duration_seconds": last_segment_end if segment_count else None,
                    "start_offset_seconds": start_offset_seconds,
                },
                source_info=source_info,
            )
            write(f"Metadata saved to: {metadata_file}")
        except Exception as e:
            write(f"Warning: Could not create metadata file: {e}")

        if mpv_ipc_reload is not None:
            try:
                mpv_ipc_reload()
            except Exception as e:
                write(f"MPV IPC reload failed: {e}")

        report = verify_srt_file(
            real_srt,
            write=write,
            skipped_zones=_zones_for(real_srt),
        )
        if not report["ok"] and not keep_unfinished:
            write("Verification failed — not marking transcription as complete")
            return False

        if keep_unfinished:
            # incremental/live: keep srt_file -> in-progress symlink so the
            # next pass keeps appending and players see live subtitles
            write(f"Transcription completed (incremental): {srt_file}")
        else:
            if os.path.islink(srt_file):
                os.remove(srt_file)
            if os.path.exists(real_srt):
                # The placeholder block only means something while the file is
                # unfinished; a finished subtitle must not open with it.
                strip_leading_metadata(real_srt, write=write)
                os.rename(real_srt, srt_file)
                write(f"Successfully finalized: {srt_file}")
                # The punctuation stage runs on the finished subtitle, after
                # the metadata block is stripped: the model restores the
                # text, not the header.
                _apply_punctuation_stage(srt_file, stage_models, write)
            make_files(srt_file)

        if mpv_ipc_reload is not None:
            try:
                mpv_ipc_reload()
            except Exception as e:
                write(f"MPV IPC reload failed: {e}")

        return True

    except Exception as e:
        write(f"Error during adapter transcription: {e}")
        # Keep .unfinished.srt on disk so the next run can resume;
        # only drop the symlink so players never open a partial file.
        if os.path.islink(srt_file):
            try:
                os.remove(srt_file)
            except OSError:
                pass
        return False


def is_api_model(model_name: str) -> Tuple[bool, str, str]:
    """Check if a model name refers to a non-local (prefixed) backend.

    Backward-compatible wrapper around TranscriptionContext.is_api_model().
    Returns: (is_remote, provider_prefix, actual_model_name)
    """
    return get_context().is_api_model(model_name)


def srt_time_to_seconds(time_str: str) -> float:
    """Converts SRT time format HH:MM:SS,mmm to seconds."""
    try:
        parts = re.split("[:,]", time_str)
        return (
            int(parts[0]) * 3600
            + int(parts[1]) * 60
            + int(parts[2])
            + int(parts[3]) / 1000.0
        )
    except (ValueError, IndexError):
        return 0.0


def parse_time_to_seconds(time_str: Optional[str]) -> Optional[float]:
    """Parse time string (HH:MM:SS, MM:SS, or minutes as int/float) to seconds."""
    if time_str is None:
        return None
    try:
        if ":" in str(time_str):
            parts = str(time_str).split(":")
            if len(parts) == 3:  # HH:MM:SS
                return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
            elif len(parts) == 2:  # MM:SS
                return int(parts[0]) * 60 + float(parts[1])
        # Plain number (int or float) = minutes
        return float(time_str) * 60
    except (ValueError, IndexError):
        return None


def get_srt_resume_info(srt_path: str) -> Tuple[float, int]:
    """
    Parses an SRT file to find the last segment's number and end time.
    Returns (last_end_time_seconds, last_segment_number).

    Enhanced to handle:
    - Metadata headers (skip lines starting with numbers followed by newline)
    - Malformed segments
    - Partial writes (incomplete last segment)
    - Corrupted files
    """
    if not os.path.exists(srt_path) or os.path.getsize(srt_path) < 10:
        return 0.0, 0

    try:
        with open(srt_path, "r", encoding="utf-8") as f:
            content = f.read().strip()

        segments = content.split("\n\n")
        if not segments:
            return 0.0, 0

        # Iterate backwards and return the FIRST complete block found —
        # that is the last complete segment. Incomplete trailing blocks
        # (worker killed mid-write) have no full timestamp line and are
        # skipped naturally.
        # NOTE: this used to require two valid blocks and returned the
        # earlier one, so every resume re-transcribed the last segment
        # and appended it again (duplicate/overlapping segments).
        for segment_block in reversed(segments):
            lines = segment_block.strip().split("\n")
            if len(lines) >= 3:  # Need: number, timestamp, text
                try:
                    # First line should be segment number
                    current_segment_number = int(lines[0])

                    # Second line should be timestamp
                    time_line = lines[1]
                    match = re.search(
                        r"\d{2}:\d{2}:\d{2},\d{3}\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})",
                        time_line,
                    )
                    if match:
                        return (
                            srt_time_to_seconds(match.group(1)),
                            current_segment_number,
                        )
                except (ValueError, IndexError):
                    # This block is malformed, continue to the previous one
                    continue

        return 0.0, 0  # No valid segments found
    except Exception as e:
        print(f"Could not parse SRT for resume info: {e}")
        return 0.0, 0


def finalize_unfinished(srt_file: str) -> bool:
    """Rename an in-progress SRT to its final name.

    Handles both in-progress naming conventions:
    - local flow:   <base>.unfinished.srt
    - adapter flow: <srt>.unfinished
    A symlink at srt_file is replaced by the real file. Returns True when
    a file was finalized, False when no in-progress content was found.
    """
    candidates = [
        srt_file.replace(".srt", ".unfinished.srt"),
        srt_file + ".unfinished",
    ]
    for unfinished in candidates:
        if not os.path.exists(unfinished) or os.path.getsize(unfinished) == 0:
            continue
        # A file holding only the "TRANSCRIPTION METADATA" pseudo-cue means
        # the worker opened it and never wrote a real cue -- the download
        # failed, or every segment was filtered. Promoting it would hand the
        # user a subtitle with one 0-duration cue and no text, which is worse
        # than reporting nothing to save.
        if not _has_real_cues(unfinished):
            continue
        if os.path.islink(srt_file) or os.path.exists(srt_file):
            os.remove(srt_file)
        strip_leading_metadata(unfinished, write=print)
        os.rename(unfinished, srt_file)
        return True
    return False


def _has_real_cues(srt_path: str) -> bool:
    """True when the file holds at least one cue carrying text."""
    try:
        with open(srt_path, "r", encoding="utf-8", errors="replace") as handle:
            content = handle.read()
    except OSError:
        return False
    for block in content.strip().split("\n\n"):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if len(lines) < 3:
            continue
        text = "\n".join(lines[2:])
        if text.strip() and not text.strip().startswith("TRANSCRIPTION METADATA"):
            return True
    return False


def _trim_srt_to_timestamp(srt_path: str, max_end_seconds: float):
    if not os.path.exists(srt_path):
        return
    try:
        with open(srt_path, "r", encoding="utf-8") as f:
            content = f.read().strip()
        blocks = content.split("\n\n")
        kept = []
        for block in blocks:
            lines = block.strip().split("\n")
            if len(lines) >= 2:
                time_line = lines[1]
                match = re.search(
                    r"(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})",
                    time_line,
                )
                if match:
                    end_str = match.group(2)
                    end_sec = srt_time_to_seconds(end_str)
                    if end_sec <= max_end_seconds:
                        kept.append(block)
        with open(srt_path, "w", encoding="utf-8") as f:
            for i, block in enumerate(kept, start=1):
                lines = block.strip().split("\n")
                if lines and lines[0].strip().isdigit():
                    lines[0] = str(i)
                f.write("\n".join(lines) + "\n\n")
    except Exception as e:
        print(f"Warning: Could not trim SRT file: {e}")


def _loop_skip_path(unfinished_srt: str) -> str:
    """Marker file recording audio to skip after a hallucination loop."""
    return unfinished_srt.replace(".srt", ".loop_skip")


def _same_spot(spots: Optional[List[float]], loop_timestamp: float) -> bool:
    """True when a loop at ``loop_timestamp`` was already seen this run.

    Comparing by proximity rather than equality: the same hallucination
    re-triggers a few seconds earlier or later on each pass, depending on
    where the previous trim ended.
    """
    return any(
        abs(spot - loop_timestamp) <= _LOOP_SPOT_TOLERANCE_SECONDS
        for spot in (spots or [])
    )


def _music_zone_path(unfinished_srt: str) -> str:
    """Marker file listing audio the speech detector called non-speech."""
    return unfinished_srt.replace(".srt", ".music_zones")


def _record_music_zones(unfinished_srt: str, zones: List[Dict[str, float]]) -> None:
    """Persist music/non-speech spans beside the subtitle.

    Music beds and silence produce no cues by design, so the verifier must
    not read a hole in one as lost speech. The spans are recorded once per
    file and merged with the loop-skip zones at verification time.
    """
    if not zones:
        return
    existing = _read_music_zones(unfinished_srt)
    merged = existing + [
        {"start": float(z.get("start", 0.0)), "end": float(z.get("end", 0.0))}
        for z in zones
    ]
    try:
        with open(_music_zone_path(unfinished_srt), "w", encoding="utf-8") as zf:
            zf.write(json.dumps({"zones": _merge_zones(merged)}))
    except OSError as e:
        print(f"Warning: Could not record music zones: {e}")


def _read_music_zones(unfinished_srt: str) -> List[Dict[str, float]]:
    path = _music_zone_path(unfinished_srt)
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as zf:
            data = json.loads(zf.read().strip())
    except (OSError, TypeError, ValueError):
        return []
    zones = data.get("zones") if isinstance(data, dict) else None
    if not isinstance(zones, list):
        return []
    out: List[Dict[str, float]] = []
    for zone in zones:
        try:
            start = float(zone["start"])
            end = float(zone["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if end > start:
            out.append({"start": start, "end": end})
    return out


def _clear_music_zones(unfinished_srt: str) -> None:
    try:
        os.remove(_music_zone_path(unfinished_srt))
    except OSError:
        pass


def _merge_zones(zones: List[Dict[str, float]]) -> List[Dict[str, float]]:
    """Sort and coalesce overlapping spans into a minimal list."""
    ordered = sorted((z["start"], z["end"]) for z in zones if z["end"] > z["start"])
    if not ordered:
        return []
    merged: List[List[float]] = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [{"start": a, "end": b} for a, b in merged]


def _detect_music_zones(
    file: str, unfinished_srt: str, write: Callable
) -> List[Dict[str, float]]:
    """Non-speech spans of the audio, or [] when detection is unavailable.

    Best-effort by design: a missing numpy or an undecodable file must not
    abort a transcription, and the consumer already treats an empty list as
    "no extra zones" rather than "no music".
    """
    try:
        import speech_detect
    except Exception as e:
        write(f"Music detection unavailable ({type(e).__name__}), skipping")
        return []
    try:
        regions = speech_detect.music_regions(
            file, write=lambda m: write(m) if m.startswith("music") else None
        )
    except Exception as e:
        write(f"Music detection failed ({e}), skipping")
        return []
    return [
        {"start": float(a), "end": float(b)} for a, b in regions if b > a
    ]


def _apply_punctuation_stage(
    srt_file: str,
    stage_models: Optional[Dict[str, str]] = None,
    write: Callable = print,
) -> bool:
    """Restore punctuation in a finished subtitle, when the plan asks for it.

    The stage is an enrichment: a missing model, an unsupported language or
    a failure leaves the text as it was. The subtitle is never left
    half-punctuated — the model either rewrites the file or the file is
    untouched.
    """
    model = (stage_models or {}).get("punctuation")
    if not model:
        return False
    try:
        import punctuation
    except Exception as e:
        write(f"Punctuation stage unavailable ({type(e).__name__})")
        return False

    return punctuation.restore_srt(srt_file, model_id=model, write=write)


def _write_sound_event_cues(
    audio_file: str,
    srt_path: str,
    write: Callable,
    offset_seconds: float = 0.0,
    threshold: float = 0.25,
    top_k: int = 3,
    model: Optional[str] = None,
) -> int:
    """Append ``[LABEL]`` cues for sound events to an existing SRT.

    The CNN stage runs *after* the transcriber, so its cues are appended to
    the file with numbering that continues from the speech cues already in
    it. Returns how many cues were added.

    `model` names the tagging model to load.

    Failures are silent-but-reported: the events are an enrichment, and a
    missing model, a broken decoder, or an model that errors mid-file must
    never fail a transcription that otherwise succeeded.
    """
    try:
        import sound_events
    except Exception as e:
        write(f"Sound-event detection unavailable ({type(e).__name__})")
        return 0

    try:
        events = sound_events.detect_events(
            audio_file,
            write=write,
            threshold=threshold,
            top_k=top_k,
            model=model,
        )
    except Exception as e:
        write(f"Sound-event detection failed ({e})")
        return 0

    events = sound_events.merge_adjacent(events)
    if not events:
        return 0

    # Numbering continues from whatever the file already holds: cues are
    # appended, not inserted, so a player sees them after the speech.
    existing = 0
    with open(srt_path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.strip().isdigit():
                existing = max(existing, int(line.strip()))

    added = 0
    try:
        with open(srt_path, "a", encoding="utf-8") as handle:
            for event in events:
                start = event.start + offset_seconds
                end = event.end + offset_seconds
                if end <= start:
                    continue
                existing += 1
                handle.write(f"{existing}\n")
                handle.write(
                    f"{format_timestamp_srt(start)} --> "
                    f"{format_timestamp_srt(end)}\n"
                )
                handle.write(f"{event.text}\n\n")
                added += 1
    except OSError as e:
        write(f"Could not append sound-event cues: {e}")
        return added

    if added:
        write(
            f"Added {added} sound-event cue(s): "
            + ", ".join(sorted({e.text for e in events}))
        )
    else:
        write("No sound-event cues to add")
    return added


def _zones_for(srt_path: str) -> List[Dict[str, float]]:
    """Every skip zone a subtitle's verifier must know about, merged.

    Loop skips (audio the pipeline gave up on) and music/non-speech spans
    (audio with nothing to transcribe) are judged the same way by the
    verifier, so they are combined here rather than at each call site.
    """
    zones = _read_skipped_zones(srt_path) + _read_music_zones(srt_path)
    return _merge_zones(zones) if zones else []


def _unfinished_path(srt_file: str) -> str:
    return srt_file.replace(".srt", ".unfinished.srt")


def _partial_progress(srt_file: str) -> Optional[str]:
    """One-line description of a salvageable partial subtitle, or None.

    The partial lives in the `.unfinished.srt` beside the final name while a
    run is alive, and at the final name once a previous run adopted it.
    """
    for path in (_unfinished_path(srt_file), srt_file):
        if os.path.exists(path) and os.path.getsize(path) > 10:
            last_end, count = get_srt_resume_info(path)
            if count > 0 and last_end > 1.0:
                return (
                    f"Keeping {os.path.basename(path)}: {count} cues ending at "
                    f"{last_end:.0f}s"
                )
            return None
    return None


def _partial_coverage(
    srt_file: str,
    file: str,
    start_time: Optional[str],
    end_time: Optional[str],
) -> Optional[float]:
    """Coverage of a partial subtitle against its reachable audio, or None.

    None means the audio length is unknown, which must not be confused with
    "no coverage" — the ladder decision turns on this number.
    """
    path = _unfinished_path(srt_file)
    if not os.path.exists(path) or os.path.getsize(path) <= 10:
        return None
    expected = _audio_window_duration(file, start_time, end_time)
    if not expected:
        return None
    zones = _read_skipped_zones(path)
    reachable = max(
        0.0, expected - sum(max(0.0, z["end"] - z["start"]) for z in zones)
    )
    if reachable <= 0:
        return None
    last_end, count = get_srt_resume_info(path)
    if count <= 0:
        return None
    return min(1.0, last_end / reachable)


def _adopt_partial_after_loop(
    srt_file: str,
    file: str,
    start_time: Optional[str],
    end_time: Optional[str],
    write: Callable,
    keep_unfinished: bool,
) -> bool:
    """Finalize a substantial partial instead of restarting from scratch.

    Used when a run stops on a hallucination loop and the model ladder is
    about to begin: shrinking the model cannot get past the same loop, so the
    cues already written are the best available transcript.
    """
    return _finalize_after_loop(
        _unfinished_path(srt_file),
        srt_file,
        file,
        start_time,
        end_time,
        write,
        keep_unfinished,
    )


def _finalize_after_loop(
    unfinished_srt: str,
    srt_file: str,
    file: str,
    start_time: Optional[str],
    end_time: Optional[str],
    write: Callable,
    keep_unfinished: bool,
) -> bool:
    """Mark a partial subtitle complete, or refuse when verification fails.

    Called when the retry budget for a hot spot is spent. The cues before the
    loop are still a valid transcript, so they are kept and verified against
    *reachable* audio only — everything past the last skip point was never
    transcribed and cannot be by any other model.
    """
    write("Keeping partial SRT after exhausting loop retries")
    if not os.path.exists(unfinished_srt) or os.path.getsize(unfinished_srt) <= 10:
        return False
    zones = _zones_for(unfinished_srt)
    expected = _audio_window_duration(file, start_time, end_time)
    report = verify_srt_file(
        unfinished_srt,
        expected_duration=expected,
        write=write,
        skipped_zones=zones,
        start_time=start_time,
        end_time=end_time,
    )
    if not report["ok"] and not keep_unfinished:
        write("Verification failed — not marking transcription as complete")
        return False
    if keep_unfinished:
        return True
    if os.path.islink(srt_file):
        os.remove(srt_file)
    if os.path.exists(srt_file):
        os.remove(srt_file)
    os.rename(unfinished_srt, srt_file)
    make_files(srt_file)
    return True


def _record_skipped_zone(
    unfinished_srt: str, start: float, end: float
) -> None:
    """Remember a range of audio the pipeline gave up on.

    Written beside the retry marker so a later verification can tell a
    hole inside a skip zone (intended, the loop was trimmed) from a hole in
    the middle of useful audio (speech lost). Zones accumulate: a file that
    loops three times has three, and each one is judged on its own.
    """
    if end <= 0:
        return
    path = _loop_skip_path(unfinished_srt) + ".zones"
    zones = _zones_for(unfinished_srt)
    if any(z["start"] == start and z["end"] == end for z in zones):
        return
    zones.append({"start": float(start), "end": float(end)})
    try:
        with open(path, "w", encoding="utf-8") as zf:
            zf.write(json.dumps({"zones": zones}))
    except OSError as e:
        print(f"Warning: Could not record skipped zone: {e}")


def _read_skipped_zones(unfinished_srt: str) -> List[Dict[str, float]]:
    """Zones recorded for this subtitle file, or [] when none."""
    path = _loop_skip_path(unfinished_srt) + ".zones"
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as zf:
            data = json.loads(zf.read().strip())
    except (OSError, TypeError, ValueError):
        return []
    zones = data.get("zones") if isinstance(data, dict) else None
    if not isinstance(zones, list):
        return []
    out: List[Dict[str, float]] = []
    for zone in zones:
        try:
            start = float(zone["start"])
            end = float(zone["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if end > start:
            out.append({"start": start, "end": end})
    return out


def _clear_skipped_zones(unfinished_srt: str) -> None:
    """Drop the skip-zone record when a fresh run wipes the subtitle."""
    try:
        os.remove(_loop_skip_path(unfinished_srt) + ".zones")
    except OSError:
        pass


def _parse_loop_detect(path: str) -> Tuple[float, float]:
    """Read a loop marker as (start, end), accepting legacy plain numbers."""
    if not os.path.exists(path):
        return 0.0, 0.0
    try:
        with open(path, "r", encoding="utf-8") as lf:
            raw = lf.read().strip()
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            data = raw
        if isinstance(data, dict):
            start = float(data.get("start", 0.0) or 0.0)
            end = float(data.get("end", start) or start)
            return start, end
        value = float(data)
        return value, value
    except (OSError, TypeError, ValueError) as e:
        print(f"Warning: Could not read loop detect file: {e}")
        return 0.0, 0.0


def _write_loop_skip(unfinished_srt: str, skip_to: float) -> None:
    """Persist the point the next pass should resume from after a loop."""
    try:
        with open(_loop_skip_path(unfinished_srt), "w", encoding="utf-8") as lf:
            lf.write(str(max(0.0, skip_to)))
    except OSError as e:
        print(f"Warning: Could not record loop skip: {e}")


def _consume_loop_skip(unfinished_srt: str) -> float:
    """Return and clear the pending loop-skip timestamp, if any."""
    path = _loop_skip_path(unfinished_srt)
    if not os.path.exists(path):
        return 0.0
    skip_to = 0.0
    try:
        with open(path, "r", encoding="utf-8") as lf:
            skip_to = float(lf.read().strip())
    except (OSError, TypeError, ValueError) as e:
        print(f"Warning: Could not read loop skip file: {e}")
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    return max(0.0, skip_to)


def _clear_loop_skip(unfinished_srt: str) -> None:
    """Drop a stale skip marker when a run cannot resume its SRT."""
    try:
        os.remove(_loop_skip_path(unfinished_srt))
    except OSError:
        pass


def dict_to_segment(data: Dict[str, Any]) -> Segment:
    """Convert a dictionary to a Segment dataclass instance."""
    return Segment(
        start=data.get("start", 0.0),
        end=data.get("end", 0.0),
        text=data.get("text", ""),
    )


def convert_dict_to_segments(data: List[Dict[str, Any]]) -> List[Segment]:
    """Convert a list of dictionaries to a list of Segment instances."""
    return [dict_to_segment(item) for item in data]


def read_stream_proc(stream, label, process):
    """Read from the given stream and print its output."""
    while True:
        try:
            output = stream.readline()
            if output == "" and process.poll() is not None:
                break
            if output:
                print(f"{label}: {output.strip()}")
        except Exception as e:
            break


def read_stream(stream, queue):
    """Reads a stream line by line and puts it in a queue."""
    while True:
        line = stream.readline()
        if line:
            queue.put(line)
        else:
            break


def check_memory_usage():
    process = psutil.Process()
    memory_percent = process.memory_percent()
    print(f"{memory_percent}% Memory Usage")
    if memory_percent > 95:  # Check if memory usage is above 90%
        print(f"High memory usage detected ({memory_percent:.1f}%). Waiting...")
        time.sleep(10)  # Wait for 10 seconds
        memory_percent = psutil.Process().memory_percent()


def standalone(seg):
    dur = seg["end"] - seg["start"]
    words = len(seg["text"].split())
    return dur >= 2.5 or words >= 12


def merge_segments(
    segments,
    max_gap=0.5,
    max_duration=4.0,
    max_words=20,
    max_chars=120,
):
    if not segments:
        return segments

    merged = [segments[0]]

    for s in segments[1:]:
        prev = merged[-1]

        gap = s.start - prev.end
        new_duration = s.end - prev.start

        merged_text = (prev.text.rstrip() + " " + s.text.lstrip()).strip()
        word_count = len(merged_text.split())
        char_count = len(merged_text)

        if (
            gap <= max_gap
            and new_duration <= max_duration
            and word_count <= max_words
            and char_count <= max_chars
            and not (standalone(prev) or standalone(s))
        ):
            prev.text = merged_text
            prev.end = s.end
        else:
            merged.append(s)

    return merged


class ProgressTracker:
    """Track transcription progress with ETA estimation"""

    def __init__(self, total_duration: float, write: Callable = print):
        self.total_duration = total_duration
        self.write = write
        self.start_time = time.time()
        self.last_progress_time = 0
        self.segments_processed = 0
        self.last_segment_time = 0

    def update(self, segment_start: float, segment_end: float) -> None:
        """Update progress with current segment"""
        self.segments_processed += 1
        current_time = time.time()

        # Calculate progress percentage
        progress = (segment_end / self.total_duration) * 100

        # Calculate ETA (only update every second to avoid spam)
        if current_time - self.last_progress_time >= 1.0:
            elapsed = current_time - self.start_time
            if progress > 0:
                estimated_total = elapsed / (progress / 100)
                remaining = estimated_total - elapsed
                eta_str = str(datetime.timedelta(seconds=int(remaining)))

                # Calculate processing speed
                speed = segment_end / elapsed if elapsed > 0 else 0

                self.write(
                    f"Progress: {progress:.1f}% | "
                    f"Elapsed: {str(datetime.timedelta(seconds=int(elapsed)))} | "
                    f"ETA: {eta_str} | "
                    f"Speed: {speed:.1f}x real-time"
                )

            self.last_progress_time = current_time


def transcribe_audio(
    audio_file: str,
    model_name: str,
    srt_file: str = "file.srt",
    language: Optional[str] = None,
    device: str = "cpu",
    compute_type: str = "int8",
    cpu_threads: Optional[int] = None,
    write: Callable = print,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    start_force: bool = False,
    temperature: float = 0.0,
    merge_lines: bool = False,
    keep_labels: bool = False,
    sound_events: bool = False,
    audio_analysis: bool = False,
    gpu_layers: Optional[int] = None,
    # Parameters for compatibility; ignored for API
    vad_filter: bool = False,
    vad_params: Optional[Dict[str, Any]] = None,
    mpv_ipc_reload: Optional[Callable] = None,
    on_srt_created: Optional[Callable[[str, str], None]] = None,
    show_segments: bool = False,
    source_info: Optional[Dict[str, Any]] = None,
    keep_unfinished: bool = False,
    mpv_auto: bool = False,
    mpv_socket: str = "/tmp/mpvsocket",
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    num_speakers: Optional[int] = None,
    media_source: Optional[str] = None,
    diarize_engine: Optional[str] = None,
    vad_engine: Optional[str] = None,
    vad_params_extra: Optional[Dict[str, str]] = None,
    stage_models: Optional[Dict[str, str]] = None,
    **kwargs,
) -> bool:
    """
    Transcribe audio file and generate SRT subtitles with helper files.
    Creates helper files for both in-progress and completed transcriptions.
    Supports local (faster-whisper) and adapter-based (all prefixed) models.
    """
    original = srt_file
    temp_srt = srt_file.replace(".srt", ".unfinished.srt")

    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(temp_srt) or ".", exist_ok=True)

    # Check if this is a prefixed (adapter-based) model
    is_remote, provider, stripped_model = is_api_model(model_name)

    if is_remote:
        write(f"Using {provider} adapter for transcription with model {model_name}")
        audio_to_transcribe = audio_file
        start_offset_seconds = 0.0

        # --- TWO-PASS TRANSCRIPTION for --start without --start-force ---
        if start_time and not start_force:
            write("Two-pass transcription: start_time given without --start-force")
            start_seconds = parse_time_to_seconds(start_time)
            if start_seconds is not None and start_seconds > 0:
                return _two_pass_transcribe_adapter(
                    audio_file=audio_file,
                    model_name=model_name,
                    srt_file=srt_file,
                    language=language,
                    device=device,
                    compute_type=compute_type,
                    cpu_threads=cpu_threads,
                    write=write,
                    start_time=start_time,
                    end_time=end_time,
                    start_offset_seconds=start_seconds,
                    temperature=temperature,
                    merge_lines=merge_lines,
                    keep_labels=keep_labels,
                    sound_events=sound_events,
                    audio_analysis=audio_analysis,
                    gpu_layers=gpu_layers,
                    vad_filter=vad_filter,
                    vad_params=vad_params,
                    mpv_ipc_reload=mpv_ipc_reload,
                    on_srt_created=on_srt_created,
                    show_segments=show_segments,
                    source_info=source_info,
                    mpv_auto=mpv_auto,
                    mpv_socket=mpv_socket,
                    media_source=media_source,
                    min_speakers=min_speakers,
                    max_speakers=max_speakers,
                    num_speakers=num_speakers,
                    diarize_engine=diarize_engine,
                    vad_engine=vad_engine,
                    vad_params_extra=vad_params_extra,
                    **kwargs,
                )

        if start_time or end_time:
            # Same guard as the local path: an empty window must fail with a
            # readable message, not as a decoder crash on a 0-byte file.
            window_len = _audio_window_duration(audio_file, start_time, end_time)
            if window_len is not None and window_len <= 0.1:
                raise UnusableWindowError(
                    f"--start {start_time or '0'}"
                    + (f" --end {end_time}" if end_time else "")
                    + f" is outside {os.path.basename(audio_file)} "
                    f"({_format_duration(audio_file)} long) — nothing to transcribe"
                )

            trimmed_audio_path = os.path.splitext(audio_file)[0] + ".trimmed.m4a"
            ffmpeg_cmd = ["ffmpeg", "-y"]

            if start_time:
                if ":" in str(start_time):
                    parts = str(start_time).split(":")
                    if len(parts) == 3:
                        start_offset_seconds = (
                            int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
                        )
                    elif len(parts) == 2:
                        start_offset_seconds = int(parts[0]) * 60 + float(parts[1])
                    else:
                        start_offset_seconds = 0
                        write(
                            f"Warning: Invalid start_time format '{start_time}', expected HH:MM:SS or MM:SS"
                        )
                    ffmpeg_cmd.extend(["-ss", str(start_time)])
                else:
                    start_offset_seconds = float(start_time)
                    ffmpeg_cmd.extend(
                        ["-ss", str(datetime.timedelta(seconds=start_offset_seconds))]
                    )

                ffmpeg_cmd.extend(["-i", audio_file])

            if end_time:
                if ":" in str(end_time):
                    parts = str(end_time).split(":")
                    if len(parts) == 3:
                        end_seconds = (
                            int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
                        )
                    elif len(parts) == 2:
                        end_seconds = int(parts[0]) * 60 + float(parts[1])
                    else:
                        end_seconds = 0
                        write(
                            f"Warning: Invalid end_time format '{end_time}', expected HH:MM:SS or MM:SS"
                        )
                else:
                    end_seconds = float(end_time)
                if start_time:
                    duration = end_seconds - start_offset_seconds
                else:
                    duration = end_seconds
                ffmpeg_cmd.extend(["-t", str(datetime.timedelta(seconds=duration))])

            ffmpeg_cmd.extend(
                [
                    "-vn",
                    "-acodec",
                    "aac",
                    "-b:a",
                    "128k",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    trimmed_audio_path,
                ]
            )
            write(
                f"Cutting audio from {start_time or 'start'} to {end_time or 'end'}..."
            )
            result = subprocess.run(
                ffmpeg_cmd, capture_output=True, text=True, check=False
            )
            if result.returncode == 0:
                audio_to_transcribe = trimmed_audio_path
                write(f"Created trimmed audio: {trimmed_audio_path}")
            else:
                write(
                    f"Warning: FFmpeg trimming failed: {result.stderr}, using original file"
                )
                start_offset_seconds = 0.0

        try:
            return _transcribe_with_adapter(
                audio_file=audio_to_transcribe,
                model_name=model_name,
                srt_file=srt_file,
                language=language,
                start_offset_seconds=start_offset_seconds,
                temperature=temperature,
                write=write,
                device=device,
                compute_type=compute_type,
                cpu_threads=cpu_threads,
                vad_filter=vad_filter,
                vad_params=vad_params,
                mpv_ipc_reload=mpv_ipc_reload,
                on_srt_created=on_srt_created,
                show_segments=show_segments,
                source_info=source_info,
                keep_unfinished=keep_unfinished,
                mpv_auto=mpv_auto,
                mpv_socket=mpv_socket,
                media_source=media_source,
                diarize_engine=diarize_engine,
                vad_engine=vad_engine,
                vad_params_extra=vad_params_extra,
                whisperx_vad=kwargs.pop("whisperx_vad", True),
                min_word_confidence=kwargs.pop("min_word_confidence", 0.4),
                furigana=kwargs.pop("furigana", False),
                diarize=kwargs.pop("diarize", False),
                hf_token=kwargs.pop("hf_token", None),
                # `stage_models` is a named parameter of transcribe_audio,
                # so it is already bound here and popping it from kwargs
                # would hand over None.
                stage_models=stage_models,
                # These are named parameters of transcribe_audio, so they
                # are NOT in **kwargs — read them directly.
                min_speakers=min_speakers,
                max_speakers=max_speakers,
                num_speakers=num_speakers,
            )
        except LoopDetectedError as e:
            write(
                f"Loop detected at {e.timestamp:.1f}s — partial SRT saved. Try a different model."
            )
            return False
        finally:
            if audio_to_transcribe != audio_file and os.path.exists(
                audio_to_transcribe
            ):
                try:
                    os.remove(audio_to_transcribe)
                except Exception as e:
                    write(f"Warning: Could not remove trimmed audio file: {e}")

    # Local transcription with faster-whisper (subprocess-based for bare model names)
    if device == "cuda":
        try:
            import torch

            if not torch.cuda.is_available():
                device = "cpu"
                compute_type = "int8"
                print("CUDA not available, falling back to CPU")
        except ImportError:
            device = "cpu"
            compute_type = "int8"
            print("PyTorch not available, falling back to CPU")

    try:
        # Get audio duration for progress tracking
        try:
            import subprocess

            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    audio_file,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            total_duration = (
                float(result.stdout.strip()) if result.stdout.strip() else 0
            )
        except Exception:
            total_duration = 0

        # Initialize model with specified CPU threads
        import faster_whisper

        from adapters.faster_whisper_adapter import _resolve_fw_model

        whisper_model = faster_whisper.WhisperModel(
            _resolve_fw_model(model_name),
            device=device,
            compute_type=compute_type,
            device_index=0,
            cpu_threads=cpu_threads if cpu_threads else os.cpu_count(),
        )

        # Initialize progress tracker
        progress = (
            ProgressTracker(total_duration, write) if total_duration > 0 else None
        )

        write(
            f"Starting transcription (duration: {str(datetime.timedelta(seconds=int(total_duration))) if total_duration else 'unknown'})"
        )

        # Check if using distil-whisper model (needs special parameters)
        is_distil = "distil" in model_name.lower()

        # Distil-whisper models need special parameters for best performance
        transcribe_params = {
            "language": language,
            "vad_filter": vad_filter,
        }

        # Add distil-specific parameters
        if is_distil:
            transcribe_params.update(
                {
                    "condition_on_previous_text": False,  # Critical for distil models!
                    "max_new_tokens": 128,
                    "beam_size": 5,
                }
            )
            write(f"Using distil-whisper optimized parameters")

        # Process in smaller chunks with progress tracking
        result_segments, info = whisper_model.transcribe(
            audio_file, **transcribe_params
        )

        # Speaker turns are computed before the cue loop so the labels can
        # ride on every written cue: the SRT streamed to the player shows
        # who is speaking, not just what was said. The turns cover the
        # window actually being transcribed, so a --start/--end run labels
        # its own slice rather than the whole source.
        speaker_turns = _speaker_turns_for(
            audio_file,
            diarize_engine,
            num_speakers,
            min_speakers,
            max_speakers,
            write,
        )

        # Stream segments with real-time loop/hallucination detection
        loop_window = []
        loop_consecutive_required = 10
        loop_threshold_seconds = 10.0
        loop_detected = False
        loop_timestamp = 0.0
        segments_list = []
        compression_fail_streak = 0
        compression_fail_first_ts = 0.0
        compression_fail_max = 20

        dup_guard = _DuplicateRunGuard()
        with open(temp_srt, "w", encoding="utf-8") as srt:
            srt.write(f"1\n00:00:00,000 --> 00:00:00,000\n")
            srt.write(f"TRANSCRIPTION METADATA\n")
            srt.write(f"Model: {model_name}\n")
            srt.write(f"Date: {datetime.datetime.now().isoformat()}\n")
            srt.write(f"Source: {os.path.basename(audio_file)}\n")
            srt.write(
                f"Duration: {str(datetime.timedelta(seconds=int(total_duration))) if total_duration else 'unknown'}\n"
            )
            srt.write(f"Language: {language or 'auto-detect'}\n")
            srt.write(f"Device: {device}\n")
            srt.write(f"Compute: {compute_type}\n")
            if vad_filter:
                srt.write(f"VAD: enabled\n")
            if temperature:
                srt.write(f"Temperature: {temperature}\n")
            if cpu_threads:
                srt.write(f"CPU Threads: {cpu_threads}\n")
            srt.write(f"\n")
            srt.flush()

            # Publish the in-progress subtitle before the first cue
            # exists, so the api can serve the growing file while the
            # model is still transcribing.
            if on_srt_created:
                try:
                    on_srt_created(srt_file, temp_srt)
                except Exception as e:
                    write(f"Warning: on_srt_created callback failed: {e}")

            seg_idx = 0
            for segment in result_segments:
                # Non-speech markers ([MUSIC], [BLANK_AUDIO], ...) are dropped
                # by default: they are not dialogue and would flood the file on
                # a music-heavy video. --labels keeps them, which is what a
                # user transcribing a half-instrumental video wants so the
                # player shows where the music is.
                if not keep_labels and is_non_speech_label(segment.text):
                    continue

                # Track compression ratio failures from faster-whisper segments
                if (
                    hasattr(segment, "compression_ratio")
                    and segment.compression_ratio > 2.4
                ):
                    if compression_fail_streak == 0:
                        compression_fail_first_ts = segment.start
                    compression_fail_streak += 1
                else:
                    compression_fail_streak = 0

                # Apply garbage filter per-segment before writing
                if is_garbage(segment):
                    continue

                # Consecutive-duplicate guard: whisper echoing one line
                # over music/silence (a whole OP of 「次回予告」) must not
                # reach the file. Repeats are never written; once a run
                # hits the threshold its cues are truncated out and the
                # text is banned until different speech arrives, so real
                # dialogue after the hallucinated section is kept.
                text_stripped = segment.text.strip()
                if (
                    segments_list
                    and text_stripped == segments_list[-1].text.strip()
                ):
                    segments_list[-1].end = segment.end

                dup_guard.start_cue(srt.tell())
                guard_action = dup_guard.feed(text_stripped)
                if guard_action == "truncate":
                    try:
                        srt.seek(dup_guard.start_offset)
                        srt.truncate()
                        write(
                            f"Hallucination guard: dropped {dup_guard.count} "
                            f"identical '{text_stripped[:30]}' cues"
                        )
                    except (OSError, ValueError) as trim_err:
                        write(f"Warning: duplicate-run trim failed: {trim_err}")
                if guard_action != "write":
                    continue

                segments_list.append(segment)
                seg_idx = len(segments_list)

                # Real-time loop detection
                text_normalized = segment.text.strip().lower()
                repeats = count_phrase_repeats(segment.text)
                if repeats >= 8:
                    loop_detected = True
                    loop_timestamp = segment.start
                    write(
                        f"Segment hallucination: phrase repeated {repeats}x "
                        f"at {segment.start:.1f}s"
                    )
                    break
                if text_normalized and not is_non_speech_label(segment.text):
                    loop_window.append((text_normalized, segment.end))
                    while len(loop_window) > loop_consecutive_required * 2:
                        loop_window.pop(0)
                    loop_timestamp = detect_segment_loop(loop_window)
                    if loop_timestamp is not None:
                        loop_detected = True
                        write(
                            f"Loop detected: '{text_normalized[:40]}' "
                            f"from {loop_timestamp:.1f}s"
                        )
                        break

                # Also detect via compression ratio streak
                if compression_fail_streak >= compression_fail_max:
                    loop_detected = True
                    loop_timestamp = compression_fail_first_ts
                    write(
                        f"Hallucination detected: {compression_fail_streak} consecutive compression ratio failures starting from {compression_fail_first_ts:.1f}s"
                    )
                    break

                start_ts = format_timestamp(segment.start)
                end_ts = format_timestamp(segment.end)
                if speaker_turns:
                    # The turns are in the transcribed window's own time
                    # base, so they are matched before the window offset is
                    # added to the cue.
                    diarize.assign_speakers([segment], speaker_turns)
                srt.write(f"{seg_idx}\n")
                srt.write(f"{start_ts} --> {end_ts}\n")
                srt.write(f"{segment.text}\n\n")
                srt.flush()
                if show_segments:
                    log_segment_line(write, start_ts, segment.text)

                if progress:
                    progress.update(segment.start, segment.end)

        write(f"Transcribed {len(segments_list)} segments, processing...")

        if loop_detected:
            write(
                f"Loop/hallucination detected at {loop_timestamp:.1f}s — trimming SRT to that point"
            )
            _trim_srt_to_timestamp(temp_srt, loop_timestamp)
            segments_list = [s for s in segments_list if s.end <= loop_timestamp]
            # Save partial SRT before raising
            if os.path.exists(temp_srt):
                os.makedirs(os.path.dirname(original) or ".", exist_ok=True)
                if os.path.exists(original):
                    os.remove(original)
                os.rename(temp_srt, original)
                make_files(original)
            raise LoopDetectedError(
                loop_timestamp,
                f"Loop/hallucination detected at {loop_timestamp:.1f}s during local transcription with {model_name}",
            )

        # Final progress update
        if progress:
            elapsed = time.time() - progress.start_time
            speed = total_duration / elapsed if elapsed > 0 else 0
            write(
                f"Transcription completed in {str(datetime.timedelta(seconds=int(elapsed)))} ({speed:.1f}x real-time)"
            )

        # Only proceed if the temporary file was created successfully
        if os.path.exists(temp_srt):
            # Create directory for the final file if it doesn't exist
            os.makedirs(os.path.dirname(original) or ".", exist_ok=True)

            # Remove the old file if it exists
            if os.path.exists(original):
                os.remove(original)

            # The in-progress placeholder is only useful while transcribing.
            strip_leading_metadata(temp_srt, write=write)

            # Rename the temporary file to the final name
            os.rename(temp_srt, original)

            # The punctuation stage runs on the finished subtitle, after
            # the metadata block is stripped: the model restores the text,
            # not the header.
            _apply_punctuation_stage(original, stage_models, write)

            # Create JSON metadata file
            try:
                metadata_file = app_meta.write_metadata(
                    original,
                    {
                        "model": model_name,
                        "source_file": os.path.basename(audio_file),
                        "duration_seconds": total_duration or None,
                        "duration_formatted": str(
                            datetime.timedelta(seconds=int(total_duration))
                        )
                        if total_duration
                        else None,
                        "language": effective_language(language, model_name),
                        "device": device,
                        "compute_type": compute_type,
                        "cpu_threads": cpu_threads,
                        "vad_enabled": vad_filter,
                        "vad_params": vad_params,
                        "temperature": temperature,
                        "merge_lines": merge_lines,
                "keep_labels": keep_labels,
                "sound_events": sound_events,
                "gpu_layers": gpu_layers,
                        "time_range": {"start": start_time, "end": end_time}
                        if start_time or end_time
                        else None,
                        "segments_count": len(segments_list),
                    },
                    source_info=source_info,
                )
                write(f"Metadata saved to: {metadata_file}")
            except Exception as e:
                write(f"Warning: Could not create metadata file: {e}")

        cleanup_unfinished(original)

        return True

    except RuntimeError as e:
        if "CUDA" in str(e) or "cuDNN" in str(e):
            print("CUDA/cuDNN error detected, falling back to CPU...")
            return transcribe_audio(
                audio_file=audio_file,
                model_name=model_name,
                srt_file=srt_file,
                language=language,
                device="cpu",
                compute_type=compute_type,
                keep_unfinished=keep_unfinished,
                cpu_threads=cpu_threads,
                write=write,
                start_time=start_time,
                end_time=end_time,
                temperature=temperature,
                merge_lines=merge_lines,
            keep_labels=keep_labels,
            sound_events=sound_events,
            audio_analysis=audio_analysis,
            gpu_layers=gpu_layers,
                vad_filter=vad_filter,
                vad_params=vad_params,
                mpv_ipc_reload=mpv_ipc_reload,
                show_segments=show_segments,
                source_info=source_info,
            )
        else:
            print(f"Error during transcription: {e}", file=sys.stderr)
            if os.path.exists(temp_srt):
                os.remove(temp_srt)
            return False

    except LoopDetectedError as e:
        write(
            f"Loop/hallucination detected at {e.timestamp:.1f}s — partial SRT saved up to loop point."
        )
        make_files(original)
        return False


def format_timestamp(timestamp):
    """
    Formats a timestamp in seconds to the HH:MM:SS,mmm format for SRT.

    Args:
        timestamp (float): The timestamp in seconds.

    Returns:
        str: The formatted timestamp in SRT format.
    """
    hours = int(timestamp // 3600)
    minutes = int(timestamp % 3600 // 60)
    seconds = int(timestamp % 60)
    milliseconds = int((timestamp % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"


SEGMENT_LOG_PREFIX = "SEGMENT_LINE\t"


def log_segment_line(write, start_time: str, text: str) -> None:
    """Prints a subtitle line as soon as it is written to the SRT.

    Format mirrors the mpv SimpleHistory output: wall-clock time, media
    timestamp, then the transcribed text.
    """
    now = datetime.datetime.now().strftime("%H:%M:%S")
    media_time = start_time.replace(",", ".")
    write(f"[{now}] \N{CLOCK FACE THREE OCLOCK} {media_time}: {text.strip()}")


def parse_segment_log_line(line: str) -> Optional[Tuple[str, str]]:
    """Parses a worker SEGMENT_LINE payload into (start_time, text).

    Returns None when the line is not a segment payload.
    """
    if not line.startswith(SEGMENT_LOG_PREFIX):
        return None
    _, _, payload = line.partition("\t")
    start_time, _, text = payload.partition("\t")
    if not text:
        return None
    return start_time, text


def read_segments_from_json(json_file: str) -> List[Segment]:
    """Reads the JSON file and converts it to a list of Segment objects."""
    try:
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            return [Segment(**segment) for segment in data]
    except (IOError, json.JSONDecodeError) as e:
        print(f"Error reading JSON file: {e}", file=sys.stderr)
        return []


def write_srt(segments_file, srt):
    if os.path.exists(segments_file):
        # Read the JSON segments file to fetch transcribed segments
        segments = read_segments_from_json(segments_file)
        for i, segment in enumerate(segments, start=1):
            start_time = format_timestamp(segment.start)
            end_time = format_timestamp(segment.end)
            text = segment.text.strip()

            # Write the segment to the SRT file
            srt.write(f"{i}\n")
            srt.write(f"{start_time} --> {end_time}\n")
            srt.write(f"{text}\n\n")


def _read_srt_cues(path: str) -> List[Dict[str, Any]]:
    """The cues of a finished SRT file, as mappings with start/end/text.

    A missing or empty file yields no cues: a model that produced nothing
    contributes nothing to the merge, rather than failing the whole run.
    """
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            content = handle.read()
    except OSError:
        return []

    cues = []
    for block in _parse_srt_blocks(content):
        text = str(block.get("text", "")).strip()
        if not text or text.startswith("TRANSCRIPTION METADATA"):
            continue
        cues.append(
            {
                "start": float(block.get("start", 0.0)),
                "end": float(block.get("end", 0.0)),
                "text": text,
            }
        )
    return cues


def _write_srt_cues(
    path: str,
    cues: List[Dict[str, Any]],
    write: Callable = print,
) -> None:
    """Write cues to an SRT file, numbered from one."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for index, cue in enumerate(cues, start=1):
            start = format_timestamp(float(cue.get("start", 0.0)))
            end = format_timestamp(float(cue.get("end", 0.0)))
            handle.write(f"{index}\n")
            handle.write(f"{start} --> {end}\n")
            handle.write(f"{str(cue.get('text', '')).strip()}\n\n")
    write(f"Wrote {len(cues)} cue(s) to {path}")


def _process_multi_model(
    file: str,
    model_plan,
    srt_file: str,
    language: Optional[str] = None,
    device: str = "cpu",
    compute_type: str = "int8",
    force_device: bool = False,
    auto: bool = True,
    write: Callable = print,
    cpu_threads: Optional[int] = None,
    vad_filter: bool = False,
    vad_params: Optional[Dict[str, Any]] = None,
    diarization: bool = False,
    diarization_params: Optional[Dict[str, Any]] = None,
    temperature: float = 0,
    merge_lines: bool = False,
    keep_labels: bool = False,
    sound_events: bool = False,
    audio_analysis: bool = False,
    gpu_layers: Optional[int] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    mpv_ipc_reload: Optional[Callable] = None,
    on_srt_created: Optional[Callable[[str, str], None]] = None,
    mpv_auto: bool = False,
    mpv_socket: str = "/tmp/mpvsocket",
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    num_speakers: Optional[int] = None,
    media_source: Optional[str] = None,
    show_segments: bool = False,
    source_info: Optional[Dict[str, Any]] = None,
    keep_unfinished: bool = False,
    whisperx_vad: bool = True,
    min_word_confidence: float = 0.4,
    furigana: bool = False,
    diarize: bool = False,
    hf_token: Optional[str] = None,
    diarize_engine: Optional[str] = None,
    vad_engine: Optional[str] = None,
    vad_params_extra: Optional[Dict[str, str]] = None,
    stage_models: Optional[Dict[str, str]] = None,
) -> bool:
    """Run several ASR models over the same audio and combine their cues.

    Each model writes its own subtitle next to the target file, so a run
    that dies half-way still has every model's work on disk. The strategy
    decides what the combined subtitle is:

    - ``first``: the first model that succeeds wins, and the others are
      not run at all. This is the cheap path, and the one that matches
      the pipeline's existing behaviour when a model fails.
    - ``best``: every model runs and the one with the best score wins.
    - ``merge``: every model runs and their cues are combined, each
      stretch of audio coming from the model that produced the most text
      there.
    """
    import model_plan as _plan_module

    models = list(getattr(model_plan, "asr_models", []) or [])
    strategy = getattr(model_plan, "strategy", "first") or "first"
    if not models:
        return False

    work_dir = tempfile.mkdtemp(prefix="whisper_multi_")
    results: List[Tuple[str, str]] = []  # (model, srt path)

    def run_one(model: str, index: int) -> Optional[str]:
        """Transcribe with one model into its own SRT; return the path."""
        target = os.path.join(work_dir, f"model_{index}.srt")
        write(f"--- Model {index + 1}/{len(models)}: {model} ---")
        ok = process_create(
            file=file,
            model_name=model,
            srt_file=target,
            language=language,
            device=device,
            compute_type=compute_type,
            force_device=force_device,
            auto=auto,
            write=write,
            cpu_threads=cpu_threads,
            vad_filter=vad_filter,
            vad_params=vad_params,
            diarization=diarization,
            diarization_params=diarization_params,
            temperature=temperature,
            merge_lines=merge_lines,
            keep_labels=keep_labels,
            sound_events=sound_events,
            audio_analysis=audio_analysis,
            gpu_layers=gpu_layers,
            start_time=start_time,
            end_time=end_time,
            mpv_ipc_reload=mpv_ipc_reload,
            on_srt_created=None,
            mpv_auto=False,
            mpv_socket=mpv_socket,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            num_speakers=num_speakers,
            media_source=media_source,
            show_segments=show_segments,
            source_info=source_info,
            keep_unfinished=keep_unfinished,
            whisperx_vad=whisperx_vad,
            min_word_confidence=min_word_confidence,
            furigana=furigana,
            diarize=diarize,
            hf_token=hf_token,
            diarize_engine=diarize_engine,
            vad_engine=vad_engine,
            vad_params_extra=vad_params_extra,
            stage_models=stage_models,
            # The plan drives the stages; a single-model run must not
            # recurse back into the multi-model path.
            model_plan=None,
        )
        if not ok:
            write(f"Model {model} failed")
            return None
        return target

    try:
        if strategy == "first":
            # Stop at the first model that works: the others would only
            # cost time, and the result is the same file shape.
            for index, model in enumerate(models):
                path = run_one(model, index)
                if path:
                    results.append((model, path))
                    break
            if not results:
                write("No model produced a transcript")
                return False
            cues = _read_srt_cues(results[0][1])
        else:
            for index, model in enumerate(models):
                path = run_one(model, index)
                if path:
                    results.append((model, path))

            if not results:
                write("No model produced a transcript")
                return False

            transcripts = [
                (model, _read_srt_cues(path)) for model, path in results
            ]
            transcripts = [
                (model, cues) for model, cues in transcripts if cues
            ]
            if not transcripts:
                write("No model produced any cues")
                return False

            if strategy == "merge":
                cues = _plan_module.merge_cues(transcripts, write=write)
            else:  # "best"
                scored = []
                for model, model_cues in transcripts:
                    score = _score_cues(model_cues)
                    scored.append((score, model, model_cues))
                # The highest score wins; a tie keeps the earlier model,
                # which is the one the user listed first.
                scored.sort(key=lambda item: item[0], reverse=True)
                score, model, cues = scored[0]
                write(
                    f"Best model: {model} (score {score:.1f}, "
                    f"{len(cues)} cue(s))"
                )

        if not cues:
            write("The combined transcript is empty")
            return False

        _write_srt_cues(srt_file, cues, write=write)
        return True
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _score_cues(cues: List[Dict[str, Any]]) -> float:
    """A rough quality score for one model's transcript.

    Rewards words and covered time, and punishes a transcript that repeats
    itself: a model that hallucinates the same line over and over covers a
    lot of time with very little real content.
    """
    if not cues:
        return 0.0

    words = 0
    covered = 0.0
    for cue in cues:
        text = str(cue.get("text", "")).strip()
        words += len(text.split())
        start = float(cue.get("start", 0.0))
        end = float(cue.get("end", start))
        covered += max(0.0, end - start)

    unique = len({str(c.get("text", "")).strip() for c in cues})
    repetition_penalty = unique / len(cues)
    return (words * repetition_penalty) + (covered * 0.1)


def process_create(
    file: str,
    model_name: str,
    srt_file: str = "none",
    segments_file: str = "segments.json",
    language: Optional[str] = None,
    device: str = "cpu",
    compute_type: str = "int8",
    force_device: bool = False,
    auto: bool = True,
    write: Callable = print,
    cpu_threads: Optional[int] = None,
    vad_filter: bool = False,
    vad_params: Optional[Dict[str, Any]] = None,
    diarization: bool = False,
    diarization_params: Optional[Dict[str, Any]] = None,
    temperature: float = 0,
    merge_lines: bool = False,
    keep_labels: bool = False,
    sound_events: bool = False,
    audio_analysis: bool = False,
    gpu_layers: Optional[int] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    start_force: bool = False,
    mpv_ipc_reload: Optional[Callable] = None,
    on_srt_created: Optional[Callable[[str, str], None]] = None,
    mpv_auto: bool = False,
    mpv_socket: str = "/tmp/mpvsocket",
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    num_speakers: Optional[int] = None,
    media_source: Optional[str] = None,
    show_segments: bool = False,
    source_info: Optional[Dict[str, Any]] = None,
    keep_unfinished: bool = False,
    whisperx_vad: bool = True,
    min_word_confidence: float = 0.4,
    furigana: bool = False,
    diarize: bool = False,
    hf_token: Optional[str] = None,
    diarize_engine: Optional[str] = None,
    vad_engine: Optional[str] = None,
    vad_params_extra: Optional[Dict[str, str]] = None,
    stage_models: Optional[Dict[str, str]] = None,
    model_plan=None,
) -> bool:
    """Creates a new process to retry the transcription. Routes prefixed models through adapters."""
    if language == "none":
        language = None
    if file is None:
        raise ValueError(
            "The 'file' argument cannot be None. Please provide a valid file path."
        )

    # A plan naming several ASR models runs each of them and combines
    # their cues. A plan naming one is the plain path below, unchanged.
    if model_plan is not None:
        plan_models = list(getattr(model_plan, "asr_models", []) or [])
        if len(plan_models) > 1:
            return _process_multi_model(
                file=file,
                model_plan=model_plan,
                srt_file=srt_file,
                language=language,
                device=device,
                compute_type=compute_type,
                force_device=force_device,
                auto=auto,
                write=write,
                cpu_threads=cpu_threads,
                vad_filter=vad_filter,
                vad_params=vad_params,
                diarization=diarization,
                diarization_params=diarization_params,
                temperature=temperature,
                merge_lines=merge_lines,
                keep_labels=keep_labels,
                sound_events=sound_events,
                audio_analysis=audio_analysis,
                gpu_layers=gpu_layers,
                start_time=start_time,
                end_time=end_time,
                mpv_ipc_reload=mpv_ipc_reload,
                on_srt_created=on_srt_created,
                mpv_auto=mpv_auto,
                mpv_socket=mpv_socket,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
                num_speakers=num_speakers,
                media_source=media_source,
                show_segments=show_segments,
                source_info=source_info,
                keep_unfinished=keep_unfinished,
                whisperx_vad=whisperx_vad,
                min_word_confidence=min_word_confidence,
                furigana=furigana,
                diarize=diarize,
                hf_token=hf_token,
                diarize_engine=diarize_engine,
                vad_engine=vad_engine,
                vad_params_extra=vad_params_extra,
                stage_models=stage_models,
            )
        if plan_models:
            model_name = plan_models[0]

    # Check for prefixed (adapter-based) models - route through adapter system
    is_remote, provider, _ = is_api_model(model_name)
    if is_remote:
        write(f"Using {provider} adapter for transcription (bypassing subprocess)")
        return transcribe_audio(
            audio_file=file,
            model_name=model_name,
            srt_file=srt_file,
            language=language,
            device="cpu",
            compute_type="int8",
            keep_unfinished=keep_unfinished,
            cpu_threads=cpu_threads,
            write=write,
            start_time=start_time,
            end_time=end_time,
            start_force=start_force,
            temperature=temperature,
            merge_lines=merge_lines,
            keep_labels=keep_labels,
            sound_events=sound_events,
            audio_analysis=audio_analysis,
            gpu_layers=gpu_layers,
            vad_filter=vad_filter,
            vad_params=vad_params,
            mpv_ipc_reload=mpv_ipc_reload,
            on_srt_created=on_srt_created,
            show_segments=show_segments,
            source_info=source_info,
            mpv_auto=mpv_auto,
            mpv_socket=mpv_socket,
            media_source=media_source,
            whisperx_vad=whisperx_vad,
            min_word_confidence=min_word_confidence,
            furigana=furigana,
            diarize=diarize,
            hf_token=hf_token,
            diarize_engine=diarize_engine,
            vad_engine=vad_engine,
            vad_params_extra=vad_params_extra,
            stage_models=stage_models,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            num_speakers=num_speakers,
        )

    # Only switch to CPU if not forcing device
    if not force_device and device == "cpu":
        device = "cpu"
        compute_type = "int8"
        write(f"Falling back to CPU and int8")
    model_names = _model_module.MODEL_NAMES

    if device == "cuda" and auto:
        chooser = WhisperModelChooser()
        best = chooser.choose_best_model(english_only="en" in model_name)
        if best is None:
            # No GPU (or nvidia-smi died -- Ctrl+C does that mid-query) and
            # no model fits: keep the caller's model and fall through to the
            # CPU rung below rather than subscripting None.
            write("No model fits the available GPU; using the requested model")
            device = "cpu"
            compute_type = "int8"
        else:
            model_name = best["model"]
            compute_type = best["compute_type"]
        write(f"Selected model: {model_name} {compute_type}")
    compute_type = "int8"
    if not model_name in model_names:
        model_name = _model_module.getName(model_name)
    write(f"Transcribe Model name: {model_name}")
    if model_name in model_names:
        i = model_names.index(model_name)

        # Try with original settings first. Keyword arguments throughout: the
        # positional form put media_source into min_speakers (the speaker
        # bounds sit ahead of it) and silently dropped the rest.
        success = try_transcribe(
            file=file,
            current_model=model_name,
            srt_file=srt_file,
            language=language,
            device=device,
            compute_type=compute_type,
            force_device=force_device,
            write=write,
            cpu_threads=cpu_threads,
            vad_filter=vad_filter,
            vad_params=vad_params,
            diarization=diarization,
            diarization_params=diarization_params,
            temperature=temperature,
            merge_lines=merge_lines,
            keep_labels=keep_labels,
            sound_events=sound_events,
            audio_analysis=audio_analysis,
            gpu_layers=gpu_layers,
            start_time=start_time,
            end_time=end_time,
            start_force=start_force,
            mpv_auto=mpv_auto,
            mpv_socket=mpv_socket,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            num_speakers=num_speakers,
            media_source=media_source,
            mpv_ipc_reload=mpv_ipc_reload,
            show_segments=show_segments,
            source_info=source_info,
            keep_unfinished=keep_unfinished,
            diarize_engine=diarize_engine,
            stage_models=stage_models,
        )
        if success:
            return True

        # A substantial partial survives every rung below: changing models
        # invalidates the resume metadata and truncates the subtitle to zero,
        # throwing away hours of work for a retry that repeats the same
        # hallucination loop. When most of the file is already transcribed
        # there is nothing for a smaller model to salvage.
        kept = _partial_progress(srt_file)
        if kept is not None:
            coverage = _partial_coverage(srt_file, file, start_time, end_time)
            if coverage is not None and coverage >= _PARTIAL_KEEP_COVERAGE:
                write(kept)
                return _adopt_partial_after_loop(
                    srt_file, file, start_time, end_time, write, keep_unfinished
                )
            if coverage is not None:
                write(
                    f"Partial subtitle is only {coverage:.0%} transcribed; "
                    "trying a smaller model for a more complete pass"
                )
                write(kept)

        # If not forcing device and original settings fail, try smaller models
        if not force_device:
            write("Trying smaller models...")
            for j in range(i - 1, -1, -1):
                current_model = model_names[j]
                # Keyword arguments throughout: the positional form silently
                # bound media_source to min_speakers once the speaker bounds
                # were inserted ahead of it.
                success = try_transcribe(
                    file=file,
                    current_model=current_model,
                    srt_file=srt_file,
                    language=language,
                    device=device,
                    compute_type=compute_type,
                    force_device=force_device,
                    write=write,
                    cpu_threads=cpu_threads,
                    vad_filter=vad_filter,
                    vad_params=vad_params,
                    diarization=diarization,
                    diarization_params=diarization_params,
                    temperature=temperature,
                    merge_lines=merge_lines,
                    keep_labels=keep_labels,
                    sound_events=sound_events,
                    audio_analysis=audio_analysis,
                    gpu_layers=gpu_layers,
                    start_time=start_time,
                    end_time=end_time,
                    start_force=start_force,
                    mpv_auto=mpv_auto,
                    mpv_socket=mpv_socket,
                    min_speakers=min_speakers,
                    max_speakers=max_speakers,
                    num_speakers=num_speakers,
                    media_source=media_source,
                    show_segments=show_segments,
                    source_info=source_info,
                    keep_unfinished=keep_unfinished,
                    diarize_engine=diarize_engine,
                    stage_models=stage_models,
                )
                if success:
                    write(f"Successfully transcribed with {current_model}")
                    return True

            # Every rung above reused the same VAD settings, so a filter that
            # removed the speech could not be escaped by shrinking the model:
            # all of them inherited the same holes. Retry the originally
            # requested model with the filter off before changing hardware.
            if vad_filter:
                write(
                    "Retrying without the VAD filter "
                    "(it may have dropped speech)..."
                )
                if try_transcribe(
                    file=file,
                    current_model=model_name,
                    srt_file=srt_file,
                    language=language,
                    device=device,
                    compute_type=compute_type,
                    force_device=force_device,
                    write=write,
                    cpu_threads=cpu_threads,
                    vad_filter=False,
                    vad_params=None,
                    diarization=diarization,
                    diarization_params=diarization_params,
                    temperature=temperature,
                    merge_lines=merge_lines,
                    keep_labels=keep_labels,
                    sound_events=sound_events,
                    audio_analysis=audio_analysis,
                    gpu_layers=gpu_layers,
                    start_time=start_time,
                    end_time=end_time,
                    start_force=start_force,
                    mpv_auto=mpv_auto,
                    mpv_socket=mpv_socket,
                    min_speakers=min_speakers,
                    max_speakers=max_speakers,
                    num_speakers=num_speakers,
                    media_source=media_source,
                    show_segments=show_segments,
                    source_info=source_info,
                    keep_unfinished=keep_unfinished,
                    diarize_engine=diarize_engine,
                    stage_models=stage_models,
                ):
                    write("Successfully transcribed with the VAD filter disabled")
                    return True

            if device == "cuda":
                write("All GPU models failed, falling back to CPU...")
                return try_transcribe(
                    file=file,
                    current_model="medium.en" if "en" in model_name else "large-v3",
                    srt_file=srt_file,
                    language=language,
                    device="cpu",
                    compute_type="int8",
                    force_device=False,
                    write=write,
                    cpu_threads=cpu_threads,
                    vad_filter=vad_filter,
                    vad_params=vad_params,
                    diarization=diarization,
                    diarization_params=diarization_params,
                    temperature=temperature,
                    merge_lines=merge_lines,
                    keep_labels=keep_labels,
                    sound_events=sound_events,
                    audio_analysis=audio_analysis,
                    gpu_layers=gpu_layers,
                    start_time=start_time,
                    end_time=end_time,
                    start_force=start_force,
                    mpv_auto=mpv_auto,
                    mpv_socket=mpv_socket,
                    min_speakers=min_speakers,
                    max_speakers=max_speakers,
                    num_speakers=num_speakers,
                    media_source=media_source,
                    show_segments=show_segments,
                    source_info=source_info,
                    keep_unfinished=keep_unfinished,
                    diarize_engine=diarize_engine,
                    stage_models=stage_models,
                )
    else:
        write("No model")
    return False


def _two_pass_transcribe(
    file: str,
    current_model: str,
    srt_file: str,
    language: Optional[str],
    device: str,
    compute_type: str,
    force_device: bool,
    write: Callable,
    cpu_threads: Optional[int] = None,
    vad_filter: bool = False,
    vad_params: Optional[Dict[str, Any]] = None,
    diarization: bool = False,
    diarization_params: Optional[Dict[str, Any]] = None,
    temperature: float = 0,
    merge_lines: bool = False,
    keep_labels: bool = False,
    sound_events: bool = False,
    audio_analysis: bool = False,
    gpu_layers: Optional[int] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    mpv_ipc_reload: Optional[Callable] = None,
    show_segments: bool = False,
    source_info: Optional[Dict[str, Any]] = None,
    diarize_engine: Optional[str] = None,
) -> bool:
    """
    Two-pass transcription for --start without --start-force:
    1. First pass: transcribe from start_time to end_time (or end of file)
       directly into srt_file. This reuses the standard flow — srt_file is a
       symlink to <name>.unfinished.srt while transcribing — so the mpv lua
       plugin sees live subtitles under the usual filename.
    2. Second pass: transcribe from 0 to start_time into a temporary
       <name>.second_pass.srt.
    3. Merge both into srt_file. Both passes already write absolute
       timestamps (the writer thread adds the start offset), so merging only
       sorts blocks by time and renumbers them sequentially.

    If either pass fails, its standard-flow partial files are kept so a
    rerun resumes where it stopped.
    """
    write(f"Two-pass transcription: first pass from {start_time} to end")

    # === FIRST PASS: from start_time to end_time (or end), into srt_file ===
    success = _transcribe_single_pass(
        file=file,
        current_model=current_model,
        srt_file=srt_file,
        language=language,
        device=device,
        compute_type=compute_type,
        force_device=force_device,
        write=write,
        cpu_threads=cpu_threads,
        vad_filter=vad_filter,
        vad_params=vad_params,
        diarization=diarization,
        diarization_params=diarization_params,
        temperature=temperature,
        merge_lines=merge_lines,
        keep_labels=keep_labels,
        sound_events=sound_events,
        audio_analysis=audio_analysis,
        gpu_layers=gpu_layers,
        start_time=start_time,
        end_time=end_time,
        mpv_ipc_reload=mpv_ipc_reload,
        show_segments=show_segments,
        source_info=source_info,
        diarize_engine=diarize_engine,
    )

    if not success:
        write("First pass transcription failed")
        return False

    write(f"Two-pass transcription: second pass from 0 to {start_time}")

    # === SECOND PASS: from 0 to start_time, into a temporary file ===
    second_pass_srt = srt_file.replace(".srt", ".second_pass.srt")

    success = _transcribe_single_pass(
        file=file,
        current_model=current_model,
        srt_file=second_pass_srt,
        language=language,
        device=device,
        compute_type=compute_type,
        force_device=force_device,
        write=write,
        cpu_threads=cpu_threads,
        vad_filter=vad_filter,
        vad_params=vad_params,
        diarization=diarization,
        diarization_params=diarization_params,
        temperature=temperature,
        merge_lines=merge_lines,
        keep_labels=keep_labels,
        sound_events=sound_events,
        audio_analysis=audio_analysis,
        gpu_layers=gpu_layers,
        start_time=None,  # Start from beginning
        end_time=start_time,  # End at start_time
        mpv_ipc_reload=mpv_ipc_reload,
        show_segments=show_segments,
        source_info=source_info,
        diarize_engine=diarize_engine,
    )

    if not success:
        write("Second pass transcription failed")
        return False

    # === MERGE BOTH PASSES ===
    write("Merging two-pass transcription results")
    return _merge_srt_files(
        second_pass_srt=second_pass_srt,
        first_pass_srt=srt_file,
        final_srt=srt_file,
        write=write,
        mpv_ipc_reload=mpv_ipc_reload,
        expected_duration=_audio_window_duration(file, None, end_time),
    )


def _transcribe_single_pass(
    file: str,
    current_model: str,
    srt_file: str,
    language: Optional[str],
    device: str,
    compute_type: str,
    force_device: bool,
    write: Callable,
    cpu_threads: Optional[int] = None,
    vad_filter: bool = False,
    vad_params: Optional[Dict[str, Any]] = None,
    diarization: bool = False,
    diarization_params: Optional[Dict[str, Any]] = None,
    temperature: float = 0,
    merge_lines: bool = False,
    keep_labels: bool = False,
    sound_events: bool = False,
    audio_analysis: bool = False,
    gpu_layers: Optional[int] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    mpv_ipc_reload: Optional[Callable] = None,
    show_segments: bool = False,
    source_info: Optional[Dict[str, Any]] = None,
    diarize_engine: Optional[str] = None,
) -> bool:
    """
    Transcribe a single time range and save to srt_file.
    This is a simplified version of try_transcribe for a single pass.
    """
    # For now, reuse try_transcribe with start_force=True to avoid code duplication
    return try_transcribe(
        file=file,
        current_model=current_model,
        srt_file=srt_file,
        language=language,
        device=device,
        compute_type=compute_type,
        force_device=force_device,
        write=write,
        cpu_threads=cpu_threads,
        vad_filter=vad_filter,
        vad_params=vad_params,
        diarization=diarization,
        diarization_params=diarization_params,
        temperature=temperature,
        merge_lines=merge_lines,
        start_time=start_time,
        end_time=end_time,
        start_force=True,  # Force single-pass mode
        mpv_ipc_reload=mpv_ipc_reload,
        show_segments=show_segments,
        source_info=source_info,
        diarize_engine=diarize_engine,
    )


def _parse_srt_blocks(content: str) -> List[Dict[str, Any]]:
    """Parse SRT text into blocks: {"start": float, "end": float, "text": str}.

    Tolerates missing or duplicate index lines; blocks without a timestamp
    line are skipped. The adapter metadata pseudo-block (00:00:00,000 -->
    00:00:00,000 / "TRANSCRIPTION METADATA...") parses like any other block
    and is filtered out by callers.
    """
    timestamp_re = re.compile(
        r"(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})"
    )
    blocks: List[Dict[str, Any]] = []
    for raw_block in re.split(r"\n\s*\n", content.strip()):
        lines = [line for line in raw_block.splitlines() if line.strip()]
        ts_match = None
        ts_index = -1
        for idx, line in enumerate(lines):
            match = timestamp_re.search(line)
            if match:
                ts_match = match
                ts_index = idx
                break
        if ts_match is None:
            continue
        text = "\n".join(line.strip() for line in lines[ts_index + 1 :])
        blocks.append(
            {
                "start": srt_time_to_seconds(ts_match.group(1)),
                "end": srt_time_to_seconds(ts_match.group(2)),
                "text": text,
            }
        )
    return blocks


def strip_leading_metadata(srt_path: str, write: Callable = print) -> bool:
    """Remove the in-progress metadata block from a finished subtitle.

    Transcription writes a placeholder block first: number, a zero-length
    timestamp, then lines beginning "TRANSCRIPTION METADATA". A player
    watching the unfinished file can see it is incomplete.

    Leaving it in the final file renders that placeholder as a subtitle and
    makes the numbering restart, because both the block and the first real
    cue are numbered "1". Nothing reads it back afterwards: resume state
    lives in the sibling .metadata.json and every parser skips the block, so
    it has no purpose once the file is final.

    Returns True when a block was removed.
    """
    if not srt_path or not os.path.exists(srt_path):
        return False

    try:
        with open(srt_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
    except OSError as exc:
        write(f"Warning: could not read {srt_path}: {exc}")
        return False

    blocks = content.split("\n\n")
    if not blocks:
        return False

    first = blocks[0].strip().split("\n")
    # Shape: number, zero-length timestamp, "TRANSCRIPTION METADATA", details.
    if len(first) < 3 or not first[0].strip().isdigit():
        return False
    if not first[1].strip().startswith("00:00:00,000 --> 00:00:00,000"):
        return False
    if not first[2].strip().startswith("TRANSCRIPTION METADATA"):
        return False

    remaining = "\n\n".join(blocks[1:]).lstrip("\n")
    try:
        with open(srt_path, "w", encoding="utf-8") as f:
            f.write(remaining)
    except OSError as exc:
        write(f"Warning: could not rewrite {srt_path}: {exc}")
        return False
    return True


def _is_real_subtitle_block(block: Dict[str, Any]) -> bool:
    """Filter out metadata pseudo-blocks and blocks with no text."""
    text = block.get("text", "").strip()
    if not text:
        return False
    return not text.startswith("TRANSCRIPTION METADATA")


def _cleanup_second_pass_files(second_pass_srt: str, write: Callable) -> None:
    """Remove all temporary files produced by the second pass.

    Covers both naming conventions: the local flow uses
    <base>.unfinished.srt, the adapter flow uses <srt>.unfinished. Also
    removes the pass-2 helper files, whisper log, metadata and loop-detect
    files.
    """
    base = (
        second_pass_srt[: -len(".srt")]
        if second_pass_srt.endswith(".srt")
        else second_pass_srt
    )
    candidates = [
        second_pass_srt,  # finalized pass-2 SRT
        f"{second_pass_srt}.unfinished",  # adapter in-progress file
        f"{base}.unfinished.srt",  # local in-progress file
        f"{base}.whisper.log",
        f"{base}.metadata.json",
        f"{base}.loop_detect",
        f"{base}.unfinished.loop_detect",
    ]
    for ext in (".sh", ".bat", ".htm", ".ps1", ".m3u"):
        candidates.append(f"{base}.unfinished{ext}")
        candidates.append(f"{base}{ext}")
    for path in candidates:
        try:
            if os.path.lexists(path):
                os.remove(path)
        except OSError:
            pass


def _merge_srt_files(
    second_pass_srt: str,
    first_pass_srt: str,
    final_srt: str,
    write: Callable,
    mpv_ipc_reload: Optional[Callable] = None,
    expected_duration: Optional[float] = None,
) -> bool:
    """
    Merge the two passes into one final SRT file.

    - first_pass_srt: start_time to end, absolute timestamps (the writer
      thread already added the start offset — local and adapter alike)
    - second_pass_srt: 0 to start_time, absolute timestamps

    The old version added start_offset_seconds to the first pass here,
    double-shifting subtitles that were already absolute: they landed past
    the end of the video, leaving minutes-long gaps with no lines. Now the
    blocks are only sorted by start time and renumbered sequentially, so
    the final file has no duplicate indices either. Metadata pseudo-blocks
    and empty blocks are dropped.
    """
    try:
        with open(first_pass_srt, "r", encoding="utf-8") as f:
            first_blocks = _parse_srt_blocks(f.read())
        with open(second_pass_srt, "r", encoding="utf-8") as f:
            second_blocks = _parse_srt_blocks(f.read())

        blocks = [b for b in second_blocks + first_blocks if _is_real_subtitle_block(b)]
        blocks.sort(key=lambda b: b["start"])

        with open(final_srt, "w", encoding="utf-8") as f:
            for i, block in enumerate(blocks, start=1):
                f.write(f"{i}\n")
                f.write(
                    f"{format_timestamp_srt(block['start'])} --> "
                    f"{format_timestamp_srt(block['end'])}\n"
                )
                f.write(f"{block['text']}\n\n")

        write(
            f"Merged two-pass transcription saved to {final_srt} "
            f"({len(blocks)} segments)"
        )

        report = verify_srt_file(
            final_srt, expected_duration=expected_duration, write=write
        )
        if not report["ok"]:
            write("Verification failed — not marking transcription as complete")
            return False

        _cleanup_second_pass_files(second_pass_srt, write)

        if mpv_ipc_reload is not None:
            try:
                mpv_ipc_reload()
            except Exception as e:
                write(f"MPV IPC reload failed: {e}")

        return True
    except Exception as e:
        write(f"Error merging SRT files: {e}")
        return False


def format_timestamp_srt(seconds: float) -> str:
    """Format seconds as HH:MM:SS,mmm for SRT."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _two_pass_transcribe_adapter(
    audio_file: str,
    model_name: str,
    srt_file: str,
    language: Optional[str],
    device: str,
    compute_type: str,
    cpu_threads: Optional[int] = None,
    write: Callable = print,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    start_offset_seconds: float = 0.0,
    temperature: float = 0.0,
    merge_lines: bool = False,
    keep_labels: bool = False,
    sound_events: bool = False,
    audio_analysis: bool = False,
    gpu_layers: Optional[int] = None,
    vad_filter: bool = False,
    vad_params: Optional[Dict[str, Any]] = None,
    mpv_ipc_reload: Optional[Callable] = None,
    on_srt_created: Optional[Callable[[str, str], None]] = None,
    show_segments: bool = False,
    source_info: Optional[Dict[str, Any]] = None,
    mpv_auto: bool = False,
    mpv_socket: str = "/tmp/mpvsocket",
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    num_speakers: Optional[int] = None,
    media_source: Optional[str] = None,
    diarize_engine: Optional[str] = None,
    **kwargs,
) -> bool:
    """
    Two-pass transcription for adapter models with --start without --start-force.

    1. First pass: transcribe from start_time to end_time (or end) directly
       into srt_file via the standard adapter flow (srt_file is a symlink to
       the in-progress file), so the mpv lua plugin sees live subtitles.
       The start offset is applied to the segments before writing, so the
       file already holds absolute timestamps.
    2. Second pass: transcribe from 0 to start_time into a temporary
       .second_pass.srt.
    3. Merge both into srt_file: blocks are sorted by time and renumbered.
    """
    write(f"Two-pass transcription (adapter): first pass from {start_time} to end")

    # === FIRST PASS: from start_time to end_time (or end), into srt_file ===
    success = _transcribe_single_pass_adapter(
        audio_file=audio_file,
        model_name=model_name,
        srt_file=srt_file,
        language=language,
        device=device,
        compute_type=compute_type,
        cpu_threads=cpu_threads,
        write=write,
        start_time=start_time,
        end_time=end_time,
        start_offset_seconds=start_offset_seconds,
        temperature=temperature,
        merge_lines=merge_lines,
        keep_labels=keep_labels,
        sound_events=sound_events,
        audio_analysis=audio_analysis,
        gpu_layers=gpu_layers,
        vad_filter=vad_filter,
        vad_params=vad_params,
        mpv_ipc_reload=mpv_ipc_reload,
        on_srt_created=on_srt_created,
        show_segments=show_segments,
        source_info=source_info,
        mpv_auto=mpv_auto,
        mpv_socket=mpv_socket,
        media_source=media_source,
        diarize_engine=diarize_engine,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
        num_speakers=num_speakers,
        **kwargs,
    )

    if not success:
        write("First pass transcription failed")
        return False

    write(f"Two-pass transcription (adapter): second pass from 0 to {start_time}")

    # === SECOND PASS: from 0 to start_time, into a temporary file ===
    second_pass_srt = srt_file.replace(".srt", ".second_pass.srt")

    success = _transcribe_single_pass_adapter(
        audio_file=audio_file,
        model_name=model_name,
        srt_file=second_pass_srt,
        language=language,
        device=device,
        compute_type=compute_type,
        cpu_threads=cpu_threads,
        write=write,
        start_time=None,  # Start from beginning
        end_time=start_time,  # End at start_time
        start_offset_seconds=0.0,
        temperature=temperature,
        merge_lines=merge_lines,
        vad_filter=vad_filter,
        vad_params=vad_params,
        mpv_ipc_reload=mpv_ipc_reload,
        on_srt_created=on_srt_created,
        show_segments=show_segments,
        source_info=source_info,
        diarize_engine=diarize_engine,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
        num_speakers=num_speakers,
        **kwargs,
    )

    if not success:
        write("Second pass transcription failed")
        return False

    # === MERGE BOTH PASSES ===
    write("Merging two-pass transcription results")
    return _merge_srt_files(
        second_pass_srt=second_pass_srt,
        first_pass_srt=srt_file,
        final_srt=srt_file,
        write=write,
        mpv_ipc_reload=mpv_ipc_reload,
        expected_duration=_audio_window_duration(audio_file, None, end_time),
    )


def _transcribe_single_pass_adapter(
    audio_file: str,
    model_name: str,
    srt_file: str,
    language: Optional[str],
    device: str,
    compute_type: str,
    cpu_threads: Optional[int] = None,
    write: Callable = print,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    start_offset_seconds: float = 0.0,
    temperature: float = 0.0,
    merge_lines: bool = False,
    keep_labels: bool = False,
    sound_events: bool = False,
    audio_analysis: bool = False,
    gpu_layers: Optional[int] = None,
    vad_filter: bool = False,
    vad_params: Optional[Dict[str, Any]] = None,
    mpv_ipc_reload: Optional[Callable] = None,
    on_srt_created: Optional[Callable[[str, str], None]] = None,
    show_segments: bool = False,
    source_info: Optional[Dict[str, Any]] = None,
    mpv_auto: bool = False,
    mpv_socket: str = "/tmp/mpvsocket",
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    num_speakers: Optional[int] = None,
    media_source: Optional[str] = None,
    diarize_engine: Optional[str] = None,
    **kwargs,
) -> bool:
    """
    Transcribe a single time range using adapter and save to srt_file.
    """
    # Create a temporary file for the trimmed audio if needed
    temp_audio = audio_file
    temp_audio_path = None

    if start_time or end_time:
        # Empty window (--start past the end) must fail readably; see the
        # local path for the failure this prevents.
        window_len = _audio_window_duration(audio_file, start_time, end_time)
        if window_len is not None and window_len <= 0.1:
            raise UnusableWindowError(
                f"--start {start_time or '0'}"
                + (f" --end {end_time}" if end_time else "")
                + f" is outside {os.path.basename(audio_file)} "
                f"({_format_duration(audio_file)} long) — nothing to transcribe"
            )

        temp_audio_path = (
            os.path.splitext(audio_file)[0] + f".trimmed_{os.getpid()}.m4a"
        )
        ffmpeg_cmd = ["ffmpeg", "-y"]

        start_sec = 0.0
        if start_time:
            if ":" in str(start_time):
                parts = str(start_time).split(":")
                if len(parts) == 3:
                    start_sec = (
                        int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
                    )
                elif len(parts) == 2:
                    start_sec = int(parts[0]) * 60 + float(parts[1])
                ffmpeg_cmd.extend(["-ss", str(start_time)])
            else:
                start_sec = float(start_time) * 60
                ffmpeg_cmd.extend(["-ss", str(datetime.timedelta(seconds=start_sec))])

        ffmpeg_cmd.extend(["-i", audio_file])

        if end_time:
            end_sec = 0.0
            if ":" in str(end_time):
                parts = str(end_time).split(":")
                if len(parts) == 3:
                    end_sec = (
                        int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
                    )
                elif len(parts) == 2:
                    end_sec = int(parts[0]) * 60 + float(parts[1])
            else:
                end_sec = float(end_time) * 60

            if start_time:
                duration = end_sec - start_sec
            else:
                duration = end_sec
            ffmpeg_cmd.extend(["-t", str(datetime.timedelta(seconds=duration))])

        ffmpeg_cmd.extend(
            [
                "-vn",
                "-acodec",
                "aac",
                "-b:a",
                "128k",
                "-ac",
                "1",
                "-ar",
                "16000",
                temp_audio_path,
            ]
        )

        write(f"Cutting audio for adapter pass...")
        result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True, check=False)
        if result.returncode == 0:
            temp_audio = temp_audio_path
            write(f"Created trimmed audio: {temp_audio_path}")
        else:
            write(
                f"Warning: FFmpeg trimming failed: {result.stderr}, using original file"
            )

    # Call the adapter transcription
    try:
        return _transcribe_with_adapter(
            audio_file=temp_audio,
            model_name=model_name,
            srt_file=srt_file,
            language=language,
            start_offset_seconds=start_offset_seconds,
            temperature=temperature,
            write=write,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            vad_filter=vad_filter,
            vad_params=vad_params,
            mpv_ipc_reload=mpv_ipc_reload,
            on_srt_created=on_srt_created,
            show_segments=show_segments,
            source_info=source_info,
            mpv_auto=mpv_auto,
            mpv_socket=mpv_socket,
            media_source=media_source,
            diarize_engine=diarize_engine,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            num_speakers=num_speakers,
            **kwargs,
        )
    finally:
        # Remove the trimmed audio created for this pass
        if temp_audio_path and os.path.exists(temp_audio_path):
            try:
                os.remove(temp_audio_path)
                write(f"Removed temporary trimmed audio: {temp_audio_path}")
            except OSError:
                pass


def try_transcribe(
    file: str,
    current_model: str,
    srt_file: str,
    language: str,
    device: str,
    compute_type: str,
    force_device: bool,
    write: Callable,
    cpu_threads: Optional[int] = None,
    vad_filter: bool = False,
    vad_params: Optional[Dict[str, Any]] = None,
    diarization: bool = False,
    diarization_params: Optional[Dict[str, Any]] = None,
    temperature: float = 0,
    merge_lines: bool = False,
    keep_labels: bool = False,
    sound_events: bool = False,
    audio_analysis: bool = False,
    gpu_layers: Optional[int] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    start_force: bool = False,
    mpv_auto: bool = False,
    mpv_socket: str = "/tmp/mpvsocket",
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    num_speakers: Optional[int] = None,
    media_source: Optional[str] = None,
    mpv_ipc_reload: Optional[Callable] = None,
    show_segments: bool = False,
    source_info: Optional[Dict[str, Any]] = None,
    _loop_retry_count: int = 0,
    _loop_spots: Optional[List[float]] = None,
    keep_unfinished: bool = False,
    diarize_engine: Optional[str] = None,
    stage_models: Optional[Dict[str, str]] = None,
) -> bool:
    """Try transcription with given parameters, supporting resume.

    keep_unfinished=True (live/incremental mode): on success the
    <name>.unfinished.srt file and the srt_file symlink are kept so the
    next pass resumes from where this one stopped and players keep
    seeing live subtitles. On failure they are always kept now — a
    killed/crashed worker must not have its partial progress renamed
    to the final filename.

    `stage_models` names the model each enrichment stage uses: the keys
    are "vad", "diarize", "sound" and "punctuation".
    """
    script_path = None
    resume_audio_path = None
    trimmed_audio_path = None
    success = False
    try:
        unfinished_srt = srt_file.replace(".srt", ".unfinished.srt")
        os.makedirs(os.path.dirname(unfinished_srt) or ".", exist_ok=True)

        # --- TWO-PASS TRANSCRIPTION for --start without --start-force ---
        # If start_time is given and start_force is False, we transcribe in two passes:
        # 1. First pass: from start_time to end_time (or end of file)
        # 2. Second pass: from 0 to start_time
        # Then merge both SRTs with proper timestamp offsets
        if start_time and not start_force:
            write("Two-pass transcription: start_time given without --start-force")
            start_seconds = parse_time_to_seconds(start_time)
            if start_seconds is not None and start_seconds > 0:
                return _two_pass_transcribe(
                    file=file,
                    current_model=current_model,
                    srt_file=srt_file,
                    language=language,
                    device=device,
                    compute_type=compute_type,
                    force_device=force_device,
                    write=write,
                    cpu_threads=cpu_threads,
                    vad_filter=vad_filter,
                    vad_params=vad_params,
                    diarization=diarization,
                    diarization_params=diarization_params,
                    temperature=temperature,
                    merge_lines=merge_lines,
                    keep_labels=keep_labels,
                    sound_events=sound_events,
                    audio_analysis=audio_analysis,
                    gpu_layers=gpu_layers,
                    start_time=start_time,
                    end_time=end_time,
                    mpv_ipc_reload=mpv_ipc_reload,
                    show_segments=show_segments,
                    source_info=source_info,
                    diarize_engine=diarize_engine,
                )

        # --- TIME RANGE CUTTING ---
        audio_to_transcribe = file
        start_offset_seconds = 0.0

        if start_time or end_time:
            # A window that starts at/after the media end (--start on a short
            # OP/ED, say) cuts to nothing; ffmpeg still exits 0 and the empty
            # file then crashes the decoder with an opaque PyAV IndexError.
            # Fail here with a message that names the range instead.
            window_len = _audio_window_duration(file, start_time, end_time)
            if window_len is not None and window_len <= 0.1:
                raise UnusableWindowError(
                    f"--start {start_time or '0'}"
                    + (f" --end {end_time}" if end_time else "")
                    + f" is outside {os.path.basename(file)} "
                    f"({_format_duration(file)} long) — nothing to transcribe"
                )

            trimmed_audio_path = os.path.splitext(file)[0] + ".trimmed.m4a"
            # Use -ss BEFORE -i for faster seeking, -vn to skip video processing
            ffmpeg_cmd = ["ffmpeg", "-y"]

            if start_time:
                # Parse start time (support HH:MM:SS, MM:SS, or minutes/seconds)
                # Integers/floats without colons are treated as minutes
                if ":" in str(start_time):
                    # Place -ss before -i for fast seeking
                    ffmpeg_cmd.extend(["-ss", str(start_time)])
                    # Calculate offset for subtitle timestamps
                    parts = str(start_time).split(":")
                    if len(parts) == 3:  # HH:MM:SS
                        start_offset_seconds = (
                            int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
                        )
                    elif len(parts) == 2:  # MM:SS
                        start_offset_seconds = int(parts[0]) * 60 + float(parts[1])
                    else:  # Invalid format
                        start_offset_seconds = 0
                        write(
                            f"Warning: Invalid start_time format '{start_time}', expected HH:MM:SS or MM:SS"
                        )
                else:
                    # Plain number (int or float) = minutes
                    start_offset_seconds = float(start_time) * 60
                    ffmpeg_cmd.extend(
                        ["-ss", str(datetime.timedelta(seconds=start_offset_seconds))]
                    )

            ffmpeg_cmd.extend(["-i", file])

            if end_time:
                # Parse end time and calculate duration
                # Integers/floats without colons are treated as minutes
                if ":" in str(end_time):
                    # Convert HH:MM:SS or MM:SS to seconds
                    parts = str(end_time).split(":")
                    if len(parts) == 3:  # HH:MM:SS
                        end_seconds = (
                            int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
                        )
                    elif len(parts) == 2:  # MM:SS
                        end_seconds = int(parts[0]) * 60 + float(parts[1])
                    else:  # Invalid format
                        end_seconds = 0
                        write(
                            f"Warning: Invalid end_time format '{end_time}', expected HH:MM:SS or MM:SS"
                        )
                else:
                    # Plain number (int or float) = minutes
                    end_seconds = float(end_time) * 60

                # Calculate duration
                if start_time:
                    duration = end_seconds - start_offset_seconds
                else:
                    duration = end_seconds

                ffmpeg_cmd.extend(["-t", str(datetime.timedelta(seconds=duration))])

            # Audio only - optimized for transcription speed
            ffmpeg_cmd.extend(
                [
                    "-vn",  # No video
                    "-acodec",
                    "aac",
                    "-b:a",
                    "128k",  # Sufficient for speech
                    "-ac",
                    "1",  # Mono
                    "-ar",
                    "16000",  # Whisper native sample rate
                    trimmed_audio_path,
                ]
            )

            write(
                f"Cutting audio from {start_time or 'start'} to {end_time or 'end'}..."
            )
            result = subprocess.run(
                ffmpeg_cmd, capture_output=True, text=True, check=False
            )
            if result.returncode == 0:
                audio_to_transcribe = trimmed_audio_path
                write(f"Created trimmed audio: {trimmed_audio_path}")
                write(f"Subtitle offset: {start_offset_seconds:.2f}s")
            else:
                write(
                    f"Warning: FFmpeg trimming failed: {result.stderr}, using original file"
                )
                trimmed_audio_path = None
                start_offset_seconds = 0.0
        # --- END TIME RANGE CUTTING ---

        # --- RESUME LOGIC ---
        resume_offset_seconds = 0.0
        start_index = 0
        open_mode = "w"

        # Check if metadata file exists and validate settings match
        metadata_file = (
            os.path.splitext(unfinished_srt)[0].replace(".unfinished", "")
            + ".metadata.json"
        )
        can_resume = True

        if os.path.exists(metadata_file):
            try:
                with open(metadata_file, "r", encoding="utf-8") as f:
                    metadata = json.load(f)

                # Validate key settings match. A VAD change counts: resuming
                # would keep the segments the filter produced.
                mismatch = resume_mismatch(
                    metadata, current_model, language, vad_filter
                )
                if mismatch:
                    write(mismatch)
                    can_resume = False
                    _clear_loop_skip(unfinished_srt)
                    _clear_skipped_zones(unfinished_srt)
            except Exception as e:
                write(f"⚠️  Could not read metadata: {e}")

        if can_resume:
            last_end_time, last_segment_number = get_srt_resume_info(unfinished_srt)
            loop_skip_to = _consume_loop_skip(unfinished_srt)
            if loop_skip_to > last_end_time:
                write(
                    f"✓ Skipping repeated audio up to {loop_skip_to:.2f}s "
                    f"(SRT ends at {last_end_time:.2f}s)"
                )
                last_end_time = loop_skip_to

            if last_end_time > 0.1:  # Resume if there's more than 0.1s transcribed
                write(
                    f"✓ Found unfinished transcription: {last_segment_number} segments, resuming from {last_end_time:.2f}s"
                )
                resume_offset_seconds = last_end_time
                start_index = last_segment_number
                open_mode = "a"
                resume_audio_path = (
                    os.path.splitext(audio_to_transcribe)[0] + ".resume.m4a"
                )

                try:
                    ss_time = str(datetime.timedelta(seconds=resume_offset_seconds))
                    ffmpeg_command = [
                        "/bin/ffmpeg",
                        "-y",
                        "-ss",
                        ss_time,
                        "-i",
                        audio_to_transcribe,
                        "-c:a",
                        "aac",
                        "-b:a",
                        "128k",
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        resume_audio_path,
                    ]
                    write(
                        f"✂️  Creating partial audio file for resume (from {ss_time})..."
                    )

                    result = subprocess.run(
                        ffmpeg_command, capture_output=True, text=True, check=False
                    )
                    if result.returncode != 0:
                        raise Exception(
                            f"FFmpeg failed: {result.stderr[:200] if result.stderr else 'Unknown error'}"
                        )

                    audio_to_transcribe = resume_audio_path
                    write(f"✓ Resume audio created successfully")

                    # If less than half a second of audio remains, there is
                    # nothing transcribable left — the existing .unfinished.srt
                    # already covers the file. Finalize instead of running the
                    # worker on a near-empty clip (its decoder crashes on
                    # frameless output).
                    probe = subprocess.run(
                        [
                            "ffprobe",
                            "-v",
                            "error",
                            "-show_entries",
                            "format=duration",
                            "-of",
                            "default=noprint_wrappers=1:nokey=1",
                            resume_audio_path,
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    remaining = None
                    if probe.returncode == 0:
                        try:
                            remaining = float(probe.stdout.strip())
                        except ValueError:
                            # "N/A" — an empty container with no audio stream
                            remaining = None
                    if remaining is None or remaining < 0.5:
                        write(
                            "✓ No transcribable audio remains — "
                            "transcription already complete"
                        )
                        expected = _audio_window_duration(file, start_time, end_time)
                        report = verify_srt_file(
                            unfinished_srt,
                            expected_duration=expected,
                            write=write,
                            skipped_zones=_zones_for(unfinished_srt),
                            start_time=start_time,
                            end_time=end_time,
                        )
                        if not report["ok"]:
                            write(
                                "Verification failed — not marking "
                                "transcription as complete"
                            )
                            return False
                        success = True
                        if not keep_unfinished:
                            if os.path.islink(srt_file):
                                os.remove(srt_file)
                            if os.path.exists(unfinished_srt):
                                os.rename(unfinished_srt, srt_file)
                            make_files(srt_file)
                        return True
                except Exception as e:
                    write(f"⚠️  Could not create resume audio: {e}")
                    write(f"→ Starting from beginning (clearing unfinished file)")
                    resume_offset_seconds, start_index, open_mode = 0.0, 0, "w"
                    audio_to_transcribe = file
                    try:
                        with open(unfinished_srt, "w", encoding="utf-8") as f:
                            f.write("")
                    except:
                        pass
            else:
                # No valid resume point - start fresh
                with open(unfinished_srt, "w", encoding="utf-8") as f:
                    f.write("")
        else:
            # Can't resume due to settings change - start fresh
            _clear_music_zones(unfinished_srt)
            with open(unfinished_srt, "w", encoding="utf-8") as f:
                f.write("")

        # --- MUSIC / NON-SPEECH ZONES ---
        # Recorded once per file, before cues exist, and re-recorded after a
        # fresh start. The spans are relative to the file itself, so a trimmed
        # window shifts them by its offset before they are persisted.
        # Gated by the same --sound-events switch as the cue writer: both are
        # the CNN stage, and a user who does not want one should not pay for
        # the other's pass over the audio either.
        if audio_analysis and not _read_music_zones(unfinished_srt):
            music_zones = _detect_music_zones(file, unfinished_srt, write)
            if music_zones:
                shifted = [
                    {
                        "start": max(0.0, z["start"] - start_offset_seconds),
                        "end": max(0.0, z["end"] - start_offset_seconds),
                    }
                    for z in music_zones
                ]
                _record_music_zones(unfinished_srt, shifted)
        # --- END MUSIC ZONES ---
        # --- END RESUME LOGIC ---

        # Create helper files for the final SRT file (not unfinished)
        # NOTE: caller (whisper_subs.py) already created helper files for the
        # unfinished path. Calling make_files(srt_file) here would trigger
        # cleanup_unfinished and delete the .unfinished.srt we're writing to.
        # make_files(srt_file)

        # Create symlink from srt_file -> unfinished_srt so players see in-progress transcription
        if os.path.exists(srt_file) or os.path.islink(srt_file):
            os.remove(srt_file)
        try:
            os.symlink(os.path.basename(unfinished_srt), srt_file)
            write(f"Created symlink: {srt_file} -> {os.path.basename(unfinished_srt)}")
        except OSError:
            write(f"Could not create symlink, skipping")

        language_param = _language_param(language, current_model)
        metadata_language = effective_language(language, current_model)
        whisper_log = srt_file.replace(".srt", ".whisper.log")

        # Speaker turns are computed here, in the parent, and handed to the
        # child as plain data: the child runs the model in its own process
        # and must not load a second, heavy diarization pipeline of its
        # own. The turns cover the audio actually being transcribed, so a
        # --start/--end run labels its own window rather than the whole
        # source.
        speaker_turns = _speaker_turns_for(
            audio_to_transcribe,
            diarize_engine,
            num_speakers,
            min_speakers,
            max_speakers,
            write,
            model=(stage_models or {}).get("diarize"),
        )
        speaker_turns_json = json.dumps(
            [
                [round(float(start), 3), round(float(end), 3), str(speaker)]
                for start, end, speaker in speaker_turns
            ]
        )

        # Initialize audio_duration for progress tracking (will be updated after model loads)
        audio_duration = 0

        script = f'''
from __future__ import annotations
import sys
sys.path.insert(0, r"{os.path.dirname(os.path.abspath(__file__))}")

import faster_whisper
import os
import re
import json
import threading
import queue
import time
import logging
import datetime
from dataclasses import dataclass

logging.basicConfig()
logging.getLogger("faster_whisper").setLevel(logging.DEBUG)
whisper_logger = logging.getLogger("faster_whisper")
whisper_logger.setLevel(logging.DEBUG)
log_file = r"{whisper_log}"
file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
whisper_logger.addHandler(file_handler)

os.makedirs(os.path.dirname(r"{srt_file}") or ".", exist_ok=True)

@dataclass
class Segment:
    start: float
    end: float
    text: str
    compression_ratio: float = 0.0

def format_timestamp(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds_val = seconds % 60
    milliseconds = int((seconds_val % 1) * 1000)
    seconds_int = int(seconds_val)
    return f"{{hours:02d}}:{{minutes:02d}}:{{seconds_int:02d}},{{milliseconds:03d}}"

segment_queue = queue.Queue(maxsize=100)
write_event = threading.Event()
stop_event = threading.Event()
device = "{device}"
compute_type = "{compute_type}"
cpu_threads = {cpu_threads if cpu_threads else "None"}
vad_filter = {str(vad_filter).capitalize()}
vad_params = {vad_params if vad_filter and vad_params else "None"}
temperature = {temperature}
merge_lines = {str(merge_lines).capitalize()}
keep_labels = {str(keep_labels).capitalize()}
mpv_ipc_reload = {mpv_ipc_reload if mpv_ipc_reload else "None"}
start_offset_seconds = {start_offset_seconds}
keep_unfinished = {keep_unfinished}
show_segments = {show_segments}
segments_written = 0
last_segment_end = 0.0
audio_duration = {audio_duration}
loop_detect_file = r"{unfinished_srt}".replace(".srt", ".loop_detect")
loop_window = []
loop_threshold_seconds = 10.0
loop_consecutive_required = 10
compression_fail_streak = 0
compression_fail_first_ts = 0.0
compression_fail_max = 20

# Speaker turns, computed by the parent process so this child does not
# load a second diarization pipeline of its own.
speaker_turns = json.loads(r"""{speaker_turns_json}""")

def speaker_for(start, end):
    """The speaker covering most of a cue, or None."""
    best_speaker = None
    best_overlap = 0.0
    for turn_start, turn_end, speaker in speaker_turns:
        overlap = min(end, turn_end) - max(start, turn_start)
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = speaker
    return best_speaker

{inspect.getsource(detect_segment_loop)}

{inspect.getsource(count_phrase_repeats)}

# This script runs in its own process, so every module-level helper it
# references has to be injected here. Forgetting one raises NameError at
# runtime (which is how is_non_speech_label went missing per segment).
{inspect.getsource(is_non_speech_label)}

def write_segments():
    global segments_written
    global last_segment_end
    current_index = {start_index} + 1
    with open(r"{unfinished_srt}", "{open_mode}", encoding="utf-8") as f:
        if "{open_mode}" == "a" and os.path.getsize(r"{unfinished_srt}") > 0:
            f.write("\\n")

        while not stop_event.is_set() or not segment_queue.empty():
            try:
                segment = segment_queue.get(timeout=0.5)
                # Apply time offset if audio was trimmed
                adjusted_start = segment.start + start_offset_seconds
                adjusted_end = segment.end + start_offset_seconds
                start_time = format_timestamp(adjusted_start)
                end_time = format_timestamp(adjusted_end)

                # The turns are in the transcribed window's own time base,
                # so they are matched before the window offset is added.
                segment_text = segment.text.strip()
                speaker = speaker_for(segment.start, segment.end)
                if speaker:
                    marker = f"[{{speaker}}] "
                    if not segment_text.startswith(marker):
                        segment_text = f"{{marker}}{{segment_text}}"

                f.write(f"{{current_index}}\\n")
                f.write(f"{{start_time}} --> {{end_time}}\\n")
                f.write(f"{{segment_text}}\\n\\n")
                f.flush()

                if show_segments and segment_text:
                    print("SEGMENT_LINE\\t" + start_time + "\\t" + segment_text.replace("\\n", " ").replace("\\t", " "), flush=True)

                current_index += 1
                segments_written += 1
                last_segment_end = adjusted_end
                segment_queue.task_done()
                write_event.set()

                if segments_written == 1:
                    print("FIRST_SEGMENT_WRITTEN")
                    sys.stdout.flush()

                text_normalized = segment.text.strip().lower()
                if text_normalized and not is_non_speech_label(segment.text):
                    loop_window.append((text_normalized, adjusted_end))
                    while len(loop_window) > loop_consecutive_required * 2:
                        loop_window.pop(0)
                    loop_start = detect_segment_loop(loop_window)
                    if loop_start is not None:
                        print("Loop detected: '" + text_normalized[:40] + "' from " + format(loop_start, ".1f") + "s")
                        with open(loop_detect_file, "w") as lf:
                            json.dump({{"start": loop_start, "end": adjusted_end}}, lf)
                        stop_event.set()
                        os._exit(42)

                    # Reload subtitles in MPV via IPC every 10 segments
                    if segments_written % 10 == 0 and mpv_ipc_reload is not None:
                        try:
                            mpv_ipc_reload()
                        except Exception as ipc_err:
                            print(f"MPV IPC reload failed: {{ipc_err}}")

                    if current_index % 10 == 0:
                        print(f"Written {{current_index - {start_index} - 1}} new segments (total {{current_index-1}})")
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Error writing segment: {{e}}")

writer_thread = threading.Thread(target=write_segments, daemon=True)
writer_thread.start()

try:
    print(f"Starting transcription with model {current_model} on device {{device}}")
    print(f"Full log will be written to: {{log_file}}")

    # MODEL_NAMES carries HF repo ids; this child process has no access to
    # the adapter, so the resolved faster-whisper name is baked in here.
    model = faster_whisper.WhisperModel("{_resolve_fw_model(current_model)}", device=device, compute_type=compute_type, cpu_threads=cpu_threads if cpu_threads else os.cpu_count())

    # Build transcribe kwargs dynamically - only pass non-None values
    transcribe_kwargs = {{
        "language": {language_param}
    }}
    
    if vad_filter is not None:
        transcribe_kwargs["vad_filter"] = vad_filter
        if vad_params is not None:
            transcribe_kwargs["vad_parameters"] = vad_params
    
    if temperature is not None:
        transcribe_kwargs["temperature"] = temperature
    
    if merge_lines:
        transcribe_kwargs["no_speech_threshold"] = 0.6
        transcribe_kwargs["compression_ratio_threshold"] = 1.4

    # Add distil-whisper specific parameters
    if 'distil' in '{current_model}'.lower():
        transcribe_kwargs["condition_on_previous_text"] = False
        transcribe_kwargs["max_new_tokens"] = 128
        transcribe_kwargs["beam_size"] = 5
        print("Using distil-whisper optimized parameters")

    # audio_file is passed as positional argument, not keyword
    segments, info = model.transcribe(r"{audio_to_transcribe}", **transcribe_kwargs)
    
    # Update audio_duration from info if available
    if hasattr(info, 'duration'):
        audio_duration = info.duration
    
    if audio_duration > 0:
        print(f"Starting transcription (duration: {str(datetime.timedelta(seconds=int(audio_duration)))})")
    
    start_time = time.time()
    last_progress = 0
    segments_count = 0

    resume_offset = {resume_offset_seconds}

    for segment in segments:
        while segment_queue.full() and not stop_event.is_set():
            time.sleep(0.1)
        if stop_event.is_set(): break

        # Track compression ratio failures for hallucination detection
        seg_cr = getattr(segment, 'compression_ratio', 0.0) or 0.0
        
        # Check for repetitive content like "0000, 0000, 0000" or the same
        # phrase echoed many times inside a single segment
        rep_count = count_phrase_repeats(segment.text)
        is_repetitive = rep_count > 0

        if seg_cr > 2.4 or is_repetitive:
            if compression_fail_streak == 0:
                compression_fail_first_ts = segment.start
            compression_fail_streak += 1
        else:
            compression_fail_streak = 0

        if rep_count >= 8 or compression_fail_streak >= compression_fail_max:
            hallu_ts = segment.start if rep_count >= 8 else compression_fail_first_ts
            print(
                "Skipping hallucinated segment (repeats=%d, ratio=%s, streak=%d) at %.1fs"
                % (rep_count, seg_cr, compression_fail_streak, hallu_ts)
            )
            compression_fail_streak = 0
            continue

        adjusted_segment = Segment(
            start=segment.start + resume_offset,
            end=segment.end + resume_offset,
            text=segment.text,
            compression_ratio=seg_cr
        )
        segment_queue.put(adjusted_segment)
        segments_count += 1

        # Progress update every second
        current_time = time.time()
        if current_time - last_progress >= 1.0 and audio_duration > 0:
            progress_pct = (segment.end / audio_duration) * 100
            elapsed = current_time - start_time
            if progress_pct > 0:
                eta = (elapsed / progress_pct * 100) - elapsed
                speed = segment.end / elapsed
                print("Progress: %.1f%% | Elapsed: %s | ETA: %s | Speed: %.1fx" % (
                    progress_pct,
                    str(datetime.timedelta(seconds=int(elapsed))),
                    str(datetime.timedelta(seconds=int(eta))),
                    speed
                ))
            last_progress = current_time

        write_event.wait(timeout=1.0)
        write_event.clear()

    # Final progress
    if audio_duration > 0:
        elapsed = time.time() - start_time
        speed = audio_duration / elapsed
        print("Transcription completed in %s (%.1fx real-time)" % (
            str(datetime.timedelta(seconds=int(elapsed))),
            speed
        ))
    
    stop_event.set()
    writer_thread.join(timeout=30)
    # Small delay to ensure writer thread has flushed all data
    time.sleep(0.5)

    if os.path.exists(r"{unfinished_srt}") and os.path.getsize(r"{unfinished_srt}") > 10:
        if keep_unfinished:
            # incremental/live: keep the srt_file -> unfinished symlink so
            # the next pass resumes from here and players keep live subs
            print("Transcription completed successfully (incremental)")
        else:
            if os.path.islink(r"{srt_file}"): os.remove(r"{srt_file}")
            elif os.path.exists(r"{srt_file}"): os.remove(r"{srt_file}")
            os.rename(r"{unfinished_srt}", r"{srt_file}")

        # Recreate helper files for the final SRT file
        import sys as _sys
        _sys.path.insert(0, r"{os.path.dirname(os.path.abspath(__file__))}")
        import helper_files as _hf
        _hf.make_files(r"{srt_file}")
        
        # Create JSON metadata file
        import json
        import app_meta
        source_info = json.loads(os.environ.get("WHISPERSUBS_SOURCE_INFO") or "{{}}")
        duration_seconds = round(audio_duration, 3) if audio_duration > 0 else (
            round(last_segment_end, 3) if last_segment_end else None
        )
        try:
            metadata_file = app_meta.write_metadata(
                r"{srt_file}",
                {{
                    "model": "{current_model}",
                    "source_file": r"{audio_to_transcribe}",
                    "language": {metadata_language!r},
                    "device": "{device}",
                    "compute_type": "{compute_type}",
                    "cpu_threads": {cpu_threads if cpu_threads else "None"},
                    "vad_enabled": {vad_filter},
                    "temperature": {temperature},
                    "segments_count": segments_count,
                    "duration_seconds": duration_seconds
                }},
                source_info=source_info,
            )
            print(f"Metadata saved to: {{metadata_file}}")
        except Exception as e:
            print(f"Warning: Could not create metadata file: {{e}}")

        print("Transcription completed successfully")
    else:
        print("Output file is empty or too small")
        exit(1)
except Exception as e:
    print(f"Error during transcription: {{e}}")
    import traceback
    traceback.print_exc()
    exit(1)
finally:
    file_handler.close()
    whisper_logger.removeHandler(file_handler)
'''

        import tempfile

        temp_dir = tempfile.gettempdir()
        script_path = os.path.join(temp_dir, f"temp_whisper_{os.getpid()}.py")

        with open(script_path, "w", encoding="utf-8") as f:
            f.write(script)

        args = [sys.executable, script_path]
        write(f"Running transcription with model {current_model} on {device}")

        process_env = dict(os.environ)
        # Keep child output unbuffered: with a pipe, print() buffers 8KB in the
        # child, which freezes progress output until the buffer fills or the
        # child exits.
        process_env["PYTHONUNBUFFERED"] = "1"
        if source_info:
            process_env["WHISPERSUBS_SOURCE_INFO"] = json.dumps(source_info)

        process = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            text=True,
            bufsize=1,
            universal_newlines=True,
            env=process_env,
        )

        mpv_launched = {"flag": False}

        def log_output(pipe, prefix):
            for line in pipe:
                if line := line.strip():
                    if segment := parse_segment_log_line(line):
                        log_segment_line(write, *segment)
                        continue
                    write(f"{prefix}: {line}")
                    # Launch mpv when first segment is written (if --mpv flag
                    # is set). try_transcribe() runs more than once (model
                    # fallback, loop retry, two-pass), so the guard lives in
                    # mpv_lock: one window per media source, not per pass.
                    if (
                        not mpv_launched["flag"]
                        and mpv_auto
                        and "FIRST_SEGMENT_WRITTEN" in line
                        and media_source
                    ):
                        mpv_launched["flag"] = True
                        import mpv_lock

                        if not mpv_lock.claim(media_source):
                            write(f"mpv already open for {media_source}, not reopening")
                        else:
                            try:
                                mpv_cmd = [
                                    "mpv",
                                    media_source,
                                    "--pause",
                                    f"--input-ipc-server={mpv_socket}",
                                    f"--sub-file={unfinished_srt}",
                                ]
                                subprocess.Popen(
                                    mpv_cmd,
                                    stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL,
                                )
                                write(
                                    f"Launched mpv for live preview: {' '.join(mpv_cmd)}"
                                )
                            except Exception as e:
                                mpv_lock.release(media_source)
                                write(f"Warning: Failed to launch mpv: {e}")

        stdout_thread = threading.Thread(
            target=log_output, args=(process.stdout, "Out"), daemon=True
        )
        stderr_thread = threading.Thread(
            target=log_output, args=(process.stderr, "Error"), daemon=True
        )
        stdout_thread.start()
        stderr_thread.start()

        try:
            exit_code = process.wait()
        except KeyboardInterrupt:
            # Ctrl+C must stop the whole transcription, not just this thread.
            # Kill the worker so it does not continue writing subtitles, give
            # the reader threads a moment to finish, then re-raise.
            write("Interrupted, stopping transcription...")
            try:
                process.kill()
            except OSError:
                pass
            process.wait()
            raise

        stdout_thread.join(timeout=5)
        stderr_thread.join(timeout=5)

        if exit_code == 42:
            loop_detect_file = unfinished_srt.replace(".srt", ".loop_detect")
            loop_timestamp, loop_end = _parse_loop_detect(loop_detect_file)
            try:
                os.remove(loop_detect_file)
            except OSError:
                pass

            if loop_timestamp > 0:
                write(
                    f"Loop detected at {loop_timestamp:.1f}s, trimming SRT and retrying..."
                )
                _trim_srt_to_timestamp(unfinished_srt, loop_timestamp)
                skip_to = max(loop_timestamp, loop_end) + _LOOP_SKIP_MARGIN_SECONDS
                _write_loop_skip(unfinished_srt, skip_to)
                _record_skipped_zone(unfinished_srt, loop_timestamp, skip_to)
                write(
                    f"Skipping {skip_to - loop_timestamp:.1f}s of repeated audio "
                    f"on the next pass"
                )

            if _same_spot(_loop_spots, loop_timestamp):
                if (
                    exceptions
                    := sum(
                        1
                        for s in (_loop_spots or [])
                        if abs(s - loop_timestamp) <= _LOOP_SPOT_TOLERANCE_SECONDS
                    )
                ) >= _MAX_LOOP_ATTEMPTS_PER_SPOT:
                    write(
                        f"Same loop at {loop_timestamp:.1f}s after "
                        f"{exceptions} attempts — giving up on this audio, "
                        "keeping the cues before it"
                    )
                    return _finalize_after_loop(
                        unfinished_srt,
                        srt_file,
                        file,
                        start_time,
                        end_time,
                        write,
                        keep_unfinished,
                    )
                retries_left = _MAX_LOOP_ATTEMPTS_PER_SPOT - exceptions
                write(
                    f"Retrying transcription (attempt {exceptions + 1}/"
                    f"{_MAX_LOOP_ATTEMPTS_PER_SPOT} for this spot)..."
                )
            else:
                # A genuinely different loop: this hot spot has never been
                # retried, so it gets its own fresh budget even though other
                # spots already spent theirs.
                retries_left = _MAX_LOOP_ATTEMPTS_PER_SPOT
                spots_here = len(_loop_spots or [])
                write(
                    f"Loop at a new spot {loop_timestamp:.1f}s "
                    f"(spots tried so far: {spots_here}) — "
                    f"retrying (attempt 1/{_MAX_LOOP_ATTEMPTS_PER_SPOT})..."
                )

            if retries_left > 0:
                # Keywords: positionally, media_source and mpv_ipc_reload were
                # landing in min_speakers/max_speakers, so the retry lost both.
                return try_transcribe(
                    file=file,
                    current_model=current_model,
                    srt_file=srt_file,
                    language=language,
                    device=device,
                    compute_type=compute_type,
                    force_device=force_device,
                    write=write,
                    cpu_threads=cpu_threads,
                    vad_filter=vad_filter,
                    vad_params=vad_params,
                    diarization=diarization,
                    diarization_params=diarization_params,
                    temperature=temperature,
                    merge_lines=merge_lines,
                    keep_labels=keep_labels,
                    sound_events=sound_events,
                    audio_analysis=audio_analysis,
                    gpu_layers=gpu_layers,
                    start_time=start_time,
                    end_time=end_time,
                    start_force=start_force,
                    mpv_auto=mpv_auto,
                    mpv_socket=mpv_socket,
                    min_speakers=min_speakers,
                    max_speakers=max_speakers,
                    num_speakers=num_speakers,
                    media_source=media_source,
                    mpv_ipc_reload=mpv_ipc_reload,
                    show_segments=show_segments,
                    source_info=source_info,
                    _loop_spots=(_loop_spots or []) + [loop_timestamp],
                    keep_unfinished=keep_unfinished,
                    diarize_engine=diarize_engine,
                )
            return _finalize_after_loop(
                unfinished_srt,
                srt_file,
                file,
                start_time,
                end_time,
                write,
                keep_unfinished,
            )

        if (
            exit_code == 0
            and os.path.exists(srt_file)
            and os.path.getsize(srt_file) > 10
        ):
            expected = _audio_window_duration(file, start_time, end_time)
            # The child finalizes on its own success (renames
            # .unfinished.srt -> srt_file), so verify whichever file
            # actually holds the content
            content_path = (
                unfinished_srt if os.path.exists(unfinished_srt) else srt_file
            )
            report = verify_srt_file(
                content_path,
                expected_duration=expected,
                write=write,
                skipped_zones=_zones_for(unfinished_srt),
                start_time=start_time,
                end_time=end_time,
            )
            if not report["ok"]:
                write("Verification failed — not marking transcription as complete")
                return False
            success = True
            write(f"Successfully created {srt_file}")
            make_files(srt_file)
            return True

        if exit_code < 0:
            # Negative returncode = worker died by signal (OOM killer,
            # external kill). Progress in .unfinished.srt is kept for resume.
            reason = "OOM killer" if exit_code == -9 else f"signal {-exit_code}"
            write(
                f"Worker killed by {reason} — keeping "
                f"{os.path.basename(unfinished_srt)} for resume"
            )
            return False
        write(f"Process exited with code {exit_code}")
        return False

    except UnusableWindowError:
        # Not a transcription failure: the requested range is empty. Let it
        # out so the caller aborts instead of retrying every smaller model
        # against the same impossible window.
        raise

    except Exception as e:
        write(f"An error occurred: {e}")
        return False

    finally:
        try:
            if script_path and os.path.exists(script_path):
                os.unlink(script_path)
            if resume_audio_path and os.path.exists(resume_audio_path):
                os.unlink(resume_audio_path)
                write("Removed temporary resume audio file.")
            if trimmed_audio_path and os.path.exists(trimmed_audio_path):
                os.unlink(trimmed_audio_path)
                write("Removed temporary trimmed audio file.")
            if os.path.islink(srt_file):
                if success and not keep_unfinished:
                    os.remove(srt_file)
                    if os.path.exists(unfinished_srt):
                        os.rename(unfinished_srt, srt_file)
                # else: keep the symlink + .unfinished.srt — progress stays
                # visible to players and a rerun resumes from it
        except Exception as e:
            write(f"Warning: Could not remove temporary file: {e}")


def write_srt_from_segments(segments, srt):
    """Writes the transcription segments to an SRT file."""
    for i, segment in enumerate(segments, start=1):
        start_time = format_timestamp(segment.start)
        end_time = format_timestamp(segment.end)

        # Write each segment to the SRT file
        srt.write(f"{i}\n")
        srt.write(f"{start_time} --> {end_time}\n")
        srt.write(f"{segment.text}\n\n")


HALLUCINATION_NAMES = {
    "Sônia Ruberti",
    "Tiago Anderson",
    "Quintena Coelho",
    "Anderson",
    "Ruberti",
}


def is_whisper_entity(seg):
    """Check if a segment contains hallucinated entities."""
    t = seg.text.strip()

    if t in HALLUCINATION_NAMES:
        return True

    # Access the segment's properties if available
    # The attributes might not be available in all contexts, so handle safely
    try:
        if hasattr(seg, "no_speech_prob") and seg.no_speech_prob > 0.5:
            return True
        if hasattr(seg, "avg_logprob") and seg.avg_logprob < -1.2:
            return True
    except:
        pass  # If properties aren't available, continue with other checks

    if seg.end - seg.start < 0.6:
        return True

    return False


def is_garbage(seg):
    """Check if a segment contains garbage text that should be filtered out."""
    # First check if it's a hallucinated entity
    if is_whisper_entity(seg):
        return True

    text = seg.text.strip()
    dur = seg.end - seg.start

    if dur < 0.4:
        return True
    if len(text) <= 1:
        return True
    if text in {"え", "…", "...", "「", "」", "『", "』", "【", "】", "・"}:
        return True
    # Check for repeated characters like "えええ" or "あああ"
    if len(set(text)) == 1 and len(text) > 2:  # All characters are the same
        return True
    # Check for repeated tokens like "次回予告" * n
    if len(text) > 2 and text.count(text[0:2]) > len(text) // 2:
        return True
    return False


def filter_garbage_segments(segments: List[Segment]) -> List[Segment]:
    """Remove segments that are likely to be garbage."""
    return [s for s in segments if not is_garbage(s)]


def merge_adjacent_identical_segments(segments: List[Segment]) -> List[Segment]:
    """Merge adjacent segments that have identical text."""
    if not segments:
        return segments

    merged: List[Segment] = []
    for s in segments:
        if merged and s.text.strip() == merged[-1].text.strip():
            merged[-1].end = s.end
        else:
            merged.append(s)
    return merged


if __name__ == "__main__":
    if sys.argv[1] == "--write-srt":
        json_file = sys.argv[2]
        srt_file = sys.argv[3]
        if not ":" in json_file or not ":" in srt_file:
            subs_dir = "Documents\\Youtube-Subs"
            if not ":" in json_file:
                json_file = os.path.join(os.path.expanduser("~"), subs_dir, json_file)
            if not ":" in srt_file:
                srt_file = os.path.join(os.path.expanduser("~"), subs_dir, srt_file)
        with open(srt_file, mode="w", encoding="utf-8") as srt:
            write_srt(json_file, srt)
        sys.exit(0)

    elif len(sys.argv) < 5:
        print(
            "Usage: python script.py <audio_file> <model_name> <language> <device> <compute>"
        )
        sys.exit(1)
    audio_file = sys.argv[1]
    model_name = sys.argv[2]
    language = sys.argv[3] if sys.argv[3] != "none" else None
    srt_file = sys.argv[4] if len(sys.argv) > 6 else "transcription.srt"
    device = sys.argv[5] if len(sys.argv) > 4 else "cuda"
    compute = sys.argv[6] if len(sys.argv) > 5 else "int8_float32"

    print(
        f"Transcribing {audio_file} using model {model_name} and language {language}",
        file=sys.stderr,
    )

    # Call the transcribe_audio generator
    transcribe_audio(audio_file, model_name, srt_file, language, device, compute)
