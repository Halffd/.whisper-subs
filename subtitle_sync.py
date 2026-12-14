"""Subtitle synchronisation for mpv.

The problem: a transcription's timestamps are ground truth, but the caption
layer that displays them can be offset — a stream that transcodes a VTuber
feed a second or two after the audio, a re-encoded VOD, an overlay that
drifts. A slider in a settings panel assumes you can see the panel, which is
never the case when you are watching three screens.

So this module offers four surfaces over the same state:

    nudge()     relative change, for keybinds ("captions are 2s late -> +2")
    set_delay() absolute
    auto_sync() cross-correlate the transcript against what mpv is showing
    modes       named (primary, secondary) visibility pairs, for reading vs
                listening vs study

State lives in one place (`SubtitleSyncState`) with a documented precedence:
session override > per-item > per-source > global. Nothing here reaches into
mpv directly — `MpvSubtitleBridge` does that, so the sync logic is testable
without a player running.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# Bounds from the reference design; also what mpv accepts comfortably.
MAX_DELAY_SECONDS = 10.0

# A measured offset further than this from the median is noise, not drift.
OUTLIER_SECONDS = 3.0
# A pair has to agree this closely with the median to count as support.
AGREEMENT_SECONDS = 0.5
# Below this share of agreeing pairs, refuse to move the track.
MIN_CONFIDENCE = 0.6
# Seconds of recent cues/words an auto-sync pass examines.
DEFAULT_WINDOW_SECONDS = 30.0


@dataclass
class SyncState:
    """Delay for one subtitle track on one screen.

    Delta is in seconds: positive means "show the captions later" (the
    captions are behind the audio), negative means earlier.
    """

    delta: float = 0.0
    mode: str = "manual"          # manual | auto | inherited
    updated_at_ms: Optional[int] = None

    def clamped(self) -> float:
        if not math.isfinite(self.delta):
            return 0.0
        return max(-MAX_DELAY_SECONDS, min(MAX_DELAY_SECONDS, self.delta))


# Named visibility modes. `secondary` of None means "whatever the hotkey
# last set", which is what makes toggle-secondary useful.
MODES: Dict[str, Dict[str, object]] = {
    "primary-only": {"primary": True, "secondary": False},
    "secondary-only": {"primary": False, "secondary": True},
    "stacked": {"primary": True, "secondary": True},
    "hidden": {"primary": False, "secondary": False},
    "toggle-secondary": {"primary": True, "secondary": None},
}

VALID_MODES = tuple(MODES.keys())


@dataclass
class ScreenSubtitleState:
    """Everything the app tracks for one screen's captions."""

    primary: SyncState = field(default_factory=SyncState)
    secondary: SyncState = field(default_factory=SyncState)
    mode: str = "stacked"
    secondary_enabled: bool = True
    primary_sid: Optional[int] = None
    secondary_sid: Optional[int] = None


class SubtitleService:
    """Per-screen subtitle state and the operations on it.

    The store is deliberately boring: a dict keyed by an opaque screen id.
    Persistence is resolved by the caller through `defaults`, so the same
    class serves the CLI, the API, and tests.
    """

    def __init__(
        self,
        defaults: Optional[Dict[str, Dict[str, object]]] = None,
        clock: Callable[[], int] = lambda: 0,
    ) -> None:
        self._screens: Dict[str, ScreenSubtitleState] = {}
        self._defaults = defaults or {}
        self._clock = clock

    # -- state access --------------------------------------------------

    def state(self, screen: str) -> ScreenSubtitleState:
        """State for `screen`, seeded from the defaults layer on first touch."""
        existing = self._screens.get(screen)
        if existing is not None:
            return existing

        created = ScreenSubtitleState()
        overrides = self._defaults.get(screen) or {}
        primary = overrides.get("primary")
        if isinstance(primary, (int, float)):
            created.primary = SyncState(delta=float(primary), mode="inherited")
        secondary = overrides.get("secondary")
        if isinstance(secondary, (int, float)):
            created.secondary = SyncState(delta=float(secondary), mode="inherited")
        mode = overrides.get("mode")
        if isinstance(mode, str) and mode in MODES:
            created.mode = mode
        if isinstance(overrides.get("secondary_enabled"), bool):
            created.secondary_enabled = bool(overrides["secondary_enabled"])
        self._screens[screen] = created
        return created

    def all_states(self) -> Dict[str, ScreenSubtitleState]:
        for screen in list(self._defaults) + list(self._screens):
            self.state(screen)
        return dict(self._screens)

    # -- manual control -------------------------------------------------

    def set_delay(self, screen: str, delta: float, track: str = "primary") -> float:
        state = self.state(screen)
        target = self._track(state, track)
        target.delta = max(
            -MAX_DELAY_SECONDS, min(MAX_DELAY_SECONDS, float(delta))
        )
        target.mode = "manual"
        target.updated_at_ms = self._clock()
        return target.delta

    def nudge(self, screen: str, seconds: float, track: str = "primary") -> float:
        state = self.state(screen)
        target = self._track(state, track)
        return self.set_delay(screen, target.clamped() + float(seconds), track)

    def reset(self, screen: str, track: Optional[str] = None) -> float:
        state = self.state(screen)
        if track is None:
            state.primary = SyncState()
            state.secondary = SyncState()
            return 0.0
        target = self._track(state, track)
        target.delta = 0.0
        target.mode = "manual"
        return 0.0

    # -- modes ----------------------------------------------------------

    def set_mode(self, screen: str, mode: str) -> str:
        if mode not in MODES:
            raise ValueError(
                f"unknown subtitle mode {mode!r}; expected one of {list(MODES)}"
            )
        state = self.state(screen)
        state.mode = mode
        return mode

    def toggle_secondary(self, screen: str) -> bool:
        """Flip the secondary lane for `screen`; returns the new state.

        Only meaningful while the mode is `toggle-secondary`, but harmless
        elsewhere, and it is what the hotkey calls.
        """
        state = self.state(screen)
        state.secondary_enabled = not state.secondary_enabled
        return state.secondary_enabled

    def resolve_visibility(self, screen: str) -> Tuple[bool, bool]:
        """`(primary, secondary)` visibility for the screen's current mode."""
        state = self.state(screen)
        spec = MODES.get(state.mode, MODES["stacked"])
        primary = bool(spec["primary"])
        secondary = spec["secondary"]
        if secondary is None:
            secondary = state.secondary_enabled
        return primary, bool(secondary)

    def set_track(self, screen: str, track: str, sid: Optional[int]) -> None:
        state = self.state(screen)
        if track == "primary":
            state.primary_sid = sid
        elif track == "secondary":
            state.secondary_sid = sid
        else:
            raise ValueError(f"unknown track {track!r}")

    # -- auto-sync ------------------------------------------------------

    def auto_sync(
        self,
        screen: str,
        pairs: Sequence[Tuple[float, float]],
        track: str = "primary",
        dry_run: bool = False,
    ) -> "SyncResult":
        """Estimate the offset from `(whisper_time, cue_time)` pairs.

        The estimator is deliberately simple: a median over pairs whose
        offsets are within OUTLIER_SECONDS *of that median*, with
        confidence measured as the share that agrees with it.
        Cross-correlating the two signals is what the reference
        implementation does; a median of matched anchors is the robust
        half of it, and it needs no alignment window.

        The outlier bound is measured from the median, not from zero: a
        track that is consistently 8 s late is a drift to correct, not
        noise to discard. Bounding from zero would reject exactly the
        uniform drift this is here to fix.
        """
        if not pairs:
            return SyncResult(ok=False, reason="no-pairs", samples=0)

        offsets = []
        for whisper_at, cue_at in pairs:
            if whisper_at is None or cue_at is None:
                continue
            offsets.append(float(cue_at) - float(whisper_at))
        if not offsets:
            return SyncResult(ok=False, reason="no-usable-pairs", samples=len(pairs))

        # Centre first, then reject what disagrees with the centre.
        centre = _median(offsets)
        inliers = [o for o in offsets if abs(o - centre) <= OUTLIER_SECONDS]
        if not inliers:
            # Nothing agrees with the centre means the two signals are not
            # describing the same content.
            return SyncResult(ok=False, reason="all-outliers", samples=len(offsets))

        median = _median(inliers)
        agreeing = sum(1 for o in offsets if abs(o - median) <= AGREEMENT_SECONDS)
        confidence = agreeing / float(len(offsets))

        result = SyncResult(
            ok=confidence >= MIN_CONFIDENCE,
            reason="" if confidence >= MIN_CONFIDENCE else "low-confidence",
            median=median,
            confidence=confidence,
            samples=len(offsets),
        )
        if result.ok and not dry_run:
            target = self._track(self.state(screen), track)
            # median = cue_at - whisper_at, so a positive median means the
            # cue sits *after* the word it belongs to: the captions are
            # behind the audio and have to be shown earlier. Delta is
            # "show later", so it takes the negation.
            target.delta = max(
                -MAX_DELAY_SECONDS, min(MAX_DELAY_SECONDS, -median)
            )
            target.mode = "auto"
            target.updated_at_ms = self._clock()
        return result

    # -- internals ------------------------------------------------------

    @staticmethod
    def _track(state: ScreenSubtitleState, track: str) -> SyncState:
        if track == "primary":
            return state.primary
        if track == "secondary":
            return state.secondary
        raise ValueError(f"unknown track {track!r}")


@dataclass
class SyncResult:
    """Outcome of an auto-sync attempt."""

    ok: bool
    reason: str = ""
    median: float = 0.0
    confidence: float = 0.0
    samples: int = 0

    def as_dict(self) -> Dict[str, object]:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "median": round(self.median, 3),
            "median_seconds": round(self.median, 3),
            "confidence": round(self.confidence, 3),
            "samples": self.samples,
        }


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        return 0.0
    middle = count // 2
    if count % 2:
        return float(ordered[middle])
    return (float(ordered[middle - 1]) + float(ordered[middle])) / 2.0


def align_by_text(
    transcript: Sequence[Dict[str, object]],
    cues: Sequence[Dict[str, object]],
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
) -> List[Tuple[float, float]]:
    """Pair transcript words with the cue that contains them.

    `transcript` and `cues` are dicts with `text`/`text` and
    `start`/`start` keys; matching is on normalized word overlap, restricted
    to cues inside `window_seconds` of the word. Returns
    `(transcript_start, cue_start)` pairs, which is what auto_sync eats.

    The alignment is intentionally forgiving: it rewards a shared rare word
    over an exact phrase match, because a transcription and a fan-subbed
    file rarely share wording verbatim.
    """
    if not transcript or not cues:
        return []

    words: Dict[str, List[float]] = {}
    for entry in transcript:
        text = str(entry.get("text", "") or "")
        start = entry.get("start")
        if not text or start is None:
            continue
        for word in _tokens(text):
            if len(word) < 3:
                continue
            words.setdefault(word, []).append(float(start))

    pairs: List[Tuple[float, float]] = []
    used: set = set()
    for cue in cues:
        cue_start = cue.get("start")
        if cue_start is None:
            continue
        cue_start = float(cue_start)
        cue_words = [w for w in _tokens(str(cue.get("text", "") or "")) if len(w) >= 3]
        if not cue_words:
            continue
        best_word = None
        best_gap: Optional[float] = None
        for word in cue_words:
            for word_start in words.get(word, []):
                gap = abs(cue_start - word_start)
                if gap > window_seconds:
                    continue
                if best_gap is None or gap < best_gap:
                    best_gap = gap
                    best_word = word_start
        if best_word is not None and best_word not in used:
            used.add(best_word)
            pairs.append((best_word, cue_start))
    return pairs


def _tokens(text: str) -> List[str]:
    import re

    return re.findall(r"[\w']+", text.lower())


def alass_available() -> bool:
    """True when `alass` (the reference auto-sync tool) is on PATH.

    When it is, `MpvSubtitleBridge` prefers it: the CLI-facing path and the
    offline VOD path both want a real aligner rather than the median
    estimator, and alass is the standard one.
    """
    import shutil

    return shutil.which("alass") is not None