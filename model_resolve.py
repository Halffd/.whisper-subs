"""Resolve what the user typed into a model name or a media source.

Two jobs, both on the fast path where a mistake should cost a second, not a
usage error:

* **Fuzzy model matching.** ``lv3``, ``large 3``, ``LARGE-V3``, ``gpt``'s
  ``tiny en`` all mean something. The rules are: normalise case, spaces,
  dots and dashes; try the model's initials as its own token
  (``lv3`` -> ``large-v3``); then fall back to a similarity match, but only
  when it is unambiguous.
* **Positional disambiguation.** The fast path is
  ``wsub [file/url/clipboard] [model]``, while the historical order is
  ``[model] [source]``. Both must work, so a positional that looks like a
  media source (a URL, or a path that exists) is the source and the other is
  the model -- regardless of order.

Ambiguity is resolved the same way both places: a unique answer is used, and
anything else is reported rather than guessed silently.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

# Providers can be prefixed, e.g. "sherpa:parakeet-tdt-0.6b-v3".
_PREFIX_SEP = ":"

# Case, spaces, dots, underscores and dashes describe the same model.
_SEPARATORS = re.compile(r"[\s._\-]+")

_NORMALISE = {
    "whispercpp": "whisper.cpp",
    "openai": "openai",
    "ggml": "ggml",
}


@dataclass
class ModelMatch:
    """One candidate a raw string could mean."""

    name: str
    score: float
    how: str


def normalise(value: str) -> str:
    """Canonical form for comparison: lower case, single dashes."""
    text = (value or "").strip().lower()
    return _SEPARATORS.sub("-", text).strip("-")


def _initials(tokens: List[str]) -> str:
    """First letter of each token, e.g. large-v3 -> lv."""
    return "".join(token[0] for token in tokens if token)


def _tokenise(value: str) -> List[str]:
    return [token for token in _SEPARATORS.split(normalise(value)) if token]


def _similarity(a: str, b: str) -> float:
    """Token-overlap ratio, robust to reordering and extra words."""
    tokens_a = set(_tokenise(a))
    tokens_b = set(_tokenise(b))
    if not tokens_a or not tokens_b:
        return 0.0
    common = tokens_a & tokens_b
    return len(common) / min(len(tokens_a), len(tokens_b))


def resolve_model(
    raw: str,
    known: List[str],
    limit: int = 5,
) -> Tuple[Optional[str], List[ModelMatch]]:
    """Resolve `raw` to one of `known`, or return (None, candidates).

    Resolution order:
      1. exact match after normalising case/separators
      2. a known model's initials spelled out (``lv3``, ``medium en``)
      3. prefix containment (``whisper`` -> the whisper models)
      4. token-overlap similarity, only when one candidate clearly wins

    Returning candidates rather than raising lets the caller present them,
    which matters for step 3: "whisper" alone is genuinely ambiguous.
    """
    if not raw:
        return None, []

    cleaned = normalise(raw)
    # An explicit provider prefix is authoritative: everything after it is
    # the model, and normalising it would break e.g. "hf:openai/whisper-...".
    prefix = ""
    body = cleaned
    if _PREFIX_SEP in (raw or ""):
        head, _, tail = raw.partition(_PREFIX_SEP)
        prefix = normalise(head)
        body = normalise(tail)

    exact: List[ModelMatch] = []
    for name in known:
        tail = name.partition(_PREFIX_SEP)[2] if _PREFIX_SEP in name else name
        if normalise(tail) == body:
            exact.append(ModelMatch(name, 1.0, "exact"))
    if prefix:
        exact = [m for m in exact if normalise(m.name).startswith(prefix)]
    if len(exact) == 1:
        return exact[0].name, []
    if len(exact) > 1:
        # Same model name under several providers; the bare name is the
        # default local backend, so prefer it when present.
        bare = [m for m in exact if _PREFIX_SEP not in m.name]
        if bare:
            return bare[0].name, []
        return None, exact[:limit]

    # Provider + version concatenated without colon, e.g. "sherpav3" ->
    # "sherpa:parakeet-tdt-0.6b-v3". Only when no explicit colon was given.
    # Try to find a known provider alias that is a prefix of the cleaned string,
    # then match the remainder as a version against that provider's models.
    if not prefix and not _PREFIX_SEP in raw:
        from model import get_context
        ctx = get_context()
        adapters = ctx.list_available_adapters()
        for adapter_info in adapters:
            prov_prefix = adapter_info["prefix"]
            norm_prov = normalise(prov_prefix)
            if cleaned.startswith(norm_prov):
                rest = cleaned[len(norm_prov):]
                # rest should be a version-like suffix (e.g. "v3", "v2")
                if rest and (rest[0].isdigit() or rest.startswith("v")):
                    # Look for a model under this provider containing the version
                    for name in known:
                        if not normalise(name).startswith(norm_prov):
                            continue
                        tail = name.partition(_PREFIX_SEP)[2] if _PREFIX_SEP in name else name
                        if rest in normalise(tail):
                            return name, []
                break

    # Initials with a trailing version, e.g. "lv3" -> "large-v3". The
    # letters are the initials of a known model and the trailing digits must
    # appear in that model's name, so "lv3" cannot resolve to plain "large".
    # This runs before prefix containment, which would otherwise match the
    # shared prefix and silently drop the version.
    trailing = re.match(r"^([a-z]+?)([0-9]+)$", body)
    if trailing:
        letters, version = trailing.groups()
        scored: List[ModelMatch] = []
        for name in known:
            if prefix and not normalise(name).startswith(prefix):
                continue
            tail = name.partition(_PREFIX_SEP)[2] if _PREFIX_SEP in name else name
            parts = _tokenise(tail)
            if not parts or version not in tail:
                continue
            # The letters are the initials of the model's *words*, so
            # "large v3" gives "lv" and "tiny" gives "t" -- not the leading
            # letters of a single word, which is why comparing against the
            # first word character by character never matched.
            if _initials(parts) == letters or (
                len(letters) == 1 and _initials(parts).startswith(letters)
            ):
                scored.append(ModelMatch(name, 0.85, "initials+version"))
        if len(scored) == 1:
            return scored[0].name, []
        if len(scored) > 1:
            bare = [m for m in scored if _PREFIX_SEP not in m.name]
            if len(bare) == 1:
                return bare[0].name, []
            return None, scored[:limit]

    # Initials alone: "me" -> "medium.en".
    wanted_initials = _initials(_tokenise(body))
    if wanted_initials:
        by_initials: List[ModelMatch] = []
        for name in known:
            if prefix and not normalise(name).startswith(prefix):
                continue
            tail = name.partition(_PREFIX_SEP)[2] if _PREFIX_SEP in name else name
            if _initials(_tokenise(tail)) == wanted_initials:
                score = 0.9
                by_initials.append(ModelMatch(name, score, "initials"))
        if len(by_initials) == 1:
            return by_initials[0].name, []
        if len(by_initials) > 1:
            # A bare-name tie-break, then give up rather than guess.
            bare = [m for m in by_initials if _PREFIX_SEP not in m.name]
            if len(bare) == 1:
                return bare[0].name, []
            return None, by_initials[:limit]

    # Prefix containment: "large" matches large-v2 and large-v3.
    contained = [
        ModelMatch(name, 0.7, "prefix")
        for name in known
        if normalise(name.partition(_PREFIX_SEP)[2] or name).startswith(body)
    ]
    if len(contained) == 1:
        return contained[0].name, []
    if len(contained) > 1:
        return None, contained[:limit]

    # Similarity, only when one candidate clearly leads.
    scored = [
        ModelMatch(name, _similarity(body, name), "similarity")
        for name in known
        if _similarity(body, name) > 0
    ]
    scored.sort(key=lambda m: -m.score)
    if scored and scored[0].score >= 0.5:
        if len(scored) == 1 or (
            len(scored) > 1 and scored[0].score - scored[1].score >= 0.2
        ):
            return scored[0].name, []
    return None, scored[:limit]


def looks_like_source(value: str) -> bool:
    """True when a positional is a media source rather than a model name.

    A URL is unambiguous. A path only counts when it exists, because a
    relative path that does not exist yet is more likely a typo than a
    source -- and guessing wrong sends the user's URL to the model parser.
    """
    text = (value or "").strip()
    if not text:
        return False
    if "://" in text:
        return True
    if os.path.exists(text):
        return True
    # Bare video ids are still URLs to the downloader.
    return bool(
        re.fullmatch(r"[A-Za-z0-9_-]{11}", text)
    )


def disambiguate_positionals(
    first: Optional[str],
    second: Optional[str],
    known_models: List[str],
) -> Tuple[Optional[str], Optional[str]]:
    """(source, model) from two positionals, in either order.

    Returns (None, None) when neither is a recognisable source and no model
    resolves, so the caller can fall back to the clipboard and the model
    prompt rather than failing outright.
    """
    left, right = (first or "").strip(), (second or "").strip()

    # Both present: the source is whichever one looks like media.
    if left and right:
        if looks_like_source(left) and not looks_like_source(right):
            resolved, _ = resolve_model(right, known_models)
            return left, resolved if resolved else right
        if looks_like_source(right) and not looks_like_source(left):
            resolved, _ = resolve_model(left, known_models)
            return right, resolved if resolved else left
        # Neither looks like a path/URL: assume the fast-path order
        # (source first) since that is what this module documents, but let
        # model resolution override it.
        model_l, _ = resolve_model(left, known_models)
        model_r, _ = resolve_model(right, known_models)
        if model_r and not model_l:
            return left, model_r
        if model_l and not model_r:
            return right, model_l
        return left, right

    # One positional: it is the source unless it resolves as a model.
    only = left or right
    if not only:
        return None, None
    if looks_like_source(only):
        return only, None
    resolved, candidates = resolve_model(only, known_models)
    if resolved:
        return None, resolved
    # Not a source, not a model: treat it as a source so the downloader
    # reports the real problem (bad URL) rather than a model error.
    return only, None