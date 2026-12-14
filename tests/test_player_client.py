#!/usr/bin/env python3
"""YouTube player-client handling in WhisperSubs.download_audio().

Regression for the "ERROR: unable to download video data: HTTP Error 403:
Forbidden" / "Requested format is not available" downloads: yt-dlp resolves
the player client and the proof-of-origin token itself, so pinning
player_client=["android", "web"] bypasses that mechanism. The download must
hand the client choice to yt-dlp and only fall back to another client when
YouTube rejects the current one.

Usage:
    python tests/test_player_client.py
"""

import datetime
import os
import shutil
import sys
import tempfile
from typing import Optional, Union

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

FAKE_INFO = {"title": "Fake Video", "timestamp": 1700000000}


def _bare_ws(**attrs):
    """A WhisperSubs instance without running __init__ (network-free)."""
    from whisper_subs import WhisperSubs

    obj = WhisperSubs.__new__(WhisperSubs)
    obj.log = lambda message: None
    obj.model_name = "large-v3"
    obj.specified_browser = None
    obj.cookie_file = None
    obj.force = True
    obj.save_video = False
    obj.save_thumbnail = False
    obj.yt_player_client = None
    obj.ytdlp_autoupgrade = False
    obj._ytdlp_upgraded = False
    obj.prefetched_media = {}
    obj.prefetched_meta = {}
    obj.source_info_cache = {}
    obj._temp_media_dirs = []
    for key, value in attrs.items():
        setattr(obj, key, value)
    return obj


class _RecordingYDL:
    """Stands in for yt_dlp.YoutubeDL and records the options it was built with."""

    def __init__(self, opts):
        self.opts = opts
        self.player_client = (
            opts.get("extractor_args", {}).get("youtube", {}).get("player_client")
        )
        _RecordingYDL.captured.append(opts)
        _RecordingYDL.clients.append(self.player_client)

    captured: list = []
    clients: list = []

    # Player clients that must fail: None = none, "all" = every one.
    reject: Optional[Union[str, list]] = None
    # Which stage the rejection comes from: "extract" (metadata) or
    # "download" (the actual HTTP fetch). The 403 branch in production
    # is the download() one, so it needs a reachable fake.
    reject_stage: str = "extract"

    def _rejected(self) -> bool:
        if self.reject == "all":
            return True
        return self.player_client in (self.reject or [])

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_info(self, url, download=False):
        if self._rejected() and self.reject_stage == "extract":
            raise RuntimeError(
                "ERROR: [youtube] ExIBk45vgeI: Requested format is not available. "
                "Use --list-formats for a list of available formats"
            )
        return dict(FAKE_INFO)

    def download(self, urls):
        if self._rejected():
            raise RuntimeError(
                "ERROR: unable to download video data: HTTP Error 403: Forbidden"
            )
        target = self.opts["outtmpl"] % {"ext": "m4a"}
        with open(target, "wb") as f:
            f.write(b"fake audio")


def _run_download(ws, url="https://www.youtube.com/watch?v=ExIBk45vgeI"):
    """Runs download_audio with _RecordingYDL patched in, returns the result."""
    import whisper_subs

    _RecordingYDL.captured = []
    _RecordingYDL.clients = []
    real_ydl = whisper_subs.yt_dlp.YoutubeDL
    whisper_subs.yt_dlp.YoutubeDL = _RecordingYDL
    try:
        out = os.path.join(tempfile.mkdtemp(prefix="ws-client-test-"), "out")
        try:
            result = ws.download_audio(url, out)
        finally:
            shutil.rmtree(os.path.dirname(out), ignore_errors=True)
        return result, list(_RecordingYDL.clients)
    finally:
        whisper_subs.yt_dlp.YoutubeDL = real_ydl


def test_player_client_is_not_pinned():
    """yt-dlp decides the client by default; no hardcoded android/web pair."""
    from whisper_subs import WhisperSubs

    ws = _bare_ws()
    candidates = ws._player_client_candidates()
    assert candidates, candidates
    assert candidates[0] == ["default"], candidates
    for client in candidates:
        assert "android" not in (client or []), candidates

    opts = ws._player_client_opts(["default"])
    assert opts.get("extractor_args", {}).get("youtube", {}).get(
        "player_client"
    ) == ["default"], opts
    print("  [PASS] player client handed to yt-dlp (not pinned to android/web)")


def test_download_uses_default_player_client():
    """A working download goes through player_client=['default'] only."""
    _RecordingYDL.reject = None
    _RecordingYDL.reject_stage = "download"
    ws = _bare_ws()
    result, clients = _run_download(ws)

    assert isinstance(result, tuple), f"expected (path, timeday), got {result!r}"
    assert result[0].endswith(".m4a"), result[0]
    assert result[1] == datetime.datetime.fromtimestamp(
        FAKE_INFO["timestamp"]
    ).strftime("%Y-%m-%d_%H-%M"), result[1]
    assert clients and all(c == ["default"] for c in clients), clients
    print("  [PASS] download runs with yt-dlp's own player client")


def test_download_retries_next_player_client_on_403():
    """A 403 from the download itself moves to the next player client.

    The metadata fetch succeeds, so the failure lands in the branch
    that production actually handles: the HTTP 403 raised by the media
    download, not the "format is not available" raised by extraction.
    """
    _RecordingYDL.reject = [["default"]]
    _RecordingYDL.reject_stage = "download"
    ws = _bare_ws()
    result, clients = _run_download(ws)

    assert isinstance(result, tuple), f"expected (path, timeday), got {result!r}"
    assert result[0].endswith(".m4a"), result[0]
    # The fake records one entry per YoutubeDL construction, and the
    # download path builds two (metadata, then media), so compare the
    # distinct clients rather than adjacent entries.
    distinct = []
    for client in clients:
        if not distinct or distinct[-1] != client:
            distinct.append(client)
    assert distinct[0] == ["default"], distinct
    assert len(distinct) >= 2, f"never rotated client: {clients}"
    assert distinct[1] != ["default"], f"never rotated client: {clients}"
    print("  [PASS] rejected player client falls back to the next one")


def test_download_retries_next_player_client_when_format_is_unavailable():
    """The extraction-side rejection rotates the client too."""
    _RecordingYDL.reject = [["default"]]
    _RecordingYDL.reject_stage = "extract"
    ws = _bare_ws()
    result, clients = _run_download(ws)

    assert isinstance(result, tuple), f"expected (path, timeday), got {result!r}"
    assert result[0].endswith(".m4a"), result[0]
    assert clients[0] == ["default"], clients
    assert clients[1] != ["default"], f"never rotated client: {clients}"
    assert len(clients) >= 2, clients
    print("  [PASS] unavailable format rotates the player client")


def test_download_gives_up_when_every_client_is_rejected():
    """A hard failure still returns None instead of looping forever."""
    _RecordingYDL.reject = "all"
    _RecordingYDL.reject_stage = "download"
    ws = _bare_ws()
    result, clients = _run_download(ws)

    assert result is None, f"expected None, got {result!r}"
    assert 1 < len(clients) <= 6, f"unexpected retry count: {clients}"
    print("  [PASS] all clients rejected -> None, no runaway retries")


def main():
    tests = [
        test_player_client_is_not_pinned,
        test_download_uses_default_player_client,
        test_download_retries_next_player_client_on_403,
        test_download_retries_next_player_client_when_format_is_unavailable,
        test_download_gives_up_when_every_client_is_rejected,
    ]
    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            failed += 1
            print(f"  [FAIL] {test.__name__}: {e}")
    print(f"\n  {passed}/{passed + failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())