#!/usr/bin/env python3
"""Automatic yt-dlp update when a download fails on the extractor.

A stale yt-dlp shows up as "unable to download video data: HTTP Error 403:
Forbidden" or "Requested format is not available". This suite pins down who
gets updated (only this project's virtualenv), with what (the master
build), how often (once per run), and what happens next (the download is
retried out-of-process with the new build).

Usage:
    python tests/test_ytdlp_autoupdate.py
"""

import os
import shutil
import sys
import tempfile
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

FAKE_INFO = {
    "id": "ExIBk45vgeI",
    "title": "Zerando64 - Mahjong Master (Análise)",
    "channel": "Colony Strikes-Back!",
    "timestamp": 1729704211,
}
URL = "https://www.youtube.com/watch?v=ExIBk45vgeI"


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
    obj.ytdlp = False
    obj.ytdlp_args = None
    obj.ytdlp_keep = False
    obj.ytdlp_autoupgrade = True
    obj._ytdlp_upgraded = False
    obj.prefetched_media = {}
    obj.prefetched_meta = {}
    obj.source_info_cache = {}
    obj._temp_media_dirs = []
    for key, value in attrs.items():
        setattr(obj, key, value)
    return obj


def test_upgrade_command_uses_master_build():
    """pip installs the master-build spec into this interpreter."""
    import whisper_subs

    ws = _bare_ws()
    record = []

    def fake_run(cmd, **kwargs):
        record.append(list(cmd))
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    real_run = whisper_subs.subprocess.run
    whisper_subs.subprocess.run = fake_run
    try:
        assert ws.upgrade_yt_dlp() is True
        assert len(record) == 1, record
        cmd = record[0]
        assert cmd[:4] == [
            sys.executable,
            "-m",
            "pip",
            "install",
        ], cmd
        assert "--upgrade" in cmd, cmd
        assert whisper_subs.YTDLP_MASTER_BUILD_SPEC in cmd, cmd
        assert (
            "yt-dlp-master-builds" in cmd[-1]
            and cmd[-1].endswith("yt-dlp.tar.gz")
        ), cmd
    finally:
        whisper_subs.subprocess.run = real_run
    print("  [PASS] yt-dlp update runs pip install --upgrade on the master build")


def test_upgrade_refused_outside_a_virtualenv():
    """The system Python is never written to; the command is reported."""
    import whisper_subs

    ws = _bare_ws()
    record = []
    real_run = whisper_subs.subprocess.run
    whisper_subs.subprocess.run = lambda cmd, **kw: record.append(
        list(cmd)
    ) or types.SimpleNamespace(returncode=0)
    real_guard = whisper_subs._in_virtualenv
    whisper_subs._in_virtualenv = lambda: False
    messages = []
    ws.log = messages.append
    try:
        assert ws.upgrade_yt_dlp() is False
        assert record == [], f"pip was run outside a virtualenv: {record}"
        assert any("virtualenv" in m.lower() for m in messages), messages
    finally:
        whisper_subs.subprocess.run = real_run
        whisper_subs._in_virtualenv = real_guard
    print("  [PASS] system Python refused; pip not touched")


def test_failed_upgrade_is_reported():
    """A failing pip exits with a logged reason and False."""
    import whisper_subs

    ws = _bare_ws()
    messages = []
    ws.log = messages.append

    def fake_run(cmd, **kwargs):
        return types.SimpleNamespace(
            returncode=1, stdout="", stderr="ERROR: could not find a version"
        )

    real_run = whisper_subs.subprocess.run
    whisper_subs.subprocess.run = fake_run
    try:
        assert ws.upgrade_yt_dlp() is False
        assert any("failed" in m.lower() for m in messages), messages
    finally:
        whisper_subs.subprocess.run = real_run
    print("  [PASS] failed update reported, no blind retry")


class _RejectingYDL:
    """The bundled library, failing exactly like a stale extractor does."""

    calls = 0

    def __init__(self, opts):
        _RejectingYDL.calls += 1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_info(self, url, download=False):
        raise RuntimeError(
            "ERROR: unable to download video data: HTTP Error 403: Forbidden"
        )


def _fake_media(work_dir):
    """A real temp media file, so the returned path exists."""
    path = os.path.join(work_dir, "downloaded.m4a")
    with open(path, "wb") as f:
        f.write(b"fake audio")
    return path


def test_403_upgrades_then_downloads_out_of_process():
    """A 403 upgrades yt-dlp once and finishes with the new build."""
    import datetime

    import whisper_subs

    ws = _bare_ws()
    logs = []
    ws.log = logs.append
    upgraded = []

    def fake_upgrade():
        # The production code owns the flag: it sets it before calling
        # the installer, so the fake must not set it too or the test
        # would pass even if production never tracked the attempt.
        upgraded.append(True)
        return True

    ws.upgrade_yt_dlp = fake_upgrade

    work_dir = tempfile.mkdtemp(prefix="ws-upgrade-test-")
    media = _fake_media(work_dir)
    ws._temp_media_dirs.append(work_dir)

    calls = []

    def fake_download(url, command=None, player_clients=None):
        calls.append(command)
        return media, work_dir, media, dict(FAKE_INFO)

    ws.download_with_system_ytdlp = fake_download

    out_dir = tempfile.mkdtemp(prefix="ws-upgrade-out-")
    real_ydl = whisper_subs.yt_dlp.YoutubeDL
    whisper_subs.yt_dlp.YoutubeDL = _RejectingYDL
    try:
        result = ws.download_audio(URL, out_dir)
        assert isinstance(result, tuple), f"expected (path, timeday), got {result!r}"
        audio_file, timeday = result
        assert audio_file == media, audio_file
        assert timeday == datetime.datetime.fromtimestamp(
            FAKE_INFO["timestamp"]
        ).strftime("%Y-%m-%d_%H-%M"), timeday
        assert upgraded == [True], "yt-dlp was not upgraded"
        assert len(calls) == 1, f"upgraded download called {len(calls)} times"
        assert calls[0] == [sys.executable, "-m", "yt_dlp"], calls[0]
        assert any(
            "retrying" in m.lower() or "updated" in m.lower() for m in logs
        ), logs
    finally:
        whisper_subs.yt_dlp.YoutubeDL = real_ydl
        shutil.rmtree(work_dir, ignore_errors=True)
        shutil.rmtree(out_dir, ignore_errors=True)
    print("  [PASS] 403 → one upgrade → out-of-process retry with the new build")


def test_upgrade_happens_once_per_run():
    """A second failure must not reinstall yt-dlp."""
    import whisper_subs

    ws = _bare_ws()
    logs = []
    ws.log = logs.append
    upgrades = []
    calls = []

    def fake_upgrade():
        # The production code owns the flag: a failed install must still
        # count as "attempted", so the fake must not set it.
        upgrades.append(True)
        return False  # install failed, so the retry finds nothing

    ws.upgrade_yt_dlp = fake_upgrade
    ws.download_with_system_ytdlp = lambda url, command=None, player_clients=None: (
        calls.append(command) or None
    )

    out_dir = tempfile.mkdtemp(prefix="ws-once-out-")
    real_ydl = whisper_subs.yt_dlp.YoutubeDL
    whisper_subs.yt_dlp.YoutubeDL = _RejectingYDL
    try:
        result = ws.download_audio(URL, out_dir)
        assert result is None, f"expected None, got {result!r}"
        assert upgrades == [True], f"upgraded {len(upgrades)} times"
        assert calls == [], f"retried the download {len(calls)} times"
    finally:
        whisper_subs.yt_dlp.YoutubeDL = real_ydl
        shutil.rmtree(out_dir, ignore_errors=True)
    print("  [PASS] update runs once per process")


def test_no_ytdlp_upgrade_flag_disables_it():
    """--no-ytdlp-upgrade turns the behaviour off, not just the flag."""
    import subprocess

    import whisper_subs

    repo = os.path.join(os.path.dirname(__file__), "..")
    help_out = subprocess.run(
        [sys.executable, "whisper_subs.py", "--help"],
        capture_output=True,
        text=True,
        cwd=repo,
    )
    assert "--no-ytdlp-upgrade" in help_out.stdout, "flag missing from --help"

    ws = _bare_ws(ytdlp_autoupgrade=False)
    out_dir = tempfile.mkdtemp(prefix="ws-flag-out-")
    real_ydl = whisper_subs.yt_dlp.YoutubeDL
    whisper_subs.yt_dlp.YoutubeDL = _RejectingYDL
    try:
        upg = []
        ws.upgrade_yt_dlp = lambda: upg.append(True) or True
        ws.download_with_system_ytdlp = lambda url, command=None, player_clients=None: (
            upg.append("download")
        )
        result = ws.download_audio(URL, out_dir)
        assert upg == [], f"upgrade ran with --no-ytdlp-upgrade: {upg}"
        assert result is None, result
    finally:
        whisper_subs.yt_dlp.YoutubeDL = real_ydl
        shutil.rmtree(out_dir, ignore_errors=True)
    print("  [PASS] --no-ytdlp-upgrade disables the automatic update")


def test_uv_pip_fallback_when_venv_has_no_pip():
    """A uv-created venv has no pip; uv installs into that interpreter."""
    import whisper_subs

    ws = _bare_ws()
    logs = []
    ws.log = logs.append
    record = []

    def fake_run(cmd, **kwargs):
        record.append(list(cmd))
        first = list(cmd)[1:3] == ["-m", "pip"]
        if first:
            # Exactly what a uv venv answers: no pip module in it.
            return types.SimpleNamespace(
                returncode=1,
                stdout="",
                stderr=f"{sys.executable}: No module named pip",
            )
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    real_run = whisper_subs.subprocess.run
    whisper_subs.subprocess.run = fake_run
    try:
        assert ws._install_yt_dlp_spec() is True
        assert len(record) == 2, record
        assert record[0][1:4] == [
            "-m",
            "pip",
            "install",
        ], record[0]
        assert record[1][:4] == ["uv", "pip", "install", "--python"], record[1]
        assert record[1][4] == sys.executable, record[1]
        assert "--upgrade" in record[1], record[1]
        assert whisper_subs.YTDLP_MASTER_BUILD_SPEC in record[1], record[1]
    finally:
        whisper_subs.subprocess.run = real_run
    print("  [PASS] no pip in the venv → uv pip install --python <this venv>")


def test_cookie_error_is_not_an_extractor_problem():
    """A missing YouTube login short-circuits: no update, no rotation."""
    import whisper_subs

    ws = _bare_ws()
    logs = []
    ws.log = logs.append
    upgraded = []
    ws.upgrade_yt_dlp = lambda: upgraded.append(True) or True

    class _CookieYDL:
        def __init__(self, opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=False):
            raise RuntimeError(ws._cookie_error())

    out_dir = tempfile.mkdtemp(prefix="ws-cookie-out-")
    real_ydl = whisper_subs.yt_dlp.YoutubeDL
    whisper_subs.yt_dlp.YoutubeDL = _CookieYDL
    try:
        result = ws.download_audio(URL, out_dir)
        assert result is None, f"expected None, got {result!r}"
        assert upgraded == [], f"yt-dlp was updated for a cookie error: {upgraded}"
        assert logs.count(logs[-1]) == 1, f"message repeated: {logs}"
        assert any("no browser cookies" in m.lower() for m in logs), logs
    finally:
        whisper_subs.yt_dlp.YoutubeDL = real_ydl
        shutil.rmtree(out_dir, ignore_errors=True)
    print("  [PASS] missing login fails fast, no pointless update")


def main():
    tests = [
        test_upgrade_command_uses_master_build,
        test_upgrade_refused_outside_a_virtualenv,
        test_failed_upgrade_is_reported,
        test_uv_pip_fallback_when_venv_has_no_pip,
        test_403_upgrades_then_downloads_out_of_process,
        test_upgrade_happens_once_per_run,
        test_no_ytdlp_upgrade_flag_disables_it,
        test_cookie_error_is_not_an_extractor_problem,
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