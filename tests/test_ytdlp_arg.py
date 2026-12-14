#!/usr/bin/env python3
"""The --ytdlp argument: system yt-dlp download into a temp dir.

Wiring, not network behaviour: the flags must reach WhisperSubs, the
system binary must be invoked as its own two commands (metadata probe
first, then the download with forwarded extra flags), and the prefetch
must be keyed by both the typed URL and its canonical form so the audio
already downloaded is used instead of downloading again.

Usage:
    python tests/test_ytdlp_arg.py
"""

import json
import os
import shutil
import subprocess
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
    obj.ytdlp = True
    obj.ytdlp_args = None
    obj.ytdlp_keep = False
    obj.yt_player_client = None
    obj.prefetched_media = {}
    obj.prefetched_meta = {}
    obj.source_info_cache = {}
    obj._temp_media_dirs = []
    for key, value in attrs.items():
        setattr(obj, key, value)
    return obj


def test_cli_accepts_ytdlp_flags():
    """--ytdlp URL, --ytdlp-args ARGS and --ytdlp-keep parse and error sanely."""
    help_out = subprocess.run(
        [sys.executable, "whisper_subs.py", "--help"],
        capture_output=True,
        text=True,
        cwd=os.path.join(os.path.dirname(__file__), ".."),
    )
    for flag in ("--ytdlp URL", "--ytdlp-args ARGS", "--ytdlp-keep"):
        assert flag in help_out.stdout, f"{flag} missing from --help: {help_out.stdout[:200]}"

    # A URL without a model is a usage error, not a silent no-op.
    no_model = subprocess.run(
        [sys.executable, "whisper_subs.py", "--ytdlp", URL],
        capture_output=True,
        text=True,
        cwd=os.path.join(os.path.dirname(__file__), ".."),
    )
    assert no_model.returncode != 0, no_model.stdout
    assert "model" in (no_model.stderr + no_model.stdout).lower(), no_model.stderr
    print("  [PASS] --ytdlp flags parse; a URL without a model errors")


def _fake_run(record, probe_info=FAKE_INFO):
    """Stands in for subprocess.run: answers the probe, pretends to download."""

    def fake(cmd, **kwargs):
        record.append((list(cmd), kwargs))
        if "-J" in cmd:
            stdout = json.dumps(probe_info) if probe_info else ""
            return types.SimpleNamespace(returncode=0, stdout=stdout, stderr="")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    return fake


def test_download_probes_then_downloads_with_forwarded_args():
    """One metadata probe, then the download that forwards --ytdlp-args."""
    import whisper_subs

    ws = _bare_ws(ytdlp_args="-f bestaudio[ext=m4a]")
    record = []
    real_run = whisper_subs.subprocess.run
    whisper_subs.subprocess.run = _fake_run(record)
    # No ffmpeg, no network: the temp dir already has the media "downloaded".
    work_dir = tempfile.mkdtemp(prefix="ws-ytdlp-test-")
    ws._temp_media_dirs.append(work_dir)
    media = os.path.join(work_dir, "Zerando64 - Mahjong Master (Análise).m4a")
    with open(media, "wb") as f:
        f.write(b"fake media")
    real_mkdtemp = tempfile.mkdtemp
    tempfile.mkdtemp = lambda *a, **k: work_dir
    ws._convert_to_audio = lambda path: path
    try:
        result = ws.download_with_system_ytdlp(URL)
        assert result, "download_with_system_ytdlp returned None"
        audio_file, returned_dir, media_file, info = result
        assert audio_file == media, audio_file
        assert media_file == media, media_file
        assert returned_dir == work_dir, returned_dir
        assert info.get("title") == FAKE_INFO["title"], info
        assert ws.find_system_ytdlp(), "no system yt-dlp found on PATH"

        assert len(record) == 2, f"expected probe + download, got {len(record)} calls"
        probe, _ = record[0]
        download, download_kwargs = record[1]
        assert "-J" in probe and "--skip-download" in probe, probe
        assert URL in probe, probe
        assert "-J" not in download, download
        out_index = download.index("-o")
        assert download[out_index + 1].startswith(
            work_dir
        ), f"output template is not inside the temp dir: {download[out_index + 1]}"
        assert "-f" in download and "bestaudio[ext=m4a]" in download, download
        assert URL == download[-1], download
        # yt-dlp's own progress must reach the terminal.
        assert "capture_output" not in download_kwargs, download_kwargs
    finally:
        tempfile.mkdtemp = real_mkdtemp
        whisper_subs.subprocess.run = real_run
        shutil.rmtree(work_dir, ignore_errors=True)
    print("  [PASS] system yt-dlp: probe first, download with forwarded flags")


def test_download_returns_none_when_binary_missing():
    """No system yt-dlp: a clear None (and no Python crash)."""
    from whisper_subs import WhisperSubs

    ws = _bare_ws()
    ws.find_system_ytdlp = lambda: None
    assert ws.download_with_system_ytdlp(URL) is None
    assert ws._temp_media_dirs == [], ws._temp_media_dirs
    print("  [PASS] missing system yt-dlp returns None, no temp dir created")


def test_largest_downloaded_file_skips_sidecars():
    """The media file wins over sidecars and .part fragments."""
    ws = _bare_ws()
    work_dir = tempfile.mkdtemp(prefix="ws-ytdlp-sideTest-")
    try:
        sidecar = os.path.join(work_dir, "Zerando64.info.json")
        text = os.path.join(work_dir, "Zerando64.description")
        part = os.path.join(work_dir, "Zerando64.mp4.part")
        tiny = os.path.join(work_dir, "small audio.m4a")
        media = os.path.join(work_dir, "big movie.mp4")
        for path, size in (
            (sidecar, 900_000),
            (text, 400_000),
            (part, 5_000_000),
            (tiny, 1_000),
            (media, 7_000_000),
        ):
            with open(path, "wb") as f:
                f.write(b"x" * size)
        picked = ws._largest_downloaded_file(work_dir)
        assert picked == media, picked
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    print("  [PASS] largest downloaded file ignores sidecars and .part files")


def test_prefetch_keys_tolerate_url_spellings():
    """Both the typed URL and its canonical form find the prefetch."""
    ws = _bare_ws()
    ws.prefetched_media = {URL: ("/tmp/media.m4a", "/tmp/work")}
    ws.prefetched_meta = {URL: dict(FAKE_INFO)}

    assert ws._prefetch_for(URL)[0] == "/tmp/media.m4a", ws._prefetch_for(URL)
    canonical = ws.clean_youtube_url(URL)
    assert ws._prefetch_for(canonical)[0] == "/tmp/media.m4a", canonical
    assert ws._prefetch_meta_for(canonical).get("title") == FAKE_INFO["title"]
    # A media source that exists on disk is what players get, not the URL.
    media = os.path.join(tempfile.mkdtemp(prefix="ws-ytdlp-media-"), "a.m4a")
    try:
        with open(media, "wb") as f:
            f.write(b"x")
        ws.prefetched_media = {URL: (media, "/tmp/work")}
        assert ws._media_source_for(URL, False, media) == media
    finally:
        shutil.rmtree(os.path.dirname(media), ignore_errors=True)
    # Nothing prefetched: the URL stays the media source, as before.
    blank = _bare_ws()
    assert blank._media_source_for(URL, False, "/tmp/x.m4a") == URL
    print("  [PASS] prefetch found by typed and canonical URL; media source wins")


def test_timeday_prefers_upload_timestamp():
    """The date prefix matches what the plain URL path produces."""
    import datetime

    ws = _bare_ws()
    ws.source_info_cache = {URL: dict(FAKE_INFO)}
    expected = datetime.datetime.fromtimestamp(FAKE_INFO["timestamp"]).strftime(
        "%Y-%m-%d_%H-%M"
    )
    assert ws._prefetched_timeday(URL, "/tmp/media.m4a") == expected
    # No timestamp in the info: the media's own mtime stands in.
    import datetime

    empty = _bare_ws()
    mtime_file = os.path.join(
        tempfile.mkdtemp(prefix="ws-ytdlp-time-"), "media.m4a"
    )
    try:
        with open(mtime_file, "wb") as f:
            f.write(b"x")
        expected = datetime.datetime.fromtimestamp(
            os.path.getmtime(mtime_file)
        ).strftime("%Y-%m-%d_%H-%M")
        assert empty._prefetched_timeday(URL, mtime_file) == expected
    finally:
        shutil.rmtree(os.path.dirname(mtime_file), ignore_errors=True)
    print("  [PASS] timeday from upload timestamp, else the media's mtime")


def test_cleanup_honours_keep_flag():
    """Temp media is removed unless --ytdlp-keep was given."""
    keeper = _bare_ws(ytdlp_keep=True)
    kept_dir = tempfile.mkdtemp(prefix="ws-ytdlp-keep-")
    keeper._temp_media_dirs = [kept_dir]
    keeper._cleanup_prefetched()
    try:
        assert os.path.isdir(kept_dir), f"--ytdlp-keep removed {kept_dir}"
    finally:
        shutil.rmtree(kept_dir, ignore_errors=True)

    ws = _bare_ws()
    work_dir = tempfile.mkdtemp(prefix="ws-ytdlp-del-")
    ws._temp_media_dirs = [work_dir]
    ws._cleanup_prefetched()
    assert not os.path.exists(work_dir), "temp dir was not removed"
    assert ws._temp_media_dirs == [], ws._temp_media_dirs
    print("  [PASS] temp media removed (kept with --ytdlp-keep)")


def _real_ws(**attrs):
    """A real WhisperSubs (no network), for tests that run process_task."""
    from whisper_subs import WhisperSubs

    ws = WhisperSubs(model_name="tiny", browser=None, cookie_file=None)
    ws.log = lambda message: None
    ws.log_file = None
    for key, value in attrs.items():
        setattr(ws, key, value)
    return ws


class _StopProcessTask(Exception):
    """Raised by a patched dependency to stop process_task mid-way."""


def _run_process_task(ws):
    """Run one task with OUTPUT_DIR redirected to a temp home."""
    import whisper_subs

    home = tempfile.mkdtemp(prefix="ws-order-home-")
    real_output = whisper_subs.OUTPUT_DIR
    real_update = getattr(whisper_subs, "update_task_status", None)
    whisper_subs.OUTPUT_DIR = os.path.join(home, "Youtube-Subs")
    if real_update is not None:
        whisper_subs.update_task_status = lambda *a, **k: None
    try:
        try:
            ws.process_task("job1", {"source": URL, "title": "t"}, "task1")
        except _StopProcessTask:
            pass
    finally:
        whisper_subs.OUTPUT_DIR = real_output
        if real_update is not None:
            whisper_subs.update_task_status = real_update
        shutil.rmtree(home, ignore_errors=True)


def _patch_task_stubs(ws, events, downloaded=None):
    """Stub out everything between the source and the media branch."""
    ws.is_processed = lambda uid: False
    ws.mark_as_processed = lambda uid: None
    ws.launch_mpv = lambda *a: None
    ws.playlist_mode = None
    ws.on_srt_created = None
    ws.build_source_info = lambda source, is_local: {}
    ws._build_channel_playlist = lambda channel_dir: None
    ws.get_video_info = lambda src, strict=False: ("unknown_title", "unknown_channel")
    ws.probe_video_info = lambda url, command=None, player_client=None: (
        events.append("probe") or dict(FAKE_INFO)
    )
    ws._convert_to_audio = lambda path: path
    ws.download_with_system_ytdlp = downloaded


def test_captions_are_checked_before_the_download():
    """--ytdlp must not download a video that already has captions.

    The subtitle check runs first and names the caption file after the
    title, so the metadata probe happens before it — but the media
    download only happens once the check comes back empty.
    """
    import whisper_subs

    events = []
    ws = _real_ws(ytdlp=True)
    _patch_task_stubs(
        ws,
        events,
        downloaded=lambda url: (events.append("download") or None),
    )
    ws.check_and_download_subs = lambda url, out_dir, title: (
        events.append("caption_check") or os.path.join(out_dir, "caption.srt")
    )

    # Transcription is not under test here.
    def stop_here():
        raise _StopProcessTask()

    whisper_subs._get_transcribe = stop_here
    _run_process_task(ws)

    assert "probe" in events, f"no metadata probe before the check: {events}"
    assert "caption_check" in events, f"caption check never ran: {events}"
    assert "download" not in events, f"downloaded anyway: {events}"
    assert events.index("probe") < events.index("caption_check"), events
    print("  [PASS] captions checked first; no download when they exist")


def test_download_runs_once_the_caption_check_is_empty():
    """No captions: the --ytdlp download happens, and only once."""
    import whisper_subs

    events = []
    media_root = tempfile.mkdtemp(prefix="ws-order-media-")
    media = os.path.join(media_root, "downloaded.m4a")
    with open(media, "wb") as f:
        f.write(b"x")

    def fake_download(url, command=None, player_clients=None):
        events.append("download")
        return media, media_root, media, dict(FAKE_INFO)

    ws = _real_ws(ytdlp=True)
    _patch_task_stubs(ws, events, downloaded=fake_download)
    ws.check_and_download_subs = lambda url, out_dir, title: None

    whisper_subs._get_transcribe = lambda: (_ for _ in ()).throw(
        _StopProcessTask()
    )
    _run_process_task(ws)
    shutil.rmtree(media_root, ignore_errors=True)

    assert events == ["probe", "download"], events
    assert ws.prefetched_media.get(URL) == (media, media_root), ws.prefetched_media
    assert ws.prefetched_meta.get(URL, {}).get("title") == FAKE_INFO["title"]
    print("  [PASS] empty caption check → one --ytdlp download, then registered")


def main():
    tests = [
        test_cli_accepts_ytdlp_flags,
        test_download_probes_then_downloads_with_forwarded_args,
        test_download_returns_none_when_binary_missing,
        test_largest_downloaded_file_skips_sidecars,
        test_prefetch_keys_tolerate_url_spellings,
        test_timeday_prefers_upload_timestamp,
        test_cleanup_honours_keep_flag,
        test_captions_are_checked_before_the_download,
        test_download_runs_once_the_caption_check_is_empty,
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