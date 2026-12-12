"""Move subtitles out of the guessed-directory names into real channels.

For years a metadata probe that could not name a channel returned the
literal ``unknown_channel`` (and, via the live path's own fallback,
``unknown channel``), so every video whose channel went unresolved
accumulated in one directory -- thousands of unrelated files with no way to
tell which channel they belonged to.

The escape hatch is the ``.htm`` sidecar ``make_files`` writes next to every
subtitle: its meta-refresh is the media URL, so the file *itself* records
where it came from. Re-resolving those URLs through yt-dlp gives the real
channel, and the file group moves there.

Design notes:

- **Dry-run by default.** The first invocation prints the plan and changes
  nothing; ``--apply`` performs the moves. A repair that guesses wrong
  scatters files across more directories than it fixes.
- **Cookies are optional but expected.** YouTube now bot-checks the
  metadata probe, which is how this situation arose; ``--browser`` /
  ``--cookies-file`` are handed straight to yt-dlp.
- **Unresolvable files are left alone,** summarised at the end. A file whose
  URL yt-dlp cannot resolve on this machine may resolve tomorrow, and a
  wrong move is worse than no move.
- **The whole group moves** (.srt, .metadata.json, .whisper.log, .webp and
  every helper file sharing the base name), so a channel directory ends up
  self-contained exactly like a normal run leaves it.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from typing import Dict, List, Optional, Tuple

DEFAULT_ROOTS = (
    "unknown_channel",
    "unknown channel",
    "channel_",
)

SIDECAR_URL_RE = re.compile(r"URL\s*=\s*['\"]([^'\"]+)['\"]")

# Everything a normal run leaves beside the subtitle. A move that takes the
# .srt and orphans these produces a directory that looks half-finished.
SUPPORTED_SUFFIXES = (
    ".srt",
    ".metadata.json",
    ".whisper.log",
    ".webp",
    ".jpg",
    ".htm",
    ".sh",
    ".bat",
    ".ps1",
    ".m4a",
)


def list_root(root: str) -> List[str]:
    """Subdirectories that hold guessed files."""
    root = root.rstrip(os.sep)
    if not os.path.isdir(root):
        return []
    found = []
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if os.path.isdir(path) and any(
            name.startswith(prefix) for prefix in DEFAULT_ROOTS
        ):
            found.append(path)
    return found


def read_sidecar_url(sidecar: str) -> Optional[str]:
    try:
        with open(sidecar, "r", encoding="utf-8", errors="replace") as handle:
            match = SIDECAR_URL_RE.search(handle.read(8192))
    except OSError:
        return None
    return match.group(1) if match else None


def group_for(path: str) -> List[str]:
    """Every file sharing this subtitle's base name, in the same directory.

    Matching is on the base name, not on ``os.path.splitext``: the metadata
    sidecar is ``<base>.metadata.json`` and the log ``<base>.whisper.log``,
    and an extension strip only removes the final one, so both would be
    missed and the destination directory left half-populated.
    """
    directory = os.path.dirname(path) or "."
    stem = os.path.basename(path)[: -len(".srt")]
    found = []
    for name in sorted(os.listdir(directory)):
        if not any(name.endswith(suffix) for suffix in SUPPORTED_SUFFIXES):
            continue
        if name.startswith(stem):
            found.append(os.path.join(directory, name))
    return found


def resolve_channels(
    urls: List[str],
    browser: Optional[str],
    cookies_file: Optional[str],
    verbose: bool,
) -> Tuple[Dict[str, str], List[str]]:
    """Resolve {url: channel} for as many URLs as yt-dlp will answer.

    Returns (resolved, unresolved) so the caller can report exactly what was
    left behind and why.
    """
    try:
        import yt_dlp
    except ImportError:
        print("yt-dlp is required to resolve channels; pip install yt-dlp")
        return {}, urls

    opts: Dict[str, object] = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
    }
    if browser:
        opts["cookiesfrombrowser"] = (browser,)
    if cookies_file:
        opts["cookiefile"] = cookies_file

    resolved: Dict[str, str] = {}
    unresolved: List[str] = []
    with yt_dlp.YoutubeDL(opts) as ydl:
        for url in urls:
            try:
                info = ydl.extract_info(url, download=False) or {}
                channel = info.get("channel") or info.get("uploader") or ""
                if channel:
                    resolved[url] = channel
                else:
                    unresolved.append(url)
                    if verbose:
                        print(f"  no channel in metadata: {url}")
            except Exception as e:
                unresolved.append(url)
                if verbose:
                    print(f"  {type(e).__name__}: {url}")
    return resolved, unresolved


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Move subtitles from unknown_channel-style directories "
        "into their real channel directories."
    )
    parser.add_argument(
        "root",
        nargs="?",
        default=None,
        help="Directory holding the channel folders (default: "
        "~/Documents/Youtube-Subs).",
    )
    parser.add_argument(
        "--browser",
        default=None,
        help="Browser to read YouTube cookies from (firefox, chrome, ...).",
    )
    parser.add_argument(
        "--cookies-file",
        default=None,
        help="cookies.txt (Netscape format) for authentication.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Perform the moves. Without it the plan is printed and nothing "
        "is written.",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Report each URL attempt."
    )
    args = parser.parse_args()

    root = args.root or os.path.join(
        os.path.expanduser("~"), "Documents", "Youtube-Subs"
    )
    if not os.path.isdir(root):
        print(f"Not a directory: {root}")
        return 1

    directories = list_root(root)
    if not directories:
        print(f"No guessed directories under {root}; nothing to repair.")
        return 0

    # --- collect: which subtitle came from which URL ------------------------
    tasks: List[Tuple[str, str]] = []  # (srt_path, url)
    for directory in directories:
        for name in sorted(os.listdir(directory)):
            if not name.endswith(".htm"):
                continue
            srt = os.path.join(directory, name[: -len(".htm")] + ".srt")
            if not os.path.exists(srt):
                continue
            url = read_sidecar_url(os.path.join(directory, name))
            if url:
                tasks.append((srt, url))
            else:
                print(f"No URL in sidecar: {srt}")

    if not tasks:
        print("No subtitle with a recoverable source URL was found.")
        return 0

    print(
        f"Found {len(tasks)} subtitle(ies) across {len(directories)} "
        f"guessed director(y/ies)."
    )

    # --- resolve: URL -> real channel ---------------------------------------
    unique_urls = sorted({url for _, url in tasks})
    print(f"Resolving {len(unique_urls)} unique URL(s)...")
    channels, unresolved = resolve_channels(
        unique_urls, args.browser, args.cookies_file, args.verbose
    )
    print(f"  resolved: {len(channels)}  unresolved: {len(unresolved)}")

    # --- plan: destination per subtitle -------------------------------------
    safe_name = re.compile(r'[\\/*?:"<>|]')
    moves: List[Tuple[str, str]] = []
    for srt, url in tasks:
        channel = channels.get(url)
        if not channel:
            continue
        directory = os.path.dirname(srt) or "."
        target_dir = os.path.join(root, safe_name.sub("_", channel).strip())
        target = os.path.join(target_dir, os.path.basename(srt))
        if os.path.abspath(target) == os.path.abspath(srt):
            continue
        moves.append((srt, target))

    if not moves:
        print("No file could be moved: no channel resolved.")
        return 0

    print(f"\nPlanned moves ({len(moves)}):")
    for source, target in moves[:20]:
        print(f"  {os.path.relpath(source, root)}")
        print(f"    -> {os.path.relpath(target, root)}")
    if len(moves) > 20:
        print(f"  ... and {len(moves) - 20} more")

    if not args.apply:
        print("\nDry run. Re-run with --apply to perform the moves.")
        return 0

    # --- apply: move the whole group, then tidy the source ------------------
    moved = 0
    for source, target in moves:
        group = group_for(source)
        target_dir = os.path.dirname(target) or "."
        os.makedirs(target_dir, exist_ok=True)
        for path in group:
            name = os.path.basename(path)
            # Every supporting file shares the base name, so it keeps its
            # own name in the destination directory. The .srt itself goes to
            # `target`, which is the same directory under the same name
            # unless a collision exists there already.
            destination = target if name.endswith(".srt") else os.path.join(
                target_dir, name
            )
            if os.path.exists(destination) and os.path.abspath(
                destination
            ) == os.path.abspath(path):
                continue
            shutil.move(path, destination)
            moved += 1

    print(f"\nMoved {moved} file(s).")
    for directory in directories:
        if os.path.isdir(directory):
            leftovers = [
                n
                for n in os.listdir(directory)
                if any(n.endswith(s) for s in SUPPORTED_SUFFIXES)
            ]
            if not leftovers:
                try:
                    os.rmdir(directory)
                    print(f"Removed empty directory: {directory}")
                except OSError:
                    pass
            else:
                print(f"{len(leftovers)} file(s) left in {directory}")
    return 0


if __name__ == "__main__":
    sys.exit(main())