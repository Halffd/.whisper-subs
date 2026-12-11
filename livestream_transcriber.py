#!/usr/bin/env python3
"""
Live Stream Transcription Module

Handles real-time transcription of live streams from Twitch/YouTube.
"""

import os
import sys
import time
import subprocess
import threading
import queue
import tempfile
import shutil
from pathlib import Path
from datetime import datetime
from typing import Optional, Callable
import yt_dlp


class LiveStreamTranscriber:
    """Handles real-time transcription of live streams."""

    def __init__(
        self,
        model_name="base.en",
        device="cpu",
        compute_type="int8",
        output_dir=None,
        log_func=print,
        mpv_ipc_reload=None,
        on_srt_created: Optional[Callable[[str, str], None]] = None,
        live_poll: int = 10,
        live_growth: float = 1.02,
        mpv_auto: bool = False,
        mpv_socket: str = "/tmp/mpvsocket",
        vad_filter: bool = True,
        show_segments: bool = False,
        cookies_from_browser: str = None,
        cookies_file: str = None,
    ):
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        # Live streams spend long stretches on silence/music; without VAD the
        # model hallucinates repeated cues ("I'll be right back") forever.
        self.vad_filter = vad_filter
        self.output_dir = output_dir or os.path.expanduser("~/Documents/Youtube-Subs")
        self.log_func = log_func
        self.mpv_ipc_reload = mpv_ipc_reload
        self.on_srt_created = None
        self.live_poll = live_poll
        self.live_growth = live_growth
        self.on_srt_created = on_srt_created
        self.mpv_auto = mpv_auto
        self.mpv_socket = mpv_socket
        # The URL the stream came from. mpv plays this, not the temp m4a: the
        # audio file is still being appended to by the downloader, so handing
        # its path to the player opens a partial file and never grows.
        self.source_url = None
        self.show_segments = show_segments
        # Cookie options for the downloader. YouTube now rejects
        # unauthenticated live pulls ("Sign in to confirm you're not a bot"),
        # and this class builds its own bare yt-dlp command, so the CLI's
        # --browser / --cookies-file never reached it before.
        self.cookies_from_browser = cookies_from_browser
        self.cookies_file = cookies_file
        # Set when start_transcription resolves the channel, so the
        # finalize step writes to the same directory the run announced.
        self._channel_dir_resolved = None
        self.download_process = None
        self.transcription_process = None
        self.is_running = False
        self.temp_dir = None
        self._srt_file = None
        self._audio_file = None
        self._finalized_paths = set()

    def log(self, message):
        """Log message with timestamp."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.log_func(f"[{timestamp}] [LIVE] {message}")

    def download_stream(self, url, output_file, live_from_start=True):
        """Download live stream in background."""
        self.log(f"Starting live stream download from: {url}")

        download_opts = [
            "yt-dlp",
        ]
        if self.cookies_from_browser:
            download_opts += ["--cookies-from-browser", str(self.cookies_from_browser)]
        if self.cookies_file:
            download_opts += ["--cookies", str(self.cookies_file)]
        if live_from_start:
            download_opts.append("--live-from-start")
        download_opts += [
            "--no-part",  # Write directly to final file instead of .part
            "-f",
            "bestaudio/best[height<=720]/best",  # Best audio or best video with max 720p
            "--audio-format",
            "m4a",
            "--audio-quality",
            "0",
            url,
            "-o",
            output_file,
        ]

        try:
            self.download_process = subprocess.Popen(
                download_opts, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            return True
        except Exception as e:
            self.log(f"Error starting download: {e}")
            return False

    def transcribe_in_background(self, audio_file, srt_file):
        """Start transcription in background while download continues."""

        def transcribe_worker():
            import transcribe  # Import here to avoid circular imports

            # Wait for some initial audio data
            initial_wait = 0
            max_initial_wait = 60  # Wait up to 60 seconds for initial data
            while initial_wait < max_initial_wait:
                if (
                    os.path.exists(audio_file) and os.path.getsize(audio_file) > 500_000
                ):  # 500KB
                    break
                time.sleep(5)
                initial_wait += 5

            if not os.path.exists(audio_file) or os.path.getsize(audio_file) == 0:
                self.log("Downloaded file is empty after waiting")
                return

            # Initial transcription
            self.log("Starting initial transcription...")
            success = transcribe.process_create(
                file=audio_file,
                model_name=self.model_name,
                srt_file=srt_file,
                device=self.device,
                compute_type=self.compute_type,
                force_device=False,
                write=self.log,
                mpv_ipc_reload=self.mpv_ipc_reload,
                on_srt_created=self.on_srt_created,
                mpv_auto=self.mpv_auto,
                mpv_socket=self.mpv_socket,
                media_source=self.source_url or audio_file,
                show_segments=True,
                keep_unfinished=True,
                vad_filter=self.vad_filter,
            )

            if not success:
                self.log(
                    "Initial transcription failed — will retry on next audio growth"
                )
            else:
                self.log("Initial transcription completed")

            # Now continue with periodic updates as file grows
            last_size = os.path.getsize(audio_file)
            check_interval = self.live_poll  # seconds

            while self.is_running:
                time.sleep(check_interval)

                if not os.path.exists(audio_file):
                    self.log("Audio file disappeared, stopping")
                    break

                current_size = os.path.getsize(audio_file)

                if (
                    current_size > last_size * self.live_growth
                ):  # File grew significantly
                    self.log(
                        f"Audio file grew from {last_size} to {current_size}, updating transcription..."
                    )

                    # Update transcription with new audio
                    success = transcribe.process_create(
                        file=audio_file,
                        model_name=self.model_name,
                        srt_file=srt_file,
                        device=self.device,
                        compute_type=self.compute_type,
                        force_device=False,
                        write=self.log,
                        mpv_ipc_reload=self.mpv_ipc_reload,
                        on_srt_created=self.on_srt_created,
                        mpv_auto=False,  # mpv already launched on first segment
                        mpv_socket=self.mpv_socket,
                        media_source=self.source_url or audio_file,
                        show_segments=True,
                        keep_unfinished=True,
                        vad_filter=self.vad_filter,
                    )

                    if success:
                        last_size = current_size
                        self.log("Transcription updated successfully")
                    else:
                        self.log("Transcription update failed")

        # Start transcription thread
        self.transcription_process = threading.Thread(
            target=transcribe_worker, daemon=True
        )
        self.transcription_process.start()

    def start_transcription(self, url):
        """Start live stream transcription."""
        if not url:
            raise ValueError("URL is required")

        self.is_running = True
        self.source_url = url
        self.temp_dir = tempfile.mkdtemp(prefix="whisper_live_")

        try:
            # Output layout matches the non-live path: OUTPUT_DIR/<channel>/
            # <file>.srt, so a live stream lands beside the VODs of the same
            # channel instead of dumping a file named after the URL.
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
            channel_name, video_title = self._resolve_channel_and_title(url)
            clean_title = self._clean_filename(video_title)
            self.log(f"Channel: {channel_name} | Title: {video_title}")
            channel_dir = os.path.join(
                self.output_dir, self._clean_filename(channel_name)
            )
            os.makedirs(channel_dir, exist_ok=True)
            self._channel_dir_resolved = channel_dir
            audio_file = os.path.join(
                self.temp_dir, f"live_{timestamp}_{clean_title}.m4a"
            )
            srt_file = os.path.join(
                self.temp_dir, f"live_{timestamp}_{clean_title}.srt"
            )
            # Remember the paths so stop() can save partial output even when
            # Ctrl+C unwinds this method before the normal end-of-stream path.
            self._srt_file = srt_file
            self._audio_file = audio_file

            # Callback for real-time subtitle streaming
            if self.on_srt_created:
                try:
                    self.on_srt_created(
                        srt_file, srt_file.replace(".srt", ".unfinished.srt")
                    )
                except Exception as e:
                    self.log(f"Warning: on_srt_created callback failed: {e}")

            # Start download in background
            if not self.download_stream(url, audio_file):
                raise Exception("Failed to start download")

            # Start transcription in background
            self.transcribe_in_background(audio_file, srt_file)

            # Wait for download process to complete
            self.log("Waiting for live stream to end...")
            stdout, stderr = self.download_process.communicate()

            if self.download_process.returncode != 0:
                self.log(
                    f"Download process exited with code {self.download_process.returncode}"
                )
                stderr_str = stderr.decode() if stderr else ""
                self.log(f"Error: {stderr_str}")

                # --live-from-start fails on streams that just started
                # (no VOD from the beginning yet). Retry without the flag.
                if "live-from-start" in stderr_str:
                    self.log("Retrying download without --live-from-start...")
                    if self.download_stream(url, audio_file, live_from_start=False):
                        self.log("Waiting for live stream to end...")
                        stdout, stderr = self.download_process.communicate()
                        if self.download_process.returncode != 0:
                            self.log(
                                f"Download process exited with code {self.download_process.returncode}"
                            )
                            self.log(f"Error: {stderr.decode() if stderr else ''}")

            # Wait a bit for final transcription
            time.sleep(10)
            self.is_running = False

            # Let the worker finish its current pass so progress is complete
            if self.transcription_process and self.transcription_process.is_alive():
                self.log("Waiting for final transcription pass to finish...")
                self.transcription_process.join(timeout=120)

            self._finalize_live_files(srt_file, audio_file)

        except KeyboardInterrupt:
            self.log("Interrupted — saving partial subtitles before exiting...")
            raise
        except Exception as e:
            self.log(f"Error during live transcription: {e}")
        finally:
            # stop() finalizes any in-progress SRT before removing temp_dir.
            self.stop()

    def _finalize_live_files(self, srt_file, audio_file):
        """Finalize in-progress subtitles and move outputs to output_dir.

        While running, srt_file is a symlink to the in-progress file (kept
        between passes so transcription is incremental). Moving a symlink
        would leave a dangling link once the temp dir is cleaned up, so the
        real file is renamed over it first. Safe to call twice: stop() may be
        invoked both by this class and by the CLI's KeyboardInterrupt handler.
        """
        if not srt_file:
            return
        key = (srt_file, audio_file)
        if key in self._finalized_paths:
            return

        import transcribe  # lazy: avoid circular import at module load

        # Same layout as the non-live path: OUTPUT_DIR/<channel>/<name>.
        target_dir = self._channel_dir_resolved or self.output_dir
        os.makedirs(target_dir, exist_ok=True)

        if not os.path.exists(srt_file) or os.path.islink(srt_file):
            transcribe.finalize_unfinished(srt_file)

        final_srt = os.path.join(target_dir, os.path.basename(srt_file))

        if os.path.exists(srt_file) and not os.path.islink(srt_file):
            shutil.move(srt_file, final_srt)
            self.log(f"Final subtitles saved to: {final_srt}")
        else:
            self.log(f"No subtitles to save (missing {srt_file})")

        if audio_file and os.path.exists(audio_file):
            final_audio = os.path.join(target_dir, os.path.basename(audio_file))
            shutil.move(audio_file, final_audio)
            self.log(f"Final audio saved to: {final_audio}")

        self._finalized_paths.add(key)

    def stop(self):
        """Stop live transcription, saving partial output before cleanup."""
        self.is_running = False

        # Kill download process if running
        if self.download_process and self.download_process.poll() is None:
            try:
                self.download_process.terminate()
                self.download_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.download_process.kill()

        # Give the worker a bounded chance to flush its current cue. The
        # normal end-of-stream path already joined with a longer timeout.
        if self.transcription_process and self.transcription_process.is_alive():
            self.transcription_process.join(timeout=15)

        # This is the Ctrl+C / error safety net: finalize the in-progress SRT
        # *before* the temp directory that holds it is removed.
        if self._srt_file and (
            self._srt_file,
            self._audio_file,
        ) not in self._finalized_paths:
            try:
                self._finalize_live_files(self._srt_file, self._audio_file)
            except Exception as e:
                self.log(f"Could not save partial subtitles: {e}")

        # Cleanup temp directory
        if self.temp_dir and os.path.exists(self.temp_dir):
            try:
                shutil.rmtree(self.temp_dir)
            except Exception as e:
                self.log(f"Error cleaning up temp directory: {e}")

    def _resolve_channel_and_title(self, url):
        """Best-effort (channel, title) for a live URL.

        The non-live path resolves these through the yt-dlp metadata
        pipeline; the live downloader needs them *before* it starts, because
        the output directory depends on the channel. Reuse the same yt-dlp
        options (cookies included) so a bot-checked stream still resolves.

        Falls back to the URL tail and a generic channel name rather than
        failing: a live stream that cannot be described still deserves its
        transcript, and the download itself reports the real error.
        """
        fallback_title = url.rstrip("/").split("/")[-1] or "live_stream"
        try:
            import yt_dlp

            opts = {"quiet": True, "skip_download": True, "no_warnings": True}
            if self.cookies_from_browser:
                opts["cookiesfrombrowser"] = (self.cookies_from_browser,)
            if self.cookies_file:
                opts["cookiefile"] = self.cookies_file
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False) or {}
            channel = (
                info.get("channel")
                or info.get("uploader")
                or info.get("uploader_id")
                or ""
            )
            title = info.get("title") or fallback_title
            if channel:
                return channel, title
            self.log(
                "Warning: no channel in stream metadata; using the title "
                "as the directory name"
            )
            return f"channel_{self._clean_filename(title)[:60]}", title
        except Exception as e:
            self.log(
                f"Could not resolve channel/title ({type(e).__name__}); "
                "using the URL as the directory name"
            )
            return (
                f"channel_{self._clean_filename(fallback_title)[:60]}",
                fallback_title,
            )

    def _clean_filename(self, filename):
        """Clean filename of invalid characters and emojis."""
        import re, unicodedata

        filename = re.sub(r'[\\/*?:"<>|]', "_", str(filename))
        out = []
        for ch in filename:
            cp = ord(ch)
            if cp < 0x20:
                continue
            if cp >= 0xFE00 and cp <= 0xFE0F:
                continue
            if cp >= 0x1F000 and cp <= 0x1FFFF:
                continue
            if cp >= 0xE0000 and cp <= 0xE007F:
                continue
            if cp > 0xFFFF:
                cat = unicodedata.category(ch)
                if cat.startswith(("So", "Sk")):
                    continue
                out.append(ch)
                continue
            cat = unicodedata.category(ch)
            if cat.startswith(("So", "Cc", "Cf")):
                continue
            if cat == "Sk" and cp > 0x300:
                continue
            out.append(ch)
        filename = "".join(out)
        filename = re.sub(r"[_\s]+", " ", filename)
        return filename.strip()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Live Stream Transcription")
    parser.add_argument("url", help="URL of the live stream")
    parser.add_argument(
        "--model",
        default="base.en",
        help="Whisper model to use (e.g., 'base.en', 'groq:whisper-large-v3', 'hf:openai/whisper-large-v3')",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device to use (cpu, cuda, mps) - ignored for API models",
    )
    parser.add_argument(
        "--compute",
        default="int8",
        help="Compute type (int8, float16) - ignored for API models",
    )
    parser.add_argument("--output-dir", help="Output directory for subtitles")
    parser.add_argument(
        "--mpv-ipc",
        help="MPV IPC socket path for live subtitle reload (e.g., /tmp/mpvsocket)",
    )

    args = parser.parse_args()

    # Setup MPV IPC reload callback if socket provided
    mpv_ipc_reload = None
    if args.mpv_ipc:

        def mpv_reload():
            try:
                import socket

                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.connect(args.mpv_ipc)
                # Send IPC command to reload subtitles
                cmd = '{"command": ["sub-reload"]}\n'
                sock.send(cmd.encode())
                sock.close()
                print("MPV IPC: subtitles reloaded")
            except Exception as e:
                print(f"MPV IPC failed: {e}")

        mpv_ipc_reload = mpv_reload

    transcriber = LiveStreamTranscriber(
        model_name=args.model,
        device=args.device,
        compute_type=args.compute,
        output_dir=args.output_dir,
        log_func=print,
        mpv_ipc_reload=mpv_ipc_reload,
    )

    try:
        transcriber.start_transcription(args.url)
        print("Live stream transcription completed")
    except KeyboardInterrupt:
        print("\nStopping live stream transcription...")
        transcriber.stop()
    except Exception as e:
        print(f"Error: {e}")
        transcriber.stop()
