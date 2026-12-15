# .whisper-subs

Transcribe YouTube videos, local audio/video files, and live streams to subtitles using multiple ASR backends. Supports 13 transcription adapters (local + cloud) through a unified `provider:model` interface.

## Features

- **Multi-backend transcription**: 13 adapters — local (faster-whisper, whisper.cpp, WhisperX, Moonshine, Voxtral, VibeVoice, Whisper Turbo) and cloud (Groq, Deepgram, Google Chirp, HuggingFace, NVIDIA Canary/Parakeet)
- **Unified model syntax**: Use `provider:model` (e.g. `groq:whisper-large-v3`) or bare names for local models
- **distil models**: `distil-whisper/distil-medium.en` and friends work from the local path (HF repo ids are translated to what faster-whisper accepts)
- **YouTube captions**: `--fetch-caps` / `--no-fetch-caps` / `--fetch-auto` / `--fetch-langs` use existing human-made captions instead of transcribing (automatic captions are opt-in)
- **Pluggable VAD**: `--vad-engine silero|pyannote|webrtc|custom`, plus your own detector via `WHISPERSUBS_VAD_CUSTOM` — see [Custom VAD](#custom-vad)
- **NeMo diarization**: `--diarize-engine nemo` (MSDD/Sortformer) alongside pyannote
- **YouTube discovery & feed**: find channels, follow them, and get a ranked feed of their new videos — no accounts, no tracking, all on-device
- **YouTube transcription**: Download and transcribe videos/channels via `yt-dlp`
- **MKV/file selector**: GUI for selecting and transcribing local files
- **Live captioner**: Real-time captioning with PyQt6/GTK4/tkinter interfaces
- **API server**: FastAPI/Flask transcription endpoints
- **Auto-adapter discovery**: Only adapters with installed dependencies appear as available
- **Provider-grouped model lists**: GUI dropdowns organized by provider with separator headers
- **Segment preview**: `--show` prints each subtitle line as it is written
- **Force-mode backups**: `-f`/`-r` keep the previous subtitle as `name.2.srt`, `name.3.srt`, ... instead of overwriting
- **Subtitle metadata**: every run writes `name.metadata.json` with channel, stats, thumbnails, duration, and the build (version + commit) that produced it
- **Terminal UI** (`tui/`): browse and search the subtitle library, full-text cue search, job history, YouTube search + transcription, and mpv playback — see [tui/README.md](tui/README.md)

## Quick Start

Transcribe one video, find channels to follow, and look at the feed:

```bash
# Transcribe (the usual path)
wsub large-v3 --url https://www.youtube.com/watch?v=L3MFjZXyMcI

# Find a channel, follow it, then see its newest videos ranked
wsub --yt-search-channels "Kurzgesagt"
wsub --yt-subscribe kurzgesagt
wsub --yt-feed

# Channels you follow
wsub --yt-subscriptions
wsub --yt-unsubscribe https://www.youtube.com/@kurzgesagt
```

`--yt-*` commands are metadata-only: they never download or transcribe
media. Subscriptions live in `~/.config/WhisperSubs/subscriptions.json` and
the feed is ranked locally (recency + watches + watchable length + live),
with the reason for each entry shown so the ranking is inspectable.

```bash
# Clone and install
git clone https://github.com/yourusername/.whisper-subs.git
cd .whisper-subs
pip install -r requirements.txt

# Transcribe a YouTube video (URL from clipboard)
python whisper_subs.py large-v3

# Transcribe a local file
python whisper_subs.py large-v3 /path/to/audio.wav

# Use a cloud backend
GROQ_API_KEY=gsk_... python whisper_subs.py groq:whisper-large-v3 /path/to/audio.wav

# List all available models
python -m model --list-models
```

## Transcription Adapters

All adapters implement the `TranscriptionAdapter` ABC and return `List[Segment]` with consistent `(start, end, text)` tuples. Models use the `provider:model` prefix syntax — bare model names default to the local faster-whisper backend.

### Adapter Reference

| Adapter | Prefix | Models | Type | Dependency / Env Var |
|---|---|---|---|---|
| **Faster Whisper** | *(bare name)* | `tiny`, `base`, `small`, `medium`, `large`, `large-v2`, `large-v3`, `*.en`, `distil-*` | Local | `faster-whisper` pip package |
| **whisper.cpp** | `whispercpp:` | `base`, `small`, `medium`, `large-v3`, `large-v3-turbo`, `tiny`, `large-v2`, plus quantized `*-q5_0`/`*-q5_1`/`*-q8_0` variants | Local | `whisper-cpp` or `main` binary in PATH |
| **WhisperX** | `whisperx:` | `large-v3`, `medium`, `base`, `small`, `tiny`, `*.en` | Local | `whisperx` pip package |
| **Whisper Turbo** | `whisperturbo:` | `whisper-large-v3-turbo` | Local | `torch` + `transformers` |
| **Moonshine** | `moonshine:` | `moonshine/base`, `moonshine/tiny` | Local | `moonshine` or `transformers` |
| **Voxtral** | `voxtral:` | `voxtral-mini` | Local | `torch` + `transformers` |
| **VibeVoice** | `vibevoice:` | `vibevoice-1b` | Local | `torch` + `transformers` |
| **Groq** | `groq:` | `whisper-large-v3`, `whisper-large-v3-turbo`, `distil-whisper-large-v3-en` | Cloud | `GROQ_API_KEY` |
| **Deepgram** | `deepgram:` | `nova-3`, `nova-2`, `whisper-turbo`, `nova-2-phonecall`, `enhanced` | Cloud | `DEEPGRAM_API_KEY` |
| **Google Chirp** | `chirp:` | `chirp_2`, `chirp`, `long`, `latest_short`, `latest_long` | Cloud | `GOOGLE_APPLICATION_CREDENTIALS` |
| **HuggingFace** | `hf:` | `openai/whisper-large-v3`, `openai/whisper-large-v3-turbo`, `nvidia/parakeet-ctc-1.1b-asr`, `nvidia/canary-1b-flash` | Cloud | `HF_API_KEY` |
| **NVIDIA Canary** | `canary:` | `canary-1b-flash`, `canary-1b` | Local | `nemo` pip package |
| **NVIDIA Parakeet** | `parakeet:` | `parakeet-ctc-1.1b`, `parakeet-rnnt-1.1b`, `parakeet-ctc-0.6b`, `parakeet-rnnt-0.6b` | Local | `nemo` pip package |
| **sherpa-onnx** | `sherpa:` | `parakeet-tdt-0.6b-v2`, `parakeet-tdt-0.6b-v3`, `nemotron-streaming-en-0.6b` | Local | `sherpa-onnx` pip package |

### Usage Examples

```bash
# Local faster-whisper (default)
python whisper_subs.py large-v3 video.mp4
python whisper_subs.py base.en audio.wav

# Cloud backends (set API key first)
export GROQ_API_KEY="gsk_your_key_here"
python whisper_subs.py groq:whisper-large-v3 video.mp4

export DEEPGRAM_API_KEY="your_key_here"
python whisper_subs.py deepgram:nova-2 audio.wav

export HF_API_KEY="hf_your_key_here"
python whisper_subs.py hf:openai/whisper-large-v3 audio.wav

export GOOGLE_APPLICATION_CREDENTIALS="/path/to/service-account.json"
python whisper_subs.py chirp:chirp_2 audio.wav

# Local alternative backends
python whisper_subs.py whispercpp:base audio.wav          # needs whisper-cpp binary
python whisper_subs.py whisper.cpp audio.wav              # provider alias -> whispercpp:base
python whisper_subs.py whisperturbo:whisper-large-v3-turbo audio.wav  # needs torch+transformers
python whisper_subs.py moonshine:moonshine-tiny audio.wav # needs moonshine or transformers
python whisper_subs.py voxtral:voxtral-mini audio.wav     # needs torch+transformers
python whisper_subs.py vibevoice:vibevoice-1b audio.wav   # needs torch+transformers
python whisper_subs.py whisperx:large-v3 audio.wav        # needs whisperx package
python whisper_subs.py canary:canary-1b-flash audio.wav   # needs nemo package
python whisper_subs.py parakeet:parakeet-ctc-1.1b audio.wav # needs nemo package

# Parakeet TDT via ONNX Runtime — same encoder, far lighter install
python whisper_subs.py sherpa:parakeet-tdt-0.6b-v3 audio.wav

# Cache-aware streaming encoder, segment decoded at each endpoint
python whisper_subs.py sherpa:nemotron-streaming-en-0.6b audio.wav --gpu
```

### Output files

Each transcription writes next to the media:

- `name.srt` — the subtitle (a symlink to `name.unfinished.srt` while transcribing, so players see progress live)
- `name.metadata.json` — one file per subtitle, always via `app_meta.write_metadata()`

The metadata contains transcription facts (`model`, `language`, `segments_count`, `duration_seconds`, settings) merged with source facts:

| Field | Source |
|---|---|
| `channel_name`, `channel_id`, `channel_url` | yt-dlp video info (`local_files` for local files) |
| `thumbnail_url`, `channel_thumbnail_url` | best yt-dlp thumbnail; channel avatar from the channel page `og:image` |
| `views`, `likes`, `dislikes`, `comments_count` | yt-dlp stats (`None` when not published) |
| `upload_timestamp` | yt-dlp `timestamp` / `release_timestamp` / `upload_date` |
| `has_human_subs`, `has_automatic_subs` | yt-dlp `subtitles` / `automatic_captions` |
| `transcription_timestamp`, `version`, `commit_hash` | the build that produced the file |

```bash
# Print each new subtitle line as it is written
python whisper_subs.py base.en video.mp4 --show

# Force re-transcription; the old subtitle is kept:
#   name.srt -> name.2.srt (then .3.srt, ...), metadata moves with it
python whisper_subs.py base.en video.mp4 -r

# Play with the existing subtitle; one mpv window per video
python whisper_subs.py 2 --mpv https://youtu.be/VIDEOID

# Queue videos in an mpv playlist; each is appended as it finishes
python whisper_subs.py 2 --mpv --playlist https://youtu.be/VIDEOID

# Queue a channel's finished subtitles, writing the playlist where you want
python whisper_subs.py 2 --mpv --playlist-channel --playlist-file ~/queue.m3u
```

### sherpa-onnx models

`sherpa:` runs NVIDIA Parakeet and Nemotron encoders on ONNX Runtime instead of
NeMo. Same weights, much smaller install (`pip install sherpa-onnx`, prebuilt
wheels — no `nemo-toolkit`/`hydra`/`fiddle`, no gated HuggingFace login).

Models are downloaded on first use into
`$WHISPERSUBS_SHERPA_DIR`, else `~/.cache/whispersubs/sherpa-onnx`. Every
artifact has a pinned SHA-256 and exact byte count; downloads are staged,
verified, then promoted by an atomic rename, so an interrupted or corrupt
fetch can never look like an installed model.

The loaded recognizer stays resident for the whole run, so a 650 MB encoder is
loaded once instead of per file:

| Model | Languages | Path |
|---|---|---|
| `sherpa:parakeet-tdt-0.6b-v2` | en | offline, per-token timestamps |
| `sherpa:parakeet-tdt-0.6b-v3` | 25 European | offline, per-token timestamps |
| `sherpa:nemotron-streaming-en-0.6b` | en | streaming, cue per endpoint |

`--gpu` selects the CUDA execution provider; thread count follows
`--cpu-threads`.

### Choosing an audio track

A file with several audio streams (`JP dub`, `EN original`, commentary tracks)
uses the first one unless told otherwise, and the log says which track was
picked and how many there were, so a mistaken language is visible rather than
silent:

```bash
# 0-based audio-stream ordinal, as reported by ffprobe
python whisper_subs.py large --file ./anm/Show --audio-track 1
```

`-lang`/`--language` selects the *target* language; with a model that can be
ordered to a language (e.g. `whisperx:`) it is passed through to the decoder,
so a Japanese lead-in is transcribed as Japanese rather than degrading every
later window.

Long media is decoded in **overlapping windows**. sherpa's offline encoder
cannot take unbounded input — past a few minutes ONNX Runtime aborts with
`Attempting to broadcast an axis by a dimension other than 1`. Audio is
therefore cut into 30 s windows with 2 s of shared context.

A token is kept unless an *earlier* window already transcribed audio reaching
its start time. Dropping each window's whole leading overlap instead would
duplicate most words at a cut, and would silently lose any word the encoder
failed to emit because it straddled the previous window's end.

Audio is held in a packed `array('f')` rather than a list of Python floats: a
13-minute video is ~12M samples, which costs ~392 MB as a list against 49 MB
packed. The window slice is converted to a list only for the native call.

Tune with:

| Variable | Default | Effect |
|---|---|---|
| `WHISPERSUBS_SHERPA_WINDOW` | `30` | seconds per decode window |
| `WHISPERSUBS_SHERPA_OVERLAP` | `2` | seconds of shared context between windows |
| `WHISPERSUBS_SHERPA_DIR` | `~/.cache/whispersubs/sherpa-onnx` | model cache |

### Comparing finished subtitles

`--compare` scores the subtitle files you already have — hallucination and
corruption checks, mid-word split heuristic, zero-length and overlapping cues,
leftover in-progress metadata blocks — and suggests a winner:

```bash
python whisper_subs.py --compare a.srt b.srt
python whisper_subs.py --compare a.srt b.srt --choose 1   # keep b.srt
```

`--choose N` moves the losing files aside as `<name>.2.srt`, `<name>.3.srt`,
the same numbering `--force-retry` uses, leaving the winner under its original
name.

### Player and existing subtitles

`--mpv` (also `--run`/`-m` and `--play`) opens one mpv window per video. The
window is locked per media source, so model fallback, loop retry and two-pass
runs do not reopen it.

When a task is already processed, the subtitle on disk is found by video id and
validated before it is trusted: it must parse as real SRT and hold at least two
entries. A usable subtitle is reported with its path and wrapper scripts, and
played when a player flag was passed. An empty or near-empty one is rejected —
the completion marker is cleared and the video is re-transcribed.

Playlist flags:

| Flag | Effect |
|---|---|
| `--playlist` | Queue this job's videos, appending each as it finishes |
| `--playlist-channel` | Queue the channel's finished subtitles |
| `--playlist-file FILE` | Write the m3u to `FILE` (default `<output>/playlist.m3u`) |

Note: `-f/--force` bypasses the audio cache and human-subtitle checks; the "already processed" history is only overridden by `-r/--force-retry`, and the backup runs for either flag.

### Environment Variables

| Variable | Adapter | How to Get |
|---|---|---|
| `GROQ_API_KEY` | Groq | [console.groq.com](https://console.groq.com/keys) |
| `DEEPGRAM_API_KEY` | Deepgram | [console.deepgram.com](https://console.deepgram.com/) |
| `HF_API_KEY` | HuggingFace | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) |
| `HF_TOKEN` | WhisperX (diarization) | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) |
| `GOOGLE_APPLICATION_CREDENTIALS` | Chirp | [cloud.google.com/iam](https://cloud.google.com/iam/docs/creating-managing-service-account-keys) |
| `WHISPERSUBS_VAD` | Adapter models | See [Custom VAD](#custom-vad) |
| `WHISPERSUBS_VAD_CUSTOM` | Adapter models | See [Custom VAD](#custom-vad) |
| `WHISPERSUBS_VAD_PARAMS` | Adapter models | See [Custom VAD](#custom-vad) |

Set them in your shell or in the `.env` file (already gitignored):

```bash
# .env
GROQ_API_KEY=gsk_...
DEEPGRAM_API_KEY=...
HF_API_KEY=hf_...
GOOGLE_APPLICATION_CREDENTIALS=/path/to/gcp-sa.json
```

### YouTube downloads and player clients

`yt-dlp` picks the YouTube player client itself and obtains the
proof-of-origin token that the media endpoints require, so WhisperSubs
leaves that choice alone. Pinning a client — `--yt-player-client web`, an
mpv/ydl `player_client=android` style config, an old yt-dlp build — skips
that negotiation and is the usual cause of:

```
ERROR: unable to download video data: HTTP Error 403: Forbidden
ERROR: [youtube] …: Requested format is not available
```

Practical order of fixes:

1. Let yt-dlp choose (the default here) — no `--yt-player-client`.
2. Keep yt-dlp current: `uv pip install -U yt-dlp` (unpinned in
   `requirements.txt` on purpose). YouTube moves faster than release tags.
3. Be logged into youtube.com in the browser named by `--browser`
   (default `firefox`), or pass `--cookies-file`.
4. Only if a single video still fails: `--yt-player-client tv_embedded`,
   then rerun so the built-in fallback ladder (`tv_embedded` → `default` →
   yt-dlp defaults) is tried automatically.

Playback in mpv is a different process: mpv resolves its own formats
(often the top AV1 tier, which needs a PO token mpv lacks). Point it at a
lower tier — e.g. `--ytdl-format=bestvideo[height<=720]+bestaudio/best`
— or update mpv's yt-dlp and its ytdl_hook cookies setting.

### Downloading with the system yt-dlp

`--ytdlp URL` runs the **system** yt-dlp (the one on `PATH`, with your own
config and cookies) instead of the copy bundled with the project, so a
broken project venv does not block a download:

```bash
# Download with the system yt-dlp, transcribe, file as usual
wsub 6 --ytdlp https://www.youtube.com/watch?v=ExIBk45vgeI

# Forward flags to that binary (audio only, or cookies from Chrome)
wsub 6 --ytdlp URL --ytdlp-args "-f bestaudio[ext=m4a]"
wsub 6 --ytdlp URL --ytdlp-args "--cookies-from-browser chrome"

# Keep the downloaded media instead of removing the temp dir afterwards
wsub 6 --ytdlp URL --ytdlp-keep
```

The subtitle check happens **before** the download: the metadata probe
(title, channel, upload date) runs first, and if the video already has
human captions they are saved and no media is fetched at all — a video
with captions never wastes a download. The media itself goes to a temp
directory when it is really needed, transcription runs against that file,
and the subtitle, wrappers and metadata land in the same
`~/Documents/Youtube-Subs/<channel>/` place with the same
`YYYY-MM-DD_HH-MM_Title.<model>.srt` name the plain URL path produces —
the metadata comes from the system binary, not the bundled library. If
the default format is rejected (the AV1 tiers are the usual 403), one
audio-only retry runs automatically, since audio is all transcription
needs; pass a format yourself to control it. The temp dir is deleted when
the job ends (`--ytdlp-keep` disables that), and the converted audio also
lands in the audio cache. `--mpv`/`--run` play the downloaded file rather
than the URL (re-resolving the URL is what provoked those 403s).

### Automatic yt-dlp update

When a download fails on the player/extractor (HTTP 403, "requested format
is not available", "page needs to be reloaded"), yt-dlp is updated
automatically — once per run — and the download retried with the new
build:

```bash
pip install --upgrade "yt-dlp[default] @ \
  https://github.com/yt-dlp/yt-dlp-master-builds/releases/latest/download/yt-dlp.tar.gz"
```

Master builds follow yt-dlp HEAD, so they pick up the player changes that
cause those 403s days before a tagged release does. It runs `pip install`
when the venv has pip and falls back to `uv pip install --python
<this venv>` when it does not (the usual `uv`-created virtualenv). Only
**this project's virtualenv** is written to — nowhere near the system
Python; run outside a venv it prints that command instead of running it.
The update happens at most once per run, and `--no-ytdlp-upgrade` turns it
off. It covers the plain download path — the one that uses the bundled
library — and not the `--ytdlp` path, which deliberately uses the system
binary instead. It does not fire when the browser's cookie jar cannot be
read at all (that is a cookie problem, not an extractor one), but a
yt-dlp-level "Sign in to confirm you're not a bot" failure does count as
a rejected player and does trigger an update.

### Custom VAD

Adapter models (`whisperx:…`) trim silence with a VAD before transcribing.
The engine is pluggable in `vad.py`: `silero` (default, weights ship with
WhisperX), `pyannote` (WhisperX's own, needs `HF_TOKEN`), `webrtc`, or
`custom` pointing at any importable callable.

```bash
# Pick an engine
whisper_subs.py whisperx:large-v3 clip.mp4 --vad-engine webrtc

# Point at your own detector — it must return [(start, end), ...] in seconds
export WHISPERSUBS_VAD_CUSTOM=mypkg.vads:detect
whisper_subs.py whisperx:large-v3 clip.mp4 --vad-engine custom

# Pass engine parameters (repeat the flag for more keys)
whisper_subs.py whisperx:large-v3 clip.mp4 --vad-param threshold=0.35
```

Notes:

- A missing dependency or unknown engine degrades to *no VAD* and keeps
  transcribing — VAD is an optimization, never a hard requirement.
- A custom callable takes the audio path: `detect(path, **params) -> regions`.
- Regions are sorted and coalesced before use, so overlapping or
  out-of-order output is accepted.

### Speaker diarization

`--diarization` (or `--num-speakers N`) labels each cue with the
speaker it belongs to, rendered as a `[SPK_1] …` prefix. Two engines are
available: `pyannote` (default, needs network access on first run) and
`nemo` (offline once its weights are cached).

```bash
# Pick an engine and the speaker count
whisper_subs.py large-v3 clip.mp4 --diarization --num-speakers 2
whisper_subs.py large-v3 clip.mp4 --diarization --diarize-engine nemo
```

The pyannote engine uses
[`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1),
which is a **gated** repository. Accept its licence, and the licence for
[`pyannote/segmentation`](https://huggingface.co/pyannote/segmentation),
with the account that owns the token, then put the token in `.env`:

```bash
# .env
HF_TOKEN=hf_...
```

Notes:

- Audio is decoded to 16 kHz mono in-process, so diarization does not
  depend on the optional `torchcodec` package being installed correctly.
- A missing token, an unaccepted licence or an unreachable model
  degrades to *no speaker labels* and keeps transcribing.
- Every engine emits the same `[SPK_1]`, `[SPK_2]`, … numbering.

### Several models at once

One model can be wrong in ways another is not. Passing a comma-separated
list runs each model over the same audio and combines the results:

```bash
# Two models, merged into one subtitle
whisper_subs.py tiny,base --model-strategy merge clip.mp4

# Two models, the better transcript wins
whisper_subs.py tiny,base --model-strategy best clip.mp4

# The first model's transcript wins
whisper_subs.py tiny,base --model-strategy first clip.mp4
```

| Strategy | Result |
|---|---|
| `first` | The first model's transcript, unchanged. The others still run, so their cost is paid for nothing. |
| `best` | The transcript that scores highest on repetition and coverage. One model's output, whole. |
| `merge` | A cue-level merge: every stretch of audio goes to the model that produced the most text there. |

`merge` is the interesting one. The result is a disjoint cover of the
audio — no two cues overlap and no word is said twice — so a model that
mangled one sentence cannot overwrite another model that got it right. A
stretch where both models agree is emitted once; a stretch where one
model is empty goes to the other.

### A model per stage

The stages of a transcription are separate jobs, and each can name its
own model. The ASR models are the ones listed above; the other stages
take their own model type:

```bash
# ASR with two models, then punctuation from the sherpa model
whisper_subs.py tiny,base --model-strategy merge \
    --punctuation-model punct-en-2024-08-06 clip.mp4

# Every stage named explicitly
whisper_subs.py large-v3 \
    --vad-model silero \
    --diarize-model pyannote/speaker-diarization-community-1 \
    --sound-model audio-tagging \
    --punctuation-model punct-en-2024-08-06 clip.mp4
```

| Stage | Flag | Model type | Default |
|---|---|---|---|
| ASR | the positional model, or `--model` | `faster-whisper`, `whispercpp`, `sherpa`, `groq`, … | `large-v3` |
| VAD | `--vad-model` | an engine name or a pyannote checkpoint | off |
| Diarization | `--diarize-model` | a pyannote or NeMo checkpoint | off |
| Sound events | `--sound-model` | a sherpa-onnx audio-tagging model | off |
| Punctuation | `--punctuation-model` | a sherpa punctuation model | off |

A stage with no model named is skipped, so nothing extra is downloaded or
run. The punctuation stage, for instance, only does its work when you
name a model for it. Naming a model also *turns the stage on*: the sound
stage runs when you name a sound model, whether or not the default
tagging model happens to be installed. If the model you named is not
available, the stage says so and the transcription still completes.

The VAD stage has two kinds of name, and it keeps them apart. An engine
name — `silero`, `webrtc`, `pyannote` — selects the engine. A checkpoint
— a pyannote repo id — is handed to the engine that understands one, and
`pyannote` is the only engine that does. So `--vad-model silero` runs
silero, and `--vad-model pyannote/segmentation-3.0` runs pyannote with
that checkpoint. `--vad-engine` still chooses the engine when you want
to name it separately.

The `--model` flag is repeatable and each value may itself hold a
comma-separated list, so the models can also be given without the
positional argument:

```bash
whisper_subs.py --model tiny,base --model-strategy merge clip.mp4
whisper_subs.py --model tiny --model base --model-strategy merge clip.mp4
```

`--model-type` names the model for a model type in a single argument, so
every model and the type it belongs to can be listed in one place. It is
repeatable, and it is the one-argument form of the per-stage flags:

```bash
whisper_subs.py clip.mp4 \
    --model-type asr=large-v3 \
    --model-type vad=silero \
    --model-type diarize=pyannote/speaker-diarization-community-1 \
    --model-type sound=audio-tagging \
    --model-type punctuation=punct-en-2024-08-06
```

`asr`, `vad`, `diarize`, `sound` and `punctuation` are the model types;
`transcribe`, `voice`, `speaker`, `events` and `punct` are accepted as
spellings. `stage=model`, `stage:model` and `stage model` all read the
same. An `asr=` assignment joins the positional model list rather than
replacing it, so `wsub clip.mp4 --model-type asr=base` runs two models.

Only the ASR stage accepts a comma-separated list of models. Every other
stage drives exactly one model, so a list there is refused by name
rather than quietly reduced to its first entry:

```
whisper_subs.py: error: Stage 'vad' runs one model, but 2 were given:
silero, webrtc. Only the ASR stage accepts a list of models.
```

## Installation

### Base (local faster-whisper)

```bash
pip install -r requirements.txt
```

### Cloud API backends

```bash
pip install requests    # Groq, Deepgram, HuggingFace adapters use requests
```

### Specific adapter dependencies

```bash
# whisper.cpp — install the binary
# Arch: yay -S whisper-cpp
# Ubuntu: see https://github.com/ggerganov/whisper.cpp
# macOS: brew install whisper-cpp
#
# The ggml model file is separate from the binary. Download it from
# https://huggingface.co/ggerganov/whisper.cpp (e.g. ggml-base.bin) and put
# it where the adapter looks, or point the adapter at its directory:
#   export WHISPERCPP_MODELS_DIR=/path/to/models
# Searched by default: ~/.cache/whisper.cpp, ~/.cache/whisper,
# ~/.local/share/whisper.cpp, ~/models/whisper.cpp, ~/models,
# /usr/share/whisper.cpp/models, /usr/share/whisper-cpp,
# /opt/whisper.cpp/models, ./models
#
# Transcription runs chunk by chunk (whisper-cli writes its subtitle only
# after the whole input is decoded, so one run over a full episode means
# an hour of silence and nothing on disk when it is interrupted). Every
# chunk is one whisper-cli run with -pp, its cues are written as they
# arrive, and finished chunks are cached so a stopped run resumes.
#   export WHISPERCPP_CHUNK_SECONDS=120    # audio seconds per run
#   export WHISPERCPP_OVERLAP_SECONDS=2     # overlap between two chunks
#   export WHISPERCPP_TIMEOUT=3600          # wall-clock limit per chunk (0 = none)
#   export WHISPERCPP_NO_CACHE=1            # disable the resume cache
#   export WHISPERCPP_CACHE_DIR=/path       # where the cached chunks live
#   export WHISPERCPP_TMPDIR=/path          # scratch dir for the chunk wavs
#   export WHISPERCPP_PROGRESS_SECONDS=15    # intra-chunk progress interval
# The cache defaults to ~/.cache/whisper-subs/whispercpp/<model-key>/.
# Quantized ggml files work too (smaller/faster on CPU, slight accuracy
# cost): whispercpp:large-v3-q5_0, whispercpp:large-v3-turbo-q8_0, etc.
# They resolve to ggml-<name>.bin and download on first use like the rest.

# WhisperX
pip install whisperx

# Whisper Turbo / Moonshine / Voxtral / VibeVoice (transformers-based)
pip install torch transformers

# NVIDIA NeMo (Canary, Parakeet)
pip install nemo_toolkit

# Google Chirp
pip install google-cloud-speech

# Groq SDK (optional, uses requests by default)
pip install groq

# Deepgram SDK (optional, uses requests by default)
pip install deepgram-sdk
```

### GUI dependencies

```bash
pip install -r requirements_gui.txt # PyQt6 GUI
# For GTK4: system packages (python-gobject, gtk4)
# For tkinter: usually included with Python
```

### API server

```bash
pip install -r requirements_api.txt
```

## Project Structure

```
.whisper-subs/
├── model.py                 # Segment dataclass, TranscriptionAdapter ABC, adapter registry, CLI parsing
├── transcribe.py            # Core transcription engine + adapter dispatch
├── whisper_subs.py          # YouTube/file transcription CLI
├── adapters/                # Transcription adapter implementations
│   ├── __init__.py
│   ├── faster_whisper_adapter.py   # Default local backend (CTranslate2)
│   ├── whispercpp_adapter.py       # whisper.cpp subprocess
│   ├── whisperx_adapter.py         # WhisperX (alignment + diarization)
│   ├── whisperturbo_adapter.py     # Whisper Large V3 Turbo (transformers)
│   ├── moonshine_adapter.py        # Moonshine edge ASR
│   ├── voxtral_adapter.py          # Mistral Voxtral multimodal
│   ├── vibevoice_adapter.py        # VibeVoice (transformers)
│   ├── groq_adapter.py             # Groq Cloud API
│   ├── deepgram_adapter.py         # Deepgram API
│   ├── chirp_adapter.py            # Google Cloud Speech-to-Text
│   ├── huggingface_adapter.py      # HuggingFace Inference API
│   ├── canary_adapter.py           # NVIDIA NeMo Canary
│   └── parakeet_adapter.py         # NVIDIA NeMo Parakeet
├── ui/                      # GUI applications
│   ├── __init__.py
│   ├── models.py            # Shared provider-grouped model list for GUIs
│ ├── pyqt_app.py # PyQt6 file selector GUI
│   ├── gtk_app.py           # GTK4 file selector GUI
│   └── tk_app.py            # tkinter file selector GUI
├── fastwhisper.py           # Backward-compat stub → ui.pyqt_app
├── whispergui.py            # Backward-compat stub → ui.gtk_app
├── wx.py                    # Backward-compat stub → ui.tk_app
├── whisper_model_chooser.py # VRAM-based model selection (local only)
├── transcription_service.py # Flask transcription API
├── livestream_transcriber.py# Live stream transcription
├── twitch_vod.py            # Twitch VOD downloader
├── tests/                   # Test suite
│   ├── run_tests.py         # Comprehensive test runner
│   ├── test_adapter_registry.py  # Adapter registry unit tests
│   ├── test_transcribe.py   # Single-model transcription test
│   ├── generate_test_audio.py # Generate test WAV files
│   └── fixtures/            # Test audio (test_sine.wav is committed; regenerate
│                            # speech audio with tests/generate_test_audio.py)
├── tui/                     # Rust terminal UI (subtitle search, jobs, YouTube, mpv playback)
│   ├── run.sh               # Launcher: builds then starts
│   ├── src/
│   │   ├── index.rs         # SQLite index + FTS5 cue search + metadata parsing
│   │   ├── app.rs           # Tabs, event loop, key handling
│   │   ├── youtube.rs       # yt-dlp search + transcription subprocess
│   │   ├── player.rs        # mpv JSON IPC
│   │   ├── srt.rs           # Subtitle parsing
│   │   └── config.rs        # Paths and tui.toml
│   └── README.md            # TUI keys, config, and media discovery
├── scripts/                 # Docker/build scripts
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements_api.txt
└── requirements_gui.txt
```

## Architecture

### Adapter + Strategy Pattern

All transcription backends implement `TranscriptionAdapter`:

```python
class TranscriptionAdapter(ABC):
    @abstractmethod
    def transcribe(self, audio_file, model, language=None, write=print, temperature=0.0, **kwargs) -> Tuple[List[Segment], Any]: ...

    @abstractmethod
    def is_available(self) -> bool: ...

    @abstractmethod
    def get_model_names(self) -> List[str]: ...

    @property
    def prefix(self) -> str: ...      # e.g. "groq", "whispercpp"

    @property
    def display_name(self) -> str: ... # e.g. "Groq API", "whisper.cpp"
```

`TranscriptionContext` resolves model names and dispatches to the correct adapter:

```python
ctx = TranscriptionContext()

# Prefixed → routes to specific adapter
adapter, model = ctx.resolve("groq:whisper-large-v3")  # → (GroqAdapter, "whisper-large-v3")

# Bare name → default adapter (FasterWhisperAdapter)
adapter, model = ctx.resolve("large-v3")               # → (FasterWhisperAdapter, "large-v3")

# Transcribe through context (auto-dispatches)
segments, info = ctx.transcribe(audio_file="audio.wav", model_name="groq:whisper-large-v3")
```

### Auto-Discovery

Adapters are registered via the `@register_adapter` class decorator and auto-imported from the `adapters/` package at module load. Only adapters whose `is_available()` returns `True` are included in the active adapter map.

### Backward Compatibility

- Bare model names (no prefix) route to `FasterWhisperAdapter` — existing scripts and CLI usage work unchanged
- `fastwhisper.py`, `whispergui.py`, `wx.py` are now stubs that re-export from `ui/` — `python fastwhisper.py` still works
- `transcription_service.py` and `livestream_transcriber.py` are unaffected

## GUI Applications

Three GUI frontends with provider-grouped model dropdowns:

```bash
# PyQt6 (recommended)
python fastwhisper.py

# GTK4
python whispergui.py

# tkinter (fallback, no extra deps)
python wx.py
```

Model dropdowns show separator headers like `── Groq ──`, `── Deepgram ──` to organize models by provider.

## API Server

```bash
pip install -r requirements_api.txt
python start_api.py --host 0.0.0.0 --port 8000
```

API docs at http://localhost:8000/docs

### Caption endpoints

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/captions?url=…` | List caption tracks (human + automatic) without downloading anything |
| `GET /api/v1/captions?url=…&dest=name.srt` | Write the best track to `OUTPUT_DIR/captions/` and return its URL |
| `GET /api/v1/search/history` | This account's recent searches |
| `GET /api/v1/youtube/channels/search?q=…` | Find YouTube channels by name or @handle |
| `GET /api/v1/youtube/channel?channel=…` | Resolve a typed channel reference to a channel |
| `GET /api/v1/youtube/channel/videos?channel=…` | A channel's video list (cached 30 min; `?refresh=true`) |
| `GET/POST/DELETE /api/v1/youtube/subscriptions` | List / follow / unfollow channels |
| `GET /api/v1/youtube/feed` | Ranked videos from followed channels (local algorithm) |
| `POST /api/v1/search/history?q=…` | Record a search |

Human-made captions are preferred; automatic ones require
`allow_automatic=true`. Both the CLI and the Android app use these, so a
link that already has human captions never gets transcribed.

### Multi-model requests

The transcription request takes the same model plan the CLI does:

```json
{
  "source": "https://www.youtube.com/watch?v=L3MFjZXyMcI",
  "model_name": "small",
  "extra_models": ["base", "large-v3"],
  "model_strategy": "merge",
  "punctuation_model": "punct-en-2024-08-06",
  "vad_model": "silero"
}
```

`model_name` and `extra_models` form the ASR model list; each entry of
`extra_models` may itself hold a comma-separated list. `model_strategy`
is `first`, `best` or `merge`, and the `*_model` fields name the model
for each enrichment stage.

## Testing

```bash
# Run all unit tests (no API keys or audio needed)
python tests/run_tests.py

# List available adapters and their status
python tests/run_tests.py --list-adapters

# Test transcription with an audio file (all available adapters)
python tests/run_tests.py --audio path/to/audio.wav

# Test a specific model
python tests/run_tests.py --audio path/to/audio.wav --model groq:whisper-large-v3
python tests/run_tests.py --audio path/to/audio.wav --model large-v3

# Test with a specific language
python tests/run_tests.py --audio path/to/audio.wav --model deepgram:nova-2 --lang en

# Generate test audio files (requires ffmpeg)
python tests/run_tests.py --generate-audio

# Run adapter registry unit tests only
python tests/test_adapter_registry.py

# Run the multi-model / stage-model suite on its own
python tests/test_model_plan.py

# Test a single model directly
python tests/test_transcribe.py audio.wav groq:whisper-large-v3
python tests/test_transcribe.py audio.wav large-v3
python tests/test_transcribe.py audio.wav whispercpp:base --lang en
```

## Docker

```bash
make build
make start
make exec bash
make stop
```

## Development

### Adding a new adapter

1. Create `adapters/your_adapter.py`:

```python
from model import Segment, TranscriptionAdapter, register_adapter

@register_adapter
class YourAdapter(TranscriptionAdapter):
    @property
    def prefix(self) -> str:
        return "yourprefix"

    @property
    def display_name(self) -> str:
        return "Your Adapter"

    def is_available(self) -> bool:
        try:
            import your_dependency
            return True
        except ImportError:
            return bool(os.environ.get('YOUR_API_KEY'))

    def get_model_names(self) -> list:
        return ["model-a", "model-b"]

    def transcribe(self, audio_file, model, language=None, write=print, temperature=0.0, **kwargs):
        # ... your implementation ...
        return segments, info  # List[Segment], info object
```

2. Add model names to `ADAPTER_MODEL_NAMES` in `model.py`:

```python
"yourprefix:model-a",
"yourprefix:model-b",
```

3. The adapter is auto-discovered at import time. No other registration needed.

## License

See repository for license information.
