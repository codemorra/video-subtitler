# Video Subtitler

`subtitler` is a Linux command line tool that adds subtitles to videos in other languages. It transcribes speech locally with [faster-whisper](https://github.com/SYSTRAN/faster-whisper), translates the subtitles with a local LLM via [Ollama](https://ollama.com), and embeds them as soft subtitle tracks into a copy of the video. Nothing is sent to cloud services.

The application was developed with the assistance of an AI coding agent.

## Features

- Speech to SRT with word-level timing, so subtitles appear when the words are spoken
- Translation of SRT files or embedded text subtitle tracks into one or more languages
- Embedding as soft subtitle tracks into MP4 and MKV without re-encoding
- All steps in one command, for single files or whole directories

## Requirements

- Linux, Python 3.11 or newer, [uv](https://docs.astral.sh/uv/)
- `ffmpeg` and `ffprobe` in `PATH`
- A running Ollama server with a model that supports structured output. `translategemma:27b` gave the best results in testing; smaller models work but make more mistakes.

Whisper runs on the CPU. The Whisper model (default `large-v3-turbo`) is downloaded on first use.

## Installation

From a clone of this repository:

```sh
uv tool install .
```

## Setup

```sh
subtitler config
```

The interactive setup asks for the Ollama URL, lets you pick one of the installed Ollama models and the Whisper model. It also starts automatically the first time a command needs a model. Settings are stored in `~/.config/video-subtitler/config.toml` (or under `$XDG_CONFIG_HOME`).

```sh
subtitler config --show                            # print all settings
subtitler config ollama_model translategemma:12b   # change one setting
```

## Usage

All in one pass:

```sh
subtitler run video.mp4 --to de       # → video.de.mp4
subtitler run videos/ --to de,en      # → <name>.subs.mp4 for every video
```

The output gets a track per target language (the first is the default track) and, when the audio was transcribed, a track in the original language (`--no-original` leaves it out). If the video already has text subtitles, they are translated instead of transcribing the audio (`--source audio` forces transcription). Target languages the video already has are left out.

Step by step:

```sh
subtitler transcribe video.mp4                       # → video.es.srt
subtitler translate video.es.srt --to de,en          # → video.de.srt, video.en.srt
subtitler mux video.mp4 video.de.srt video.en.srt    # → video.subs.mp4
```

Languages are ISO 639-1 codes (`de`, `en`, `es`, ...). The language is detected automatically; `--from` sets it when detection fails. `subtitler <command> --help` lists all options.

### Music

For songs, add `--music`. It keeps sung passages that the speech filter would otherwise drop. For songs in several languages, leave out `--from` and let Whisper detect the language.

### Output files

Outputs are written next to the input unless `-o` names a file or directory. Existing outputs are skipped unless `--overwrite` is given. Input files are never modified or overwritten, not even with `--overwrite`.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details. Dependencies retain their respective licenses.
