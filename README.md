# Voice Agent

A fully local voice assistant for Apple Silicon Macs. No API keys, no cloud, no cost: everything runs on your machine.

```
Mic → faster-whisper (speech-to-text) → Llama 3.2 3B via MLX (LLM) → macOS `say` (text-to-speech) → Speaker
```

By default the agent answers in the most dramatic way possible. Change `INSTRUCTIONS` in `voice_agent.py` to give it a different personality.

## Requirements

- A Mac with Apple Silicon (M1 or later). MLX does not run on Intel Macs.
- Python 3.12
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- About 2 GB of free disk space for the model; 8 GB of RAM is enough
- A working microphone, and permission for your terminal to use it

## Setup

```bash
git clone https://github.com/Taniyakaur/voice_agent voice_agent
cd voice_agent
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
```

## Usage

```bash
.venv/bin/python voice_agent.py
```

On the first run, the Llama model (~2 GB) and the Whisper model download automatically. After that:

1. **Calibration:** stay quiet for about 1.5 seconds while the agent measures background noise.
2. **Talk:** speak normally. A pause of about 1 second ends your turn.
3. **Listen:** the agent prints the transcript and reply, then speaks the reply aloud.
4. Press **Ctrl+C** to quit.

The mic is not recorded while the agent is speaking, so it won't respond to itself.

> On the first run, macOS may ask your terminal app for microphone access. If nothing happens when you speak, check **System Settings → Privacy & Security → Microphone**.

## Configuration

All settings are constants at the top of `voice_agent.py`:

| Setting | Default | Description |
| --- | --- | --- |
| `INSTRUCTIONS` | dramatic replies | System prompt that sets the agent's personality |
| `LLM_MODEL` | `mlx-community/Llama-3.2-3B-Instruct-4bit` | Any MLX-compatible chat model from Hugging Face |
| `WHISPER_MODEL` | `base` | `tiny`, `base`, `small` or `medium`. Larger models are more accurate but slower |
| `MAX_HISTORY_TURNS` | `10` | Number of recent exchanges kept as conversation context |
| `SILENCE_THRESHOLD` | `None` | `None` auto-calibrates at startup. Set a number (e.g. `0.01`) to fix it |
| `SILENCE_SECONDS` | `1.0` | How long a pause has to be to end your turn |
| `MAX_SECONDS` | `30` | Maximum length of a single utterance |

## Troubleshooting

- **The agent never stops listening:** background noise is above the threshold. Move somewhere quieter, or set `SILENCE_THRESHOLD` to a higher value.
- **The agent doesn't hear you:** the threshold is too high, or the terminal has no microphone permission. Lower `SILENCE_THRESHOLD` or check your privacy settings.
- **Transcripts are inaccurate:** try `WHISPER_MODEL = "small"`.
- **Replies are slow:** use a smaller model, or lower `MAX_HISTORY_TURNS`.

## Project structure

```
voice_agent.py     # the whole agent: recording, transcription, generation, speech
requirements.txt   # Python dependencies
```
