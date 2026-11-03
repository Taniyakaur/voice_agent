"""
Fully local voice agent - no API keys, no cost.

  Mic -> faster-whisper (local STT) -> Llama via MLX (local LLM) -> macOS `say` (TTS) -> Speaker

Setup (Apple Silicon Mac):
  uv venv --python 3.12 .venv && uv pip install -r requirements.txt
  .venv/bin/python voice_agent.py      # first run downloads the model (~2 GB)
"""
import queue
import subprocess

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from mlx_lm import generate, load

INSTRUCTIONS = (
    "Please respond to me in the most dramatic way possible. "
    "Keep replies to a few sentences, since they will be spoken aloud."
)
LLM_MODEL = "mlx-community/Llama-3.2-3B-Instruct-4bit"  # ~2 GB, fits in 8 GB RAM
MAX_HISTORY_TURNS = 10           # keep recent turns only, so prompts stay fast
WHISPER_MODEL = "base"           # tiny / base / small / medium

SAMPLE_RATE = 16000
BLOCK_SECONDS = 0.1
SILENCE_THRESHOLD = None         # None = auto-calibrate at startup; or set a number like 0.01
SILENCE_SECONDS = 1.0            # pause length that ends your turn
MAX_SECONDS = 30


def calibrate_threshold(seconds: float = 1.5) -> float:
    """Measure background noise and return a speech threshold just above it."""
    blocksize = int(SAMPLE_RATE * BLOCK_SECONDS)
    audio = sd.rec(int(SAMPLE_RATE * seconds), samplerate=SAMPLE_RATE,
                   channels=1, dtype="float32")
    sd.wait()
    blocks = audio[: len(audio) // blocksize * blocksize].reshape(-1, blocksize)
    noise = float(np.percentile(np.sqrt(np.mean(blocks ** 2, axis=1)), 90))
    return max(noise * 2.5, 0.002)


def record_utterance(threshold: float) -> np.ndarray:
    """Wait for speech, record until the user pauses, return 16 kHz mono audio."""
    q: queue.Queue = queue.Queue()
    blocksize = int(SAMPLE_RATE * BLOCK_SECONDS)

    def callback(indata, frames, time, status):
        q.put(indata.copy())

    chunks, started, silence = [], False, 0.0
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                        blocksize=blocksize, callback=callback):
        while True:
            chunk = q.get()
            loud = np.sqrt(np.mean(chunk ** 2)) > threshold
            if loud:
                started, silence = True, 0.0
            elif started:
                silence += BLOCK_SECONDS
            if started:
                chunks.append(chunk)
                if silence >= SILENCE_SECONDS or len(chunks) * BLOCK_SECONDS >= MAX_SECONDS:
                    break
    return np.concatenate(chunks).flatten()


def on_transcript(role: str, content: str) -> None:
    print(f"{role}: {content}")


def main() -> None:
    print("Loading models...")
    llm, tokenizer = load(LLM_MODEL)
    stt = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    history = []

    if SILENCE_THRESHOLD is None:
        print("Calibrating mic - stay quiet for a moment...")
        threshold = calibrate_threshold()
    else:
        threshold = SILENCE_THRESHOLD
    print(f"Speech threshold: {threshold:.4f}")

    print("Listening... speak, then pause. Ctrl+C to quit.")
    try:
        while True:
            audio = record_utterance(threshold)
            segments, _ = stt.transcribe(audio, vad_filter=True)
            text = " ".join(s.text.strip() for s in segments).strip()
            if not text:
                continue
            on_transcript("user", text)
            history.append({"role": "user", "content": text})

            history = history[-MAX_HISTORY_TURNS * 2:]
            prompt = tokenizer.apply_chat_template(
                [{"role": "system", "content": INSTRUCTIONS}] + history,
                add_generation_prompt=True,
            )
            reply = generate(llm, tokenizer, prompt=prompt, max_tokens=200).strip()
            history.append({"role": "assistant", "content": reply})
            on_transcript("assistant", reply)

            subprocess.run(["say", reply])  # blocks, so the mic doesn't hear the agent
    except KeyboardInterrupt:
        print("\nBye!")


if __name__ == "__main__":
    main()
