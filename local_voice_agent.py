#!/usr/bin/env python3
"""
Local Voice Agent (CPU-Only, 1 file)
- VAD: webrtcvad (tiny, fast)
- STT: faster-whisper (CPU via CTranslate2)
- LLM: Ollama (local)  -> http://localhost:11434  (install + run separately)
- TTS: Piper (CPU)     -> optional fallback to pyttsx3 if Piper not installed

Tested on Windows 10/11 (Python 3.10+). 
"""

import os
import sys
import time
import json
import queue
import struct
import shutil
import tempfile
import threading
import subprocess
from dataclasses import dataclass
from typing import Optional

import numpy as np
import sounddevice as sd
import webrtcvad
import requests

# -------- CONFIG --------
@dataclass
class Config:
    sample_rate: int = 16000              # 16 kHz mono is ideal for VAD + Whisper
    frame_ms: int = 30                    # 10/20/30 ms frames supported by WebRTC VAD
    vad_aggressiveness: int = 2           # 0-3 (3 = most aggressive, more likely to cut noise)
    min_voiced_ms: int = 200              # need this much speech to trigger a segment
    max_silence_ms: int = 600             # consider utterance ended after this much silence

    # STT (faster-whisper) model size: "tiny", "base", "small", "medium" (CPU: tiny/small recommended)
    whisper_model_name: str = "small"

    # LLM (Ollama) settings
    ollama_url: str = "http://localhost:11434/api/chat"
    ollama_model: str = "qwen2.5:3b"      # good quality on CPU; change to your installed model name
    ollama_system_prompt: str = (
        "You are a concise, friendly voice assistant. "
        "Answer briefly and clearly. Avoid long paragraphs."
    )

    # TTS (Piper): path to piper executable & ONNX voice model
    piper_path: str = r"piper"  # if in PATH, keep as 'piper'. Otherwise set full path, e.g. r"C:\Tools\piper.exe"
    piper_voice: str = r""      # e.g. r"C:\voices\en_US-amy-medium.onnx" (download a voice and set this)

    # Piper options (safe defaults)
    piper_length_scale: float = 1.0
    piper_noise_scale: float = 0.667
    piper_noise_w: float = 0.8

    # If Piper not found, fallback to pyttsx3 (lower quality but zero setup)
    enable_tts_fallback: bool = True

CFG = Config()
# ------------------------


def _int16_pcm_from_frames(frames: list[bytes]) -> bytes:
    """Concatenate raw audio frames (bytes) into 16-bit PCM bytes."""
    return b"".join(frames)


def _numpy_float32_from_pcm16(pcm: bytes) -> np.ndarray:
    """Convert 16-bit PCM bytes to float32 numpy array in [-1, 1]."""
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    return audio


class VADRecorder:
    """Collects audio from microphone, segments into utterances using WebRTC VAD."""
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.stream = None
        self.vad = webrtcvad.Vad(cfg.vad_aggressiveness)
        self.frame_size = int(cfg.sample_rate * cfg.frame_ms / 1000)
        self.frame_bytes = self.frame_size * 2  # 16-bit mono
        self._audio_q = queue.Queue()
        self._utterance_q = queue.Queue()
        self._stop = threading.Event()

    def start(self, device: Optional[int] = None):
        self.stream = sd.RawInputStream(
            samplerate=self.cfg.sample_rate,
            blocksize=self.frame_size,
            dtype="int16",
            channels=1,
            callback=self._audio_callback,
            device=device,
        )
        self.stream.start()
        threading.Thread(target=self._segmenter_loop, daemon=True).start()

    def stop(self):
        self._stop.set()
        if self.stream:
            self.stream.stop()
            self.stream.close()

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            print(f"[audio] {status}", file=sys.stderr)
        self._audio_q.put(bytes(indata))

    def _segmenter_loop(self):
        voiced_frames = []
        voiced_ms = 0
        silence_ms = 0
        in_speech = False
        last_time = time.time()

        frame_duration = self.cfg.frame_ms

        while not self._stop.is_set():
            try:
                frame = self._audio_q.get(timeout=0.1)
            except queue.Empty:
                continue

            is_speech = self.vad.is_speech(frame, self.cfg.sample_rate)

            if is_speech:
                voiced_frames.append(frame)
                voiced_ms += frame_duration
                silence_ms = 0
                if not in_speech and voiced_ms >= self.cfg.min_voiced_ms:
                    in_speech = True
                    # print("[VAD] Speech started")
            else:
                if in_speech:
                    silence_ms += frame_duration
                    if silence_ms >= self.cfg.max_silence_ms:
                        # end utterance
                        utter_pcm = _int16_pcm_from_frames(voiced_frames)
                        if len(utter_pcm) > 0:
                            self._utterance_q.put(utter_pcm)
                        # reset
                        voiced_frames.clear()
                        voiced_ms = 0
                        silence_ms = 0
                        in_speech = False
                        # print("[VAD] Speech ended")
                else:
                    # still in non-speech region, just reset counters
                    voiced_frames.clear()
                    voiced_ms = 0
                    silence_ms = 0

    def get_utterance(self, timeout: float = 0.1) -> Optional[bytes]:
        try:
            return self._utterance_q.get(timeout=timeout)
        except queue.Empty:
            return None


# ---- STT (faster-whisper) ----
# We import lazily to make startup faster & allow running without STT temporarily.
_whisper_model = None
def transcribe_pcm16(pcm_bytes: bytes, cfg: Config) -> str:
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel
        # CPU, int8
        _whisper_model = WhisperModel(cfg.whisper_model_name, device="cpu", compute_type="int8")
    audio = _numpy_float32_from_pcm16(pcm_bytes)
    segments, info = _whisper_model.transcribe(audio, language=None, beam_size=1)
    text = "".join(seg.text for seg in segments).strip()
    return text


# ---- LLM (Ollama) ----
def chat_ollama(prompt: str, cfg: Config) -> str:
    headers = {"Content-Type": "application/json"}
    body = {
        "model": cfg.ollama_model,
        "messages": [
            {"role": "system", "content": cfg.ollama_system_prompt},
            {"role": "user", "content": prompt},
        ],
        "stream": False
    }
    try:
        r = requests.post(cfg.ollama_url, headers=headers, data=json.dumps(body), timeout=120)
        r.raise_for_status()
        data = r.json()
        # Ollama /api/chat returns a dict with 'message': {'content': ...}
        content = data.get("message", {}).get("content", "").strip()
        if not content and isinstance(data, dict) and "response" in data:
            # some older endpoints return 'response'
            content = data.get("response", "").strip()
        return content or "(no response)"
    except Exception as e:
        return f"(LLM error: {e})"


# ---- TTS (Piper, fallback pyttsx3) ----
def have_piper(cfg: Config) -> bool:
    exe = shutil.which(cfg.piper_path) if os.path.basename(cfg.piper_path) == cfg.piper_path else cfg.piper_path
    if not exe or not os.path.exists(exe):
        return False
    return bool(cfg.piper_voice and os.path.exists(cfg.piper_voice))

def tts_with_piper(text: str, cfg: Config) -> Optional[bytes]:
    """
    Run Piper CLI to synthesize WAV bytes. Returns wav bytes or None on failure.
    """
    if not have_piper(cfg):
        return None
    exe = cfg.piper_path if os.path.isabs(cfg.piper_path) else shutil.which(cfg.piper_path)
    if not exe:
        return None
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        out_path = tf.name
    try:
        # Piper CLI flags (common recent builds):
        #   --model <onnx>  --output_file <wav>  --text "..." 
        # Optional: --length_scale, --noise_scale, --noise_w
        cmd = [
            exe, 
            "--model", cfg.piper_voice,
            "--output_file", out_path,
            "--text", text,
            "--length_scale", str(cfg.piper_length_scale),
            "--noise_scale", str(cfg.piper_noise_scale),
            "--noise_w", str(cfg.piper_noise_w),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        with open(out_path, "rb") as f:
            wav_bytes = f.read()
        return wav_bytes
    except Exception as e:
        print(f"[TTS] Piper error: {e}", file=sys.stderr)
        return None
    finally:
        try:
            os.remove(out_path)
        except Exception:
            pass

def tts_with_pyttsx3(text: str) -> Optional[bytes]:
    """
    As a last-resort fallback, synthesize with pyttsx3 (speaks directly; cannot easily capture WAV).
    We will just play it live via pyttsx3. Return None to signal 'already played'.
    """
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
        return None
    except Exception as e:
        print(f"[TTS] pyttsx3 error: {e}", file=sys.stderr)
        return None

def play_wav_bytes(wav_bytes: bytes):
    # Minimal WAV reader for PCM 16-bit
    import io
    import wave
    with wave.open(io.BytesIO(wav_bytes), 'rb') as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        width = wf.getsampwidth()
        assert width == 2, "Expect 16-bit PCM WAV"
        data = wf.readframes(wf.getnframes())
        # Convert to int16 numpy
        audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        if ch == 2:
            audio = audio.reshape(-1, 2)
        else:
            audio = audio.reshape(-1, 1)
        sd.play(audio, sr)
        sd.wait()


def main():
    print("=== Local Voice Agent (CPU-only) ===")
    print("Setup checklist:")
    print(" 1) Install Ollama and pull a small model:   ollama pull qwen2.5:3b")
    print("    Then start Ollama (it usually runs automatically on Windows).")
    print(" 2) Install Piper + download a voice (set CFG.piper_voice path).")
    print(" 3) pip install -U webrtcvad sounddevice faster-whisper requests numpy\n")
    print("Press ENTER to start listening. Speak a sentence, pause to let it respond. Ctrl+C to exit.")
    input()

    rec = VADRecorder(CFG)
    try:
        rec.start()
        print("[Ready] Listening... (speak, then pause)")
        while True:
            utt = rec.get_utterance(timeout=0.1)
            if utt is None:
                continue

            # STT
            print("\n[STT] Transcribing...")
            text = transcribe_pcm16(utt, CFG)
            if not text:
                print("[STT] (empty)")
                continue
            print(f"YOU: {text}")

            # LLM
            print("[LLM] Thinking...")
            reply = chat_ollama(text, CFG)
            print(f"BOT: {reply}")

            # TTS
            print("[TTS] Speaking...")
            wav = tts_with_piper(reply, CFG)
            if wav is not None:
                play_wav_bytes(wav)
            else:
                # Piper unavailable -> try pyttsx3 fallback if enabled
                if CFG.enable_tts_fallback:
                    _ = tts_with_pyttsx3(reply)
                else:
                    print("(TTS disabled; install Piper or enable fallback)")

            print("\n[Ready] Listening...")

    except KeyboardInterrupt:
        print("\nExiting...")
    finally:
        rec.stop()


if __name__ == "__main__":
    main()
