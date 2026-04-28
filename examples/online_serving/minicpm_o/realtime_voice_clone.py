"""Realtime voice-clone demo for MiniCPM-o 4.5.

Sends a voice reference WAV to the vllm-omni ``/v1/realtime`` server via
``session.update.session.ref_audio``, then streams an input audio prompt
and writes the cloned-voice response to disk.

The Realtime backend's omni pipeline is **audio-driven**: the model
responds to audio input only. It does not accept ``conversation.item.create``
text turns. To use a text prompt, render it with any TTS first (e.g. the
server's own ``/v1/audio/speech``) and feed the resulting PCM here.

Server::

    vllm serve openbmb/MiniCPM-o-4_5 --omni --trust-remote-code \\
        --stage-configs-path \\
        vllm_omni/model_executor/stage_configs/minicpmo_async_chunk.yaml

Run::

    python realtime_voice_clone.py \\
        --ref-audio /path/to/reference.wav \\
        --input-audio /path/to/question.wav \\
        --output cloned-response.wav

The reference WAV is base64-encoded inline (4 MiB cap, override with
``MINICPM_O_REF_AUDIO_MAX_BYTES``). The input audio is resampled here to
16 kHz mono PCM16 — the format the server expects on
``input_audio_buffer.append``. The output is written at 24 kHz, the
sample rate the Realtime omni pipeline emits on ``response.audio.delta``.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import wave
from pathlib import Path

import websockets


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _b64_decode(s: str) -> bytes:
    return base64.b64decode(s)


def _read_wav_as_pcm16_16k(path: Path) -> bytes:
    """Read any mono/stereo WAV and downmix + resample to 16 kHz PCM16.

    Uses ``librosa`` (already a vllm-omni runtime dep) for decode +
    resample so the example stays Python-3.13-compatible (PEP 594 removed
    the stdlib ``audioop`` module in 3.13).
    """
    import numpy as np
    import librosa

    samples, _ = librosa.load(str(path), sr=16000, mono=True)
    pcm16 = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    return pcm16.tobytes()


async def run(args: argparse.Namespace) -> None:
    ref_audio_b64 = _b64(Path(args.ref_audio).read_bytes())
    input_pcm16 = _read_wav_as_pcm16_16k(Path(args.input_audio))
    pcm16_chunks: list[bytes] = []

    uri = f"ws://{args.host}:{args.port}/v1/realtime?model={args.model}"
    async with websockets.connect(uri, max_size=None) as ws:
        # 1. Wait for session.created.
        while True:
            evt = json.loads(await ws.recv())
            if evt.get("type") == "session.created":
                break
            if evt.get("type") == "error":
                raise SystemExit(f"server error during handshake: {evt}")

        # 2. Configure session: voice clone reference + system instructions.
        await ws.send(json.dumps({
            "type": "session.update",
            "session": {
                "instructions": args.instructions,
                "ref_audio": ref_audio_b64,
                "modalities": ["text", "audio"],
                "input_audio_format": "pcm16",
                "output_audio_format": "pcm16",
                "turn_detection": {"type": "server_vad"},
            },
        }))

        # 3. Stream input audio in 320 ms chunks (10 240 samples × 2 bytes).
        chunk_bytes = 16000 * 2 * 0.32
        chunk_bytes = int(chunk_bytes - (chunk_bytes % 2))
        for offset in range(0, len(input_pcm16), chunk_bytes):
            await ws.send(json.dumps({
                "type": "input_audio_buffer.append",
                "audio": _b64(input_pcm16[offset:offset + chunk_bytes]),
            }))

        # 4. Commit — server-VAD will trigger response generation.
        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

        # 5. Drain response stream.
        async for raw in ws:
            evt = json.loads(raw)
            t = evt.get("type", "")
            if t == "response.audio.delta":
                pcm16_chunks.append(_b64_decode(evt["delta"]))
            elif t == "response.audio_transcript.delta":
                print(evt.get("delta", ""), end="", flush=True)
            elif t == "response.done":
                print()
                break
            elif t == "error":
                raise SystemExit(f"server error: {evt}")

    if not pcm16_chunks:
        raise SystemExit("no audio received from server")

    pcm16 = b"".join(pcm16_chunks)
    out_path = Path(args.output)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(args.sample_rate)
        wf.writeframes(pcm16)
    print(f"wrote {out_path} ({len(pcm16)} bytes PCM16 @ {args.sample_rate} Hz)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--model", default="openbmb/MiniCPM-o-4_5")
    p.add_argument("--ref-audio", required=True, help="path to reference WAV")
    p.add_argument(
        "--input-audio",
        required=True,
        help="path to input audio WAV (resampled to 16 kHz mono PCM16 here)",
    )
    p.add_argument(
        "--instructions",
        default="You are a helpful assistant. Reply in a single short sentence.",
    )
    p.add_argument("--output", default="cloned-response.wav")
    p.add_argument(
        "--sample-rate",
        type=int,
        default=24000,
        help="output sample rate; the omni pipeline emits 24 kHz PCM16",
    )
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
