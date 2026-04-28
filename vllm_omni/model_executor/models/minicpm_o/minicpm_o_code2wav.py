# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 The OpenBMB Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Inference-only MiniCPM-o 4.5 Code2Wav stage (CosyVoice2 + HiFi-GAN).

MiniCPM-o 4.5 bundles CosyVoice2 weights in:
    {model_dir}/assets/token2wav/flow.yaml   — model architecture config
    {model_dir}/assets/token2wav/flow.pt     — CosyVoice2 flow model weights
    {model_dir}/assets/token2wav/hift.pt     — HiFi-GAN vocoder weights

These are loaded via minicpmo-utils (pip install minicpmo-utils) which
provides stepaudio2.cosyvoice2.* CosyVoice2 implementation.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.logger import init_logger

logger = init_logger(__name__)


class MiniCPMOCode2Wav(nn.Module):
    """MiniCPM-o 4.5 Code2Wav: audio codec tokens → waveform.

    Stage 3 of the 3-stage vllm-omni pipeline:
      Stage 1 (Thinker): vision + audio + text → token hidden states
      Stage 2 (Talker):  TTS hidden states → audio codec tokens (s3tokenizer)
      Stage 3 (Code2Wav): codec tokens → waveform via CosyVoice2 + HiFi-GAN

    The CosyVoice2 flow model and HiFi-GAN are stored as non-Module attributes
    (bypassing nn.Module parameter tracking) because they are loaded from
    separate .pt files with yaml-driven architecture, not from the main
    HF safetensors checkpoint.  vllm's post-load parameter check passes
    because this module has no registered nn.Module parameters.

    Requires: pip install minicpmo-utils
    """

    input_modalities = "audio"

    def __init__(
        self,
        *,
        vllm_config: VllmConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()

        self._model_dir: str | None = None
        if vllm_config is not None:
            model_id = vllm_config.model_config.model
            # Resolve HF model ID to local snapshot directory
            if os.path.isdir(model_id):
                self._model_dir = model_id
            else:
                try:
                    from huggingface_hub import snapshot_download
                    self._model_dir = snapshot_download(
                        model_id,
                        local_files_only=True,  # Don't re-download
                    )
                except Exception:
                    self._model_dir = model_id  # Fallback
        # Flow and HiFi-GAN loaded lazily in load_from_directory().
        # Stored via __dict__ to bypass nn.Module's __setattr__ and keep
        # them out of state_dict() / named_parameters().
        self.__dict__["_flow"] = None
        self.__dict__["_hift"] = None
        self.__dict__["_spk_embed_dim"] = None
        self.__dict__["_spk_embed"] = None  # Cached speaker embedding (loaded once)
        # Voice-clone cache. None ⇒ default-voice path. Populated either by
        # env var ``MINICPM_O_DEFAULT_REF_AUDIO`` at load_from_directory time
        # (server-startup default) or per-session via the ``ref_audio`` entry
        # in ``runtime_additional_information`` from omni_connection.py.
        self.__dict__["_default_voice_cache"] = None
        # NOTE: `self._model_dir` is initialised by the resolver at
        # lines 70-84 above (via huggingface snapshot or local path) — do
        # NOT reset it here, that would clobber the pre-init resolution and
        # cause `load_weights()` to skip with "model_dir not set".

    def _get_token2wav_dir(self, model_dir: str) -> str:
        return os.path.join(model_dir, "assets", "token2wav")

    def load_from_directory(self, model_dir: str, device: torch.device) -> None:
        """Load CosyVoice2 flow model and HiFi-GAN from assets/token2wav/.

        Uses minicpmo-utils (stepaudio2) for the CosyVoice2 implementation.
        """
        try:
            from hyperpyyaml import load_hyperpyyaml
            from stepaudio2.flashcosyvoice.modules.hifigan import HiFTGenerator
            from stepaudio2.token2wav import _setup_cosyvoice2_alias
        except ImportError as e:
            raise ImportError(
                "MiniCPM-o Code2Wav requires minicpmo-utils. "
                "Install with: pip install minicpmo-utils"
            ) from e

        # Register cosyvoice2 module aliases required by hyperpyyaml
        _setup_cosyvoice2_alias()

        token2wav_dir = self._get_token2wav_dir(model_dir)
        flow_yaml = os.path.join(token2wav_dir, "flow.yaml")
        flow_pt = os.path.join(token2wav_dir, "flow.pt")
        hift_pt = os.path.join(token2wav_dir, "hift.pt")

        # Load CosyVoice2 flow model (architecture from yaml, weights from pt)
        with open(flow_yaml) as f:
            configs = load_hyperpyyaml(f)
            flow = configs["flow"]
        flow.load_state_dict(
            torch.load(flow_pt, map_location=device, weights_only=True),
            strict=True,
        )
        flow.eval()  # GPU move deferred to first forward() call
        self.__dict__["_flow"] = flow

        # Extract speaker embedding dimension from flow model
        if hasattr(flow, "spk_embed_affine_layer"):
            self.__dict__["_spk_embed_dim"] = flow.spk_embed_affine_layer.in_features
        else:
            self.__dict__["_spk_embed_dim"] = 192
            logger.warning(
                "MiniCPMOCode2Wav: could not determine spk_embed_dim from "
                "flow model, falling back to 192."
            )

        # Stream cache infra (mirrors stepaudio2.token2wav.Token2wav constants).
        # CosyVoice2 mel rate is 50 Hz @ 24 kHz wave → 480 samples / mel frame.
        # mel_cache_len=8 keeps 160 ms of mel context across chunk boundaries
        # for HiFi-GAN; source/speech caches scale to that mel cache.
        # speech_window is a Hamming overlap window for crossfade in
        # ``fade_in_out``.
        self.__dict__["_mel_cache_len"] = 8
        self.__dict__["_source_cache_len"] = 8 * 480
        _hw_np = np.hamming(2 * 8 * 480).astype(np.float32)
        self.__dict__["_speech_window"] = torch.from_numpy(_hw_np)  # CPU; moved on first forward
        # Per-request streaming state, keyed by ``request_id``:
        #   value = {"flow_cache": dict, "hift_cache": dict, "spk_emb": tensor,
        #            "prompt_mels_len": int}
        # Built lazily on the first chunk (when request_id appears for the
        # first time and voice_cache is set / default), updated in-place per
        # chunk, and dropped when ``last_chunk=True`` is passed.
        self.__dict__["_stream_caches"] = {}

        # Load HiFi-GAN vocoder (strips 'generator.' prefix from checkpoint keys)
        hift = HiFTGenerator()
        hift_ckpt = torch.load(hift_pt, map_location=device, weights_only=True)
        hift_state_dict = {
            k.replace("generator.", ""): v for k, v in hift_ckpt.items()
        }
        hift.load_state_dict(hift_state_dict, strict=True)
        # HiFi-GAN uses float32 internally (SineGenerator produces float32 sine
        # waves that must match linear layer dtypes).  Keep in float32 regardless
        # of the main model dtype.
        hift.float().eval()  # GPU move deferred to first forward() call
        self.__dict__["_hift"] = hift

        # Load speaker embedding once at weight-load time (not on every forward).
        # Stored via __dict__ to bypass nn.Module parameter tracking.
        spk_dim = self.__dict__["_spk_embed_dim"]
        _spk_file = Path(__file__).parent / "female_spk_embedding.npy"
        try:
            _spk_np = np.load(str(_spk_file)).astype(np.float32)
            _spk_embed = torch.from_numpy(_spk_np).unsqueeze(0)
            if _spk_embed.shape[1] != spk_dim:
                logger.warning(
                    "MiniCPMOCode2Wav: female_spk_embedding dim %d != expected %d, using zeros",
                    _spk_embed.shape[1], spk_dim,
                )
                _spk_embed = torch.zeros(1, spk_dim)
        except Exception:  # FileNotFoundError, IOError, corrupted .npy, etc.
            _spk_embed = torch.zeros(1, spk_dim)
        self.__dict__["_spk_embed"] = _spk_embed

        logger.info(
            "MiniCPMOCode2Wav: loaded CosyVoice2 flow + HiFi-GAN from %s",
            token2wav_dir,
        )

        # Server-startup default voice clone.
        # Env var ``MINICPM_O_DEFAULT_REF_AUDIO`` points to a WAV (any sample
        # rate; the helper resamples to 16 kHz / 24 kHz internally). When set,
        # every request that does not carry its own per-session voice_cache
        # gets cloned to this voice instead of the bundled default. Per-session
        # overrides via ``runtime_additional_information.ref_audio`` take
        # precedence over this default; changing the env var requires restart.
        default_ref = os.environ.get("MINICPM_O_DEFAULT_REF_AUDIO", "").strip()
        if default_ref and os.path.exists(default_ref):
            try:
                up_rate = int(getattr(flow, "up_rate", 2))
                self.__dict__["_default_voice_cache"] = self._build_voice_cache_from_wav(
                    default_ref,
                    device=device,
                    up_rate=up_rate,
                )
                logger.info(
                    "MiniCPMOCode2Wav: voice clone enabled — server default ref=%s "
                    "(spk_emb shape=%s, prompt_mels shape=%s)",
                    default_ref,
                    tuple(self.__dict__["_default_voice_cache"]["spk_emb"].shape),
                    tuple(self.__dict__["_default_voice_cache"]["prompt_mels"].shape),
                )
            except Exception as e:
                logger.warning(
                    "MiniCPMOCode2Wav: failed to build default voice cache "
                    "from %s — falling back to bundled female_spk_embedding: %s",
                    default_ref, e,
                )
                self.__dict__["_default_voice_cache"] = None
        elif default_ref:
            logger.warning(
                "MiniCPMOCode2Wav: MINICPM_O_DEFAULT_REF_AUDIO=%s does not exist; "
                "falling back to bundled female_spk_embedding.",
                default_ref,
            )

    def get_or_build_cache(self, ref_audio: str | bytes) -> dict:
        """Resolve a per-session voice clone cache.

        Accepts a base64-encoded WAV or raw WAV bytes. Hashes the raw bytes
        and routes through the shared :class:`VoiceEmbeddingCache` (true LRU
        with ``threading.Lock``, configurable via
        ``MINICPM_O_VOICE_CACHE_MAX`` env var, default 16). Same reference
        reused across many chunks rebuilds nothing.

        Returns the same dict shape as :meth:`_build_voice_cache_from_wav`.
        """
        import base64
        import hashlib
        import tempfile

        from vllm_omni.utils.voice_cache import VoiceEmbeddingCache

        if isinstance(ref_audio, str):
            try:
                ref_bytes = base64.b64decode(ref_audio)
            except Exception:
                raise ValueError("ref_audio str must be base64-encoded WAV") from None
        elif isinstance(ref_audio, (bytes, bytearray)):
            ref_bytes = bytes(ref_audio)
        else:
            raise TypeError(f"ref_audio must be str(b64) or bytes, got {type(ref_audio)}")

        # Resolve / lazy-create the shared LRU store. Bound by the
        # ``MINICPM_O_VOICE_CACHE_MAX`` env var (default 16) so a long-lived
        # worker handling many distinct refs can't grow without bound.
        cache: VoiceEmbeddingCache | None = self.__dict__.get("_voice_cache_store")
        if cache is None:
            max_entries = int(os.environ.get("MINICPM_O_VOICE_CACHE_MAX", "16"))
            cache = VoiceEmbeddingCache(max_entries=max_entries)
            self.__dict__["_voice_cache_store"] = cache

        key = "minicpm_o:" + hashlib.sha256(ref_bytes).hexdigest()
        hit = cache.get(key)
        if hit is not None:
            return hit

        # Cache miss — build the artifacts. Resolve flow's device + up_rate.
        flow = self.__dict__.get("_flow")
        if flow is None:
            raise RuntimeError(
                "MiniCPMOCode2Wav.get_or_build_cache called before "
                "load_from_directory()"
            )
        try:
            device = next(flow.parameters()).device
        except StopIteration:
            try:
                device = next(flow.buffers()).device
            except StopIteration:
                device = torch.device("cpu")
        up_rate = int(getattr(flow, "up_rate", 2))

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
            fh.write(ref_bytes)
            tmp_path = fh.name
        try:
            voice_cache = self._build_voice_cache_from_wav(
                tmp_path, device=device, up_rate=up_rate
            )
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        cache.put(key, voice_cache)
        stats = cache.stats()
        logger.info(
            "MiniCPMOCode2Wav: voice cache built sha=%s spk_emb=%s prompt_mels=%s "
            "(cache stats: %s)",
            key.split(":")[-1][:12],
            tuple(voice_cache["spk_emb"].shape),
            tuple(voice_cache["prompt_mels"].shape),
            stats,
        )
        return voice_cache

    def _build_voice_cache_from_wav(
        self,
        prompt_wav_path: str,
        device: torch.device,
        up_rate: int,
    ) -> dict:
        """Build a CosyVoice2 voice-cloning cache from a reference WAV.

        Standalone equivalent of ``stepaudio2.token2wav.Token2wav._prepare_prompt``
        that does NOT instantiate a full ``Token2wav`` (avoiding a duplicate
        ``flow``/``hift`` GPU footprint, ~700 MB). Only needs the s3tokenizer
        and the CAMPPlus ONNX session, which are loaded transiently.

        Returns a dict the ``forward()`` voice_cache contract expects:
        ``prompt_speech_tokens``, ``prompt_speech_tokens_lens``, ``prompt_mels``,
        ``prompt_mels_lens``, ``spk_emb``. All tensors are on CPU and moved to
        the model device per ``forward()`` call (mirrors the ``_spk_embed``
        ``__dict__`` storage trick).
        """
        try:
            import s3tokenizer
            import librosa
            import torchaudio.compliance.kaldi as kaldi
            import onnxruntime
            from stepaudio2.flashcosyvoice.utils.audio import mel_spectrogram
        except ImportError as e:
            raise ImportError(
                "Voice-clone reference extraction requires minicpmo-utils, "
                "s3tokenizer, librosa, and onnxruntime. "
                "Install with: pip install minicpmo-utils s3tokenizer "
                "librosa onnxruntime"
            ) from e

        token2wav_dir = self._get_token2wav_dir(self._model_dir)

        # Lazy-load sub-models (one-shot per voice change). Force float32
        # explicitly — vllm engine sets default dtype to bf16 model-wide,
        # but s3tokenizer's mel quantizer expects float32 inputs and
        # parameters (mismatch raises "mixed dtype (CPU): expect parameter
        # to have scalar type of Float").
        audio_tokenizer = (
            s3tokenizer.load_model(
                f"{token2wav_dir}/speech_tokenizer_v2_25hz.onnx"
            )
            .float()
            .to(device)
            .eval()
        )
        option = onnxruntime.SessionOptions()
        option.graph_optimization_level = (
            onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        option.intra_op_num_threads = 1
        spk_model = onnxruntime.InferenceSession(
            f"{token2wav_dir}/campplus.onnx",
            sess_options=option,
            providers=["CPUExecutionProvider"],
        )

        # 16 kHz path: s3tokenizer codec + CAMPPlus speaker x-vector.
        # Use librosa for the load (already a transitive dep) instead of
        # s3tokenizer.load_audio — the s3tokenizer loader hits torchaudio.io
        # which requires libtorchcodec, not in this venv.
        audio_np = librosa.load(prompt_wav_path, sr=16000, mono=True)[0]
        audio = torch.from_numpy(audio_np)  # [T]
        mels = s3tokenizer.log_mel_spectrogram(audio)
        mels, mels_lens = s3tokenizer.padding([mels])
        prompt_speech_tokens, prompt_speech_tokens_lens = audio_tokenizer.quantize(
            mels.to(device), mels_lens.to(device)
        )

        spk_feat = kaldi.fbank(
            audio.unsqueeze(0),
            num_mel_bins=80,
            dither=0,
            sample_frequency=16000,
        )
        spk_feat = spk_feat - spk_feat.mean(dim=0, keepdim=True)
        spk_emb = torch.tensor(
            spk_model.run(
                None,
                {spk_model.get_inputs()[0].name: spk_feat.unsqueeze(0).cpu().numpy()},
            )[0],
            device=device,
        )

        # 24 kHz path: prompt mel spectrogram (HiFi-GAN's conditioning grid).
        # Use librosa for the load+resample (already a transitive dep) instead
        # of torchaudio.load — torchaudio's default loader requires
        # libtorchcodec which is not in this venv.
        audio_24k = librosa.load(prompt_wav_path, sr=24000, mono=True)[0]
        audio_t = torch.from_numpy(audio_24k).unsqueeze(0)  # [1, T]
        prompt_mel = mel_spectrogram(audio_t).transpose(1, 2).squeeze(0)
        prompt_mels = prompt_mel.unsqueeze(0).to(device)
        prompt_mels_lens = torch.tensor(
            [prompt_mels.shape[1]], dtype=torch.int32, device=device
        )
        # Pad mel grid to match `prompt_speech_tokens.shape[1] * flow.up_rate`
        # so flow's diffusion conds align with codec token positions.
        prompt_mels = torch.nn.functional.pad(
            prompt_mels,
            (
                0, 0,
                0, prompt_speech_tokens.shape[1] * up_rate - prompt_mels.shape[1],
            ),
            mode="replicate",
        )

        # Free sub-model memory; helper is one-shot per ref change. Without
        # the explicit cuda cache release, repeated voice changes leak
        # ~50 MB GPU each (s3tokenizer model staged on cuda).
        del audio_tokenizer
        del spk_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Move all to CPU; forward() will .to(device) per call.
        return {
            "prompt_speech_tokens": prompt_speech_tokens.detach().cpu(),
            "prompt_speech_tokens_lens": prompt_speech_tokens_lens.detach().cpu(),
            "prompt_mels": prompt_mels.detach().cpu(),
            "prompt_mels_lens": prompt_mels_lens.detach().cpu(),
            "spk_emb": spk_emb.detach().cpu(),
        }

    def forward(
        self,
        codes: torch.Tensor,
        n_timesteps: int = 10,
        left_context_size: int = 0,
        voice_cache: dict | None = None,
        request_id: str | None = None,
        last_chunk: bool = False,
    ) -> torch.Tensor:
        """Convert s3tokenizer codec tokens to audio waveform.

        Args:
            codes:       [batch, seq_len] — audio token IDs from Talker
            n_timesteps: Diffusion steps for the flow model (default 10)
            left_context_size: Number of frames preserved from previous chunk
                (only used by the legacy sync streaming path).
            voice_cache: Optional dict for reference-audio voice cloning. Keys:
                - ``prompt_speech_tokens``: int32 ``[1, T_tok]``
                - ``prompt_speech_tokens_lens``: int32 ``[1]``
                - ``prompt_mels``:   float ``[1, T_mel, 80]``
                - ``prompt_mels_lens``: int32 ``[1]``
                - ``spk_emb``:       float ``[1, spk_dim]``
                When provided, replaces the default empty-prompt + frozen
                ``female_spk_embedding`` conditioning.
            request_id: Per-request key for the cache-based streaming path. If
                supplied (and we have a voice_cache to seed the prompt), the
                forward routes through ``flow.setup_cache`` (first chunk) +
                ``flow.inference_chunk`` (per chunk) + HiFi-GAN with cached
                mel/source/speech and a Hamming overlap fade between chunks
                — mirroring ``stepaudio2.token2wav.Token2wav.stream``. This
                eliminates the per-chunk vocoder transient at the boundary
                that produced an audible "tok-tok" click in the legacy
                ``left_context_size`` workaround. ``None`` → legacy path.
            last_chunk: When True (paired with ``request_id``), emits the
                trailing speech tail and drops the per-request cache.

        Returns:
            waveform: [batch, 1, audio_len]
        """
        # CosyVoice2 flow uses Python-level diffusion loops and CPU-GPU sync ops
        # that are incompatible with CUDA graph capture.  Return a dummy tensor
        # during capture so vllm's graph compilation phase can proceed.
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return codes.new_zeros(codes.shape[0], 1, 1, dtype=torch.float32)

        # Guard against empty codec sequences (e.g. talker produced only EOS)
        if codes.numel() == 0 or codes.shape[-1] == 0:
            return codes.new_zeros(codes.shape[0], 1, 1, dtype=torch.float32)

        flow = self.__dict__["_flow"]
        hift = self.__dict__["_hift"]

        if flow is None or hift is None:
            raise RuntimeError(
                "MiniCPMOCode2Wav: model not loaded. Call load_from_directory() first."
            )

        device = codes.device

        # Lazy move from CPU to the correct GPU on first forward call.
        # CosyVoice2 flow is loaded from external YAML, not nn.Module
        # registration — check device via parameters or buffers.
        p = next(flow.parameters(), None)
        if p is not None:
            flow_device = p.device
            dtype = p.dtype
        else:
            b = next(flow.buffers(), None)
            flow_device = b.device if b is not None else torch.device("cpu")
            dtype = b.dtype if b is not None else torch.float32

        if flow_device != device:
            flow.to(device)
            hift.to(device)

        spk_dim = self.__dict__["_spk_embed_dim"]

        # Speaker embedding cached at load_from_directory() time u2014 no disk I/O here.
        _spk_embed = self.__dict__["_spk_embed"]
        if _spk_embed is None:
            # Fallback if load_from_directory was not called (e.g. dummy mode)
            _spk_embed = torch.zeros(1, spk_dim if spk_dim is not None else 192)

        # If no per-request voice_cache was supplied, fall back to the
        # server-startup-time default (set via MINICPM_O_DEFAULT_REF_AUDIO).
        # Both None ⇒ original empty-prompt + bundled spk_embed path.
        if voice_cache is None:
            voice_cache = self.__dict__.get("_default_voice_cache")

        # If a voice_cache was attached to this request (per-session voice
        # clone), use its prompt tensors + speaker embedding instead of the
        # zero-prompt defaults. None ⇒ original "default voice, no cloning"
        # path is preserved byte-for-byte.
        if voice_cache is not None:
            vc_prompt_token = voice_cache["prompt_speech_tokens"].to(
                dtype=torch.int32, device=device
            )
            vc_prompt_token_len = voice_cache["prompt_speech_tokens_lens"].to(
                dtype=torch.int32, device=device
            )
            vc_prompt_feat = voice_cache["prompt_mels"].to(
                dtype=dtype, device=device
            )
            vc_prompt_feat_len = voice_cache["prompt_mels_lens"].to(
                dtype=torch.int32, device=device
            )
            vc_spk_emb = voice_cache["spk_emb"].to(dtype=dtype, device=device)
        else:
            vc_prompt_token = None
            vc_prompt_token_len = None
            vc_prompt_feat = None
            vc_prompt_feat_len = None
            vc_spk_emb = None

        # ════════════════════════════════════════════════════════════════
        # Streaming path (cache-based): setup_cache + inference_chunk +
        # HiFi-GAN with mel/source/speech caches + Hamming overlap fade.
        # Mirrors stepaudio2.token2wav.Token2wav.stream so the vocoder
        # hidden state survives across chunks — chunk boundary becomes
        # seamless (no per-chunk transient click).
        #
        # Gated on (request_id, voice_cache): the cache path needs a
        # non-empty prompt to seed setup_cache (the conformer / DiT
        # encoders use kernel_size=4 which fails on the 3-token
        # right_pad alone). Default-voice path falls back to the legacy
        # left_context_size workaround below.
        # ════════════════════════════════════════════════════════════════
        if request_id is not None and vc_prompt_token is not None:
            from stepaudio2.token2wav import fade_in_out

            streams = self.__dict__["_stream_caches"]
            mel_cache_len = self.__dict__["_mel_cache_len"]
            source_cache_len = self.__dict__["_source_cache_len"]
            speech_window = self.__dict__["_speech_window"]
            if speech_window.device != device:
                speech_window = speech_window.to(device)
                self.__dict__["_speech_window"] = speech_window

            state = streams.get(request_id)
            if state is None:
                # First chunk for this request — initialize caches.
                # Cache-based path is gated above on (vc_prompt_token is
                # not None), so we always have a real prompt here.
                prompt_token = vc_prompt_token
                prompt_feat = vc_prompt_feat
                spk_emb = vc_spk_emb

                # right_pad: 3 silence tokens (4218 = CosyVoice2 silence id);
                # matches stepaudio2 stream setup, smooths prompt→generated
                # boundary.
                right_pad = torch.ones(1, 3, dtype=torch.int32, device=device) * 4218
                with torch.inference_mode():
                    flow_cache = flow.setup_cache(
                        torch.cat([prompt_token, right_pad], dim=1),
                        prompt_feat,
                        spk_emb,
                        n_timesteps=n_timesteps,
                    )
                num_mels = prompt_feat.shape[2] if prompt_feat.shape[1] > 0 else 80
                state = {
                    "flow_cache": flow_cache,
                    "hift_cache": {
                        "mel": torch.zeros(1, num_mels, 0, dtype=torch.float32, device=device),
                        "source": torch.zeros(1, 1, 0, dtype=torch.float32, device=device),
                        "speech": torch.zeros(1, 0, dtype=torch.float32, device=device),
                    },
                    "spk_emb": spk_emb,
                    "prompt_mels_len": int(prompt_feat.shape[1]),
                }
                streams[request_id] = state

            stream_results: list[torch.Tensor] = []
            for i in range(codes.shape[0]):
                token = codes[i : i + 1].to(dtype=torch.int32)
                # Caller emits ``left_context_size`` overlap tokens at the
                # head of each chunk for the legacy sync path. Cache-based
                # streaming preserves the prior state in ``flow_cache``, so
                # those left-context tokens would be re-inferred and produce
                # duplicate audio. Drop them here.
                if left_context_size > 0 and token.shape[1] > left_context_size:
                    token = token[:, left_context_size:]
                if token.shape[1] == 0:
                    stream_results.append(torch.zeros(1, 0, dtype=torch.float32, device=device))
                    continue

                with torch.inference_mode():
                    chunk_mel, state["flow_cache"] = flow.inference_chunk(
                        token=token,
                        spk=state["spk_emb"],
                        cache=state["flow_cache"],
                        last_chunk=last_chunk,
                        n_timesteps=n_timesteps,
                    )

                    # Truncate attention caches to ``prompt_mels_len + 100``
                    # so they don't grow unbounded across long streams
                    # (matches stepaudio2 stream truncation).
                    prompt_mels_len = state["prompt_mels_len"]
                    fc = state["flow_cache"]
                    if fc["estimator_att_cache"].shape[4] > (prompt_mels_len + 100):
                        fc["estimator_att_cache"] = torch.cat(
                            [
                                fc["estimator_att_cache"][:, :, :, :, :prompt_mels_len],
                                fc["estimator_att_cache"][:, :, :, :, -100:],
                            ],
                            dim=4,
                        )
                    if fc["conformer_att_cache"].shape[3] > (prompt_mels_len + 100):
                        fc["conformer_att_cache"] = torch.cat(
                            [
                                fc["conformer_att_cache"][:, :, :, :prompt_mels_len, :],
                                fc["conformer_att_cache"][:, :, :, -100:, :],
                            ],
                            dim=3,
                        )
                    state["flow_cache"] = fc

                    # HiFi-GAN with cached mel / source / speech for boundary
                    # continuity. fade_in_out applies a Hamming overlap blend
                    # between the previous chunk's tail and this chunk's head.
                    mel_cached = state["hift_cache"]["mel"]
                    source_cached = state["hift_cache"]["source"]
                    speech_cached = state["hift_cache"]["speech"]

                    mel = torch.cat([mel_cached, chunk_mel], dim=2)
                    speech, source = hift(mel, source_cached)
                    if isinstance(speech, tuple):
                        speech = speech[0]
                    if speech.ndim == 1:
                        speech = speech.unsqueeze(0)
                    if isinstance(source, tuple):
                        source = source[0]

                    if speech_cached.shape[-1] > 0:
                        speech = fade_in_out(speech, speech_cached, speech_window)

                    is_first_chunk = speech_cached.shape[-1] == 0

                    state["hift_cache"] = {
                        "mel": mel[..., -mel_cache_len:].clone().detach(),
                        "source": source[:, :, -source_cache_len:].clone().detach(),
                        "speech": speech[:, -source_cache_len:].clone().detach(),
                    }

                    if not last_chunk:
                        if is_first_chunk:
                            # First chunk: pad silence at start, drop tail
                            # (next chunk's fade_in will provide continuity).
                            silence = torch.zeros(
                                1, source_cache_len, device=speech.device, dtype=speech.dtype
                            )
                            speech = torch.cat([silence, speech[:, :-source_cache_len]], dim=1)
                        else:
                            # Non-first non-last: drop tail (next fade compensates).
                            speech = speech[:, :-source_cache_len]

                stream_results.append(speech.to(dtype=torch.float32))

            if last_chunk:
                streams.pop(request_id, None)

            if not stream_results:
                return codes.new_zeros(codes.shape[0], 1, 0, dtype=torch.float32)

            # Pad ragged sequences and stack to [batch, 1, audio_len]
            max_len = max(s.shape[-1] for s in stream_results)
            padded = []
            for s in stream_results:
                if s.shape[-1] < max_len:
                    pad = torch.zeros(1, max_len - s.shape[-1], device=s.device, dtype=s.dtype)
                    s = torch.cat([s, pad], dim=1)
                padded.append(s)
            return torch.stack(padded, dim=0)  # [batch, 1, audio_len]

        # ════════════════════════════════════════════════════════════════
        # Legacy sync path (left_context_size workaround) — kept as
        # fallback for non-streaming callers.
        # ════════════════════════════════════════════════════════════════
        # CosyVoice2 flow.inference() requires batch_size == 1
        results: list[torch.Tensor] = []
        for i in range(codes.shape[0]):
            token = codes[i : i + 1].to(dtype=torch.int32)
            token_len = torch.tensor([token.shape[1]], dtype=torch.int32, device=device)

            if vc_prompt_token is not None:
                # Voice-clone path: use the resolved reference-audio prompts
                # and per-session speaker embedding.
                prompt_token = vc_prompt_token
                prompt_token_len = vc_prompt_token_len
                prompt_feat = vc_prompt_feat
                prompt_feat_len = vc_prompt_feat_len
                embedding = vc_spk_emb
            else:
                # Default-voice path: empty prompts + bundled spk_embed.
                # 80 = CosyVoice2 mel bins (from flow.yaml); irrelevant here
                # since prompt length is 0.
                prompt_token = torch.zeros(1, 0, dtype=torch.int32, device=device)
                prompt_token_len = torch.tensor([0], dtype=torch.int32, device=device)
                prompt_feat = torch.zeros(1, 0, 80, dtype=dtype, device=device)
                prompt_feat_len = torch.tensor([0], dtype=torch.int32, device=device)
                embedding = _spk_embed.to(dtype=dtype, device=device)

            with torch.inference_mode():
                mel = flow.inference(
                    token=token,
                    token_len=token_len,
                    prompt_token=prompt_token,
                    prompt_token_len=prompt_token_len,
                    prompt_feat=prompt_feat,
                    prompt_feat_len=prompt_feat_len,
                    embedding=embedding,
                    n_timesteps=n_timesteps,
                )
                wav_out = hift(mel.float())  # HiFi-GAN requires float32
                wav = wav_out[0] if isinstance(wav_out, tuple) else wav_out
                # _trim_silence contract: requires 2D [1, audio_len].
                # HiFTGenerator._istft returns [1, audio_len] via torch.istft;
                # guard against hypothetical 1D vocoder variants.
                if wav.ndim == 1:
                    wav = wav.unsqueeze(0)  # [audio_len] -> [1, audio_len]

            # Trim left-context audio: left context tokens are prepended to
            # help the flow model generate smooth chunk boundaries, but their
            # corresponding audio was already emitted in the previous chunk.
            # Keep only the audio fraction corresponding to the NEW tokens
            # (the tail of the sequence) to avoid 2x duration output.
            # Use token.shape[1] (per-item length) rather than codes.shape[-1]
            # (batch max-length) to handle variable-length batches correctly.
            if left_context_size > 0 and wav.shape[-1] > 0:
                item_total_tokens = token.shape[1]
                new_token_count = item_total_tokens - left_context_size
                if new_token_count <= 0:
                    # All tokens are left context (already emitted) — no new audio.
                    wav = wav[..., :0]
                else:
                    samples_to_keep = math.ceil(
                        wav.shape[-1] * new_token_count / item_total_tokens
                    )
                    if samples_to_keep > 0:
                        wav = wav[..., -samples_to_keep:]
                    else:
                        # new_token_count rounds to 0 samples — emit nothing.
                        wav = wav[..., :0]

            # _trim_silence returns [1, audio_len] (2D); unsqueeze to
            # [1, 1, audio_len] (3D) so torch.cat produces [batch, 1, audio_len].
            results.append(self._trim_silence(wav).unsqueeze(1))

        # Filter out empty tensors before concatenation: if any batch item
        # produced no new audio (all-context or rounds-to-zero), torch.cat
        # would fail on mismatched trailing dimensions.
        non_empty = [r for r in results if r.numel() > 0]
        if not non_empty:
            return codes.new_zeros(codes.shape[0], 1, 1, dtype=torch.float32)
        return torch.cat(non_empty, dim=0)  # [batch, 1, audio_len]

    def _trim_silence(self, wav: torch.Tensor, threshold: float = 0.01) -> torch.Tensor:
        """Trim trailing silence/noise from waveform.

        The Talker may generate codec tokens up to max_tokens without
        producing the stop token (6561).  CosyVoice2 then synthesises
        audio for the full sequence including silence/noise for the
        trailing portion.  This detects where speech ends by energy
        analysis and trims the trailing silence.

        Args:
            wav: [1, audio_len] waveform tensor
            threshold: Energy threshold as fraction of peak energy
        """
        if wav.numel() == 0 or wav.ndim < 2 or wav.shape[-1] == 0:
            return wav
        frame_samples = int(0.04 * 16000)  # 40ms at 16kHz
        n_frames = wav.shape[-1] // frame_samples
        if n_frames == 0:
            return wav

        energies = torch.zeros(n_frames, device=wav.device)
        for i in range(n_frames):
            frame = wav[0, i * frame_samples:(i + 1) * frame_samples]
            energies[i] = torch.mean(frame ** 2).float()

        peak_energy = energies.max().item()
        if peak_energy < 1e-8:
            return wav

        # Scan from end to find last frame above threshold
        energy_thresh = peak_energy * threshold
        speech_end_frame = n_frames
        for i in range(n_frames - 1, -1, -1):
            if energies[i] >= energy_thresh:
                speech_end_frame = i + 1
                break

        # Trim with small padding
        trim_sample = min((speech_end_frame + 2) * frame_samples, wav.shape[-1])
        return wav[:, :trim_sample]

    def decode(self, codes: torch.Tensor, left_context_size: int = 0) -> list[torch.Tensor]:
        """Decode codec token sequences to waveforms.

        Args:
            codes: [batch, seq_len] — audio token IDs from Talker
            left_context_size: Number of leading codec tokens that are
                left-context (already emitted in a previous chunk).
                Must be 0 for offline/non-streaming use.

        Returns:
            list[torch.Tensor]: One waveform [1, audio_len] per batch element
        """
        wav_batch = self.forward(codes, left_context_size=left_context_size)  # [batch, 1, audio_len]
        return list(wav_batch.unbind(dim=0))

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load weights (standard vllm-omni interface).

        Code2Wav weights are in assets/token2wav/ (separate from HF checkpoint).
        Drain the weights iterator (no checkpoint keys for Code2Wav), then
        trigger file-based loading from the model directory.

        This module has no registered nn.Module parameters, so vllm's
        post-load state_dict check finds an empty dict — no error.
        """
        for _ in weights:
            pass

        if self._model_dir is not None:
            token2wav_dir = self._get_token2wav_dir(self._model_dir)
            flow_yaml = os.path.join(token2wav_dir, "flow.yaml")
            if not os.path.isfile(flow_yaml):
                # Dummy mode or incomplete checkpoint — skip file-based loading.
                logger.info(
                    "MiniCPMOCode2Wav: %s not found; skipping weight loading "
                    "(expected with load_format=dummy).",
                    flow_yaml,
                )
            else:
                # Load to CPU first, then move to correct GPU in forward().
                # vllm's multi-stage executor may not have set CUDA device yet
                # during load_weights(), so loading directly to GPU can hit
                # the wrong device or OOM.
                self.load_from_directory(self._model_dir, torch.device("cpu"))
        else:
            logger.warning(
                "MiniCPMOCode2Wav: model_dir not set; skipping weight loading."
            )

        return set()
