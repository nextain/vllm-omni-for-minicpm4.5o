"""Reference-audio helpers shared across Realtime and Chat entry points.

The Realtime API accepts a per-session voice clone reference as raw
base64-encoded WAV bytes (``session.update.ref_audio``), bypassing the
``data:audio/...;base64,`` URL scheme used elsewhere. This module
centralizes the lightweight validation those callers need before the
payload reaches a model worker:

- format check (must decode as base64)
- size cap (default 4 MiB; configurable via ``MINICPM_O_REF_AUDIO_MAX_BYTES``)

The cap exists to bound the per-request memory footprint and the
serialized engine payload size — the worker eventually decodes and
resamples the WAV anyway, so abnormally large refs (multi-minute,
multi-megabyte) signal a client bug rather than a legitimate use case.
"""

from __future__ import annotations

import base64
import binascii
import os

_DEFAULT_MAX_BYTES = 4 * 1024 * 1024  # 4 MiB raw (≈ 5.4 MiB base64-encoded).


class RefAudioValidationError(ValueError):
    """Raised when a ref_audio payload fails format or size validation.

    The string representation is safe to surface to API clients
    (Realtime ``error`` event, OpenAI error envelope).
    """


def _max_bytes() -> int:
    raw = os.environ.get("MINICPM_O_REF_AUDIO_MAX_BYTES", "").strip()
    if not raw:
        return _DEFAULT_MAX_BYTES
    try:
        v = int(raw)
        return v if v > 0 else _DEFAULT_MAX_BYTES
    except ValueError:
        return _DEFAULT_MAX_BYTES


def validate_ref_audio_b64(ref_audio: str) -> bytes:
    """Validate ``ref_audio`` is a non-empty base64 string under the size cap.

    Returns the decoded bytes on success so callers can avoid a second
    decode. Raises :class:`RefAudioValidationError` with a client-safe
    message when the payload is malformed or too large.
    """
    if not isinstance(ref_audio, str) or not ref_audio:
        raise RefAudioValidationError(
            "ref_audio must be a non-empty base64-encoded WAV string"
        )

    try:
        decoded = base64.b64decode(ref_audio, validate=True)
    except (binascii.Error, ValueError) as e:
        raise RefAudioValidationError(
            f"ref_audio is not valid base64: {e}"
        ) from e

    cap = _max_bytes()
    if len(decoded) > cap:
        raise RefAudioValidationError(
            f"ref_audio exceeds {cap // 1024} KiB cap "
            f"(got {len(decoded) // 1024} KiB)"
        )

    if len(decoded) < 12 or decoded[:4] != b"RIFF" or decoded[8:12] != b"WAVE":
        raise RefAudioValidationError(
            "ref_audio must be a RIFF/WAVE file"
        )

    return decoded
