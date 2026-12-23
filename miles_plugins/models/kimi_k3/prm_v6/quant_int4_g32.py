# miles_plugins/models/kimi_k3/prm_v6/quant_int4_g32.py
"""Canonical Cross-Agent Contract: int4_sym_g32 symmetric quantization for PRM-V6 weights."""

import hashlib
import json
import math
import os
from collections.abc import Callable, Sequence
from typing import Any

import torch

MANIFEST_FILENAME = "prm_manifest.json"
MANIFEST_FORMAT = "prm_v6_int4_sym_g32"
# Export gate: dequantized int4_sym_g32 SQNR of the trained (non-zero) slots, per mounted layer and overall.
DEFAULT_MIN_SQNR_DB = 19.5
# What a manifest records for a bit-exact reconstruction (infinite SQNR is not valid JSON).
LOSSLESS_SQNR_DB = 999.0


def quantize_int4_sym_g32(
    weights: torch.Tensor,
    group_size: int = 32,
    num_threads: int | None = None,
) -> tuple[torch.Tensor, int, int]:
    """Quantize FP32/BF16 weights [num_slots, 2 * hidden_size] to int4_sym_g32 format.

    Returns (packed_tensor, raw_slot_bytes, slot_stride_bytes).
    packed_tensor shape: [num_slots, slot_stride_bytes], dtype: torch.uint8, on the device of ``weights``.
    """
    if weights.dim() != 2:
        raise ValueError(f"Expected 2D weights tensor [num_slots, 2 * hidden_size], got {weights.shape}")

    num_slots, slot_dim = weights.shape
    if slot_dim % 2 != 0:
        raise ValueError(f"slot_dim ({slot_dim}) must be even for [u_s || v_s]")
    hidden_size = slot_dim // 2

    if (2 * hidden_size) % group_size != 0:
        raise ValueError(f"slot_dim ({2 * hidden_size}) must be divisible by group_size ({group_size})")

    num_groups = (2 * hidden_size) // group_size

    # Grouping and computing scale
    w_f32 = weights.detach().float()
    w_grouped = w_f32.view(num_slots, num_groups, group_size)

    amax = w_grouped.abs().amax(dim=-1)  # [num_slots, num_groups]
    scale_bf16 = (amax / 7.0).to(torch.bfloat16)
    scale_f32 = scale_bf16.float()

    # Zero scale protection
    safe_scale = torch.where(scale_f32 == 0.0, torch.ones_like(scale_f32), scale_f32)
    safe_scale_expanded = safe_scale.unsqueeze(-1)

    # Symmetric clamp [-7, 7]
    q = torch.clamp(torch.round(w_grouped / safe_scale_expanded), -7, 7).to(torch.int32)
    q_flat = q.view(num_slots, 2 * hidden_size)

    # 4-bit nibble packing: two's complement lower 4 bits
    q_u8 = (q_flat & 0x0F).to(torch.uint8)
    q0 = q_u8[:, 0::2]  # lower nibble
    q1 = q_u8[:, 1::2]  # upper nibble
    packed_int4 = q0 | (q1 << 4)  # [num_slots, hidden_size]

    # Scale bytes: bfloat16 raw bits
    scale_bytes = scale_bf16.contiguous().view(torch.uint8).view(num_slots, num_groups * 2)

    raw_slot_bytes = hidden_size + num_groups * 2
    slot_stride_bytes = ((raw_slot_bytes + 63) // 64) * 64

    packed_tensor = torch.zeros((num_slots, slot_stride_bytes), dtype=torch.uint8, device=weights.device)
    packed_tensor[:, :hidden_size] = packed_int4
    packed_tensor[:, hidden_size : hidden_size + num_groups * 2] = scale_bytes

    return packed_tensor, raw_slot_bytes, slot_stride_bytes


def dequantize_int4_sym_g32(
    packed_tensor: torch.Tensor,
    hidden_size: int,
    group_size: int = 32,
) -> torch.Tensor:
    """Dequantize int4_sym_g32 packed tensor back to FP32 [num_slots, 2 * hidden_size] on its own device."""
    if packed_tensor.dim() != 2:
        raise ValueError(f"Expected 2D packed tensor [num_slots, slot_stride_bytes], got {packed_tensor.shape}")

    num_slots = packed_tensor.size(0)
    num_groups = (2 * hidden_size) // group_size

    packed_int4 = packed_tensor[:, :hidden_size]
    scale_bytes = packed_tensor[:, hidden_size : hidden_size + num_groups * 2].contiguous()
    scale_bf16 = scale_bytes.view(torch.bfloat16).view(num_slots, num_groups)
    scale_f32 = scale_bf16.float()

    # Unpack nibbles
    nib0 = packed_int4 & 0x0F
    nib1 = (packed_int4 >> 4) & 0x0F

    val0 = torch.where(nib0 >= 8, nib0.to(torch.int32) - 16, nib0.to(torch.int32))
    val1 = torch.where(nib1 >= 8, nib1.to(torch.int32) - 16, nib1.to(torch.int32))

    unpacked_q = torch.empty((num_slots, 2 * hidden_size), dtype=torch.float32, device=packed_tensor.device)
    unpacked_q[:, 0::2] = val0.float()
    unpacked_q[:, 1::2] = val1.float()

    scale_expanded = scale_f32.repeat_interleave(group_size, dim=-1)
    reconstructed = unpacked_q * scale_expanded
    return reconstructed


def _signal_and_noise_power(original: torch.Tensor, reconstructed: torch.Tensor) -> tuple[float, float]:
    orig_f = original.detach().float()
    noise = orig_f - reconstructed.detach().float()
    # float64 sums: a production shard has ~5e8 elements
    return orig_f.double().pow(2).sum().item(), noise.double().pow(2).sum().item()


def _sqnr_db_from_power(signal_power: float, noise_power: float) -> float:
    if noise_power <= 0.0:
        return float("inf")
    if signal_power <= 0.0:
        return 0.0
    return 10.0 * math.log10(signal_power / noise_power)


def compute_sqnr(original: torch.Tensor, reconstructed: torch.Tensor) -> float:
    """Compute Signal-to-Quantization-Noise Ratio in dB."""
    return _sqnr_db_from_power(*_signal_and_noise_power(original, reconstructed))


def _manifest_sqnr_db(sqnr_db: float) -> float:
    return LOSSLESS_SQNR_DB if math.isinf(sqnr_db) else sqnr_db


def _nonzero_slot_sqnr(weights: torch.Tensor, packed: torch.Tensor, group_size: int) -> tuple[int, float, float]:
    """(nonzero_slots, signal_power, noise_power) of one shard over its non-zero slots.

    An all-zero slot was never trained; it quantizes exactly and would only add 0/0 terms, so it is left out.
    """
    w_f32 = weights.detach().float()
    nonzero = (w_f32 != 0).any(dim=-1)
    nonzero_slots = int(nonzero.sum().item())
    if nonzero_slots == 0:
        return 0, 0.0, 0.0
    restored = dequantize_int4_sym_g32(packed[nonzero], hidden_size=weights.size(1) // 2, group_size=group_size)
    signal_power, noise_power = _signal_and_noise_power(w_f32[nonzero], restored)
    return nonzero_slots, signal_power, noise_power


class _SqnrLedger:
    """Signal / noise power of the non-zero slots of one export, pooled per mounted layer and overall."""

    def __init__(self) -> None:
        self._per_layer: dict[int, list[float]] = {}  # layer_idx -> [nonzero_slots, signal_power, noise_power]

    def add(self, layer_idx: int, nonzero_slots: int, signal_power: float, noise_power: float) -> None:
        totals = self._per_layer.setdefault(layer_idx, [0, 0.0, 0.0])
        totals[0] += nonzero_slots
        totals[1] += signal_power
        totals[2] += noise_power

    def summary(self, min_sqnr_db: float, verified: bool) -> dict[str, Any]:
        """Layer and overall SQNR are power-pooled (10*log10(sum signal / sum noise)), not means of dB values.
        A layer with no non-zero slot has no SQNR (None) and is not part of the minimum."""
        per_layer = {
            layer_idx: _manifest_sqnr_db(_sqnr_db_from_power(signal, noise)) if slots else None
            for layer_idx, (slots, signal, noise) in sorted(self._per_layer.items())
        }
        nonzero_layers = [sqnr_db for sqnr_db in per_layer.values() if sqnr_db is not None]
        total_slots = sum(int(totals[0]) for totals in self._per_layer.values())
        signal_power = sum(totals[1] for totals in self._per_layer.values())
        noise_power = sum(totals[2] for totals in self._per_layer.values())
        return {
            "min_sqnr_db_threshold": min_sqnr_db,
            "verified": verified,
            "nonzero_slots": total_slots,
            "signal_power": signal_power,
            "noise_power": noise_power,
            "global_mean_sqnr_db": (
                _manifest_sqnr_db(_sqnr_db_from_power(signal_power, noise_power)) if total_slots else None
            ),
            "min_layer_sqnr_db": min(nonzero_layers) if nonzero_layers else None,
            "per_layer_sqnr_db": {str(layer_idx): sqnr_db for layer_idx, sqnr_db in per_layer.items()},
            "per_layer_nonzero_slots": {
                str(layer_idx): int(totals[0]) for layer_idx, totals in sorted(self._per_layer.items())
            },
        }


def _check_sqnr_gate(summary: dict[str, Any], output_dir: str) -> None:
    """Raise when a layer with trained slots, or the export as a whole, is below the SQNR threshold."""
    threshold = summary["min_sqnr_db_threshold"]
    failing_layers = {
        layer_idx: sqnr_db
        for layer_idx, sqnr_db in summary["per_layer_sqnr_db"].items()
        if sqnr_db is not None and sqnr_db < threshold
    }
    global_sqnr_db = summary["global_mean_sqnr_db"]
    if failing_layers or (global_sqnr_db is not None and global_sqnr_db < threshold):
        raise ValueError(
            f"int4_sym_g32 export to {output_dir} is below the SQNR gate of {threshold} dB: overall "
            f"{global_sqnr_db} dB, failing layers {failing_layers}. {MANIFEST_FILENAME} was not written"
        )


def _remove_if_exists(path: str) -> None:
    if os.path.exists(path):
        os.remove(path)


def _write_json_atomically(path: str, payload: dict[str, Any]) -> None:
    tmp_path = path + ".partial"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


def export_prm_manifest_and_archive(
    output_dir: str,
    wave_id: int,
    hidden_size: int,
    bank_weights: dict[tuple[int, int], torch.Tensor],
    active_bank_ids: list[int],
    mount_layers: list[int],
    group_size: int = 32,
    pkm_grid_size: int = 194,
    pkm_heads: int = 8,
    total_banks: int = 256,
    pre_attn_sha256: str | dict[str, str] | None = None,
    min_sqnr_db: float = DEFAULT_MIN_SQNR_DB,
    verify_sqnr: bool = True,
    sealed_dense_sha256: str | dict[str, str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Export wave archive and write prm_manifest.json with SHA-256 and SQNR for all shards.

    ``sealed_dense_sha256`` is the sealed Wave-1 dense state (pre_attn + Reader + EMA: a digest or the
    per-parameter map of ``compute_sealed_dense_sha256``) this wave was trained against. It is recorded in the
    manifest so merge_wave_int4_archives can reject a wave exported against a different seal; None records no
    seal. ``pre_attn_sha256`` is the older pre_attn-only seal: given alone it is also recorded as the
    sealed-dense seal; given together, each is validated and recorded under its own key.

    SQNR gate: every shard is dequantized and compared with its source over its non-zero slots (all-zero slots
    were never trained). With ``verify_sqnr``, a mounted layer with non-zero slots, or the export as a whole,
    below ``min_sqnr_db`` raises ValueError and ``prm_manifest.json`` is not written (one left by an earlier
    export to ``output_dir`` is removed first), so the directory is not a valid archive. The shards are
    already on disk at that point. ``verify_sqnr=False`` still records the numbers.
    """
    # malformed seals fail before anything is written
    normalize_pre_attn_sha256(pre_attn_sha256)
    if normalize_sealed_dense_sha256(sealed_dense_sha256) is None:
        sealed_dense_sha256 = pre_attn_sha256 or None

    os.makedirs(output_dir, exist_ok=True)
    manifest_path = os.path.join(output_dir, MANIFEST_FILENAME)
    _remove_if_exists(manifest_path)
    sqnr_ledger = _SqnrLedger()

    inferred_slots = next(iter(bank_weights.values())).size(0) if bank_weights else (pkm_grid_size * pkm_grid_size)
    num_slots_per_bank = inferred_slots
    shards_meta = []

    # Format slot bytes
    sample_slot_bytes = hidden_size + ((2 * hidden_size) // group_size) * 2
    slot_stride_bytes = ((sample_slot_bytes + 63) // 64) * 64

    for (layer_idx, bank_id), w in sorted(bank_weights.items()):
        packed, raw_bytes, stride_bytes = quantize_int4_sym_g32(w, group_size=group_size)
        num_slots = packed.size(0)

        filename = f"prm_wave{wave_id}_layer{layer_idx:02d}_bank{bank_id:03d}.bin"
        file_path = os.path.join(output_dir, filename)

        packed_bytes = packed.cpu().numpy().tobytes()
        with open(file_path, "wb") as f:
            f.write(packed_bytes)

        sha256_hash = hashlib.sha256(packed_bytes).hexdigest()
        nonzero_slots, signal_power, noise_power = _nonzero_slot_sqnr(w, packed, group_size)
        sqnr_ledger.add(layer_idx, nonzero_slots, signal_power, noise_power)

        shards_meta.append(
            {
                "layer_idx": layer_idx,
                "bank_id": bank_id,
                "file": filename,
                "byte_offset": 0,
                "num_slots": num_slots,
                "byte_size": len(packed_bytes),
                "sha256": sha256_hash,
                "nonzero_slots": nonzero_slots,
                "signal_power": signal_power,
                "noise_power": noise_power,
                "sqnr_db": (
                    _manifest_sqnr_db(_sqnr_db_from_power(signal_power, noise_power)) if nonzero_slots else None
                ),
            }
        )

    sqnr_summary = sqnr_ledger.summary(min_sqnr_db=min_sqnr_db, verified=verify_sqnr)
    if verify_sqnr:
        _check_sqnr_gate(sqnr_summary, output_dir)

    manifest = {
        "format": MANIFEST_FORMAT,
        "version": 1,
        "wave_id": wave_id,
        "hidden_size": hidden_size,
        "group_size": group_size,
        "num_slots_per_bank": num_slots_per_bank,
        "pkm_grid_size": pkm_grid_size,
        "pkm_heads": pkm_heads,
        "total_banks": total_banks,
        "active_bank_ids": sorted(list(set(active_bank_ids))),
        "mount_layers": sorted(list(set(mount_layers))),
        "raw_slot_bytes": sample_slot_bytes,
        "slot_stride_bytes": slot_stride_bytes,
        "pre_attn_sha256": pre_attn_sha256,
        "sealed_dense_sha256": sealed_dense_sha256,
        "sqnr_summary": sqnr_summary,
        "shards": shards_meta,
    }

    _write_json_atomically(manifest_path, manifest)
    return manifest_path, manifest


# Geometry every wave of one model must agree on for the archives to be mergeable.
_MERGE_INVARIANT_KEYS = (
    "format",
    "version",
    "hidden_size",
    "group_size",
    "num_slots_per_bank",
    "pkm_grid_size",
    "pkm_heads",
    "total_banks",
    "mount_layers",
    "raw_slot_bytes",
    "slot_stride_bytes",
)
_COPY_CHUNK_BYTES = 16 * 1024 * 1024


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_COPY_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _load_wave_manifest(wave_dir: str) -> dict[str, Any]:
    manifest_path = os.path.join(wave_dir, MANIFEST_FILENAME)
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"Wave manifest not found: {manifest_path}")
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    missing = [key for key in (*_MERGE_INVARIANT_KEYS, "wave_id", "active_bank_ids", "shards") if key not in manifest]
    if missing:
        raise ValueError(f"{manifest_path} lacks manifest fields {missing}")
    if manifest["format"] != MANIFEST_FORMAT:
        raise ValueError(f"{manifest_path} has format {manifest['format']!r}, expected {MANIFEST_FORMAT!r}")
    return manifest


def _check_wave_shard_meta(wave_dir: str, manifest: dict[str, Any], shard: dict[str, Any]) -> None:
    """Check one shard entry against its own wave manifest before any byte is read."""
    filename = shard["file"]
    if os.path.basename(filename) != filename or filename in ("", ".", "..", MANIFEST_FILENAME):
        raise ValueError(f"Shard file {filename!r} in {wave_dir} is not a plain shard file name")
    if shard["bank_id"] not in manifest["active_bank_ids"]:
        raise ValueError(f"Shard {filename} holds bank {shard['bank_id']} outside the wave's active_bank_ids")
    if shard["layer_idx"] not in manifest["mount_layers"]:
        raise ValueError(f"Shard {filename} holds layer {shard['layer_idx']} outside the wave's mount_layers")
    if shard.get("byte_offset", 0) != 0:
        raise ValueError(f"Shard {filename} has byte_offset {shard['byte_offset']}; only whole-file shards merge")
    expected_bytes = shard["num_slots"] * manifest["slot_stride_bytes"]
    if shard["byte_size"] != expected_bytes:
        raise ValueError(
            f"Shard {filename} declares {shard['byte_size']} bytes, but {shard['num_slots']} slots of "
            f"{manifest['slot_stride_bytes']} bytes are {expected_bytes}"
        )


def _copy_verified_shard(src_path: str, dst_path: str, byte_size: int, sha256: str) -> None:
    """Copy a shard while hashing the bytes actually read; the copy only lands if size and SHA-256 match."""
    if not os.path.isfile(src_path):
        raise FileNotFoundError(f"Shard file missing: {src_path}")
    actual_size = os.path.getsize(src_path)
    if actual_size != byte_size:
        raise ValueError(f"Shard {src_path} is {actual_size} bytes, manifest says {byte_size}")

    digest = hashlib.sha256()
    copied = 0
    tmp_path = dst_path + ".partial"
    try:
        with open(src_path, "rb") as src, open(tmp_path, "wb") as dst:
            while chunk := src.read(_COPY_CHUNK_BYTES):
                digest.update(chunk)
                dst.write(chunk)
                copied += len(chunk)
        if copied != byte_size:
            raise ValueError(f"Shard {src_path} yielded {copied} bytes, manifest says {byte_size}")
        if digest.hexdigest() != sha256:
            raise ValueError(f"Shard {src_path} SHA-256 mismatch: manifest {sha256}, actual {digest.hexdigest()}")
        os.replace(tmp_path, dst_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


_SHA256_HEX_DIGITS = frozenset("0123456789abcdef")


def _normalize_sha256_hex(digest: str, what: str) -> str:
    normalized = digest.strip().lower()
    if len(normalized) != 64 or not set(normalized) <= _SHA256_HEX_DIGITS:
        raise ValueError(f"{what} {digest!r} is not a SHA-256 hex digest")
    return normalized


def _normalize_seal_sha256(seal: str | dict[str, str] | None, what: str) -> str | None:
    if seal is None or (isinstance(seal, (str, dict)) and not seal):
        return None
    if isinstance(seal, str):
        return _normalize_sha256_hex(seal, what)
    if isinstance(seal, dict):
        if not all(isinstance(name, str) and isinstance(digest, str) for name, digest in seal.items()):
            raise ValueError(f"{what} map must map parameter names to SHA-256 hex digests")
        canonical = {name: _normalize_sha256_hex(digest, f"{what}[{name!r}]") for name, digest in seal.items()}
        payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
    raise ValueError(f"{what} must be a digest string or a per-parameter map, got {type(seal).__name__}")


def normalize_pre_attn_sha256(seal: str | dict[str, str] | None) -> str | None:
    """One canonical SHA-256 hex digest for a sealed pre_attn record, or None when there is no seal.

    A digest string is lower-cased; a per-parameter map (``compute_pre_attn_sha256``) becomes the SHA-256 of its
    canonical JSON (sorted keys, lower-case digests, no whitespace), so a map and the digest of that map compare
    equal. ``None``, ``""`` and ``{}`` are no seal; anything else malformed raises.
    """
    return _normalize_seal_sha256(seal, "pre_attn_sha256")


def normalize_sealed_dense_sha256(seal: str | dict[str, str] | None) -> str | None:
    """One canonical SHA-256 hex digest for a sealed dense-state record (pre_attn + Reader + EMA), or None.

    Same canonical form as normalize_pre_attn_sha256: the per-parameter map of ``compute_sealed_dense_sha256``
    and the digest of that map compare equal.
    """
    return _normalize_seal_sha256(seal, "sealed_dense_sha256")


def _wave_sealed_dense_record(manifest: dict[str, Any]) -> str | dict[str, str] | None:
    """A wave's sealed-dense record; a manifest written before that key existed has only its pre_attn seal."""
    return manifest.get("sealed_dense_sha256") or manifest.get("pre_attn_sha256")


def _check_waves_seal(
    waves: Sequence[tuple[str, dict[str, Any]]],
    wave_seals: Sequence[str | dict[str, str] | None],
    expected_seal: str | dict[str, str] | None,
    require_seal: bool,
    what: str,
    normalize: Callable[[str | dict[str, str] | None], str | None],
) -> str | dict[str, str] | None:
    """Check one kind of seal over every wave and return the record the merged archive carries.

    A wave without the seal is rejected when it is required or an expected one is given; every sealed wave must
    carry the same seal (str and map forms compared canonically), and the expected one when there is one.
    """
    expected = normalize(expected_seal)
    reference_dir, reference_seal, reference_raw = None, None, None
    for (wave_dir, _), raw in zip(waves, wave_seals, strict=True):
        wave_seal = normalize(raw)
        if wave_seal is None:
            if require_seal or expected is not None:
                raise ValueError(
                    f"Wave archive {wave_dir} records no sealed {what} SHA-256: it cannot be shown to share the "
                    f"{what} the other waves were trained against"
                )
            continue
        if expected is not None and wave_seal != expected:
            raise ValueError(f"Wave archive {wave_dir} was exported against a different sealed {what} SHA-256")
        if reference_seal is None:
            reference_dir, reference_seal, reference_raw = wave_dir, wave_seal, raw
        elif wave_seal != reference_seal:
            raise ValueError(
                f"Wave archive {wave_dir} was exported against a different sealed {what} SHA-256 than {reference_dir}"
            )
    return expected_seal if expected is not None else reference_raw


def _check_waves_seals(
    waves: Sequence[tuple[str, dict[str, Any]]],
    pre_attn_sha256: str | dict[str, str] | None,
    expected_sealed_dense_sha256: str | dict[str, str] | None,
    require_seal: bool,
) -> tuple[str | dict[str, str] | None, str | dict[str, str] | None]:
    """Check the pre_attn and the sealed-dense seals of every wave; returns the (pre_attn, sealed_dense) records
    of the merged archive.

    The pre_attn seal is required of every wave as soon as one wave or the caller names one; archives exported
    with only a sealed-dense seal carry none and are held to the sealed-dense check alone.
    """
    pre_attn_seals = [manifest.get("pre_attn_sha256") for _, manifest in waves]
    any_pre_attn = any(normalize_pre_attn_sha256(seal) is not None for seal in pre_attn_seals)
    merged_pre_attn = _check_waves_seal(
        waves,
        pre_attn_seals,
        expected_seal=pre_attn_sha256,
        require_seal=require_seal and any_pre_attn,
        what="pre_attn",
        normalize=normalize_pre_attn_sha256,
    )
    merged_sealed_dense = _check_waves_seal(
        waves,
        [_wave_sealed_dense_record(manifest) for _, manifest in waves],
        expected_seal=expected_sealed_dense_sha256,
        require_seal=require_seal,
        what="dense state",
        normalize=normalize_sealed_dense_sha256,
    )
    return merged_pre_attn, merged_sealed_dense


def _merge_sqnr_summaries(waves: Sequence[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    """The waves' export SQNR summaries as one: the overall figure is power-pooled over the waves, the
    per-layer figure is the worst wave's. Waves exported before the SQNR gate existed are listed, not guessed."""
    per_wave = {
        str(manifest["wave_id"]): manifest["sqnr_summary"] for _, manifest in waves if manifest.get("sqnr_summary")
    }
    per_layer: dict[str, float] = {}
    for summary in per_wave.values():
        for layer_idx, sqnr_db in summary["per_layer_sqnr_db"].items():
            if sqnr_db is not None:
                per_layer[layer_idx] = min(sqnr_db, per_layer.get(layer_idx, sqnr_db))
    nonzero_slots = sum(summary["nonzero_slots"] for summary in per_wave.values())
    signal_power = sum(summary["signal_power"] for summary in per_wave.values())
    noise_power = sum(summary["noise_power"] for summary in per_wave.values())
    thresholds = [summary["min_sqnr_db_threshold"] for summary in per_wave.values()]
    return {
        "min_sqnr_db_threshold": min(thresholds) if thresholds else None,
        "verified": bool(per_wave) and all(summary["verified"] for summary in per_wave.values()),
        "nonzero_slots": nonzero_slots,
        "signal_power": signal_power,
        "noise_power": noise_power,
        "global_mean_sqnr_db": (
            _manifest_sqnr_db(_sqnr_db_from_power(signal_power, noise_power)) if nonzero_slots else None
        ),
        "min_layer_sqnr_db": min(per_layer.values()) if per_layer else None,
        "per_layer_sqnr_db": dict(sorted(per_layer.items(), key=lambda item: int(item[0]))),
        "waves_without_sqnr": [manifest["wave_id"] for _, manifest in waves if not manifest.get("sqnr_summary")],
        "per_wave": per_wave,
    }


def merge_wave_int4_archives(
    wave_dirs: Sequence[str],
    output_dir: str,
    pre_attn_sha256: str | dict[str, str] | None = None,
    require_pre_attn_seal: bool = True,
    expected_sealed_dense_sha256: str | dict[str, str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Merge per-wave int4_sym_g32 archives into one archive with a global prm_manifest.json.

    This is the one Stage 5 merge; ``python -m miles_plugins.models.kimi_k3.prm_v6.merge_waves`` is its CLI.

    Every wave's prm_manifest.json and .bin shards are read from disk. Each shard's real byte size
    and SHA-256 are checked against its manifest while it is copied; a missing, truncated or tampered
    shard, a geometry mismatch between waves, or a bank / (layer, bank) exported by two waves raises
    before the merged manifest is written. An output_dir without prm_manifest.json is therefore never
    a valid archive. The merged manifest covers the union of the waves' banks (all ``total_banks``
    when every wave is given); ``covers_all_banks`` states which.

    Args:
        wave_dirs: one export directory per wave, as written by export_prm_manifest_and_archive.
        output_dir: destination directory; must not be one of wave_dirs.
        pre_attn_sha256: the sealed Wave-1 pre_attn digest (a digest or the per-parameter map). Every wave
            manifest must carry it (compared canonically, see normalize_pre_attn_sha256); a wave without a
            seal or with another one is rejected. It is recorded in the merged manifest.
        require_pre_attn_seal: with no seal given, every wave must still carry a seal and all seals must
            agree; the merged manifest records that seal. False lets unsealed waves through (sealed ones must
            still agree), e.g. for archives that never had a Wave-1 seal.
        expected_sealed_dense_sha256: the sealed Wave-1 dense state (pre_attn + Reader + EMA: a digest or the
            per-parameter map of compute_sealed_dense_sha256). Every wave manifest must carry it under
            ``sealed_dense_sha256`` (an older manifest: under ``pre_attn_sha256``); a wave without it or with
            another one is rejected before any shard is copied. With none given, the waves' own sealed-dense
            records must still agree. It is recorded in the merged manifest, next to the waves' pooled
            ``sqnr_summary``.

    Returns (merged_manifest_path, merged_manifest).
    """
    if not wave_dirs:
        raise ValueError("merge_wave_int4_archives needs at least one wave directory")
    if os.path.realpath(output_dir) in {os.path.realpath(wave_dir) for wave_dir in wave_dirs}:
        raise ValueError(f"output_dir {output_dir} must differ from every wave directory")

    waves = sorted(
        ((wave_dir, _load_wave_manifest(wave_dir)) for wave_dir in wave_dirs), key=lambda wave: wave[1]["wave_id"]
    )
    reference_dir, reference = waves[0]
    wave_ids = [manifest["wave_id"] for _, manifest in waves]
    if len(set(wave_ids)) != len(wave_ids):
        raise ValueError(f"Duplicate wave_id among wave archives: {wave_ids}")

    # Pass 1: metadata only, so a bad plan fails before any shard is copied.
    merged_pre_attn, merged_sealed_dense = _check_waves_seals(
        waves, pre_attn_sha256, expected_sealed_dense_sha256, require_seal=require_pre_attn_seal
    )
    bank_owner: dict[int, int] = {}
    shard_plan: dict[tuple[int, int], tuple[str, dict[str, Any]]] = {}
    target_files: set[str] = set()
    for wave_dir, manifest in waves:
        wave_id = manifest["wave_id"]
        for key in _MERGE_INVARIANT_KEYS:
            if manifest[key] != reference[key]:
                raise ValueError(
                    f"Wave archives disagree on '{key}': {manifest[key]!r} in {wave_dir} vs "
                    f"{reference[key]!r} in {reference_dir}"
                )
        for bank_id in manifest["active_bank_ids"]:
            if not 0 <= bank_id < manifest["total_banks"]:
                raise ValueError(f"Wave {wave_id} bank {bank_id} is outside [0, {manifest['total_banks']})")
            if bank_id in bank_owner:
                raise ValueError(f"Bank {bank_id} is claimed by wave {bank_owner[bank_id]} and wave {wave_id}")
            bank_owner[bank_id] = wave_id

        for shard in manifest["shards"]:
            _check_wave_shard_meta(wave_dir, manifest, shard)
            key = (shard["layer_idx"], shard["bank_id"])
            if key in shard_plan or shard["file"] in target_files:
                raise ValueError(f"Duplicate shard for layer {key[0]} bank {key[1]} ({shard['file']}) in {wave_dir}")
            shard_plan[key] = (wave_dir, {**shard, "wave_id": wave_id})
            target_files.add(shard["file"])

        missing_pairs = [
            (layer_idx, bank_id)
            for layer_idx in manifest["mount_layers"]
            for bank_id in manifest["active_bank_ids"]
            if (layer_idx, bank_id) not in shard_plan
        ]
        if missing_pairs:
            raise ValueError(f"Wave {wave_id} in {wave_dir} has no shard for (layer, bank) {missing_pairs[:8]}")

    # Pass 2: copy every shard, verifying the bytes that are actually read.
    os.makedirs(output_dir, exist_ok=True)
    merged_shards = []
    for key in sorted(shard_plan):
        wave_dir, shard = shard_plan[key]
        _copy_verified_shard(
            src_path=os.path.join(wave_dir, shard["file"]),
            dst_path=os.path.join(output_dir, shard["file"]),
            byte_size=shard["byte_size"],
            sha256=shard["sha256"],
        )
        merged_shards.append(shard)

    covered_banks = sorted(bank_owner)
    merged = {key: reference[key] for key in _MERGE_INVARIANT_KEYS}
    merged.update(
        {
            "wave_ids": wave_ids,
            "active_bank_ids": covered_banks,
            "num_banks_covered": len(covered_banks),
            "covers_all_banks": len(covered_banks) == reference["total_banks"],
            "pre_attn_sha256": merged_pre_attn,
            "sealed_dense_sha256": merged_sealed_dense,
            "sqnr_summary": _merge_sqnr_summaries(waves),
            "merged_from": [
                {
                    "wave_id": manifest["wave_id"],
                    "active_bank_ids": manifest["active_bank_ids"],
                    "num_shards": len(manifest["shards"]),
                    "manifest_sha256": _sha256_file(os.path.join(wave_dir, MANIFEST_FILENAME)),
                }
                for wave_dir, manifest in waves
            ],
            "total_bytes": sum(shard["byte_size"] for shard in merged_shards),
            "shards": merged_shards,
        }
    )

    manifest_path = os.path.join(output_dir, MANIFEST_FILENAME)
    _write_json_atomically(manifest_path, merged)
    return manifest_path, merged
