# miles_plugins/models/kimi_k3/prm_v6/quant_int4_g32.py
"""Canonical Cross-Agent Contract: int4_sym_g32 symmetric quantization for PRM-V6 weights."""

import hashlib
import json
import math
import os
from typing import Any

import torch


def quantize_int4_sym_g32(
    weights: torch.Tensor,
    group_size: int = 32,
    num_threads: int | None = None,
) -> tuple[torch.Tensor, int, int]:
    """Quantize FP32/BF16 weights [num_slots, 2 * hidden_size] to int4_sym_g32 format.

    Returns (packed_tensor, raw_slot_bytes, slot_stride_bytes).
    packed_tensor shape: [num_slots, slot_stride_bytes], dtype: torch.uint8.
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

    packed_tensor = torch.zeros((num_slots, slot_stride_bytes), dtype=torch.uint8)
    packed_tensor[:, :hidden_size] = packed_int4
    packed_tensor[:, hidden_size : hidden_size + num_groups * 2] = scale_bytes

    return packed_tensor, raw_slot_bytes, slot_stride_bytes


def dequantize_int4_sym_g32(
    packed_tensor: torch.Tensor,
    hidden_size: int,
    group_size: int = 32,
) -> torch.Tensor:
    """Dequantize int4_sym_g32 packed tensor back to FP32 tensor [num_slots, 2 * hidden_size]."""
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

    unpacked_q = torch.empty((num_slots, 2 * hidden_size), dtype=torch.float32)
    unpacked_q[:, 0::2] = val0.float()
    unpacked_q[:, 1::2] = val1.float()

    scale_expanded = scale_f32.repeat_interleave(group_size, dim=-1)
    reconstructed = unpacked_q * scale_expanded
    return reconstructed


def compute_sqnr(original: torch.Tensor, reconstructed: torch.Tensor) -> float:
    """Compute Signal-to-Quantization-Noise Ratio in dB."""
    orig_f = original.detach().float()
    recon_f = reconstructed.detach().float()

    noise = orig_f - recon_f
    signal_power = (orig_f**2).sum().item()
    noise_power = (noise**2).sum().item()

    if noise_power <= 0.0:
        return float("inf")
    if signal_power <= 0.0:
        return 0.0

    return 10.0 * math.log10(signal_power / noise_power)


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
) -> tuple[str, dict[str, Any]]:
    """Export wave archive and write prm_manifest.json with SHA-256 for all shards."""
    os.makedirs(output_dir, exist_ok=True)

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

        shards_meta.append(
            {
                "layer_idx": layer_idx,
                "bank_id": bank_id,
                "file": filename,
                "byte_offset": 0,
                "num_slots": num_slots,
                "byte_size": len(packed_bytes),
                "sha256": sha256_hash,
            }
        )

    manifest = {
        "format": "prm_v6_int4_sym_g32",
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
        "shards": shards_meta,
    }

    manifest_path = os.path.join(output_dir, "prm_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest_path, manifest
