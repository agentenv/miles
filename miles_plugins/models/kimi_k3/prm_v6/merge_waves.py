"""Stage 5 merge CLI: the one entry point that merges per-wave int4_sym_g32 archives.

    python -m miles_plugins.models.kimi_k3.prm_v6.merge_waves \\
        --wave-dirs /prm_waves/wave1 /prm_waves/wave2 /prm_waves/wave3 /prm_waves/wave4 \\
        --output-dir /prm_waves/merged \\
        --sealed-dense-sha256 /prm_waves/sealed_pre_attn_sha256.json

All checks are those of ``merge_wave_int4_archives``; this module only parses arguments and reports. On success
it prints one JSON summary to stdout and exits 0. On a rejected merge it prints the reason to stderr and exits 1,
and the output directory holds no ``prm_manifest.json`` written by this run.
"""

import argparse
import json
import os
import sys
from collections.abc import Sequence
from typing import Any

from miles_plugins.models.kimi_k3.prm_v6.quant_int4_g32 import (
    _sha256_file,
    merge_wave_int4_archives,
    normalize_sealed_dense_sha256,
)

EXIT_OK = 0
EXIT_MERGE_REJECTED = 1
# Keys of a seal file that hold the seal, in order of preference. The Wave-1 trainer writes "sha256".
_SEAL_FILE_KEYS = ("sealed_dense_sha256", "sha256", "pre_attn_sha256")


def load_sealed_dense_sha256(value: str) -> str | dict[str, str]:
    """Resolve ``--sealed-dense-sha256``: a SHA-256 hex digest, or the path of a JSON seal file.

    A seal file is either the per-parameter digest map itself or an object holding the seal (a digest or a
    map) under ``sealed_dense_sha256``, ``sha256`` or ``pre_attn_sha256``.
    """
    if not os.path.isfile(value):
        try:
            digest = normalize_sealed_dense_sha256(value)
        except ValueError:
            digest = None
        if digest is None:
            raise ValueError(f"--sealed-dense-sha256 {value!r} is neither a SHA-256 hex digest nor an existing file")
        return digest
    with open(value, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Seal file {value} must hold a JSON object")
    seal = next((data[key] for key in _SEAL_FILE_KEYS if key in data), data)
    if normalize_sealed_dense_sha256(seal) is None:
        raise ValueError(f"Seal file {value} holds an empty seal")
    return seal


def build_merge_report(manifest_path: str, manifest: dict[str, Any]) -> dict[str, Any]:
    """The summary of a finished merge; ``sealed_dense_sha256`` is the canonical digest of the merged seal."""
    return {
        "status": "merged",
        "manifest_path": manifest_path,
        "manifest_sha256": _sha256_file(manifest_path),
        "wave_ids": manifest["wave_ids"],
        "num_banks_covered": manifest["num_banks_covered"],
        "covers_all_banks": manifest["covers_all_banks"],
        "num_shards": len(manifest["shards"]),
        "total_bytes": manifest["total_bytes"],
        "sealed_dense_sha256": normalize_sealed_dense_sha256(manifest["sealed_dense_sha256"]),
        "sqnr_summary": {key: value for key, value in manifest["sqnr_summary"].items() if key != "per_wave"},
    }


def _write_report(path: str | None, report: dict[str, Any]) -> None:
    if path is None:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m miles_plugins.models.kimi_k3.prm_v6.merge_waves",
        description="Merge per-wave PRM-V6 int4_sym_g32 archives into one archive (Stage 5).",
    )
    parser.add_argument("--wave-dirs", nargs="+", required=True, help="One export directory per wave.")
    parser.add_argument("--output-dir", required=True, help="Destination directory of the merged archive.")
    parser.add_argument(
        "--sealed-dense-sha256",
        default=None,
        help="Sealed Wave-1 dense state every wave must carry: a SHA-256 hex digest or a JSON seal file "
        "(e.g. sealed_pre_attn_sha256.json). Without it the waves' own seals must still agree.",
    )
    parser.add_argument(
        "--allow-unsealed",
        action="store_true",
        help="Let waves without a seal through (sealed waves must still agree). Not for production merges.",
    )
    parser.add_argument("--json-report", default=None, help="Also write the JSON summary (or the error) here.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        expected_seal = (
            None if args.sealed_dense_sha256 is None else load_sealed_dense_sha256(args.sealed_dense_sha256)
        )
        manifest_path, manifest = merge_wave_int4_archives(
            wave_dirs=args.wave_dirs,
            output_dir=args.output_dir,
            require_pre_attn_seal=not args.allow_unsealed,
            expected_sealed_dense_sha256=expected_seal,
        )
    except (ValueError, OSError) as error:  # OSError: a missing manifest / shard / seal file
        print(f"merge_waves: merge rejected: {error}", file=sys.stderr)
        rejection = {"status": "rejected", "error_type": type(error).__name__, "error": str(error)}
        _write_report(args.json_report, rejection)
        return EXIT_MERGE_REJECTED

    report = build_merge_report(manifest_path, manifest)
    _write_report(args.json_report, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
