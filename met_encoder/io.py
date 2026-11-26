"""设备互操作落盘：有符号/无符号同型字节、浮点旁表、量化回执。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .package import DevicePackage, QuantReceipt
    from .quant import QuantizedGroup


def write_interop_bytes(
    out_dir: Path,
    name: str,
    quant: "QuantizedGroup",
) -> dict[str, str]:
    """写出有符号 int8 与二补码无符号 uint8 两份同一位型的字节文件。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    signed_path = out_dir / f"{name}.int8.bin"
    unsigned_path = out_dir / f"{name}.uint8.bin"
    quant.signed_bytes.astype(np.int8).tofile(signed_path)
    quant.unsigned_bytes.astype(np.uint8).tofile(unsigned_path)
    return {"signed": str(signed_path), "unsigned": str(unsigned_path)}


def receipt_to_dict(receipt: "QuantReceipt") -> dict:
    groups_payload = {}
    for g in receipt.admitted:
        quant = receipt.quantized[g]
        support = receipt.support[g]
        groups_payload[str(g)] = {
            "exponent": quant.plan.exponent,
            "scale": quant.plan.scale,
            "signed_codes": [int(b) for b in quant.signed_bytes],
            "unsigned_codes": [int(b) for b in quant.unsigned_bytes],
            "side_table": {str(k): float.hex(v) for k, v in quant.side_table.items()},
            "float_slots": list(quant.plan.float_slots),
            "effective_cells": [list(c) for c in support.effective_cells],
            "missing_cells": [list(c) for c in support.missing_cells],
            "not_arrived_cells": [list(c) for c in support.not_arrived_cells],
            "support_signature": support.signature(),
            "max_abs_error": quant.plan.max_abs_error,
            "total_abs_error": quant.plan.total_abs_error,
            "tolerance": quant.plan.tolerance,
        }
    return {
        "revision_id": receipt.revision_id,
        "request_index": receipt.request_index,
        "requested_groups": list(receipt.requested_groups),
        "budget": receipt.budget,
        "slots_used": receipt.slots_used,
        "admitted": list(receipt.admitted),
        "refused": list(receipt.refused),
        "refusal_reasons": receipt.refusal_reasons,
        "path_digest": receipt.path_digest,
        "groups": groups_payload,
    }


def write_package(out_dir: Path, package: "DevicePackage") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "request_index": package.request_index,
        "requested_groups": list(package.requested_groups),
        "budget": package.budget,
        "revisions": [receipt_to_dict(r) for r in package.revisions],
    }
    manifest = out_dir / f"request_{package.request_index}_budget_{package.budget}.json"
    manifest.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    for receipt in package.revisions:
        for g, quant in receipt.quantized.items():
            name = f"request_{package.request_index}_budget_{package.budget}_rev{receipt.revision_id}_group_{g}"
            write_interop_bytes(out_dir, name, quant)
    return manifest


def read_signed_bytes(path: str | Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.int8)


def read_unsigned_bytes(path: str | Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.uint8)
