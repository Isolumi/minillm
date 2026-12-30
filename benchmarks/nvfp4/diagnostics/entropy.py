"""Check whether the calibrated verifier codes fit a smaller alphabet unchanged."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

TILES = {"gate_up": (1536, 64), "down": (256, 192), "qkv": (384, 64), "out": (256, 64)}
# Every byte stores two consecutive E2M1 values. Treat -0 as +0 for numeric comparisons.
SYMBOL = np.arange(16, dtype=np.uint8)
SYMBOL[8] = 0
BYTE = (SYMBOL[None, :] + 16 * SYMBOL[:, None]).ravel()
PAIR = np.arange(256, dtype=np.uint16)
MAGNITUDES = ((1 << (PAIR & 7)) | (1 << ((PAIR >> 4) & 7))).astype(np.uint8)
SIGNED = (1 << (BYTE & 15).astype(np.uint16)) | (1 << (BYTE >> 4).astype(np.uint16))
POPCOUNT = np.array([i.bit_count() for i in range(65536)], dtype=np.uint8)


def entropy(hist):
    p = hist[hist > 0] / hist.sum()
    return float(-(p * np.log2(p)).sum())


def masks(bits, lookup):
    """Recover the sets of values for each of the 64 groups in a 16 × 64 tile."""
    # feedback.cu writes a group's 16 codes at base and base + 4 words.
    # Keep low row, group parity and (group // 2, high row) separate.
    if bits.dtype != np.uint8 or bits.ndim != 3 or bits.shape[-1] != 512 or not bits.size:
        raise ValueError("Expected nonempty tiles of 512 bytes")
    words = bits.reshape(-1, 8, 2, 2, 4, 4)
    return np.bitwise_or.reduce(lookup[words], axis=(3, 5)).reshape(-1, 64)


def costs(bits):
    mag = masks(bits, MAGNITUDES)
    sy = masks(bits, SIGNED)
    hist = np.bincount(bits.ravel(), minlength=256)
    raw = hist.reshape(16, 16)
    pair = np.bincount(BYTE, weights=hist, minlength=256).reshape(16, 16)
    # An ideal 7-bit lookup can represent the 128 most common pairs.
    covered = np.partition(pair.ravel(), 128)[128:].sum()
    return {
        "weights": 2 * bits.size,
        "entropy_raw": entropy(raw.sum(0) + raw.sum(1)),
        "entropy": entropy(pair.sum(0) + pair.sum(1)),
        "pairs": entropy(pair) / 2,
        "pair_outside_128": 1.0 - float(covered / bits.size),
        "mag4": float((POPCOUNT[mag] <= 4).mean()),
        "sy8": float((POPCOUNT[sy] <= 8).mean()),
        "fits1467": float(((mag & ~np.uint8(0xD2)) == 0).mean()),
        "fits123m4": float(((sy & ~np.uint16(0x1E0F)) == 0).mean()),
        "tile_mag4": float((POPCOUNT[np.bitwise_or.reduce(mag, axis=1)] <= 4).mean()),
        "tile_sy8": float((POPCOUNT[np.bitwise_or.reduce(sy, axis=1)] <= 8).mean()),
    }


def combine(items):
    n = sum(row["weights"] for row in items)
    out = {"weights": n, "matrices": len(items)}
    for key in items[0].keys() - {"layer", "projection", "weights"}:
        out[key] = sum(row[key] * row["weights"] for row in items) / n
    return out


def study(folder):
    source = (folder / "manifest.json").read_bytes()
    files = json.loads(source)["layers"]
    if len(files) != 36:
        raise ValueError("Expected 36 calibrated Qwen layers")
    rows = []
    for i, expected in enumerate(files):
        path = folder / f"{i}.safetensors"
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Changed calibration layer {i}")
        with safe_open(path, framework="numpy") as f:
            for name, tiles in TILES.items():
                if name == "qkv" and i == 0:
                    continue  # The decoder precomputes this projection per vocabulary entry.
                bits = f.get_tensor(f"{name}.bits")
                if bits.shape != tiles + (512,):
                    raise ValueError(f"Unexpected {name} matrix at layer {i}")
                rows.append(dict(layer=i, projection=name, **costs(bits)))
    return {
        "manifest_sha256": hashlib.sha256(source).hexdigest(),
        "summary": {
            "mlp": combine([x for x in rows if x["projection"] in ("gate_up", "down")]),
            "all": combine(rows),
        },
        "matrices": rows,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    data = study(args.work / "calibration")
    args.out.write_text(json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n")
    print(json.dumps(data["summary"], sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
