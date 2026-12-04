#!/usr/bin/env python3
"""Read BCLBIN01 snapshots as NumPy memory maps; use load_snapshot(path)."""
import argparse
import json
import math
from pathlib import Path
import struct

HEADER = struct.Struct("<8s9Q2d")
FIELDS = ("kind", "components", "tau", "x", "y", "z", "step",
          "measurements", "seed", "mu", "dt")


def inspect_snapshot(path):
    """Validate header and exact payload size without loading the payload."""
    path = Path(path)
    with path.open("rb") as stream:
        raw = stream.read(HEADER.size)
    if len(raw) != HEADER.size:
        raise ValueError("Truncated snapshot header")
    magic, *values = HEADER.unpack(raw)
    if magic != b"BCLBIN01":
        raise ValueError("Unsupported snapshot format")
    meta = dict(zip(FIELDS, values))
    dims = tuple(meta[key] for key in ("components", "tau", "x", "y", "z"))
    if any(n == 0 for n in dims):
        raise ValueError("Snapshot dimensions must be positive")
    if meta["kind"] == 1:
        shape, dtype, itemsize = (2,) + dims, "<c16", 16
    elif meta["kind"] == 2:
        shape, dtype, itemsize = dims[2:], "<f8", 8
    else:
        raise ValueError("Unknown snapshot kind")
    expected = HEADER.size + math.prod(shape)*itemsize
    if path.stat().st_size != expected:
        raise ValueError(f"Snapshot size mismatch: expected {expected} bytes")
    meta.update(shape=shape, dtype=dtype)
    return meta


def load_snapshot(path):
    """Return (metadata, read-only NumPy memmap); no full-array copy."""
    import numpy as np
    meta = inspect_snapshot(path)
    data = np.memmap(path, dtype=meta["dtype"], mode="r",
                     offset=HEADER.size, shape=meta["shape"], order="C")
    return meta, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    args = parser.parse_args()
    print(json.dumps(inspect_snapshot(args.path), indent=2))
