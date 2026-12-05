#!/usr/bin/env python3
"""Read-only inventory and packed H256 INT4 contract check; no GPU or full model load."""
import argparse
import hashlib
import json
import math
import struct
from pathlib import Path


def inspect(path):
    size = path.stat().st_size
    with path.open("rb") as f:
        raw_size = f.read(8)
        if len(raw_size) != 8:
            raise ValueError(f"{path}: truncated header size")
        length = struct.unpack("<Q", raw_size)[0]
        if not 0 < length <= min(size - 8, 64 << 20):
            raise ValueError(f"{path}: invalid header length")
        raw = f.read(length)
        header = json.loads(raw)
        base = 8 + length
        entries = {k: v for k, v in header.items() if k != "__metadata__"}
        dtype = {}
        for name, v in entries.items():
            dtype[v["dtype"]] = dtype.get(v["dtype"], 0) + 1
            lo, hi = v["data_offsets"]
            if not 0 <= lo <= hi <= size - base:
                raise ValueError(f"{path}: invalid offset {name}")
        def payload(name, limit):
            v = entries[name]
            lo, hi = v["data_offsets"]
            if hi - lo > limit:
                raise ValueError(f"{name}: payload exceeds {limit}")
            f.seek(base + lo)
            data = f.read(hi - lo)
            if len(data) != hi - lo:
                raise ValueError(f"{name}: short read")
            return data
        count = 0
        peak, floor = 0.0, math.inf
        for name in entries:
            if not name.endswith(".comfy_quant"):
                continue
            meta = json.loads(payload(name, 4096))
            if meta.get("format") != "convrot_w4a4":
                continue
            stem = name.removesuffix(".comfy_quant")
            w, s = entries[stem + ".weight"], entries[stem + ".weight_scale"]
            if meta.get("convrot_groupsize") != 256 or w["dtype"] != "I8" or len(w["shape"]) != 2:
                raise ValueError(f"{stem}: wrong packed format")
            n, kp = w["shape"]
            if n <= 0 or kp <= 0 or (2 * kp) % 256 or s["dtype"] != "F32" or s["shape"] != [n]:
                raise ValueError(f"{stem}: wrong shape/scale")
            if w["data_offsets"][1] - w["data_offsets"][0] != n * kp:
                raise ValueError(f"{stem}: packed byte count mismatch")
            values = struct.unpack(f"<{n}f", payload(stem + ".weight_scale", n * 4))
            if not all(math.isfinite(v) and v > 0 for v in values):
                raise ValueError(f"{stem}: invalid scale")
            floor, peak = min(floor, min(values)), max(peak, max(values))
            count += 1
        print(json.dumps({"file": path.name, "bytes": size, "header_sha256": hashlib.sha256(raw).hexdigest(),
                          "dtype_counts": dtype, "packed_convrot_w4a4": count,
                          "scale_min": floor if count else None, "scale_max": peak if count else None,
                          "nvfp4_scale2_names": sum(k.endswith(".weight_scale_2") for k in entries),
                          "native_int4_q_weight_names": sum(k.endswith(".q_weight") for k in entries)},
                         sort_keys=True), flush=True)
        return count


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--require-packed-count", type=int)
    args = p.parse_args()
    count = sum(inspect(path) for path in args.paths)
    if args.require_packed_count is not None and count != args.require_packed_count:
        raise SystemExit(f"expected {args.require_packed_count} packed projections, got {count}")
