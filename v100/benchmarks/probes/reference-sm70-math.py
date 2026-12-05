"""CPU-only mathematical reference for the local SM70 source audit.

No torch/CUDA, no model downloads, no files written. Python 3.11+ stdlib.
Tests mathematical identities and layouts, not CUDA kernels or hardware speed.
"""
import math
import random
import struct

FP4 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
H4 = ((1, 1, 1, -1), (1, 1, -1, 1),
      (1, -1, 1, 1), (-1, 1, 1, 1))


def butterfly(a):
    return [sum(v * sign for v, sign in zip(a, row)) for row in H4]


def transform_axis(x, stride):
    y = list(x)
    for base in range(0, len(x), 4 * stride):
        for offset in range(stride):
            indices = [base + offset + j * stride for j in range(4)]
            for i, val in zip(indices, butterfly([x[i] for i in indices])):
                y[i] = val
    return y


def ggml_h256(x):
    # Scalar model of the four base-4 digit butterflies.
    for stride in (1, 4, 16, 64):
        x = transform_axis(x, stride)
    return [v / 16 for v in x]


def tela_h256(x):
    # Scalar model of convrot.cuh's 16x16 shared transpose,
    # two length-16 butterflies, transpose back, two more butterflies.
    matrix = [x[i:i + 16] for i in range(0, 256, 16)]
    transposed = [list(row) for row in zip(*matrix)]
    transposed = [transform_axis(transform_axis(row, 4), 1)
                  for row in transposed]
    matrix = [list(row) for row in zip(*transposed)]
    matrix = [transform_axis(transform_axis(row, 4), 1) for row in matrix]
    return [v / 16 for row in matrix for v in row]


def half(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def row_scale(x):
    maximum = max(map(abs, x), default=0.0)
    if not math.isfinite(maximum):
        raise ValueError("non-finite input in reference")
    return math.ldexp(1.0, max(math.frexp(maximum)[1] - 11, 0))


def fp4(code):
    return FP4[code & 7] * (-1 if code & 8 else 1)


def ue4m3(code):
    code &= 0x7f
    if code == 0x7f:
        return math.nan
    exp, mant = (code >> 3) & 15, code & 7
    return math.ldexp(mant, -9) if exp == 0 else math.ldexp(1 + mant / 8, exp - 7)


def pair_pack(codes):
    return bytes(codes[i] | codes[i + 1] << 4 for i in range(0, 16, 2))


def split_pack(codes):
    return bytes(codes[i] | codes[i + 8] << 4 for i in range(8))


def pair_unpack(data):
    return [c for b in data for c in (b & 15, b >> 4)]


def split_unpack(data):
    return [b & 15 for b in data] + [b >> 4 for b in data]


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def main():
    rng = random.Random(70)
    for i in range(256):
        x = [float(j == i) for j in range(256)]
        a, b = ggml_h256(x), tela_h256(x)
        assert a == b
        assert ggml_h256(a) == x
    print("PASS: 256 H256 basis vectors, GGML/Tela scalar layouts and inverse")

    max_rot = 0.0
    for maximum in (0, 1e-8, 2047, 2048, 65504, 66300, 3690000, 1e7, 3.4e38):
        x = [maximum * rng.uniform(-1, 1) for _ in range(256)]
        x[0] = maximum
        s = row_scale(x)
        y = [half(v / s) for v in x]
        assert max(map(abs, y)) <= 2048
        z = [half(v) for v in ggml_h256(y)]
        assert max(map(abs, z)) <= 32768
        max_rot = max(max_rot, max(map(abs, z)))
    # Deliberately align with an H256 row to reach the rotation bound.
    signs = [1 if v > 0 else -1 for v in ggml_h256([1.0] + [0.0] * 255)]
    x = [2047 * v for v in signs]
    z = ggml_h256([half(v / row_scale(x)) for v in x])
    assert max(map(abs, z)) == 32752
    print(f"PASS: dynamic-scale finite range; max sampled rotated={max_rot:g}, aligned bound case=32752")

    for _ in range(24):
        x = [float(rng.randrange(-128, 128)) for _ in range(256)]
        d = [rng.randrange(-127, 128) * 0.25 for _ in range(256)]
        assert abs(dot(ggml_h256(x), d) - dot(x, ggml_h256(d))) < 1e-9
    print("PASS: 24 W8A16 original/rotated-domain FP64 dot-product identities")

    for _ in range(128):
        codes = list(range(16))
        rng.shuffle(codes)
        assert pair_unpack(pair_pack(codes)) == codes
        assert split_unpack(split_pack(codes)) == codes
    assert pair_pack(list(range(16))) != split_pack(list(range(16)))
    assert pair_unpack(split_pack(list(range(16)))) != list(range(16))
    for code in range(16):
        for sf in range(127):
            assert fp4(code) * ue4m3(sf) == (2 * fp4(code)) * (ue4m3(sf) / 2)
    assert math.isnan(ue4m3(127))
    print("PASS: NVFP4 pair vs split packing, 2032 valid E2M1/scale combinations")
    print("SCOPE: scalar CPU reference only; no GPU, actual checkpoint, or kernel performance claims")


if __name__ == "__main__":
    main()
