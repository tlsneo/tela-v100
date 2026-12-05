"""CPU-only contract tests for Raylight-style Ulysses and stable Ring LSE.

No external dependencies, no GPU, no data files. Small synthetic tensors model
the peer-major packing/truncation/restore contract; not NCCL or kernel tests.
"""
import math
import random


def attn(q, keys, values):
    if not keys:
        return [0.0] * len(q), -math.inf
    s = [math.fsum(a * b for a, b in zip(q, k)) / math.sqrt(len(q)) for k in keys]
    m = max(s)
    weights = [math.exp(x - m) for x in s]
    den = math.fsum(weights)
    o = [math.fsum(w * v[d] for w, v in zip(weights, values)) / den for d in range(len(q))]
    return o, m + math.log(den)


def merge(a, b):
    oa, la = a
    ob, lb = b
    if la == -math.inf:
        return ob, lb
    if lb == -math.inf:
        return oa, la
    m = max(la, lb)
    wa, wb = math.exp(la - m), math.exp(lb - m)
    return [(wa * x + wb * y) / (wa + wb) for x, y in zip(oa, ob)], m + math.log(wa + wb)


def test_case(s, h, d, p, seed):
    rng = random.Random(seed)
    n = (s + p - 1) // p
    nh = (h + p - 1) // p
    zero = [0.0] * d
    # sequence-major [token][head][dim], explicit suffix padding.
    def make():
        return [[[rng.uniform(-3, 3) for _ in range(d)] if t < s and j < h else zero[:]
                 for j in range(nh * p)] for t in range(n * p)]
    q, k, v = make(), make(), make()
    # Each source rank packs a separate chunk for every destination head owner.
    def exchange(x):
        send = [[[row[dst * nh:(dst + 1) * nh] for row in x[src*n:(src+1)*n]]
                 for dst in range(p)] for src in range(p)]
        return [[row for src in range(p) for row in send[src][dst]] for dst in range(p)]
    eq, ek, ev = map(exchange, (q, k, v))
    outputs = []
    max_ring_error = 0.0
    max_dense_error = 0.0
    for dst in range(p):
        out = []
        for t in range(s):
            row = []
            for j in range(nh):
                # Key insight: trim globally valid length before softmax.
                keys, vals = [r[j] for r in ek[dst][:s]], [r[j] for r in ev[dst][:s]]
                got, lse = attn(eq[dst][t][j], keys, vals)
                ring = (zero[:], -math.inf)
                for src in range(p):
                    ring = merge(ring, attn(eq[dst][t][j], keys[src*n:(src+1)*n], vals[src*n:(src+1)*n]))
                max_ring_error = max(max_ring_error, max(abs(a-b) for a,b in zip(got, ring[0])), abs(lse-ring[1]))
                row.append(got)
            out.append(row)
        out.extend([[zero[:] for _ in range(nh)] for _ in range(n*p-s)])
        outputs.append(out)
    # Inverse exchange: local sequence rank receives each destination's heads.
    restored = [[x for owner in range(p) for x in outputs[owner][t]][:h] for t in range(n*p)]
    for t in range(s):
        for j in range(h):
            ref = attn(q[t][j], [r[j] for r in k[:s]], [r[j] for r in v[:s]])[0]
            max_dense_error = max(max_dense_error, max(abs(a-b) for a,b in zip(restored[t][j], ref)))
    assert max_dense_error < 1e-12 and max_ring_error < 1e-12
    print(f"PASS: S={s}, H={h}, D={d}, P={p}, token pad={n*p-s}, head pad={nh*p-h}, dense_err={max_dense_error:.3g}, ring_err={max_ring_error:.3g}")


def main():
    for p in (1, 2, 4, 6):
        test_case(13, 56, 4, p, 70+p)
    test_case(3, 56, 4, 6, 76)  # empty token shards
    test_case(12, 56, 4, 6, 77) # only head padding
    # Dummy zero keys are NOT masked by zero values: denominator changes.
    ref, _ = attn([1.0], [[1.0]], [[2.0]])
    wrong, _ = attn([1.0], [[1.0], [0.0]], [[2.0], [0.0]])
    assert ref[0] == 2.0 and wrong[0] < ref[0]
    assert merge(([0.0], -math.inf), ([0.0], -math.inf))[1] == -math.inf
    print("PASS: suffix padding must be removed/masked; empty split handling")
    print("SCOPE: CPU scalar mapping/LSE only, not NCCL, actual H3, or GPU performance")


if __name__ == "__main__":
    main()
