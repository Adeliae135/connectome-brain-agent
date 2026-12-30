"""Reproducible nine-lamp toy induction controls (Python standard library)."""

import hashlib
import random
import struct


def sha(data):
    return hashlib.sha256(data).hexdigest()


def table_bytes(table):
    return struct.pack("<" + "H" * len(table), *table)


def primitive_tables():
    def op(x, i):
        if i == 0:
            return ((x << 1) & 511) | (x >> 8)
        if i == 1:
            return (x & ~3) | ((x & 1) << 1) | ((x & 2) >> 1)
        if i == 2:
            return x ^ 15
        if i == 3:
            return x ^ 480
        if i == 4:
            return x ^ (32 if x & 4 else 0)
        return int(format(x, "09b")[::-1], 2)
    return [tuple(op(x, i) for x in range(512)) for i in range(6)]


def grammar():
    identity = tuple(range(512))
    visited = {identity: 0}
    frontier = [identity]
    ops = primitive_tables()
    for d in range(1, 5):
        nxt = []
        for old in frontier:
            for op in ops:
                new = tuple(op[y] for y in old)
                if new not in visited:
                    visited[new] = d
                    nxt.append(new)
        frontier = nxt
    return visited


class Affine:
    """Affine prediction with unidentified bits left unpredicted; vector output."""
    def __init__(self, bits, observations):
        self.const = 1 << bits
        self.rows = {}
        self.consistent = True
        for x, y in observations:
            z = x | self.const
            while z:
                k = z.bit_length() - 1
                if k not in self.rows:
                    self.rows[k] = z, y
                    break
                v, w = self.rows[k]
                z, y = z ^ v, y ^ w
            if z == 0 and y != 0:
                self.consistent = False

    def __call__(self, x):
        if not self.consistent:
            return None
        z, y = x | self.const, 0
        while z:
            p = self.rows.get(z.bit_length() - 1)
            if p is None:
                return None
            z, y = z ^ p[0], y ^ p[1]
        return y


def consensus(candidates, x):
    if not candidates:
        return None
    y = candidates[0][x]
    return y if all(t[x] == y for t in candidates[1:]) else None


def classify(guesses, truth):
    assert len(guesses) == len(truth)
    return dict(correct=sum(g is not None and g == t for g, t in zip(guesses, truth)),
                wrong=sum(g is not None and g != t for g, t in zip(guesses, truth)),
                abstain=sum(g is None for g in guesses), n=len(truth))


def panel_suite():
    tables = grammar()
    targets = sorted((t for t, d in tables.items() if d == 4),
                     key=lambda t: sha(b"fresh-panel-v1:" + table_bytes(t)))[:4]
    assert len(set(targets)) == 4
    res = {"bits": 9, "inputs": 512, "augmented_dimension": 10,
           "new_at_depth": [sum(v == d for v in tables.values()) for d in range(5)],
           "worlds": []}
    for i, target in enumerate(targets):
        perm = random.Random(63011 + i).sample(range(512), 512)
        held = perm[-64:]
        ys = [target[x] for x in held]
        assert len(set(perm)) == 512 and set(perm[:32]).isdisjoint(held)
        assert set(target[x] for x in perm[:32]).isdisjoint(ys)
        world = {"id": sha(table_bytes(target)), "seed": 63011 + i,
                 "train32": perm[:32], "held64": held, "budgets": []}
        for k in (0, 1, 4, 8, 10, 16, 32):
            obs = [(x, target[x]) for x in perm[:k]]
            consistent = [t for t in tables if all(t[x] == y for x, y in obs)]
            shallow = [t for t in consistent if tables[t] <= 3]
            aff = Affine(9, obs)
            assert aff.consistent
            recall = dict(obs)
            def nearest(x):
                if not obs:
                    return None
                return min(obs, key=lambda xy: (x ^ xy[0]).bit_count())[1]
            estimates = {
                "depth3": [consensus(shallow, x) for x in held],
                "depth4": [consensus(consistent, x) for x in held],
                "affine": [aff(x) for x in held],
                "exact": [recall.get(x) for x in held],
                "nearest": [nearest(x) for x in held],
            }
            world["budgets"].append({"k": k, "rank": len(aff.rows),
                "consistent3": len(shallow), "consistent4": len(consistent),
                "scores": {n: classify(g, ys) for n, g in estimates.items()}})
        res["worlds"].append(world)
    return res
