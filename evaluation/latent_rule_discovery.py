"""Bounded fabricated hidden-rule identification, not a neural or AGI result."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from itertools import product
import json
import random
import time

STATES = range(256)
OPS = ('rotate', 'swap', 'invert_low', 'invert_high', 'conditional', 'reverse')
BUDGETS = (0, 1, 4, 16, 32)
SEEDS = (30301, 30302, 30303, 30304)
HOLDOUT = 64


def primitive(name, x):
    if type(x) is not int or not 0 <= x <= 255:
        raise ValueError('state must be an unsigned byte')
    if name == 'rotate':
        return ((x << 1) & 255) | (x >> 7)
    if name == 'swap':
        return (x & 0xFC) | ((x & 1) << 1) | ((x >> 1) & 1)
    if name == 'invert_low':
        return x ^ 0x0F
    if name == 'invert_high':
        return x ^ 0xF0
    if name == 'conditional':
        return x ^ (0x20 if x & 4 else 0)
    if name == 'reverse':
        return int(f'{x:08b}'[::-1], 2)
    raise ValueError('unknown primitive')


def program_map(program):
    out = []
    for x in STATES:
        for op in program:
            x = primitive(op, x)
        out.append(x)
    return bytes(out)


def grammar(max_depth):
    if type(max_depth) is not int or not 1 <= max_depth <= 4:
        raise ValueError('bounded depth 1..4')
    unique = {}
    for depth in range(1, max_depth + 1):
        for seq in product(OPS, repeat=depth):
            unique.setdefault(program_map(seq), seq)
    return unique


def select_maps():
    """Selection depends on fixed hashes, never on candidate accuracy."""
    known = grammar(3)
    outer = grammar(4)
    ranked = lambda maps, label: sorted(maps, key=lambda m: (sha256(label + m).digest(), m))
    novel_composition = ranked([m for m, p in known.items() if len(p) == 3], b'known-depth-3')[:4]
    unseen_family = ranked([m for m in outer if m not in known], b'outside-depth-3')[:4]
    if len(novel_composition) != 4 or len(unseen_family) != 4:
        raise RuntimeError('insufficient distinct targets')
    return tuple(known), tuple(novel_composition), tuple(unseen_family)


def observations(seed):
    order = list(STATES)
    random.Random(seed).shuffle(order)
    train, test = tuple(order[:max(BUDGETS)]), tuple(order[-HOLDOUT:])
    assert not (set(train) & set(test)) and len(set(train + test)) == len(train + test)
    return train, test


def consistent(hypotheses, pairs):
    """Only observed input/output pairs, never hidden labels or target ID."""
    if not all(type(x) is int and type(y) is int and 0 <= x < 256 and 0 <= y < 256 for x, y in pairs):
        raise ValueError('invalid examples')
    return tuple(h for h in hypotheses if all(h[x] == y for x, y in pairs))


def vote(hypotheses, x):
    return Counter(h[x] for h in hypotheses)


def nearest(pairs, x):
    if not pairs:
        return Counter()
    d = min((x ^ a).bit_count() for a, _ in pairs)
    return Counter(b for a, b in pairs if (x ^ a).bit_count() == d)


def score(votes, target):
    n = sum(votes.values())
    if not n:
        return None, False, 1 - 1/256
    p = {y: k / n for y, k in votes.items()}
    top = max(p.values())
    winners = [y for y, prob in p.items() if prob == top]
    label = winners[0] if len(winners) == 1 else None
    brier = 1 + sum(v * v for v in p.values()) - 2 * p.get(target, 0.)
    return label, label == target, brier


def evaluate(hypotheses, target, train, test, budget):
    if budget not in BUDGETS or len(set(train + test)) != len(train + test):
        raise ValueError('invalid budget or overlapping split')
    pairs = tuple((x, target[x]) for x in train[:budget])
    viable = consistent(hypotheses, pairs)
    arms = {k: {'correct': 0, 'covered': 0, 'brier_sum': 0.} for k in ('grammar', 'nearest', 'majority', 'exact_memory')}
    memory = dict(pairs)
    mode = Counter(y for _, y in pairs)
    for x in test:
        # Freeze all forecasts before any held label is consumed.
        predictions = {'grammar': vote(viable, x), 'nearest': nearest(pairs, x),
                       'majority': mode, 'exact_memory': Counter([memory[x]]) if x in memory else Counter()}
        for name, ballot in predictions.items():
            y, correct, brier = score(ballot, target[x])
            s = arms[name]
            s['covered'] += int(y is not None)
            s['correct'] += int(correct)
            s['brier_sum'] += brier
    return {'budget': budget, 'held': len(test), 'viable': len(viable), 'arms': arms}


def run():
    started = time.monotonic()
    candidates, within, outside = select_maps()
    result = {'scope': 'fabricated_byte_transformations_not_neural_inference', 'candidate_count': len(candidates),
              'budgets': BUDGETS, 'held_per_world': HOLDOUT, 'rows': [], 'promoted': False}
    for family, targets in (('known_grammar_new_composition', within), ('outside_grammar', outside)):
        for seed, target in zip(SEEDS, targets):
            train, test = observations(seed)
            for n in BUDGETS:
                row = evaluate(candidates, target, train, test, n)
                row.update(family=family, seed=seed, target_sha256=sha256(target).hexdigest())
                result['rows'].append(row)
    result['elapsed_s'] = time.monotonic() - started
    if len(result['rows']) != 40 or result['elapsed_s'] > 15:
        raise RuntimeError('bounded experiment incomplete')
    return result


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True, allow_nan=False))
