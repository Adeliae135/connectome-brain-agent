"""Fabricated raw-motion family transfer with existing LIF and pair-STDP.

Only the optional CPU experiment uses Torch. Never run on import.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform
import random
import struct

SOURCE_PINS = {
    "core/dynamics/neuron_dynamics.py": "e9ae3a27b5de4c5f57a67decdbb4dacb05ab030b",
    "core/plasticity/synaptic_plasticity.py": "5a096c64e84ed4c38090d63c1a5881cdd636843a",
}
WIDTH = 7
CHANNELS = 98
HIDDEN = 24
K = 6
STEPS = 12
SEEDS = (86301, 86302, 86303)
SUPPORT_ANCHORS = ((1, 1), (1, 3), (3, 1), (3, 3))
HELD_ANCHORS = ((1, 2), (2, 1), (2, 3), (3, 2))
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
COUNTS = {"A_train": 64, "B_train": 48, "A_held": 48,
          "B_held": 32, "C1_held": 80, "C2_held": 20}


def motif_orbit(points):
    forms = []
    for t in range(8):
        form = []
        for y, x in points:
            if t & 1:
                y, x = x, y
            if t & 2:
                y = 2 - y
            if t & 4:
                x = 2 - x
            form.append((y, x))
        forms.append(tuple(sorted(form)))
    return set(forms)


def canonical_motif(points):
    return min(motif_orbit(points))


def all_motifs():
    unique = set()
    for idx in combinations(range(9), 5):
        p = tuple(divmod(i, 3) for i in idx)
        if {y for y, x in p} == set(range(3)) and {x for y, x in p} == set(range(3)):
            unique.add(canonical_motif(p))
    return sorted(unique)


@dataclass(frozen=True)
class Example:
    pixels: tuple[int, ...]
    target: int
    motif_index: int  # evaluator metadata, never passed to encoder
    anchor: tuple[int, int]
    magnitude: int


def render(motif, anchor, direction, magnitude=1):
    y, x = anchor
    dy, dx = DIRECTIONS[direction]
    pixels = [0] * CHANNELS
    for n, (ay, ax) in enumerate(((y, x), (y + magnitude*dy, x + magnitude*dx))):
        for r, c in motif:
            i, j = ay+r, ax+c
            if not (0 <= i < WIDTH and 0 <= j < WIDTH):
                raise ValueError("render outside field")
            pixels[n*WIDTH*WIDTH + i*WIDTH + j] = 1
    return tuple(pixels)


def translated_signature(pixels):
    frames = [tuple(divmod(i, WIDTH) for i, value in enumerate(frame) if value)
              for frame in (pixels[:49], pixels[49:])]
    min_y = min(y for y, x in frames[0])
    min_x = min(x for y, x in frames[0])
    return tuple(tuple(sorted((y-min_y, x-min_x) for y,x in frame)) for frame in frames)


def generate():
    motifs = all_motifs()
    if len(motifs) != 17:
        raise ValueError("canonical motif family count differs from frozen protocol")
    def rows(ids, anchors, magnitude):
        return [Example(render(motifs[i], p, d, magnitude), d, i, p, magnitude)
                for i in ids for p in anchors for d in range(4)]
    result = {
        "A_train": rows(range(4), SUPPORT_ANCHORS, 1),
        "B_train": rows(range(4, 7), SUPPORT_ANCHORS, 1),
        "A_held": rows(range(7, 10), HELD_ANCHORS, 1),
        "B_held": rows(range(10, 12), HELD_ANCHORS, 1),
        "C1_held": rows(range(12, 17), HELD_ANCHORS, 1),
        "C2_held": rows(range(12, 17), ((2, 2),), 2),
    }
    seen = set()
    for k, trials in result.items():
        if len(trials) != COUNTS[k]:
            raise ValueError("dataset count mismatch")
        for label in range(4):
            if sum(t.target == label for t in trials)*4 != len(trials):
                raise ValueError("class imbalance")
        for t in trials:
            if t.pixels in seen:
                raise ValueError("duplicate raw images across locked cohorts")
            seen.add(t.pixels)
            if sum(t.pixels[:49]) != 5 or sum(t.pixels[49:]) != 5:
                raise ValueError("motif cardinality was altered")
    groups = (range(4), range(4,7), range(7,10), range(10,12), range(12,17))
    taken = set()
    for group in groups:
        for i in group:
            orbit = motif_orbit(motifs[i])
            if taken.intersection(orbit):
                raise ValueError("overlapping dihedral motif families")
            taken.update(orbit)
    train_norm = {translated_signature(e.pixels) for k,v in result.items()
                  if k.endswith("_train") for e in v}
    held_norm = {translated_signature(e.pixels) for k,v in result.items()
                 if k.endswith("_held") for e in v}
    if train_norm.intersection(held_norm):
        raise ValueError("translated support/held duplication")
    return result


def centroid_prediction(pixels):
    # Explicit non-learned reference, not an input/feature to any learner.
    sums = []
    for frame in (pixels[:49], pixels[49:]):
        sums.append(tuple(sum(divmod(i, WIDTH)[axis] * v for i, v in enumerate(frame))
                          for axis in (0, 1)))
    dy, dx = (sums[1][i]-sums[0][i] for i in (0, 1))
    if bool(dx) == bool(dy):
        return None
    return DIRECTIONS.index(((dy > 0) - (dy < 0), (dx > 0) - (dx < 0)))


def winner_indices(traces):
    """Pure fixture-tested readout from time-major Boolean spike lists."""
    if len(traces) != STEPS or any(len(row) != HIDDEN for row in traces):
        raise ValueError("wrong spike shape")
    counts = [sum(row[j] for row in traces) for j in range(HIDDEN)]
    first = [next((t for t, row in enumerate(traces) if row[j]), STEPS)
             for j in range(HIDDEN)]
    idx = sorted((i for i in range(HIDDEN) if counts[i] > 0),
                 key=lambda i: (-counts[i], first[i], i))[:K]
    return idx, counts


def scores(guesses, examples):
    if len(guesses) != len(examples):
        raise ValueError("missing predictions")
    truth = [e.target for e in examples]
    c = sum(g is not None and g == y for g, y in zip(guesses, truth))
    w = sum(g is not None and g != y for g, y in zip(guesses, truth))
    return dict(correct=c, wrong=w, abstain=len(guesses)-c-w, n=len(guesses))


def blob_id(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def verify_sources(root):
    for p, pin in SOURCE_PINS.items():
        if blob_id((Path(root) / p).read_bytes()) != pin:
            raise ValueError("source-pin mismatch: " + p)


def digest_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def tensor_digest(*tensors):
    h = hashlib.sha256()
    for tensor in tensors:
        t = tensor.detach().contiguous()
        vals = t.reshape(-1).tolist()
        h.update(json.dumps(list(t.shape), separators=(",", ":")).encode()+b"\n")
        h.update(struct.pack("<" + "d"*len(vals), *vals))
    return h.hexdigest()


class SparseSNN:
    def __init__(self, torch, seed):
        from core.dynamics.neuron_dynamics import LIFNeuron
        from core.plasticity.synaptic_plasticity import PairSTDP, PairSTDPParameters
        self.t = torch
        rng = random.Random(seed)
        self.w = torch.tensor([[rng.uniform(.01, .11) for _ in range(CHANNELS)]
                               for _ in range(HIDDEN)], dtype=torch.float64, device="cpu")
        self.w = self.w * (6.0 / self.w.sum(dim=1, keepdim=True))
        self.lif = LIFNeuron()
        self.plasticity = PairSTDP(torch.arange(CHANNELS, dtype=torch.int64).repeat(HIDDEN),
            torch.arange(HIDDEN, dtype=torch.int64).repeat_interleave(CHANNELS),
            PairSTDPParameters(a_plus=.02))

    def forward(self, pixels):
        t = self.t
        x = t.tensor(pixels, dtype=t.float64, device="cpu")
        current = (1200.0 * (self.w @ x)).unsqueeze(0).expand(STEPS, -1)
        trace = self.lif.simulate(current, dt_ms=1.0)
        indices, counts = winner_indices(trace.spikes.tolist())
        sparse = t.zeros(HIDDEN, dtype=t.float64, device="cpu")
        dense = t.tensor(counts, dtype=t.float64, device="cpu") / STEPS
        if indices:
            sparse[indices] = dense[indices]
        mask = t.zeros(HIDDEN, dtype=t.bool, device="cpu")
        if indices:
            mask[indices] = True
        return sparse, dense, trace.spikes & mask, int(trace.spikes.sum()), int(mask.sum())

    def presentation(self, pixels, learn):
        t = self.t
        _, _, post, emitted, active = self.forward(pixels)
        if learn:
            s = self.plasticity.initial_state(1, CHANNELS, HIDDEN, dtype=t.float64,
                                              initial_weights=self.w.flatten())
            no_pre = t.zeros((1, CHANNELS), dtype=t.bool, device="cpu")
            no_post = t.zeros((1, HIDDEN), dtype=t.bool, device="cpu")
            pre = t.tensor(pixels, dtype=t.bool, device="cpu").unsqueeze(0)
            s, _ = self.plasticity.step(pre, no_post, s, dt_ms=1.0)
            for vector in post:
                s, _ = self.plasticity.step(no_pre, vector.unsqueeze(0), s, dt_ms=1.0)
            w = s.weights.reshape(HIDDEN, CHANNELS)
            self.w = w * (6.0 / w.sum(dim=1, keepdim=True))
            if not bool(t.isfinite(self.w).all()) or float(self.w.min()) < 0 or float(self.w.max()) > 1:
                raise ValueError("invalid learned synaptic weight")
        return emitted, active


class Readout:
    def __init__(self, torch, n):
        self.t = torch
        self.n = n+1
        self.g = torch.zeros((self.n, self.n), dtype=torch.float64, device="cpu")
        self.r = torch.zeros((self.n, 4), dtype=torch.float64, device="cpu")
        self.coef = None
        self.presentations = 0

    def augment(self, feature):
        if tuple(feature.shape) != (self.n-1,):
            raise ValueError("wrong feature width")
        return self.t.cat((feature, feature.new_ones(1)))

    def observe(self, feature, label):
        z = self.augment(feature)
        self.g += self.t.outer(z, z)
        self.r[:, label] += z
        self.presentations += 1

    def solve(self):
        eye = self.t.eye(self.n, device="cpu", dtype=self.t.float64)
        self.coef = self.t.linalg.solve(self.g + .1 * eye, self.r)
        if not bool(self.t.isfinite(self.coef).all()):
            raise ValueError("non-finite ridge coefficients")

    def predict(self, feature):
        if self.coef is None:
            raise RuntimeError("readout not solved")
        if not bool(feature.any()):
            return None
        vals = (self.augment(feature) @ self.coef).tolist()
        order = sorted(range(4), key=lambda i: (-vals[i], i))
        return order[0] if vals[order[0]] - vals[order[1]] >= .05 else None

    def fingerprint(self):
        return tensor_digest(self.g, self.r, self.coef)


def add_count(acc, key, count):
    acc[key] = acc.get(key, 0) + count


def one_seed(torch, data, seed):
    rng = random.Random(seed+100)
    trained = SparseSNN(torch, seed)
    frozen = SparseSNN(torch, seed)
    w0 = trained.w.clone()
    if tensor_digest(w0) != tensor_digest(frozen.w):
        raise ValueError("initialization not paired")
    reads = {name: Readout(torch, n) for name,n in (
        ("learned_sparse", HIDDEN), ("fixed_sparse", HIDDEN),
        ("learned_dense", HIDDEN), ("raw", CHANNELS))}
    report = dict(seed=seed, initialization_sha256=tensor_digest(w0), stages=[])
    held = {k: v for k,v in data.items() if k.endswith("_held")}

    def features(px):
        ls, ld, _, le, la = trained.forward(px)
        fs, _, _, fe, fa = frozen.forward(px)
        return {"learned_sparse": ls, "learned_dense": ld, "fixed_sparse": fs,
                "raw": torch.tensor(px, dtype=torch.float64, device="cpu")}, (le,la,fe,fa)

    for key in ("A_train","B_train"):
        order = list(range(len(data[key])))
        rng.shuffle(order)
        observations = [data[key][i] for i in order]
        row = dict(stage=key, train_order=order, presentations={}, held={})
        activity = {}
        for e in observations:
            for arm,obj,learning in (("learned", trained, True), ("fixed", frozen, False)):
                emitted, active = obj.presentation(e.pixels, learning)
                add_count(activity, arm+"_unlabeled_spikes", emitted)
                add_count(activity, arm+"_unlabeled_selected_units", active)
        row["presentations"]["unlabeled_per_arm"] = len(observations)
        row["presentations"]["labeled_per_readout"] = len(observations)
        row["training_activity"] = activity
        for e in observations:
            fs, _ = features(e.pixels)
            for arm, read in reads.items():
                read.observe(fs[arm], e.target)
        for read in reads.values():
            read.solve()

        def fingerprint():
            return {"learned_weights":tensor_digest(trained.w),"fixed_weights":tensor_digest(frozen.w),
                    **{arm:read.fingerprint() for arm,read in reads.items()}}
        before = fingerprint()
        row["learned_weight_l2_change_from_initial"] = float((trained.w-w0).norm())
        row["fixed_weight_l2_change_from_initial"] = float((frozen.w-w0).norm())
        if row["fixed_weight_l2_change_from_initial"] != 0.0:
            raise ValueError("fixed hidden weights changed")
        for family, tests in held.items():
            g = {arm:[] for arm in list(reads)+["centroid"]}
            stats = {}
            by_motif = {}
            seen_codes = {arm:set() for arm in reads}
            unit_activations = {arm:[0]*(read.n-1) for arm,read in reads.items()}
            silence = {arm:0 for arm in reads}
            for example in tests:
                fs, acts = features(example.pixels)
                for n,i in zip(("learned_spikes","learned_selected_units","fixed_spikes","fixed_selected_units"),acts):
                    add_count(stats,n,i)
                for arm, feature in fs.items():
                    values = tuple(feature.tolist())
                    seen_codes[arm].add(values)
                    silence[arm] += int(not any(values))
                    for i, v in enumerate(values):
                        unit_activations[arm][i] += int(v > 0)
                result = {arm:read.predict(fs[arm]) for arm,read in reads.items()}
                result["centroid"] = centroid_prediction(example.pixels)
                for arm,value in result.items():
                    g[arm].append(value)
                m = by_motif.setdefault(str(example.motif_index), {"examples":[],"predictions":{arm:[] for arm in g}})
                m["examples"].append(example)
                for arm, prediction in result.items():
                    m["predictions"][arm].append(prediction)
            row["held"][family] = {"scores": {arm:scores(v,tests) for arm,v in g.items()},
               "per_motif": {n:{arm:scores(v,m["examples"]) for arm,v in m["predictions"].items()}
                             for n,m in by_motif.items()}, "activity":stats,
               "representations":{arm:dict(unique=len(seen_codes[arm]),empty=silence[arm],
                                           per_unit_positive=unit_activations[arm],
                                           collapsed=len(seen_codes[arm]) <= 1)
                                  for arm in reads}}
        if before != fingerprint():
            raise ValueError("held exposure mutated model/readout state")
        row["frozen_checkpoint_sha256"] = before
        report["stages"].append(row)
    return report


def qualification(rows):
    def tally(stage, family, arm):
        totals = {}
        for row in rows:
            for k,v in row["stages"][stage]["held"][family]["scores"][arm].items():
                add_count(totals,k,v)
        return totals
    def rate(v):
        return v["correct"]/v["n"]
    c1, f1 = (tally(1,"C1_held",n) for n in ("learned_sparse","fixed_sparse"))
    c2, f2 = (tally(1,"C2_held",n) for n in ("learned_sparse","fixed_sparse"))
    old_a,old_b = (tally(i,"A_held","learned_sparse") for i in (0,1))
    held = [tally(1,n,"learned_sparse") for n in ("A_held","B_held","C1_held","C2_held")]
    gain = rate(c1)-rate(f1)
    scale_gain = rate(c2)-rate(f2)
    drop = rate(old_a)-rate(old_b)
    coverage = 1-sum(v["abstain"] for v in held)/sum(v["n"] for v in held)
    collapse = [row["seed"] for row in rows
                if row["stages"][1]["held"]["C1_held"]["representations"]["learned_sparse"]["collapsed"]]
    return {"c1_gain":gain,"c2_gain":scale_gain,"old_decline":drop,"held_coverage":coverage,
            "collapsed_seed_ids":collapse,
            "passes_toy_gate":gain>=.05 and scale_gain>=0 and drop<=.05 and coverage>=.80 and not collapse}


def run():
    verify_sources(Path(__file__).resolve().parents[1])
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = generate()
    with torch.no_grad():
        reports = [one_seed(torch,data,s) for s in SEEDS]
    return {"protocol":"snn-visual-motion-v2","python":platform.python_version(),
            "torch":torch.__version__,"platform":platform.platform(),"device":"cpu","dtype":"float64",
            "threads":1,"interop_threads":1,"source_pins":SOURCE_PINS,
            "split_sha256":digest_json({n:[e.pixels+(e.target,) for e in v] for n,v in data.items()}),
            "metadata_sha256":digest_json({n:[(e.motif_index,e.anchor,e.magnitude,e.target) for e in v] for n,v in data.items()}),
            "counts":COUNTS,"seeds":reports,"qualification":qualification(reports),
            "capacity":{"hidden_weights_per_snn":HIDDEN*CHANNELS,
                "snn_readout_coefficients_each":(HIDDEN+1)*4,
                "raw_readout_coefficients":(CHANNELS+1)*4,
                "snn_ridge_stats_bytes_each":8*((HIDDEN+1)**2+(HIDDEN+1)*4),
                "raw_ridge_stats_bytes":8*((CHANNELS+1)**2+(CHANNELS+1)*4)}}


if __name__ == "__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
