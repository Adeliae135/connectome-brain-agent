"""Prospective two-stage deterministic AdEx identification helpers.

No readers, networking, held-out loader, or model promotion. Synthetic tests only.
"""
from dataclasses import dataclass
import math
import unittest
import numpy as np

DT = .1
STEPS = 10000
T = 1000.
CUTOFF = -20.
LOW = np.array([-62., .5, -80., 0., 20., 0.])
HIGH = np.array([-35., 4., -45., 5., 400., 120.])
DEFAULT = np.array([-50., 2., -65., 2., 100., 20.])
FIRST_DIM = [0, 1, 3, 4]
AFTER_DIM = [2, 5]


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Command:
    sweep: int
    key: int  # .001 pA


@dataclass(frozen=True)
class Train:
    command: Command
    holding_pA: float
    initial_mV: float
    first_ms: float | None
    count: int
    times_ms: np.ndarray
    response_mV: np.ndarray


def layout(commands):
    """Input-only grouping; later technical QC must retain every group."""
    commands = tuple(commands)
    require(commands and all(type(c) is Command and type(c.sweep) is int
                            and type(c.key) is int and 0 < c.key <= 250000
                            for c in commands), "invalid command-only inventory")
    require(len({c.sweep for c in commands}) == len(commands), "duplicate sweep")
    levels = sorted({c.key for c in commands})
    require(len(levels) >= 12, "insufficient distinct positive levels")
    groups = {k: tuple(c for c in commands if c.key == k) for k in levels}
    require(all(len(v) >= 4 for v in groups.values()), "insufficient repeats")
    out = {"train": [], "validation": [], "test": []}
    for i, k in enumerate(levels):
        role = ("train" if i in (0, len(levels)-1)
                else {0: "train", 1: "validation", 2: "test", 3: "train"}[i % 4])
        out[role].extend(sorted(groups[k], key=lambda c: c.sweep))
    require(all(out.values()), "missing split")
    return {r: tuple(v) for r, v in out.items()}


def checked_training(rows, split):
    rows = tuple(rows)
    require(all(type(r) is Train for r in rows), "only training row type allowed")
    expected = set(split["train"])
    require(len({r.command for r in rows}) == len(rows)
            and {r.command for r in rows} <= expected, "nontraining or duplicate rows")
    keys = sorted({c.key for c in expected})
    require(all(sum(r.command.key == k for r in rows) >= 4 for k in keys),
            "training group lost after QC; no reassignment")
    for r in rows:
        require(type(r.count) is int and r.count >= 0
                and (r.first_ms is None) == (r.count == 0)
                and (r.first_ms is None or math.isfinite(r.first_ms) and 0 <= r.first_ms <= T)
                and math.isfinite(r.holding_pA) and math.isfinite(r.initial_mV)
                and r.initial_mV < CUTOFF, "invalid training event/input")
    return tuple(sorted(rows, key=lambda r: (r.command.key, r.command.sweep)))


def bracket(rows, split):
    rows = checked_training(rows, split)
    keys = sorted({r.command.key for r in rows})
    silent = [k for k in keys if all(r.count == 0 for r in rows if r.command.key == k)]
    firing = [k for k in keys if all(r.count > 0 for r in rows if r.command.key == k)]
    if not silent or not firing or not 0 < min(firing)-max(silent) <= 10000:
        return None
    low, high = max(silent), min(firing)
    supra = [k for k in keys if k >= high+20000]
    if len(supra) < 2:
        return None
    for role in ("validation", "test"):
        kk = {c.key for c in split[role]}
        if not any(low < k < high for k in kk):
            return None
        if not any(min(supra) < k < max(supra) for k in kk):
            return None
    return low, high


def parameter_bank(stage, first=None):
    if stage == 1:
        require(first is None, "stage-1 bank cannot depend on stage 2")
        dims, n, seed, anchor = FIRST_DIM, 256, 20261227, DEFAULT.copy()
    else:
        require(stage == 2 and first is not None, "missing stage-1 lock")
        anchor = np.asarray(first, dtype=float).copy()
        require(anchor.shape == (6,) and np.isfinite(anchor).all()
                and np.all(LOW <= anchor) and np.all(anchor <= HIGH), "invalid stage-1 lock")
        dims, n, seed = AFTER_DIM, 128, 20261228
    out = np.broadcast_to(anchor, (n+1, 6)).copy()
    out[1:, dims] = np.random.default_rng(seed).uniform(LOW[dims]+1e-8, HIGH[dims]-1e-8,
                                                          (n, len(dims)))
    return out


def targets(rows):
    grid = np.arange(1000.)
    obs, masks = [], []
    for r in rows:
        t = np.asarray(r.times_ms, dtype=float)
        v = np.asarray(r.response_mV, dtype=float)
        require(t.ndim == 1 and len(t) >= 2 and v.shape == t.shape
                and np.isfinite(t).all() and np.isfinite(v).all()
                and (np.diff(t) > 0).all(), "invalid time/voltage")
        mask = np.ones(len(grid), dtype=bool) if r.first_ms is None else grid <= r.first_ms-2.
        require(mask.sum() >= 10 and t[0] <= grid[mask][0] and t[-1] >= grid[mask][-1],
                "insufficient fixed pre-event voltage support")
        obs.append(np.interp(grid, t, v))
        masks.append(mask)
    return np.asarray(obs).T, np.asarray(masks).T


def first_model(parameters, rows, passive):
    """Exact reference until first cutoff; then latch, never inspect reset/b.

    Returns first-event times (NaN = silence), observed-fixed pre-event RMSE.
    Use bounded <=32 parameter batches. No voltage traces escape.
    """
    p = np.asarray(parameters, dtype=float)
    require(p.ndim == 2 and 0 < len(p) <= 32 and p.shape[1] == 6
            and np.isfinite(p).all() and (LOW <= p).all() and (p <= HIGH).all(),
            "invalid or oversized parameter batch")
    c, gl, el = map(float, passive)
    require(np.isfinite([c, gl, el]).all() and c > 0 and gl > 0, "invalid passive")
    y, mask = targets(rows)
    vt, delta, a, tauw = (p[:, d, None] for d in FIRST_DIM)
    current = np.array([r.holding_pA+r.command.key/1000. for r in rows])[None, :]
    v = np.broadcast_to(np.array([r.initial_mV for r in rows]), (len(p), len(rows))).copy()
    w = np.zeros_like(v)
    first = np.full(v.shape, np.nan)
    err = np.where(mask[0], (v-y[0])**2, 0.)
    for k in range(1, STEPS+1):
        active = np.isnan(first)
        exp = gl*delta*np.exp(np.clip((v-vt)/delta, -50., 20.))
        v_next = v+DT*(-gl*(v-el)+exp-w+current)/c
        w_next = w+DT*(a*(v-el)-w)/tauw
        require(np.isfinite(v_next).all() and np.isfinite(w_next).all(), "nonfinite state")
        cross = active & (v_next >= CUTOFF)
        first = np.where(cross, k*DT, first)
        v = np.where(active & ~cross, v_next, CUTOFF)
        w = np.where(active, w_next, w)
        if k % 10 == 0 and k < STEPS:
            err += np.where(mask[k//10], (v-y[k//10])**2, 0.)
    rmse = np.sqrt(err/mask.sum(axis=0))
    require(np.isfinite(rmse).all(), "nonfinite voltage loss")
    return first, rmse


def grouped_mean(arr, keys, scope):
    """Equal group weighting, then equal nonempty strata weighting."""
    level = np.array(keys)
    distinct = sorted(set(keys))
    low, high = scope
    strata = ([k for k in distinct if low <= k <= high],
              [k for k in distinct if k >= high+20000],
              [k for k in distinct if k < low or high < k < high+20000])
    return np.mean(np.stack([
        np.mean(np.stack([np.mean(arr[..., level == k], axis=-1) for k in group]),
                axis=0) for group in strata if group], axis=0), axis=0)


def valid_first(first):
    return np.all(np.isnan(first) | (np.isfinite(first) & (first >= 0.) & (first <= T)))


def first_scores(first, rmse, rows, scope):
    first, rmse = np.asarray(first, dtype=float), np.asarray(rmse, dtype=float)
    require(first.ndim == 2 and first.shape == rmse.shape and first.shape[1] == len(rows)
            and valid_first(first) and np.isfinite(rmse).all() and (rmse >= 0).all(),
            "invalid predictions")
    actual = np.array([np.nan if r.first_ms is None else r.first_ms for r in rows])
    keys = np.array([r.command.key for r in rows])
    presence = np.isfinite(first)
    observed = np.isfinite(actual)
    brier = (presence != observed).astype(float)
    delay = np.abs(np.where(presence, first, T)-np.where(observed, actual, T))/T
    loss = grouped_mean(brier+delay+.5*rmse/5., keys, scope)
    eligible = (rmse <= 5.).all(axis=1)
    for k in np.unique(keys):
        f = keys == k
        if not observed[f].any():
            eligible &= ~presence[:, f].any(axis=1)
        elif observed[f].all():
            complete = presence[:, f].all(axis=1)
            median = np.median(np.where(presence[:, f], np.abs(first[:, f]-actual[f]),
                                        np.inf), axis=1)
            eligible &= complete & (median <= 10.)
    return loss, eligible


def pick_stage1(rows, split, passive):
    rows = checked_training(rows, split)
    scope = bracket(rows, split)
    if scope is None:
        return None
    bank = parameter_bank(1)
    best = None
    for start in range(0, len(bank), 32):
        p = bank[start:start+32]
        first, rmse = first_model(p, rows, passive)
        loss, ok = first_scores(first, rmse, rows, scope)
        for j in np.flatnonzero(ok):
            # strict comparison gives stable original-bank tie-break
            if best is None or loss[j] < best["loss"]:
                best = {"params": p[j].copy(), "first_ms": first[j].copy(),
                        "loss": float(loss[j]), "scope": scope, "index": start+int(j)}
    return best


def stage2_select(bank, counts, first, original_loss, locked, rows, split):
    """Select training-only full-reference predictions without reopening first fit."""
    checked = checked_training(rows, split)
    require(tuple(r.command for r in rows) == tuple(r.command for r in checked),
            "stage-2 rows not in canonical training order")
    bank = np.asarray(bank, dtype=float)
    count = np.asarray(counts, dtype=float)
    first = np.asarray(first, dtype=float)
    loss = np.asarray(original_loss, dtype=float)
    frozen = np.asarray(locked["params"], dtype=float)
    frozen_first = np.asarray(locked["first_ms"], dtype=float)
    require(np.array_equal(bank, parameter_bank(2, frozen)), "unexpected stage-2 bank")
    require(count.shape == first.shape == (len(bank), len(rows))
            and loss.shape == (len(bank),) and frozen_first.shape == (len(rows),)
            and valid_first(first) and valid_first(frozen_first)
            and np.isfinite(count).all() and (count >= 0).all()
            and np.equal(count, np.floor(count)).all() and np.isfinite(loss).all()
            and (loss >= 0).all() and np.array_equal(count > 0, np.isfinite(first)),
            "invalid stage-2 evidence")
    require(np.array_equal(first, np.broadcast_to(frozen_first, first.shape), equal_nan=True),
            "first-event parity broken; abort whole experiment")
    keys = np.array([r.command.key for r in rows])
    obs = np.array([r.count for r in rows])
    ok = np.ones(len(bank), dtype=bool)
    for k in np.unique(keys):
        f = keys == k
        mean = obs[f].mean()
        residual = count[:, f]-obs[f]
        ok &= np.abs(residual.mean(axis=1)) <= max(1., .1*mean)
        ok &= np.abs(residual).mean(axis=1) <= max(2., .2*mean)
    choices = np.flatnonzero(ok)
    if not len(choices):
        return None
    j = choices[int(np.argmin(loss[choices]))]
    return {"params": bank[j].copy(), "loss": float(loss[j]), "index": int(j)}


class Synthetic(unittest.TestCase):
    @staticmethod
    def fixture():
        levels = [10,12,14,16,36,38,40,42,44,46,48,50]
        cs = [Command(i*4+j, k*1000) for i,k in enumerate(levels) for j in range(4)]
        split = layout(cs)
        rows = tuple(Train(c, 0., -65., None if c.key < 16000 else 80.,
                           0 if c.key < 16000 else 5, np.arange(1000.), np.full(1000,-65.))
                     for c in split["train"])
        return split, rows

    def test_input_only_and_reject_leakage(self):
        split, rows = self.fixture()
        self.assertEqual(bracket(rows, split), (10000, 16000))
        self.assertEqual(layout([c for v in split.values() for c in reversed(v)]), split)
        foreign = Train(split["test"][0], 0., -65., None, 0, np.arange(1000.), np.full(1000,-65.))
        with self.assertRaises(ValueError):
            checked_training((*rows,foreign), split)
        with self.assertRaises(ValueError):
            checked_training(rows[1:], split)

    def test_bracket_abstains_after_inversion(self):
        split, rows = self.fixture()
        bad = tuple(Train(r.command,0.,-65.,None if r.command.key == 42000 else r.first_ms,
                          0 if r.command.key == 42000 else r.count,r.times_ms,r.response_mV)
                    for r in rows)
        self.assertIsNone(bracket(bad, split))

    def test_censor_and_unanimous_guard(self):
        split, rows = self.fixture()
        f = np.array([np.nan if r.first_ms is None else r.first_ms for r in rows])
        pred = np.stack([f, np.full(len(rows), np.nan), np.where(np.isnan(f),1000.,f)])
        loss, ok = first_scores(pred, np.zeros_like(pred), rows, (10000,16000))
        self.assertEqual(loss[0], 0.)
        self.assertGreater(loss[1], 0.)
        self.assertGreater(loss[2], 0.)
        self.assertEqual(ok.tolist(), [True,False,False])

    def test_first_model_reset_invariance(self):
        rows = [Train(Command(1,1000),0.,-65.,None,0,np.arange(1000.),np.full(1000,-65.)),
                Train(Command(2,100000),0.,-65.,80.,5,np.arange(1000.),np.full(1000,-65.))]
        p = np.stack([DEFAULT, DEFAULT])
        p[1, AFTER_DIM] = [-74., 80.]
        f,v = first_model(p, rows, (50.,3.,-65.))
        self.assertTrue(np.array_equal(f[0], f[1], equal_nan=True))
        self.assertTrue(np.array_equal(v[0],v[1]))
        self.assertTrue(np.isnan(f[0,0]))
        self.assertTrue(np.isfinite(f[0,1]))

    def test_mask_does_not_depend_on_prediction(self):
        _, rows = self.fixture()
        _, m = targets(rows)
        self.assertEqual(m[:,0].sum(),1000)
        j = next(i for i,r in enumerate(rows) if r.first_ms is not None)
        self.assertEqual(m[:,j].sum(),79)

    def test_stage2_count_guard_and_parity(self):
        split,rows = self.fixture()
        f = np.array([np.nan if r.first_ms is None else r.first_ms for r in rows])
        locked = {"params":DEFAULT.copy(),"first_ms":f}
        p = parameter_bank(2, DEFAULT)
        count = np.broadcast_to(np.array([r.count for r in rows]), (len(p),len(rows))).copy()
        count[0, np.isfinite(f)] = 1 # severe undercount, low nominal loss
        loss = np.arange(float(len(p)))
        pred = np.broadcast_to(f, count.shape).copy()
        self.assertEqual(stage2_select(p,count,pred,loss,locked,rows,split)["index"],1)
        count[:,np.isfinite(f)] = 1
        self.assertIsNone(stage2_select(p,count,pred,loss,locked,rows,split))
        pred[0,np.isfinite(f)] += .1
        with self.assertRaises(ValueError):
            stage2_select(p,count,pred,loss,locked,rows,split)

    def test_bank_freezes_first_dimensions(self):
        p = parameter_bank(1)
        self.assertEqual(p.shape,(257,6))
        self.assertTrue(np.all(p[:,AFTER_DIM] == DEFAULT[AFTER_DIM]))
        q = parameter_bank(2,p[4])
        self.assertEqual(q.shape,(129,6))
        self.assertTrue(np.all(q[:,FIRST_DIM] == p[4,FIRST_DIM]))




def reference_smoke(source, voltage_source):
    """Reproduce synthetic audits against exactly pinned source text, local-only."""
    import ast
    import hashlib
    from types import SimpleNamespace

    def git_blob(s):
        b = s.encode("utf-8")
        return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()

    require(git_blob(source) == "bb6b15afc97e8516ae1d06f8b1acd501cce7a962"
            and git_blob(voltage_source) == "a8ccdc480a68bb276f49639bf617912c577f79be",
            "reference source pin mismatch")

    def extract(src, names, ns):
        funcs = [n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name in names]
        require(len(funcs) == len(names), "reference function missing")
        exec(compile(ast.Module(body=funcs,type_ignores=[]),"<pinned-reference>", "exec"), ns)

    passive = (50.,3.,-65.)
    ns = dict(np=np,_require=require,NAMES=tuple(range(6)),PASSIVE=passive,
              DT_MS=DT,N_STEPS=STEPS,THRESHOLD_MV=CUTOFF)
    extract(source,("simulate","holding_balance","level_balanced_mean"),ns)
    vn = dict(np=np,_require=require,model=SimpleNamespace(
        **{k:ns[k] for k in ("simulate","level_balanced_mean","DT_MS","N_STEPS")},
        SPIKE_MASK_MS=2.), BATCH=32,MAX_TRACE_BYTES=64_000_000,SAMPLE_STRIDE=10,
        VOLTAGE_WEIGHT=.5,VOLTAGE_SCALE_MV=5.,LATENCY_WEIGHT=.5,LATENCY_SCALE_MS=10.,LATENCY_CAP=5.)
    extract(voltage_source,("voltage_training_loss","training_voltage_mask","weighted_level_mean"),vn)
    rng = np.random.default_rng(709283)
    p = rng.uniform(LOW+1e-6,HIGH-1e-6,(32,6))
    rows = [Train(Command(i,int(rng.integers(1,250001))),float(rng.uniform(-20,20)),
                  float(rng.uniform(-75,-60)),None,0,np.arange(1000.),np.full(1000,-65.))
            for i in range(16)]
    ref_rows = [SimpleNamespace(holding_pA=r.holding_pA,level_key=r.command.key,
                                initial_mV=r.initial_mV) for r in rows]
    _, actual, _, _, _ = ns["simulate"](p,ref_rows,passive=passive)
    first, _ = first_model(p,rows,passive)
    require(np.array_equal(actual,first,equal_nan=True), "randomized first-event parity failed")
    print("Reference parity:",first.size,"pairs;",int(np.isfinite(first).sum()),"spiking;",
          int(np.isnan(first).sum()),"silent; mismatches 0")

    # Known default-generated toy training data; no validation/test responses generated.
    # Recovery here is a pipeline smoke test, not evidence of human fit or identifiability.
    levels = [48,50,52,54,74,76,78,80,82,84,86,88]
    split = layout([Command(i*4+j,k*1000) for i,k in enumerate(levels) for j in range(4)])
    orig = [SimpleNamespace(holding_pA=0.,initial_mV=-65.,level_key=c.key) for c in split["train"]]
    cnt,f,_,trace,events = ns["simulate"](DEFAULT[None,:],orig,passive=passive,record=True)
    rows = tuple(Train(c,0.,-65.,float(f[0,i]) if np.isfinite(f[0,i]) else None,int(cnt[0,i]),
                       np.arange(1000.),trace[:-1:10,0,i].copy()) for i,c in enumerate(split["train"]))
    scope = bracket(rows,split)
    require(scope == (48000,54000), "synthetic bracket changed")
    lock = pick_stage1(rows,split,passive)
    require(lock is not None and lock["index"] == 0 and lock["loss"] <= 1e-12,
            "synthetic first-stage smoke failed")
    bank = parameter_bank(2,lock["params"])
    old_training = [SimpleNamespace(holding_pA=r.holding_pA,initial_mV=r.initial_mV,
                    level_key=r.command.key,sample_times_ms=r.times_ms,response_mV=r.response_mV,
                    spikes_ms=(np.flatnonzero(events[:,0,i])+1)*DT) for i,r in enumerate(rows)]
    cs,fs = [],[]
    for i in range(0,len(bank),32):
        counts,first,*_ = ns["simulate"](bank[i:i+32],old_training,passive=passive)
        cs.append(counts)
        fs.append(first)
    losses = vn["voltage_training_loss"](bank,old_training,
              train_levels=tuple(sorted(set(r.command.key for r in rows))),passive=passive)
    candidate = stage2_select(bank,np.concatenate(cs),np.concatenate(fs),losses,lock,rows,split)
    require(candidate is not None and candidate["index"] == 0 and candidate["loss"] <= 1e-12,
            "synthetic second-stage smoke failed")
    print("Synthetic rows:",len(rows),"training bracket pA: 48–54",
          "stage-1 index/loss:",lock["index"],lock["loss"],
          "stage-2 index/loss:",candidate["index"],candidate["loss"],
          "stage-2 first-event comparisons:",len(bank)*len(rows))
    print("Validation/test/human waveforms: 0/0/0")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    if len(sys.argv) == 3 and sys.argv[1] == "--reference-root":
        root = Path(sys.argv[2]) / "data/empirical/human_patchseq"
        reference_smoke((root / "additional_active.py").read_text(encoding="utf-8"),
                        (root / "l1_voltage_calibration.py").read_text(encoding="utf-8"))
    else:
        unittest.main()
