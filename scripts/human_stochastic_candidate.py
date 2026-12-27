"""Prospective stochastic AdEx qualification primitives; synthetic use only.

No data acquisition, fitted human results, or runtime model changes.
Run with Python 3.12 / NumPy: python human_stochastic_candidate.py --self-test
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
import hashlib
import math
import re
import unittest
import numpy as np

DT_MS = .1
HORIZON_MS = 1000.
OU_TAU_MS = 5.
SIGMAS_PA = (0., 1., 2., 4., 8., 16.)
MAX_TRAJECTORIES = 128


@dataclass(frozen=True)
class Command:
    sweep: str
    level_fa: int
    waveform_sha256: str
    horizon_ms: float = HORIZON_MS


@dataclass(frozen=True)
class EventOutcome:
    sweep: str
    count: int
    first_ms: float | None
    complete: bool = True

    def validate(self, horizon_ms=HORIZON_MS):
        if not self.complete:
            raise ValueError("incomplete response is not silence")
        if type(self.count) is not int or self.count < 0:
            raise ValueError("nonnegative integer spike count required")
        if (self.count == 0) != (self.first_ms is None):
            raise ValueError("count and first event disagree")
        if self.first_ms is not None and not (math.isfinite(self.first_ms)
                                              and 0 <= self.first_ms <= horizon_ms):
            raise ValueError("invalid first-event time")


def split_commands(commands):
    """Input-only split. All repeats of one physical current group share a role."""
    rows = tuple(commands)
    if not rows or any(type(x) is not Command for x in rows):
        raise ValueError("input-only Command metadata required")
    grouped = defaultdict(list)
    ids = set()
    for x in rows:
        if (not x.sweep or x.sweep in ids or type(x.level_fa) is not int
            or x.level_fa == 0 or x.level_fa > 250_000
            or x.horizon_ms != HORIZON_MS
            or not re.fullmatch("[0-9a-f]{64}", x.waveform_sha256)):
            raise ValueError("invalid/duplicate command metadata")
        ids.add(x.sweep)
        grouped[x.level_fa].append(x)
    neg = sorted(k for k in grouped if k < 0)
    pos = sorted(k for k in grouped if k > 0)
    if len(neg) < 3 or len(pos) < 12:
        raise ValueError("insufficient distinct current levels")
    if any(len(g) < 4 or len({x.waveform_sha256 for x in g}) != 1
           for g in grouped.values()):
        raise ValueError("insufficient exact-command repetitions")
    roles = {k: ("validation" if i == len(neg)//2 else "train")
             for i,k in enumerate(neg)}
    for i,k in enumerate(pos):
        roles[k] = ("train" if i in (0,len(pos)-1) else
                    {1:"validation",2:"test"}.get(i % 4, "train"))
    return dict(sorted(roles.items())), {x.sweep: x.level_fa for x in rows}


def training_groups(roles, sweep_levels, observations):
    actual = {}
    for x in observations:
        if type(x) is not EventOutcome:
            raise ValueError("training outcomes required")
        x.validate()
        if x.sweep in actual or roles.get(sweep_levels.get(x.sweep)) != "train":
            raise ValueError("nontraining or duplicate observation")
        actual[x.sweep] = x
    expected = {s for s,k in sweep_levels.items() if roles[k] == "train"}
    if set(actual) != expected:
        raise ValueError("missing locked training observation")
    grouped = defaultdict(list)
    for s,x in actual.items():
        grouped[sweep_levels[s]].append(x)
    return dict(grouped)


def stratify(roles, training):
    """Define bracket from training responses only; never reassign split."""
    if set(training) != {k for k,r in roles.items() if r == "train"}:
        raise ValueError("not exactly locked training levels")
    levels = sorted(k for k in training if k > 0)
    def silent(k): return all(x.count == 0 for x in training[k])
    def firing(k): return all(x.count > 0 for x in training[k])
    try:
        hi = next(k for k in levels if firing(k))
    except StopIteration as exc:
        raise ValueError("no unanimous training firing level") from exc
    i = levels.index(hi)
    if i == 0 or not silent(levels[i-1]) or hi-levels[i-1] > 10_000:
        raise ValueError("no adjacent <=10pA training onset bracket")
    lo = levels[i-1]
    labels = {}
    for k in roles:
        if roles[k] == "train" or k < 0:
            continue
        if lo < k < hi:
            labels[k] = "near_onset"
        elif k >= hi + 20_000:
            left = max((j for j in levels if j < k), default=None)
            right = min((j for j in levels if j > k), default=None)
            if left is not None and right is not None and firing(left) and firing(right):
                labels[k] = "suprathreshold"
    for role in ("validation","test"):
        for label in ("near_onset","suprathreshold"):
            if not any(roles[k] == role and v == label for k,v in labels.items()):
                raise ValueError("insufficient stratified support; no reassignment")
    return (lo,hi), labels


def score(trajectories, observation, horizon_ms=HORIZON_MS):
    """Equal-mass coherent (count, first event) forecast; exact IBS/CRPS."""
    if not math.isfinite(horizon_ms) or horizon_ms <= 0 or not trajectories:
        raise ValueError("invalid complete forecast")
    observation.validate(horizon_ms)
    for x in trajectories:
        x.validate(horizon_ms)
    counts = np.array([x.count for x in trajectories], dtype=float)
    times = np.array([x.first_ms if x.first_ms is not None else np.inf
                      for x in trajectories])
    target = np.inf if observation.first_ms is None else observation.first_ms
    knots = sorted({0.,horizon_ms,*[float(t) for t in times if t < horizon_ms],
                    *([float(target)] if target < horizon_ms else [])})
    ibs = sum((b-a)*(np.mean(times <= a)-float(target <= a))**2
              for a,b in zip(knots[:-1],knots[1:]))/horizon_ms
    crps = np.mean(np.abs(counts-observation.count)) - .5*np.mean(
        np.abs(counts[:,None]-counts[None,:]))
    prob = float(np.mean(counts > 0))
    return {"ibs":float(ibs), "crps":float(crps),
            "presence_brier":(prob-float(observation.count>0))**2,
            "mean_count_mae":abs(float(counts.mean())-observation.count)}


def fi_guard(training, forecasts, bracket):
    """Extra train-only count/presence constraints; not old deterministic gate."""
    if set(training) != set(forecasts):
        raise ValueError("training level coverage mismatch")
    levels = sorted(k for k in training if k > 0)
    lo,hi = bracket
    means = []
    for k in levels:
        obs, pred = training[k], forecasts[k]
        if not obs or not pred:
            raise ValueError("missing group")
        for x in (*obs,*pred):
            x.validate()
        mean = float(np.mean([x.count for x in obs]))
        predicted = float(np.mean([x.count for x in pred]))
        if abs(predicted-mean) > max(2.,.2*mean):
            return False
        means.append((mean,predicted))
        pp = np.mean([x.count > 0 for x in pred])
        if (k == lo and pp > .2) or (k >= hi and all(x.count > 0 for x in obs) and pp < .8):
            return False
    for (u,v),(w,z) in zip(means,means[1:]):
        tol = max(1.,.2*u)
        if w < u-tol or z < v-tol:
            return False
    return True


def rng_for(phase, cell_key, query_key, domain):
    """Different phases/queries/domains get different deterministic streams."""
    if phase not in {"train","validation","test","synthetic"}:
        raise ValueError("bad phase")
    if not all(isinstance(x,str) and x for x in (cell_key,query_key,domain)):
        raise ValueError("empty seed key")
    # Length-delimited fields, not ambiguous separator concatenation.
    parts = ("adelie-stochastic-adex-v1",phase,cell_key,query_key,domain)
    payload = b"".join(len(p.encode()).to_bytes(4,"big")+p.encode() for p in parts)
    return np.random.Generator(np.random.PCG64(
        int.from_bytes(hashlib.sha256(payload).digest()[:16],"big")))


def ou_coefficients(dt_ms, tau_ms=OU_TAU_MS):
    if not (math.isfinite(dt_ms) and math.isfinite(tau_ms)
            and dt_ms > 0 and tau_ms > 0):
        raise ValueError("invalid dt/tau")
    rho = math.exp(-dt_ms/tau_ms)
    return rho, math.sqrt(-math.expm1(-2*dt_ms/tau_ms))


def simulate(*, passive, active, step_pa, hold_pa, initial_mv, noise_pa,
             static_sd=(0.,0.,0.), initial_w_pa=0., phase="synthetic",
             cell_key="fixture", query_key="command", n=64, dt_ms=DT_MS,
             horizon_ms=HORIZON_MS):
    """Research-only fixed AdEx rollout; no train/response parameter estimation.

    static_sd gives TRAINING-pinned SDs for initial voltage, current offset,
    and initial adaptation. OU is a phenomenological current in pA, not an
    independently identified molecular or recording noise source.
    """
    c,g,el = map(float,passive)
    vt,delta,reset,a,tauw,b = map(float,active)
    p = np.asarray([c,g,el,vt,delta,reset,a,tauw,b,step_pa,hold_pa,
                    initial_mv,noise_pa,initial_w_pa,*static_sd],dtype=float)
    if (not np.isfinite(p).all() or c <= 0 or g <= 0
        or not (-62 <= vt <= -35 and .5 <= delta <= 4 and -80 <= reset <= -45
                and 0 <= a <= 5 and 20 <= tauw <= 400 and 0 <= b <= 120)
        or noise_pa not in SIGMAS_PA or len(static_sd) != 3 or min(static_sd)<0
        or type(n) is not int or not 1 <= n <= MAX_TRAJECTORIES
        or dt_ms not in (.1,.05) or not 0 < horizon_ms <= HORIZON_MS
        or not math.isclose(horizon_ms/dt_ms,round(horizon_ms/dt_ms),abs_tol=1e-9)):
        raise ValueError("invalid parameter, noise, or budget")
    static_rng = rng_for(phase,cell_key,query_key,"static")
    ou_rng = rng_for(phase,cell_key,query_key,"ou_path")
    z = static_rng.standard_normal((3,n)) * np.asarray(static_sd)[:,None]
    v = initial_mv + z[0]
    cur = hold_pa+step_pa+z[1]
    w = initial_w_pa+z[2]
    eta = noise_pa*ou_rng.standard_normal(n)
    rho,innov = ou_coefficients(dt_ms)
    counts = np.zeros(n,dtype=np.int32)
    first = np.full(n,np.nan)
    events = [[] for _ in range(n)]
    for k in range(round(horizon_ms/dt_ms)):
        exp = g*delta*np.exp(np.clip((v-vt)/delta,-50,20))
        next_v = v + dt_ms*(-g*(v-el)+exp-w+cur+eta)/c
        w = w + dt_ms*(a*(v-el)-w)/tauw
        cross = next_v >= -20
        v = np.where(cross,reset,next_v)
        w = np.where(cross,w+b,w)
        counts += cross
        first = np.where(cross & np.isnan(first),(k+1)*dt_ms,first)
        for j in np.flatnonzero(cross):
            events[int(j)].append((k+1)*dt_ms)
        eta = rho*eta+noise_pa*innov*ou_rng.standard_normal(n)
        if not (np.isfinite(v).all() and np.isfinite(w).all() and np.isfinite(eta).all()):
            raise ValueError("nonfinite trajectory")
    outs = tuple(EventOutcome(str(j),int(counts[j]),
                              None if np.isnan(first[j]) else float(first[j]))
                 for j in range(n))
    # Coherent full event trajectories underlie count and first-event forecasts.
    return outs, tuple(tuple(e) for e in events)


def passive_covariance_fixture(c=100.,g=5.,tau_w=100.,dt_ms=.5,n=120):
    """Analytic linear-subthreshold fixture, not a fit or human covariance."""
    decay = 1-dt_ms*g/c
    if not 0<decay<1 or n<8:
        raise ValueError("invalid passive fixture")
    i = np.arange(n)
    lag = i[:,None]-i[None,:]
    f = np.where(lag>=0,dt_ms/c*decay**np.maximum(lag,0),0)
    rho,_ = ou_coefficients(dt_ms)
    ou = f @ (rho**np.abs(lag)) @ f.T  # stationary pA^2 unit OU input
    white = f @ f.T  # same response to independently sampled current
    static = np.column_stack((decay**(i+1),f@np.ones(n),
                              -f@np.exp(-i*dt_ms/tau_w)))
    return static,ou,white


def covariance_qualification(empirical, nuisance_basis, measurement, ou_unit, white_unit):
    """Projected training covariance grid screen, not causal noise identification."""
    c,m,o,w = (np.asarray(x,dtype=float) for x in (empirical,measurement,ou_unit,white_unit))
    if c.ndim!=2 or c.shape[0]!=c.shape[1] or c.shape[0]<8:
        raise ValueError("invalid covariance geometry")
    for k in (c,m,o,w):
        if (k.shape!=c.shape or not np.isfinite(k).all()
            or not np.allclose(k,k.T,atol=1e-10,rtol=1e-8)
            or np.linalg.eigvalsh(k)[0] < -1e-8*max(1.,np.linalg.norm(k))):
            raise ValueError("invalid covariance")
    basis=np.asarray(nuisance_basis,dtype=float)
    if basis.ndim!=2 or basis.shape[0]!=len(c) or not np.isfinite(basis).all():
        raise ValueError("invalid nuisance signatures")
    u,s,_=np.linalg.svd(basis,full_matrices=False)
    rank=int(np.sum(s>1e-10*s[0])) if len(s) and s[0]>0 else 0
    if len(c)-rank<4:
        raise ValueError("insufficient innovation dimensions")
    p=np.eye(len(c))-u[:,:rank]@u[:,:rank].T
    c,m,o,w=(p@k@p for k in (c,m,o,w))
    norm=float(np.linalg.norm(c))
    if norm<1e-10 or np.linalg.norm(o)<1e-12 or np.linalg.norm(w)<1e-12:
        return {"qualified":False,"reason":"unresolved projected covariance"}
    ms=(.8,1.,1.2)  # calibrated measurement covariance uncertainty sensitivity
    null=min(float(np.linalg.norm(c-q*m)) for q in ms)
    white=min(float(np.linalg.norm(c-q*m-max(0.,float(np.sum((c-q*m)*w)/
                                              np.sum(w*w)))*w)) for q in ms)
    errors={sigma:min(float(np.linalg.norm(c-q*m-sigma*sigma*o)) for q in ms)
            for sigma in SIGMAS_PA}
    ordered=sorted(SIGMAS_PA,key=lambda z:(errors[z],z))
    best=ordered[0]
    e=errors[best]
    qualified=(best not in (0.,max(SIGMAS_PA))
               and min(null,white)>1e-10*norm
               and e<=.8*min(null,white)
               and errors[ordered[1]]-e>1e-8*norm)
    return {"qualified":bool(qualified),"selected_sigma_pa":best,
            "normalized_error":e/norm,"null_error":null/norm,
            "white_error":white/norm,"nuisance_rank":rank}


class Tests(unittest.TestCase):
    def fixture(self):
        levels=[-20,-10,-5,5,10,15,20,22,24,26,28,35,45,55,65,75,85,95,105]
        cmds=[Command(f"{k}:{i}",k*1000,hashlib.sha256(str(k).encode()).hexdigest())
              for k in levels for i in range(4)]
        roles,index=split_commands(cmds)
        obs=[EventOutcome(s,0 if k<28000 else (k-22000)//6000,
                          None if k<28000 else 25.)
             for s,k in index.items() if roles[k]=="train"]
        return cmds,roles,index,obs

    def test_split_no_response_leakage(self):
        cmds,roles,index,obs=self.fixture()
        self.assertEqual((roles,index),split_commands(reversed(cmds)))
        self.assertEqual(len({roles[index[x.sweep]] for x in cmds if x.level_fa==24000}),1)
        train=training_groups(roles,index,obs)
        bracket,labels=stratify(roles,train)
        self.assertEqual(bracket,(22000,28000))
        self.assertEqual(labels[24000],"near_onset")
        self.assertEqual(labels[26000],"near_onset")
        self.assertEqual(labels[55000],"suprathreshold")
        self.assertEqual(labels[85000],"suprathreshold")
        with self.assertRaises(ValueError):
            training_groups(roles,index,obs+[EventOutcome("24:0",0,None)])
        with self.assertRaises(ValueError):
            training_groups(roles,index,obs[:-1])
        with self.assertRaises(ValueError):
            split_commands(cmds[:-1])
        with self.assertRaises(ValueError):
            split_commands([*cmds[:-1],Command(cmds[-1].sweep,cmds[-1].level_fa,"a"*64)])

    def test_scores_censoring(self):
        silent=EventOutcome("s",0,None)
        spike=EventOutcome("f",1,500.)
        endpoint=EventOutcome("e",1,1000.)
        mixed=(silent,spike)
        self.assertAlmostEqual(score(mixed,silent)["ibs"],.125)
        self.assertAlmostEqual(score(mixed,spike)["crps"],.25)
        self.assertAlmostEqual(score(mixed,spike)["presence_brier"],.25)
        self.assertEqual(score((endpoint,),silent)["ibs"],0.)
        self.assertEqual(score((endpoint,),silent)["presence_brier"],1.)
        self.assertEqual(score((spike,),silent)["crps"],1.)
        for bad in (EventOutcome("x",0,None,False),EventOutcome("x",1,None),
                    EventOutcome("x",0,2.),EventOutcome("x",1,1001.)):
            with self.assertRaises(ValueError):
                score(mixed,bad)

    def test_fi_reject_underfiring(self):
        _,roles,index,obs=self.fixture()
        tr=training_groups(roles,index,obs)
        bracket,_=stratify(roles,tr)
        self.assertTrue(fi_guard(tr,tr,bracket))
        silent={k:(EventOutcome("p",0,None),) for k in tr}
        self.assertFalse(fi_guard(tr,silent,bracket))

    def test_seed_and_dt(self):
        a=rng_for("train","c","s","ou").standard_normal(16)
        np.testing.assert_array_equal(a,rng_for("train","c","s","ou").standard_normal(16))
        for key in (("validation","c","s","ou"),("test","c","s","ou"),
                    ("train","c","t","ou"),("train","c","s","static")):
            self.assertFalse(np.array_equal(a,rng_for(*key).standard_normal(16)))
        rho,inn=ou_coefficients(.1); rho2,inn2=ou_coefficients(.05)
        self.assertAlmostEqual(rho,rho2*rho2)
        self.assertAlmostEqual(inn*inn,inn2*inn2*(1+rho2*rho2))
        self.assertAlmostEqual(1.,rho*rho+inn*inn)

    def test_deterministic_nesting_and_replay(self):
        p=(100.,5.,-65.)
        active=(-50.,2.,-65.,2.,100.,20.)
        init=dict(passive=p,active=active,step_pa=200.,hold_pa=0.,initial_mv=-65.,
                  n=4,horizon_ms=100.)
        zero,events=simulate(**init,noise_pa=0.)
        v,w=-65.,0.
        reference=[]
        for k in range(1000):
            next_v=v+.1*(-5*(v+65)+10*math.exp(max(-50,min(20,(v+50)/2)))-w+200)/100
            w=w+.1*(2*(v+65)-w)/100
            if next_v>=-20:
                reference.append((k+1)*.1);v=-65.;w+=20
            else:
                v=next_v
        self.assertTrue(len(reference)>0)
        self.assertTrue(all(tuple(reference)==r for r in events))
        for out,ev in zip(zero,events):
            self.assertEqual((out.count,out.first_ms),(len(ev),ev[0] if ev else None))
        self.assertEqual(simulate(**init,noise_pa=4.),simulate(**init,noise_pa=4.))

    def test_covariance_identification_and_degeneracy(self):
        basis,ou,white=passive_covariance_fixture()
        static=basis@np.diag([4.,64.,64.])@basis.T
        measure=np.eye(len(ou))*.0025
        positive=static+measure+16*ou
        result=covariance_qualification(positive,basis,measure,ou,white)
        self.assertTrue(result["qualified"])
        self.assertEqual(result["selected_sigma_pa"],4.)
        self.assertFalse(covariance_qualification(static+measure,basis,measure,ou,white)["qualified"])
        self.assertFalse(covariance_qualification(positive,basis,measure,ou,ou)["qualified"])
        self.assertFalse(covariance_qualification(static+measure+256*ou,basis,measure,ou,white)["qualified"])


if __name__=="__main__":
    unittest.main(argv=["human_stochastic_candidate"],verbosity=2)
