"""Synthetic reference for slice-grouped human SynPhys scalar priors.

No SQLite reader, download, raw waveform, donor fields, or model integration.
"""
import hashlib
import math
from dataclasses import dataclass
import unittest

import numpy as np

SALT = "20261227-human-synphys-r21-slice-forecast-v1"
TYPES = ("ex","in")
ROLES = ("train","validation","test")


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Key:
    pair: int       # private in-memory join key, never emitted
    experiment: int
    slice: int
    kind: str


@dataclass(frozen=True)
class Scalar:
    key: Key
    values: tuple   # frozen endpoint ordering; missing represented by None
    dynamics_qc: bool | None = None
    n_source_events: int | None = None


def assign(keys):
    """All source-confirmed human chemical pairs before endpoint outcomes."""
    keys = tuple(keys)
    require(keys and all(type(k) is Key and type(k.pair) is int and type(k.experiment) is int
                        and type(k.slice) is int and all(v > 0 for v in (k.pair,k.experiment,k.slice))
                        and k.kind in TYPES for k in keys),"invalid metadata")
    require(len({k.pair for k in keys})==len(keys),"duplicate pair")
    experiments = {}
    for k in keys:
        require(experiments.setdefault(k.experiment,k.slice)==k.slice,"experiment/slice inconsistency")
    slices = sorted({k.slice for k in keys},
                    key=lambda sid:(hashlib.sha256(f"{SALT}:{sid}".encode()).digest(),sid))
    require(len(slices)>=5,"too few slices")
    role = {s:ROLES[0 if i%5<=2 else 1 if i%5==3 else 2] for i,s in enumerate(slices)}
    return {r:tuple(sorted((k for k in keys if role[k.slice]==r),key=lambda k:k.pair)) for r in ROLES}


def transform(row, panel):
    """Separate positive static PSC scales and signed current-clamp STP summaries.

    Static order: latency_s, psc_amplitude_A, rise_s, decay_tau_s.
    Dynamics order: stp_initial_50hz, stp_induction_50hz, stp_recovery_250ms.
    """
    require(type(row) is Scalar and panel in ("static","dynamics"),"unexpected row/panel")
    size = 4 if panel=="static" else 3
    require(len(row.values)==size,"unexpected outcome dimensions")
    if panel=="dynamics" and (row.dynamics_qc is not True
            or type(row.n_source_events) is not int or row.n_source_events<=0):
        return None,"dynamics_qc_or_event_coverage"
    if any(x is None for x in row.values):
        return None,"missing"
    if any(type(x) not in (int,float) or not math.isfinite(x) for x in row.values):
        return None,"invalid"
    x=np.array(row.values,dtype=float)
    if panel=="static":
        sign_ok = x[1]<0 if row.key.kind=="ex" else x[1]>0
        if not sign_ok or min(x[0],x[2],x[3])<=0:
            return None,"sign_or_nonpositive"
        x[1]=abs(x[1])
        # Natural log of numerical SI values relative to 1 second or 1 ampere.
        x=np.log(x)
    return x,"complete"


def role_rows(rows, split, role, panel):
    rows=tuple(rows)
    require(role in ROLES and set(split)==set(ROLES),"invalid role")
    expected=set(split[role])
    require(all(type(r) is Scalar for r in rows)
            and len({r.key.pair for r in rows})==len(rows)
            and {r.key for r in rows}==expected,"missing/duplicate/non-role row")
    retained=[]
    counts={k:{} for k in TYPES}
    for r in sorted(rows,key=lambda r:r.key.pair):
        x,status=transform(r,panel)
        g=counts[r.key.kind]
        g[status]=g.get(status,0)+1
        if x is not None:
            retained.append((r.key,x))
    return retained,counts


def slice_weights(keys):
    keys=tuple(keys)
    require(bool(keys),"empty sample")
    groups={k.slice for k in keys}
    n={s:sum(k.slice==s for k in keys) for s in groups}
    return np.array([1./(len(groups)*n[k.slice]) for k in keys])


def quantile_left(x,w,q):
    i=np.argsort(x,kind="stable")
    j=min(int(np.searchsorted(np.cumsum(w[i])/w.sum(),q,side="left")),len(i)-1)
    return float(x[i[j]])


def robust_scale(x,w):
    mid=np.array([quantile_left(x[:,i],w,.5) for i in range(x.shape[1])])
    width=np.array([quantile_left(x[:,i],w,.75)-quantile_left(x[:,i],w,.25)
                    for i in range(x.shape[1])])
    require(np.isfinite(mid).all() and np.isfinite(width).all() and (width>0).all(),
            "zero/nonfinite training IQR: abstain")
    return mid,width


def moments(x,w,independent=False):
    """Exact variogram expected cross-feature distances; p=1/2."""
    values=[]
    for i in range(x.shape[1]):
        for j in range(i+1,x.shape[1]):
            if independent:
                # Integrate the exact product of the two finite marginals.
                v=np.sum((w[:,None]*w[None,:])*np.sqrt(np.abs(x[:,i,None]-x[None,:,j])))
            else:
                v=np.dot(w,np.sqrt(np.abs(x[:,i]-x[:,j])))
            values.append(float(v))
    return np.asarray(values)


def distribution(x,w,independent=False):
    return {"points":x.copy(),"weights":w.copy(),"expected":moments(x,w,independent)}


def score(prior,y):
    """Marginal CRPS and variogram score, standardized by training scale."""
    x,w=prior["points"],prior["weights"]
    require(x.ndim==2 and len(x)>0 and y.shape==(x.shape[1],)
            and np.isfinite(x).all() and np.isfinite(y).all()
            and w.shape==(len(x),) and (w>=0).all() and np.isclose(w.sum(),1.),
            "invalid finite forecast")
    crps=[]
    for i in range(x.shape[1]):
        col=x[:,i]
        crps.append(float(np.dot(w,np.abs(col-y[i]))
                         -.5*np.sum(w[:,None]*w[None,:]*np.abs(col[:,None]-col[None,:]))))
    observed=np.array([math.sqrt(abs(y[i]-y[j])) for i in range(len(y)) for j in range(i+1,len(y))])
    vs=float(np.mean((observed-prior["expected"])**2))
    return np.array([vs,*crps])


def sufficient(retained,role):
    nmin=15 if role=="train" else 5
    return {kind:sum(k.kind==kind for k,_ in retained)>=nmin
            and len({k.slice for k,_ in retained if k.kind==kind})>=3 for kind in TYPES}


def freeze_priors(rows,split,panel):
    retained,counts=role_rows(rows,split,"train",panel)
    if not all(sufficient(retained,"train").values()):
        return None,counts
    keys=[k for k,_ in retained]
    x=np.stack([v for _,v in retained])
    w=slice_weights(keys)
    try:
        mid,width=robust_scale(x,w)
    except ValueError:
        return None,counts
    z=(x-mid)/width
    pooled=distribution(z,w)
    typed={}
    for kind in TYPES:
        flag=np.array([k.kind==kind for k in keys])
        kk=[k for k in keys if k.kind==kind]
        wk=slice_weights(kk)
        typed[kind]={"joint":distribution(z[flag],wk),"independent":distribution(z[flag],wk,True),
                     "pooled":pooled}
    return {"panel":panel,"center":mid,"width":width,"types":typed},counts


def assess(prior,rows,split,role):
    """No parameter selection; external adapter must enforce validation-before-test."""
    require(role in ("validation","test"),"not a heldout role")
    retained,counts=role_rows(rows,split,role,prior["panel"])
    adequacy=sufficient(retained,role)
    result={"role":role,"panel":prior["panel"],"eligibility":counts,"types":{}}
    for kind in TYPES:
        group=[(k,(v-prior["center"])/prior["width"]) for k,v in retained if k.kind==kind]
        if not adequacy[kind]:
            result["types"][kind]={"status":"insufficient"}
            continue
        methods=prior["types"][kind]
        per_slice={s:[] for s in {k.slice for k,_ in group}}
        for k,y in group:
            per_slice[k.slice].append(np.stack([score(methods[m],y)
                                                  for m in ("joint","independent","pooled")]))
        means=np.stack([np.mean(per_slice[s],axis=0) for s in sorted(per_slice)])
        avg=means.mean(axis=0)
        # Strict numerical gate; zero-loss control cannot be beaten.
        vs_win=all(avg[j,0]>0 and avg[0,0]<=.95*avg[j,0] for j in (1,2))
        majority=all(np.count_nonzero(means[:,0,0]<means[:,j,0])>len(means)/2 for j in (1,2))
        marginal_ok=all(np.all(avg[0,1:]<=avg[j,1:]+1e-12) for j in (1,2))
        result["types"][kind]={"status":"compared_pass" if vs_win and majority and marginal_ok else "compared_fail",
                               "pairs":len(group),"slices":len(means),
                               "scores":{m:avg[i].tolist() for i,m in enumerate(("joint","independent","pooled"))},
                               "strict_slice_wins":{m:int(np.count_nonzero(means[:,0,0]<means[:,i,0]))
                                                      for i,m in ((1,"independent"),(2,"pooled"))},
                               "marginal_noninferior":bool(marginal_ok)}
    return result


class Synthetic(unittest.TestCase):
    @staticmethod
    def keys():
        return tuple(Key(i*2+j+1,i+1,i+1,k) for i in range(25) for j,k in enumerate(TYPES))

    def test_slice_split_no_leakage(self):
        keys=self.keys()
        a=assign(keys)
        self.assertEqual(a,assign(reversed(keys)))
        for i,r in enumerate(ROLES):
            for s in ROLES[i+1:]:
                self.assertFalse({k.slice for k in a[r]} & {k.slice for k in a[s]})
                self.assertFalse({k.experiment for k in a[r]} & {k.experiment for k in a[s]})
        with self.assertRaises(ValueError):
            assign((*keys,keys[0]))

    def test_role_rejects_leakage_and_missing(self):
        split=assign(self.keys())
        train=[Scalar(k,(.001,-1e-12,.002,.005)) for k in split["train"]]
        role_rows(train,split,"train","static")
        with self.assertRaises(ValueError):
            role_rows(train[:-1],split,"train","static")
        with self.assertRaises(ValueError):
            role_rows((*train,Scalar(split["test"][0],(1.,2.,3.,4.))),split,"train","static")

    def test_scalar_semantics(self):
        k=self.keys()[0]
        self.assertEqual(transform(Scalar(k,(.001,1e-12,.002,.005)),"static")[1],"sign_or_nonpositive")
        self.assertEqual(transform(Scalar(k,(.001,-1e-12,.002,.005)),"static")[1],"complete")
        self.assertEqual(transform(Scalar(k,(.001,None,.002,.005)),"static")[1],"missing")
        x,status=transform(Scalar(k,(-.2,.1,-.05),True,20),"dynamics")
        self.assertEqual(status,"complete")
        np.testing.assert_array_equal(x,[-.2,.1,-.05])
        self.assertEqual(transform(Scalar(k,(-.2,.1,-.05),False,20),"dynamics")[1],
                         "dynamics_qc_or_event_coverage")

    def test_dependence_score_same_marginals(self):
        x=np.array([[-1.,-1.],[1.,1.]])
        w=np.array([.5,.5])
        joint=distribution(x,w)
        independent=distribution(x,w,True)
        for y in x:
            j,i=score(joint,y),score(independent,y)
            self.assertEqual(j[0],0.)
            self.assertGreater(i[0],j[0])
            np.testing.assert_array_equal(j[1:],i[1:])
            np.testing.assert_array_equal(j[1:],[.5,.5])

    def test_equal_slice_weights_and_zero_iqr(self):
        keys=[Key(1,1,1,"ex"),Key(2,1,1,"ex"),Key(3,2,2,"ex")]
        np.testing.assert_array_equal(slice_weights(keys),[.25,.25,.5])
        with self.assertRaises(ValueError):
            robust_scale(np.ones((3,2)),np.array([.25,.25,.5]))

    def test_training_scoring_synthetic(self):
        split=assign(self.keys())
        def data(role):
            return [Scalar(k,(.0001*k.slice,-1e-12*k.slice if k.kind=="ex" else 1e-12*k.slice,
                              .0002*k.slice,.0003*k.slice)) for k in split[role]]
        prior,counts=freeze_priors(data("train"),split,"static")
        self.assertIsNotNone(prior)
        result=assess(prior,data("validation"),split,"validation")
        self.assertTrue(all(x["pairs"]>=5 for x in result["types"].values()))
        self.assertNotIn("pair",str(prior["panel"]))
        with self.assertRaises(ValueError):
            assess(prior,data("test"),split,"validation")
        # All identical scalar profiles makes IQR zero and the forecaster abstain.
        identical=[Scalar(k,(.001,-1e-12 if k.kind=="ex" else 1e-12,.002,.005))
                   for k in split["train"]]
        self.assertIsNone(freeze_priors(identical,split,"static")[0])


if __name__=="__main__":
    unittest.main()
