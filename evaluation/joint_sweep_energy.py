"""Coupled whole-sweep energy score; evaluation-only, no observation I/O."""
from __future__ import annotations
from bisect import bisect_right
from dataclasses import dataclass
from math import fsum, hypot, isfinite, sqrt

MAX_WINDOWS=8
MAX_EVENTS_PER_WINDOW=64
MAX_ATOMS=64
MAX_HORIZON_MS=60000.
MASS_TOL=1e-12

def _real(x,name):
    if type(x) not in (int,float): raise ValueError('invalid '+name)
    try: v=float(x)
    except (OverflowError,ValueError) as exc: raise ValueError('invalid '+name) from exc
    if not isfinite(v): raise ValueError('nonfinite '+name)
    return v

def _id(x,name):
    if type(x) is not str or not x or x!=x.strip() or len(x)>128:
        raise ValueError('invalid '+name)
    return x

@dataclass(frozen=True)
class WindowPlan:
    protocol: str
    edges_ms: tuple[float,...]
    max_events_per_window: int
    final_endpoint_inclusive: bool
    def __post_init__(self):
        _id(self.protocol,'protocol')
        if type(self.final_endpoint_inclusive) is not bool: raise ValueError('invalid final endpoint policy')
        if type(self.edges_ms) is not tuple or not 2<=len(self.edges_ms)<=MAX_WINDOWS+1:
            raise ValueError('invalid window inventory')
        e=tuple(_real(v,'window edge') for v in self.edges_ms)
        if e[0]!=0. or not 0.<e[-1]<=MAX_HORIZON_MS or any(a>=b for a,b in zip(e,e[1:])):
            raise ValueError('invalid window boundaries')
        k=self.max_events_per_window
        if type(k) is not int or not 1<=k<=MAX_EVENTS_PER_WINDOW:
            raise ValueError('invalid declared event cap')
        object.__setattr__(self,'edges_ms',e)

@dataclass(frozen=True)
class SweepIdentity:
    cell: str
    group: str
    sweep: int
    def __post_init__(self):
        _id(self.cell,'cell');_id(self.group,'command group')
        if type(self.sweep) is not int or self.sweep<0: raise ValueError('invalid sweep')

def event_vector(plan,events_ms):
    if type(plan) is not WindowPlan or type(events_ms) is not tuple:
        raise ValueError('expected frozen plan and complete event tuple')
    edges=plan.edges_ms;k=plan.max_events_per_window;w=len(edges)-1
    if len(events_ms)>k*w: raise ValueError('declared event capacity exceeded')
    bins=[[] for _ in range(w)];previous=-1.
    for value in events_ms:
        t=_real(value,'event time')
        if not previous<t<=edges[-1] or t<0. or (t==edges[-1] and not plan.final_endpoint_inclusive):
            raise ValueError('unordered, duplicate or out-of-horizon event')
        previous=t
        j=min(w-1,bisect_right(edges,t)-1)
        if len(bins[j])>=k: raise ValueError('declared window event capacity exceeded')
        bins[j].append((t-edges[j])/(edges[j+1]-edges[j]))
    scale=1./sqrt(w*(1+2*k))
    out=[]
    for times in bins:
        out.append(scale*len(times)/k)
        for i in range(k):
            if i<len(times):out.extend((scale,scale*times[i]))
            else:out.extend((0.,0.))
    return tuple(out)

@dataclass(frozen=True)
class Atom:
    atom_id: str
    mass: float
    events_ms: tuple[float,...]

@dataclass(frozen=True)
class Observation:
    plan: WindowPlan
    key: SweepIdentity
    observed_through_ms: float
    events_ms: tuple[float,...]

@dataclass(frozen=True)
class JointForecast:
    plan: WindowPlan
    key: SweepIdentity
    atoms: tuple[Atom,...]
    def __post_init__(self):
        if type(self.plan) is not WindowPlan or type(self.key) is not SweepIdentity:
            raise ValueError('invalid forecast identity or plan')
        if type(self.atoms) is not tuple or not 1<=len(self.atoms)<=MAX_ATOMS:
            raise ValueError('invalid atom inventory')
        ids=set();masses=[]
        for atom in self.atoms:
            if type(atom) is not Atom: raise ValueError('invalid whole-sweep atom')
            ident=_id(atom.atom_id,'atom id')
            if ident in ids: raise ValueError('duplicate atom identity')
            ids.add(ident)
            m=_real(atom.mass,'atom mass')
            if not 0.<m<=1.:raise ValueError('invalid atom mass')
            masses.append(m)
            event_vector(self.plan,atom.events_ms)
        if abs(fsum(masses)-1.)>MASS_TOL:raise ValueError('incomplete or invalid probability mass')
    def score(self,obs):
        if type(obs) is not Observation or type(obs.key) is not SweepIdentity or type(obs.plan) is not WindowPlan or obs.key!=self.key or obs.plan!=self.plan:
            raise ValueError('mismatched sweep or window/protocol plan')
        if _real(obs.observed_through_ms,'observation horizon')<self.plan.edges_ms[-1]:
            raise ValueError('incomplete observation; do not score as silence')
        y=event_vector(self.plan,obs.events_ms)
        x=tuple(event_vector(self.plan,a.events_ms) for a in self.atoms)
        supplied=fsum(float(a.mass) for a in self.atoms)
        w=tuple(float(a.mass)/supplied for a in self.atoms)
        def distance(a,b):return hypot(*(v-u for v,u in zip(a,b,strict=True)))
        data=fsum(wi*distance(xi,y) for wi,xi in zip(w,x,strict=True))
        dispersion=fsum(w[i]*w[j]*distance(x[i],x[j]) for i in range(len(x)) for j in range(i+1,len(x)))
        loss=fsum((data,-dispersion))
        if not isfinite(loss) or loss < -MASS_TOL*max(1.,data,dispersion):
            raise ArithmeticError('invalid computed energy score')
        return {'joint_energy_score':loss,'observation_distance':data,
                'half_pair_distance':dispersion,'supplied_mass':supplied,
                'atom_count':len(x),'observed_event_count':len(obs.events_ms)}
