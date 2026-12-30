"""Manufactured ordinary fixed-V integral identities. Candidate only.
No #611 quadrature/solver, no actual observation interface or acceptance.
"""
from dataclasses import dataclass
from math import exp,expm1,fsum,isfinite

SOURCE_GIT="2781f33ee257f481c2528375dadede8ea42df4a0"
RELEASE_ENABLED=False

def require(ok,reason):
    if not ok:raise ValueError(reason)

def finite(*xs):
    return all(type(x) in (int,float) and isfinite(x) for x in xs)

@dataclass(frozen=True)
class Basis:
    u:float
    e:float
    F:float
    A:float
    B:float
    C:float
    DA:float
    DC:float

def _basis(L,tau):
    require(finite(L,tau) and L>0. and tau>0.,"ordinary_invalid_duration_tau")
    u=L/tau
    require(isfinite(u) and u>0.,"ordinary_unrepresentable_scale")
    e=exp(-u);F=-expm1(-u);A=F/u
    if u<=.125:
        # Direct non-cancelling sums, fixed small-u terms (k=1..18).
        tb=u/2.;tc=u/6.;bs=[];cs=[];das=[];dcs=[]
        for k in range(1,19):
            bs.append(tb);cs.append(tc)
            das.append(k*tb);dcs.append(-k*tc)
            tb=-tb*u/(k+2);tc=-tc*u/(k+3)
        B=fsum(bs);C=fsum(cs);DA=fsum(das);DC=fsum(dcs)
    else:
        B=1.-A;C=.5-B/u;DA=A-e;DC=(DA-B)/u
    require(finite(e,F,A,B,C,DA,DC),"ordinary_nonfinite_basis")
    return Basis(u,e,F,A,B,C,DA,DC)

@dataclass(frozen=True)
class State:
    w:float
    wa:float
    wt:float
    wb:float

@dataclass(frozen=True)
class Parameters:
    g:float
    delta:float
    vt:float
    el:float
    a:float
    tau:float

@dataclass(frozen=True)
class Integral:
    E:float # pA ms
    W:float # pA ms
    Wa:float # pA ms per nS
    Wt:float # pA ms per ms
    Wb:float # pA ms per pA
    endpoint:State

def _clipped_E(L,v0,v1,g,delta,vt):
    z0=(v0-vt)/delta;z1=(v1-vt)/delta
    require(finite(z0,z1),"ordinary_nonfinite_exponent")
    if z0==z1:
        require(v0==v1,"ordinary_unresolved_exponent_endpoints")
        mean=exp(min(20.,max(-50.,z0)))
    else:
        lo,hi=min(z0,z1),max(z0,z1)
        span=hi-lo
        require(finite(span) and span>0.,"ordinary_unrepresentable_exponent_span")
        pieces=[]
        # The occupation of each z-interval is its width/span for either direction.
        if lo < -50.:
            p_hi=min(hi,-50.)
            pieces.append(((p_hi-lo)/span)*exp(-50.))
        l=max(lo,-50.);h=min(hi,20.)
        if h>l:
            width=h-l
            mean_interior=exp(h)*(-expm1(-width)/width)
            pieces.append((width/span)*mean_interior)
        if hi>20.:
            p_lo=max(lo,20.)
            pieces.append(((hi-p_lo)/span)*exp(20.))
        require(1<=len(pieces)<=3 and all(isfinite(x) and x>=0. for x in pieces),
                "ordinary_invalid_exponential_pieces")
        mean=fsum(pieces)
    out=L*g*delta*mean
    require(isfinite(out),"ordinary_nonfinite_exponential_integral")
    return out

def _integrate(L,v0,v1,p,s):
    require(type(p) is Parameters and type(s) is State and
            finite(L,v0,v1,*vars(p).values(),*vars(s).values()) and
            L>0. and p.g>0. and p.delta>0. and p.a>=0. and p.tau>0.,
            "ordinary_invalid_manufactured_interval")
    z=_basis(L,p.tau)
    x0=v0-p.el;dv=v1-v0
    DA_tau=z.DA/p.tau;DC_tau=z.DC/p.tau
    e_tau=z.u*z.e/p.tau
    filt=fsum((x0*z.F,dv*z.B))
    w=fsum((s.w*z.e,p.a*filt))
    wa=fsum((s.wa*z.e,filt))
    wt=fsum((s.wt*z.e,s.w*e_tau,-p.a*x0*e_tau,-p.a*dv*DA_tau))
    wb=s.wb*z.e
    W=L*fsum((s.w*z.A,p.a*x0*z.B,p.a*dv*z.C))
    Wa=L*fsum((s.wa*z.A,x0*z.B,dv*z.C))
    Wt=L*fsum((s.wt*z.A,s.w*DA_tau,-p.a*x0*DA_tau,p.a*dv*DC_tau))
    Wb=L*s.wb*z.A
    E=_clipped_E(L,v0,v1,p.g,p.delta,p.vt)
    require(finite(x0,dv,DA_tau,DC_tau,e_tau,filt,w,wa,wt,wb,W,Wa,Wt,Wb,E),
            "ordinary_nonfinite_interval_result")
    return Integral(E,W,Wa,Wt,Wb,State(w,wa,wt,wb))

def _reset(s,b):
    require(type(s) is State and finite(*vars(s).values(),b) and b>=0.,"ordinary_invalid_reset")
    t=State(s.w+b,s.wa,s.wt,s.wb+1.)
    require(finite(*vars(t).values()),"ordinary_nonfinite_reset")
    return t

def execute_actual(*args,**kwargs):
    raise ValueError("ordinary_analytic_projection_not_admitted")
