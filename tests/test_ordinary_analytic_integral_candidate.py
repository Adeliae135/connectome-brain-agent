"""One frozen analytic identity test. Decimal oracle, no forward solve."""
from dataclasses import replace
from decimal import Decimal,localcontext
import unittest
from data.empirical.human_patchseq import ordinary_analytic_integral_candidate as c

P=c.Parameters(3.2,1.9,-52.,-65.,1.7,73.)
S=c.State(4.3,.27,-.003,.043)
REL=3e-12
def D(x):
    return x if type(x) is Decimal else Decimal.from_float(float(x))
def ds(s):
    return tuple(D(getattr(s,k)) for k in ("w","wa","wt","wb"))

def oracle(L,v0,v1,p,state):
    L,v0,v1=D(L),D(v0),D(v1)
    g,delta,vt,el,a,tau=(D(getattr(p,k)) for k in ("g","delta","vt","el","a","tau"))
    w0,wa0,wt0,wb0=state
    u=L/tau;e=(-u).exp();f0=1-e;f1=L-tau*f0
    slope=(v1-v0)/L;x0=v0-el
    et=e*u/tau;f1t=-f0+u*e
    filt=x0*f0+slope*f1
    w=w0*e+a*filt
    wa=wa0*e+filt
    wt=wt0*e+(w0-a*x0)*et+a*slope*f1t
    wb=wb0*e
    X=L*((v0+v1)/2-el)
    # Differential balance identities independently avoid the candidate A/B/C formula.
    W=a*X-tau*(w-w0)
    Wa=X-tau*(wa-wa0)
    Wt=-(w-w0)-tau*(wt-wt0)
    Wb=-tau*(wb-wb0)
    z0=(v0-vt)/delta;slope_z=slope/delta
    low=Decimal(-50);high=Decimal(20)
    knots=[Decimal(0),L]
    if slope_z:
        for bound in (low,high):
            t=(bound-z0)/slope_z
            if 0<t<L:knots.append(t)
    knots.sort()
    E=Decimal(0)
    for l,r in zip(knots,knots[1:]):
        zm=z0+slope_z*(l+r)/2
        if zm<=low:E+=(r-l)*low.exp()
        elif zm>=high:E+=(r-l)*high.exp()
        elif slope_z:
            E+=((z0+slope_z*r).exp()-(z0+slope_z*l).exp())/slope_z
        else:E+=(r-l)*z0.exp()
    return (E*g*delta,W,Wa,Wt,Wb),(w,wa,wt,wb)

class Tests(unittest.TestCase):
    def check_case(self,name,L,v0,v1,p,s,decimal_state=None):
        reference,state=oracle(L,v0,v1,p,ds(s) if decimal_state is None else decimal_state)
        r=c._integrate(L,v0,v1,p,s)
        got=(r.E,r.W,r.Wa,r.Wt,r.Wb,r.endpoint.w,r.endpoint.wa,r.endpoint.wt,r.endpoint.wb)
        expected=tuple(map(float,reference+state))
        for k,(x,y) in enumerate(zip(got,expected)):
            floor=2e-28 if k in (0,3,7) else 2e-13
            self.assertLessEqual(abs(x-y),floor+REL*abs(y),(name,k,x,y))
        print(name,"u",L/p.tau,"E",r.E,"W",r.W,"Wa/Wt/Wb",(r.Wa,r.Wt,r.Wb),
              "max abs error",max(abs(x-y) for x,y in zip(got,expected)))
        return r,state

    def test_frozen_ordinary_analytic_identities(self):
        with localcontext() as ctx:
            ctx.prec=120
            self.check_case("small-u",.027,-61.3,-55.4,P,S)
            pclip=replace(P,tau=26.3,g=.01,delta=1.,vt=-58.)
            r,_=self.check_case("both-clips",5.7,-145.,-22.,pclip,S)
            rev,_=self.check_case("both-clips-reversed",5.7,-22.,-145.,pclip,S)
            self.assertEqual(r.E,rev.E)
            self.check_case("large-u",1.3,-57.,-54.1,replace(P,tau=1e-6),S)
            self.check_case("tiny-u-tau-sensitivity",.35,-60.,-47.,replace(P,tau=1e12),replace(S,wt=0.))
            self.check_case("constant-clip-boundary",.8,-102.,-102.,
                            replace(P,tau=6.4,delta=1.),S)
            p=replace(P,tau=18.4)
            r,dec=self.check_case("before-reset",.9,-61.7,-20.,p,S)
            b=19.3
            s1=c._reset(r.endpoint,b)
            self.assertEqual(s1,witness:=c.State(r.endpoint.w+b,r.endpoint.wa,r.endpoint.wt,r.endpoint.wb+1.))
            d1=(dec[0]+D(b),dec[1],dec[2],dec[3]+1)
            self.check_case("after-reset",3.1,-63.2,-56.,p,witness,d1)
            with self.assertRaisesRegex(ValueError,"invalid_duration_tau"):
                c._basis(1.,0.)
            with self.assertRaisesRegex(ValueError,"unrepresentable_scale"):
                c._basis(1e-300,1e300)
            with self.assertRaisesRegex(ValueError,"invalid_duration_tau"):
                c._basis(float("nan"),1.)
            with self.assertRaisesRegex(ValueError,"not_admitted"):
                c.execute_actual()
            self.assertFalse(c.RELEASE_ENABLED)
