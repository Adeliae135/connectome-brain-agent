"""Synthetic zero-shot recombination of learned local transition primitives.
No biological, planning, novel arbitrary-rule, or runtime-admission claim.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product,permutations
import hashlib,json,math,random,time
from core.memory.context_sequence_memory import ContextSequenceConfig,ContextSequenceMemory

SEEDS=(2026123001,2026123002,2026123003,2026123004)
REPEATS=8; ETA=.5; MIN_SUPPORT=2; CONFIDENCE=.6; MAX_EVAL=10000
ARMS=('local_delta','factor_gradient','factor_count','exact_context','uniform','persistence','shifted_label')
ABS=-1; VALUES=tuple(range(4)); ACTIONS=(0,1,2,3)
DERANGEMENTS=tuple(p for p in permutations(VALUES) if all(i!=p[i] for i in VALUES))
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def check_query(q):
    if type(q) is not tuple or len(q)!=2 or any(type(v) is not tuple or len(v)!=2 for v in q):raise ValueError('query shape')
    xs,aa=q
    for x,a in zip(xs,aa):
        if type(x) is not int or type(a) is not int or not ((x==ABS and a==ABS) or (x in VALUES and a in ACTIONS)):raise ValueError('query lane')
    if xs==(ABS,ABS):raise ValueError('empty query')
    return q
def outcomes(q):
    check_query(q);return tuple(product(*[(ABS,) if x==ABS else VALUES for x in q[0]]))
def target_ok(q,y):
    if type(y) is not tuple or any(type(v) is not int for v in y) or y not in outcomes(q):raise ValueError('target mask/value')
    return y
def query_bits(q):
    check_query(q);x,a=q;return tuple(sorted([4*i+v for i,v in enumerate(x) if v!=ABS]+[8+4*i+v for i,v in enumerate(a) if v!=ABS]))
def target_bits(y):return tuple(4*i+v for i,v in enumerate(y) if v!=ABS)
def decode(bits):
    if any(type(b) is not int or not 0<=b<8 for b in bits):raise ValueError('target bits')
    y=[ABS,ABS]
    for b in bits:
        i,v=divmod(b,4)
        if y[i]!=ABS:raise ValueError('multiple states per lane')
        y[i]=v
    return tuple(y)
@dataclass(frozen=True)
class Forecast:
    states:tuple
    p:tuple
    accepted:bool
    support:int
    def __post_init__(self):
        if len(self.states)!=len(self.p) or not self.states or len(set(self.states))!=len(self.states) or any(not math.isfinite(v) or v<0 for v in self.p) or abs(sum(self.p)-1)>1e-12 or type(self.accepted) is not bool or type(self.support) is not int or self.support<0:raise ValueError('invalid forecast')
    def top(self):return min(zip(self.states,self.p),key=lambda x:(-x[1],x[0]))[0]
    def section(self):return {'states':self.states,'p':self.p,'accepted':self.accepted,'support':self.support}

def uniform(q):
    y=outcomes(q);return Forecast(y,(1./len(y),)*len(y),False,0)
def softmax(z):
    m=max(z);e=tuple(math.exp(x-m) for x in z);s=sum(e);return tuple(x/s for x in e)

class FactorModel:
    """Only row for the observed lane/current-symbol/local-action may update."""
    def __init__(self,mode):
        if mode not in ('delta','gradient','count'):raise ValueError('mode')
        self.mode=mode;row=(.25,)*4 if mode=='delta' else (0.,)*4
        self.rows=(row,)*32;self.support=(0,)*32
    @staticmethod
    def idx(i,x,a):return 16*i+4*x+a
    def prob(self,k):
        r=self.rows[k]
        if self.mode=='gradient':return softmax(r)
        if self.mode=='count':
            s=sum(r);return tuple(x/s for x in r) if s else (.25,)*4
        return r
    def predict(self,q):
        y=outcomes(q);x,a=q;keys=[self.idx(i,x[i],a[i]) for i in range(2) if x[i]!=ABS];rp=[self.prob(k) for k in keys]
        probs=[]
        for s in y:probs.append(math.prod(p[v] for p,v in zip(rp,(v for v in s if v!=ABS))))
        n=min(self.support[k] for k in keys);p=tuple(probs)
        return Forecast(y,p,bool(n>=MIN_SUPPORT and max(p)>=CONFIDENCE),n)
    def observe(self,q,y):
        before=self.predict(q);target_ok(q,y);rows=list(self.rows);support=list(self.support);x,a=q
        for i in range(2):
            if x[i]==ABS:continue
            k=self.idx(i,x[i],a[i]);r=rows[k];p=self.prob(k);v=y[i]
            if self.mode in ('delta','gradient'):
                # delta: probability-space local error. gradient: CE-SGD in logits, same local inputs/exposure.
                rows[k]=tuple(r[j]+ETA*(float(j==v)-p[j]) for j in VALUES)
            else:rows[k]=tuple(r[j]+float(j==v) for j in VALUES)
            support[k]+=1
        self.rows=tuple(rows);self.support=tuple(support)
        return before
    def snapshot(self):return {'mode':self.mode,'rows':self.rows,'support':self.support}

class ExactContext:
    """Existing #501 exact-context learner, not new duplicated transition logic."""
    def __init__(self):
        self.m=ContextSequenceMemory(ContextSequenceConfig(features=16,context_length=1,max_active=4,max_transitions=64,min_support=MIN_SUPPORT,min_confidence=CONFIDENCE));self.state=self.m.initial_state()
    def _query(self,q):
        s=self.m.begin_episode(self.state);s,_=self.m.observe(query_bits(q),s,step_index=s.step+1,learn=False);return s
    def _forecast(self,q,s):
        pred=self.m.predict(s)
        if not pred.outcomes:return uniform(q)
        ys=outcomes(q);d={target_ok(q,decode(p)):v for p,v in pred.outcomes}
        return Forecast(ys,tuple(d.get(y,0.) for y in ys),pred.accepted,pred.support)
    def predict(self,q):return self._forecast(q,self._query(q))
    def observe(self,q,y):
        s=self._query(q);before=self._forecast(q,s);old=self.m.predict(s);target_ok(q,y);s,o=self.m.observe(target_bits(y),s,step_index=s.step+1,learn=True)
        if o.prediction!=old:raise RuntimeError('prediction not causal')
        self.state=s;return before
    def snapshot(self):return self.m.to_sections(self.state)

class Static:
    def __init__(self,persist=False):self.persist=persist
    def predict(self,q):
        if not self.persist:return uniform(q)
        ys=outcomes(q);return Forecast(ys,tuple(float(y==q[0]) for y in ys),True,0)
    def observe(self,q,y):target_ok(q,y);return self.predict(q)
    def snapshot(self):return {'persist':self.persist}

def models():return dict(zip(ARMS,(FactorModel('delta'),FactorModel('gradient'),FactorModel('count'),ExactContext(),Static(),Static(True),FactorModel('delta'))))

class World:
    """Evaluator-only transition oracle; models never receive this object/rule table."""
    def __init__(self,seed):
        r=random.Random(seed);self.rules=tuple((VALUES,*r.sample(DERANGEMENTS,3)) for _ in range(2))
    def target(self,q,coupled=False):
        xs,aa=check_query(q);y=[ABS if x==ABS else self.rules[i][aa[i]][x] for i,x in enumerate(xs)]
        if coupled and ABS not in xs and all(a in (1,2) for a in aa):y[1]=(y[1]+1+y[0]%3)%4
        return tuple(y)
def single(lane,x,a):
    s=[ABS,ABS];u=[ABS,ABS];s[lane]=x;u[lane]=a;return tuple(s),tuple(u)
def splits(seed):
    primitive=[single(i,x,a) for i in range(2) for x in VALUES for a in (0,1,2)]
    train=[]
    for i in range(2):
        z=[(f'train/{i}/{r}/{x}/{a}',single(i,x,a)) for r in range(REPEATS) for x in VALUES for a in (0,1,2)];random.Random(seed+101+i).shuffle(z);train.extend(z)
    joint=[(s,a) for s in product(VALUES,repeat=2) for a in product((0,1,2),repeat=2)]
    sets={'same_family_seen_queries':primitive,'joint_identity':[q for q in joint if q[1]==(0,0)],'joint_single_action':[q for q in joint if sum(bool(a) for a in q[1])==1],'joint_dual_action':[q for q in joint if all(q[1])],'ood_unknown_primitive':[(s,a) for s in product(VALUES,repeat=2) for a in ((3,0),(0,3))]}
    if [len(v) for v in sets.values()]!=[24,16,64,64,32] or len(train)!=192 or len(set(s for s,q in train))!=192:raise RuntimeError('split counts')
    trainkeys={q for _,q in train};novel=[q for n,v in sets.items() if n!='same_family_seen_queries' for q in v]
    if len(trainkeys)!=24 or len(set(novel))!=len(novel) or trainkeys.intersection(novel) or {query_bits(q) for q in trainkeys}.intersection(query_bits(q) for q in novel):raise RuntimeError('query leakage')
    return train,sets

def metric(q,y,f):
    if f.states!=outcomes(q):raise ValueError('forecast outcome space')
    target_ok(q,y);hit=f.top()==y;b=sum((p-float(s==y))**2 for s,p in zip(f.states,f.p));return hit,f.accepted,b

def summarize(z):
    n=len(z);h=sum(x[0] for x in z);a=sum(x[1] for x in z);ah=sum(x[0] and x[1] for x in z)
    return {'n':n,'forced_joint_accuracy':h/n,'coverage':a/n,'accepted_accuracy':ah/a if a else None,'accepted_correct_fraction':ah/n,'multiclass_brier':sum(x[2] for x in z)/n}

def freeze(ms):return {k:digest(m.snapshot()) for k,m in ms.items()}
class EvalBudget:
    def __init__(self):self.calls=0;self.start=time.monotonic()
    def forecast(self,m,q):
        if self.calls>=MAX_EVAL or time.monotonic()-self.start>25:raise RuntimeError('evaluation budget')
        self.calls+=1;return m.predict(q)

def forecasts(ms,q,budget):return {k:budget.forecast(m,q) for k,m in ms.items()}
def forecast_section(fs):return {k:f.section() for k,f in fs.items()}
def lane0_queries():return [single(0,x,a) for x in VALUES for a in (0,1,2)]
def lane0_snapshot(ms,budget):return digest([(q,forecast_section(forecasts(ms,q,budget))) for q in lane0_queries()])

def run_seed(seed,budget):
    w=World(seed);train,sets=splits(seed);ms=models();train_records=[];target_patterns=set();oldA=None
    for j,(sid,q) in enumerate(train):
        # All predictions exist before evaluator discloses the next observation.
        pre={k:m.predict(q) for k,m in ms.items()};y=w.target(q)
        if y!=w.target(q,coupled=True):raise RuntimeError('worlds differ in TRAIN')
        target_patterns.add(target_bits(y));train_records.append((sid,q,y))
        for name,m in ms.items():
            z=tuple(ABS if x==ABS else (x+1)%4 for x in y) if name=='shifted_label' else y
            if m.observe(q,z)!=pre[name]:raise RuntimeError('target influenced prior prediction')
        if j==95:oldA=lane0_snapshot(ms,budget)
    newA=lane0_snapshot(ms,budget)
    retained=(oldA==newA)
    if oldA is None or not retained:raise RuntimeError('unrelated lane changed frozen A predictions')
    frozen=freeze(ms);rows={};hashes={};primary_predictions=None;primary_labels=None
    for name,qs in sets.items():
        accum={k:[] for k in ms};pred_records=[];labels=[]
        for q in qs:
            fs=forecasts(ms,q,budget)  # no label argument
            y=w.target(q)             # revealed only after prediction
            if name!='same_family_seen_queries' and target_bits(y) in target_patterns:raise RuntimeError('novel full-target pattern leaked')
            for k,f in fs.items():accum[k].append(metric(q,y,f))
            pred_records.append((q,forecast_section(fs)));labels.append(y)
        rows[name]={k:summarize(z) for k,z in accum.items()};hashes[name]=digest(pred_records)
        if name=='joint_dual_action':primary_predictions=pred_records;primary_labels=labels
    # Counterfactual control: observationally identical TRAIN; same held query but incompatible target rule.
    # Prediction must be byte-identical before revealing the alternative label.
    coupled={k:[] for k in ms};repeated=[]
    for i,q in enumerate(sets['joint_dual_action']):
        fs=forecasts(ms,q,budget);repeated.append((q,forecast_section(fs)));y=w.target(q,coupled=True)
        if y==primary_labels[i] or target_bits(y) in target_patterns:raise RuntimeError('coupled control not distinct')
        for k,f in fs.items():coupled[k].append(metric(q,y,f))
    if digest(repeated)!=digest(primary_predictions) or digest(repeated)!=hashes['joint_dual_action']:raise RuntimeError('prediction depended on held label/world')
    rows['coupled_counterfactual']={k:summarize(z) for k,z in coupled.items()}
    if freeze(ms)!=frozen:raise RuntimeError('evaluation modified learned state')
    q=rows['joint_dual_action'];local=q['local_delta'];sane=rows['same_family_seen_queries']['local_delta'];base0=q['uniform']['multiclass_brier'];base1=q['exact_context']['multiclass_brier']
    checks={'same_family_sanity':sane['forced_joint_accuracy']>=.95,'primary_joint_accuracy':local['forced_joint_accuracy']>=.90,'primary_coverage':local['coverage']>=.90,'primary_accepted_accuracy':local['accepted_accuracy'] is not None and local['accepted_accuracy']>=.90,'Brier_vs_uniform':base0>0 and local['multiclass_brier']<=.8*base0,'Brier_vs_exact_context':base1>0 and local['multiclass_brier']<=.8*base1,'exact_context_abstains':q['exact_context']['coverage']==0.,'shifted_label_control':q['shifted_label']['forced_joint_accuracy']<=.25,'coupled_failure_expected':rows['coupled_counterfactual']['local_delta']['forced_joint_accuracy']<=.25,'unknown_primitive_abstention':rows['ood_unknown_primitive']['local_delta']['coverage']==0.,'unrelated_lane_retention_invariant':retained}
    return {'seed':seed,'status':'complete','passed':all(checks.values()),'checks':checks,'TRAIN_n':len(train_records),'TRAIN_sha256':digest(train_records),'TRAIN_query_count':len({q for _,q in train}),'TRAIN_target_pattern_count':len(target_patterns),'world_rule_sha256':digest(w.rules),'same_TRAIN_in_coupled_world':True,'split_sha256':{k:digest(v) for k,v in sets.items()},'frozen_state_sha256':frozen,'forecast_sha256':hashes,'counterfactual_forecast_identical':True,'metrics':rows,'state_sizes':{'factor_rows':32,'factor_scalars':128,'observed_factor_rows':24,'exact_context_transitions':len(ms['exact_context'].state.rows)}}

def selftest():
    q=single(0,1,1);a=FactorModel('delta');b=FactorModel('delta');before=a.predict(q);old=a.snapshot();x=a.observe(q,(2,ABS));y=b.observe(q,(3,ABS))
    assert x==y==before and a.snapshot()!=b.snapshot();k=a.idx(0,1,1)
    assert a.rows[k]==(.125,.125,.625,.125) and a.support[k]==1
    assert all(a.rows[j]==old['rows'][j] and a.support[j]==0 for j in range(32) if j!=k)
    a.observe(q,(2,ABS));assert a.predict(q).accepted
    full=((0,0),(1,1));assert abs(metric(full,(0,0),uniform(full))[2]-15/16)<1e-12
    assert not a.predict(((0,0),(3,0))).accepted
    for seed in SEEDS:
        w=World(seed);tr,sets=splits(seed);assert all(w.target(q)==w.target(q,True) for _,q in tr)
        assert all(w.target(q)!=w.target(q,True) for q in sets['joint_dual_action'])
    return True

def run():
    if not selftest():raise RuntimeError('fabricated control failed')
    budget=EvalBudget();res=[]
    for seed in SEEDS:
        try:res.append(run_seed(seed,budget))
        except (RuntimeError,ValueError,OverflowError) as e:res.append({'seed':seed,'status':'terminal_refusal','passed':False,'reason':str(e)})
    ok=all(x['passed'] for x in res) and len(res)==len(SEEDS)
    return {'kind':'factorized_predictive_recombination_v1','status':'synthetic_scope_supported' if ok else 'terminal_or_negative','overall':ok,'seeds':res,'evaluation_forecasts':budget.calls,'forecast_cap':MAX_EVAL,'wall_s':time.monotonic()-budget.start,'fixed_config':{'repeats':REPEATS,'eta':ETA,'min_support':MIN_SUPPORT,'confidence':CONFIDENCE,'train_max':len(SEEDS)*192},'claims':{'provided_factorization':True,'one_step_predictive_recombination_only':True,'learned_factor_discovery':False,'general_problem_solving':False,'planning':False,'robust_continual_learning':False,'biological_validation':False,'local_superiority_over_factor_gradient_or_count':False,'model_promotion':False}}

def main():
    result=run();print(json.dumps(result,sort_keys=True,allow_nan=False));return 0 if result['overall'] else 2
if __name__=='__main__':raise SystemExit(main())
