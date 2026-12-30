"""Prospective passive functional reference and independent physical labels.

Evaluation-only. No fitting, I/O, active spike scores, or legacy gate changes.
Trace values are mV and already aligned on the externally verified command axis.
Caller must verify evidence receipts and freeze identities before held I/O.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib,json,math,re,struct
MIN_REPEATS=3
MIN_TRAIN_GROUPS=4
MARGIN=1.10
SCOPE='repeat_calibrated_passive_v1'
class ProtocolError(ValueError):pass
def _need(ok,reason):
    if not ok:raise ProtocolError(reason)
def _sha(x):return type(x) is str and re.fullmatch(r'[0-9a-f]{64}',x) is not None
def _text(x):return type(x) is str and 0<len(x)<=256 and x==x.strip()
def _number(x):
    if type(x) not in (int,float):return False
    try:return math.isfinite(x)
    except (OverflowError,TypeError):return False
def _json_bytes(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')
def _digest(x):return hashlib.sha256(_json_bytes(x)).hexdigest()
@dataclass(frozen=True)
class Role:
    donor:str
    cell:str
    stratum:str
    command_sha256:str
    axis_sha256:str
    source_sha256:str
    sweep:int
    samples:int
    role:str
    @property
    def key(self):return self.source_sha256,self.sweep
    @property
    def group(self):return self.cell,self.stratum,self.command_sha256
    @property
    def scope(self):return self.cell,self.stratum
@dataclass(frozen=True)
class Trace:
    identity:Role
    values_mV:tuple[float,...]
@dataclass(frozen=True)
class FloorEvidence:
    cell:str
    stratum:str
    resolution_mV:float
    receipt_sha256:str
    verified:bool
    train_only:bool
    @property
    def scope(self):return self.cell,self.stratum
@dataclass(frozen=True)
class Reference:
    cell:str
    stratum:str
    train_groups:int
    train_repeats:int
    status:str
    reason:str|None
    repeat_rmse_mV:float|None
    scale_mV:float|None
    @property
    def scope(self):return self.cell,self.stratum
@dataclass(frozen=True)
class Calibration:
    roles:tuple[Role,...]
    training_sha256:str
    floors_sha256:str
    references:tuple[Reference,...]
    sha256:str
@dataclass(frozen=True)
class PredictionFreeze:
    calibration_sha256:str
    predictions:tuple[Trace,...]
    prediction_payload_sha256:str
    sha256:str
def _roles(roles):
    _need(type(roles) is tuple and roles,'immutable_nonempty_role_manifest')
    seen=set();cell_donor={};source_cell={};command_scope={}
    for r in roles:
        _need(type(r) is Role and all(_text(x) for x in (r.donor,r.cell,r.stratum)) and all(_sha(x) for x in (r.command_sha256,r.axis_sha256,r.source_sha256)) and type(r.sweep) is int and r.sweep>=0 and type(r.samples) is int and 0<r.samples<=2_000_000 and type(r.role) is str and r.role in ('TRAIN','HOLDOUT'),'invalid_role_identity')
        _need(r.key not in seen,'duplicate_source_sweep');seen.add(r.key)
        _need(cell_donor.setdefault(r.cell,r.donor)==r.donor,'cell_donor_conflict')
        _need(source_cell.setdefault(r.source_sha256,(r.donor,r.cell))==(r.donor,r.cell),'source_cell_conflict')
        sig=(r.role,r.stratum,r.axis_sha256,r.samples)
        _need(command_scope.setdefault((r.cell,r.command_sha256),sig)==sig,'command_group_split_or_axis_conflict')
    _need({r.role for r in roles}=={'TRAIN','HOLDOUT'},'missing_split_role')
    return tuple(sorted(roles,key=lambda x:x.key))
def _match(roles,traces,role):
    """Validate every exact identity before reading any numerical values."""
    _need(type(traces) is tuple,'immutable_trace_collection');expected={r.key:r for r in roles if r.role==role};seen={}
    for t in traces:
        _need(type(t) is Trace and type(t.identity) is Role,'trace_identity');r=t.identity
        _need(r.role==role and expected.get(r.key)==r and r.key not in seen,'trace_actual_role_or_identity_conflict');seen[r.key]=t
    _need(set(seen)==set(expected),'incomplete_exact_trace_role');out=tuple(seen[k] for k in sorted(seen))
    for t in out:
        v=t.values_mV;_need(type(v) is tuple and len(v)==t.identity.samples and all(_number(x) for x in v),'finite_aligned_immutable_voltage')
    return out
def _trace_digest(traces):
    h=hashlib.sha256()
    for t in traces:
        r=_json_bytes(asdict(t.identity));h.update(struct.pack('>Q',len(r)));h.update(r);h.update(struct.pack('>Q',len(t.values_mV)))
        for x in t.values_mV:h.update(struct.pack('>d',float(x)))
    return h.hexdigest()
def _group(traces):
    groups={}
    for t in traces:groups.setdefault(t.identity.group,[]).append(t)
    return groups
def _mean(seq):
    xs=tuple(seq);_need(bool(xs),'empty_mean')
    try:z=math.fsum(xs)/len(xs)
    except (OverflowError,ValueError):raise ProtocolError('nonfinite_mean') from None
    _need(math.isfinite(z),'nonfinite_mean');return z
def rmse(a,b):
    _need(type(a) is tuple and type(b) is tuple and len(a)==len(b)>0 and all(_number(x) for x in a) and all(_number(x) for x in b),'rmse_input')
    try:z=math.sqrt(math.fsum((float(x)-float(y))**2 for x,y in zip(a,b))/len(a))
    except (OverflowError,ValueError):raise ProtocolError('nonfinite_rmse') from None
    _need(math.isfinite(z),'nonfinite_rmse');return z
def leave_one_repeat_out_rmse(group):
    _need(type(group) is tuple and len(group)>=MIN_REPEATS,'insufficient_repeats')
    _need(all(type(t) is Trace and type(t.identity) is Role for t in group),'repeat_group_identity')
    r=group[0].identity;g=r.group;axis=r.axis_sha256;n=r.samples
    _need(all(t.identity.role=='TRAIN' and t.identity.group==g and t.identity.donor==r.donor and t.identity.axis_sha256==axis and t.identity.samples==n and type(t.values_mV) is tuple and len(t.values_mV)==n and all(_number(x) for x in t.values_mV) for t in group) and len({t.identity.key for t in group})==len(group),'repeat_group_identity')
    k=len(group)
    try:totals=tuple(math.fsum(col) for col in zip(*(t.values_mV for t in group)))
    except (OverflowError,ValueError):raise ProtocolError('nonfinite_repeat_sum') from None
    return _mean(rmse(t.values_mV,tuple((total-x)/(k-1) for total,x in zip(totals,t.values_mV))) for t in group)
def _cal_payload(roles,training,floors,refs):
    return {'scope':SCOPE,'min_repeats':MIN_REPEATS,'min_train_groups':MIN_TRAIN_GROUPS,'margin':MARGIN,'roles':[asdict(x) for x in roles],'training_sha256':training,'floors_sha256':floors,'references':[asdict(x) for x in refs]}
def calibrate(roles,train_traces,floors):
    roles=_roles(roles);train=_match(roles,train_traces,'TRAIN');_need(type(floors) is tuple,'immutable_floor_evidence')
    scopes=sorted({r.scope for r in roles});fm={}
    for f in floors:
        _need(type(f) is FloorEvidence and f.scope in scopes and f.scope not in fm and _sha(f.receipt_sha256) and _number(f.resolution_mV) and type(f.verified) is bool and type(f.train_only) is bool,'floor_evidence_identity');fm[f.scope]=f
    groups=_group(train);refs=[]
    for cell,stratum in scopes:
        ids=[(k,v) for k,v in groups.items() if k[:2]==(cell,stratum)];ng=len(ids);nr=sum(len(v) for _,v in ids);f=fm.get((cell,stratum));reason=None
        if ng<MIN_TRAIN_GROUPS:reason='insufficient_distinct_train_groups'
        elif any(len(v)<MIN_REPEATS for _,v in ids):reason='insufficient_train_repeats'
        elif f is None or not f.verified or not f.train_only or f.resolution_mV<=0:reason='missing_verified_positive_train_floor'
        if reason is not None:refs.append(Reference(cell,stratum,ng,nr,'insufficient_evidence',reason,None,None));continue
        ref=_mean(leave_one_repeat_out_rmse(tuple(v)) for _,v in ids);scale=max(ref,float(f.resolution_mV));_need(math.isfinite(scale) and scale>0,'invalid_repeat_scale');refs.append(Reference(cell,stratum,ng,nr,'calibrated',None,ref,scale))
    td=_trace_digest(train);fd=_digest([asdict(fm[k]) for k in sorted(fm)]);refs=tuple(refs);return Calibration(roles,td,fd,refs,_digest(_cal_payload(roles,td,fd,refs)))
def _verified_calibration(c,expected):
    _need(type(c) is Calibration and _sha(expected) and c.sha256==expected and _sha(c.training_sha256) and _sha(c.floors_sha256),'calibration_identity')
    _need(_roles(c.roles)==c.roles and type(c.references) is tuple and all(type(r) is Reference for r in c.references) and [r.scope for r in c.references]==sorted({r.scope for r in c.roles}),'calibration_structure')
    for r in c.references:
        if r.status=='calibrated':_need(r.reason is None and _number(r.repeat_rmse_mV) and r.repeat_rmse_mV>=0 and _number(r.scale_mV) and r.scale_mV>0 and r.scale_mV>=r.repeat_rmse_mV and r.train_groups>=MIN_TRAIN_GROUPS and r.train_repeats>=MIN_REPEATS*r.train_groups,'calibrated_reference_structure')
        else:_need(r.status=='insufficient_evidence' and _text(r.reason) and r.repeat_rmse_mV is None and r.scale_mV is None,'abstained_reference_structure')
    _need(_digest(_cal_payload(c.roles,c.training_sha256,c.floors_sha256,c.references))==expected,'calibration_digest_mismatch');return c
def _eligibility(c):
    refs={r.scope:r for r in c.references};groups={}
    for r in c.roles:
        if r.role=='HOLDOUT':groups.setdefault(r.group,[]).append(r)
    reasons={}
    for scope in sorted({k[:2] for k in groups}):
        ref=refs[scope]
        if ref.status!='calibrated':reasons[scope]=ref.reason
        elif any(len(v)<MIN_REPEATS for k,v in groups.items() if k[:2]==scope):reasons[scope]='insufficient_held_repeats_declared'
        else:reasons[scope]=None
    return tuple(r for r in c.roles if r.role=='HOLDOUT' and reasons[r.scope] is None),reasons
def eligible_held_roles(calibration,expected_calibration_sha256):
    """Metadata-only allowlist; external supervisor must enforce before opening."""
    return _eligibility(_verified_calibration(calibration,expected_calibration_sha256))[0]
def freeze_predictions(calibration,expected_calibration_sha256,predictions):
    c=_verified_calibration(calibration,expected_calibration_sha256);eligible,_=_eligibility(c);predictions=_match(eligible,predictions,'HOLDOUT');ps=_trace_digest(predictions)
    return PredictionFreeze(c.sha256,predictions,ps,_digest({'scope':SCOPE,'calibration_sha256':c.sha256,'prediction_payload_sha256':ps}))
def evaluate(calibration,expected_calibration_sha256,prediction_freeze,expected_prediction_sha256,held_observations):
    c=_verified_calibration(calibration,expected_calibration_sha256);z=prediction_freeze;eligible,reasons=_eligibility(c)
    _need(type(z) is PredictionFreeze and _sha(expected_prediction_sha256) and z.sha256==expected_prediction_sha256 and z.calibration_sha256==c.sha256,'prediction_freeze_identity')
    predicted=_match(eligible,z.predictions,'HOLDOUT');ps=_trace_digest(predicted)
    _need(ps==z.prediction_payload_sha256 and _digest({'scope':SCOPE,'calibration_sha256':c.sha256,'prediction_payload_sha256':ps})==expected_prediction_sha256,'prediction_digest_mismatch')
    held=_match(eligible,held_observations,'HOLDOUT');preds={t.identity.key:t for t in predicted};groups=_group(held);losses={k:_mean(rmse(t.values_mV,preds[t.identity.key].values_mV) for t in v) for k,v in groups.items()};refs={r.scope:r for r in c.references};scopes=[]
    for scope,reason in sorted(reasons.items()):
        cell,stratum=scope;ref=refs[scope]
        if reason is not None:scopes.append({'cell':cell,'stratum':stratum,'functional_status':'insufficient_evidence','reason':reason,'reference_rmse_mV':ref.repeat_rmse_mV,'scale_mV':ref.scale_mV,'held_rmse_mV':None,'normalized_loss':None,'held_groups':[]});continue
        by_group=[{'command_sha256':k[2],'repeats':len(groups[k]),'rmse_mV':v} for k,v in sorted(losses.items()) if k[:2]==scope];value=_mean(x['rmse_mV'] for x in by_group);ratio=value/ref.scale_mV;_need(math.isfinite(ratio),'nonfinite_functional_ratio')
        scopes.append({'cell':cell,'stratum':stratum,'functional_status':'pass' if ratio<=MARGIN else 'fail','reason':None,'reference_rmse_mV':ref.repeat_rmse_mV,'scale_mV':ref.scale_mV,'held_rmse_mV':value,'normalized_loss':ratio,'held_groups':by_group})
    cells=[]
    for cell in sorted({x['cell'] for x in scopes}):
        ss=[x for x in scopes if x['cell']==cell];ratio=_mean(x['normalized_loss'] for x in ss) if all(x['normalized_loss'] is not None for x in ss) else None;cells.append({'cell':cell,'strata':len(ss),'normalized_loss':ratio})
    overall=_mean(x['normalized_loss'] for x in cells) if cells and all(x['normalized_loss'] is not None for x in cells) else None
    return {'scope':SCOPE,'calibration_sha256':c.sha256,'prediction_sha256':z.sha256,'margin':MARGIN,'evaluated_held_sweeps':len(held),'functional_scopes':scopes,'equal_cell_summaries':cells,'equal_cell_normalized_loss':overall,'cohort_claim':'descriptive_only_no_population_admission','model_promoted':False}
@dataclass(frozen=True)
class PhysicalPolicy:
    capacitance_relative_halfwidth:float
    conductance_relative_halfwidth:float
    resting_absolute_halfwidth_mV:float
    confidence_level:float
@dataclass(frozen=True)
class ParameterInterval:
    name:str
    estimate:float
    low:float
    high:float
    independent_feature_agrees:bool|None
@dataclass(frozen=True)
class PhysicalEvidence:
    cell:str
    profile_receipt_sha256:str
    independent_feature_receipt_sha256:str
    verified_repeat_noise:bool
    validated_likelihood:bool
    train_only_profile:bool
    independent_features_verified:bool
    confidence_level:float
    intervals:tuple[ParameterInterval,...]
def physical_policy_sha256(policy):
    _need(type(policy) is PhysicalPolicy and all(_number(x) and x>0 for x in (policy.capacitance_relative_halfwidth,policy.conductance_relative_halfwidth,policy.resting_absolute_halfwidth_mV,policy.confidence_level)) and policy.confidence_level<1,'physical_policy');return _digest({'scope':SCOPE,'physical_policy':asdict(policy)})
def physical_eligibility(cell,policy,expected_policy_sha256,evidence):
    """Independent of functional loss. Supplied receipts require external verification."""
    _need(_text(cell) and _sha(expected_policy_sha256) and physical_policy_sha256(policy)==expected_policy_sha256,'physical_policy_pin')
    base={'cell':cell,'policy_sha256':expected_policy_sha256,'physical_identification_status':'insufficient_evidence','checks':[],'reason':None}
    if evidence is None:return {**base,'reason':'missing_independent_physical_evidence'}
    e=evidence;_need(type(e) is PhysicalEvidence and e.cell==cell and _sha(e.profile_receipt_sha256) and _sha(e.independent_feature_receipt_sha256) and e.profile_receipt_sha256!=e.independent_feature_receipt_sha256 and all(type(x) is bool for x in (e.verified_repeat_noise,e.validated_likelihood,e.train_only_profile,e.independent_features_verified)) and _number(e.confidence_level) and type(e.intervals) is tuple,'physical_evidence_identity')
    if not (e.verified_repeat_noise and e.validated_likelihood and e.train_only_profile and e.independent_features_verified) or e.confidence_level!=policy.confidence_level:return {**base,'reason':'unverified_repeat_likelihood_or_independent_features'}
    bounds={'C_pF':(10.,1000.),'gL_nS':(.1,100.),'EL_mV':(-120.,-30.)}
    _need(len(e.intervals)<=3 and all(type(x) is ParameterInterval and x.name in bounds for x in e.intervals) and len({x.name for x in e.intervals})==len(e.intervals),'physical_interval_identity')
    if len(e.intervals)!=3 or any(x.independent_feature_agrees is None for x in e.intervals):return {**base,'reason':'incomplete_parameter_or_feature_evidence'}
    checks=[]
    for x in sorted(e.intervals,key=lambda v:v.name):
        _need(all(_number(v) for v in (x.estimate,x.low,x.high)) and x.low<x.estimate<x.high and type(x.independent_feature_agrees) is bool,'invalid_parameter_interval')
        lo,hi=bounds[x.name];interior=bool(lo<x.low<=x.high<hi);halfwidth=max(x.estimate-x.low,x.high-x.estimate)
        if x.name=='EL_mV':width=halfwidth;limit=policy.resting_absolute_halfwidth_mV
        else:width=halfwidth/x.estimate if x.estimate>0 else math.inf;limit=policy.capacitance_relative_halfwidth if x.name=='C_pF' else policy.conductance_relative_halfwidth
        precision=bool(math.isfinite(width) and width<=limit);checks.append({'parameter':x.name,'interior_interval':interior,'halfwidth':width if math.isfinite(width) else None,'limit':limit,'precision_pass':precision,'independent_feature_agrees':x.independent_feature_agrees,'pass':interior and precision and x.independent_feature_agrees})
    passed=all(x['pass'] for x in checks);return {**base,'physical_identification_status':'pass' if passed else 'fail','checks':checks,'reason':None if passed else 'identification_or_feature_agreement_not_supported'}
def combine_labels(functional_status,physical_status,legacy_strict_diagnostic):
    """Preserve the supplied legacy diagnostic; no admission or recomputation."""
    allowed={'pass','fail','insufficient_evidence'}
    _need(all(type(x) is str and x in allowed for x in (functional_status,physical_status,legacy_strict_diagnostic)),'validation_label')
    if functional_status=='pass' and physical_status=='pass':scope='functional_and_physical_support_within_tested_scope'
    elif functional_status=='pass':scope='functional_surrogate_only_no_validated_physical_parameters'
    elif physical_status=='pass':scope='physical_support_without_functional_admission'
    else:scope='exploratory_only'
    return {'functional_status':functional_status,'physical_identification_status':physical_status,'legacy_strict_diagnostic':legacy_strict_diagnostic,'permitted_claim_scope':scope,'model_promoted':False,'population_generalization_established':False}
