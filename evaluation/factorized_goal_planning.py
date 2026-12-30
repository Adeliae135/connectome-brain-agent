"""Bounded goal reachability using frozen synthetic primitive predictors.
No arbitrary-task, biological, closed-loop adaptation, or runtime promotion claim.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from collections import deque,Counter
from itertools import product
from pathlib import Path
from types import MappingProxyType
import argparse,hashlib,json,math,random,time
from evaluation import factorized_predictive_recombination as prior

TASK_SEEDS=(2026123101,2026123102,2026123103,2026123104);H=6
MAX_CREATE=6176;MAX_REUSE=1920;MAX_EXEC=8096;MAX_STEPS=48576
MAX_LOOKUPS=400000;MAX_ORACLE=48000;MAX_FORECAST=3360
KNOWN_BOTH=((0,1),(0,2),(1,0),(2,0));UNKNOWN_BOTH=((0,3),(3,0))
MODEL_ARMS=tuple(prior.ARMS)
ARMS=tuple(k+'_bfs' for k in MODEL_ARMS)+('local_greedy','blind_uniform_actions','fixed_cycle_actions','oracle_bfs')
class Refuse(RuntimeError):pass
def digest(x):return prior.digest(x)
def allowed(s,unknown=False):
    if s[0]==prior.ABS:return ((prior.ABS,3),) if unknown else ((prior.ABS,1),(prior.ABS,2))
    if s[1]==prior.ABS:return ((3,prior.ABS),) if unknown else ((1,prior.ABS),(2,prior.ABS))
    return UNKNOWN_BOTH if unknown else KNOWN_BOTH
ALL_STATES=tuple([(x,prior.ABS) for x in prior.VALUES]+[(prior.ABS,x) for x in prior.VALUES]+list(product(prior.VALUES,repeat=2)))

@dataclass(frozen=True)
class Problem:
    start:tuple;goal:tuple;actions:tuple
    def __post_init__(self):
        if self.start not in ALL_STATES or self.goal not in ALL_STATES or self.start==self.goal or tuple(v==prior.ABS for v in self.start)!=tuple(v==prior.ABS for v in self.goal):raise ValueError('invalid goal problem')
        if self.actions not in (allowed(self.start,False),allowed(self.start,True)):raise ValueError('invalid action alphabet')
@dataclass(frozen=True)
class Task:
    tid:str;base_id:str;family:str;variant:str;problem:Problem
@dataclass(frozen=True)
class Edge:
    next:tuple;accepted:bool;confidence:float;support:int
@dataclass(frozen=True)
class Plan:
    status:str;actions:tuple;predicted:tuple|None;expansions:int;lookups:int;rejected:int

class Budget:
    def __init__(self):self.created=self.reused=self.executions=self.steps=self.lookups=self.oracle_lookups=self.forecasts=0;self.start=time.monotonic()
    def tick(self,key,cap):
        if getattr(self,key)>=cap or time.monotonic()-self.start>25:raise Refuse('resource_cap:'+key)
        setattr(self,key,getattr(self,key)+1)
    def lookup(self,oracle=False):
        self.tick('lookups',MAX_LOOKUPS)
        if oracle:self.tick('oracle_lookups',MAX_ORACLE)
    def totals(self):return {k:getattr(self,k) for k in ('created','reused','executions','steps','lookups','oracle_lookups','forecasts')}

def taskset(taskseed):
    # No transition oracle, model output or task success used in task construction.
    tasks=[];primary=[]
    def add(family,s,g,act=None,variant='independent',base=None):
        b=base or f'{taskseed}/{family}/{s}/{g}';t=Task(f'{b}/{variant}',b,family,variant,Problem(s,g,act or allowed(s)));tasks.append(t);return t
    for s in ALL_STATES:
        if prior.ABS in s:
            goals=[g for g in ALL_STATES if g!=s and tuple(x==prior.ABS for x in g)==tuple(x==prior.ABS for x in s)]
            for g in goals:add('known_single_lane',s,g)
        else:
            one=[g for g in ALL_STATES if prior.ABS not in g and sum(x!=y for x,y in zip(s,g))==1]
            two=[g for g in ALL_STATES if prior.ABS not in g and all(x!=y for x,y in zip(s,g))]
            rank=lambda family,g:(digest([taskseed,family,s,g]),g)
            add('joint_one_change',s,min(one,key=lambda g:rank('one',g)))
            for g in sorted(two,key=lambda g:rank('two',g))[:3]:primary.append(add('joint_dual_change',s,g))
    for t in primary:
        p=t.problem;add('coupled_counterfactual',p.start,p.goal,p.actions,'coupled',t.base_id)
        add('unknown_primitive',p.start,p.goal,allowed(p.start,True),'unknown',t.base_id)
    expect={'known_single_lane':24,'joint_one_change':16,'joint_dual_change':48,'coupled_counterfactual':48,'unknown_primitive':48}
    if dict(Counter(t.family for t in tasks))!=expect or len({t.tid for t in tasks})!=184:raise Refuse('task_manifest')
    if any(not all(x!=y for x,y in zip(t.problem.start,t.problem.goal)) for t in primary):raise Refuse('primary_not_compositional')
    return tuple(tasks)

def transition(world,s,a,variant):
    # Evaluator/oracle only. Training single-active queries unaffected by the new coupling rule.
    y=list(world.target((s,a)))
    if variant=='coupled' and prior.ABS not in s and a[0] in (1,2) and a[1]==0:y[1]=(y[1]+1+y[0]%3)%4
    y=tuple(y);prior.target_ok((s,a),y);return y

def reconstruct(seed,receipt):
    # Exact prior TRAIN replay solely to reconstruct checkpoint; no previous held targets/scores.
    w=prior.World(seed);tr,_=prior.splits(seed);ms=prior.models();records=[];before_count=0
    for sid,q in tr:
        pre={k:m.predict(q) for k,m in ms.items()};y=w.target(q)
        if transition(w,q[0],q[1],'coupled')!=y:raise Refuse('coupled_TRAIN_difference')
        records.append((sid,q,y));before_count+=1
        for name,m in ms.items():
            z=tuple(prior.ABS if x==prior.ABS else (x+1)%4 for x in y) if name=='shifted_label' else y
            if m.observe(q,z)!=pre[name]:raise Refuse('noncausal_checkpoint_recreation')
    got=prior.freeze(ms)
    if before_count!=192 or digest(records)!=receipt['TRAIN_sha256'] or digest(w.rules)!=receipt['world_rule_sha256'] or got!=receipt['frozen_state_sha256']:raise Refuse('prior_checkpoint_mismatch')
    return w,ms,got,before_count

def graph_section(g):return [(s,a,asdict(e)) for (s,a),e in sorted(g.items())]
def learned_graphs(ms,budget):
    graphs={};hashes={}
    queries=[(s,a) for s in ALL_STATES for a in allowed(s)+allowed(s,True)]
    if len(queries)!=120 or len(set(queries))!=120:raise Refuse('graph_query_space')
    for name,m in ms.items():
        g={}
        for q in queries:
            budget.tick('forecasts',MAX_FORECAST);f=m.predict(q)
            if f.states!=prior.outcomes(q):raise Refuse('forecast_space')
            y=f.top();g[q]=Edge(y,f.accepted,max(f.p),f.support)
        hashes[name]=digest(graph_section(g));graphs[name]=MappingProxyType(g)
    return graphs,hashes

def bfs(p,edge,budget,oracle=False):
    queue=deque([(p.start,(),(p.start,))]);seen={p.start};exp=n=rej=0
    while queue:
        s,acts,path=queue.popleft()
        if len(acts)>=H:continue
        exp+=1
        if exp>16:raise Refuse('BFS_expansion_cap')
        for a in p.actions:
            budget.lookup(oracle);n+=1
            if n>64:raise Refuse('BFS_edge_cap')
            e=edge(s,a)
            if not e.accepted:rej+=1;continue
            t=e.next;prior.target_ok((s,a),t)
            if t==p.goal:return Plan('planned',acts+(a,),path+(t,),exp,n,rej)
            if t not in seen:seen.add(t);queue.append((t,acts+(a,),path+(t,)))
    return Plan('abstain_unknown_or_no_path' if rej else 'abstain_no_path',(),(p.start,),exp,n,rej)

def greedy(p,edge,budget):
    def dist(s):return sum(x!=y for x,y in zip(s,p.goal))
    s=p.start;path=(s,);acts=();exp=n=rej=0
    for _ in range(H):
        exp+=1;c=[]
        for a in p.actions:
            budget.lookup();n+=1;e=edge(s,a)
            if not e.accepted:rej+=1;continue
            prior.target_ok((s,a),e.next)
            if dist(e.next)<dist(s):c.append((dist(e.next),-e.confidence,a,e.next))
        if not c:return Plan('abstain_greedy_no_improvement',(),(p.start,),exp,n,rej)
        _,_,a,s=min(c);acts+=(a,);path+=(s,)
        if s==p.goal:return Plan('planned',acts,path,exp,n,rej)
    return Plan('abstain_greedy_budget',(),(p.start,),exp,n,rej)

def create_plan(arm,p,graphs,budget,blind_seed,oracle_edge=None):
    # No variant, target transition rule, oracle distance or execution outcome enters any non-oracle planner.
    budget.tick('created',MAX_CREATE)
    if arm=='oracle_bfs':
        if oracle_edge is None:raise Refuse('oracle_missing')
        return bfs(p,oracle_edge,budget,True)
    if oracle_edge is not None:raise Refuse('oracle_injected')
    if arm=='local_greedy':return greedy(p,lambda s,a:graphs['local_delta'][(s,a)],budget)
    if arm=='blind_uniform_actions':
        r=random.Random(blind_seed);return Plan('blind_sequence',tuple(r.choice(p.actions) for _ in range(H)),None,0,0,0)
    if arm=='fixed_cycle_actions':return Plan('blind_sequence',tuple(p.actions[i%len(p.actions)] for i in range(H)),None,0,0,0)
    if arm.endswith('_bfs') and arm[:-4] in MODEL_ARMS:return bfs(p,lambda s,a:graphs[arm[:-4]][(s,a)],budget)
    raise Refuse('unknown planner')

def execute(task,plan,world,budget,oracle_steps):
    budget.tick('executions',MAX_EXEC);p=task.problem;s=p.start;traj=[s];actions=[];mismatch=0
    if len(plan.actions)>H or (plan.predicted is not None and (len(plan.predicted)!=len(plan.actions)+1 or plan.predicted[0]!=s)):raise Refuse('plan_shape')
    for i,a in enumerate(plan.actions):
        if a not in p.actions:raise Refuse('out_of_alphabet')
        budget.tick('steps',MAX_STEPS);s=transition(world,s,a,task.variant);actions.append(a);traj.append(s)
        if plan.predicted is not None and s!=plan.predicted[i+1]:mismatch+=1
        if s==p.goal:break
    success=s==p.goal;covered=bool(plan.actions);steps=len(actions)
    if success and (oracle_steps is None or steps<oracle_steps):raise Refuse('oracle_bound_violation')
    if not success and plan.status=='planned' and mismatch==0:raise Refuse('faithful_plan_failed')
    if task.family=='joint_dual_change' and success and steps<2:raise Refuse('one_step_composition_violation')
    reason='success' if success else (plan.status if not covered else ('model_trajectory_mismatch' if mismatch else 'blind_budget_exhausted'))
    return {'tid':task.tid,'start':p.start,'goal':p.goal,'plan_status':plan.status,'plan_actions':plan.actions,'predicted_states':plan.predicted,'actual_actions':tuple(actions),'actual_states':tuple(traj),'success':success,'covered':covered,'executed_steps':steps,'planned_steps':len(plan.actions),'oracle_steps':oracle_steps,'regret':steps-oracle_steps if success else None,'model_path_mismatch_steps':mismatch if plan.predicted is not None and covered else None,'reason':reason}

def task_summary(records):
    n=len(records);succ=[x for x in records if x['success']];covered=[x for x in records if x['covered']];reach=[x for x in records if x['oracle_steps'] is not None];model=[x for x in records if x['model_path_mismatch_steps'] is not None];mismatch=[x for x in model if x['model_path_mismatch_steps']>0]
    def mean(rows,key):return sum(x[key] for x in rows)/len(rows) if rows else None
    return {'n':n,'success_n':len(succ),'success_rate':len(succ)/n,'coverage_n':len(covered),'coverage':len(covered)/n,'success_given_covered':len(succ)/len(covered) if covered else None,'oracle_reachable_n':len(reach),'success_given_oracle_reachable':len(succ)/len(reach) if reach else None,'mean_executed_steps_all':mean(records,'executed_steps'),'mean_success_steps':mean(succ,'executed_steps'),'mean_success_regret':mean(succ,'regret'),'min_success_steps':min((x['executed_steps'] for x in succ),default=None),'model_path_mismatch_tasks':len(mismatch),'model_path_mismatch_denominator':len(model),'model_path_mismatch_steps':sum(x['model_path_mismatch_steps'] for x in model),'new_plans':sum(not x['reused_plan'] for x in records),'reused_plans':sum(x['reused_plan'] for x in records),'actual_planner_lookups':sum(x['actual_planner_lookups'] for x in records),'actual_planner_expansions':sum(x['actual_planner_expansions'] for x in records),'rejection_reasons':dict(Counter(x['reason'] for x in records)),'trajectory_sha256':digest(records),'fixed_first_example':records[0]}

def seed_run(seed,taskseed,prior_seed,budget):
    before=budget.totals();tasks=taskset(taskseed);tasksha=digest([asdict(t) for t in tasks])
    world,ms,frozen,ntrain=reconstruct(seed,prior_seed)
    # Prior TRAIN targets contain a single factor, whereas the novel joint start/goal patterns each contain both.
    oldtrain,_=prior.splits(seed);oldpatterns={prior.target_bits(world.target(q)) for _,q in oldtrain}
    for t in tasks:
        if t.family!='known_single_lane' and (prior.target_bits(t.problem.start) in oldpatterns or prior.target_bits(t.problem.goal) in oldpatterns):raise Refuse('joint_goal_pattern_leakage')
    graphs,graphhash=learned_graphs(ms,budget);records={};cache={};coupled_hashes=[];plan_hashes=[]
    for t in tasks:
        oracle_edge=lambda s,a,v=t.variant:Edge(transition(world,s,a,v),True,1.,0)
        oracle=create_plan('oracle_bfs',t.problem,graphs,budget,0,oracle_edge);oracle_steps=len(oracle.actions) if oracle.status=='planned' else None
        bucket=records.setdefault(t.family,{k:[] for k in ARMS})
        for arm in ARMS:
            reused=False
            if arm=='oracle_bfs':plan=oracle
            elif t.family=='coupled_counterfactual':
                key=(t.base_id,arm)
                if key not in cache:raise Refuse('missing_primary_plan')
                original,plan=cache[key]
                if original!=t.problem:raise Refuse('coupled_problem_changed')
                budget.tick('reused',MAX_REUSE);reused=True;coupled_hashes.append((t.base_id,arm,digest(asdict(plan))))
            else:
                blind_seed=int(digest([taskseed,t.base_id,arm]),16)
                plan=create_plan(arm,t.problem,graphs,budget,blind_seed)
                if t.family=='joint_dual_change':cache[(t.base_id,arm)]=(t.problem,plan);plan_hashes.append((t.base_id,arm,digest(asdict(plan))))
            r=execute(t,plan,world,budget,oracle_steps);r.update(reused_plan=reused,actual_planner_lookups=0 if reused else plan.lookups,actual_planner_expansions=0 if reused else plan.expansions,plan_sha256=digest(asdict(plan)));bucket[arm].append(r)
            if arm=='oracle_bfs' and (r['success']!=(oracle_steps is not None) or (r['success'] and r['executed_steps']!=oracle_steps) or (r['model_path_mismatch_steps'] not in (0,None))):raise Refuse('oracle_execution_mismatch')
    if digest(sorted(plan_hashes))!=digest(sorted(coupled_hashes)) or len(cache)!=48*10:raise Refuse('coupled_plan_mismatch')
    if prior.freeze(ms)!=frozen or any(digest(graph_section(g))!=graphhash[k] for k,g in graphs.items()):raise Refuse('evaluation_mutation')
    stats={f:{a:task_summary(z) for a,z in r.items()} for f,r in records.items()};p=stats['joint_dual_change'];c=stats['coupled_counterfactual'];u=stats['unknown_primitive'];k=stats['known_single_lane'];local=p['local_delta_bfs'];oracle=p['oracle_bfs'];greedy=p['local_greedy'];exact=p['exact_context_bfs']
    expected={'known_single_lane':24,'joint_one_change':16,'joint_dual_change':48,'coupled_counterfactual':48,'unknown_primitive':48}
    if any(v['n']!=expected[f] for f,r in stats.items() for v in r.values()):raise Refuse('execution_denominator')
    checks={'oracle_reachable_support':oracle['success_rate']>=.90,'known_lane_sanity':k['local_delta_bfs']['success_rate']>=.90 and k['exact_context_bfs']['success_rate']>=.90,'primary_actual_success':local['success_rate']>=.90,'primary_reachable_success':local['success_given_oracle_reachable'] is not None and local['success_given_oracle_reachable']>=.95,'primary_coverage':local['coverage']>=.90,'primary_efficiency':local['mean_success_regret'] is not None and local['mean_success_regret']<=.5,'primary_actual_path_match':local['model_path_mismatch_tasks']==0,'primary_min_steps':local['min_success_steps'] is not None and local['min_success_steps']>=2,'planning_vs_greedy':local['success_rate']-greedy['success_rate']>=.15,'planning_vs_exact_context':local['success_rate']-exact['success_rate']>=.25,'planning_vs_fixed_models':all(local['success_rate']-p[a]['success_rate']>=.25 for a in ('uniform_bfs','persistence_bfs')),'planning_vs_blind_actions':all(local['success_rate']-p[a]['success_rate']>=.20 for a in ('blind_uniform_actions','fixed_cycle_actions')),'unknown_abstention':u['local_delta_bfs']['coverage']==0. and u['local_delta_bfs']['success_rate']==0.,'coupled_counterfactual_negative':c['local_delta_bfs']['model_path_mismatch_tasks']>0 and c['local_delta_bfs']['success_rate']<local['success_rate']}
    now=budget.totals();delta={x:now[x]-before[x] for x in now}
    if delta['created']!=1544 or delta['reused']!=480 or delta['executions']!=2024 or delta['forecasts']!=840:raise Refuse('budget_exact_denominator')
    # No gate compares local learning superiority against factor-count/CE-gradient; all operate on the same supplied factorization.
    return {'seed':seed,'task_seed':taskseed,'status':'complete','passed':all(checks.values()),'checks':checks,'TRAIN_reconstructed_transitions':ntrain,'prior_frozen_state_sha256':frozen,'task_manifest_sha256':tasksha,'learned_graph_sha256':graphhash,'primary_coupled_plan_sha256':digest(sorted(plan_hashes)),'coupled_plans_byte_identical':True,'denominators':expected,'budget':delta,'metrics':stats}

def check_pin(path,sha):
    if not isinstance(sha,str) or len(sha)!=64 or hashlib.sha256(Path(path).read_bytes()).hexdigest()!=sha:raise Refuse('file_pin_mismatch')
def selftest():
    # Fabricated planner mechanics: greedy can stall despite reachable via two steps.
    t=taskset(TASK_SEEDS[0]);assert len(t)==184 and len({x.tid for x in t})==184
    p=Problem((0,0),(1,1),KNOWN_BOTH);b=Budget()
    def edge(s,a):
        y=tuple((x+int(z!=0))%4 for x,z in zip(s,a));return Edge(y,True,1.,2)
    q=bfs(p,edge,b);assert q.status=='planned' and len(q.actions)==2 and q.predicted[-1]==p.goal
    n=bfs(p,lambda s,a:Edge(s,False,.25,0),b);assert not n.actions and n.status.startswith('abstain')
    p2=Problem((0,0),(2,0),KNOWN_BOTH)
    def detour(s,a):
        return Edge(((s[0]+1)%4,s[1]) if a==(1,0) else s,True,1.,2)
    q2=bfs(p2,detour,b);g2=greedy(p2,detour,b)
    assert q2.status=='planned' and len(q2.actions)==2 and g2.status=='abstain_greedy_no_improvement' and not g2.actions
    return True

def run(prior_receipt,receipt_sha,module_sha):
    check_pin(prior_receipt,receipt_sha);check_pin(prior.__file__,module_sha)
    r=json.loads(Path(prior_receipt).read_text());
    if r.get('kind')!='factorized_predictive_recombination_v1' or r.get('overall') is not True or len(r.get('seeds',[]))!=4 or r.get('claims',{}).get('model_promotion') is not False:raise Refuse('prior_receipt_not_qualified')
    pp={s['seed']:s for s in r['seeds']}
    if tuple(sorted(pp))!=tuple(sorted(prior.SEEDS)) or any(s.get('status')!='complete' or s.get('passed') is not True for s in pp.values()):raise Refuse('prior_seed_receipts')
    if not selftest():raise Refuse('mechanics_test')
    b=Budget();out=[]
    for seed,ts in zip(prior.SEEDS,TASK_SEEDS):
        try:out.append(seed_run(seed,ts,pp[seed],b))
        except (Refuse,RuntimeError,ValueError,OverflowError,KeyError) as e:out.append({'seed':seed,'status':'terminal_refusal','passed':False,'reason':str(e)})
    totals=b.totals();complete=totals['created']==MAX_CREATE and totals['reused']==MAX_REUSE and totals['executions']==MAX_EXEC and totals['forecasts']==MAX_FORECAST;ok=bool(complete and len(out)==4 and all(x['passed'] for x in out))
    return {'kind':'factorized_goal_planning_v1','status':'synthetic_scope_supported' if ok else 'terminal_or_negative','overall':ok,'prior_receipt_sha256':receipt_sha,'prior_module_sha256':module_sha,'seeds':out,'budget':totals,'caps':dict(created=MAX_CREATE,reused=MAX_REUSE,executions=MAX_EXEC,steps=MAX_STEPS,lookups=MAX_LOOKUPS,oracle_lookups=MAX_ORACLE,forecasts=MAX_FORECAST),'wall_s':time.monotonic()-b.start,'claims':{'provided_factorization':True,'bounded_synthetic_open_loop_goal_reachability_only':True,'closed_loop_adaptation':False,'arbitrary_novel_task_or_relation_learning':False,'robust_continual_learning':False,'biological_validation':False,'local_superiority_over_factor_gradient_or_count':False,'model_promotion':False}}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prior-receipt',type=Path,required=True);p.add_argument('--prior-receipt-sha',required=True);p.add_argument('--prior-module-sha',required=True);a=p.parse_args()
    try:r=run(a.prior_receipt,a.prior_receipt_sha,a.prior_module_sha)
    except (Refuse,RuntimeError,ValueError,OSError,KeyError) as e:r={'kind':'factorized_goal_planning_v1','overall':False,'status':'terminal_refusal','reason':str(e),'model_promotion':False}
    print(json.dumps(r,sort_keys=True,allow_nan=False));return 0 if r['overall'] else 2
if __name__=='__main__':raise SystemExit(main())
