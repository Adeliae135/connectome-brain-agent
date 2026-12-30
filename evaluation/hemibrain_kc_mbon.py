"""Observed Hemibrain v1.2 structural counts; synthetic Boolean transport only."""
import csv,hashlib,json,sys,time,socket
from pathlib import Path
N,E,W=21739,3550403,14329229
SIZE=45872577;SHA='07d8946eb0c4e3a5cb23d5769c9817847494f9fcadbc0ca239eed7bbd5555cf7'
SEED=b'hemibrain-v12-kc-mbon-structural-v1\0'
PINS={'traced-neurons.csv':(582598,'d07c1cac648c12d8135786996ac55de5a2b63d605cd6a24c5ce366224172c825'),'traced-total-connections.csv':(82191321,'1b954eb5b73e8ca8a650323e2a41a079b12d6fb2e92e3b5127f727785741742e')}
def need(ok,msg):
 if not ok:raise ValueError(msg)
def pos(s):
 need(s.isascii() and s.isdigit() and not s.startswith('0'),'noncanonical integer');return int(s)
def hashfile(p):
 need(p.is_file() and p.resolve(strict=True)==p,'regular path')
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p,header):
 with p.open('r',encoding='utf-8',errors='strict',newline='') as f:
  r=csv.reader(f,strict=True);need(next(r,None)==list(header),'header')
  for row in r:need(len(row)==len(header),'row width');yield row
def rank(ids,k):return sorted(ids,key=lambda x:(hashlib.sha256(SEED+str(x).encode('ascii')).digest(),x))[:k]
def structures(n,pairs):
 mat=[[False]*n for _ in range(n)]
 for a,b in pairs:mat[a][b]=True
 csr=[[] for _ in range(n)]
 for a,b in sorted(pairs):csr[a].append(b)
 return mat,csr
def dense(x,mat):return tuple(any(active and mat[src][dst] for src,active in enumerate(x)) for dst in range(len(x)))
def sparse(x,csr):
 y=[False]*len(x)
 for src,active in enumerate(x):
  if active:
   for dst in csr[src]:y[dst]=True
 return tuple(y)
def trace(x,step,rep,h=4):
 o=[tuple(x)]
 for _ in range(h):o.append(step(o[-1],rep))
 return o
def compare(n,pairs,kc):
 mat,csr=structures(n,pairs);starts=[tuple(i==j for i in range(n)) for j in range(n)]+[tuple(i in kc for i in range(n)),(False,)*n];count=0
 for x in starts:
  d=trace(x,dense,mat);s=trace(x,sparse,csr);need(d==s,'dense/sparse discrepancy');count+=len(s)*n;restored=trace(tuple(s[2]),sparse,csr,2);need(restored==d[2:],'restoration discrepancy');count+=len(restored)*n
 return count
def graph(neurons,edges,n,e,w,budget):
 types={}
 for b,ty,instance in rows(neurons,('bodyId','type','instance')):
  i=pos(b);need(i not in types,'duplicate neuron');types[i]=ty
 need(len(types)==n,'neuron total');kc={i for i,s in types.items() if s.startswith('KC')};mb={i for i,s in types.items() if s.startswith('MBON')};need(not(kc&mb),'class overlap')
 selected=sorted(rank(kc,64)+rank(mb,16));ix={v:i for i,v in enumerate(selected)};induced={};nr=weight=fp=rp=fw=rw=0
 for a,b,v in rows(edges,('bodyId_pre','bodyId_post','weight')):
  a,b,v=pos(a),pos(b),pos(v);need(a in types and b in types and a!=b,'invalid endpoint');nr+=1;weight+=v
  if a in kc and b in mb:fp+=1;fw+=v
  if a in mb and b in kc:rp+=1;rw+=v
  if a in ix and b in ix:
   key=ix[a],ix[b];need(key not in induced,'duplicate selected pair');induced[key]=v
  if nr%10000==0:budget()
 need((nr,weight)==(e,w),'graph totals');h=hashlib.sha256(b'hemibrain-v12-subgraph-v1\n')
 for x in selected:h.update(f'N,{x}\n'.encode('ascii'))
 for (a,b),v in sorted(induced.items()):h.update(f'E,{selected[a]},{selected[b]},{v}\n'.encode('ascii'))
 K={ix[i] for i in kc if i in ix};den=len(kc)*len(mb)
 return {'kc_count':len(kc),'mbon_count':len(mb),'possible_each_direction':den,'kc_to_mbon_pairs':fp,'mbon_to_kc_pairs':rp,'kc_to_mbon_contacts':fw,'mbon_to_kc_contacts':rw,'forward_pair_rate':fp/den if den else None,'reverse_pair_rate':rp/den if den else None,'selected_kc_count':len(K),'selected_mbon_count':len(selected)-len(K),'selected_nodes':len(selected),'selected_pairs':len(induced),'selected_kc_to_mbon_pairs':sum(a in K and b not in K for a,b in induced),'selected_mbon_to_kc_pairs':sum(a not in K and b in K for a,b in induced),'subgraph_sha256':h.hexdigest()},set(induced),K
def main(root,freeze):
 # The offline acquisition screen is POSIX-only; fabricated tests are portable.
 try:import resource
 except ImportError:raise RuntimeError('offline screen requires POSIX resource limits') from None
 f=json.loads(freeze.read_text());need(f['worker_sha256']==hashfile(Path(__file__).resolve()) and f['test_sha256']==hashfile(freeze.parent/'test_hemibrain_kc_mbon.py') and f['synthetic_sha256']==hashfile(freeze.parent/'synthetic.txt') and f['source_sha256']==SHA and f['source_bytes']==SIZE,'freeze')
 def deny(*a,**k):raise ValueError('network_denied')
 socket.socket.connect=deny;socket.socket.connect_ex=deny;socket.create_connection=deny;socket.getaddrinfo=deny;resource.setrlimit(resource.RLIMIT_CPU,(120,120));resource.setrlimit(resource.RLIMIT_CORE,(0,0));t0=time.monotonic()
 def budget():need(time.monotonic()-t0<120 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<131072,'resource cap')
 a=root/'exported-traced-adjacencies-v1.2.tar.gz';need(a.stat().st_size==SIZE and hashfile(a)==SHA,'source archive');q=root/'actual-structural-qc.json';need(hashfile(q)==f['prior_structural_receipt_sha256'],'prior structural receipt');old=json.loads(q.read_text());need(old['status']=='structural_qc_passed' and (old['neurons'],old['directed_pairs'],old['total_synapses'])==(N,E,W) and old['duplicate_nodes_edges_roi']==old['self_loops']==0 and old['biological_validation'] is False,'prior structural QC')
 ps=[root/'validated-csv'/x for x in PINS];need(all(p.stat().st_size==PINS[p.name][0] and hashfile(p)==PINS[p.name][1] for p in ps),'validated CSV pins')
 data,pairs,kc=graph(*ps,N,E,W,budget);n=data['selected_nodes']
 if data['selected_kc_to_mbon_pairs']:
  data.update(selected_transport_status='synthetic_boolean_transport_parity',topology_comparisons=compare(n,pairs,kc),reversed_control_comparisons=compare(n,{(b,a) for a,b in pairs},kc),edge_free_control_comparisons=compare(n,set(),kc))
 else:data.update(selected_transport_status='abstain_no_selected_forward_edges',topology_comparisons=None)
 need(hashfile(a)==SHA and all(hashfile(p)==PINS[p.name][1] for p in ps),'source after');budget();data.update(source_sha256=SHA,source_neurons=N,source_directed_pairs=E,source_synapses=W,biological_validation=False,model_promotion=False,wall_s=time.monotonic()-t0,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);print(json.dumps(data,sort_keys=True,allow_nan=False))
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
