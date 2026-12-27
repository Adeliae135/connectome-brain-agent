// Included after mechanical C++ translation of exact pinned Metal shader.
// Small source-level model of global dispatch barriers, not actual MPS.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
using std::vector;
constexpr int N=64,D=4,SB=SOURCE_BITS;
using Byte=unsigned char;
void require(bool b,const char* m){if(!b)throw std::runtime_error(m);}
template<class T> bool raw(const vector<T>&a,const vector<T>&b){
 return a.size()==b.size()&&(a.empty()||std::memcmp(a.data(),b.data(),a.size()*sizeof(T))==0);
}
struct Graph{
 vector<int> pre,target,delay,bptr,rows,packed,bases,ptr,degree,key,ids;
 vector<Byte> inh,present;vector<float> original,params,c;
};
struct State{vector<float> state,pe,pi,arrival,post,weights,elig;vector<Byte> history;};
struct Output{State s;vector<float> trace;vector<Byte> sp;bool ok;int launches,removed;};
bool state_equal(const State&a,const State&b){
 return raw(a.state,b.state)&&raw(a.pe,b.pe)&&raw(a.pi,b.pi)&&raw(a.arrival,b.arrival)
  &&raw(a.post,b.post)&&raw(a.weights,b.weights)&&raw(a.elig,b.elig)&&raw(a.history,b.history);
}
Graph graph(std::mt19937&r,int trial){
 Graph g;g.bptr={0};g.present.assign(8,0);g.degree.resize(N);g.ids.resize(N);
 for(int i=0;i<N;++i){
  int deg=(i%11==0)?0:(1+int(r()%19));g.degree[i]=deg;g.ids[i]=i%5;
  for(int j=0;j<deg;++j){
   int group=(trial%3==0)?(j%2?3:0):((trial%3==1)?(j%3==0?7:j%3==1?2:0):int(r()%8));
   int source=(j%5==0)?((i+3)%N):int(r()%N);
   g.pre.push_back(source);g.target.push_back(i);g.delay.push_back(1+group/2);
   g.inh.push_back(Byte(group%2));g.present[group]=1;
   // Exact +0,-0 and nonuniform positive weights.
   g.original.push_back(j%7==0?-0.0f:j%7==1?0.0f:float(1+r()%4)/16.0f);
  }
  g.bptr.push_back(int(g.pre.size()));
 }
 int E=int(g.pre.size());g.rows.resize(E);std::iota(g.rows.begin(),g.rows.end(),0);
 g.packed.resize(E);
 for(int j=0;j<E;++j){
  if(j%256==0)g.bases.push_back(g.target[j]);
  int off=g.target[j]-g.bases[j/256];
  g.packed[j]=g.pre[j]|((g.delay[j]-1)<<SB)|(int(g.inh[j])<<(SB+2))|(off<<(SB+3));
 }
 g.ptr={0};
 for(int blk=0;blk<N/32;++blk){
  int maxdeg=*std::max_element(g.degree.begin()+blk*32,g.degree.begin()+blk*32+32);
  int base=int(g.key.size());g.key.resize(base+32*maxdeg,0);
  for(int lane=0;lane<32;++lane){
   int i=blk*32+lane,rank=0;
   for(int group=0;group<8;++group)for(int j=g.bptr[i];j<g.bptr[i+1];++j){
    if((g.delay[j]-1)*2+int(g.inh[j])!=group)continue;
    g.key[base+32*rank+lane]=g.pre[j]|(group<<SB)|((j-g.bptr[i])<<(SB+3));++rank;
   }
   require(rank==g.degree[i],"layout");
  }
  g.ptr.push_back(int(g.key.size()));
 }
 // Parameters in exactly the original 10-field x 5 dictionary layout.
 for(int field=0;field<10;++field)for(int k=0;k<5;++k){
  const float f[]={150.0f+10*k,8.0f+float(k),-65.0f,2.0f,-50.0f,-30.0f,-60.0f,2.0f,100.0f,40.0f};
  g.params.push_back(f[field]);
 }
 float budget=(trial%2==0)?0.75f:2.0f;
 g.c={.9375f,.875f,0.0f,-80.0f,.1f,.9375f,.96875f,.9375f,.03125f,.015625f,
      .5f,0.0f,1.0f,budget,budget*(16.0f*std::numeric_limits<float>::epsilon())};
 return g;
}
State initial(const Graph&g,std::mt19937&r){
 State s;int E=int(g.pre.size());s.state.resize(4*N);
 for(int i=0;i<N;++i){s.state[i]=-66.0f+float(r()%6);s.state[N+i]=float(r()%5);
  s.state[2*N+i]=float(r()%4)/32.0f;s.state[3*N+i]=float(r()%4)/32.0f;}
 for(int k=0;k<D*N;++k){s.pe.push_back(k%3==0?-0.0f:float(r()%3)/32.0f);
  s.pi.push_back(k%5==0?-0.0f:float(r()%2)/32.0f);s.history.push_back(Byte(r()%5==0));}
 for(int j=0;j<E;++j){s.arrival.push_back(j%7==0?-0.0f:float(r()%5)/16.0f);
  s.elig.push_back(g.inh[j]?-0.0f:float(int(r()%7)-3)/32.0f);}
 for(int i=0;i<N;++i)s.post.push_back(i%7==0?-0.0f:float(r()%5)/32.0f);
 s.weights=g.original;return s;
}
vector<int> permutation(int n,std::mt19937&r){vector<int>x(n);std::iota(x.begin(),x.end(),0);std::shuffle(x.begin(),x.end(),r);return x;}

Output run(const Graph&g,State s,const vector<float>&drive,const vector<float>&reward,
           const vector<int>&modes,int start,bool deferred,unsigned seed){
 const int steps=int(modes.size()),E=int(g.pre.size());std::mt19937 r(seed);
 int shape[]={N,D,start%D,steps,2,E,int(g.key.size())};
 vector<float> trace(4*steps*N),factor(N);vector<Byte>sp(steps*N);
 vector<int>ok(N,1);std::atomic_int edge_ok(1);
 int launches=0,removed=0;
 for(int t=0;t<steps;++t){
  bool prior=deferred&&t>0&&modes[t-1]==1;
  bool immediate=!deferred||modes[t]!=1||t==steps-1;
  if(!immediate)++removed;
  for(int i:permutation(N,r)){
   if(prior)integrate_step_with_prior_emit(s.state.data(),drive.data(),g.params.data(),s.pe.data(),s.pi.data(),
     sp.data(),trace.data(),ok.data(),shape,g.c.data(),&t,s.history.data(),s.post.data(),factor.data(),g.ids.data(),
     s.weights.data(),g.ptr.data(),g.degree.data(),g.key.data(),g.bptr.data(),g.present.data(),modes.data(),unsigned(i));
   else integrate_step(s.state.data(),drive.data(),g.params.data(),s.pe.data(),s.pi.data(),
     sp.data(),trace.data(),ok.data(),shape,g.c.data(),&t,s.history.data(),s.post.data(),factor.data(),g.ids.data(),unsigned(i));
  }
  ++launches;
  if(immediate){
   for(int i:permutation(N,r))emit_project(sp.data(),s.weights.data(),g.ptr.data(),g.degree.data(),g.key.data(),
     g.bptr.data(),g.present.data(),s.pe.data(),s.pi.data(),ok.data(),shape,&t,unsigned(i));
   ++launches;
  }
  vector<float> old_weight;
  if(modes[t]==1)old_weight=s.weights;
  for(int j:permutation(E,r))update_edge(sp.data(),s.history.data(),s.arrival.data(),factor.data(),s.weights.data(),
   s.elig.data(),g.original.data(),g.packed.data(),g.bases.data(),reward.data(),&edge_ok,shape,g.c.data(),&t,modes.data(),unsigned(j));
  ++launches;
  if(modes[t]==1)require(raw(old_weight,s.weights),"mode1 mutated weights");
  if(modes[t]==2){
   for(int i:permutation(N,r))apply_budget(s.weights.data(),g.original.data(),g.inh.data(),g.target.data(),g.bptr.data(),
      g.rows.data(),reward.data(),ok.data(),shape,g.c.data(),&t,unsigned(i));
   ++launches;
  }
 }
 for(int i:permutation(N,r))finish_post_history(sp.data(),s.history.data(),s.post.data(),ok.data(),shape,g.c.data(),unsigned(i));
 ++launches;
 bool allok=edge_ok.load()==1&&std::all_of(ok.begin(),ok.end(),[](int v){return v==1;});
 allok=allok&&std::all_of(s.pe.begin(),s.pe.end(),[](float v){return std::isfinite(v)&&v>=0;});
 allok=allok&&std::all_of(s.pi.begin(),s.pi.end(),[](float v){return std::isfinite(v)&&v>=0;});
 return {s,trace,sp,allok,launches,removed};
}
void wrong_prior_guard(const Graph&g,const State&s0,int time,int mode){
 State s=s0;int steps=2,E=int(g.pre.size()),shape[]={N,D,0,steps,2,E,int(g.key.size())};
 vector<float>drive(steps*N),trace(4*steps*N),factor(N);vector<Byte>sp(steps*N);
 vector<int>ok(N,1),modes={mode,1};
 integrate_step_with_prior_emit(s.state.data(),drive.data(),g.params.data(),s.pe.data(),s.pi.data(),
     sp.data(),trace.data(),ok.data(),shape,g.c.data(),&time,s.history.data(),s.post.data(),factor.data(),g.ids.data(),
     s.weights.data(),g.ptr.data(),g.degree.data(),g.key.data(),g.bptr.data(),g.present.data(),modes.data(),0u);
 require(ok[0]==0&&state_equal(s,s0),"unsafe fused time/prior mode admitted");
}
int main(){
 try{
  std::mt19937 r(20261227+SB);int checks=0,chunks=0,steps_checked=0,removed=0,spikes=0,changed=0,trace_nonzero_e=0,trace_nonzero_i=0,
   history_changes=0,elig_changes=0,signed_zero_preserved=0,transition12=0,transition21=0,failures=0;
  for(int trial=0;trial<80;++trial){
   Graph g=graph(r,trial);State a=initial(g,r),b=a,first=a;
   int T=trial<8?12:1+int(r()%24),start=int(r()%39);
   vector<int>m(T);vector<float>reward(T,0.0f),drive(T*N,50.0f);
   for(int t=0;t<T;++t){
    switch(trial%8){
     case 0:m[t]=1;break;case 1:m[t]=2;break;case 2:m[t]=t%2?2:1;break;
     case 3:m[t]=t%2?1:2;break;case 4:m[t]=(t%4<2)?1:2;break;
     case 5:m[t]=(t%4<2)?2:1;break;case 6:m[t]=0;break;default:m[t]=int(1+r()%2);break;
    }
    if(m[t]==2)reward[t]=t%2?1.0f:-1.0f;
    for(int i=0;i<N;++i)if((i+t)%9==0||r()%7==0)drive[t*N+i]=100000.0f;
   }
   for(int at=0;at<T;){
    int L=trial<8?std::min(T-at,trial%4+1):std::min(T-at,1+int(r()%8));
    vector<int>mode(m.begin()+at,m.begin()+at+L);vector<float>d(drive.begin()+at*N,drive.begin()+(at+L)*N),
     q(reward.begin()+at,reward.begin()+at+L);
    int expected=0;for(int j=0;j<L-1;++j){if(mode[j]==1)++expected;
     if(mode[j]==1&&mode[j+1]==2)++transition12;if(mode[j]==2&&mode[j+1]==1)++transition21;}
    Output x=run(g,a,d,q,mode,start+at,false,r()),y=run(g,b,d,q,mode,start+at,true,r());
    require(x.ok&&y.ok,"valid host trajectory rejected");
    require(raw(x.trace,y.trace)&&raw(x.sp,y.sp)&&state_equal(x.s,y.s),"host bitwise trajectory/checkpoint mismatch");
    require(y.removed==expected&&x.launches-y.launches==expected,"launch schedule differs");
    for(Byte v:x.sp)spikes+=v;
    for(int j=0;j<L*N;++j){trace_nonzero_e+=x.trace[2*L*N+j]!=0.0f;trace_nonzero_i+=x.trace[3*L*N+j]!=0.0f;}
    for(float v:x.s.pe)if(v==0.0f&&std::signbit(v))++signed_zero_preserved;
    for(float v:x.s.pi)if(v==0.0f&&std::signbit(v))++signed_zero_preserved;
    // Copy all fields as an independent restored chunk boundary, including
    // signed bits and late pending rings; next chunk starts from this copy.
    a=x.s;b=y.s;++chunks;steps_checked+=L;removed+=expected;at+=L;
   }
   changed+=!raw(first.weights,a.weights);elig_changes+=!raw(first.elig,a.elig);
   history_changes+=!raw(first.history,a.history);++checks;
   if(trial==0){
    wrong_prior_guard(g,first,0,1);wrong_prior_guard(g,first,1,2);wrong_prior_guard(g,first,1,0);wrong_prior_guard(g,first,2,1);failures+=4;
    vector<int>mode={1,1};vector<float>d(2*N,50.0f),q(2,0.0f);
    for(int kind=0;kind<4;++kind){
     Graph bad=g;State ss=first;
     if(kind==0)bad.ptr[1]=int(bad.key.size())+32;
     if(kind==1){int i=1,addr=bad.ptr[0]+i;bad.key[addr]=-1;}
     if(kind==2)bad.ids[0]=9;
     if(kind==3)ss.arrival[0]=std::numeric_limits<float>::infinity();
     Output x=run(bad,ss,d,q,mode,0,false,r()),y=run(bad,ss,d,q,mode,0,true,r());
     require(!x.ok&&!y.ok,"malformed layout or nonfinite trace was not rejected");++failures;
    }
   }
  }
  require(checks==80&&chunks>80&&steps_checked>0&&removed>0&&spikes>0&&trace_nonzero_e>0&&trace_nonzero_i>0
          &&changed>0&&elig_changes>0&&history_changes>0&&signed_zero_preserved>0&&transition12>0&&transition21>0&&failures==8,
          "nonvacuity or fault test missing");
  std::cout<<"{\"shader_source_bits\":"<<SB<<",\"graph_trials\":"<<checks<<",\"chunks\":"<<chunks
   <<",\"steps\":"<<steps_checked<<",\"logical_removed_launches\":"<<removed<<",\"spikes\":"<<spikes
   <<",\"analog_positions\":"<<4LL*steps_checked*N<<",\"spike_positions\":"<<1LL*steps_checked*N
   <<",\"e_current_nonzero_positions\":"<<trace_nonzero_e<<",\"i_current_nonzero_positions\":"<<trace_nonzero_i
   <<",\"changed_weight_trials\":"<<changed<<",\"changed_eligibility_trials\":"<<elig_changes
   <<",\"changed_history_trials\":"<<history_changes<<",\"negative_zero_pending_positions\":"<<signed_zero_preserved
   <<",\"fused_1_to_2_transitions\":"<<transition12<<",\"immediate_2_to_1_transitions\":"<<transition21
   <<",\"unsafe_refusals\":"<<failures<<",\"exact_all_chunk_outputs_and_restored_state\":true}\n";
 }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}
}
