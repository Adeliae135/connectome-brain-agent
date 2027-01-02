#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
constexpr int T=48,H=8,S=3,A=6;
enum {LEARN,FIXED,ZERO,SHUFFLED,RAW,CENTROID};
static_assert(sizeof(int)==4 && sizeof(uint32_t)==4,"32-bit integer required");
struct Stats { int n[2],ok[2],ties; };
struct Receipt {
  uint32_t magic;
  int seed,swaps,train_labels[2],shuffle_labels[2],bad;
  Stats s[A]; int pred[A][32],truth[32];
  int train[4],eval[4],updates[4],changes[4],frozen[4];
  int train_h[4],eval_h[4],train_o[4],eval_o[4],eligible[4];
  uint32_t in_train[4],in_eval[4];
  int initial[2][H],final[4][2][H];
};
struct Trace { int h[H],e[H],o[2]; };
__device__ uint32_t mix(uint32_t x){
  x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; return x^(x>>16);
}
__device__ int clip(int x){return x<0?0:(x>8?8:x);}
__device__ int guess(int a,int b){return a==b?-1:(a>b?0:1);}
__device__ bool swapped(uint32_t seed,int p){
  uint32_t v=mix(seed^0x71a4d395u^((p+1)*0x9e3779b9u)); int rank=0;
  for(int q=0;q<32;++q){uint32_t z=mix(seed^0x71a4d395u^((q+1)*0x9e3779b9u));
    rank+=(z<v || (z==v && q<p));}
  return rank<16;
}
// The generator returns the true label separately. The network receives x only.
__device__ int example(uint32_t seed,int split,int p,int m,int x[T][8],uint32_t &hash){
  uint32_t k=seed^(split?0x8ab3d711u:0x29c47f15u)^((p+1)*0x9e3779b9u);
  int y=int(mix(k^0x6ba1c72du)&1u)^m;
  int first=(split?6:4)+4*(p%4),gap=(split?5:4)+2*((p/4)%3);
  for(int t=0;t<T;++t)for(int c=0;c<8;++c){
    int cue=((t==first && c/4==y)||(t==first+gap && c/4==1-y));
    x[t][c]=int(mix(k^((t*8+c+1)*0x85ebca6bu))%3u)+100*cue;
    hash=(hash^uint32_t(x[t][c]))*16777619u;
  } return y;
}
// Eight direction-symmetric dual-input LIF feature neurons; slow synaptic
// trace from one channel, immediate drive from its opposite; 1-tick readout delay.
// All voltage/trace/previous-spike states reset for each episode.
__device__ Trace run(const int x[T][8],const int w[2][H]){
  Trace r{}; int z[H]={},v[H]={},prev[H]={},u[2]={};
  for(int t=0;t<T;++t){
    for(int q=0;q<2;++q){int I=0;for(int j=0;j<H;++j)I+=w[q][j]*prev[j];
      u[q]=u[q]/2+I;if(u[q]>=16){++r.o[q];u[q]=0;}}
    for(int j=0;j<H;++j){int a=j,b=(j+4)%8;
      z[j]=(15*z[j])/16+2*x[t][a];v[j]=v[j]/2+z[j]/2+2*x[t][b];
      int sp=v[j]>=300+2*(j%4);prev[j]=sp;if(sp){v[j]=0;++r.h[j];}
      r.e[j]=(r.e[j]>0?r.e[j]-1:0)+48*sp;if(r.e[j]>64)r.e[j]=64;
    }
  }return r;
}
__device__ int raw(const int x[T][8]){
  int a=-1,b=-1;
  for(int t=0;t<T;++t){int A0=0,B0=0;for(int j=0;j<4;++j){A0|=x[t][j]>50;B0|=x[t][j+4]>50;}
    if(A0){if(a!=-1)return -1;a=t;}if(B0){if(b!=-1)return -1;b=t;}}
  return a<0||b<0||a==b?-1:(a<b?0:1);
}
__device__ void score(Receipt &r,int a,int i,int y,int p){
  r.pred[a][i]=p;++r.s[a].n[y];r.s[a].ok[y]+=(p==y);r.s[a].ties+=(p<0);
}
__global__ void screen(Receipt *out){
  int id=threadIdx.x;if(id>=S)return;uint32_t seed=20270101u+id;
  Receipt r{};r.magic=0x534e4e31u;r.seed=int(seed);int x[T][8],sums[2][H]={};
  for(int p=0;p<32;++p)r.swaps+=swapped(seed,p);
  for(int q=0;q<2;++q)for(int j=0;j<H;++j)
    r.initial[q][j]=1+int(mix(seed^0x1a76c39du^((q*H+j+1)*0x9e3779b9u))%7u);
  for(int a=0;a<4;++a){
    int w[2][H],f[2][H];for(int q=0;q<2;++q)for(int j=0;j<H;++j)w[q][j]=r.initial[q][j];
    r.in_train[a]=r.in_eval[a]=2166136261u;
    for(int p=0;p<32;++p)for(int m=0;m<2;++m){
      int y=example(seed,0,p,m,x,r.in_train[a]);Trace tr=run(x,w);++r.train[a];
      r.train_o[a]+=tr.o[0]+tr.o[1];int n=0;for(int j=0;j<H;++j){r.train_h[a]+=tr.h[j];n+=(tr.e[j]>0);}
      r.eligible[a]+=(n>0);
      if(a==FIXED){++r.train_labels[y];for(int j=0;j<H;++j)sums[y][j]+=tr.h[j];}
      int target=y^(a==SHUFFLED && swapped(seed,p));if(a==SHUFFLED)++r.shuffle_labels[target];
      // Local presynaptic eligibility x output error x label gate; no backprop.
      // Teacher/label is used only here, only during TRAIN. Fixed/zero distinct paths.
      int changed=0;if(a!=FIXED && guess(tr.o[0],tr.o[1])!=target){
        for(int j=0;j<H;++j)if(tr.e[j]>0){int d=(a==ZERO?0:1+(tr.e[j]>=32));
          int v=clip(w[target][j]+d),u=clip(w[1-target][j]-d);
          changed|=(v!=w[target][j]||u!=w[1-target][j]);w[target][j]=v;w[1-target][j]=u;}}
      r.updates[a]+=changed;
    }
    for(int q=0;q<2;++q)for(int j=0;j<H;++j){f[q][j]=w[q][j];r.changes[a]+=(w[q][j]!=r.initial[q][j]);}
    for(int p=0;p<16;++p)for(int m=0;m<2;++m){
      int i=2*p+m,y=example(seed,1,p,m,x,r.in_eval[a]);Trace tr=run(x,w);++r.eval[a];
      if(a==LEARN)r.truth[i]=y;else r.bad+=(r.truth[i]!=y);
      r.eval_o[a]+=tr.o[0]+tr.o[1];for(int j=0;j<H;++j)r.eval_h[a]+=tr.h[j];
      score(r,a,i,y,guess(tr.o[0],tr.o[1]));
      if(a==FIXED){score(r,RAW,i,y,raw(x));int d[2]={};
        for(int q=0;q<2;++q)for(int j=0;j<H;++j){int z=32*tr.h[j]-sums[q][j];d[q]+=z*z;}
        score(r,CENTROID,i,y,guess(d[1],d[0]));}
    }
    r.frozen[a]=1;for(int q=0;q<2;++q)for(int j=0;j<H;++j){r.final[a][q][j]=w[q][j];r.frozen[a]&=(w[q][j]==f[q][j]);}
  }out[id]=r;
}
static void ck(cudaError_t e){if(e!=cudaSuccess){std::printf("CUDA_HOLD %s\n",cudaGetErrorString(e));std::exit(2);}}
static int correct(const Stats &s){return s.ok[0]+s.ok[1];}
int main(){
  int dev,dv,rv;cudaDeviceProp p;ck(cudaGetDevice(&dev));ck(cudaGetDeviceProperties(&p,dev));
  ck(cudaDriverGetVersion(&dv));ck(cudaRuntimeGetVersion(&rv));
  std::printf("GPU=%s CC=%d.%d VRAM=%llu driver=%d runtime=%d NVCC=%d.%d.%d receipt_bytes=%zu\n",p.name,p.major,p.minor,(unsigned long long)p.totalGlobalMem,dv,rv,__CUDACC_VER_MAJOR__,__CUDACC_VER_MINOR__,__CUDACC_VER_BUILD__,sizeof(Receipt)*S);
  if(p.major!=7||p.minor!=5||!std::strstr(p.name,"T4")||dv!=13000||rv!=12080){std::puts("HARDWARE_HOLD");return 2;}
  Receipt h[S]{},*d=nullptr;ck(cudaMalloc((void**)&d,sizeof(h)));screen<<<1,S>>>(d);ck(cudaGetLastError());ck(cudaDeviceSynchronize());ck(cudaMemcpy(h,d,sizeof(h),cudaMemcpyDeviceToHost));ck(cudaFree(d));
  const char *names[A]={"learned","fixed","zero","shuffled","raw","centroid"};
  bool tech=true,pass=true;int sumadv[3]={};const int ctrl[3]={FIXED,ZERO,SHUFFLED};
  for(int k=0;k<S;++k){const Receipt &r=h[k];
    tech &= r.magic==0x534e4e31u && r.seed==20270101+k && r.bad==0 && r.swaps==16 && r.train_labels[0]==32 && r.train_labels[1]==32 && r.shuffle_labels[0]==32 && r.shuffle_labels[1]==32;
    tech &= correct(r.s[RAW])==32 && r.s[RAW].ties==0 && r.in_train[0]!=r.in_eval[0];
    std::printf("seed=%d swaps=%d trainhash=%08x evalhash=%08x\n",r.seed,r.swaps,r.in_train[0],r.in_eval[0]);
    for(int a=0;a<A;++a){const Stats &s=r.s[a];tech &= s.n[0]==16 && s.n[1]==16;
      std::printf("%s %d/16,%d/16 ties=%d pred=",names[a],s.ok[0],s.ok[1],s.ties);
      for(int i=0;i<32;++i){int v=r.pred[a][i];tech &= v>=-1&&v<2;std::putchar(v<0?'x':char('0'+v));}
      if(a<4){tech &= r.train[a]==64 && r.eval[a]==32 && r.frozen[a]==1 && r.eligible[a]>0 && r.train_h[a]>0 && r.eval_h[a]>0 && r.in_train[a]==r.in_train[0] && r.in_eval[a]==r.in_eval[0];
        std::printf(" upd=%d changed=%d frozen=%d eligible=%d hidden=%d/%d out=%d/%d",r.updates[a],r.changes[a],r.frozen[a],r.eligible[a],r.train_h[a],r.eval_h[a],r.train_o[a],r.eval_o[a]);}
      std::putchar('\n');}
    for(int i=0;i<32;++i){tech &= r.pred[FIXED][i]==r.pred[ZERO][i];tech &= r.truth[i]==0||r.truth[i]==1;}
    for(int a=0;a<4;++a)for(int q=0;q<2;++q)for(int j=0;j<H;++j){int v=r.final[a][q][j];tech &= v>=0&&v<=8;if(a==FIXED||a==ZERO)tech &= v==r.initial[q][j];}
    tech &= r.updates[FIXED]==0 && r.updates[ZERO]==0 && r.changes[FIXED]==0 && r.changes[ZERO]==0;
    int lc=correct(r.s[LEARN]);pass &= lc>=24 && r.updates[LEARN]>0 && r.changes[LEARN]>0 && r.train_o[LEARN]>0 && r.eval_o[LEARN]>0;
    for(int j=0;j<3;++j){int adv=lc-correct(r.s[ctrl[j]]);pass &= adv>=2;sumadv[j]+=adv;}
    std::printf("truth=\n");for(int i=0;i<32;++i)std::putchar(char('0'+r.truth[i]));std::putchar('\n');
  }for(int j=0;j<3;++j)pass &= sumadv[j]>=10;
  std::printf("adv_over_96: fixed=%d zero=%d shuffled=%d\n",sumadv[0],sumadv[1],sumadv[2]);
  std::puts(!tech?"TECHNICAL_HOLD":(pass?"TOY_SCREEN_POSITIVE":"TOY_SCREEN_NEGATIVE"));return tech?0:3;
}
