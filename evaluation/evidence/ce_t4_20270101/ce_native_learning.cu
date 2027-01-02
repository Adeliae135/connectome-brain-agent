// Distinct, source-only CUDA learning-kernel component diagnostic. No PyTorch.
// Exact #622 head 452a11e348def1bd8548a73828d6eb889a975243 device excerpts:
// native_cuda_learning_chunk.py SHA256 bf885e16a29d522f063117f1083de36665579089e83f529135a7c189b2bcc0da
// Struct excerpt SHA256 69f38653345ac9963060e02b73426ce7a3aaebca48f37a74b3b689160a431410
// Device excerpt SHA256 9d39869a1f4707575da02cbbbd0d872ce3f4428a1997b037fc530727ff540151
// NOT full #622 parity, checkpoint, reference, benchmark, or qualification.
#include <cuda_runtime.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>

struct NeuralShape {int64_t n,d,t,sub,start,e;};
struct NeuralConstants {float de,di,er,ir,dt;};
struct LearningConstants {float da,dp,de,ap,am,lr,lo,hi,budget,tolerance;};
__device__ float clip_local(float x,float lo,float hi){
    return x<lo?lo:(x>hi?hi:x);
}
__global__ void update_edge(const bool* sp,const bool* history,float* arrival,const float* post,
    float* weights,float* eligibility,const float* original,const int64_t* source,const int64_t* target,
    const int64_t* delay,const bool* inhibitory,const float* reward,bool* valid,
    NeuralShape s,LearningConstants c,int t,int mode){
    int64_t j=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(j>=s.e)return;
    int64_t i=source[j],k=target[j],d=delay[j];
    if(i<0||i>=s.n||k<0||k>=s.n||d<1||d>s.d){valid[j]=false;return;}
    int64_t slot=(s.start+t+s.d-d)%s.d;
    float event=float(history[slot*s.n+i]);
    float a=arrival[j]*c.da,p=post[k]*c.dp;
    float delta=((c.ap*a)*float(sp[t*s.n+k]))-((c.am*p)*event);
    float ar=a+event;
    arrival[j]=ar;
    bool ok=isfinite(delta)&&isfinite(ar)&&ar>=0;
    bool inh=inhibitory[j];
    if(mode==0){
        float w=inh?weights[j]:clip_local(weights[j]+delta,c.lo,c.hi);
        weights[j]=w;
        ok=ok&&isfinite(w)&&(inh?w==original[j]:(w>=c.lo&&w<=c.hi));
    }else{
        float el=inh?0.0f:(eligibility[j]*c.de)+delta;
        eligibility[j]=el;
        ok=ok&&isfinite(el)&&(!inh||el==0.0f);
        if(mode==2){
            float change=(c.lr*reward[t])*el;
            float w=inh?weights[j]:clip_local(weights[j]+change,c.lo,c.hi);
            weights[j]=w;
            ok=ok&&isfinite(change)&&isfinite(w)&&(inh?w==original[j]:(w>=c.lo&&w<=c.hi));
        }
        // Mode 1 inherits the prior checked unchanged weight/budget state.
    }
    valid[j]=valid[j]&&ok;
}
__global__ void advance_post_history(const bool* sp,bool* history,float* post,bool* ok,
    NeuralShape s,LearningConstants c,int t){
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=s.n)return;
    bool emitted=sp[t*s.n+i];
    float p=(post[i]*c.dp)+float(emitted);
    post[i]=p;
    history[((s.start+t)%s.d)*s.n+i]=emitted;
    ok[i]=ok[i]&&isfinite(p)&&p>=0;
}
__global__ void apply_budget(float* weights,const float* original,const bool* inhibitory,
    const int64_t* target,const int* ptr,const int* rows,const float* reward,bool* valid,
    NeuralShape s,LearningConstants c,int t){
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=s.n)return;
    int begin=ptr[i],end=ptr[i+1];
    if(begin<0||end<begin||end>s.e){valid[i]=false;return;}
    float total=0.0f;
    for(int j=begin;j<end;++j){
        int row=rows[j];
        if(row<0||row>=s.e||target[row]!=i){valid[i]=false;return;}
        total=total+(inhibitory[row]?0.0f:weights[row]);
    }
    bool ok=isfinite(total);
    float factor=(total>c.budget&&reward[t]!=0.0f)?c.budget/(total>0?total:1.0f):1.0f;
    float result=0.0f;
    for(int j=begin;j<end;++j){
        int row=rows[j];bool inh=inhibitory[row];
        float w=inh?weights[row]:weights[row]*factor;
        weights[row]=w;
        ok=ok&&isfinite(w)&&(inh?w==original[row]:(w>=c.lo&&w<=c.hi));
        result=result+(inh?0.0f:w);
    }
    valid[i]=valid[i]&&ok&&isfinite(result)&&(result-c.budget<=c.tolerance);
}

static void ck(cudaError_t e) {
    if(e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template<class T, size_t K> using A=std::array<T,K>;
template<class T,size_t K>
struct Device {
    T *p=nullptr;
    Device(){ ck(cudaMalloc(reinterpret_cast<void**>(&p),sizeof(T)*K)); }
    Device(const Device&)=delete; Device& operator=(const Device&)=delete;
    ~Device(){ if(p) (void)cudaFree(p); }
    void put(const A<T,K>& x){ ck(cudaMemcpy(p,x.data(),sizeof(T)*K,cudaMemcpyHostToDevice)); }
    A<T,K> get() const { A<T,K> x{};ck(cudaMemcpy(x.data(),p,sizeof(T)*K,cudaMemcpyDeviceToHost));return x; }
};
template<class T,size_t K>
static void same(const A<T,K>& want,const A<T,K>& got,const char* tag) {
    // Finite dyadic fixture values; require actual exact payload equality.
    if(std::memcmp(want.data(),got.data(),sizeof(T)*K)!=0) throw std::runtime_error(tag);
}
constexpr int N=4,D=2,E=5,T=3;
const A<int64_t,E> SRC={0,1,2,3,0}, DST={1,1,1,2,3}, DEL={1,2,1,2,1};
const A<bool,E> INH={false,false,true,false,false};
const A<bool,T*N> SP={true,true,false,false, false,true,true,false, true,false,false,true};
const A<float,T> REWARD={0.0f,0.5f,-0.5f};
const LearningConstants LC={0.5f,0.5f,0.5f,0.5f,0.25f,0.5f,0.0f,4.0f,1.0f,0.0f};
const NeuralShape SH={N,D,T,1,0,E};
struct S {
    A<float,E> a={0.25f,0.5f,0.75f,1.0f,0.125f};
    A<float,E> w={0.5f,0.75f,0.5f,0.25f,0.75f};
    A<float,E> el={0.25f,-0.125f,0.0f,0.5f,-0.25f};
    A<float,N> post={0.5f,0.25f,0.75f,1.0f};
    A<bool,D*N> history={false,true,false,true,true,false,true,false};
    A<bool,E> ve={true,false,true,true,true};
    A<bool,N> vn={true,true,false,true};
};
// Independent scalar rule with pre-update post/history snapshot. This
// intentionally checks only the selected CUDA device component.
static void oracle_step(S& s,const A<int64_t,E>& src,int t,int mode){
    const auto old=s;
    for(int j=0;j<E;++j){
        int64_t i=src[j],d=DEL[j],k=DST[j];
        if(i<0||i>=N||k<0||k>=N||d<1||d>D){s.ve[j]=false;continue;}
        const int slot=(t+D-d)%D;
        const float event=old.history[slot*N+i]?1.0f:0.0f;
        const float decay_arr=old.a[j]/2.0f, decay_post=old.post[k]/2.0f;
        const float pot=SP[t*N+k]?decay_arr/2.0f:0.0f;
        const float depress=event!=0.0f?decay_post/4.0f:0.0f;
        const float delta=pot-depress;
        s.a[j]=decay_arr+event;
        if(mode==0){
            if(!INH[j])s.w[j]=std::min(4.0f,std::max(0.0f,old.w[j]+delta));
        } else {
            s.el[j]=INH[j]?0.0f:old.el[j]/2.0f+delta;
            if(mode==2&&!INH[j])
                s.w[j]=std::min(4.0f,std::max(0.0f,old.w[j]+(REWARD[t]/2.0f)*s.el[j]));
        }
        // All valid finite constructed values are in-range except the
        // explicit invalid source and inherited false validity flag.
        s.ve[j]=old.ve[j];
    }
    for(int i=0;i<N;++i){
        const bool emitted=SP[t*N+i];
        s.post[i]=old.post[i]/2.0f+(emitted?1.0f:0.0f);
        s.history[(t%D)*N+i]=emitted;
        s.vn[i]=old.vn[i];
    }
}
static int rule_case(bool pair,bool invalid){
    S h; auto src=SRC;
    if(invalid)src[4]=N; // Range rejection, no OOB read.
    const A<float,E> initial_weights=h.w;
    Device<bool,T*N> sp;Device<bool,D*N> hist;
    Device<float,E> arr,w,elig,orig;Device<float,N> post;
    Device<int64_t,E> ds,dt,dd;Device<bool,E> inh,ve;Device<bool,N> vn;
    Device<float,T> rw;
    sp.put(SP);hist.put(h.history);arr.put(h.a);w.put(h.w);elig.put(h.el);orig.put(initial_weights);
    post.put(h.post);ds.put(src);dt.put(DST);dd.put(DEL);inh.put(INH);
    ve.put(h.ve);vn.put(h.vn);rw.put(REWARD);
    int tested=0;
    for(int t=0;t<(pair?1:T);++t){
        const int mode=pair?0:(t==0?1:2);
        update_edge<<<1,32>>>(sp.p,hist.p,arr.p,post.p,w.p,elig.p,orig.p,
                              ds.p,dt.p,dd.p,inh.p,rw.p,ve.p,SH,LC,t,mode);
        ck(cudaGetLastError());
        advance_post_history<<<1,32>>>(sp.p,hist.p,post.p,vn.p,SH,LC,t);
        ck(cudaGetLastError());ck(cudaDeviceSynchronize());
        oracle_step(h,src,t,mode);
        same(h.a,arr.get(),"arrival");same(h.w,w.get(),"weights");
        same(h.el,elig.get(),"eligibility");same(h.post,post.get(),"post");
        same(h.history,hist.get(),"history");same(h.ve,ve.get(),"edge validity");
        same(h.vn,vn.get(),"neuron validity");
        ++tested;
    }
    return tested;
}
static void budget_case(bool invalid){
    const A<float,E> initial={0.75f,1.25f,0.5f,0.25f,0.125f};
    const A<int,N+1> ptr={0,0,3,4,5};
    A<int,E> rows={0,1,2,3,4};if(invalid) rows[0]=-1;
    const A<bool,N> flags={true,true,false,true};
    const A<float,E> expected=invalid?initial:A<float,E>{0.375f,0.625f,0.5f,0.25f,0.125f};
    const A<bool,N> expected_valid={true,!invalid,false,true};
    Device<float,E> w,orig;Device<bool,E> inh;
    Device<int64_t,E> target;Device<int,N+1> p;Device<int,E> r;
    Device<float,T> reward;Device<bool,N> valid;
    w.put(initial);orig.put(initial);inh.put(INH);target.put(DST);
    p.put(ptr);r.put(rows);reward.put(REWARD);valid.put(flags);
    apply_budget<<<1,32>>>(w.p,orig.p,inh.p,target.p,p.p,r.p,reward.p,valid.p,SH,LC,1);
    ck(cudaGetLastError());ck(cudaDeviceSynchronize());
    same(expected,w.get(),"target budget");same(expected_valid,valid.get(),"budget validity");
}
int main(){
    try{
        int n=0;ck(cudaGetDeviceCount(&n));if(n<1)throw std::runtime_error("no CUDA device");
        cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,0));
        if(p.major!=7||p.minor!=5||std::strstr(p.name,"T4")==nullptr)
            throw std::runtime_error("expected actual T4 cc7.5");
        ck(cudaSetDevice(0));int version=0;ck(cudaRuntimeGetVersion(&version));
        const int checked=rule_case(true,false)+rule_case(false,false)+rule_case(false,true);
        budget_case(false);budget_case(true);
        std::cout<<"PASS_COMPONENT_ONLY device="<<p.name<<" runtime="<<version
                 <<" rule_steps="<<checked<<" budget_cases=2"
                 <<" exact_finite_fixture=1 full_PR622_qualification=0\n";
        return 0;
    } catch(const std::exception& e){ std::cerr<<"HOLD_COMPONENT "<<e.what()<<"\n";return 1; }
}
