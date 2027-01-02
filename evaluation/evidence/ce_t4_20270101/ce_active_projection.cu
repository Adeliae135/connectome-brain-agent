// PUBLIC CUDA active-emission projection component only, one launch pair.
// Exact public source evaluation/native_cuda_dynamic_projection.py
// Git blob df753f9e6bfd3d5e6603d36e1eea8bcd553c1bb0
// SHA256 49903c704995ec62938eea90a199048979d3357e94f6613efd591b31909c5bac
// Learning-chunk public blob230c1a831b5d4b47cf229a6de1998c5031e1eba5 adds
// cumulative validity and exact inactive load skip. Active name differs only
// for coexistence. No Torch integration/AdEx/checkpoint/timing/PR qualification.
// Compile C++17 -O3 --fmad=false --prec-div=true --ftz=false
// host -ffp-contract=off -fno-fast-math, no fast math. Fabricated data only.
#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <initializer_list>

struct EmitShape {int64_t b,n,e,d,slots,step;};
__global__ void emit_project(const bool* sp,const float* weights,const int* ptr,
    const int* degree,const int* key,const int* rows,const bool* present,
    float* pe,float* pi,bool* ok,EmitShape s){
    int64_t id=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(id>=s.b*s.n)return;
    int64_t b=id/s.n,i=id%s.n,block=i/32,lane=i%32;
    int64_t base=ptr[block],bound=ptr[block+1],end=degree[i],rank=0;
    if(base<0||bound<base||bound>s.slots||end<0||
        (end>0&&base+(end-1)*32+lane>=bound)){ok[id]=false;return;}
    bool valid=true;
    // Apply +0 to every present group even when this target has no local edge.
    // Distinct delay/polarity groups write distinct ring targets.
    for(int g=0;g<2*s.d;++g){
        float sum=0.0f;
        while(rank<end){
            int64_t address=base+rank*32+lane;
            int packed=key[address],group=packed>>20;
            if(packed<0||group<g||group>=2*s.d){ok[id]=false;return;}
            if(group>g)break;
            if(!present[g]){ok[id]=false;return;}
            int source=packed&1048575,row=rows[address];
            if(source<0||source>=s.n||row<0||row>=s.e){ok[id]=false;return;}
            float w=weights[b*s.e+row];
            sum=sum+float(sp[b*s.n+source])*w;
            ++rank;
        }
        if(present[g]){
            int64_t delay=1+g/2,slot=(s.step+delay)%s.d;
            float* ring=g%2?pi:pe;
            int64_t pos=(slot*s.b+b)*s.n+i;
            float next=ring[pos]+sum;
            valid=valid&&isfinite(sum)&&sum>=0&&isfinite(next)&&next>=0;
            ring[pos]=next;
        }
    }
    ok[id]=ok[id]&&valid&&rank==end;
}
__global__ void emit_project_active(const bool* sp,const float* weights,const int* ptr,
    const int* degree,const int* key,const int* rows,const bool* present,
    float* pe,float* pi,bool* ok,EmitShape s){
    int64_t id=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(id>=s.b*s.n)return;
    int64_t b=id/s.n,i=id%s.n,block=i/32,lane=i%32;
    int64_t base=ptr[block],bound=ptr[block+1],end=degree[i],rank=0;
    if(base<0||bound<base||bound>s.slots||end<0||
        (end>0&&base+(end-1)*32+lane>=bound)){ok[id]=false;return;}
    bool valid=true;
    // Apply +0 to every present group even when this target has no local edge.
    // Distinct delay/polarity groups write distinct ring targets.
    for(int g=0;g<2*s.d;++g){
        float sum=0.0f;
        while(rank<end){
            int64_t address=base+rank*32+lane;
            int packed=key[address],group=packed>>20;
            if(packed<0||group<g||group>=2*s.d){ok[id]=false;return;}
            if(group>g)break;
            if(!present[g]){ok[id]=false;return;}
            int source=packed&1048575,row=rows[address];
            if(source<0||source>=s.n||row<0||row>=s.e){ok[id]=false;return;}
            if(sp[b*s.n+source])sum=sum+weights[b*s.e+row];
            ++rank;
        }
        if(present[g]){
            int64_t delay=1+g/2,slot=(s.step+delay)%s.d;
            float* ring=g%2?pi:pe;
            int64_t pos=(slot*s.b+b)*s.n+i;
            float next=ring[pos]+sum;
            valid=valid&&isfinite(sum)&&sum>=0&&isfinite(next)&&next>=0;
            ring[pos]=next;
        }
    }
    ok[id]=ok[id]&&valid&&rank==end;
}

namespace {
constexpr int N=35,D=4,E=10,SLOTS=224,STEP=3;
template<class X,size_t K> using A=std::array<X,K>;
void ck(cudaError_t e){if(e!=cudaSuccess){std::printf("HOLD CUDA_ERROR %d\n",int(e));std::exit(2);}}
void need(bool b,const char* tag){if(!b){std::printf("HOLD %s\n",tag);std::exit(1);}}
template<class X,size_t K> struct Dev{
    X* p=nullptr;
    Dev(){ck(cudaMalloc(reinterpret_cast<void**>(&p),K*sizeof(X)));}
    ~Dev(){(void)cudaFree(p);}
    Dev(const Dev&)=delete; Dev& operator=(const Dev&)=delete;
    void put(const A<X,K>& a){ck(cudaMemcpy(p,a.data(),K*sizeof(X),cudaMemcpyHostToDevice));}
    A<X,K> get() const {A<X,K> a{};ck(cudaMemcpy(a.data(),p,K*sizeof(X),cudaMemcpyDeviceToHost));return a;}
};
template<class X,size_t K> void same(const A<X,K>& a,const A<X,K>& b,const char* tag){
    need(std::memcmp(a.data(),b.data(),K*sizeof(X))==0,tag);
}
constexpr A<int,E> SRC={0,1,2,3,4,5,6,7,8,9};
constexpr A<int,E> DST={0,0,0,0,32,32,32,34,33,33};
constexpr A<int,E> GROUP={0,0,0,1,2,4,7,0,5,5};
const A<float,E> W={0.25f,0x1p-26f,0x1p-26f,0.5f,0.125f,0.25f,0.375f,0.75f,-0.0f,0.25f};
struct Layout{
    A<int,3> ptr={0,128,224};
    A<int,N> degree{};
    A<int,SLOTS> key{},rows{};
    A<bool,2*D> present{};
};
Layout layout(){
    Layout q;q.rows.fill(-1);
    for(int j=0;j<E;++j){++q.degree[DST[j]];q.present[GROUP[j]]=true;}
    // Fixed SELL across two32-lane blocks. Stable original row order
    // within each sorted target/delay/polarity group.
    need(q.degree[0]==4&&q.degree[32]==3&&q.degree[33]==2&&q.degree[34]==1,"LAYOUT_COUNTS");
    need(q.present==A<bool,2*D>{true,true,true,false,true,true,false,true},"PRESENT_MASK");
    for(int i=0;i<N;++i){
        int rank=0;
        for(int g=0;g<2*D;++g)for(int j=0;j<E;++j)if(DST[j]==i&&GROUP[j]==g){
            const int pos=q.ptr[i/32]+rank*32+i%32;
            need(pos>=q.ptr[i/32]&&pos<q.ptr[i/32+1],"LAYOUT_SLOT");
            q.key[pos]=(g<<20)|SRC[j];q.rows[pos]=j;++rank;
        }
        need(rank==q.degree[i],"LAYOUT_RANK");
    }
    // Invalid first row of target34; group0 occurs before any ring write.
    // This tests validity only; no transaction rollback claim.
    need(q.rows[128+2]==7,"INVALID_FIXTURE_ANCHOR");q.rows[128+2]=-1;
    return q;
}
struct Rings{A<float,D*N> pe{},pi{};A<bool,N> ok{};};
Rings init(){
    Rings r;r.pe.fill(-0.0f);r.pi.fill(-0.0f);r.ok.fill(true);
    r.pe[1*N+32]=0.5f;r.pi[3*N+32]=0.125f;
    r.ok[31]=false; // a prior cumulative invalid target must stay invalid
    return r;
}
Rings scalar_reference(const Rings& initial,const A<bool,N>& sp,const Layout& q){
    Rings r=initial;
    for(int i=0;i<N;++i){
        if(i==34){r.ok[i]=false;continue;} // explicit invalid first-row fixture
        bool valid=true;
        for(int g=0;g<2*D;++g){
            if(!q.present[g])continue;
            float sum=0.f;
            // Independent natural original rows; no SELL/key decoding.
            for(int j=0;j<E;++j)if(DST[j]==i&&GROUP[j]==g){
                if(sp[SRC[j]])sum=sum+W[j];
            }
            const int slot=(STEP+1+g/2)%D;
            auto& ring=g%2?r.pi:r.pe;
            const int pos=slot*N+i;
            ring[pos]=ring[pos]+sum;
            valid=valid&&std::isfinite(sum)&&sum>=0.f&&std::isfinite(ring[pos])&&ring[pos]>=0.f;
        }
        r.ok[i]=r.ok[i]&&valid;
    }
    return r;
}
void same_rings(const Rings& a,const Rings& b){
    same(a.pe,b.pe,"EXC_RING_BITS");same(a.pi,b.pi,"INH_RING_BITS");same(a.ok,b.ok,"VALIDITY_BITS");
}
}
int main(){
    int dev=0;ck(cudaGetDevice(&dev));cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev));
    need(prop.major==7&&prop.minor==5&&std::strstr(prop.name,"T4")!=nullptr,"EXPECTED_T4_CC75");
    const Layout q=layout();A<bool,N> sp{};
    for(int i:{0,1,2,4,6,8})sp[i]=true;
    const Rings start=init(),ref=scalar_reference(start,sp,q);
    // Stable order witness .25 + half-ulp + half-ulp rounds to .25;
    // reverse grouping would give distinct .25000003.
    need(ref.pe[0]==0.25f,"ORDER_WITNESS");
    need(ref.pe[1*N+32]==0.625f&&ref.pi[3*N+32]==0.5f&&!std::signbit(ref.pi[2*N+33]),"DELAY_POLARITY_WITNESS");
    need(!std::signbit(ref.pe[0*N+1])&&std::signbit(start.pe[0*N+1]),"PRESENT_ZERO_ADD");
    need(std::signbit(ref.pi[1*N+1]),"ABSENT_GROUP_UNTOUCHED");
    need(!ref.ok[31]&&!ref.ok[34],"VALIDITY_WITNESS");
    for(int i=0;i<N;++i)if(i!=31&&i!=34)need(ref.ok[i],"REFERENCE_VALID");
    Dev<bool,N> ds;Dev<float,E> dw;Dev<int,3> dp;Dev<int,N> dd;
    Dev<int,SLOTS> dk,dr;Dev<bool,2*D> present;
    Dev<float,D*N> fpe,fpi,ape,api;Dev<bool,N> fv,av;
    ds.put(sp);dw.put(W);dp.put(q.ptr);dd.put(q.degree);dk.put(q.key);dr.put(q.rows);present.put(q.present);
    fpe.put(start.pe);fpi.put(start.pi);fv.put(start.ok);ape.put(start.pe);api.put(start.pi);av.put(start.ok);
    EmitShape shape={1,N,E,D,SLOTS,STEP};
    emit_project<<<1,128>>>(ds.p,dw.p,dp.p,dd.p,dk.p,dr.p,present.p,fpe.p,fpi.p,fv.p,shape);
    ck(cudaGetLastError());
    emit_project_active<<<1,128>>>(ds.p,dw.p,dp.p,dd.p,dk.p,dr.p,present.p,ape.p,api.p,av.p,shape);
    ck(cudaGetLastError());ck(cudaDeviceSynchronize());
    Rings full{fpe.get(),fpi.get(),fv.get()},active{ape.get(),api.get(),av.get()};
    same_rings(full,ref);same_rings(active,ref);same_rings(full,active);
    // Change the separate device-weight buffer after emission, with no new
    // launch. Existing rings must stay unchanged; not learning/restore proof.
    A<float,E> altered{};altered.fill(0.875f);dw.put(altered);
    same_rings(full,Rings{fpe.get(),fpi.get(),fv.get()});
    same_rings(active,Rings{ape.get(),api.get(),av.get()});
    std::printf("PASS_ACTIVE_EMISSION_COMPONENT_ONLY N=35 E=10 D=4 launches=2 exact_ring_bits=1 invalid_row=1 prior_false=1 no_timing=1 full_PR_qualification=0\n");
    return 0;
}
