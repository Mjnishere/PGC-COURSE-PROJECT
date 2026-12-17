#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <sstream>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

#include "gpu_pipeline.h"

static void cuda_check(cudaError_t e,const char* call){
    if(e!=cudaSuccess)throw std::runtime_error(std::string(call)+": "+cudaGetErrorString(e));
}
#define CK(call) cuda_check((call),#call)
static void blas_check(cublasStatus_t e,const char* call){
    if(e!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error(std::string(call)+" failed: "+std::to_string(int(e)));
}
#define BLAS(call) blas_check((call),#call)
template<class T> struct Buffer{
    T* p=nullptr;
    explicit Buffer(size_t n=0){if(n)CK(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~Buffer(){if(p)cudaFree(p);}
    Buffer(const Buffer&)=delete;Buffer&operator=(const Buffer&)=delete;
};
struct Event{
    cudaEvent_t p=nullptr;Event(){CK(cudaEventCreate(&p));}~Event(){if(p)cudaEventDestroy(p);}
};
struct BlasHandle{
    cublasHandle_t p=nullptr;
    void init(){if(!p){BLAS(cublasCreate(&p));BLAS(cublasSetMathMode(p,CUBLAS_PEDANTIC_MATH));}}
    ~BlasHandle(){if(p)cublasDestroy(p);}
};
static const int TILE = 32;
static const int TPB = 256;   // threads per block for top-k kernels
static const int KMAX = 32;

// ---------------------------------------------------------------------------
// P1: L2 normalization. One block per vector, shared-memory tree reduction.
// ---------------------------------------------------------------------------
__global__ void normalize_rows(float* X, int D) {
    float* v = X + (size_t)blockIdx.x * D;
    __shared__ float sh[128];
    int t = threadIdx.x;
    float ss = 0.f;
    for (int d = t; d < D; d += blockDim.x) ss += v[d] * v[d];
    sh[t] = ss;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (t < off) sh[t] += sh[t + off];
        __syncthreads();
    }
    float inv = rsqrtf(sh[0] + 1e-12f);
    for (int d = t; d < D; d += blockDim.x) v[d] *= inv;
}

// ---------------------------------------------------------------------------
// P2: scores[q][n] = dot(Qm[q], C[n]). 32x32 tiles over (query, corpus), loop over D.
// Loads are coalesced along D; Bs is padded (+1) so Bs[tx][kk] is bank-conflict free.
// ---------------------------------------------------------------------------
__global__ void score_tiled(const float* __restrict__ Qm, const float* __restrict__ C, float* __restrict__ S,
                            int Q, int N, int D) {
    __shared__ float As[TILE][TILE + 1];
    __shared__ float Bs[TILE][TILE + 1];
    int tx = threadIdx.x, ty = threadIdx.y;
    int q = blockIdx.y * TILE + ty;
    int n = blockIdx.x * TILE + tx;
    int nrow = blockIdx.x * TILE + ty;  // corpus row this thread loads into shared memory
    float acc = 0.f;
    for (int d0 = 0; d0 < D; d0 += TILE) {
        int d = d0 + tx;
        As[ty][tx] = (q < Q && d < D) ? Qm[(size_t)q * D + d] : 0.f;
        Bs[ty][tx] = (nrow < N && d < D) ? C[(size_t)nrow * D + d] : 0.f;
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < TILE; kk++) acc += As[ty][kk] * Bs[tx][kk];
        __syncthreads();
    }
    if (q < Q && n < N) S[(size_t)q * N + n] = acc;
}

// ---------------------------------------------------------------------------
// P3 (ours): block-level top-k. One block per segment.
// Each thread scans a strided slice keeping a private sorted top-k list, then the block
// merges the TPB lists with k rounds of block-wide argmax (each round pops one list head).
// Used twice: stage 1 over slices of each score row, stage 2 over the stage-1 candidates.
//
// Segment s -> query q = s / B, slice b = s % B. Slice covers [b*seg_len, +seg_len) of the row
// (clipped to row_len). If ids == nullptr the candidate id is its position in the row.
// ---------------------------------------------------------------------------
__device__ __forceinline__ bool better_gpu(float x,int i,float y,int j){
    return i>=0 && (j<0 || x>y || (x==y&&i<j));
}
__global__ void topk_block(const float* __restrict__ vals,const int* __restrict__ ids,size_t row_stride,
                           int row_len,int B,int seg_len,int K,float* __restrict__ out_v,int* __restrict__ out_i){
    int seg=blockIdx.x,q=seg/B,b=seg%B;
    long long offset=(long long)b*seg_len;
    int start=offset>row_len?row_len:int(offset);
    int len=min(seg_len,row_len-start);
    const float* v=vals+(size_t)q*row_stride+start;
    const int* id=ids?ids+(size_t)q*row_stride+start:nullptr;
    float lv[KMAX];int li[KMAX];
    for(int j=0;j<K;++j){lv[j]=-INFINITY;li[j]=-1;}
    for(int i=threadIdx.x;i<len;i+=blockDim.x){
        float x=v[i];int gi=id?id[i]:start+i;
        if(better_gpu(x,gi,lv[K-1],li[K-1])){
            int j=K-1;while(j>0&&better_gpu(x,gi,lv[j-1],li[j-1])){lv[j]=lv[j-1];li[j]=li[j-1];--j;}
            lv[j]=x;li[j]=gi;
        }
    }
    __shared__ float sv[TPB];__shared__ int si[TPB],st[TPB];
    int t=threadIdx.x,head=0;
    for(int r=0;r<K;++r){
        sv[t]=head<K?lv[head]:-INFINITY;si[t]=head<K?li[head]:-1;st[t]=t;
        __syncthreads();
        for(int off=TPB/2;off>0;off>>=1){
            if(t<off&&better_gpu(sv[t+off],si[t+off],sv[t],si[t])){
                sv[t]=sv[t+off];si[t]=si[t+off];st[t]=st[t+off];
            }
            __syncthreads();
        }
        // Invalid sentinel heads must not be popped (e.g. a short segment).
        if(t==0){out_v[(size_t)seg*K+r]=sv[0];out_i[(size_t)seg*K+r]=si[0];}
        if(si[0]>=0&&t==st[0])++head;
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Host pipeline
// ---------------------------------------------------------------------------
template<class F> static void timed(float& acc,F f){
    Event a,b;CK(cudaEventRecord(a.p));f();CK(cudaEventRecord(b.p));CK(cudaEventSynchronize(b.p));
    float ms=0;CK(cudaEventElapsedTime(&ms,a.p,b.p));acc+=ms;
}
void gpu_print_device(){
    int dev;CK(cudaGetDevice(&dev));cudaDeviceProp p;CK(cudaGetDeviceProperties(&p,dev));
    printf("GPU: %s, %d SMs, %.1f GB, cc %d.%d\n",p.name,p.multiProcessorCount,p.totalGlobalMem/1e9,p.major,p.minor);
}
struct GpuIndex::Impl{
    int N,D,sms=0;Buffer<float> corpus;GpuTimings load;BlasHandle blas;
    Impl(const float* host,int n,int d):N(n),D(d),corpus(elements(n,d)){
        int dev;CK(cudaGetDevice(&dev));CK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev));
        timed(load.h2d,[&]{CK(cudaMemcpy(corpus.p,host,elements(N,D)*sizeof(float),cudaMemcpyHostToDevice));});
        timed(load.preprocess,[&]{normalize_rows<<<N,128>>>(corpus.p,D);CK(cudaGetLastError());});
    }
};
GpuIndex::GpuIndex(const float* hostC,int N,int D){
    Timer w;w.start();p=std::make_unique<Impl>(hostC,N,D);p->load.total=w.ms();
}
GpuIndex::~GpuIndex()=default;
const GpuTimings& GpuIndex::load_timing()const{return p->load;}
void GpuIndex::search(const float* hostQ,int Q,int K,int B,int qbatch,TopkMode mode,Result& out,GpuTimings& t){
    Timer wall;wall.start();t=GpuTimings();
    int N=p->N,D=p->D;Config conf;conf.N=N;conf.D=D;conf.Q=Q;conf.K=K;conf.B=B;conf.qbatch=qbatch;validate(conf);
    // Cap scores at 512 MiB, including explicit batch requests. Reject a single
    // score row larger than the cap instead of silently breaching it.
    constexpr long long cap=1LL<<27;
    if(N>cap)throw std::invalid_argument("corpus too large for score-row memory cap");
    int maxbatch=int(std::min<long long>(Q,cap/N));
    qbatch=qbatch?std::min(qbatch,maxbatch):maxbatch;
    if(!B)B=std::min((8*p->sms+qbatch-1)/qbatch,std::max(1,N/(TPB*4)));
    B=std::max(1,B);
    // Stage-one launches and stage-two candidate count are represented as int.
    if((long long)qbatch*B>INT32_MAX||(long long)B*K>INT32_MAX)
        throw std::invalid_argument("B too large");
    // Grid y of score_tiled is hardware-limited; constrain batch for CUDA.
    qbatch=std::min(qbatch,65535*TILE);
    int seg_len=int(((long long)N+B-1)/B);
    bool custom=mode!=TOPK_THRUST;
    {
        Buffer<float> dQ(elements(Q,D)),dS(elements(qbatch,N)),dOutS(elements(Q,K));
        Buffer<int> dOutI(elements(Q,K)),dIdx(custom?0:N);
        size_t candidates=custom?size_t(qbatch)*B*K:0;
        Buffer<float> dV1(candidates);Buffer<int>dI1(candidates);
        if(mode==TOPK_CUBLAS)p->blas.init();
        timed(t.h2d,[&]{CK(cudaMemcpy(dQ.p,hostQ,elements(Q,D)*sizeof(float),cudaMemcpyHostToDevice));});
        timed(t.preprocess,[&]{normalize_rows<<<Q,128>>>(dQ.p,D);CK(cudaGetLastError());});
        for(int q0=0;q0<Q;){
            int qb=std::min(qbatch,Q-q0);
            timed(t.score,[&]{
                if(mode==TOPK_CUBLAS){
                    // Row-major scores [qb,N] are column-major [N,qb].
                    float alpha=1,beta=0;
                    BLAS(cublasSgemm(p->blas.p,CUBLAS_OP_T,CUBLAS_OP_N,N,qb,D,&alpha,
                         p->corpus.p,D,dQ.p+(size_t)q0*D,D,&beta,dS.p,N));
                }else{
                    dim3 block(TILE,TILE),grid((N+TILE-1)/TILE,(qb+TILE-1)/TILE);
                    score_tiled<<<grid,block>>>(dQ.p+(size_t)q0*D,p->corpus.p,dS.p,qb,N,D);CK(cudaGetLastError());
                }
            });
            timed(t.topk,[&]{
                if(custom){
                    topk_block<<<qb*B,TPB>>>(dS.p,nullptr,N,N,B,seg_len,K,dV1.p,dI1.p);CK(cudaGetLastError());
                    int cand=B*K;
                    topk_block<<<qb,TPB>>>(dV1.p,dI1.p,cand,cand,1,cand,K,dOutS.p+(size_t)q0*K,dOutI.p+(size_t)q0*K);CK(cudaGetLastError());
                }else{
                    for(int q=0;q<qb;++q){
                        thrust::device_ptr<float> s(dS.p+(size_t)q*N);thrust::device_ptr<int> idx(dIdx.p);
                        thrust::sequence(thrust::device,idx,idx+N);
                        // Stable sort preserves ascending original ID for exact ties.
                        thrust::stable_sort_by_key(thrust::device,s,s+N,idx,thrust::greater<float>());
                        CK(cudaMemcpy(dOutS.p+(size_t)(q0+q)*K,dS.p+(size_t)q*N,K*sizeof(float),cudaMemcpyDeviceToDevice));
                        CK(cudaMemcpy(dOutI.p+(size_t)(q0+q)*K,dIdx.p,K*sizeof(int),cudaMemcpyDeviceToDevice));
                    }
                }
            });
            q0+=qb;
        }
        out.s.resize(elements(Q,K));out.id.resize(elements(Q,K));
        timed(t.d2h,[&]{
            CK(cudaMemcpy(out.s.data(),dOutS.p,elements(Q,K)*sizeof(float),cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(out.id.data(),dOutI.p,elements(Q,K)*sizeof(int),cudaMemcpyDeviceToHost));
        });
    }
    t.total=wall.ms();
}
void gpu_search(const float* hostC,const float* hostQ,int Q,int N,int D,int K,int B,int qbatch,TopkMode mode,Result& out,GpuTimings& t){
    Timer w;w.start();
    {GpuIndex index(hostC,N,D);index.search(hostQ,Q,K,B,qbatch,mode,out,t);
    t.h2d+=index.load_timing().h2d;t.preprocess+=index.load_timing().preprocess;}
    t.total=w.ms();
}
