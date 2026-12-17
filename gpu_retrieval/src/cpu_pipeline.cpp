#include "cpu_pipeline.h"
#include <omp.h>
void cpu_normalize(float* X,int rows,int D,int threads){
#pragma omp parallel for num_threads(threads) schedule(static)
    for(int r=0;r<rows;++r){
        float* v=X+size_t(r)*D;float ss=0.f;
        for(int d=0;d<D;++d)ss+=v[d]*v[d];
        float inv=1.f/std::sqrt(ss+1e-12f);
        for(int d=0;d<D;++d)v[d]*=inv;
    }
}
void cpu_search(const float* Qm,const float* C,int Q,int N,int D,int K,int threads,Result& out){
    // Also parallelize across corpus shards when Q is small (including Q=1).
    int shards=std::min(N,std::max(1,threads/Q+(threads%Q!=0)));
    size_t tasks=size_t(Q)*shards;
    std::vector<float> partial_s(tasks*K,-INFINITY);std::vector<int> partial_i(tasks*K,-1);
#pragma omp parallel for num_threads(threads) schedule(static)
    for(long long task=0;task<(long long)tasks;++task){
        int q=task/shards,b=task%shards;
        int lo=(long long)N*b/shards,hi=(long long)N*(b+1)/shards;
        float* bs=partial_s.data()+size_t(task)*K;int* bi=partial_i.data()+size_t(task)*K;
        const float* qv=Qm+size_t(q)*D;
        for(int n=lo;n<hi;++n){
            const float* cv=C+size_t(n)*D;float dot=0;
            for(int d=0;d<D;++d)dot+=qv[d]*cv[d];
            insert_topk(bs,bi,K,dot,n);
        }
    }
    out.s.assign(elements(Q,K),-INFINITY);out.id.assign(elements(Q,K),-1);
#pragma omp parallel for num_threads(threads) schedule(static)
    for(int q=0;q<Q;++q){
        for(int b=0;b<shards;++b)for(int j=0;j<K;++j){
            size_t p=(size_t(q)*shards+b)*K+j;
            insert_topk(out.s.data()+size_t(q)*K,out.id.data()+size_t(q)*K,K,partial_s[p],partial_i[p]);
        }
    }
}
