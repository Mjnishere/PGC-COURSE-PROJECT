#include <omp.h>
#include <cuda_runtime.h>
#include "cpu_bench.h"
#include "gpu_pipeline.h"
struct Stats{GpuTimings median;double min=0,max=0;Check check;};
static Stats run(const Config& c,const std::vector<float>& C,const std::vector<float>& Q,const Result& ref,TopkMode mode,bool warm){
    std::unique_ptr<GpuIndex> index;if(warm)index=std::make_unique<GpuIndex>(C.data(),c.N,c.D);
    std::vector<GpuTimings> samples;Result out;Check check{1,0,true};
    for(int r=-1;r<c.reps;++r){
        GpuTimings t;
        if(warm)index->search(Q.data(),c.Q,c.K,c.B,c.qbatch,mode,out,t);
        else gpu_search(C.data(),Q.data(),c.Q,c.N,c.D,c.K,c.B,c.qbatch,mode,out,t);
        Check ck=check_result(ref,out,C.data(),Q.data(),c.N,c.D,c.Q,c.K);
        check.pass&=ck.pass;check.recall=std::min(check.recall,ck.recall);check.maxdiff=std::max(check.maxdiff,ck.maxdiff);
        if(r>=0)samples.push_back(t);
    }
    Stats s;s.median=median_sample(samples,[](const GpuTimings&t){return t.total;});s.min=samples.front().total;s.max=samples.back().total;s.check=check;return s;
}
int main(int argc,char**argv){
    try{
        Config c=parse_args(argc,argv);
        auto e=cudaFree(nullptr);if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
        if(!c.csv)gpu_print_device();
        int nt=c.threads?c.threads:omp_get_max_threads();std::vector<float>C,Q;
        gen_data(C,c.N,c.D,c.seed);gen_data(Q,c.Q,c.D,c.seed+1);
        Result ref;auto cpu=bench_cpu(c,C,Q,nt,ref);
        Check refck=check_result(ref,ref,C.data(),Q.data(),c.N,c.D,c.Q,c.K);
        if(c.csv)printf("impl,N,D,Q,K,h2d_ms,preprocess_ms,score_ms,topk_ms,d2h_ms,total_ms,recall,maxdiff,B,min_ms,max_ms,event_sum_ms,valid,threads\n");
        else printf("N=%d D=%d Q=%d K=%d threads=%d | median wall-clock (ms), GPU event stages separate\n",c.N,c.D,c.Q,c.K,nt);
        auto print=[&](const char*n,const GpuTimings&t,double lo,double hi,Check ck){
            if(c.csv)printf("%s,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.8f,%.2e,%d,%.3f,%.3f,%.3f,%d,%d\n",n,c.N,c.D,c.Q,c.K,t.h2d,t.preprocess,t.score,t.topk,t.d2h,t.total,ck.recall,ck.maxdiff,c.B,lo,hi,t.events(),ck.pass,nt);
            else printf("%-24s wall %9.3f | range %.3f..%.3f | H2D %.3f pre %.3f score %.3f topk %.3f D2H %.3f | %.2fx | recall %.8f valid %s\n",n,t.total,lo,hi,t.h2d,t.preprocess,t.score,t.topk,t.d2h,cpu.median.wall/t.total,ck.recall,ck.pass?"yes":"NO");
        };
        GpuTimings ct;ct.preprocess=cpu.median.preprocess;ct.score=cpu.median.search;ct.total=cpu.median.wall;
        print("cpu_omp",ct,cpu.min,cpu.max,refck);bool valid=refck.pass;
        auto emit=[&](TopkMode m,const char* name,bool warm){
            auto s=run(c,C,Q,ref,m,warm);std::string n=name;if(warm)n+="_warm";
            print(n.c_str(),s.median,s.min,s.max,s.check);valid&=s.check.pass;
        };
        if(c.mode=="all"||c.mode=="custom")emit(TOPK_CUSTOM,"gpu_custom_topk",false);
        if(c.mode=="all"||c.mode=="thrust")emit(TOPK_THRUST,"gpu_thrust_sort",false);
        if(c.mode=="cublas"||(c.mode=="all"&&c.extended))emit(TOPK_CUBLAS,"gpu_cublas_topk",false);
        if(c.extended){
            if(c.mode=="all"||c.mode=="custom")emit(TOPK_CUSTOM,"gpu_custom_topk",true);
            if(c.mode=="all"||c.mode=="thrust")emit(TOPK_THRUST,"gpu_thrust_sort",true);
            if(c.mode=="all"||c.mode=="cublas")emit(TOPK_CUBLAS,"gpu_cublas_topk",true);
        }
        return valid?0:2;
    }catch(const std::exception&e){fprintf(stderr,"error: %s\n",e.what());return 1;}
}
