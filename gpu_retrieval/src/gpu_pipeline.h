#pragma once
#include "common.h"
#include <memory>
enum TopkMode {TOPK_CUSTOM,TOPK_THRUST,TOPK_CUBLAS};
struct GpuTimings {
    float h2d=0,preprocess=0,score=0,topk=0,d2h=0;
    double total=0; // full wall-clock, including allocations and cleanup
    double events()const{return h2d+preprocess+score+topk+d2h;}
};
class GpuIndex {
    struct Impl;
    std::unique_ptr<Impl> p;
public:
    GpuIndex(const float* hostC,int N,int D);
    ~GpuIndex();
    GpuIndex(const GpuIndex&)=delete;
    GpuIndex& operator=(const GpuIndex&)=delete;
    const GpuTimings& load_timing()const;
    void search(const float* hostQ,int Q,int K,int B,int qbatch,TopkMode mode,Result& out,GpuTimings& t);
};
void gpu_search(const float* hostC,const float* hostQ,int Q,int N,int D,int K,int B,int qbatch,TopkMode mode,Result& out,GpuTimings& t);
void gpu_print_device();
