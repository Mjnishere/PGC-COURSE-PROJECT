#pragma once
#include "cpu_pipeline.h"
struct CpuTiming {double preprocess=0,search=0,wall=0;};
struct CpuStats {CpuTiming median;double min=0,max=0;};
inline CpuStats bench_cpu(const Config& c,const std::vector<float>& rawC,const std::vector<float>& rawQ,int threads,Result& result){
    std::vector<CpuTiming> samples;
    for(int r=-1;r<c.reps;++r){
        Timer wall,t;wall.start();
        auto C=rawC,Q=rawQ;CpuTiming s;
        t.start();cpu_normalize(C.data(),c.N,c.D,threads);cpu_normalize(Q.data(),c.Q,c.D,threads);s.preprocess=t.ms();
        t.start();cpu_search(Q.data(),C.data(),c.Q,c.N,c.D,c.K,threads,result);s.search=t.ms();s.wall=wall.ms();
        if(r>=0)samples.push_back(s);
    }
    CpuStats stats;stats.median=median_sample(samples,[](const CpuTiming&s){return s.wall;});stats.min=samples.front().wall;stats.max=samples.back().wall;return stats;
}
