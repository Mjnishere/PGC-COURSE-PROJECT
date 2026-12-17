// Native persistent worker. stdin: lines LOAD or QUERY, followed by exactly
// rows*D float32 bytes (little endian). stdout: exactly one JSON line per command.
#include "cpu_pipeline.h"
#ifdef USE_CUDA
#include "gpu_pipeline.h"
#endif
#include <iostream>
#include <iomanip>
#include <sstream>
#include <memory>
#include <omp.h>

static std::vector<float> read_matrix(int n,int d){
    size_t count=elements(n,d);
    if(count>size_t(1)<<27)throw std::invalid_argument("matrix exceeds worker memory limit");
    std::vector<float> v(count);std::cin.read(reinterpret_cast<char*>(v.data()),count*sizeof(float));
    if(!std::cin)throw std::runtime_error("incomplete binary matrix");
    for(float x:v)if(!std::isfinite(x))throw std::invalid_argument("matrix contains non-finite values");
    return v;
}
int main(){
    std::ios::sync_with_stdio(false);std::cin.tie(nullptr);
    std::cout<<std::setprecision(10);
    int N=0,D=0;int threads=std::min(omp_get_max_threads(),32);
    std::vector<float> corpus;
#ifdef USE_CUDA
    std::unique_ptr<GpuIndex> gpu;
#endif
    try{
        std::string line;
        while(std::getline(std::cin,line)){
            std::istringstream in(line);std::string op;in>>op;
            if(op=="QUIT")return 0;
            if(op=="LOAD"){
                int n,d;if(!(in>>n>>d)||n<1||d<1)throw std::invalid_argument("invalid LOAD header");
                auto raw=read_matrix(n,d);Timer t;t.start();
#ifdef USE_CUDA
                gpu.reset();gpu=std::make_unique<GpuIndex>(raw.data(),n,d);
#else
                corpus=std::move(raw);cpu_normalize(corpus.data(),n,d,threads);
#endif
                N=n;D=d;
                std::cout<<"{\"ok\":true,\"load_ms\":"<<t.ms()<<"}\n"<<std::flush;
            }else if(op=="QUERY"){
                int nq,k;std::string mode;
                if(!(in>>nq>>k>>mode)||N==0||nq<=0||k<1||k>32||k>N)throw std::invalid_argument("invalid QUERY header or index not loaded");
                auto query=read_matrix(nq,D);Result r;Timer t;t.start();
                double pre=0,score=0,topk=0,h2d=0,d2h=0,wall=0;
#ifdef USE_CUDA
                TopkMode m;if(mode=="custom")m=TOPK_CUSTOM;else if(mode=="thrust")m=TOPK_THRUST;else if(mode=="cublas")m=TOPK_CUBLAS;else throw std::invalid_argument("unsupported GPU worker mode");
                GpuTimings gt;gpu->search(query.data(),nq,k,0,0,m,r,gt);
                pre=gt.preprocess;score=gt.score;topk=gt.topk;h2d=gt.h2d;d2h=gt.d2h;wall=gt.total;
#else
                if(mode!="serial"&&mode!="openmp")throw std::invalid_argument("unsupported CPU worker mode");
                int nt=mode=="serial"?1:threads;
                Timer stage;stage.start();cpu_normalize(query.data(),nq,D,nt);pre=stage.ms();
                stage.start();cpu_search(query.data(),corpus.data(),nq,N,D,k,nt,r);score=stage.ms();wall=t.ms();
#endif
                std::cout<<"{\"ok\":true,\"query_ms\":"<<wall<<",\"stages\":{\"h2d\":"<<h2d<<",\"preprocess\":"<<pre<<",\"score\":"<<score<<",\"topk\":"<<topk<<",\"d2h\":"<<d2h<<"},\"results\":[";
                for(int q=0;q<nq;++q){
                    if(q)std::cout<<",";std::cout<<"[";
                    for(int j=0;j<k;++j){
                        size_t pos=size_t(q)*k+j;
                        if(j)std::cout<<",";
                        if(r.id[pos]<0||r.id[pos]>=N||!std::isfinite(r.s[pos]))throw std::runtime_error("invalid retrieval result");
                        std::cout<<"{\"id\":"<<r.id[pos]<<",\"score\":"<<r.s[pos]<<"}";
                    }
                    std::cout<<"]";
                }
                std::cout<<"]}\n"<<std::flush;
            }else throw std::invalid_argument("unknown worker command");
        }
        return 0;
    }catch(const std::exception&e){std::cerr<<"retrieval worker: "<<e.what()<<"\n";return 1;}
}
