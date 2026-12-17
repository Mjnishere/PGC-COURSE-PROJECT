#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

struct Config {
    int N=262144,D=128,Q=64,K=10,reps=3,B=0,qbatch=0,threads=0;
    unsigned seed=42;
    bool csv=false, extended=false;
    std::string mode="all";  // all, custom, thrust, cublas
};
inline size_t elements(int rows,int cols) {
    if(rows<=0 || cols<=0 || size_t(rows)>SIZE_MAX/sizeof(float)/size_t(cols))
        throw std::invalid_argument("invalid matrix dimensions");
    return size_t(rows)*cols;
}
inline void validate(const Config& c){
    elements(c.N,c.D); elements(c.Q,c.D); elements(c.Q,c.K);
    if(c.K<1 || c.K>32 || c.K>c.N) throw std::invalid_argument("require 1 <= K <= min(32,N)");
    if(c.reps<1 || c.threads<0 || c.threads>256 || c.B<0 || c.B>c.N || c.qbatch<0 || c.qbatch>c.Q)
        throw std::invalid_argument("invalid reps, threads, B, or qbatch");
    if(c.mode!="all" && c.mode!="custom" && c.mode!="thrust" && c.mode!="cublas")
        throw std::invalid_argument("mode must be all, custom, thrust or cublas");
}
inline Config parse_args(int argc,char** argv){
    Config c;
    for(int i=1;i<argc;++i){
        std::string a=argv[i];
        auto value=[&](){if(++i>=argc)throw std::invalid_argument("missing value for "+a);return std::string(argv[i]);};
        auto num=[&](long long hi=std::numeric_limits<int>::max()){
            auto v=value(); size_t pos=0; long long n=std::stoll(v,&pos);
            if(pos!=v.size() || n<0 || n>hi)throw std::invalid_argument("invalid value for "+a);
            return n;
        };
        if(a=="--N")c.N=num();else if(a=="--D")c.D=num();else if(a=="--Q")c.Q=num();
        else if(a=="--K")c.K=num();else if(a=="--reps")c.reps=num();else if(a=="--B")c.B=num();
        else if(a=="--qbatch")c.qbatch=num();else if(a=="--threads")c.threads=num();
        else if(a=="--seed")c.seed=num(std::numeric_limits<unsigned>::max());
        else if(a=="--mode")c.mode=value();else if(a=="--csv")c.csv=true;
        else if(a=="--extended")c.extended=true;
        else throw std::invalid_argument("unknown option "+a);
    }
    validate(c);return c;
}
inline void gen_data(std::vector<float>& X,int rows,int D,unsigned seed){
    X.resize(elements(rows,D));uint32_t s=seed*2654435761u+12345u;if(!s)s=1;
    auto rnd=[&](){s^=s<<13;s^=s>>17;s^=s<<5;return(s>>8)*(1.0f/16777216.0f);};
    for(int r=0;r<rows;++r){float scale=.5f+4.5f*rnd();for(int d=0;d<D;++d)X[size_t(r)*D+d]=(2*rnd()-1)*scale;}
}
struct Timer {
    std::chrono::steady_clock::time_point t0;
    void start(){t0=std::chrono::steady_clock::now();}
    double ms()const{return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();}
};
struct Result {std::vector<float> s;std::vector<int> id;};

inline bool better(float s,int id,float other,int oid) {
    return id>=0 && (oid<0 || s>other || (s==other && id<oid));
}
inline void insert_topk(float* s,int* ids,int K,float x,int id){
    if(!better(x,id,s[K-1],ids[K-1]))return;
    int j=K-1;while(j>0 && better(x,id,s[j-1],ids[j-1])){s[j]=s[j-1];ids[j]=ids[j-1];--j;}
    s[j]=x;ids[j]=id;
}
struct Check {double recall=0,maxdiff=0;bool pass=false;};
// Independently re-score every returned ID (double precision). Exact-ID recall
// is reported separately; alternatives tied within tolerance at the K boundary are valid.
inline double cosine_reference(const float* a,const float* b,int D){
    double ab=0,aa=0,bb=0;for(int d=0;d<D;++d){double x=a[d],y=b[d];ab+=x*y;aa+=x*x;bb+=y*y;}
    return ab/(std::sqrt(aa+1e-12)*std::sqrt(bb+1e-12));
}
inline Check check_result(const Result& ref,const Result& got,const float* C,const float* Q,int N,int D,int nq,int K,double tol=2e-5){
    Check r;size_t count=elements(nq,K);
    if(ref.s.size()!=count||ref.id.size()!=count||got.s.size()!=count||got.id.size()!=count)return r;
    size_t hits=0;r.pass=true;
    for(int q=0;q<nq;++q){
        size_t off=size_t(q)*K;std::unordered_set<int> expected(ref.id.begin()+off,ref.id.begin()+off+K),seen;
        double cutoff=ref.s[off+K-1];
        for(int j=0;j<K;++j){
            size_t pos=off+j;int id=got.id[pos];float s=got.s[pos];
            if(id<0||id>=N||!std::isfinite(s)||!seen.insert(id).second){r.pass=false;continue;}
            hits+=expected.count(id);
            double true_s=cosine_reference(Q+size_t(q)*D,C+size_t(id)*D,D);
            double rankdiff=std::abs(double(ref.s[pos])-s);r.maxdiff=std::max(r.maxdiff,rankdiff);
            if(std::abs(true_s-s)>tol||true_s<cutoff-tol||rankdiff>tol||(j&&s>got.s[pos-1]))r.pass=false;
        }
    }
    r.recall=double(hits)/count;return r;
}
template<class T,class Key> const T& median_sample(std::vector<T>& v,Key key){
    if(v.empty())throw std::runtime_error("no measurements");
    std::sort(v.begin(),v.end(),[&](const T&a,const T&b){return key(a)<key(b);});
    return v[v.size()/2]; // upper median; preserves measured stages of a real repetition
}
