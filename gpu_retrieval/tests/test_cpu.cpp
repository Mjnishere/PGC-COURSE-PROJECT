#include "cpu_pipeline.h"
#include <cassert>
#include <iostream>
static void compare(std::vector<float> C,std::vector<float> Q,int N,int D,int nq,int k){
    auto a=C,b=Q;cpu_normalize(a.data(),N,D,1);cpu_normalize(b.data(),nq,D,1);
    Result serial,parallel;cpu_search(b.data(),a.data(),nq,N,D,k,1,serial);cpu_search(b.data(),a.data(),nq,N,D,k,8,parallel);
    assert(serial.id==parallel.id);assert(serial.s==parallel.s);
    Check ck=check_result(serial,parallel,C.data(),Q.data(),N,D,nq,k);assert(ck.pass&&ck.recall==1);
    Result wrong=parallel;wrong.id[0]=-1;assert(!check_result(serial,wrong,C.data(),Q.data(),N,D,nq,k).pass);
    wrong=parallel;wrong.s[0]+=0.1f;assert(!check_result(serial,wrong,C.data(),Q.data(),N,D,nq,k).pass);
}
int main(){
    compare({1,0,1,0,0,0,-1,0},{1,0},4,2,1,4);
    compare({0,0,0,0,0,0},{0,0},3,2,1,3);
    compare({1},{1},1,1,1,1);
    for(int d:{1,31,32,33,37,128,384}){
        std::vector<float>C,Q;gen_data(C,73,d,42);gen_data(Q,5,d,43);
        compare(C,Q,73,d,5,32);
        gen_data(Q,1,d,43);compare(C,Q,73,d,1,10);
    }
    Config c;c.N=3;c.K=4;bool rejected=false;try{validate(c);}catch(...){rejected=true;}assert(rejected);
    // Ties at the K boundary: a different equally good ID is valid; exact-ID recall is lower.
    Result expected{{1.0f},{0}},alternate{{1.0f},{1}};
    float C[]={1,1},Q[]={1};
    auto ck=check_result(expected,alternate,C,Q,2,1,1,1);assert(ck.pass&&ck.recall==0);
    std::cout<<"CPU correctness, sharding, ties and input validation passed\n";
}
