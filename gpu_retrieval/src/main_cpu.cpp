#include <omp.h>
#include "cpu_bench.h"
int main(int argc,char**argv){
    try{
        Config c=parse_args(argc,argv);int nt=c.threads?c.threads:omp_get_max_threads();
        std::vector<float>C,Q;gen_data(C,c.N,c.D,c.seed);gen_data(Q,c.Q,c.D,c.seed+1);
        Result a,b;auto s=bench_cpu(c,C,Q,1,a);auto p=bench_cpu(c,C,Q,nt,b);
        auto check=check_result(a,b,C.data(),Q.data(),c.N,c.D,c.Q,c.K);
        if(c.csv)printf("impl,threads,N,D,Q,K,preprocess_ms,search_ms,total_ms,min_ms,max_ms,recall,maxdiff,valid\n");
        else printf("N=%d D=%d Q=%d K=%d | median wall-clock ms (copy included)\n",c.N,c.D,c.Q,c.K);
        auto print=[&](const char* name,int n,const CpuStats& t,Check ck){
            if(c.csv)printf("%s,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.8f,%.2e,%d\n",name,n,c.N,c.D,c.Q,c.K,t.median.preprocess,t.median.search,t.median.wall,t.min,t.max,ck.recall,ck.maxdiff,ck.pass);
            else printf("%s (%d threads): %.3f ms | min %.3f max %.3f | recall %.8f | valid %s\n",name,n,t.median.wall,t.min,t.max,ck.recall,ck.pass?"yes":"NO");
        };
        auto serial_check=check_result(a,a,C.data(),Q.data(),c.N,c.D,c.Q,c.K);
        print("cpu_serial",1,s,serial_check);print("cpu_omp",nt,p,check);
        if(!c.csv)printf("speedup %.2fx\n",s.median.wall/p.median.wall);
        return (check.pass&&serial_check.pass)?0:2;
    }catch(const std::exception&e){fprintf(stderr,"error: %s\n",e.what());return 1;}
}
