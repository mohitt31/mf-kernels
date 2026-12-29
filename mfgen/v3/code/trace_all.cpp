// executes every full-space kernel once under single-step; writes "W nq nd deriv alg QB KB n_out" then RIP offsets. No timing.
#include "eo_basis.hpp"
#include "tiled.hpp"
#include "fullspace.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <random>
#include <vector>
#include <sys/ptrace.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>
using fullspace::Entry;
extern "C" __attribute__((noinline)) void trace_end(){asm volatile("":::"memory");}
int main(int c,char**a){int onlyW=atoi(a[1]);FILE*o=fopen(a[2],"w");std::mt19937_64 g(1);std::uniform_real_distribution<double>d(-1,1);
 for(const auto*t:{&fullspace::table_w4(),&fullspace::table_w8()})for(const Entry&e:*t){if(e.W!=onlyW)continue;int no=std::min(e.nq*e.nd,24);
  std::vector<double>S((size_t)e.nq*e.nd);for(auto&x:S)x=d(g);double sg=e.deriv?-1:1;for(int q=0;q<e.nq;q++)for(int i=0;i<e.nd;i++){int k=q*e.nd+i,l=(e.nq-1-q)*e.nd+e.nd-1-i;if(l>=k){double m=.5*(S[k]+sg*S[l]);S[k]=m;S[l]=sg*m;}}
  mfg::eo_extend(S,e.nq,e.nd);double*u=(double*)aligned_alloc(64,((size_t)no*e.nd*e.W*8+127)/64*64),*v=(double*)aligned_alloc(64,((size_t)no*e.nq*e.W*8+127)/64*64);for(int j=0;j<no*e.nd*e.W;j++)u[j]=d(g);
  fflush(o);pid_t p=fork();if(!p){ptrace(PTRACE_TRACEME,0,nullptr,nullptr);e.f(S.data(),u,v,e.nq,e.nd,no,1);raise(SIGSTOP);e.f(S.data(),u,v,e.nq,e.nd,no,1);trace_end();_exit(0);}
  int st;waitpid(p,&st,0);fprintf(o,"# %d %d %d %d %s %d %d %d\n",e.W,e.nq,e.nd,(int)e.deriv,strcmp(e.alg,"eo")?"direct":"eo",e.QB,e.KB,no);
  for(;;){if(ptrace(PTRACE_SINGLESTEP,p,nullptr,nullptr)<0)break;waitpid(p,&st,0);if(WIFEXITED(st))break;user_regs_struct r;ptrace(PTRACE_GETREGS,p,nullptr,&r);if(r.rip==(uint64_t)&trace_end)break;fprintf(o,"%llx\n",(unsigned long long)r.rip);}
  kill(p,SIGKILL);waitpid(p,&st,0);free(u);free(v);}
}
