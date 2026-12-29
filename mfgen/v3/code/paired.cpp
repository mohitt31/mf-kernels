// paired full-space timing: every tile block sits between two blocks of a fixed reference tile; score = tile time / mean(reference before, after).
// Order of tiles is reshuffled every repetition. Same (u, v) buffers for all tiles of a point. Cancels slow clock changes and shared-host noise.
#include "eo_basis.hpp"
#include "tiled.hpp"
#include "fullspace.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using fullspace::Entry; using C=std::chrono::steady_clock;
static double med(std::vector<double> v){std::sort(v.begin(),v.end());size_t n=v.size();return n%2?v[n/2]:.5*(v[n/2-1]+v[n/2]);}
int main(int c,char**a){ // paired REPS BLOCK_US SEED OUT.csv
 int reps=atoi(a[1]);double blk=atof(a[2])*1e-6;std::mt19937_64 g(atoi(a[3])),dg(2027);FILE*o=fopen(a[4],"w");fprintf(o,"W,nq,nd,deriv,alg,QB,KB,rel_time,rel_lo,rel_hi,abs_s\n");std::uniform_real_distribution<double>d(-1,1);
 std::vector<std::vector<const Entry*>>P;for(const auto*t:{&fullspace::table_w4(),&fullspace::table_w8()})for(const Entry&e:*t){if(P.empty()||P.back()[0]->W!=e.W||P.back()[0]->nq!=e.nq||P.back()[0]->nd!=e.nd||P.back()[0]->deriv!=e.deriv)P.push_back({});P.back().push_back(&e);}
 std::shuffle(P.begin(),P.end(),g);
 for(auto&E:P){int W=E[0]->W,nq=E[0]->nq,nd=E[0]->nd,dv=E[0]->deriv,no=nq*nd;std::vector<double>S((size_t)nq*nd);for(auto&x:S)x=d(dg);double sg=dv?-1:1;
  for(int q=0;q<nq;q++)for(int i=0;i<nd;i++){int k=q*nd+i,l=(nq-1-q)*nd+nd-1-i;if(l>=k){double m=.5*(S[k]+sg*S[l]);S[k]=m;S[l]=sg*m;}}mfg::eo_extend(S,nq,nd);
  size_t nu=(size_t)no*nd*W,nv=(size_t)no*nq*W;double*u=(double*)aligned_alloc(4096,(nu*8/4096+2)*4096),*v=(double*)aligned_alloc(4096,(nv*8/4096+2)*4096);for(size_t j=0;j<nu;j++)u[j]=d(dg);memset(v,0,nv*8);
  auto block=[&](const Entry*e,long n){auto s=C::now();for(long i=0;i<n;i++){e->f(S.data(),u,v,nq,nd,no,1);asm volatile(""::"r"(v):"memory");}return std::chrono::duration<double>(C::now()-s).count()/n;};
  const Entry*R=nullptr;for(auto e:E)if(strcmp(e->alg,"eo")&&e->QB==2&&e->KB==4)R=e;if(!R)R=E[0];
  std::vector<long>n(E.size());std::vector<std::vector<double>>r(E.size()),ab(E.size());long nr=8;while(block(R,nr)*nr<blk)nr*=2;for(size_t i=0;i<E.size();i++){n[i]=8;while(block(E[i],n[i])*n[i]<blk)n[i]*=2;}
  std::vector<int>ord(E.size());for(size_t i=0;i<ord.size();i++)ord[i]=i;
  for(int k=0;k<reps;k++){std::shuffle(ord.begin(),ord.end(),g);double before=block(R,nr);for(int i:ord){block(E[i],2);double t=block(E[i],n[i]);double after=block(R,nr);r[i].push_back(t/(.5*(before+after)));ab[i].push_back(t);before=after;}}
  for(size_t i=0;i<E.size();i++){std::vector<double>x=r[i];std::sort(x.begin(),x.end());fprintf(o,"%d,%d,%d,%d,%s,%d,%d,%.6f,%.6f,%.6f,%.6e\n",W,nq,nd,dv,strcmp(E[i]->alg,"eo")?"direct":"eo",E[i]->QB,E[i]->KB,med(r[i]),x[x.size()/4],x[3*x.size()/4],med(ab[i]));}
  free(u);free(v);}
 fclose(o);}
