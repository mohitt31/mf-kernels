// tile_driver.cpp - track M (copy of Track K trace_driver.cpp): exact DYNAMIC instruction trace of one kernel call.
// The VM has no PMU access and valgrind has no AVX-512, so this single-steps the
// call with ptrace and records every RIP. audit_eo.py maps the RIPs to the
// disassembly and replays the executed sequence through llvm-mca (skylake-avx512).
// Usage: trace_driver <kernel_symbol> <NQ> <ND> <n_in> <out.rip>
#include "../kernels/eo_basis.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <cstdint>
#include <random>
#include <vector>
#include <dlfcn.h>
#include <sys/ptrace.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>
#include "tile_tu.cpp"

extern "C" __attribute__((noinline)) void trace_end() { asm volatile("" ::: "memory"); }
typedef void (*KFn)(const double*, const double*, double*, int, int);

int main(int argc, char** argv) {
  if (argc < 6) { fprintf(stderr, "usage\n"); return 2; }
  KFn f = (KFn)dlsym(RTLD_DEFAULT, argv[1]);
  if (!f) { fprintf(stderr, "no symbol %s\n", argv[1]); return 2; }
  // track M: the fair benchmark (test_tiled.cpp fx_any/eo_any) runs n_out = n_spec, n_in = 1, so the
  // spectator walk wraps every spectator; trace that geometry (argv[4] = n_spec).
  const int NQ = atoi(argv[2]), ND = atoi(argv[3]), nspec = atoi(argv[4]), no = nspec, ni = 1;
  std::mt19937_64 rng(1);
  std::uniform_real_distribution<double> d(-1, 1);
  std::vector<double> S((size_t)NQ * ND);
  for (auto& x : S) x = d(rng);
  for (int q = 0; q < NQ; ++q) for (int i = 0; i < ND; ++i) {
    double a = S[q * ND + i], b = S[(NQ - 1 - q) * ND + ND - 1 - i];
    S[q * ND + i] = S[(NQ - 1 - q) * ND + ND - 1 - i] = 0.5 * (a + b);
  }
  mfg::eo_extend(S, NQ, ND);
  double* u = (double*)aligned_alloc(64, (size_t)ND * nspec * 8 * 8 + 64);
  double* v = (double*)aligned_alloc(64, (size_t)NQ * nspec * 8 * 8 + 64);
  for (size_t j = 0; j < (size_t)ND * nspec * 8; ++j) u[j] = d(rng);
  pid_t pid = fork();
  if (pid == 0) {
    ptrace(PTRACE_TRACEME, 0, nullptr, nullptr);
    f(S.data(), u, v, no, ni);   // warm (page faults, lazy binding)
    raise(SIGSTOP);
    f(S.data(), u, v, no, ni);
    trace_end();
    _exit(0);
  }
  int st;
  waitpid(pid, &st, 0);                     // SIGSTOP
  FILE* out = fopen(argv[5], "w");
  const uint64_t stop = (uint64_t)(uintptr_t)&trace_end;
  long n = 0;
  for (;;) {
    if (ptrace(PTRACE_SINGLESTEP, pid, nullptr, nullptr) < 0) break;
    waitpid(pid, &st, 0);
    if (WIFEXITED(st)) break;
    user_regs_struct r; ptrace(PTRACE_GETREGS, pid, nullptr, &r);
    if (r.rip == stop) break;
    fprintf(out, "%llx\n", (unsigned long long)r.rip); ++n;
  }
  fclose(out);
  kill(pid, SIGKILL); waitpid(pid, &st, 0);
  fprintf(stderr, "%s: %ld steps\n", argv[1], n);
  return 0;
}
