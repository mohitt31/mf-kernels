// check_basis.c - correctness of /cpu/self/mfgen/blocked against /cpu/self/ref/serial.
// For dim = 3, p = 1..8 (P = p+1 nodes, Q = P+1 Gauss points, the CEED BP shapes), num_comp = 1 and 3,
// and 8 elements (one block, so the inner contraction index is a multiple of 4 and mf-gen kernels run),
// applies interp and grad, forward and transpose, on both backends and reports the max relative error.
// Build: cc -O2 check_basis.c -I$CEED_DIR/include -L$CEED_DIR/lib -lceed -lm -Wl,-rpath,$CEED_DIR/lib
#include <ceed.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static double apply(Ceed ceed, int P, int Q, int ncomp, int nelem, CeedTransposeMode tm, CeedEvalMode em, const double *in, double *out,
                    CeedSize nin, CeedSize nout) {
  CeedBasis  b;
  CeedVector u, v;
  CeedBasisCreateTensorH1Lagrange(ceed, 3, ncomp, P, Q, CEED_GAUSS, &b);
  CeedVectorCreate(ceed, nin, &u);
  CeedVectorCreate(ceed, nout, &v);
  CeedVectorSetArray(u, CEED_MEM_HOST, CEED_COPY_VALUES, (double *)in);
  CeedVectorSetValue(v, 0.0);
  CeedBasisApply(b, nelem, tm, em, u, v);
  const double *a;
  CeedVectorGetArrayRead(v, CEED_MEM_HOST, &a);
  for (CeedSize i = 0; i < nout; i++) out[i] = a[i];
  CeedVectorRestoreArrayRead(v, &a);
  CeedVectorDestroy(&u);
  CeedVectorDestroy(&v);
  CeedBasisDestroy(&b);
  return 0;
}

int main(void) {
  Ceed ref, mfg;
  if (CeedInit("/cpu/self/ref/serial", &ref) || CeedInit("/cpu/self/mfgen/blocked", &mfg)) {
    fprintf(stderr, "could not init backends\n");
    return 2;
  }
  const int nelem = 8;
  double     worst = 0.0;
  int        fails = 0;
  srand(5);
  printf("p  ncomp  interp   interpT  grad     gradT    (max relative error vs /cpu/self/ref/serial)\n");
  for (int p = 1; p <= 8; p++) {
    for (int ncomp = 1; ncomp <= 3; ncomp += 2) {
      const int P = p + 1, Q = p + 2;
      printf("%d  %d     ", p, ncomp);
      for (int k = 0; k < 4; k++) {
        const CeedEvalMode     em  = (k < 2) ? CEED_EVAL_INTERP : CEED_EVAL_GRAD;
        const CeedTransposeMode tm  = (k % 2) ? CEED_TRANSPOSE : CEED_NOTRANSPOSE;
        const int              qd  = (em == CEED_EVAL_GRAD) ? 3 : 1;
        const CeedSize         nn  = (CeedSize)nelem * ncomp * P * P * P;
        const CeedSize         nq  = (CeedSize)nelem * ncomp * qd * Q * Q * Q;
        const CeedSize         nin = (tm == CEED_NOTRANSPOSE) ? nn : nq, nout = (tm == CEED_NOTRANSPOSE) ? nq : nn;
        double *in = malloc(nin * sizeof(double)), *o1 = malloc(nout * sizeof(double)), *o2 = malloc(nout * sizeof(double));
        for (CeedSize i = 0; i < nin; i++) in[i] = 2.0 * rand() / RAND_MAX - 1.0;
        apply(ref, P, Q, ncomp, nelem, tm, em, in, o1, nin, nout);
        apply(mfg, P, Q, ncomp, nelem, tm, em, in, o2, nin, nout);
        double err = 0, mx = 0;
        for (CeedSize i = 0; i < nout; i++) {
          err = fmax(err, fabs(o1[i] - o2[i]));
          mx  = fmax(mx, fabs(o1[i]));
        }
        err /= (mx > 0 ? mx : 1);
        worst = fmax(worst, err);
        if (err > 1e-12) fails++;
        printf("%.1e  ", err);
        free(in);
        free(o1);
        free(o2);
      }
      printf("\n");
    }
  }
  printf("worst %.2e, %s\n", worst, fails ? "FAILED" : "all pass (tol 1e-12)");
  CeedDestroy(&ref);
  CeedDestroy(&mfg);
  return fails ? 1 : 0;
}
