/*
 * pi.c の CUDA 版。計算手順は pi.c とまったく同じ。
 * 違いは多倍長数を GPU 上に置くための initNumber / freeNumber と、
 * 桁への直接代入 (tmp1.n[PI] = 1) を setLimb にしたことだけ。
 */
#include "mulprec_cuda.h"
#include "report.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
  (void)argc;
  (void)argv;

  mulprecInit();

  rp_begin("pi-cuda (GPU)", 2 * PI + 1);

  struct NUMBER tmp_pi, tmp1, tmp2, tmp3;
  struct NUMBER denominator1, denominator2;
  struct NUMBER sigma, pi_4, pi;
  struct NUMBER N3240, N17;
  long long int n, deno1, deno2;

  initNumber(&tmp_pi);
  initNumber(&tmp1);
  initNumber(&tmp2);
  initNumber(&tmp3);
  initNumber(&denominator1);
  initNumber(&denominator2);
  initNumber(&sigma);
  initNumber(&pi_4);
  initNumber(&pi);
  initNumber(&N3240);
  initNumber(&N17);

  clearByZero(&tmp_pi);
  clearByZero(&tmp1);
  clearByZero(&tmp2);
  clearByZero(&tmp3);
  clearByZero(&denominator1);
  clearByZero(&denominator2);
  clearByZero(&sigma);
  clearByZero(&pi_4);
  clearByZero(&pi);

  setInt(&N3240, 3240);
  setInt(&N17, 17);

  setLimb(&tmp1, PI, 1); /* tmp1.n[PI] = 1; */
  setInt(&tmp2, 2);

  /* 1項ごとに約 1/4 になるので、項数は 8*PI / log10(4) 程度 */
  double nest = PI * 8 / 0.60206;
  rp_phase(1, 3, "Σ計算");
  divideByOneDig(&tmp1, &tmp2, &tmp_pi);
  copyNumber(&tmp_pi, &sigma);
  n = 1;
  while(1) {
    // a(n+1) = an * 1/(4n+2)(n+1)^3
    deno1 = 4 * n + 2;
    deno2 = n + 1;

    setInt(&denominator1, deno1);
    setInt(&denominator2, deno2);

    divideByOneDig(&tmp_pi, &denominator1, &tmp1);
    divideByOneDig(&tmp1, &denominator2, &tmp2);
    divideByOneDig(&tmp2, &denominator2, &tmp1);
    divideByOneDig(&tmp1, &denominator2, &tmp2);

    if(isZero(&tmp2) == 0) break;

    add(&sigma, &tmp2, &tmp1);
    copyNumber(&tmp1, &sigma);

    multiple(&denominator2, &denominator2, &tmp1);
    multiple(&tmp1, &tmp1, &tmp3);
    multiple(&tmp3, &tmp2, &tmp_pi);
    n++;
    rp_progress(n / nest, "%lld項", n);
  }
  rp_done("%lld 項", n - 1);

  rp_phase(2, 3, "π^4計算");
  multiple(&sigma, &N3240, &tmp1);
  divideByOneDig(&tmp1, &N17, &pi_4);
  rp_done("");

  rp_phase(3, 3, "4乗根");
  fourth_root(&pi_4, &pi);
  rp_done("Newton法");

  char *digits = toDigits(&pi);
  if(digits == NULL) {
    fprintf(stderr, "メモリ確保に失敗しました\n");
    return 1;
  }
  rp_result(digits);
  free(digits);

  freeNumber(&tmp_pi);
  freeNumber(&tmp1);
  freeNumber(&tmp2);
  freeNumber(&tmp3);
  freeNumber(&denominator1);
  freeNumber(&denominator2);
  freeNumber(&sigma);
  freeNumber(&pi_4);
  freeNumber(&pi);
  freeNumber(&N3240);
  freeNumber(&N17);
  mulprecFinish();

  return 0;
}
