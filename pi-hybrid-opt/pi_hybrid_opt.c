/*
 * pi-hybrid の改良版。構成 (Σ は CPU、π^4計算・4乗根は GPU) と計算手順は pi-hybrid と同じで、
 *   - Σ計算: 掛け算の繰り上がりを列ごとにまとめて処理 (sigma_opt.c)
 *   - 4乗根: Newton 法の初期値を改善し、逆数を使い回す (root_opt.c)
 * 計算結果は pi.c と同じ。
 */
#include "mulprec_cuda.h"
#include "sigma_opt.h"
#include "upload.h"
#include "root_opt.h"
#include "report.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
  (void)argc;
  (void)argv;

  mulprecInit();

  rp_begin("pi-hybrid-opt (CPU+GPU)", 2 * PI + 1);

  struct NUMBER tmp1, sigma, pi_4, pi, N3240, N17;
  initNumber(&tmp1);
  initNumber(&sigma);
  initNumber(&pi_4);
  initNumber(&pi);
  initNumber(&N3240);
  initNumber(&N17);
  setInt(&N3240, 3240);
  setInt(&N17, 17);

  rp_phase(1, 3, "Σ計算[CPU]");
  long long *h_sigma = malloc(sizeof(long long) * KETA);
  long long n = h_sigma ? sigmaOpt(h_sigma) : -1;
  if(n < 0) {
    fprintf(stderr, "メモリ確保に失敗しました\n");
    return 1;
  }
  uploadNumber(&sigma, h_sigma);
  free(h_sigma);
  rp_done("%lld 項", n);

  rp_phase(2, 3, "π^4計算[GPU]");
  multiple(&sigma, &N3240, &tmp1);
  divideByOneDig(&tmp1, &N17, &pi_4);
  rp_done("");

  rp_phase(3, 3, "4乗根[GPU]");
  fourthRootOpt(&pi_4, &pi);
  rp_done("Newton法");

  char *digits = toDigits(&pi);
  if(digits == NULL) {
    fprintf(stderr, "メモリ確保に失敗しました\n");
    return 1;
  }
  rp_result(digits);
  free(digits);

  freeNumber(&tmp1);
  freeNumber(&sigma);
  freeNumber(&pi_4);
  freeNumber(&pi);
  freeNumber(&N3240);
  freeNumber(&N17);
  mulprecFinish();

  return 0;
}
