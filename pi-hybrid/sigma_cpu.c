/*
 * Σ計算 (CPU, 1スレッド)。../pi/ の多倍長演算 (mulprec.c) と pi.c の Σ ループをそのまま使う。
 *
 * mulprec.c は GPU 版 (mulprec_cuda.cu) と関数名・構造体名が同じなので、
 * 取り込む前にマクロで cpu_ 付きの名前に置き換えて衝突を避けている (中身は一切変えていない)。
 */
#define NUMBER          CPU_NUMBER
#define clearByZero     cpu_clearByZero
#define dispNumber      cpu_dispNumber
#define copyNumber      cpu_copyNumber
#define getAbs          cpu_getAbs
#define isZero          cpu_isZero
#define mulBy10N        cpu_mulBy10N
#define divBy10N        cpu_divBy10N
#define setInt          cpu_setInt
#define setSign         cpu_setSign
#define getSign         cpu_getSign
#define getDigit        cpu_getDigit
#define numComp         cpu_numComp
#define add             cpu_add
#define sub             cpu_sub
#define multiple        cpu_multiple
#define fourth_root     cpu_fourth_root
#define increment       cpu_increment
#define decrement       cpu_decrement
#define inverse         cpu_inverse
#define divideByInverse cpu_divideByInverse
#define divideByOneDig  cpu_divideByOneDig
#define piCheck         cpu_piCheck
#define toDigits        cpu_toDigits

#include "../pi/mulprec.c"
#include "sigma_cpu.h"

/* 以下は pi.c の Σ計算部分と同じ (結果を sigma_out に書き出すところだけ追加) */
long long sigmaCPU(long long *sigma_out) {
  static struct NUMBER tmp_pi, tmp1, tmp2, tmp3;
  static struct NUMBER denominator1, denominator2;
  static struct NUMBER sigma;
  long long int n, deno1, deno2;

  clearByZero(&tmp_pi);
  clearByZero(&tmp1);
  clearByZero(&tmp2);
  clearByZero(&tmp3);
  clearByZero(&denominator1);
  clearByZero(&denominator2);
  clearByZero(&sigma);

  tmp1.n[PI] = 1;
  setInt(&tmp2, 2);

  /* 1項ごとに約 1/4 になるので、項数は 8*PI / log10(4) 程度 */
  double nest = PI * 8 / 0.60206;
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

  for(int i = 0; i < KETA; i++) sigma_out[i] = sigma.n[i];
  return n - 1;
}
