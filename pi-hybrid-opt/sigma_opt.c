/*
 * Σ計算 (CPU, 1スレッド)。pi.c の Σ ループと同じ漸化式・同じ切り捨てで計算し、結果も同じ。
 * 整数型はすべて long long int。
 *
 * pi.c からの変更 (計算する値は変えず、手間だけを減らす):
 *  - 割り算: 1項ごとに (4n+2), (n+1), (n+1), (n+1) で 4回割っていたのを、積が DIV_MAX 以下に
 *    収まる範囲でまとめて割る。正の整数では floor(floor(x/a)/b) = floor(x/(ab)) なので結果は同じ。
 *  - 掛け算: (n+1)^4 (RADIX 進で 4桁以下) を掛けるとき、積を 1つ足すたびではなく、
 *    列ごとにまとめて繰り上がりを処理する。
 *  - 各数の非ゼロの桁数 (top) を覚えておき、その範囲だけを処理する
 *    (元の add / copyNumber / clearByZero / setInt は毎回 KETA 桁全部を処理している)。
 *  - 割り算・掛け算はその場で (in place) 行い、コピーをなくす。
 */
#include "../pi/mulprec.h" /* RADIX, KETA, PI (関数は使わない) */
#include "report.h"
#include "sigma_opt.h"
#include <limits.h>

/* 割る数 d がこれ以下なら RADIX*h + a (h < d, a < RADIX) が long long に収まる */
#define DIV_MAX (LLONG_MAX / RADIX)

static long long int t[KETA]; /* 元の tmp_pi (割り算のあとは tmp2 = 項) */
static long long int s[KETA]; /* sigma */

/* a[0..top) <- a / d (筆算, その場で)。戻り値は商の非ゼロ桁数 */
static int divSmall(long long int *a, int top, long long int d) {
  long long int h = 0;
  for(int i = top - 1; i >= 0; i--) {
    long long int tmp = RADIX * h + a[i];
    h = tmp % d;
    a[i] = tmp / d;
  }
  while(top > 0 && a[top - 1] == 0) top--;
  return top;
}

/* a[0..top) <- a * m (m は RADIX 進 ml 桁, ml <= 4)。戻り値は積の非ゼロ桁数 */
static int mulSmall(long long int *a, int top, const long long int *m, int ml) {
  int ncols = top + ml - 1;
  if(ncols > KETA) ncols = KETA;
  /* 列 k の和 Σ m_j * a_{k-j} (<= 4*(RADIX-1)^2) を上の列から書く。
     列 k は a[k-ml+1..k] しか読まないので、上から書けば未使用の値は壊れない */
  for(int k = ncols - 1; k >= 0; k--) {
    long long int sum = 0;
    for(int j = 0; j < ml; j++) {
      int i = k - j;
      if(i >= 0 && i < top) sum += m[j] * a[i];
    }
    a[k] = sum;
  }
  /* 繰り上がりは最後にまとめて処理する */
  long long int carry = 0;
  int k;
  for(k = 0; k < ncols; k++) {
    long long int v = a[k] + carry;
    a[k] = v % RADIX;
    carry = v / RADIX;
  }
  for(; carry != 0 && k < KETA; k++) {
    a[k] = carry % RADIX;
    carry /= RADIX;
  }
  while(k > 0 && a[k - 1] == 0) k--;
  return k;
}

/* s <- s + a[0..top) 。s の非ゼロ桁数 stop を返す */
static int addTo(long long int *sum, int stop, const long long int *a, int top) {
  long long int carry = 0;
  int i;
  for(i = 0; i < top; i++) {
    long long int v = sum[i] + a[i] + carry;
    carry = v >= RADIX;
    sum[i] = carry ? v - RADIX : v;
  }
  for(; carry != 0 && i < KETA; i++) {
    long long int v = sum[i] + carry;
    carry = v >= RADIX;
    sum[i] = carry ? v - RADIX : v;
  }
  if(i > stop) stop = i;
  return stop;
}

long long sigmaOpt(long long *sigma_out) {
  long long int n;
  int ttop, stop;

  for(int i = 0; i < KETA; i++) {
    t[i] = 0;
    s[i] = 0;
  }

  /* tmp_pi = 10^(8*PI) / 2, sigma = tmp_pi */
  t[PI] = 1;
  ttop = divSmall(t, PI + 1, 2);
  for(int i = 0; i < ttop; i++) s[i] = t[i];
  stop = ttop;

  /* 1項ごとに約 1/4 になるので、項数は 8*PI / log10(4) 程度 */
  double nest = PI * 8 / 0.60206;
  n = 1;
  while(1) {
    // a(n+1) = an * 1/(4n+2)(n+1)^3
    long long int den[4] = {4 * n + 2, n + 1, n + 1, n + 1};

    /* 割る数を DIV_MAX に収まる範囲でまとめて割る */
    long long int d = 1;
    for(int j = 0; j < 4; j++) {
      if(d > DIV_MAX / den[j]) {
        ttop = divSmall(t, ttop, d);
        d = 1;
      }
      d *= den[j];
    }
    ttop = divSmall(t, ttop, d);

    if(ttop == 0) break;

    stop = addTo(s, stop, t, ttop);

    /* tmp_pi = tmp2 * (n+1)^4。(n+1)^2 = q を RADIX 進 2桁で表し、q^2 を 4桁以下で求める */
    long long int q = (n + 1) * (n + 1);
    long long int q0 = q % RADIX, q1 = q / RADIX;
    long long int m[4], c;
    m[0] = q0 * q0;
    c = m[0] / RADIX; m[0] %= RADIX;
    m[1] = 2 * q0 * q1 + c;
    c = m[1] / RADIX; m[1] %= RADIX;
    m[2] = q1 * q1 + c;
    m[3] = m[2] / RADIX; m[2] %= RADIX;
    int ml = 4;
    while(ml > 1 && m[ml - 1] == 0) ml--;
    ttop = mulSmall(t, ttop, m, ml);

    n++;
    rp_progress(n / nest, "%lld項", n);
  }

  for(int i = 0; i < KETA; i++) sigma_out[i] = s[i];
  return n - 1;
}
