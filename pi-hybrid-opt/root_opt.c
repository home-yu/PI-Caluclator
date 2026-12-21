/*
 * 4乗根 (GPU)。../pi-cuda/mulprec_cuda.cu の fourth_root / divideByInverse / inverse と同じ
 * Newton 法で、次の 2点だけを変えたもの (多倍長演算は pi-cuda のものをそのまま呼ぶ):
 *
 *  1. 4乗根の初期値: 元は 10^(2*PI) (= π の代わりに 1)。ここでは double の π の先頭 12 桁を使う。
 *  2. 逆数の初期値: 元は divideByInverse のたびに 2*10^(N-keta) から解き直す。
 *     ここでは前回の 1/x^3 を初期値にする (x は 1回ごとに少ししか変わらないので近い)。
 *     Newton 法 y <- y(2 - a*y) が収束しない初期値 (a*y >= 2 や 0) のときは元の初期値に戻す。
 */
#include "mulprec_cuda.h"
#include "root_opt.h"
#include "report.h"

/* 逆数 b <- 10^N / a。useGuess なら b に入っている値を初期値にする (それ以外は inverse と同じ) */
static int inverseFrom(const struct NUMBER *a, struct NUMBER *b, int N, int useGuess) {
  struct NUMBER x, y, h, two, tmp1;
  int ret = 0;

  initNumber(&x);
  initNumber(&y);
  initNumber(&h);
  initNumber(&two);
  initNumber(&tmp1);

  int keta = getDigit(a);

  // 2*10^N
  setInt(&two, 2);
  if(mulBy10N(&two, &tmp1, N) == -1) { ret = -1; goto end; }
  copyNumber(&tmp1, &two);

  if(useGuess) {
    /* 0 < a*b < 2*10^N でないと収束しない */
    if(isZero(b) == 0 || getSign(b) != 1) {
      useGuess = 0;
    } else {
      if(multiple(a, b, &tmp1) == -1) { ret = -1; goto end; }
      if(numComp(&tmp1, &two) >= 0) useGuess = 0;
    }
  }

  if(useGuess) {
    copyNumber(b, &x);
  } else {
    // x = 2 * 10^(N-keta)
    setInt(&tmp1, 2);
    if(mulBy10N(&tmp1, &x, N - keta) == -1) { ret = -1; goto end; }
  }

  while(1) {
    copyNumber(&x, &y);
    // tmp1 = a * y
    if(multiple(a, &y, &tmp1) == -1) { ret = -1; goto end; }
    // h = 2 - a * y
    if(sub(&two, &tmp1, &h) == -1) { ret = -1; goto end; }
    // tmp2 = y * h
    if(multiple(&y, &h, &tmp1) == -1) { ret = -1; goto end; }
    divBy10N(&tmp1, &x, N);

    if(numComp(&x, &y) == 0) break;
  }

  copyNumber(&x, b);

end:
  freeNumber(&x);
  freeNumber(&y);
  freeNumber(&h);
  freeNumber(&two);
  freeNumber(&tmp1);
  return ret;
}

/* 前回の逆数 (使い回す) */
struct InvCache {
  struct NUMBER ib;
  int N;     /* ib を求めたときの N (0 なら未計算) */
};

/* c <- a / b  (divideByInverse と同じ。逆数の初期値に cache を使う) */
static int divideByInverseCached(const struct NUMBER *a, const struct NUMBER *b,
                                 struct NUMBER *c, struct InvCache *cache) {
  struct NUMBER tmp1, tmp2;
  int ret = 0;

  if(isZero(b) == 0) return -2;

  initNumber(&tmp1);
  initNumber(&tmp2);
  clearByZero(c);

  int N = getDigit(a) + 1;
  if(inverseFrom(b, &cache->ib, N, cache->N == N) == -1) { ret = -1; goto end; }
  cache->N = N;
  if(multiple(a, &cache->ib, &tmp1) == -1) { ret = -1; goto end; }
  if(divBy10N(&tmp1, &tmp2, N) == -1) { ret = -1; goto end; }

  if(increment(&tmp2, &tmp1) == -1) { ret = -1; goto end; }
  if(multiple(&tmp1, b, &tmp2) == -1) { ret = -1; goto end; }
  if(numComp(&tmp2, a) == 1) {
    decrement(&tmp1, c);
  } else {
    copyNumber(&tmp1, c);
  }

end:
  freeNumber(&tmp1);
  freeNumber(&tmp2);
  return ret;
}

int fourthRootOpt(const struct NUMBER *a, struct NUMBER *b) {
  struct NUMBER x, tmp1, tmp2, tmp3, tmp4, tmp5, three, four;
  struct InvCache cache;
  int ret = 0;
  int iter = 0;

  initNumber(&x);
  initNumber(&tmp1);
  initNumber(&tmp2);
  initNumber(&tmp3);
  initNumber(&tmp4);
  initNumber(&tmp5);
  initNumber(&three);
  initNumber(&four);
  initNumber(&cache.ib);
  cache.N = 0;

  clearByZero(b);
  setInt(&tmp1, 1);
  setInt(&three, 3);
  setInt(&four, 4);

  if(isZero(a) == 0) { ret = 0; goto end; }
  if(getSign(a) == -1) { ret = -1; goto end; }
  if(numComp(a, &tmp1) == 0) {
    setLimb(b, 0, 1);
    ret = 0;
    goto end;
  }

  // x0 = 314159265358 * 10^(2*PI-11)  (≒ π * 10^(2*PI)。元は 10^(2*PI))
  {
    int e = 2 * PI - 11;
    long long v = 314159265358LL;
    for(int s = 0; s < e % RADIX_KETA; s++) v *= 10;
    setInt(&tmp1, v);
    mulBy10N(&tmp1, &x, e / RADIX_KETA);
  }

  copyNumber(&x, &tmp1);
  copyNumber(&x, &tmp2);

  while(1) {
    rp_progress(-1, "Newton %d回目", ++iter);
    copyNumber(&tmp1, &tmp2);
    copyNumber(&x, &tmp1);

    // 3x
    multiple(&tmp1, &three, &tmp3);
    // N / x^3
    multiple(&tmp1, &tmp1, &tmp4);
    multiple(&tmp1, &tmp4, &tmp5);
    divideByInverseCached(a, &tmp5, &tmp4, &cache);
    //
    add(&tmp3, &tmp4, &tmp5);
    //
    divideByOneDig(&tmp5, &four, &x);

    if(numComp(&x, &tmp1) == 0) break;
    if(numComp(&x, &tmp2) == 0) {
      if(numComp(&x, &tmp1) == 1) copyNumber(&tmp1, &x);
      break;
    }
  }

  copyNumber(&x, b);

end:
  freeNumber(&x);
  freeNumber(&tmp1);
  freeNumber(&tmp2);
  freeNumber(&tmp3);
  freeNumber(&tmp4);
  freeNumber(&tmp5);
  freeNumber(&three);
  freeNumber(&four);
  freeNumber(&cache.ib);
  return ret;
}
