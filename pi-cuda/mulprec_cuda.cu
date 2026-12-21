/*
 * mulprec.c の CUDA 版。
 *
 * 方針: 各関数の制御の流れ (分岐・再帰・ニュートン法の反復・終了判定) は mulprec.c と
 * まったく同じにし、関数の中の「桁 (limb) ごとのループ」だけを GPU で並列に計算する。
 * 計算結果は元のプログラムとビット単位で一致する。
 *
 *  - add / sub / multiple の繰り上がり・繰り下がり
 *      桁 i の繰り上がり c_out は (その桁の値, c_in) だけで決まる。c ∈ {-1,0,1,2} なので
 *      「c_in -> c_out の写像」(4状態の関数) を作り、それを合成する並列 prefix scan で
 *      全桁の c_in を一度に求める (carry-lookahead と同じ考え方)。
 *  - divideByOneDig (1桁の数で割る筆算)
 *      上の桁から伝わる余り h は h_i = (RADIX*h_{i+1} + a_i) mod d という一次式の写像で、
 *      一次写像 (x -> m*x + c mod d) の合成も一次写像になる。これを並列 scan して各桁の h を
 *      求め、商 c_i = (RADIX*h_{i+1} + a_i) / d を全桁同時に計算する。
 *  - multiple (筆算の掛け算)
 *      各列 k の和 Σ_j a_j*b_{k-j} を GPU スレッドごとに 96bit で計算し、最後に上と同じ
 *      繰り上がり scan で正規化する (元の O(n^2) の筆算のまま)。
 *  - getDigit / isZero / numComp / コピー / シフト: 並列リダクション・並列コピー。
 *
 * 多倍長数の本体は GPU メモリに常駐し、ホストとの通信は分岐に必要な値 (比較結果など) だけ。
 * scan は 1回のカーネル起動で終わる single-pass 方式 (decoupled look-back) にして、
 * 関数 1回あたりのカーネル起動をほぼ 1回にしている (WSL2 では起動コストが大きいため)。
 */
#include "mulprec_cuda.h"
#include "report.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

typedef long long ll;
typedef unsigned long long ull;

#define CK(call)                                                              \
  do {                                                                        \
    cudaError_t e_ = (call);                                                  \
    if (e_ != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error: %s (%s:%d)\n", cudaGetErrorString(e_),     \
              __FILE__, __LINE__);                                            \
      exit(1);                                                                \
    }                                                                         \
  } while (0)
#define CKLAUNCH() CK(cudaGetLastError())

#ifndef TPB
#define TPB 128                  /* scan 系カーネルのスレッド数 / ブロック */
#endif
#ifndef IPT
#define IPT 4                    /* 1スレッドが受け持つ桁数 */
#endif
#define TILE (TPB * IPT)         /* 1ブロックが受け持つ桁数 */
#define NTILE ((KETA + TILE - 1) / TILE)
#define MT 256                   /* 大きな掛け算の列和カーネル: 1ブロックの列数 (= スレッド数) */
#define MULS_MAX 16              /* 短い方の桁数がこれ以下の掛け算は scan カーネル内で列和を計算 */
#define RED_T 256                /* リダクションのスレッド数 / ブロック */
#define RED_B 32                 /* リダクションのブロック数 */

/* single-pass scan 用 (タイルごとの集約値と、それが書かれたことを示すフラグ) */
__device__ unsigned long long g_ticket;
__device__ unsigned g_cagg[NTILE];
__device__ ull g_dm[NTILE], g_dc[NTILE];
__device__ int g_flag[NTILE];
static ull h_ticket = 0;         /* g_ticket の起動前の値 (ホスト側で追跡) */
static int h_epoch = 0;          /* 起動ごとに異なるフラグ値 */

static volatile int *h_res;      /* カーネル -> ホストの小さな値 (mapped pinned memory) */
static int *d_res;               /* h_res の GPU 側アドレス */
static int *d_carry;             /* add の最上位からの繰り上がり */
static unsigned *d_lo, *d_mid, *d_hi; /* 掛け算の列和を RADIX 進 3 桁に分けたもの */
static ll *h_buf;                /* 表示・検算用のホスト側バッファ */
static std::vector<ll *> pool;   /* GPU バッファの再利用 */

/* ===================================================================== */
/*  デバイス関数                                                          */
/* ===================================================================== */

__device__ __forceinline__ int vload(const int *p) { return *(volatile const int *)p; }

/* ---- 繰り上がり写像: 2bit x 4状態 (c = -1,0,1,2 を 0..3 で表す) ---- */
#define CF_ID 0xE4u /* 恒等写像 */

__device__ __forceinline__ int carry_of(ll v) { /* floor(v / RADIX), v ∈ [-RADIX, 3*RADIX) */
  return v < 0 ? -1 : (v >= 2LL * RADIX ? 2 : (v >= RADIX ? 1 : 0));
}
__device__ __forceinline__ unsigned cf_limb(ll t) { /* 桁の値 t の写像 c_in -> c_out */
  unsigned f = 0;
#pragma unroll
  for (int s = 0; s < 4; s++) f |= (unsigned)(carry_of(t + s - 1) + 1) << (2 * s);
  return f;
}
__device__ __forceinline__ unsigned cf_comp(unsigned f, unsigned g) { /* f のあと g */
  unsigned h = 0;
#pragma unroll
  for (int s = 0; s < 4; s++) h |= ((g >> (2 * ((f >> (2 * s)) & 3))) & 3) << (2 * s);
  return h;
}
__device__ __forceinline__ int cf_apply(unsigned f, int c) {
  return (int)((f >> (2 * (c + 1))) & 3) - 1;
}

/* ---- 96bit 積和と、その RADIX 進 3 桁への分解 ---- */
__device__ __forceinline__ void mac96(unsigned &c0, unsigned &c1, unsigned &c2, unsigned x,
                                      unsigned y) {
  asm("mad.lo.cc.u32 %0, %3, %4, %0;\n\t"
      "madc.hi.cc.u32 %1, %3, %4, %1;\n\t"
      "addc.u32 %2, %2, 0;"
      : "+r"(c0), "+r"(c1), "+r"(c2)
      : "r"(x), "r"(y));
}
/* S = c2*2^64 + c1*2^32 + c0 を S = lo + mid*R + hi*R^2 に分解 (2^64 = A*R + B) */
__device__ __forceinline__ void split96(unsigned c0, unsigned c1, unsigned c2, unsigned &lo,
                                        unsigned &mid, unsigned &hi) {
  const ull A = 184467440737ULL, B = 9551616ULL;
  ull L = ((ull)c1 << 32) | c0;
  ull H = c2;
  ull q = L / RADIX, r = L % RADIX;
  ull u = r + H * B;
  ull Q = H * A + q + u / RADIX;
  lo = (unsigned)(u % RADIX);
  mid = (unsigned)(Q % RADIX);
  hi = (unsigned)(Q / RADIX);
}

enum { M_ADD = 0, M_SUB = 1, M_MULN = 2, M_MULS = 3 };

struct CArgs {
  const ll *a, *b;      /* ADD/SUB: 入力。MULS: 掛け算の入力 (a が短い方) */
  int la, lb;           /* MULS: 入力の桁数 */
  const unsigned *lo, *mid, *hi; /* MULN: 列和 */
  int ncols;            /* MULN/MULS: 列の数 */
  int n;                /* 計算する桁数 (これより上の桁は 0 を書く) */
  ll *c;                /* 出力 */
  int *carryOut;        /* 桁 n-1 から出る繰り上がり */
  int epoch;
  ull tbase;
};

/* 繰り上がりを足す前の桁 base..base+IPT-1 の値 */
template <int MODE>
__device__ __forceinline__ void load_t(const CArgs &A, int base, ll t[IPT]) {
  if (MODE == M_ADD || MODE == M_SUB) {
#pragma unroll
    for (int k = 0; k < IPT; k++) {
      int i = base + k;
      t[k] = (i < A.n) ? (MODE == M_ADD ? A.a[i] + A.b[i] : A.a[i] - A.b[i]) : 0;
    }
  } else if (MODE == M_MULN) {
#pragma unroll
    for (int k = 0; k < IPT; k++) {
      int i = base + k;
      ll v = 0;
      if (i < A.n) {
        if (i < A.ncols) v += A.lo[i];
        if (i >= 1 && i - 1 < A.ncols) v += A.mid[i - 1];
        if (i >= 2 && i - 2 < A.ncols) v += A.hi[i - 2];
      }
      t[k] = v;
    }
  } else { /* M_MULS: 列 base-2 .. base+IPT-1 の和をここで計算する */
    /* 短い方の桁数 <= MULS_MAX なので列和 < 16 * RADIX^2 < 2^64 (64bit で足りる) */
    unsigned lo[IPT + 2], mid[IPT + 2], hi[IPT + 2];
#pragma unroll
    for (int q = 0; q < IPT + 2; q++) {
      int k = base - 2 + q;
      ull S = 0;
      if (k >= 0 && k < A.ncols) {
        int j1 = min(A.la - 1, k);
        for (int j = max(0, k - (A.lb - 1)); j <= j1; j++)
          S += (ull)(unsigned)A.a[j] * (unsigned)A.b[k - j];
      }
      ull Q = S / RADIX;
      lo[q] = (unsigned)(S - Q * RADIX);
      hi[q] = (unsigned)(Q / RADIX);
      mid[q] = (unsigned)(Q - (ull)hi[q] * RADIX);
    }
#pragma unroll
    for (int k = 0; k < IPT; k++) {
      int i = base + k;
      t[k] = (i < A.n) ? (ll)lo[k + 2] + mid[k + 1] + hi[k] : 0;
    }
  }
}

/* 繰り上がり scan (single pass)。下位のタイルから順に繰り上がりが伝わる */
template <int MODE>
__global__ void __launch_bounds__(TPB) k_carry(CArgs A) {
  __shared__ unsigned s[TPB];
  __shared__ int sTile, sCin;
  int tid = threadIdx.x;
  if (tid == 0) sTile = (int)(atomicAdd(&g_ticket, 1ULL) - A.tbase);
  __syncthreads();
  int tile = sTile;
  int ntA = (A.n + TILE - 1) / TILE;
  int base = tile * TILE + tid * IPT;
  if (tile >= ntA) { /* 計算範囲より上: 0 を書くだけ */
    for (int k = 0; k < IPT; k++)
      if (base + k < KETA) A.c[base + k] = 0;
    return;
  }

  ll t[IPT];
  load_t<MODE>(A, base, t);
  unsigned f = CF_ID;
#pragma unroll
  for (int k = 0; k < IPT; k++)
    if (base + k < A.n) f = cf_comp(f, cf_limb(t[k]));
  s[tid] = f;
  __syncthreads();
  for (int d = 1; d < TPB; d <<= 1) { /* 包含的 scan (下位から) */
    unsigned v = s[tid];
    if (tid >= d) v = cf_comp(s[tid - d], v);
    __syncthreads();
    s[tid] = v;
    __syncthreads();
  }
  if (tid == TPB - 1 && tile < ntA - 1) { /* このタイルの写像を公開 */
    g_cagg[tile] = s[TPB - 1];
    __threadfence();
    *(volatile int *)&g_flag[tile] = A.epoch;
  }
  if (tid < 32) { /* look-back: 下位タイルの写像を順に合成して、このタイルへの繰り上がりを得る */
    unsigned acc = CF_ID;
    for (int j0 = 0; j0 < tile; j0 += 32) {
      int j = j0 + tid;
      unsigned g = CF_ID;
      if (j < tile) {
        while (vload(&g_flag[j]) != A.epoch) {}
        __threadfence();
        g = *(volatile unsigned *)&g_cagg[j];
      }
      for (int off = 1; off < 32; off <<= 1) {
        unsigned o = __shfl_down_sync(0xffffffffu, g, off);
        if ((tid & (2 * off - 1)) == 0) g = cf_comp(g, o);
      }
      g = __shfl_sync(0xffffffffu, g, 0);
      acc = cf_comp(acc, g);
    }
    if (tid == 0) sCin = cf_apply(acc, 0);
  }
  __syncthreads();

  int cc = (tid == 0) ? sCin : cf_apply(s[tid - 1], sCin);
#pragma unroll
  for (int k = 0; k < IPT; k++) {
    int i = base + k;
    if (i < KETA) {
      ll v = t[k] + cc;
      int co = carry_of(v);
      A.c[i] = v - (ll)co * RADIX;
      cc = co;
      if (i == A.n - 1) *A.carryOut = cc;
    }
  }
}

/* ---- 割り算用: d による剰余 (Barrett 法, d < 2^32) ---- */
__device__ __forceinline__ ull divmod_d(ull x, ull d, ull inv, ull *r) {
  ull q = __umul64hi(x, inv); /* q <= x/d, 誤差は高々 2 */
  ull rr = x - q * d;
  while (rr >= d) { rr -= d; q++; }
  *r = rr;
  return q;
}
__device__ __forceinline__ ull mod_d(ull x, ull d, ull inv) {
  ull r;
  divmod_d(x, d, inv, &r);
  return r;
}
/* 一次写像 x -> (m*x + c) mod d の合成: f のあと g */
__device__ __forceinline__ void am_comp(ull fm, ull fc, ull gm, ull gc, ull d, ull inv,
                                        ull *hm, ull *hc) {
  *hm = mod_d(gm * fm, d, inv);
  *hc = mod_d(gm * fc + gc, d, inv);
}

struct DArgs {
  const ll *a;  /* 割られる数 */
  const ll *bd; /* 割る数 (bd[0] を使う) */
  int n;        /* a の桁数の上限 */
  ll *c;
  int epoch;
  ull tbase;
};

/* 割り算 scan (single pass)。上位のタイルから順に余りが伝わる */
__global__ void __launch_bounds__(TPB) k_div(DArgs A) {
  __shared__ ull sm[TPB], sc[TPB];
  __shared__ int sTk;
  __shared__ ull sH;
  int tid = threadIdx.x;
  if (tid == 0) sTk = (int)(atomicAdd(&g_ticket, 1ULL) - A.tbase);
  __syncthreads();
  int tk = sTk;
  int ntA = (A.n + TILE - 1) / TILE;
  int tile = (tk < ntA) ? ntA - 1 - tk : tk; /* 上位のタイルほど先に始める */
  int base = tile * TILE + tid * IPT;
  if (tile >= ntA) {
    for (int k = 0; k < IPT; k++)
      if (base + k < KETA) A.c[base + k] = 0;
    return;
  }

  ull d = (ull)A.bd[0], inv = ~0ULL / d, Rm = (ull)RADIX % d;
  ull av[IPT];
  /* 桁ごとの写像は x -> (RADIX*x + a_i) mod d。k 桁ぶん合成すると
     m = RADIX^k mod d, c = (0 から始めてその k 桁を筆算したときの余り) */
  ull fm = 1 % d, fc = 0;
#pragma unroll
  for (int k = IPT - 1; k >= 0; k--) {
    int i = base + k;
    av[k] = (i < A.n) ? (ull)A.a[i] : 0;
    if (i < A.n) {
      fm = mod_d(fm * Rm, d, inv);
      fc = mod_d(Rm * fc + av[k], d, inv);
    }
  }
  sm[tid] = fm;
  sc[tid] = fc;
  __syncthreads();
  for (int s = 1; s < TPB; s <<= 1) { /* 上位側からの包含的 scan */
    ull m = sm[tid], cc = sc[tid];
    if (tid + s < TPB) am_comp(sm[tid + s], sc[tid + s], m, cc, d, inv, &m, &cc);
    __syncthreads();
    sm[tid] = m;
    sc[tid] = cc;
    __syncthreads();
  }
  if (tid < 32) {
    if (tid == 0 && tile > 0) { /* このタイルの写像を公開 */
      g_dm[tile] = sm[0];
      g_dc[tile] = sc[0];
      __threadfence();
      *(volatile int *)&g_flag[tile] = A.epoch;
    }
    /* look-back: 上位タイル (ntA-1, ntA-2, ..., tile+1 の順) の写像を合成 */
    int cnt = ntA - 1 - tile;
    ull am = 1 % d, ac = 0;
    for (int L0 = 0; L0 < cnt; L0 += 32) {
      int L = L0 + tid;
      ull gm = 1 % d, gc = 0;
      if (L < cnt) {
        int j = ntA - 1 - L;
        while (vload(&g_flag[j]) != A.epoch) {}
        __threadfence();
        gm = *(volatile ull *)&g_dm[j];
        gc = *(volatile ull *)&g_dc[j];
      }
      for (int off = 1; off < 32; off <<= 1) {
        ull om = __shfl_down_sync(0xffffffffu, gm, off);
        ull oc = __shfl_down_sync(0xffffffffu, gc, off);
        if ((tid & (2 * off - 1)) == 0) am_comp(gm, gc, om, oc, d, inv, &gm, &gc);
      }
      gm = __shfl_sync(0xffffffffu, gm, 0);
      gc = __shfl_sync(0xffffffffu, gc, 0);
      am_comp(am, ac, gm, gc, d, inv, &am, &ac);
    }
    if (tid == 0) sH = ac; /* 0 に写像を適用した値 = このタイルに上から入る余り */
  }
  __syncthreads();

  ull h = (tid == TPB - 1) ? sH : mod_d(sm[tid + 1] * sH + sc[tid + 1], d, inv);
#pragma unroll
  for (int k = IPT - 1; k >= 0; k--) {
    int i = base + k;
    if (i >= KETA) continue;
    if (i < A.n) {
      /* 元のコード: tmp = RADIX*h + a[i]; h = tmp % B; c[i] = (tmp - h) / B; */
      ull tmp = (ull)RADIX * h + av[k];
      ull r;
      ull q = divmod_d(tmp, d, inv, &r);
      h = r;
      A.c[i] = (ll)q;
    } else {
      A.c[i] = 0;
    }
  }
}

/* ---- 大きな掛け算: 列ごとの和 Σ a_j * b_{k-j} (共有メモリでタイル化) ---- */
__global__ void __launch_bounds__(MT) k_mul_cols(const ll *a, int la, const ll *b, int lb,
                                                 int ncols, unsigned *lo, unsigned *mid,
                                                 unsigned *hi) {
  __shared__ unsigned sa[MT];
  __shared__ unsigned sb[2 * MT];
  int t = threadIdx.x;
  int k0 = blockIdx.x * MT;
  int k = k0 + t;
  unsigned c0 = 0, c1 = 0, c2 = 0;

  int jlo = max(0, k0 - (lb - 1));
  int jhi = min(la - 1, k0 + MT - 1);
  for (int j0 = jlo; j0 <= jhi; j0 += MT) {
    int ja = j0 + t;
    sa[t] = (ja < la) ? (unsigned)a[ja] : 0u;
    int ib0 = k0 - j0 - (MT - 1);
    for (int y = t; y < 2 * MT; y += MT) {
      int ib = ib0 + y;
      sb[y] = (ib >= 0 && ib < lb) ? (unsigned)b[ib] : 0u;
    }
    __syncthreads();
#pragma unroll 16
    for (int jj = 0; jj < MT; jj++) mac96(c0, c1, c2, sa[jj], sb[t - jj + MT - 1]);
    __syncthreads();
  }

  if (k < ncols) split96(c0, c1, c2, lo[k], mid[k], hi[k]);
}

/* ---- リダクション: 各ブロックが atomicMax し、最後に終わったブロックが結果を
        mapped memory に書いて作業領域を初期値に戻す ---- */
__device__ int g_redv = -1;      /* 作業用の最大値 (初期値 -1) */
__device__ unsigned g_redcnt = 0; /* 終わったブロック数 */
__device__ __forceinline__ int block_max(int m) {
  __shared__ int sw[RED_T / 32];
  for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_down_sync(0xffffffffu, m, o));
  if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = m;
  __syncthreads();
  if (threadIdx.x < 32) {
    m = (threadIdx.x < blockDim.x / 32) ? sw[threadIdx.x] : -1;
    for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_down_sync(0xffffffffu, m, o));
  }
  return m; /* threadIdx.x == 0 で有効 */
}
/* 全ブロックの最大値を返す (最後のブロックのスレッド 0 だけが true を返し *res に値が入る) */
__device__ __forceinline__ bool grid_max(int m, int *res) {
  m = block_max(m);
  if (threadIdx.x == 0) {
    if (m >= 0) atomicMax(&g_redv, m);
    __threadfence();
    if (atomicAdd(&g_redcnt, 1u) == gridDim.x - 1) {
      *res = atomicExch(&g_redv, -1);
      g_redcnt = 0;
      return true;
    }
  }
  return false;
}
__global__ void k_top(const ll *a, int n, volatile int *out) { /* max{i+1 : a[i] != 0} */
  int m = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    if (a[i] != 0) m = i + 1;
  int r;
  if (grid_max(m, &r)) *out = (r < 0) ? 0 : r;
}
__global__ void k_magcomp(const ll *a, const ll *b, int n, volatile int *out) {
  int m = -1;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    if (a[i] != b[i]) m = i;
  int r;
  if (grid_max(m, &r)) *out = (r < 0) ? 0 : (a[r] > b[r] ? 1 : -1);
}

/* ---- コピー・シフト・小さな値の設定 ---- */
/* b[i] = a[i - N] (from <= i < to), それ以外 0  (i < zend) */
__global__ void k_shift(const ll *a, ll *b, int N, int from, int to, int zend) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < zend; i += gridDim.x * blockDim.x) {
    int src = i - N;
    b[i] = (i >= from && i < to && src >= 0 && src < KETA) ? a[src] : 0;
  }
}
/* a[i0 .. i0+cnt-1] = v0, v1, v2 (cnt <= 3), [zfrom, zend) の他の桁は 0 */
__global__ void k_set(ll *a, int i0, int cnt, ll v0, ll v1, ll v2, int zfrom, int zend) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= i0 && i < i0 + cnt) {
    int t = i - i0;
    a[i] = (t == 0) ? v0 : (t == 1 ? v1 : v2);
  } else if (i >= zfrom && i < zend) {
    a[i] = 0;
  }
}
/* increment / decrement は 1つ目の桁でほぼ必ず止まる逐次処理なので 1スレッドで実行 */
__global__ void k_increment(const ll *a, ll *b, volatile int *out) {
  ll tmp = 0;
  for (int i = 0; i < KETA; i++) {
    tmp = a[i] + 1;
    b[i] = tmp % RADIX;
    if (tmp / RADIX == 0) break;
  }
  *out = (tmp / RADIX > 0) ? -1 : 0;
}
__global__ void k_decrement(const ll *a, ll *b) {
  for (int i = 0; i < KETA; i++) {
    if (b[i] != 0) {
      b[i] = a[i] - 1;
      break;
    }
    b[i] = RADIX - 1;
  }
}

/* ===================================================================== */
/*  ホスト側の補助関数                                                    */
/* ===================================================================== */

static inline int imin(int a, int b) { return a < b ? a : b; }
static inline int imax(int a, int b) { return a > b ? a : b; }
static inline int nblocks(int n, int t) { return (n + t - 1) / t; }

/* GPU の処理を待って、カーネルが h_res[0] に書いた値を返す */
static int readResult(void) {
  CK(cudaStreamSynchronize(0));
  return h_res[0];
}

/* c の桁 [from, c->len) を 0 にする (それより上はもともと 0) */
static void zeroTail(struct NUMBER *c, int from) {
  if (c->len > from) CK(cudaMemsetAsync(c->n + from, 0, sizeof(ll) * (c->len - from)));
}

/* 非ゼロの最上位桁 + 1 (0 なら 0) を GPU で求める。len も正確な値に更新する */
static int topExact(const struct NUMBER *a) {
  if (a->len == 0) return 0;
  k_top<<<imin(RED_B, nblocks(a->len, RED_T)), RED_T>>>(a->n, a->len, d_res);
  CKLAUNCH();
  int g = readResult();
  ((struct NUMBER *)a)->len = g; /* len はキャッシュなので const でも更新してよい */
  return g;
}

/* 繰り上がり scan を起動する。c の桁 [0, max(n, c->len)) をすべて書く */
template <int MODE>
static void launchCarry(CArgs A, struct NUMBER *c) {
  int grid = nblocks(imax(A.n, c->len), TILE);
  if (grid == 0) return;
  A.c = c->n;
  A.carryOut = d_carry;
  A.epoch = ++h_epoch;
  A.tbase = h_ticket;
  h_ticket += grid;
  k_carry<MODE><<<grid, TPB>>>(A);
  CKLAUNCH();
}

/* ===================================================================== */
/*  CUDA 版で追加した関数                                                 */
/* ===================================================================== */

void mulprecInit(void) {
  int *p;
  CK(cudaSetDevice(0));
  CK(cudaHostAlloc((void **)&p, 4 * sizeof(int), cudaHostAllocMapped));
  h_res = p;
  CK(cudaHostGetDevicePointer((void **)&d_res, p, 0));
  CK(cudaMalloc(&d_carry, sizeof(int)));
  CK(cudaMalloc(&d_lo, KETA * sizeof(unsigned)));
  CK(cudaMalloc(&d_mid, KETA * sizeof(unsigned)));
  CK(cudaMalloc(&d_hi, KETA * sizeof(unsigned)));
  h_buf = (ll *)malloc(sizeof(ll) * KETA);
  if (h_buf == NULL) { fprintf(stderr, "malloc failed\n"); exit(1); }
}

void mulprecFinish(void) {
  CK(cudaDeviceSynchronize());
  for (ll *p : pool) cudaFree(p);
  pool.clear();
  cudaFreeHost((void *)h_res);
  cudaFree(d_carry);
  cudaFree(d_lo); cudaFree(d_mid); cudaFree(d_hi);
  free(h_buf);
}

void initNumber(struct NUMBER *a) {
  if (pool.empty()) {
    CK(cudaMalloc(&a->n, sizeof(ll) * KETA));
    CK(cudaMemset(a->n, 0, sizeof(ll) * KETA));
  } else { /* プールのバッファは全桁 0 にしてある */
    a->n = pool.back();
    pool.pop_back();
  }
  a->sign = 1;
  a->len = 0;
}

void freeNumber(struct NUMBER *a) {
  zeroTail(a, 0);
  pool.push_back(a->n);
  a->n = NULL;
  a->len = 0;
}

void setLimb(struct NUMBER *a, int i, long long int v) {
  k_set<<<nblocks(i + 1, 256), 256>>>(a->n, i, 1, v, 0, 0, 0, 0);
  CKLAUNCH();
  if (v != 0 && i + 1 > a->len) a->len = i + 1;
}

/* ===================================================================== */
/*  mulprec.c と同じ関数 (制御の流れは元のまま)                            */
/* ===================================================================== */

// a <- 0
void clearByZero(struct NUMBER *a) {
  zeroTail(a, 0);
  a->len = 0;

  setSign(a, 1);
}

// print a
void dispNumber(const struct NUMBER *a) {
  int isZero;

  CK(cudaMemcpy(h_buf, a->n, sizeof(ll) * KETA, cudaMemcpyDeviceToHost));

  if (a->sign == 1) {
    printf("+\n");
  }
  if (a->sign == -1) {
    printf("-\n");
  }

  isZero = 1;
  for (int i = KETA - 1; i >= 0; i--) {
    if (isZero && h_buf[i] == 0) {
      continue;
    }
    isZero = 0;
    printf(" %08lld", h_buf[i]);
  }
}

// b <- a
void copyNumber(const struct NUMBER *a, struct NUMBER *b) {
  if (a != b) {
    int zend = imax(a->len, b->len);
    if (zend > 0) {
      k_shift<<<nblocks(zend, 256), 256>>>(a->n, b->n, 0, 0, a->len, zend);
      CKLAUNCH();
    }
    b->len = a->len;
  }
  setSign(b, a->sign);
}

/**
 * b <- |a|
 */
void getAbs(const struct NUMBER *a, struct NUMBER *b) {
  copyNumber(a, b);
  setSign(b, 1);
}

/**
 * ゼロ判定
 *  0 ... a == 0
 * -1 ... a != 0
 */
int isZero(const struct NUMBER *a) {
  if (topExact(a) != 0) {
    return -1;
  }

  return 0;
}

/**
 * b <- a * 10^N
 *
 *  0 -> 正常
 * -1 -> overflow
 */
int mulBy10N(const struct NUMBER *a, struct NUMBER *b, int N) {
  clearByZero(b);

  /* 元のコードは上位桁から写しながら i >= KETA-N に非ゼロ桁があれば -1 を返す */
  int lim = imax(N, KETA - N);
  if (a->len > lim) {
    int g = topExact(a);
    if (g > lim) { /* overflow: 元のコードと同じく、検出位置より上の桁だけ書いて終了 */
      k_shift<<<nblocks(KETA, 256), 256>>>(a->n, b->n, N, g, KETA, KETA);
      CKLAUNCH();
      b->len = KETA;
      return -1;
    }
  }
  /* b->n[i] = a->n[i-N] (i >= N), b->n[0] = 0 */
  k_shift<<<nblocks(KETA, 256), 256>>>(a->n, b->n, N, imax(N, 1), KETA, KETA);
  CKLAUNCH();
  b->len = imin(KETA, a->len + imax(N, 0));
  b->sign = a->sign;

  return 0;
}

/**
 * b <- a / 10^N
 */
int divBy10N(const struct NUMBER *a, struct NUMBER *b, int N) {
  clearByZero(b);

  /* b->n[i] = a->n[i+N] (i < KETA-N), b->n[KETA-1] = 0 */
  k_shift<<<nblocks(KETA, 256), 256>>>(a->n, b->n, -N, 0, imin(KETA - N, KETA - 1), KETA);
  CKLAUNCH();
  b->len = imax(0, imin(KETA, a->len - N));
  b->sign = a->sign;

  return 0;
}

/**
 * a.sign <- s
 *
 * 0 -> 正常
 * -1 -> エラー
 */
int setSign(struct NUMBER *a, int s) {
  if (s == 1) {
    a->sign = 1;
    return 0;
  }
  if (s == -1) {
    a->sign = -1;
    return 0;
  }
  if (s != 1 && s != -1) return -1;

  return 0;
}

/**
 *  1 -> 正
 * -1 -> 負
 *  0 -> エラー
 */
int getSign(const struct NUMBER *a) {
  if (a->sign != 1 && a->sign != -1) return 0;
  return a->sign;
}

/**
 * a <- x
 *
 * 0 -> 正常
 * -1 -> overflow
 */
int setInt(struct NUMBER *a, long long int x) {
  ll v[3] = {0, 0, 0};
  int oldlen = a->len;
  /* clearByZero(a) は下の k_set で桁を書くときにまとめて行う */
  a->len = 0;
  setSign(a, 1);

  if (x < 0) {
    setSign(a, -1);
    x = -1 * x;
  }

  int i = 0;
  while (x != 0) {
    if (i > KETA - 1) return -1;
    v[i] = x % RADIX;
    x = (x - v[i]) / RADIX;
    i++;
  }
  int zend = imax(oldlen, i);
  if (zend > 0) {
    k_set<<<nblocks(zend, 256), 256>>>(a->n, 0, i, v[0], v[1], v[2], 0, zend);
    CKLAUNCH();
  }
  a->len = i;

  return 0;
}

int getDigit(const struct NUMBER *a) {
  int g = topExact(a);
  if (g > 0) {
    return g;
  }

  return 1;
}

/* |a| と |b| の比較 (1, 0, -1) */
static int magComp(const struct NUMBER *a, const struct NUMBER *b) {
  int n = imax(a->len, b->len);
  if (n == 0) return 0;
  k_magcomp<<<imin(RED_B, nblocks(n, RED_T)), RED_T>>>(a->n, b->n, n, d_res);
  CKLAUNCH();
  return readResult();
}

/**
 *  0 -> a == b
 *  1 -> a > b
 * -1 -> a < b
 */
int numComp(const struct NUMBER *a, const struct NUMBER *b) {
  if (a->sign == 1 && b->sign == -1) {
    return 1;
  }
  if (a->sign == -1 && b->sign == 1) {
    return -1;
  }

  if (a->sign == 1 && b->sign == 1) {
    return magComp(a, b);
  }

  if (a->sign == -1 && b->sign == -1) {
    return -magComp(a, b);
  }

  return 0;
}

/**
 * c <- a + b
 *
 *  0 -> 正常
 * -1 -> overflow
 */
int add(const struct NUMBER *a, const struct NUMBER *b, struct NUMBER *c) {
  // a=負、b=正
  if (getSign(a) == -1 && getSign(b) == 1) {
    struct NUMBER tmp;
    int r;
    clearByZero(c);
    initNumber(&tmp);
    getAbs(a, &tmp);
    r = sub(b, &tmp, c);
    freeNumber(&tmp);
    return r;
  }
  // a=正、b=負
  if (getSign(a) == 1 && getSign(b) == -1) {
    struct NUMBER tmp;
    int r;
    clearByZero(c);
    initNumber(&tmp);
    getAbs(b, &tmp);
    r = sub(a, &tmp, c);
    freeNumber(&tmp);
    return r;
  }
  /* 元のコードの clearByZero(c) に相当 (桁は下の計算で全部書き直す) */
  setSign(c, 1);
  // a=負、b=負
  if (getSign(a) == -1 && getSign(b) == -1) {
    setSign(c, -1);
  }

  /* sum = a[i] + b[i] + carry; c[i] = sum % RADIX; carry = sum / RADIX; を並列 scan で */
  int m = imax(a->len, b->len);
  CArgs A = {};
  A.a = a->n;
  A.b = b->n;
  A.n = imin(KETA, m + 1);
  launchCarry<M_ADD>(A, c);
  c->len = A.n;

  if (m >= KETA) { /* 最上位桁まで使っている可能性があるときだけ overflow を確認する */
    m = imax(topExact(a), topExact(b));
    if (m >= KETA) {
      int carry;
      CK(cudaMemcpy(&carry, d_carry, sizeof(int), cudaMemcpyDeviceToHost));
      if (carry > 0) return -1;
    }
  }

  return 0;
}

/**
 * c <- a - b
 *
 * 0 -> 正常
 * -1 -> overflow
 */
int sub(const struct NUMBER *a, const struct NUMBER *b, struct NUMBER *c) {
  struct NUMBER d, e;
  int r;

  r = 0;
  if (getSign(c) == 0) setSign(c, 1);

  // a=正、b=負
  if (getSign(a) == 1 && getSign(b) == -1) {
    initNumber(&d);
    getAbs(b, &d);
    setSign(c, 1);
    r = add(a, &d, c);
    freeNumber(&d);
    return r;
  }
  // a=負、b=正
  if (getSign(a) == -1 && getSign(b) == 1) {
    initNumber(&d);
    getAbs(a, &d);
    setSign(c, -1);
    r = add(&d, b, c);
    freeNumber(&d);
    return r;
  }
  // a=負、b=負
  if (getSign(a) == -1 && getSign(b) == -1) {
    initNumber(&d);
    initNumber(&e);
    getAbs(a, &d);
    getAbs(b, &e);
    r = sub(&e, &d, c);
    freeNumber(&d);
    freeNumber(&e);
    return r;
  }
  // a=正、b=正
  if (getSign(a) == 1 && getSign(b) == 1) {
    // a < bのとき
    // c = - (b - a)
    if (numComp(a, b) == -1) {
      setSign(c, -1);
      return sub(b, a, c);
    } else {
      /* 繰り下がり (borrow) 付きの引き算を並列 scan で (符号 c->sign は元のコード同様そのまま) */
      CArgs A = {};
      A.a = a->n;
      A.b = b->n;
      A.n = imax(a->len, b->len);
      launchCarry<M_SUB>(A, c);
      c->len = A.n;
    }
  }

  return r;
}

/**
 * c <- a * b
 *
 * 0 -> 正常, -1 -> オーバーフロー
 */
int multiple(const struct NUMBER *a, const struct NUMBER *b, struct NUMBER *c) {
  int la = a->len, lb = b->len;
  if ((ll)la * lb > (1LL << 22)) { /* 大きな掛け算では正確な桁数を求めて無駄な計算を省く */
    la = topExact(a);
    lb = topExact(b);
  }

  /* 元のコードの clearByZero(c) と筆算の二重ループに相当 */
  setSign(c, 1);
  CArgs A = {};
  if (la == 0 || lb == 0) {
    A.n = 0; /* c <- 0 */
    launchCarry<M_ADD>(A, c);
    c->len = 0;
  } else {
    /* 列和は a, b について対称なので、短い方を p にする */
    const ll *p = a->n, *q = b->n;
    int lp = la, lq = lb;
    if (lp > lq) {
      p = b->n; q = a->n;
      lp = lb; lq = la;
    }
    A.ncols = imin(KETA, la + lb - 1); /* 列和を求める列の数 */
    A.n = imin(KETA, la + lb);         /* 積の桁数 (KETA を超える分は元と同様に保持しない) */
    if (lp <= MULS_MAX) {
      A.a = p; A.la = lp;
      A.b = q; A.lb = lq;
      launchCarry<M_MULS>(A, c);
    } else {
      k_mul_cols<<<nblocks(A.ncols, MT), MT>>>(p, lp, q, lq, A.ncols, d_lo, d_mid, d_hi);
      CKLAUNCH();
      A.lo = d_lo; A.mid = d_mid; A.hi = d_hi;
      launchCarry<M_MULN>(A, c);
    }
    c->len = A.n;
  }

  if (setSign(c, (a->sign) * (b->sign)) == -1) return -1;

  return 0;
}

int inverse(const struct NUMBER *a, struct NUMBER *b, int N) {
  struct NUMBER x, y, h;
  struct NUMBER two;
  struct NUMBER tmp1;
  int ret = 0;

  initNumber(&x);
  initNumber(&y);
  initNumber(&h);
  initNumber(&two);
  initNumber(&tmp1);

  clearByZero(&x);
  clearByZero(&y);
  clearByZero(&h);
  clearByZero(&tmp1);
  int keta = getDigit(a);

  // 2*10^N
  setInt(&two, 2);
  if (mulBy10N(&two, &tmp1, N) == -1) { ret = -1; goto end; }
  copyNumber(&tmp1, &two);

  // x = 2 * 10^(N-keta)
  setInt(&tmp1, 2);
  if (mulBy10N(&tmp1, &x, N - keta) == -1) { ret = -1; goto end; }

  while (1) {
    copyNumber(&x, &y);
    // tmp1 = a * y
    if (multiple(a, &y, &tmp1) == -1) { ret = -1; goto end; }
    // h = 2 - a * y
    if (sub(&two, &tmp1, &h) == -1) { ret = -1; goto end; }
    // tmp2 = y * h
    if (multiple(&y, &h, &tmp1) == -1) { ret = -1; goto end; }
    divBy10N(&tmp1, &x, N);

    if (numComp(&x, &y) == 0) break;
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

/**
 * c <- a / b
 *
 *  0 ... 正常
 * -1 ... エラー
 * -2 ... div by zero
 */
int divideByInverse(const struct NUMBER *a, const struct NUMBER *b, struct NUMBER *c) {
  struct NUMBER ib;
  struct NUMBER tmp1, tmp2;
  int ret = 0;
  int N;

  if (isZero(b) == 0) return -2;

  initNumber(&ib);
  initNumber(&tmp1);
  initNumber(&tmp2);

  clearByZero(c);
  clearByZero(&ib);
  clearByZero(&tmp1);
  clearByZero(&tmp2);

  N = getDigit(a) + 1;
  if (inverse(b, &ib, N) == -1) { ret = -1; goto end; }
  if (multiple(a, &ib, &tmp1) == -1) { ret = -1; goto end; }
  if (divBy10N(&tmp1, &tmp2, N) == -1) { ret = -1; goto end; }

  if (increment(&tmp2, &tmp1) == -1) { ret = -1; goto end; }
  if (multiple(&tmp1, b, &tmp2) == -1) { ret = -1; goto end; }
  if (numComp(&tmp2, a) == 1) {
    decrement(&tmp1, c);
  } else {
    copyNumber(&tmp1, c);
  }

end:
  freeNumber(&ib);
  freeNumber(&tmp1);
  freeNumber(&tmp2);
  return ret;
}

int divideByOneDig(const struct NUMBER *a, const struct NUMBER *b, struct NUMBER *c) {
  /* 元のコード: 上の桁から h = (RADIX*h + a[i]) % B, c[i] = 商 の筆算。
     割る数 B = b->n[0] は GPU 上のものをカーネルが直接読む */
  DArgs A;
  A.a = a->n;
  A.bd = b->n;
  A.n = a->len; /* a の非ゼロ桁はこの範囲だけ (上の桁は商も余りも 0) */
  A.c = c->n;

  setSign(c, 1); /* clearByZero(c) 相当 */
  int grid = nblocks(imax(A.n, c->len), TILE);
  if (grid > 0) {
    A.epoch = ++h_epoch;
    A.tbase = h_ticket;
    h_ticket += grid;
    k_div<<<grid, TPB>>>(A);
    CKLAUNCH();
  }
  c->len = A.n;

  return 0;
}

int fourth_root(const struct NUMBER *a, struct NUMBER *b) {
  struct NUMBER x;
  struct NUMBER tmp1, tmp2, tmp3, tmp4, tmp5;
  struct NUMBER three, four;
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

  clearByZero(b);
  clearByZero(&x);
  clearByZero(&tmp3);
  clearByZero(&tmp4);
  clearByZero(&tmp5);
  setInt(&tmp1, 1);
  setInt(&tmp2, 2);
  setInt(&three, 3);
  setInt(&four, 4);

  if (isZero(a) == 0) { ret = 0; goto end; }
  if (getSign(a) == -1) { ret = -1; goto end; }
  if (numComp(a, &tmp1) == 0) {
    setLimb(b, 0, 1);
    ret = 0;
    goto end;
  }

  // x0
  setLimb(&x, PI / 4, 1);

  copyNumber(&x, &tmp1);
  copyNumber(&x, &tmp2);

  while (1) {
    rp_progress(-1, "Newton %d回目", ++iter);
    copyNumber(&tmp1, &tmp2);
    copyNumber(&x, &tmp1);

    // 3x
    multiple(&tmp1, &three, &tmp3);
    // N / x^3
    multiple(&tmp1, &tmp1, &tmp4);
    multiple(&tmp1, &tmp4, &tmp5);
    divideByInverse(a, &tmp5, &tmp4);
    //
    add(&tmp3, &tmp4, &tmp5);
    //
    divideByOneDig(&tmp5, &four, &x);

    if (numComp(&x, &tmp1) == 0) break;
    if (numComp(&x, &tmp2) == 0) {
      if (numComp(&x, &tmp1) == 1) copyNumber(&tmp1, &x);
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
  return ret;
}

/**
 * b <- a + 1
 *
 *  0 -> 正常
 * -1 -> オーバーフロー
 */
int increment(struct NUMBER *a, struct NUMBER *b) {
  copyNumber(a, b);
  k_increment<<<1, 1>>>(a->n, b->n, d_res);
  CKLAUNCH();
  b->len = imin(KETA, a->len + 1);
  if (readResult() == -1) return -1;

  return 0;
}

/**
 * b <- a - 1
 */
int decrement(struct NUMBER *a, struct NUMBER *b) {
  copyNumber(a, b);
  if (isZero(a) == 0) {
    setLimb(b, 0, 1);
    setSign(b, -1);
    return 0;
  }
  k_decrement<<<1, 1>>>(a->n, b->n);
  CKLAUNCH();

  return 0;
}

int piCheck(const struct NUMBER *a) {
  int cnt = 0;
  static int txt[KETA * 8];

  CK(cudaMemcpy(h_buf, a->n, sizeof(ll) * KETA, cudaMemcpyDeviceToHost));

  FILE *fp;
  fp = fopen("pi.txt", "r");
  if (fp == NULL) return -1;

  for (int i = 0; i < KETA * 8; i++) {
    int n = fgetc(fp);
    if (n == EOF) break;
    if (n >= '0' && n <= '9') txt[i] = n - '0';
  }
  fclose(fp);

  int piKeta = 2 * PI + 1;
  for (int i = 0; i < KETA; i++) {
    long long int tmp1 = h_buf[i];
    for (int j = 0; j < 8; j++) {
      int n = piKeta - (j + i * 8) - 1;
      if (n < 0) break;
      int tmp2 = tmp1 % 10;
      tmp1 = tmp1 / 10;
      if (txt[n] != tmp2) break;
      cnt++;
    }
  }

  return cnt;
}


/* a の絶対値を10進数字列にする (先頭の0は除く)。戻り値は malloc したもの */
char *toDigits(const struct NUMBER *a) {
  char *buf = (char *)malloc(KETA * RADIX_KETA + 2);
  int top = KETA - 1, pos = 0;
  if (buf == NULL) return NULL;
  CK(cudaMemcpy(h_buf, a->n, sizeof(ll) * KETA, cudaMemcpyDeviceToHost));
  while (top > 0 && h_buf[top] == 0) top--;
  pos += sprintf(buf + pos, "%lld", h_buf[top]);
  for (int i = top - 1; i >= 0; i--) {
    pos += sprintf(buf + pos, "%08lld", h_buf[i]);
  }
  return buf;
}
