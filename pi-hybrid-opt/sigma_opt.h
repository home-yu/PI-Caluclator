/* Σ計算の CPU 版 (sigma_opt.c) */
#ifndef SIGMA_OPT_H
#define SIGMA_OPT_H

#ifdef __cplusplus
extern "C" {
#endif

/* pi.c と同じ方法で Σ を求め、桁 (RADIX 進, KETA 個) を sigma_out に書く。戻り値は項数 */
long long sigmaOpt(long long *sigma_out);

#ifdef __cplusplus
}
#endif

#endif
