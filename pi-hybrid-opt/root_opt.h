/* 4乗根の GPU 版 (root_opt.c) */
#ifndef ROOT_OPT_H
#define ROOT_OPT_H

#include "mulprec_cuda.h"

#ifdef __cplusplus
extern "C" {
#endif

/* b <- a の 4乗根 (fourth_root と同じ Newton 法。初期値の取り方だけ違う) */
int fourthRootOpt(const struct NUMBER *a, struct NUMBER *b);

#ifdef __cplusplus
}
#endif

#endif
