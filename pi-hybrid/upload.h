/* ホスト -> GPU の多倍長数コピー (upload.cu) */
#ifndef UPLOAD_H
#define UPLOAD_H

#include "mulprec_cuda.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ホストの桁配列 h[KETA] を GPU 上の多倍長数 a にコピーする (符号は正) */
void uploadNumber(struct NUMBER *a, const long long *h);

#ifdef __cplusplus
}
#endif

#endif
