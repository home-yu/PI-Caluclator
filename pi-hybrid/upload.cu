/* ホスト -> GPU の多倍長数コピー (pi-cuda の mulprec_cuda.cu に無い機能だけ追加) */
#include "upload.h"
#include <cstdio>
#include <cstdlib>

void uploadNumber(struct NUMBER *a, const long long *h) {
  int top = KETA;
  while(top > 0 && h[top - 1] == 0) top--;
  cudaError_t e = cudaMemcpy(a->n, h, sizeof(long long) * KETA, cudaMemcpyHostToDevice);
  if(e != cudaSuccess) {
    fprintf(stderr, "CUDA error: %s (%s:%d)\n", cudaGetErrorString(e), __FILE__, __LINE__);
    exit(1);
  }
  a->len = top; /* n[len..] は 0 */
  setSign(a, 1);
}
