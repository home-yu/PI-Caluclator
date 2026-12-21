/*
 * mulprec.h の CUDA 版。
 * 関数の仕様・アルゴリズムは mulprec.c と同一で、各関数内部の「桁ごとのループ」だけを
 * GPU で並列に実行する。多倍長数の本体 (n[]) は GPU メモリ上に常駐させる。
 */
#ifndef MULPREC_CUDA_H
#define MULPREC_CUDA_H

#define RADIX 100000000
#define RADIX_KETA 8

/* -DPI=... でサイズを変えられるようにしている (既定値は mulprec.h と同じ) */
#ifndef PI
#define PI 50000
#endif
#ifndef KETA
#define KETA (PI * 5 / 4 + 5) /* PI=50000 のとき 62505 */
#endif

struct NUMBER
{
  long long int *n; // 各桁の値 (GPU メモリ上, KETA 要素)
  int sign;         // 符号
  int len;          // 実装用: 非ゼロ桁がありうる範囲の上限 (n[len..KETA-1] は必ず 0)
};

#ifdef __cplusplus
extern "C" {
#endif

/* CUDA 版で追加した関数 */
void mulprecInit(void);                                // GPU の初期化
void mulprecFinish(void);                              // 後始末
void initNumber(struct NUMBER *a);                     // GPU メモリ確保 (a <- 0)
void freeNumber(struct NUMBER *a);                     // GPU メモリ解放
void setLimb(struct NUMBER *a, int i, long long int v); // a->n[i] = v に相当

/* mulprec.h と同じ関数 */
void clearByZero(struct NUMBER *a);
void dispNumber(const struct NUMBER *a);
void copyNumber(const struct NUMBER *a, struct NUMBER *b);
void getAbs(const struct NUMBER *a, struct NUMBER *b);
int isZero(const struct NUMBER *a);
int mulBy10N(const struct NUMBER *a, struct NUMBER *b, int N);
int divBy10N(const struct NUMBER *a, struct NUMBER *b, int N);
int setInt(struct NUMBER *a, long long int x);
int setSign(struct NUMBER *a, int s);
int getSign(const struct NUMBER *a);
int getDigit(const struct NUMBER *a);
int numComp(const struct NUMBER *a, const struct NUMBER *b);
int add(const struct NUMBER *a, const struct NUMBER *b, struct NUMBER *c);
int sub(const struct NUMBER *a, const struct NUMBER *b, struct NUMBER *c);
int multiple(const struct NUMBER *a, const struct NUMBER *b, struct NUMBER *c);
int fourth_root(const struct NUMBER *a, struct NUMBER *b);
int increment(struct NUMBER *a, struct NUMBER *b);
int decrement(struct NUMBER *a, struct NUMBER *b);
int inverse(const struct NUMBER *a, struct NUMBER *b, int N);
int divideByInverse(const struct NUMBER *a, const struct NUMBER *b, struct NUMBER *c);
int divideByOneDig(const struct NUMBER *a, const struct NUMBER *b, struct NUMBER *c);
int piCheck(const struct NUMBER *a);
char *toDigits(const struct NUMBER *a); // 10進数字列 (malloc, 要free)

#ifdef __cplusplus
}
#endif

#endif
