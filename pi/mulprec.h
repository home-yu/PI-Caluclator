#define RADIX 100000000
#define RADIX_KETA 8

/* -DPI=... でサイズを変えられる (既定: PI=50000, 10万桁) */
#ifndef PI
#define PI 50000
#endif
#ifndef KETA
#define KETA (PI * 5 / 4 + 5) /* PI=50000 のとき 62505 */
#endif

struct NUMBER
{
  long long int n[KETA]; // 各桁の値
  int sign; // 符号
};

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
int divideByInverse(const struct NUMBER *a, const struct NUMBER *b,struct NUMBER *c);
int divideByOneDig(const struct NUMBER *a, const struct NUMBER *b, struct NUMBER *c);
int piCheck(const struct NUMBER *a);
char *toDigits(const struct NUMBER *a); // 10進数字列 (malloc, 要free)
