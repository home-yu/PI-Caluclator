#include "mulprec.h"
#include "report.h"
#include<stdio.h>
#include<stdlib.h>


// a <- 0
void clearByZero(struct NUMBER *a) {
  for(int i=0; i<KETA; i++) {
    a->n[i] = 0;
  }

  setSign(a, 1);
}


// print a
void dispNumber(const struct NUMBER *a) {
  int isZero;

  if(a->sign == 1) {
    printf("+\n");
  }
  if(a->sign == -1) {
    printf("-\n");
  }

  isZero = 1;
  for(int i=KETA-1; i>=0; i--) {
    if(isZero && a->n[i] == 0) {
      continue;
    }
    isZero = 0;
    printf(" %08lld", a->n[i]);
  }
}


// b <- a
void copyNumber(const struct NUMBER *a, struct NUMBER *b) {
  for(int i=0; i<KETA; i++) {
    b->n[i] = a->n[i];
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
 * 
 */
int isZero(const struct NUMBER *a) {
  for(int i=0; i<KETA; i++) {
    if(a->n[i] != 0) {
      return -1;
    }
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

  for(int i = KETA-1; i >= N; i--) {
    if(i >= KETA - N && a->n[i] != 0) return -1;
    if(a->n[i-N] != 0) {
      b->n[i] = a->n[i-N];
    }
  }
  b->n[0] = 0;
  b->sign = a->sign;

  return 0;
}


/**
 * b <- a / 10^N
 * 
 */
int divBy10N(const struct NUMBER *a, struct NUMBER *b, int N) {
  clearByZero(b);

  for(int i = 0; i < KETA-N; i++) {
    if(a->n[i+N] != 0) {
      b->n[i] = a->n[i+N];
    }
  }
  b->n[KETA-1] = 0;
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
  if(s == 1) {
    a->sign = 1;
    return 0;
  }
  if(s == -1) {
    a->sign = -1;
    return 0;
  }
  if(s != 1 && s != -1) return -1;

  return 0;
}


/**
 *  1 -> 正
 * -1 -> 負
 *  0 -> エラー
 */
int getSign(const struct NUMBER *a) {
  if(a->sign != 1 && a->sign != -1) return 0;
  return a->sign;
}


/**
 * 
 * a <- x
 * 
 * 0 -> 正常
 * -1 -> overflow
 */
int setInt(struct NUMBER *a, long long int x) {
  clearByZero(a);

  if(x < 0) {
    setSign(a, -1);
    x = -1 * x;
  }

  int i = 0;
  while(x != 0) {
    if(i > KETA-1) return -1;
    a->n[i] = x % RADIX;
    x = (x - a->n[i]) / RADIX;
    i++;
  }

  return 0;
}


int getDigit(const struct NUMBER *a) {
  for(int i=KETA; i>0; i--) {
    if(a->n[i-1] != 0) {
      return i;
    }
  }

  return 1;
}


/**
 *  0 -> a == b
 *  1 -> a > b
 * -1 -> a < b
 */
int numComp(const struct NUMBER *a, const struct NUMBER *b) {
  if(a->sign == 1 && b->sign == -1) {
    return 1;
  }
  if(a->sign == -1 && b->sign == 1) {
    return -1;
  }

  if(a->sign == 1 && b->sign == 1) {
    for(int i = KETA-1; i >= 0; i--) {
      if(a->n[i] > b->n[i]) {
        return 1;
      }
      if(a->n[i] < b->n[i]) {
        return -1;
      }
    }
  }

  if(a->sign == -1 && b->sign == -1) {
    for(int i = KETA-1; i >= 0; i--) {
      if(a->n[i] > b->n[i]) {
        return -1;
      }
      if(a->n[i] < b->n[i]) {
        return 1;
      }
    }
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
  long long int carry, sum;

  clearByZero(c);
  carry = 0;

  // a=負、b=正
  if(getSign(a) == -1 && getSign(b) == 1) {
    struct NUMBER tmp;
    getAbs(a, &tmp);
    return sub(b, &tmp, c);
  }
  // a=正、b=負
  if(getSign(a) == 1 && getSign(b) == -1) {
    struct NUMBER tmp;
    getAbs(b, &tmp);
    return sub(a, &tmp, c);
  }
  // a=負、b=負
  if(getSign(a) == -1 && getSign(b) == -1) {
    setSign(c, -1);
  }

  for(int i = 0; i < KETA; i++) {
    sum = a->n[i] + b->n[i] + carry;
    c->n[i] = sum % RADIX;
    carry = sum / RADIX;
  }
  if(carry > 0) return -1;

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
  long long int borrow, h, r;

  r = 0;
  if(getSign(c) == 0) setSign(c, 1);

  // a=正、b=負
  if(getSign(a) == 1 && getSign(b) == -1) {
    getAbs(b, &d);
    setSign(c, 1);
    return add(a, &d, c);
  }
  // a=負、b=正
  if(getSign(a) == -1 && getSign(b) == 1) {
    getAbs(a, &d);
    setSign(c, -1);
    return add(&d, b, c);
  }
  // a=負、b=負
  if(getSign(a) == -1 && getSign(b) == -1) {
    getAbs(a, &d);
    getAbs(b, &e);
    return sub(&e, &d, c);
  }
  // a=正、b=正
  if(getSign(a) == 1 && getSign(b) == 1) {
    // a < bのとき
    // c = - (b - a)
    if(numComp(a, b) == -1) {
      setSign(c, -1);
      return sub(b, a, c);
    }
    else {
      h = 0;
      borrow = 0;
      for(int i=0; i<KETA; i++) {
        if((a->n[i] - h) < b->n[i]) {
          borrow = RADIX;
        }
        c->n[i] = (borrow + a->n[i] - h) - b->n[i];
        h = 0;
        if(borrow == RADIX) h = 1;
        borrow = 0;
      }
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
  clearByZero(c);

  int a_keta = getDigit(a);
  int b_keta = getDigit(b);

  for(int i = 0; i < b_keta; i++) {
    if(b->n[i] == 0) continue;
    for(int j = 0; j < a_keta; j++) {
      if(a->n[j] == 0) continue;

      c->n[i+j] += a->n[j] * b->n[i];
      if(c->n[i+j]  >= RADIX) {
        c->n[i+j+1] += c->n[i+j] / RADIX;
        c->n[i+j] = c->n[i+j] % RADIX;
      }
    }
  }

  if(setSign(c, (a->sign) * (b->sign)) == -1) return -1;
  
  return 0;
}

int inverse(const struct NUMBER *a, struct NUMBER *b, int N) {
  struct NUMBER x, y, h;
  struct NUMBER two;
  struct NUMBER tmp1;

  clearByZero(&x);
  clearByZero(&y);
  clearByZero(&h);
  clearByZero(&tmp1);
  int keta = getDigit(a);
  
  // 2*10^N
  setInt(&two, 2);
  if(mulBy10N(&two, &tmp1, N) == -1) return -1;
  copyNumber(&tmp1, &two);

  // x = 2 * 10^(N-keta)
  setInt(&tmp1, 2);
  if(mulBy10N(&tmp1, &x, N - keta) == -1) return -1;

  while (1) {
    copyNumber(&x, &y);
    // tmp1 = a * y
    if(multiple(a, &y, &tmp1) == -1) return -1;
    // h = 2 - a * y
    if(sub(&two, &tmp1, &h) == -1) return -1;
    // tmp2 = y * h
    if(multiple(&y, &h, &tmp1) == -1) return -1;
    divBy10N(&tmp1, &x, N);

    if(numComp(&x, &y) == 0) break;
  }

  copyNumber(&x, b);
  return 0;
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

  if(isZero(b) == 0) return -2;

  clearByZero(c);
  clearByZero(&ib);
  clearByZero(&tmp1);
  clearByZero(&tmp2);

  int N = getDigit(a) + 1;
  if(inverse(b, &ib, N) == -1) return -1;
  if(multiple(a, &ib, &tmp1) == -1) return -1;
  if(divBy10N(&tmp1, &tmp2, N) == -1) return -1;

  if(increment(&tmp2, &tmp1) == -1) return -1;
  if(multiple(&tmp1, b, &tmp2) == -1) return -1;
  if(numComp(&tmp2, a) == 1) {
    decrement(&tmp1, c);
  }
  else {
    copyNumber(&tmp1, c);
  }
  return 0;
}

int divideByOneDig(const struct NUMBER *a, const struct NUMBER *b, struct NUMBER *c) {
  long long int tmp;
  long long int tmpB = b->n[0];
  long long int h = 0;
  int keta = getDigit(a) - 1;

  clearByZero(c);

  for(int i = keta; i >= 0; i--) {
    tmp = RADIX * h + a->n[i];
    h = tmp % tmpB;
    c->n[i] = (tmp - h) / tmpB;
  }

  return 0;
}


int fourth_root(const struct NUMBER *a, struct NUMBER *b) {
  struct NUMBER x;
  struct NUMBER tmp1, tmp2, tmp3, tmp4, tmp5;
  struct NUMBER three, four;

  clearByZero(b);
  clearByZero(&x);
  clearByZero(&tmp3);
  clearByZero(&tmp4);
  clearByZero(&tmp5);
  setInt(&tmp1, 1);
  setInt(&tmp2, 2);
  setInt(&three, 3);
  setInt(&four, 4);

  if(isZero(a) == 0) return 0;
  if(getSign(a) == -1) return -1;
  if(numComp(a, &tmp1) == 0) {
    b->n[0] = 1;
    return 0;
  }

  // x0
  x.n[PI/4] = 1;

  copyNumber(&x, &tmp1);
  copyNumber(&x, &tmp2);

  int iter = 0;
  while(1) {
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

    if(numComp(&x, &tmp1) == 0) break;
    if(numComp(&x, &tmp2) == 0) {
      if(numComp(&x, &tmp1) == 1) copyNumber(&tmp1, &x);
      break;
    }
  }

  copyNumber(&x, b);
  
  return 0;
}


/**
 * b <- a + 1
 * 
 *  0 -> 正常
 * -1 -> オーバーフロー
 */
int increment(struct NUMBER *a, struct NUMBER *b) {
  long long int tmp;

  copyNumber(a, b);
  for(int i=0; i<KETA; i++) {
    tmp = a->n[i] + 1;
    b->n[i] = tmp % RADIX;
    if(tmp / RADIX == 0) break;
  }
  if(tmp / RADIX > 0) return -1;

  return 0;
}

/**
 * b <- a - 1
 * 
 */
int decrement(struct NUMBER *a, struct NUMBER *b) {
  copyNumber(a, b);
  if(isZero(a) == 0) {
    b->n[0] = 1;
    setSign(b, -1);
    return 0;
  }
  for(int i=0; i<KETA; i++) {
    if(b->n[i] != 0) {
      b->n[i] = a->n[i] - 1;
      break;
    }
    b->n[i] = RADIX - 1;
  }

  return 0;
}


int piCheck(const struct NUMBER *a) {
  int cnt = 0;
  int txt[KETA*8];

  FILE *fp;
  fp = fopen("pi.txt", "r");
  if(fp == NULL) return -1;

  for(int i = 0; i < KETA * 8; i++) {
    int n = fgetc(fp);
    if(n == EOF) break;
    if(n >= '0' && n <= '9') txt[i] = n - '0';
  }
  fclose(fp);

  int piKeta = 2 * PI + 1;
  for(int i = 0; i < KETA; i++) {
    long long int tmp1 = a->n[i];
    for(int j = 0; j < 8; j++) {
      int n = piKeta - (j + i * 8) - 1;
      if(n < 0) break;
      int tmp2 = tmp1 % 10;
      tmp1 = tmp1 / 10;
      if(txt[n] != tmp2) break;
      cnt++;
    }
  }

  return cnt;
}

/* a の絶対値を10進数字列にする (先頭の0は除く)。戻り値は malloc したもの */
char *toDigits(const struct NUMBER *a) {
  char *buf = malloc(KETA * RADIX_KETA + 2);
  int top = KETA - 1, pos = 0;
  if(buf == NULL) return NULL;
  while(top > 0 && a->n[top] == 0) top--;
  pos += sprintf(buf + pos, "%lld", a->n[top]);
  for(int i = top - 1; i >= 0; i--) {
    pos += sprintf(buf + pos, "%08lld", a->n[i]);
  }
  return buf;
}
