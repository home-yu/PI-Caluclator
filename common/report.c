#include "report.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <unistd.h>

#define RP_CHECK_FILE "pi.txt"        /* 検算用 */
#define RP_OUT_FILE   "pi_digits.txt" /* 全桁の保存先 */
#define RP_SHOW       100             /* 画面に出す小数部の桁数 */
#define RP_BAR        30              /* 進捗バーの幅 */
#define RULE "============================================================"
#define LINE "------------------------------------------------------------"

static double t_begin, t_phase, t_draw;
static int ph_idx, ph_total, target_digits;
static char ph_name[64];
static int bar_shown;

static double now(void) {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return (double)tv.tv_sec + tv.tv_usec * 1e-6;
}

/* 1234567 -> "1,234,567" */
static const char *comma(long long v, char *buf) {
  char tmp[32];
  int len = snprintf(tmp, sizeof tmp, "%lld", v), j = 0;
  for (int i = 0; i < len; i++) {
    if (i > 0 && (len - i) % 3 == 0) buf[j++] = ',';
    buf[j++] = tmp[i];
  }
  buf[j] = '\0';
  return buf;
}

/* 表示幅で左寄せ (ASCII・2バイト文字=1, 3バイト以上=2 として数える) */
static void put_padded(FILE *fp, const char *s, int width) {
  int w = 0;
  for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
    if (*p < 0x80) w += 1;
    else if (*p >= 0xF0) w += 2;
    else if (*p >= 0xE0) w += 2;
    else if (*p >= 0xC0) w += 1;
  }
  fputs(s, fp);
  for (; w < width; w++) fputc(' ', fp);
}

static void clear_bar(void) {
  if (bar_shown) {
    fprintf(stderr, "\r\033[K");
    fflush(stderr);
    bar_shown = 0;
  }
}

void rp_begin(const char *method, int digits) {
  char b[32];
  t_begin = now();
  target_digits = digits;
  printf("%s\n", RULE);
  printf(" 円周率計算 : %s\n", method);
  printf(" 目標桁数   : %s 桁\n", comma(digits, b));
  printf("%s\n", RULE);
  fflush(stdout);
}

void rp_phase(int idx, int total, const char *name) {
  ph_idx = idx;
  ph_total = total;
  snprintf(ph_name, sizeof ph_name, "%s", name);
  t_phase = now();
  t_draw = 0;
  rp_progress(-1, "");
}

void rp_progress(double frac, const char *fmt, ...) {
  if (!isatty(STDERR_FILENO)) return;
  double t = now();
  if (t - t_draw < 0.1) return; /* 描画は 0.1 秒ごと */
  t_draw = t;

  char detail[96];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(detail, sizeof detail, fmt, ap);
  va_end(ap);

  fprintf(stderr, "\r\033[K[%d/%d] %s ", ph_idx, ph_total, ph_name);
  if (frac >= 0) {
    if (frac > 1) frac = 1;
    int fill = (int)(frac * RP_BAR);
    fputc('[', stderr);
    for (int i = 0; i < RP_BAR; i++) fputc(i < fill ? '#' : '.', stderr);
    fprintf(stderr, "] %5.1f%% ", frac * 100);
  }
  fprintf(stderr, "%s  %.1f秒", detail, t - t_phase);
  fflush(stderr);
  bar_shown = 1;
}

void rp_done(const char *fmt, ...) {
  char detail[96];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(detail, sizeof detail, fmt, ap);
  va_end(ap);

  clear_bar();
  printf("[%d/%d] ", ph_idx, ph_total);
  put_padded(stdout, ph_name, 12);
  printf(" 完了  ");
  put_padded(stdout, detail, 22);
  printf(" %10.3f 秒\n", now() - t_phase);
  fflush(stdout);
}

/* pi.txt と先頭から何桁一致するか (-1: ファイルなし) */
static long long check_digits(const char *digits) {
  FILE *fp = fopen(RP_CHECK_FILE, "r");
  if (fp == NULL) return -1;
  long long cnt = 0;
  int c;
  while (digits[cnt] != '\0' && (c = fgetc(fp)) != EOF) {
    if (c < '0' || c > '9') continue;
    if (c != digits[cnt]) break;
    cnt++;
  }
  fclose(fp);
  return cnt;
}

/* "3." + 小数部を 10 桁区切り・1 行 50 桁で出力 */
static void write_digits(FILE *fp, const char *digits, long long limit) {
  long long frac = (long long)strlen(digits) - 1;
  if (limit >= 0 && frac > limit) frac = limit;
  fprintf(fp, "  %c.\n", digits[0]);
  for (long long i = 0; i < frac; i++) {
    if (i % 50 == 0) fprintf(fp, "    ");
    fputc(digits[1 + i], fp);
    if ((i + 1) % 50 == 0 || i + 1 == frac)
      fprintf(fp, "  : %lld\n", i + 1);
    else if ((i + 1) % 10 == 0)
      fputc(' ', fp);
  }
}

void rp_result(const char *digits) {
  char b1[32], b2[32];
  long long len = (long long)strlen(digits);
  long long match = check_digits(digits);
  double total = now() - t_begin;

  clear_bar();
  printf("%s\n", LINE);
  printf(" 結果 (小数点以下 先頭 %d 桁)\n", RP_SHOW);
  write_digits(stdout, digits, RP_SHOW);

  FILE *fp = fopen(RP_OUT_FILE, "w");
  if (fp != NULL) {
    write_digits(fp, digits, -1);
    fclose(fp);
  }

  printf("%s\n", LINE);
  printf(" 計算桁数   : %s 桁\n", comma(len, b1));
  if (match < 0)
    printf(" 検算       : %s が見つからないため省略\n", RP_CHECK_FILE);
  else
    printf(" 検算       : %s / %s 桁一致  %s\n", comma(match, b1),
           comma(target_digits, b2), match >= target_digits ? "[OK]" : "[NG]");
  printf(" 全桁       : %s\n", fp != NULL ? RP_OUT_FILE : "(保存失敗)");
  printf(" 所要時間   : %.3f 秒\n", total);
  printf("%s\n", RULE);
  fflush(stdout);
}
