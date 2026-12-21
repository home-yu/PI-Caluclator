/*
 * 全方法共通の出力 (進捗表示・結果表示)。
 *
 *   rp_begin()    : ヘッダ (方法名・桁数)
 *   rp_phase()    : フェーズ開始
 *   rp_progress() : フェーズ中の進捗バー (端末のときだけ stderr に上書き表示)
 *   rp_done()     : フェーズ完了行 (経過時間つき)
 *   rp_result()   : 結果 (先頭桁・検算・所要時間)。全桁はファイルに保存
 *
 * 進捗バー以外はすべて stdout に出るので、`./xxx.out > result.txt` でも結果が残る。
 */
#ifndef REPORT_H
#define REPORT_H

#ifdef __cplusplus
extern "C" {
#endif

void rp_begin(const char *method, int digits);
void rp_phase(int idx, int total, const char *name);
/* frac: 0.0〜1.0 (負なら割合不明 → バーなしで経過時間と detail のみ) */
void rp_progress(double frac, const char *fmt, ...);
void rp_done(const char *fmt, ...);
/* digits: 先頭の "3" を含む10進数字列 ("31415...") */
void rp_result(const char *digits);

#ifdef __cplusplus
}
#endif

#endif
