# PI-Calculator

円周率を C 言語でいろいろな方法で求めるプログラム集。
全方法でビルド方法・出力形式を揃えてあり、同じコマンドで実行・比較できる。

## 方法一覧

| ディレクトリ | 内容 | 必要なもの |
|---|---|---|
| [`pi/`](pi/) | 基の方法。CPU で逐次計算 | gcc |
| [`pi-cuda/`](pi-cuda/) | `pi/` と同じアルゴリズムで、多倍長演算の内部を CUDA で並列化 ([詳細](pi-cuda/README.md)) | nvcc, NVIDIA GPU |
| [`pi-hybrid/`](pi-hybrid/) | Σ計算は CPU (`pi` と同じ処理)、π^4計算・4乗根は GPU (`pi-cuda` と同じ処理) ([詳細](pi-hybrid/README.md)) | nvcc, NVIDIA GPU |
| [`pi-hybrid-opt/`](pi-hybrid-opt/) | `pi-hybrid` の改良版 (アルゴリズムは同じ)。Σ計算の割り算・繰り上がりをまとめ、4乗根の初期値を改善 ([詳細](pi-hybrid-opt/README.md)) | nvcc, NVIDIA GPU |

## クイックスタート

```bash
make                    # 全方法をビルド (10万桁)
make run M=pi           # CPU 版を実行
make compare PI=8000    # 全方法を tmux で左右に並べて同時実行 (約1.6万桁)
make compare M="pi pi-hybrid" PI=8000   # 選んだ方法だけを並べて実行
```

## アルゴリズム

次の級数で π⁴ を求め、Newton 法で 4 乗根をとる。

$$
\sum_{n=1}^{\infty} \frac{1}{n^4 \binom{2n}{n}} = \frac{17\pi^4}{3240}
\quad\Longrightarrow\quad
\pi = \sqrt[4]{\frac{3240}{17} \sum_{n=1}^{\infty} \frac{1}{n^4 \binom{2n}{n}}}
$$

1. **Σ計算**: $b_n = 1/\binom{2n}{n}$ を漸化式 $b_{n+1} = b_n \cdot \dfrac{n+1}{4n+2}$ で更新し、$b_n / n^4$ を足していく。項は 1 つごとに約 1/4 になるので、項数は約 `PI × 13.3` (0 になったら終了)
2. **π⁴計算**: Σ × 3240 / 17
3. **4乗根**: Newton 法 $x \leftarrow \dfrac{3x + N/x^3}{4}$ (割り算は逆数を Newton 法で求めて掛ける)

多倍長数は 1 要素 8 桁 (`RADIX = 10^8`) の固定小数点 (`mulprec.c`)。

## ビルド・実行

ルートでも各ディレクトリの中でも同じコマンドが使える (共通設定: `common/common.mk`)。

| コマンド | 内容 |
|---|---|
| `make` | ビルド (既定: `PI=50000`) |
| `make PI=1000` | 桁数を指定してビルド。`PI` を変えると自動で再ビルド |
| `make run` | ビルドして実行 (ルートでは `make run M=pi` のように方法を指定) |
| `make compare` | 全方法を tmux で左右に並べて同時実行 (ルートのみ)。`M="pi pi-cuda"` で方法を選べる |
| `make clean` | 生成物を削除 |

`PI` と桁数の関係:

| `PI` | 計算桁数 (`2×PI+1`) | 内部の多倍長サイズ `KETA` |
|---:|---:|---:|
| 1000 | 2,001 | 1,255 |
| 8000 | 16,001 | 10,005 |
| 50000 (既定) | 100,001 | 62,505 |

`make compare` の操作: 計算の中断は `Ctrl-c`、tmux から抜けるには `Ctrl-b` → `d`。

## 出力

全方法共通 (`common/report.{h,c}`)。実行中は進捗バーを表示し (端末のときだけ, stderr)、終了後に結果をまとめて表示する (stdout)。

```
============================================================
 円周率計算 : pi (CPU)
 目標桁数   : 2,001 桁
============================================================
[1/3] Σ計算        完了  13262 項                    0.565 秒
[2/3] π^4計算      完了                              0.000 秒
[3/3] 4乗根        完了  Newton法                    1.199 秒
------------------------------------------------------------
 結果 (小数点以下 先頭 100 桁)
  3.
    1415926535 8979323846 2643383279 5028841971 6939937510  : 50
    5820974944 5923078164 0628620899 8628034825 3421170679  : 100
------------------------------------------------------------
 計算桁数   : 2,001 桁
 検算       : 2,001 / 2,001 桁一致  [OK]
 全桁       : pi_digits.txt
 所要時間   : 1.765 秒
============================================================
```

- **検算**: 実行ディレクトリの `pi.txt` (10万桁) と先頭から何桁一致するか
- **全桁**: 実行ディレクトリの `pi_digits.txt` に保存 (10 桁区切り・1 行 50 桁)
- 進捗バーは stderr なので、`./pi.out > result.txt` でファイルには結果だけが残る

## ディレクトリ構成

```
.
├── Makefile          全方法のビルド・実行・比較
├── common/
│   ├── common.mk     共通のビルド設定 (各方法の Makefile が include)
│   ├── report.{h,c}  共通の出力 (進捗・結果・検算)
│   └── compare.sh    make compare 用 (tmux で並べて実行)
├── pi/               基の方法 (CPU)
│   ├── pi.c          メイン
│   ├── mulprec.{h,c} 多倍長演算
│   └── pi.txt        検算用の円周率 10 万桁
├── pi-cuda/          CUDA 版 (pi.txt は ../pi/pi.txt へのリンク)
├── pi-hybrid/        ハイブリッド版 (Σ は CPU、4乗根は GPU。../pi と ../pi-cuda のコードを使う)
└── pi-hybrid-opt/    pi-hybrid の改良版 (アルゴリズムは同じ)
```

## 新しい方法の追加

1. 新しいディレクトリを作る (`pi/` は基の方法なので編集しない)
2. `Makefile` は `TARGET` と `COMMON` を決めて `common.mk` を include し、`$(TARGET)` のルールだけ書く

   ```make
   TARGET = pi_xxx.out
   COMMON = ../common
   include $(COMMON)/common.mk

   $(TARGET): pi_xxx.c $(COMMON_DEPS)
   	$(CC) $(CFLAGS) -o $@ pi_xxx.c $(REPORT)
   ```

3. 出力は `report.h` の関数を使う

   ```c
   rp_begin("pi-xxx", 2 * PI + 1);           // ヘッダ
   rp_phase(1, 3, "Σ計算");                  // フェーズ開始
   rp_progress(n / nest, "%lld項", n);       // 進捗 (割合が不明なら負の値)
   rp_done("%lld 項", n);                    // フェーズ完了
   rp_result(digits);                        // 結果 ("31415..." の数字列)
   ```

4. 検算用に `pi.txt` へのリンクを置く: `ln -s ../pi/pi.txt pi.txt`

ディレクトリに `Makefile` があれば、ルートの `make` / `make compare` に自動で含まれる。

## プロファイル (gprof)

```bash
cd pi
make gprof F=pi.c   # -pg 付きで gp.out をビルド
./gp.out            # gmon.out が出力される
gprof gp.out
```

## 参考

- 円周率の値 (検算用): https://www.tstcl.jp/randd/constants/pi/
