# pi-cuda

`../pi/` (pi.c + mulprec.c) と同じアルゴリズムのまま、多倍長演算の各関数の内部 (桁ごとのループ) を CUDA で並列化したもの。
計算結果は元のプログラムとビット単位で一致する。

- `mulprec_cuda.h / mulprec_cuda.cu`: mulprec の CUDA 版 (関数名・仕様・制御の流れは同じ。多倍長数は GPU メモリ上に置く)
  - add / sub / multiple の繰り上がり: 「繰り上がりの写像」を合成する並列 prefix scan
  - divideByOneDig の余りの伝搬: 一次写像 (x -> R*x + a mod d) を合成する並列 scan
  - multiple: 筆算の列和を GPU スレッドごとに計算
- `pi_cuda.c`: pi.c と同じ手順。`initNumber` / `freeNumber` と `setLimb` (桁への直接代入の代わり) を追加しただけ
- 出力は `../common/report.c` (全方法共通)
- `pi.txt`: 検算用 (`../pi/pi.txt` へのシンボリックリンク)

## build / run
全方法共通 (ルートの README 参照)。CUDA 版だけの追加オプション:
```bash
make CUDAARCH=sm_86   # GTX 1650 (sm_75) 以外の GPU
```

## 計測 (GTX 1650, WSL2)
| 桁数 | 元の CPU 版 | CUDA 版 |
|---:|---:|---:|
| 1.6万 (PI=8000) | 172 秒 | 38 秒 |
| 3.2万 (PI=16000) | 746 秒 | 74 秒 |
| 10万 (PI=50000) | 約2時間 (推定) | 314 秒 |

小さい桁数では、カーネル起動のコスト (WSL2 で 1回 15〜20µs) のため CPU 版の方が速い。
