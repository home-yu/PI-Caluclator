# pi-hybrid

CPU と GPU を使い分けるハイブリッド版。アルゴリズムは `../pi/` と同じで、計算結果は元のプログラムとビット単位で一致する。

| フェーズ | 担当 | 理由 |
|---|---|---|
| Σ計算 | CPU (1スレッド) | 1項ごとの処理は線形で小さく、項数は数十万。GPU だと項ごとのカーネル起動・同期のコストが大きい |
| π^4計算・4乗根 | GPU | O(KETA²) の掛け算が中心なので GPU が速い |

- `sigma_cpu.{h,c}`: Σ計算の CPU 版。`pi` との比較のため、`../pi/mulprec.c` と `pi.c` の Σ ループをそのまま使う
  - `mulprec.c` は GPU 版と関数名が同じなので、マクロで `cpu_` 付きの名前にしてから `#include` している (中身は変えていない)
- `upload.{h,cu}`: CPU で求めた Σ を GPU の多倍長数にコピー
- `pi_hybrid.c`: メイン。π^4計算以降は `pi-cuda` と同じ手順
- GPU 側の多倍長演算は `../pi-cuda/mulprec_cuda.cu` をそのまま使う (コピーしていない)
- `pi.txt`: 検算用 (`../pi/pi.txt` へのシンボリックリンク)

## build / run
全方法共通 (ルートの README 参照)。CUDA 版と同じく GPU の指定ができる:
```bash
make CUDAARCH=sm_86   # GTX 1650 (sm_75) 以外の GPU
```

