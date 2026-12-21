#!/bin/sh
# 複数の方法を tmux で左右に並べて同時に実行する (ルートの make compare から呼ぶ)
#   使い方: compare.sh "<PI の値 (空なら既定)>" 方法1 方法2 ...
pi="$1"; shift
command -v tmux >/dev/null 2>&1 || { echo "tmux が必要です (sudo apt install tmux)"; exit 1; }
[ $# -ge 1 ] || { echo "方法が見つかりません"; exit 1; }

root=$(cd "$(dirname "$0")/.." && pwd)
arg=${pi:+PI=$pi}

# tmux の中で実行されたら新しいウィンドウ、外なら新しいセッションを作る
if [ -n "$TMUX" ]; then
  tmux new-window -n pi-compare -c "$root/$1"
else
  tmux new-session -d -s "pi-compare-$$" -n pi-compare -c "$root/$1"
  target="pi-compare-$$"
fi
win=$(tmux display-message -p ${target:+-t "$target"} '#{session_name}:#{window_index}')

tmux send-keys -t "$win" "clear; make --no-print-directory run $arg" C-m
shift
for m in "$@"; do
  tmux split-window -h -t "$win" -c "$root/$m"
  tmux send-keys -t "$win" "clear; make --no-print-directory run $arg" C-m
  tmux select-layout -t "$win" even-horizontal
done

[ -n "$TMUX" ] || tmux attach -t "$target"
