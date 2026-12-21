# 全方法をまとめてビルド (各ディレクトリの Makefile を呼ぶ)
#   make              -> 全方法をビルド (PI=... も渡せる)
#   make run M=pi     -> 指定した方法をビルドして実行
#   make clean        -> 全方法の生成物を削除
#   make compare      -> 全方法をビルドし、tmux で左右に並べて同時に実行 (PI=... で桁数指定)
METHODS := pi $(filter-out pi,$(patsubst %/Makefile,%,$(wildcard */Makefile)))  # 基の方法を先頭に

all clean:
	@for m in $(METHODS); do $(MAKE) -C $$m $@ || exit 1; done

run:
	@test -n "$(M)" || { echo "使い方: make run M=<$(METHODS)>"; exit 1; }
	$(MAKE) -C $(M) run

compare: all
	@sh common/compare.sh "$(PI)" $(METHODS)

.PHONY: all clean run compare
