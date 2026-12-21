# 全方法をまとめてビルド (各ディレクトリの Makefile を呼ぶ)
#   make              -> 全方法をビルド (PI=... も渡せる)
#   make run M=pi     -> 指定した方法をビルドして実行
#   make clean        -> 全方法の生成物を削除
#   make compare      -> 全方法をビルドし、tmux で左右に並べて同時に実行 (PI=... で桁数指定)
#   make compare M="pi pi-hybrid" -> 指定した方法だけを並べて実行
METHODS := pi $(filter-out pi,$(patsubst %/Makefile,%,$(wildcard */Makefile)))  # 基の方法を先頭に

all clean:
	@for m in $(METHODS); do $(MAKE) -C $$m $@ || exit 1; done

run:
	@test -n "$(M)" || { echo "使い方: make run M=<$(METHODS)>"; exit 1; }
	$(MAKE) -C $(M) run

# M が空なら全方法。指定されたらその方法だけビルドして比較する
CMP := $(if $(strip $(M)),$(M),$(METHODS))

compare:
	@for m in $(CMP); do test -f $$m/Makefile || { echo "方法がありません: $$m (選べるもの: $(METHODS))"; exit 1; }; done
	@for m in $(CMP); do $(MAKE) -C $$m all || exit 1; done
	@sh common/compare.sh "$(PI)" $(CMP)

.PHONY: all clean run compare
