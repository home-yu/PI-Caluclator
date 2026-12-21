# 全方法共通のビルド設定。
# 各方法の Makefile で TARGET / COMMON を決めてから include し、$(TARGET) のルールだけ書く。
#
#   make            -> $(TARGET) (既定: PI=50000, 10万桁)
#   make PI=1000    -> サイズ指定 (KETA = PI*5/4+5)。PI を変えると自動で再ビルド
#   make run        -> ビルドして実行
#   make clean      -> 生成物を削除

PI     ?= 50000
CC     := gcc
CFLAGS := -O2 -Wall -I$(COMMON) -DPI=$(PI)
REPORT := $(COMMON)/report.c

# PI の値を記録するファイル。PI が変わると $(TARGET) が作り直される
PI_STAMP    := .pi-$(PI)
COMMON_DEPS := $(REPORT) $(COMMON)/report.h $(COMMON)/common.mk $(PI_STAMP)

all: $(TARGET)

$(PI_STAMP):
	@rm -f .pi-*
	@touch $@

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f *.out *.exe *.o .pi-*

.PHONY: all run clean
