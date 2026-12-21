# 基の方法 (CPU)。共通の使い方は ../common/common.mk を参照
TARGET = pi.out
COMMON = ../common
include $(COMMON)/common.mk

$(TARGET): pi.c mulprec.c mulprec.h $(COMMON_DEPS)
	$(CC) $(CFLAGS) -o $@ pi.c mulprec.c $(REPORT)

# --- 以下は従来のテスト・プロファイル用 ---
pitest pritest pubtest:
	$(CC) -Wall -I$(COMMON) -o $@.out $@.c mulprec.c $(REPORT)

gprof:
	$(CC) -Wall -O0 -pg -I$(COMMON) -o gp.out $(F) mulprec.c $(REPORT)

.PHONY: pitest pritest pubtest gprof
