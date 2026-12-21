# pi/ (pi.c + mulprec.c) の CUDA 版。共通の使い方は ../common/common.mk を参照
#   make CUDAARCH=sm_86  -> GTX 1650 (sm_75) 以外の GPU 向け
TARGET = pi_cuda.out
COMMON = ../common
include $(COMMON)/common.mk

NVCC     ?= nvcc
CUDAARCH ?= sm_75
NVFLAGS   = -O3 -arch=$(CUDAARCH) -I$(COMMON) -DPI=$(PI)

$(TARGET): pi_cuda.c mulprec_cuda.cu mulprec_cuda.h $(COMMON_DEPS)
	$(CC) $(CFLAGS) -c -o report.o $(REPORT)
	$(CC) $(CFLAGS) -c -o pi_cuda.o pi_cuda.c
	$(NVCC) $(NVFLAGS) -c -o mulprec_cuda.o mulprec_cuda.cu
	$(NVCC) $(NVFLAGS) -o $@ pi_cuda.o mulprec_cuda.o report.o
	rm -f pi_cuda.o mulprec_cuda.o report.o
