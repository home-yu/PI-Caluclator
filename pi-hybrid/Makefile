# ハイブリッド版: Σ計算は CPU、π^4計算・4乗根は GPU。共通の使い方は ../common/common.mk を参照
# CPU 側は ../pi/mulprec.c、GPU 側は ../pi-cuda/mulprec_cuda.cu をそのまま使う
#   make CUDAARCH=sm_86  -> GTX 1650 (sm_75) 以外の GPU 向け
TARGET = pi_hybrid.out
COMMON = ../common
CUDA   = ../pi-cuda
include $(COMMON)/common.mk

NVCC     ?= nvcc
CUDAARCH ?= sm_75
CFLAGS   += -I$(CUDA)
NVFLAGS   = -O3 -arch=$(CUDAARCH) -I$(COMMON) -I$(CUDA) -DPI=$(PI)

$(TARGET): pi_hybrid.c sigma_cpu.c sigma_cpu.h upload.cu upload.h ../pi/mulprec.c ../pi/mulprec.h $(CUDA)/mulprec_cuda.cu $(CUDA)/mulprec_cuda.h $(COMMON_DEPS)
	$(CC) $(CFLAGS) -c -o report.o $(REPORT)
	$(CC) $(CFLAGS) -c -o pi_hybrid.o pi_hybrid.c
	$(CC) $(CFLAGS) -c -o sigma_cpu.o sigma_cpu.c
	$(NVCC) $(NVFLAGS) -c -o upload.o upload.cu
	$(NVCC) $(NVFLAGS) -c -o mulprec_cuda.o $(CUDA)/mulprec_cuda.cu
	$(NVCC) $(NVFLAGS) -o $@ pi_hybrid.o sigma_cpu.o upload.o mulprec_cuda.o report.o
	rm -f pi_hybrid.o sigma_cpu.o upload.o mulprec_cuda.o report.o
