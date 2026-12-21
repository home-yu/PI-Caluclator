# pi-hybrid の改良版: Σ計算は CPU、π^4計算・4乗根は GPU。共通の使い方は ../common/common.mk を参照
# CPU 側は ../pi/mulprec.h (定数のみ)、GPU 側は ../pi-cuda/mulprec_cuda.cu と ../pi-hybrid/upload.cu をそのまま使う
#   make CUDAARCH=sm_86  -> GTX 1650 (sm_75) 以外の GPU 向け
TARGET = pi_hybrid_opt.out
COMMON = ../common
CUDA   = ../pi-cuda
HYBRID = ../pi-hybrid
include $(COMMON)/common.mk

NVCC     ?= nvcc
CUDAARCH ?= sm_75
CFLAGS   += -I$(CUDA) -I$(HYBRID)
NVFLAGS   = -O3 -arch=$(CUDAARCH) -I$(COMMON) -I$(CUDA) -I$(HYBRID) -DPI=$(PI)

OBJS = report.o pi_hybrid_opt.o sigma_opt.o root_opt.o upload.o mulprec_cuda.o

$(TARGET): pi_hybrid_opt.c sigma_opt.c sigma_opt.h root_opt.c root_opt.h \
           $(HYBRID)/upload.cu $(HYBRID)/upload.h ../pi/mulprec.c ../pi/mulprec.h \
           $(CUDA)/mulprec_cuda.cu $(CUDA)/mulprec_cuda.h $(COMMON_DEPS)
	$(CC) $(CFLAGS) -c -o report.o $(REPORT)
	$(CC) $(CFLAGS) -c -o pi_hybrid_opt.o pi_hybrid_opt.c
	$(CC) $(CFLAGS) -c -o sigma_opt.o sigma_opt.c
	$(CC) $(CFLAGS) -c -o root_opt.o root_opt.c
	$(NVCC) $(NVFLAGS) -c -o upload.o $(HYBRID)/upload.cu
	$(NVCC) $(NVFLAGS) -c -o mulprec_cuda.o $(CUDA)/mulprec_cuda.cu
	$(NVCC) $(NVFLAGS) -o $@ $(OBJS)
	rm -f $(OBJS)
