# Makefile for fcorr (CPU reference core + GPU CUDA Fortran + C ABI)

SHELL := /bin/bash
ROOT_DIR := .
BUILD_DIR := build

GFORT ?= $(or $(firstword $(shell command -v gfortran-15 gfortran-14 gfortran-13 gfortran-12 gfortran-11 gfortran 2>/dev/null)),gfortran)
NVFORT ?= nvfortran
HAVE_NVFORT := $(if $(shell command -v $(NVFORT) 2>/dev/null),1,0)

NATIVE ?= 0
LTO ?= 1
UNAME_S := $(shell uname -s 2>/dev/null)
HAVE_SINCOS ?= $(if $(filter Linux,$(UNAME_S)),1,0)
OS_CPP_FLAGS := $(if $(filter 1,$(HAVE_SINCOS)),-DFC_HAVE_SINCOS=1,) $(if $(filter Darwin,$(UNAME_S)),-DFC_OS_MACOS=1,)
_DETECTED_CC := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' .' | grep -E '^[0-9]+$$' | sort -u | sed 's/^/cc/' | paste -sd, -)
GPU_CC ?= $(if $(_DETECTED_CC),$(_DETECTED_CC),cc75,cc80,cc86,cc89,cc90)
STDPAR_MEM ?= mem:separate

GF_VENDOR := $(if $(findstring ifx,$(notdir $(GFORT))),ifx,$(if $(findstring flang,$(notdir $(GFORT))),flang,gfortran))
ifeq ($(GF_VENDOR),ifx)
  GF_ARCH_FLAGS := $(if $(filter 1,$(NATIVE)),-xHost,)
  GF_LTO := $(if $(filter 1,$(LTO)),-ipo,)
  GF_MOD_FLAG := -module
  GF_OMP_FLAG := -qopenmp
  GF_SYNTAX_ONLY := -syntax-only
  FFLAGS_GF := -O3 -stand f18 -fp-model=precise -no-fma -fimf-use-svml=false $(GF_OMP_FLAG) -fPIC -fpp $(OS_CPP_FLAGS) $(GF_LTO) $(GF_ARCH_FLAGS)
  LDFLAGS_GF := -O3 $(GF_OMP_FLAG) -shared -lm $(GF_LTO) $(GF_ARCH_FLAGS)
  GF_TIE_FLAGS := -O2 -stand f18 -fp-model=precise -no-fma -fPIC -shared
else ifeq ($(GF_VENDOR),flang)
  GF_ARCH_FLAGS := $(if $(filter 1,$(NATIVE)),-march=native,)
  GF_LTO :=
  GF_MOD_FLAG := -J
  GF_OMP_FLAG := -fopenmp
  GF_SYNTAX_ONLY := -fsyntax-only
  FFLAGS_GF := -O3 -ffp-contract=off $(GF_OMP_FLAG) -fPIC -cpp $(OS_CPP_FLAGS) $(GF_ARCH_FLAGS)
  LDFLAGS_GF := -O3 $(GF_OMP_FLAG) -shared -lm $(GF_ARCH_FLAGS)
  GF_TIE_FLAGS := -O2 -ffp-contract=off -fPIC -shared
else
  GF_ARCH_FLAGS := $(if $(filter 1,$(NATIVE)),-march=native,)
  GF_LTO := $(if $(filter 1,$(LTO)),-flto=auto,)
  GF_MOD_FLAG := -J
  GF_OMP_FLAG := -fopenmp
  GF_SYNTAX_ONLY := -fsyntax-only
  FFLAGS_GF := -O3 -std=f2018 $(GF_LTO) -fno-semantic-interposition -ffp-contract=off $(GF_OMP_FLAG) -fPIC -cpp $(OS_CPP_FLAGS) -Wall -Wno-unused-dummy-argument $(GF_ARCH_FLAGS)
  LDFLAGS_GF := -O3 $(GF_LTO) $(GF_OMP_FLAG) -shared -lm $(GF_ARCH_FLAGS)
  GF_TIE_FLAGS := -O2 -std=f2018 -ffp-contract=off -fPIC -shared
endif

FFLAGS_NV := -O2 -Kieee -Mnofma -mp -fPIC -Mpreprocess $(OS_CPP_FLAGS)
LDFLAGS_NV := -mp -shared -lm

FFLAGS_GPU := -O2 -Kieee -Mnofma -mp -cuda -gpu=$(GPU_CC),nofma,rdc -fPIC -Mpreprocess -D_CUDA
FFLAGS_GPU_FAST := -O3 -mp -cuda -gpu=$(GPU_CC),fastmath,rdc -fPIC -Mpreprocess -D_CUDA
LDFLAGS_GPU := -mp -cuda -gpu=$(GPU_CC),nofma,rdc -shared -lm

FFLAGS_STDPAR := -O2 -Kieee -Mnofma -stdpar=gpu -gpu=$(GPU_CC),nofma,$(STDPAR_MEM) -fPIC -Mpreprocess
LDFLAGS_STDPAR := -mp -stdpar=gpu -gpu=$(GPU_CC),nofma,$(STDPAR_MEM) -shared -lm

CORE_SRCS := \
	src/core/fc_kinds.f90 \
	src/core/fc_libm.F90 \
	src/core/fc_math.F90 \
	src/core/fc_position.F90 \
	src/core/fc_bounds.F90 \
	src/core/fc_celldata.F90 \
	src/core/fc_split.F90 \
	src/core/fc_tree.f90 \
	src/core/fc_field.f90 \
	src/core/fc_metric.F90 \
	src/core/fc_bintype.F90 \
	src/core/fc_project.F90 \
	src/core/fc_corr2.F90 \
	src/core/fc_multipole.f90 \
	src/core/fc_corr3.F90 \
	src/core/fc_near.f90 \
	src/core/fc_sample.f90 \
	src/core/fc_kmeans.f90 \
	src/capi/fc_capi.F90

CUDA_SRCS := \
	src/cuda/fcd_device.cuf \
	src/cuda/fcd_reduce.cuf \
	src/cuda/fcd_fast_fp32.cuf \
	src/cuda/fcd_exact2.cuf \
	src/cuda/fcd_frontier2.cuf \
	src/cuda/fcd_corr3_tri.cuf \
	src/cuda/fcd_corr3_mp.cuf \
	src/cuda/fcd_corr3.cuf

STDPAR_SRCS := \
	src/stdpar/fc_stdpar_exact2.f90

OBJ_GF_DIR := $(BUILD_DIR)/obj_gfortran
MOD_GF_DIR := $(BUILD_DIR)/mod_gfortran
OBJ_NV_DIR := $(BUILD_DIR)/obj_nvfortran
MOD_NV_DIR := $(BUILD_DIR)/mod_nvfortran
OBJ_GPU_DIR := $(BUILD_DIR)/obj_gpu
MOD_GPU_DIR := $(BUILD_DIR)/mod_gpu
OBJ_STDPAR_DIR := $(BUILD_DIR)/obj_stdpar
MOD_STDPAR_DIR := $(BUILD_DIR)/mod_stdpar

OBJS_GF := $(patsubst src/%.f90,$(OBJ_GF_DIR)/%.o,$(patsubst src/%.F90,$(OBJ_GF_DIR)/%.o,$(CORE_SRCS)))
OBJS_NV := $(patsubst src/%.f90,$(OBJ_NV_DIR)/%.o,$(patsubst src/%.F90,$(OBJ_NV_DIR)/%.o,$(CORE_SRCS)))
OBJS_GPU := $(patsubst src/%.f90,$(OBJ_GPU_DIR)/%.o,$(patsubst src/%.F90,$(OBJ_GPU_DIR)/%.o,$(CORE_SRCS))) \
            $(patsubst src/%.cuf,$(OBJ_GPU_DIR)/%.o,$(CUDA_SRCS))
OBJS_STDPAR := $(patsubst src/%.f90,$(OBJ_STDPAR_DIR)/%.o,$(patsubst src/%.F90,$(OBJ_STDPAR_DIR)/%.o,$(CORE_SRCS))) \
               $(patsubst src/%.f90,$(OBJ_STDPAR_DIR)/%.o,$(STDPAR_SRCS))

LIB_GF := $(BUILD_DIR)/libfcorr_cpu_gfortran.so
LIB_NV := $(BUILD_DIR)/libfcorr_cpu_nvfortran.so
LIB_GPU := $(BUILD_DIR)/libfcorr_gpu.so
LIB_STDPAR := $(BUILD_DIR)/libfcorr_stdpar.so
LIB_DEFAULT := $(BUILD_DIR)/libfcorr_cpu.so
LIB_TIE := $(BUILD_DIR)/libtie_check_q128.so
FCORR2_CPU := $(BUILD_DIR)/fcorr2_cpu
FCORR2_GPU := $(BUILD_DIR)/fcorr2_gpu
FCORR2 := $(BUILD_DIR)/fcorr2
FCORR3_CPU := $(BUILD_DIR)/fcorr3_cpu
FCORR3_GPU := $(BUILD_DIR)/fcorr3_gpu
FCORR3 := $(BUILD_DIR)/fcorr3

CLI_SRCS := \
	src/cli/fc_config.f90 \
	src/cli/fc_io.f90 \
	src/cli/fc_estimators.f90 \
	src/cli/fcorr2_main.f90

CLI3_SRCS := \
	src/cli/fc_config.f90 \
	src/cli/fc_io.f90 \
	src/cli/fc_estimators.f90 \
	src/cli/fc_estimators3.f90 \
	src/cli/fcorr3_main.f90

CLI_OBJS_GF := $(patsubst src/%.f90,$(OBJ_GF_DIR)/%.o,$(CLI_SRCS))
CLI_OBJS_NV := $(patsubst src/%.f90,$(OBJ_GPU_DIR)/%.o,$(CLI_SRCS))

CLI3_OBJS_GF := $(patsubst src/%.f90,$(OBJ_GF_DIR)/%.o,$(CLI3_SRCS))
CLI3_OBJS_NV := $(patsubst src/%.f90,$(OBJ_GPU_DIR)/%.o,$(CLI3_SRCS))

MOD_TIE_DIR := $(BUILD_DIR)/mod_tie

.PHONY: all cpu gfortran nvfortran gpu stdpar tie_lib fcorr2_cpu fcorr2_gpu fcorr2 fcorr3_cpu fcorr3_gpu fcorr3 test_fortran_gfortran test_fortran clean

all: gfortran $(if $(filter 1,$(HAVE_NVFORT)),nvfortran,) tie_lib

cpu: all

gfortran: $(LIB_GF) $(LIB_DEFAULT)

nvfortran: $(LIB_NV)

gpu: $(LIB_GPU)

stdpar: $(LIB_STDPAR)

tie_lib: $(LIB_TIE)

$(LIB_TIE): tests/tie_check_q128.f90
	@mkdir -p $(BUILD_DIR) $(MOD_TIE_DIR)
	$(GFORT) $(GF_TIE_FLAGS) $(GF_MOD_FLAG) $(MOD_TIE_DIR) $< -o $@

$(LIB_DEFAULT): $(LIB_GF)
	ln -sf $(notdir $(LIB_GF)) $@

$(LIB_GF): $(OBJS_GF)
	@mkdir -p $(BUILD_DIR)
	$(GFORT) $(OBJS_GF) $(LDFLAGS_GF) -o $@

$(LIB_NV): $(OBJS_NV)
	@mkdir -p $(BUILD_DIR)
	$(NVFORT) $(OBJS_NV) $(LDFLAGS_NV) -o $@

$(LIB_GPU): $(OBJS_GPU)
	@mkdir -p $(BUILD_DIR)
	$(NVFORT) $(OBJS_GPU) $(LDFLAGS_GPU) -o $@

$(LIB_STDPAR): $(OBJS_STDPAR)
	@mkdir -p $(BUILD_DIR)
	$(NVFORT) $(OBJS_STDPAR) $(LDFLAGS_STDPAR) -o $@

fcorr2_cpu: $(FCORR2_CPU)

fcorr2_gpu: $(FCORR2_GPU)

fcorr2: $(FCORR2)

fcorr3_cpu: $(FCORR3_CPU)

fcorr3_gpu: $(FCORR3_GPU)

fcorr3: $(FCORR3)

$(OBJ_GF_DIR)/cli/fc_config.o: $(OBJ_GF_DIR)/core/fc_kinds.o
$(OBJ_GF_DIR)/cli/fc_io.o: $(OBJ_GF_DIR)/cli/fc_config.o
$(OBJ_GF_DIR)/cli/fc_estimators.o: $(OBJ_GF_DIR)/cli/fc_config.o $(OBJ_GF_DIR)/cli/fc_io.o
$(OBJ_GF_DIR)/cli/fc_estimators3.o: $(OBJ_GF_DIR)/cli/fc_config.o $(OBJ_GF_DIR)/cli/fc_estimators.o
$(OBJ_GF_DIR)/cli/fcorr2_main.o: $(OBJ_GF_DIR)/cli/fc_config.o $(OBJ_GF_DIR)/cli/fc_io.o $(OBJ_GF_DIR)/cli/fc_estimators.o
$(OBJ_GF_DIR)/cli/fcorr3_main.o: $(OBJ_GF_DIR)/cli/fc_config.o $(OBJ_GF_DIR)/cli/fc_io.o $(OBJ_GF_DIR)/cli/fc_estimators.o $(OBJ_GF_DIR)/cli/fc_estimators3.o
$(OBJ_GPU_DIR)/cli/fc_config.o: $(OBJ_GPU_DIR)/core/fc_kinds.o
$(OBJ_GPU_DIR)/cli/fc_io.o: $(OBJ_GPU_DIR)/cli/fc_config.o
$(OBJ_GPU_DIR)/cli/fc_estimators.o: $(OBJ_GPU_DIR)/cli/fc_config.o $(OBJ_GPU_DIR)/cli/fc_io.o
$(OBJ_GPU_DIR)/cli/fc_estimators3.o: $(OBJ_GPU_DIR)/cli/fc_config.o $(OBJ_GPU_DIR)/cli/fc_estimators.o
$(OBJ_GPU_DIR)/cli/fcorr2_main.o: $(OBJ_GPU_DIR)/cli/fc_config.o $(OBJ_GPU_DIR)/cli/fc_io.o $(OBJ_GPU_DIR)/cli/fc_estimators.o
$(OBJ_GPU_DIR)/cli/fcorr3_main.o: $(OBJ_GPU_DIR)/cli/fc_config.o $(OBJ_GPU_DIR)/cli/fc_io.o $(OBJ_GPU_DIR)/cli/fc_estimators.o $(OBJ_GPU_DIR)/cli/fc_estimators3.o

$(FCORR2_CPU): $(CLI_OBJS_GF) $(LIB_GF)
	@mkdir -p $(BUILD_DIR)
	$(GFORT) $(CLI_OBJS_GF) -L$(BUILD_DIR) -lfcorr_cpu_gfortran -Wl,-rpath,'$$ORIGIN' $(GF_LTO) $(GF_OMP_FLAG) -lm -o $@

$(FCORR2_GPU): $(CLI_OBJS_NV) $(LIB_GPU)
	@mkdir -p $(BUILD_DIR)
	$(NVFORT) $(CLI_OBJS_NV) -L$(BUILD_DIR) -lfcorr_gpu -Wl,-rpath,'$$ORIGIN' -mp -cuda -gpu=$(GPU_CC),nofma,rdc -lm -o $@

ifeq ($(HAVE_NVFORT),1)
$(FCORR2): $(FCORR2_GPU)
	ln -sf $(notdir $(FCORR2_GPU)) $@
else
$(FCORR2): $(FCORR2_CPU)
	ln -sf $(notdir $(FCORR2_CPU)) $@
endif

$(FCORR3_CPU): $(CLI3_OBJS_GF) $(LIB_GF)
	@mkdir -p $(BUILD_DIR)
	$(GFORT) $(CLI3_OBJS_GF) -L$(BUILD_DIR) -lfcorr_cpu_gfortran -Wl,-rpath,'$$ORIGIN' $(GF_LTO) $(GF_OMP_FLAG) -lm -o $@

$(FCORR3_GPU): $(CLI3_OBJS_NV) $(LIB_GPU)
	@mkdir -p $(BUILD_DIR)
	$(NVFORT) $(CLI3_OBJS_NV) -L$(BUILD_DIR) -lfcorr_gpu -Wl,-rpath,'$$ORIGIN' -mp -cuda -gpu=$(GPU_CC),nofma,rdc -lm -o $@

ifeq ($(HAVE_NVFORT),1)
$(FCORR3): $(FCORR3_GPU)
	ln -sf $(notdir $(FCORR3_GPU)) $@
else
$(FCORR3): $(FCORR3_CPU)
	ln -sf $(notdir $(FCORR3_CPU)) $@
endif

$(OBJ_GF_DIR)/%.o: src/%.f90
	@mkdir -p $(dir $@) $(MOD_GF_DIR)
	$(GFORT) $(FFLAGS_GF) $(GF_MOD_FLAG) $(MOD_GF_DIR) -I $(MOD_GF_DIR) -c $< -o $@

$(OBJ_GF_DIR)/%.o: src/%.F90
	@mkdir -p $(dir $@) $(MOD_GF_DIR)
	$(GFORT) $(FFLAGS_GF) $(GF_MOD_FLAG) $(MOD_GF_DIR) -I $(MOD_GF_DIR) -c $< -o $@

$(OBJ_NV_DIR)/%.o: src/%.f90
	@mkdir -p $(dir $@) $(MOD_NV_DIR)
	$(NVFORT) $(FFLAGS_NV) -module $(MOD_NV_DIR) -I $(MOD_NV_DIR) -c $< -o $@

$(OBJ_NV_DIR)/%.o: src/%.F90
	@mkdir -p $(dir $@) $(MOD_NV_DIR)
	$(NVFORT) $(FFLAGS_NV) -module $(MOD_NV_DIR) -I $(MOD_NV_DIR) -c $< -o $@

$(OBJ_GPU_DIR)/core/fc_math.o: src/core/fc_math.F90
	@mkdir -p $(dir $@) $(MOD_GPU_DIR)
	$(NVFORT) $(FFLAGS_GPU) -module $(MOD_GPU_DIR) -I $(MOD_GPU_DIR) -c $< -o $@

$(OBJ_GPU_DIR)/core/fc_position.o: src/core/fc_position.F90
	@mkdir -p $(dir $@) $(MOD_GPU_DIR)
	$(NVFORT) $(FFLAGS_GPU) -module $(MOD_GPU_DIR) -I $(MOD_GPU_DIR) -c $< -o $@

$(OBJ_GPU_DIR)/core/fc_metric.o: src/core/fc_metric.F90
	@mkdir -p $(dir $@) $(MOD_GPU_DIR)
	$(NVFORT) $(FFLAGS_GPU) -module $(MOD_GPU_DIR) -I $(MOD_GPU_DIR) -c $< -o $@

$(OBJ_GPU_DIR)/core/fc_bintype.o: src/core/fc_bintype.F90
	@mkdir -p $(dir $@) $(MOD_GPU_DIR)
	$(NVFORT) $(FFLAGS_GPU) -module $(MOD_GPU_DIR) -I $(MOD_GPU_DIR) -c $< -o $@

$(OBJ_GPU_DIR)/core/fc_project.o: src/core/fc_project.F90
	@mkdir -p $(dir $@) $(MOD_GPU_DIR)
	$(NVFORT) $(FFLAGS_GPU) -module $(MOD_GPU_DIR) -I $(MOD_GPU_DIR) -c $< -o $@

$(OBJ_GPU_DIR)/capi/fc_capi.o: src/capi/fc_capi.F90
	@mkdir -p $(dir $@) $(MOD_GPU_DIR)
	$(NVFORT) $(FFLAGS_NV) -D_CUDA -module $(MOD_GPU_DIR) -I $(MOD_GPU_DIR) -c $< -o $@

$(OBJ_GPU_DIR)/%.o: src/%.f90
	@mkdir -p $(dir $@) $(MOD_GPU_DIR)
	$(NVFORT) $(FFLAGS_NV) -module $(MOD_GPU_DIR) -I $(MOD_GPU_DIR) -c $< -o $@

$(OBJ_GPU_DIR)/%.o: src/%.F90
	@mkdir -p $(dir $@) $(MOD_GPU_DIR)
	$(NVFORT) $(FFLAGS_NV) -module $(MOD_GPU_DIR) -I $(MOD_GPU_DIR) -c $< -o $@

$(OBJ_GPU_DIR)/cuda/fcd_fast_fp32.o: src/cuda/fcd_fast_fp32.cuf
	@mkdir -p $(dir $@) $(MOD_GPU_DIR)
	$(NVFORT) $(FFLAGS_GPU_FAST) -module $(MOD_GPU_DIR) -I $(MOD_GPU_DIR) -c $< -o $@

$(OBJ_GPU_DIR)/%.o: src/%.cuf
	@mkdir -p $(dir $@) $(MOD_GPU_DIR)
	$(NVFORT) $(FFLAGS_GPU) -module $(MOD_GPU_DIR) -I $(MOD_GPU_DIR) -c $< -o $@

$(OBJ_STDPAR_DIR)/stdpar/fc_stdpar_exact2.o: src/stdpar/fc_stdpar_exact2.f90
	@mkdir -p $(dir $@) $(MOD_STDPAR_DIR)
	$(NVFORT) $(FFLAGS_STDPAR) -Minfo=accel -module $(MOD_STDPAR_DIR) -I $(MOD_STDPAR_DIR) -c $< -o $@

$(OBJ_STDPAR_DIR)/capi/fc_capi.o: src/capi/fc_capi.F90
	@mkdir -p $(dir $@) $(MOD_STDPAR_DIR)
	$(NVFORT) $(FFLAGS_NV) -D_STDPAR -module $(MOD_STDPAR_DIR) -I $(MOD_STDPAR_DIR) -c $< -o $@

$(OBJ_STDPAR_DIR)/%.o: src/%.f90
	@mkdir -p $(dir $@) $(MOD_STDPAR_DIR)
	$(NVFORT) $(FFLAGS_NV) -module $(MOD_STDPAR_DIR) -I $(MOD_STDPAR_DIR) -c $< -o $@

$(OBJ_STDPAR_DIR)/%.o: src/%.F90
	@mkdir -p $(dir $@) $(MOD_STDPAR_DIR)
	$(NVFORT) $(FFLAGS_NV) -module $(MOD_STDPAR_DIR) -I $(MOD_STDPAR_DIR) -c $< -o $@

# Explicit Fortran module dependency DAG (for parallel -j builds)
define FC_MOD_DEPS
$(1)/core/fc_libm.o: $(1)/core/fc_kinds.o
$(1)/core/fc_math.o: $(1)/core/fc_kinds.o $(1)/core/fc_libm.o
$(1)/core/fc_position.o: $(1)/core/fc_kinds.o $(1)/core/fc_math.o
$(1)/core/fc_bounds.o: $(1)/core/fc_kinds.o $(1)/core/fc_position.o
$(1)/core/fc_celldata.o: $(1)/core/fc_kinds.o $(1)/core/fc_math.o $(1)/core/fc_position.o
$(1)/core/fc_split.o: $(1)/core/fc_kinds.o $(1)/core/fc_libm.o $(1)/core/fc_position.o $(1)/core/fc_bounds.o
$(1)/core/fc_tree.o: $(1)/core/fc_kinds.o
$(1)/core/fc_field.o: $(1)/core/fc_kinds.o $(1)/core/fc_math.o $(1)/core/fc_libm.o $(1)/core/fc_position.o $(1)/core/fc_celldata.o $(1)/core/fc_split.o $(1)/core/fc_tree.o
$(1)/core/fc_metric.o: $(1)/core/fc_kinds.o $(1)/core/fc_math.o $(1)/core/fc_position.o
$(1)/core/fc_bintype.o: $(1)/core/fc_kinds.o $(1)/core/fc_math.o $(1)/core/fc_position.o $(1)/core/fc_metric.o
$(1)/core/fc_project.o: $(1)/core/fc_kinds.o $(1)/core/fc_math.o $(1)/core/fc_position.o
$(1)/core/fc_corr2.o: $(1)/core/fc_kinds.o $(1)/core/fc_math.o $(1)/core/fc_position.o $(1)/core/fc_tree.o $(1)/core/fc_field.o $(1)/core/fc_metric.o $(1)/core/fc_bintype.o $(1)/core/fc_project.o $(1)/core/fc_split.o src/core/fc_corr2_spec.inc
$(1)/core/fc_multipole.o: $(1)/core/fc_kinds.o $(1)/core/fc_math.o $(1)/core/fc_tree.o $(1)/core/fc_field.o $(1)/core/fc_metric.o $(1)/core/fc_bintype.o $(1)/core/fc_project.o $(1)/core/fc_split.o
$(1)/core/fc_corr3.o: $(1)/core/fc_kinds.o $(1)/core/fc_math.o $(1)/core/fc_tree.o $(1)/core/fc_field.o $(1)/core/fc_metric.o $(1)/core/fc_bintype.o $(1)/core/fc_project.o $(1)/core/fc_multipole.o src/core/fc_corr3_spec.inc
$(1)/core/fc_near.o: $(1)/core/fc_kinds.o $(1)/core/fc_position.o $(1)/core/fc_tree.o $(1)/core/fc_field.o
$(1)/core/fc_sample.o: $(1)/core/fc_kinds.o $(1)/core/fc_math.o $(1)/core/fc_libm.o $(1)/core/fc_position.o $(1)/core/fc_tree.o $(1)/core/fc_field.o $(1)/core/fc_metric.o $(1)/core/fc_bintype.o $(1)/core/fc_corr2.o
$(1)/core/fc_kmeans.o: $(1)/core/fc_kinds.o $(1)/core/fc_math.o $(1)/core/fc_libm.o $(1)/core/fc_position.o $(1)/core/fc_tree.o $(1)/core/fc_field.o $(1)/core/fc_sample.o
$(1)/capi/fc_capi.o: $(1)/core/fc_kinds.o $(1)/core/fc_position.o $(1)/core/fc_field.o $(1)/core/fc_corr2.o $(1)/core/fc_multipole.o $(1)/core/fc_corr3.o $(1)/core/fc_near.o $(1)/core/fc_sample.o $(1)/core/fc_kmeans.o $(1)/core/fc_metric.o $(1)/core/fc_bintype.o
endef

$(eval $(call FC_MOD_DEPS,$(OBJ_GF_DIR)))
$(eval $(call FC_MOD_DEPS,$(OBJ_NV_DIR)))
$(eval $(call FC_MOD_DEPS,$(OBJ_GPU_DIR)))
$(eval $(call FC_MOD_DEPS,$(OBJ_STDPAR_DIR)))

$(OBJ_STDPAR_DIR)/stdpar/fc_stdpar_exact2.o: $(OBJ_STDPAR_DIR)/core/fc_kinds.o $(OBJ_STDPAR_DIR)/core/fc_tree.o $(OBJ_STDPAR_DIR)/core/fc_field.o $(OBJ_STDPAR_DIR)/core/fc_corr2.o
$(OBJ_STDPAR_DIR)/capi/fc_capi.o: $(OBJ_STDPAR_DIR)/stdpar/fc_stdpar_exact2.o

$(OBJ_GPU_DIR)/cuda/fcd_device.o: $(OBJ_GPU_DIR)/core/fc_kinds.o $(OBJ_GPU_DIR)/core/fc_tree.o $(OBJ_GPU_DIR)/core/fc_field.o $(OBJ_GPU_DIR)/core/fc_math.o
$(OBJ_GPU_DIR)/cuda/fcd_reduce.o: $(OBJ_GPU_DIR)/core/fc_kinds.o
$(OBJ_GPU_DIR)/cuda/fcd_fast_fp32.o: $(OBJ_GPU_DIR)/core/fc_kinds.o $(OBJ_GPU_DIR)/core/fc_tree.o $(OBJ_GPU_DIR)/core/fc_metric.o $(OBJ_GPU_DIR)/core/fc_project.o $(OBJ_GPU_DIR)/core/fc_corr2.o $(OBJ_GPU_DIR)/core/fc_multipole.o $(OBJ_GPU_DIR)/cuda/fcd_device.o $(OBJ_GPU_DIR)/cuda/fcd_reduce.o
$(OBJ_GPU_DIR)/cuda/fcd_exact2.o: $(OBJ_GPU_DIR)/core/fc_kinds.o $(OBJ_GPU_DIR)/core/fc_math.o $(OBJ_GPU_DIR)/core/fc_tree.o $(OBJ_GPU_DIR)/core/fc_metric.o $(OBJ_GPU_DIR)/core/fc_bintype.o $(OBJ_GPU_DIR)/core/fc_project.o $(OBJ_GPU_DIR)/core/fc_corr2.o $(OBJ_GPU_DIR)/cuda/fcd_device.o $(OBJ_GPU_DIR)/cuda/fcd_reduce.o $(OBJ_GPU_DIR)/cuda/fcd_fast_fp32.o
$(OBJ_GPU_DIR)/cuda/fcd_frontier2.o: $(OBJ_GPU_DIR)/core/fc_kinds.o $(OBJ_GPU_DIR)/core/fc_math.o $(OBJ_GPU_DIR)/core/fc_tree.o $(OBJ_GPU_DIR)/core/fc_metric.o $(OBJ_GPU_DIR)/core/fc_bintype.o $(OBJ_GPU_DIR)/core/fc_project.o $(OBJ_GPU_DIR)/core/fc_corr2.o $(OBJ_GPU_DIR)/cuda/fcd_device.o $(OBJ_GPU_DIR)/cuda/fcd_reduce.o $(OBJ_GPU_DIR)/cuda/fcd_fast_fp32.o src/cuda/fcd_frontier2_spec.inc
$(OBJ_GPU_DIR)/cuda/fcd_corr3_tri.o: $(OBJ_GPU_DIR)/core/fc_kinds.o $(OBJ_GPU_DIR)/core/fc_tree.o $(OBJ_GPU_DIR)/core/fc_metric.o $(OBJ_GPU_DIR)/core/fc_bintype.o $(OBJ_GPU_DIR)/core/fc_project.o $(OBJ_GPU_DIR)/core/fc_multipole.o $(OBJ_GPU_DIR)/core/fc_corr3.o $(OBJ_GPU_DIR)/cuda/fcd_device.o $(OBJ_GPU_DIR)/cuda/fcd_reduce.o $(OBJ_GPU_DIR)/cuda/fcd_fast_fp32.o src/cuda/fcd_corr3_tri_spec.inc
$(OBJ_GPU_DIR)/cuda/fcd_corr3_mp.o: $(OBJ_GPU_DIR)/core/fc_kinds.o $(OBJ_GPU_DIR)/core/fc_math.o $(OBJ_GPU_DIR)/core/fc_tree.o $(OBJ_GPU_DIR)/core/fc_metric.o $(OBJ_GPU_DIR)/core/fc_bintype.o $(OBJ_GPU_DIR)/core/fc_project.o $(OBJ_GPU_DIR)/core/fc_multipole.o $(OBJ_GPU_DIR)/cuda/fcd_device.o $(OBJ_GPU_DIR)/cuda/fcd_reduce.o $(OBJ_GPU_DIR)/cuda/fcd_fast_fp32.o
$(OBJ_GPU_DIR)/cuda/fcd_corr3.o: $(OBJ_GPU_DIR)/core/fc_kinds.o $(OBJ_GPU_DIR)/core/fc_tree.o $(OBJ_GPU_DIR)/core/fc_multipole.o $(OBJ_GPU_DIR)/cuda/fcd_corr3_tri.o $(OBJ_GPU_DIR)/cuda/fcd_corr3_mp.o
$(OBJ_GPU_DIR)/capi/fc_capi.o: $(OBJ_GPU_DIR)/cuda/fcd_device.o $(OBJ_GPU_DIR)/cuda/fcd_exact2.o $(OBJ_GPU_DIR)/cuda/fcd_frontier2.o $(OBJ_GPU_DIR)/cuda/fcd_corr3.o

test_fortran_gfortran: gfortran
	@mkdir -p $(BUILD_DIR)/tests_gfortran
	$(GFORT) $(FFLAGS_GF) $(GF_MOD_FLAG) $(BUILD_DIR)/tests_gfortran -I $(MOD_GF_DIR) tests/fortran/test_tree_core.f90 -L$(BUILD_DIR) -lfcorr_cpu_gfortran -Wl,-rpath,'$$ORIGIN/..' -lm -o $(BUILD_DIR)/tests_gfortran/test_tree_core.bin
	$(GFORT) $(FFLAGS_GF) $(GF_MOD_FLAG) $(BUILD_DIR)/tests_gfortran -I $(MOD_GF_DIR) tests/fortran/test_corr2_core.f90 -L$(BUILD_DIR) -lfcorr_cpu_gfortran -Wl,-rpath,'$$ORIGIN/..' -lm -o $(BUILD_DIR)/tests_gfortran/test_corr2_core.bin
	$(GFORT) $(FFLAGS_GF) $(GF_MOD_FLAG) $(BUILD_DIR)/tests_gfortran -I $(MOD_GF_DIR) tests/fortran/test_corr3_core.f90 -L$(BUILD_DIR) -lfcorr_cpu_gfortran -Wl,-rpath,'$$ORIGIN/..' -lm -o $(BUILD_DIR)/tests_gfortran/test_corr3_core.bin
	$(GFORT) $(FFLAGS_GF) $(GF_MOD_FLAG) $(BUILD_DIR)/tests_gfortran -I $(MOD_GF_DIR) $(GF_SYNTAX_ONLY) src/stdpar/fc_stdpar_exact2.f90
	$(BUILD_DIR)/tests_gfortran/test_tree_core.bin
	$(BUILD_DIR)/tests_gfortran/test_corr2_core.bin
	$(BUILD_DIR)/tests_gfortran/test_corr3_core.bin

test_fortran: test_fortran_gfortran nvfortran
	@mkdir -p $(BUILD_DIR)/tests_nvfortran
	$(NVFORT) $(FFLAGS_NV) -module $(BUILD_DIR)/tests_nvfortran -I $(MOD_NV_DIR) tests/fortran/test_tree_core.f90 -L$(BUILD_DIR) -lfcorr_cpu_nvfortran -Wl,-rpath,'$$ORIGIN/..' -lm -o $(BUILD_DIR)/tests_nvfortran/test_tree_core.bin
	$(NVFORT) $(FFLAGS_NV) -module $(BUILD_DIR)/tests_nvfortran -I $(MOD_NV_DIR) tests/fortran/test_corr2_core.f90 -L$(BUILD_DIR) -lfcorr_cpu_nvfortran -Wl,-rpath,'$$ORIGIN/..' -lm -o $(BUILD_DIR)/tests_nvfortran/test_corr2_core.bin
	$(NVFORT) $(FFLAGS_NV) -module $(BUILD_DIR)/tests_nvfortran -I $(MOD_NV_DIR) tests/fortran/test_corr3_core.f90 -L$(BUILD_DIR) -lfcorr_cpu_nvfortran -Wl,-rpath,'$$ORIGIN/..' -lm -o $(BUILD_DIR)/tests_nvfortran/test_corr3_core.bin
	$(BUILD_DIR)/tests_nvfortran/test_tree_core.bin
	$(BUILD_DIR)/tests_nvfortran/test_corr2_core.bin
	$(BUILD_DIR)/tests_nvfortran/test_corr3_core.bin

clean:
	rm -rf $(OBJ_GF_DIR) $(MOD_GF_DIR) $(MOD_TIE_DIR) $(OBJ_NV_DIR) $(MOD_NV_DIR) $(OBJ_GPU_DIR) $(MOD_GPU_DIR) $(OBJ_STDPAR_DIR) $(MOD_STDPAR_DIR) $(BUILD_DIR)/tests_gfortran $(BUILD_DIR)/tests_nvfortran $(LIB_GF) $(LIB_NV) $(LIB_GPU) $(LIB_STDPAR) $(LIB_DEFAULT) $(LIB_TIE)
