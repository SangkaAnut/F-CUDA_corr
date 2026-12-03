# Makefile for fcorr (CPU reference core + GPU CUDA Fortran + C ABI)

SHELL := /bin/bash
ROOT_DIR := .
BUILD_DIR := build

GFORT ?= gfortran-15
NVFORT ?= nvfortran

FFLAGS_GF := -O2 -ffp-contract=off -fopenmp -fPIC -cpp -Wall -Wno-unused-dummy-argument
LDFLAGS_GF := -fopenmp -shared -lm

FFLAGS_NV := -O2 -Kieee -Mnofma -mp -fPIC -Mpreprocess
LDFLAGS_NV := -mp -shared -lm

FFLAGS_GPU := -O2 -Kieee -Mnofma -mp -cuda -gpu=cc89,nofma,rdc -fPIC -Mpreprocess -D_CUDA
LDFLAGS_GPU := -mp -cuda -gpu=cc89,nofma,rdc -shared -lm

CORE_SRCS := \
	src/core/fc_kinds.f90 \
	src/core/fc_libm.f90 \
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
	src/core/fc_corr2.f90 \
	src/core/fc_multipole.f90 \
	src/core/fc_corr3.f90 \
	src/core/fc_near.f90 \
	src/core/fc_sample.f90 \
	src/core/fc_kmeans.f90 \
	src/capi/fc_capi.F90

CUDA_SRCS := \
	src/cuda/fcd_device.cuf \
	src/cuda/fcd_reduce.cuf \
	src/cuda/fcd_exact2.cuf \
	src/cuda/fcd_frontier2.cuf \
	src/cuda/fcd_corr3.cuf

OBJ_GF_DIR := $(BUILD_DIR)/obj_gfortran
MOD_GF_DIR := $(BUILD_DIR)/mod_gfortran
OBJ_NV_DIR := $(BUILD_DIR)/obj_nvfortran
MOD_NV_DIR := $(BUILD_DIR)/mod_nvfortran
OBJ_GPU_DIR := $(BUILD_DIR)/obj_gpu
MOD_GPU_DIR := $(BUILD_DIR)/mod_gpu

OBJS_GF := $(patsubst src/%.f90,$(OBJ_GF_DIR)/%.o,$(patsubst src/%.F90,$(OBJ_GF_DIR)/%.o,$(CORE_SRCS)))
OBJS_NV := $(patsubst src/%.f90,$(OBJ_NV_DIR)/%.o,$(patsubst src/%.F90,$(OBJ_NV_DIR)/%.o,$(CORE_SRCS)))
OBJS_GPU := $(patsubst src/%.f90,$(OBJ_GPU_DIR)/%.o,$(patsubst src/%.F90,$(OBJ_GPU_DIR)/%.o,$(CORE_SRCS))) \
            $(patsubst src/%.cuf,$(OBJ_GPU_DIR)/%.o,$(CUDA_SRCS))

LIB_GF := $(BUILD_DIR)/libfcorr_cpu_gfortran.so
LIB_NV := $(BUILD_DIR)/libfcorr_cpu_nvfortran.so
LIB_GPU := $(BUILD_DIR)/libfcorr_gpu.so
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

CLI_OBJS_GF := $(BUILD_DIR)/obj_gfortran/core/fc_kinds.o \
               $(patsubst src/%.f90,$(OBJ_GF_DIR)/%.o,$(CLI_SRCS))
CLI_OBJS_NV := $(BUILD_DIR)/obj_gpu/core/fc_kinds.o \
               $(patsubst src/%.f90,$(OBJ_GPU_DIR)/%.o,$(CLI_SRCS))

CLI3_OBJS_GF := $(BUILD_DIR)/obj_gfortran/core/fc_kinds.o \
                $(patsubst src/%.f90,$(OBJ_GF_DIR)/%.o,$(CLI3_SRCS))
CLI3_OBJS_NV := $(BUILD_DIR)/obj_gpu/core/fc_kinds.o \
                $(patsubst src/%.f90,$(OBJ_GPU_DIR)/%.o,$(CLI3_SRCS))

.PHONY: all cpu gfortran nvfortran gpu tie_lib fcorr2_cpu fcorr2_gpu fcorr2 fcorr3_cpu fcorr3_gpu fcorr3 test_fortran clean

all: gfortran nvfortran tie_lib

cpu: all

gfortran: $(LIB_GF) $(LIB_DEFAULT)

nvfortran: $(LIB_NV)

gpu: $(LIB_GPU)

tie_lib: $(LIB_TIE)

$(LIB_TIE): tests/tie_check_q128.f90
	@mkdir -p $(BUILD_DIR)
	$(GFORT) -O2 -ffp-contract=off -fPIC -shared $< -o $@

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

fcorr2_cpu: $(FCORR2_CPU)

fcorr2_gpu: $(FCORR2_GPU)

fcorr2: $(FCORR2)

fcorr3_cpu: $(FCORR3_CPU)

fcorr3_gpu: $(FCORR3_GPU)

fcorr3: $(FCORR3)

$(OBJ_GF_DIR)/cli/fc_io.o: $(OBJ_GF_DIR)/cli/fc_config.o
$(OBJ_GF_DIR)/cli/fc_estimators.o: $(OBJ_GF_DIR)/cli/fc_config.o $(OBJ_GF_DIR)/cli/fc_io.o
$(OBJ_GF_DIR)/cli/fc_estimators3.o: $(OBJ_GF_DIR)/cli/fc_config.o $(OBJ_GF_DIR)/cli/fc_estimators.o
$(OBJ_GF_DIR)/cli/fcorr2_main.o: $(OBJ_GF_DIR)/cli/fc_config.o $(OBJ_GF_DIR)/cli/fc_io.o $(OBJ_GF_DIR)/cli/fc_estimators.o
$(OBJ_GF_DIR)/cli/fcorr3_main.o: $(OBJ_GF_DIR)/cli/fc_config.o $(OBJ_GF_DIR)/cli/fc_io.o $(OBJ_GF_DIR)/cli/fc_estimators.o $(OBJ_GF_DIR)/cli/fc_estimators3.o
$(OBJ_GPU_DIR)/cli/fc_io.o: $(OBJ_GPU_DIR)/cli/fc_config.o
$(OBJ_GPU_DIR)/cli/fc_estimators.o: $(OBJ_GPU_DIR)/cli/fc_config.o $(OBJ_GPU_DIR)/cli/fc_io.o
$(OBJ_GPU_DIR)/cli/fc_estimators3.o: $(OBJ_GPU_DIR)/cli/fc_config.o $(OBJ_GPU_DIR)/cli/fc_estimators.o
$(OBJ_GPU_DIR)/cli/fcorr2_main.o: $(OBJ_GPU_DIR)/cli/fc_config.o $(OBJ_GPU_DIR)/cli/fc_io.o $(OBJ_GPU_DIR)/cli/fc_estimators.o
$(OBJ_GPU_DIR)/cli/fcorr3_main.o: $(OBJ_GPU_DIR)/cli/fc_config.o $(OBJ_GPU_DIR)/cli/fc_io.o $(OBJ_GPU_DIR)/cli/fc_estimators.o $(OBJ_GPU_DIR)/cli/fc_estimators3.o

$(FCORR2_CPU): $(CLI_OBJS_GF) $(LIB_GF)
	@mkdir -p $(BUILD_DIR)
	$(GFORT) $(CLI_OBJS_GF) -L$(BUILD_DIR) -lfcorr_cpu_gfortran -Wl,-rpath,'$$ORIGIN' -fopenmp -lm -o $@

$(FCORR2_GPU): $(CLI_OBJS_NV) $(LIB_GPU)
	@mkdir -p $(BUILD_DIR)
	$(NVFORT) $(CLI_OBJS_NV) -L$(BUILD_DIR) -lfcorr_gpu -Wl,-rpath,'$$ORIGIN' -mp -cuda -gpu=cc89,nofma,rdc -lm -o $@

$(FCORR2): $(FCORR2_GPU)
	ln -sf $(notdir $(FCORR2_GPU)) $@

$(FCORR3_CPU): $(CLI3_OBJS_GF) $(LIB_GF)
	@mkdir -p $(BUILD_DIR)
	$(GFORT) $(CLI3_OBJS_GF) -L$(BUILD_DIR) -lfcorr_cpu_gfortran -Wl,-rpath,'$$ORIGIN' -fopenmp -lm -o $@

$(FCORR3_GPU): $(CLI3_OBJS_NV) $(LIB_GPU)
	@mkdir -p $(BUILD_DIR)
	$(NVFORT) $(CLI3_OBJS_NV) -L$(BUILD_DIR) -lfcorr_gpu -Wl,-rpath,'$$ORIGIN' -mp -cuda -gpu=cc89,nofma,rdc -lm -o $@

$(FCORR3): $(FCORR3_GPU)
	ln -sf $(notdir $(FCORR3_GPU)) $@

$(OBJ_GF_DIR)/%.o: src/%.f90
	@mkdir -p $(dir $@) $(MOD_GF_DIR)
	$(GFORT) $(FFLAGS_GF) -J $(MOD_GF_DIR) -I $(MOD_GF_DIR) -c $< -o $@

$(OBJ_GF_DIR)/%.o: src/%.F90
	@mkdir -p $(dir $@) $(MOD_GF_DIR)
	$(GFORT) $(FFLAGS_GF) -J $(MOD_GF_DIR) -I $(MOD_GF_DIR) -c $< -o $@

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

$(OBJ_GPU_DIR)/%.o: src/%.cuf
	@mkdir -p $(dir $@) $(MOD_GPU_DIR)
	$(NVFORT) $(FFLAGS_GPU) -module $(MOD_GPU_DIR) -I $(MOD_GPU_DIR) -c $< -o $@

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
$(1)/core/fc_corr2.o: $(1)/core/fc_kinds.o $(1)/core/fc_math.o $(1)/core/fc_position.o $(1)/core/fc_tree.o $(1)/core/fc_field.o $(1)/core/fc_metric.o $(1)/core/fc_bintype.o $(1)/core/fc_project.o $(1)/core/fc_split.o
$(1)/core/fc_multipole.o: $(1)/core/fc_kinds.o $(1)/core/fc_math.o $(1)/core/fc_tree.o $(1)/core/fc_field.o $(1)/core/fc_metric.o $(1)/core/fc_bintype.o $(1)/core/fc_project.o $(1)/core/fc_split.o
$(1)/core/fc_corr3.o: $(1)/core/fc_kinds.o $(1)/core/fc_tree.o $(1)/core/fc_field.o $(1)/core/fc_metric.o $(1)/core/fc_bintype.o $(1)/core/fc_project.o $(1)/core/fc_multipole.o
$(1)/core/fc_near.o: $(1)/core/fc_kinds.o $(1)/core/fc_position.o $(1)/core/fc_tree.o $(1)/core/fc_field.o
$(1)/core/fc_sample.o: $(1)/core/fc_kinds.o $(1)/core/fc_math.o $(1)/core/fc_libm.o $(1)/core/fc_position.o $(1)/core/fc_tree.o $(1)/core/fc_field.o $(1)/core/fc_metric.o $(1)/core/fc_bintype.o $(1)/core/fc_corr2.o
$(1)/core/fc_kmeans.o: $(1)/core/fc_kinds.o $(1)/core/fc_math.o $(1)/core/fc_libm.o $(1)/core/fc_position.o $(1)/core/fc_tree.o $(1)/core/fc_field.o $(1)/core/fc_sample.o
$(1)/capi/fc_capi.o: $(1)/core/fc_kinds.o $(1)/core/fc_position.o $(1)/core/fc_field.o $(1)/core/fc_corr2.o $(1)/core/fc_multipole.o $(1)/core/fc_corr3.o $(1)/core/fc_near.o $(1)/core/fc_sample.o $(1)/core/fc_kmeans.o $(1)/core/fc_metric.o $(1)/core/fc_bintype.o
endef

$(eval $(call FC_MOD_DEPS,$(OBJ_GF_DIR)))
$(eval $(call FC_MOD_DEPS,$(OBJ_NV_DIR)))
$(eval $(call FC_MOD_DEPS,$(OBJ_GPU_DIR)))

$(OBJ_GPU_DIR)/cuda/fcd_device.o: $(OBJ_GPU_DIR)/core/fc_kinds.o $(OBJ_GPU_DIR)/core/fc_tree.o $(OBJ_GPU_DIR)/core/fc_field.o $(OBJ_GPU_DIR)/core/fc_math.o
$(OBJ_GPU_DIR)/cuda/fcd_reduce.o: $(OBJ_GPU_DIR)/core/fc_kinds.o
$(OBJ_GPU_DIR)/cuda/fcd_exact2.o: $(OBJ_GPU_DIR)/core/fc_kinds.o $(OBJ_GPU_DIR)/core/fc_math.o $(OBJ_GPU_DIR)/core/fc_tree.o $(OBJ_GPU_DIR)/core/fc_metric.o $(OBJ_GPU_DIR)/core/fc_bintype.o $(OBJ_GPU_DIR)/core/fc_project.o $(OBJ_GPU_DIR)/core/fc_corr2.o $(OBJ_GPU_DIR)/cuda/fcd_device.o $(OBJ_GPU_DIR)/cuda/fcd_reduce.o
$(OBJ_GPU_DIR)/cuda/fcd_frontier2.o: $(OBJ_GPU_DIR)/core/fc_kinds.o $(OBJ_GPU_DIR)/core/fc_math.o $(OBJ_GPU_DIR)/core/fc_tree.o $(OBJ_GPU_DIR)/core/fc_metric.o $(OBJ_GPU_DIR)/core/fc_bintype.o $(OBJ_GPU_DIR)/core/fc_project.o $(OBJ_GPU_DIR)/core/fc_corr2.o $(OBJ_GPU_DIR)/cuda/fcd_device.o $(OBJ_GPU_DIR)/cuda/fcd_reduce.o
$(OBJ_GPU_DIR)/cuda/fcd_corr3.o: $(OBJ_GPU_DIR)/core/fc_kinds.o $(OBJ_GPU_DIR)/core/fc_math.o $(OBJ_GPU_DIR)/core/fc_tree.o $(OBJ_GPU_DIR)/core/fc_metric.o $(OBJ_GPU_DIR)/core/fc_bintype.o $(OBJ_GPU_DIR)/core/fc_project.o $(OBJ_GPU_DIR)/core/fc_split.o $(OBJ_GPU_DIR)/core/fc_multipole.o $(OBJ_GPU_DIR)/cuda/fcd_device.o
$(OBJ_GPU_DIR)/capi/fc_capi.o: $(OBJ_GPU_DIR)/cuda/fcd_device.o $(OBJ_GPU_DIR)/cuda/fcd_exact2.o $(OBJ_GPU_DIR)/cuda/fcd_frontier2.o $(OBJ_GPU_DIR)/cuda/fcd_corr3.o

test_fortran: gfortran nvfortran
	@mkdir -p $(BUILD_DIR)/tests_gfortran $(BUILD_DIR)/tests_nvfortran
	$(GFORT) $(FFLAGS_GF) -I $(MOD_GF_DIR) tests/fortran/test_tree_core.f90 -L$(BUILD_DIR) -lfcorr_cpu_gfortran -Wl,-rpath,$(BUILD_DIR) -lm -o $(BUILD_DIR)/tests_gfortran/test_tree_core.bin
	$(NVFORT) $(FFLAGS_NV) -I $(MOD_NV_DIR) tests/fortran/test_tree_core.f90 -L$(BUILD_DIR) -lfcorr_cpu_nvfortran -Wl,-rpath,$(BUILD_DIR) -lm -o $(BUILD_DIR)/tests_nvfortran/test_tree_core.bin
	$(GFORT) $(FFLAGS_GF) -I $(MOD_GF_DIR) tests/fortran/test_corr2_core.f90 -L$(BUILD_DIR) -lfcorr_cpu_gfortran -Wl,-rpath,$(BUILD_DIR) -lm -o $(BUILD_DIR)/tests_gfortran/test_corr2_core.bin
	$(NVFORT) $(FFLAGS_NV) -I $(MOD_NV_DIR) tests/fortran/test_corr2_core.f90 -L$(BUILD_DIR) -lfcorr_cpu_nvfortran -Wl,-rpath,$(BUILD_DIR) -lm -o $(BUILD_DIR)/tests_nvfortran/test_corr2_core.bin
	$(GFORT) $(FFLAGS_GF) -I $(MOD_GF_DIR) tests/fortran/test_corr3_core.f90 -L$(BUILD_DIR) -lfcorr_cpu_gfortran -Wl,-rpath,$(BUILD_DIR) -lm -o $(BUILD_DIR)/tests_gfortran/test_corr3_core.bin
	$(NVFORT) $(FFLAGS_NV) -I $(MOD_NV_DIR) tests/fortran/test_corr3_core.f90 -L$(BUILD_DIR) -lfcorr_cpu_nvfortran -Wl,-rpath,$(BUILD_DIR) -lm -o $(BUILD_DIR)/tests_nvfortran/test_corr3_core.bin
	$(BUILD_DIR)/tests_gfortran/test_tree_core.bin
	$(BUILD_DIR)/tests_nvfortran/test_tree_core.bin
	$(BUILD_DIR)/tests_gfortran/test_corr2_core.bin
	$(BUILD_DIR)/tests_nvfortran/test_corr2_core.bin
	$(BUILD_DIR)/tests_gfortran/test_corr3_core.bin
	$(BUILD_DIR)/tests_nvfortran/test_corr3_core.bin

clean:
	rm -rf $(OBJ_GF_DIR) $(MOD_GF_DIR) $(OBJ_NV_DIR) $(MOD_NV_DIR) $(OBJ_GPU_DIR) $(MOD_GPU_DIR) $(BUILD_DIR)/tests_gfortran $(BUILD_DIR)/tests_nvfortran $(LIB_GF) $(LIB_NV) $(LIB_GPU) $(LIB_DEFAULT)
