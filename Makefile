# Makefile for fcorr (CPU reference core + C ABI; gfortran-15 and nvfortran)

SHELL := /bin/bash
ROOT_DIR := .
BUILD_DIR := build

GFORT ?= gfortran-15
NVFORT ?= nvfortran

FFLAGS_GF := -O2 -ffp-contract=off -fopenmp -fPIC -cpp -Wall -Wno-unused-dummy-argument
LDFLAGS_GF := -fopenmp -shared -lm

FFLAGS_NV := -O2 -Kieee -Mnofma -mp -fPIC -Mpreprocess
LDFLAGS_NV := -mp -shared -lm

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
	src/core/fc_near.f90 \
	src/core/fc_sample.f90 \
	src/core/fc_kmeans.f90 \
	src/capi/fc_capi.f90

OBJ_GF_DIR := $(BUILD_DIR)/obj_gfortran
MOD_GF_DIR := $(BUILD_DIR)/mod_gfortran
OBJ_NV_DIR := $(BUILD_DIR)/obj_nvfortran
MOD_NV_DIR := $(BUILD_DIR)/mod_nvfortran

OBJS_GF := $(patsubst src/%.f90,$(OBJ_GF_DIR)/%.o,$(patsubst src/%.F90,$(OBJ_GF_DIR)/%.o,$(CORE_SRCS)))
OBJS_NV := $(patsubst src/%.f90,$(OBJ_NV_DIR)/%.o,$(patsubst src/%.F90,$(OBJ_NV_DIR)/%.o,$(CORE_SRCS)))

LIB_GF := $(BUILD_DIR)/libfcorr_cpu_gfortran.so
LIB_NV := $(BUILD_DIR)/libfcorr_cpu_nvfortran.so
LIB_DEFAULT := $(BUILD_DIR)/libfcorr_cpu.so
LIB_TIE := $(BUILD_DIR)/libtie_check_q128.so

.PHONY: all cpu gfortran nvfortran tie_lib test_fortran clean

all: gfortran nvfortran tie_lib

cpu: all

gfortran: $(LIB_GF) $(LIB_DEFAULT)

nvfortran: $(LIB_NV)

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
$(1)/core/fc_bintype.o: $(1)/core/fc_kinds.o $(1)/core/fc_math.o $(1)/core/fc_position.o
$(1)/core/fc_project.o: $(1)/core/fc_kinds.o $(1)/core/fc_math.o $(1)/core/fc_position.o
$(1)/core/fc_corr2.o: $(1)/core/fc_kinds.o $(1)/core/fc_math.o $(1)/core/fc_position.o $(1)/core/fc_tree.o $(1)/core/fc_field.o $(1)/core/fc_metric.o $(1)/core/fc_bintype.o $(1)/core/fc_project.o $(1)/core/fc_split.o
$(1)/core/fc_near.o: $(1)/core/fc_kinds.o $(1)/core/fc_position.o $(1)/core/fc_tree.o $(1)/core/fc_field.o
$(1)/core/fc_sample.o: $(1)/core/fc_kinds.o $(1)/core/fc_math.o $(1)/core/fc_libm.o $(1)/core/fc_position.o $(1)/core/fc_tree.o $(1)/core/fc_field.o $(1)/core/fc_metric.o $(1)/core/fc_bintype.o $(1)/core/fc_corr2.o
$(1)/core/fc_kmeans.o: $(1)/core/fc_kinds.o $(1)/core/fc_math.o $(1)/core/fc_libm.o $(1)/core/fc_position.o $(1)/core/fc_tree.o $(1)/core/fc_field.o $(1)/core/fc_sample.o
$(1)/capi/fc_capi.o: $(1)/core/fc_kinds.o $(1)/core/fc_position.o $(1)/core/fc_field.o $(1)/core/fc_corr2.o $(1)/core/fc_near.o $(1)/core/fc_sample.o $(1)/core/fc_kmeans.o $(1)/core/fc_metric.o $(1)/core/fc_bintype.o
endef

$(eval $(call FC_MOD_DEPS,$(OBJ_GF_DIR)))
$(eval $(call FC_MOD_DEPS,$(OBJ_NV_DIR)))

test_fortran: gfortran nvfortran
	@mkdir -p $(BUILD_DIR)/tests_gfortran $(BUILD_DIR)/tests_nvfortran
	$(GFORT) $(FFLAGS_GF) -I $(MOD_GF_DIR) tests/fortran/test_tree_core.f90 -L$(BUILD_DIR) -lfcorr_cpu_gfortran -Wl,-rpath,$(BUILD_DIR) -lm -o $(BUILD_DIR)/tests_gfortran/test_tree_core.bin
	$(NVFORT) $(FFLAGS_NV) -I $(MOD_NV_DIR) tests/fortran/test_tree_core.f90 -L$(BUILD_DIR) -lfcorr_cpu_nvfortran -Wl,-rpath,$(BUILD_DIR) -lm -o $(BUILD_DIR)/tests_nvfortran/test_tree_core.bin
	$(GFORT) $(FFLAGS_GF) -I $(MOD_GF_DIR) tests/fortran/test_corr2_core.f90 -L$(BUILD_DIR) -lfcorr_cpu_gfortran -Wl,-rpath,$(BUILD_DIR) -lm -o $(BUILD_DIR)/tests_gfortran/test_corr2_core.bin
	$(NVFORT) $(FFLAGS_NV) -I $(MOD_NV_DIR) tests/fortran/test_corr2_core.f90 -L$(BUILD_DIR) -lfcorr_cpu_nvfortran -Wl,-rpath,$(BUILD_DIR) -lm -o $(BUILD_DIR)/tests_nvfortran/test_corr2_core.bin
	$(BUILD_DIR)/tests_gfortran/test_tree_core.bin
	$(BUILD_DIR)/tests_nvfortran/test_tree_core.bin
	$(BUILD_DIR)/tests_gfortran/test_corr2_core.bin
	$(BUILD_DIR)/tests_nvfortran/test_corr2_core.bin

clean:
	rm -rf $(OBJ_GF_DIR) $(MOD_GF_DIR) $(OBJ_NV_DIR) $(MOD_NV_DIR) $(BUILD_DIR)/tests_gfortran $(BUILD_DIR)/tests_nvfortran $(LIB_GF) $(LIB_NV) $(LIB_DEFAULT)
