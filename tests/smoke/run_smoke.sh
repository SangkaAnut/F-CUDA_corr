#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
source "${ROOT_DIR}/env/fcorr_env.sh"

BUILD_DIR="${ROOT_DIR}/build/smoke"
mkdir -p "${BUILD_DIR}"

echo "=== Toolchain versions ==="
nvfortran --version
gfortran-15 --version | head -n 2
python --version

echo ""
echo "=== (a) CUDA Fortran real(8) atomicAdd on RTX 4060 (cc89, nofma) ==="
nvfortran -O2 -Mnofma -cuda -gpu=cc89,nofma \
  "${SCRIPT_DIR}/smoke_cuda_atomic.cuf" \
  -o "${BUILD_DIR}/smoke_cuda_atomic.bin"
"${BUILD_DIR}/smoke_cuda_atomic.bin"

echo ""
echo "=== (b) WDDM watchdog probe (~3.2s kernel + 0.1s recovery check) ==="
nvfortran -O2 -Mnofma -cuda -gpu=cc89,nofma \
  "${SCRIPT_DIR}/smoke_wddm_watchdog.cuf" \
  -o "${BUILD_DIR}/smoke_wddm_watchdog.bin"
set +e
"${BUILD_DIR}/smoke_wddm_watchdog.bin"
rc_long=$?
set -e
echo "long_kernel_exit_code=${rc_long}"
"${BUILD_DIR}/smoke_wddm_watchdog.bin" short

echo ""
echo "=== (c) Dual compiler build (.F90 + FC_PURE_HD + iso_c_binding libm) ==="
gfortran-15 -O2 -ffp-contract=off -J "${BUILD_DIR}" -I "${BUILD_DIR}" \
  "${SCRIPT_DIR}/smoke_dual_mod.F90" "${SCRIPT_DIR}/smoke_dual_main.f90" \
  -lm -o "${BUILD_DIR}/smoke_dual_gf.bin"
nvfortran -O2 -Mnofma -module "${BUILD_DIR}" -I "${BUILD_DIR}" \
  "${SCRIPT_DIR}/smoke_dual_mod.F90" "${SCRIPT_DIR}/smoke_dual_main.f90" \
  -o "${BUILD_DIR}/smoke_dual_nv.bin"
out_gf="$("${BUILD_DIR}/smoke_dual_gf.bin" | tr -s ' ')"
out_nv="$("${BUILD_DIR}/smoke_dual_nv.bin" | tr -s ' ')"
echo "gfortran-15: ${out_gf}"
echo "nvfortran:   ${out_nv}"
if [ "${out_gf}" != "${out_nv}" ]; then
  echo "ERROR: bit-level mismatch between gfortran-15 and nvfortran"
  exit 1
fi
echo "PASS: bit-identical dual-compiler output"

echo ""
echo "=== (d) nvfortran shared library via Python ctypes ==="
nvfortran -O2 -Mnofma -fPIC -shared \
  "${SCRIPT_DIR}/smoke_ctypes.f90" \
  -o "${SCRIPT_DIR}/libsmoke_ctypes.so"
python "${SCRIPT_DIR}/test_ctypes.py"

echo ""
echo "=== (e) 2-rank mpirun in sandbox (OMPI_MCA_btl=self,vader) ==="
/usr/bin/mpirun -np 2 "${ROOT_DIR}/.venv/bin/python" "${SCRIPT_DIR}/smoke_mpi.py"

echo ""
echo "ALL_SMOKE_TESTS_DONE"
