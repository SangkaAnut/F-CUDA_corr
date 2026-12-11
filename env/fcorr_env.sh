# Source this file in build/test scripts or commands:
#   source env/fcorr_env.sh

if [ -z "${FCORR_ROOT:-}" ]; then
  _fcorr_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
  export FCORR_ROOT="$(cd "${_fcorr_script_dir}/.." && pwd)"
  unset _fcorr_script_dir
fi

if [ -z "${NVHPC_ROOT:-}" ]; then
  _fcorr_arch="$(uname -m)"
  _fcorr_nvhpc_cand="$(ls -d "${FCORR_ROOT}/.toolchain/hpc_sdk/Linux_${_fcorr_arch}/"* 2>/dev/null | sort -V | tail -n 1 || true)"
  if [ -z "${_fcorr_nvhpc_cand}" ] && [ -d "/opt/nvidia/hpc_sdk/Linux_${_fcorr_arch}" ]; then
    _fcorr_nvhpc_cand="$(ls -d "/opt/nvidia/hpc_sdk/Linux_${_fcorr_arch}/"* 2>/dev/null | sort -V | tail -n 1 || true)"
  fi
  if [ -z "${_fcorr_nvhpc_cand}" ] && command -v nvfortran >/dev/null 2>&1; then
    _fcorr_nv_bin="$(dirname "$(command -v nvfortran)")"
    _fcorr_nvhpc_cand="$(cd "${_fcorr_nv_bin}/../.." 2>/dev/null && pwd || true)"
    unset _fcorr_nv_bin
  fi
  if [ -n "${_fcorr_nvhpc_cand}" ]; then
    export NVHPC_ROOT="${_fcorr_nvhpc_cand}"
  fi
  unset _fcorr_arch _fcorr_nvhpc_cand
fi

if [ -d "${FCORR_ROOT}/.venv/bin" ]; then
  case ":${PATH}:" in
    *":${FCORR_ROOT}/.venv/bin:"*) ;;
    *) export PATH="${FCORR_ROOT}/.venv/bin:${PATH}" ;;
  esac
fi

if [ -n "${NVHPC_ROOT:-}" ] && [ -d "${NVHPC_ROOT}/compilers/bin" ]; then
  case ":${PATH}:" in
    *":${NVHPC_ROOT}/compilers/bin:"*) ;;
    *) export PATH="${NVHPC_ROOT}/compilers/bin:${PATH}" ;;
  esac
fi

_fcorr_ld_prepend=""
if [ -d "/usr/lib/wsl/lib" ]; then
  _fcorr_ld_prepend="/usr/lib/wsl/lib"
  for _wsl_jit in /usr/lib/wsl/drivers/*/libnvidia-ptxjitcompiler.so.1; do
    if [ -e "${_wsl_jit}" ]; then
      _fcorr_ld_prepend="${_fcorr_ld_prepend}:$(dirname "${_wsl_jit}")"
      break
    fi
  done
  unset _wsl_jit
fi

if [ -n "${NVHPC_ROOT:-}" ]; then
  [ -d "${NVHPC_ROOT}/compilers/lib" ] && _fcorr_ld_prepend="${_fcorr_ld_prepend:+${_fcorr_ld_prepend}:}${NVHPC_ROOT}/compilers/lib"
  [ -d "${NVHPC_ROOT}/cuda/lib64" ] && _fcorr_ld_prepend="${_fcorr_ld_prepend:+${_fcorr_ld_prepend}:}${NVHPC_ROOT}/cuda/lib64"
fi

if [ -n "${_fcorr_ld_prepend}" ]; then
  export LD_LIBRARY_PATH="${_fcorr_ld_prepend}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
unset _fcorr_ld_prepend

if [ -n "${NVHPC_ROOT:-}" ] && [ -d "${NVHPC_ROOT}/compilers/man" ]; then
  export MANPATH="${NVHPC_ROOT}/compilers/man${MANPATH:+:${MANPATH}}"
fi

export OMPI_MCA_btl="${OMPI_MCA_btl:-self,vader}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-${FCORR_ROOT}/.toolchain/uv-python}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${FCORR_ROOT}/.toolchain/uv-cache}"

if [ -d "${FCORR_ROOT}/python" ]; then
  case ":${PYTHONPATH:-}:" in
    *":${FCORR_ROOT}/python:"*) ;;
    *) export PYTHONPATH="${FCORR_ROOT}/python${PYTHONPATH:+:${PYTHONPATH}}" ;;
  esac
fi
