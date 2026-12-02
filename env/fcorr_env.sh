# Source this file in build/test scripts or commands:
#   source /home/anut/F-CUDA_corr/env/fcorr_env.sh

export FCORR_ROOT="/home/anut/F-CUDA_corr"
export NVHPC_ROOT="${FCORR_ROOT}/.toolchain/hpc_sdk/Linux_x86_64/26.9"

if [ -d "${FCORR_ROOT}/.venv/bin" ]; then
  case ":${PATH}:" in
    *":${FCORR_ROOT}/.venv/bin:"*) ;;
    *) export PATH="${FCORR_ROOT}/.venv/bin:${PATH}" ;;
  esac
fi

if [ -d "${NVHPC_ROOT}/compilers/bin" ]; then
  case ":${PATH}:" in
    *":${NVHPC_ROOT}/compilers/bin:"*) ;;
    *) export PATH="${NVHPC_ROOT}/compilers/bin:${PATH}" ;;
  esac
fi

_FCORR_WSL_LIBS="/usr/lib/wsl/lib"
for _wsl_jit in /usr/lib/wsl/drivers/*/libnvidia-ptxjitcompiler.so.1; do
  if [ -e "${_wsl_jit}" ]; then
    _FCORR_WSL_LIBS="${_FCORR_WSL_LIBS}:$(dirname "${_wsl_jit}")"
    break
  fi
done
unset _wsl_jit

export LD_LIBRARY_PATH="${_FCORR_WSL_LIBS}:${NVHPC_ROOT}/compilers/lib:${NVHPC_ROOT}/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
unset _FCORR_WSL_LIBS
export MANPATH="${NVHPC_ROOT}/compilers/man${MANPATH:+:${MANPATH}}"

export OMPI_MCA_btl="self,vader"
export UV_PYTHON_INSTALL_DIR="${FCORR_ROOT}/.toolchain/uv-python"
export UV_CACHE_DIR="${FCORR_ROOT}/.toolchain/uv-cache"

if [ -d "${FCORR_ROOT}/python" ]; then
  case ":${PYTHONPATH:-}:" in
    *":${FCORR_ROOT}/python:"*) ;;
    *) export PYTHONPATH="${FCORR_ROOT}/python${PYTHONPATH:+:${PYTHONPATH}}" ;;
  esac
fi
