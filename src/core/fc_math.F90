! Dual host/device transcendental math wrapper.
! On host: delegates to glibc libm (fc_libm) for bit-level parity with TreeCorr.
! On CUDA device: uses CUDA libdevice Fortran intrinsics.
#ifdef _CUDA
#define FC_PURE_HD attributes(host,device) pure
#else
#define FC_PURE_HD pure
#endif

module fc_math
  use fc_kinds, only: dp
#ifndef _CUDA
#ifndef __GFORTRAN__
  use fc_libm, only: c_sqrt
#endif
  use fc_libm, only: c_log, c_asin, c_atan2, c_cos, c_acos, c_tan
#endif
  implicit none

contains

  FC_PURE_HD function fc_sqrt(x) result(y)
    real(dp), intent(in) :: x
    real(dp) :: y
#if defined(_CUDA) || defined(__GFORTRAN__)
    y = sqrt(x)
#else
    y = c_sqrt(x)
#endif
  end function fc_sqrt

  FC_PURE_HD function fc_ln(x) result(y)
    real(dp), intent(in) :: x
    real(dp) :: y
#ifdef _CUDA
    y = log(x)
#else
    y = c_log(x)
#endif
  end function fc_ln

  FC_PURE_HD function fc_asin(x) result(y)
    real(dp), intent(in) :: x
    real(dp) :: y
#ifdef _CUDA
    y = asin(x)
#else
    y = c_asin(x)
#endif
  end function fc_asin

  FC_PURE_HD function fc_atan2(y_in, x_in) result(res)
    real(dp), intent(in) :: y_in, x_in
    real(dp) :: res
#ifdef _CUDA
    res = atan2(y_in, x_in)
#else
    res = c_atan2(y_in, x_in)
#endif
  end function fc_atan2

  FC_PURE_HD function fc_cos(x) result(y)
    real(dp), intent(in) :: x
    real(dp) :: y
#ifdef _CUDA
    y = cos(x)
#else
    y = c_cos(x)
#endif
  end function fc_cos

  FC_PURE_HD function fc_acos(x) result(y)
    real(dp), intent(in) :: x
    real(dp) :: y
#ifdef _CUDA
    y = acos(x)
#else
    y = c_acos(x)
#endif
  end function fc_acos

  FC_PURE_HD function fc_tan(x) result(y)
    real(dp), intent(in) :: x
    real(dp) :: y
#ifdef _CUDA
    y = tan(x)
#else
    y = c_tan(x)
#endif
  end function fc_tan

end module fc_math
