! Smoke test (c): Shared .F90 module compiled by BOTH gfortran-15 and nvfortran
#ifdef _CUDA
#define FC_PURE_HD attributes(host,device)
#else
#define FC_PURE_HD pure
#endif

module smoke_dual_mod
  use iso_c_binding, only: c_double
  implicit none

  interface
    pure function c_sqrt(x) bind(C, name='sqrt')
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: c_sqrt
    end function c_sqrt

    pure function c_log(x) bind(C, name='log')
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: c_log
    end function c_log

    pure function c_asin(x) bind(C, name='asin')
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: c_asin
    end function c_asin

    pure function c_atan2(y, x) bind(C, name='atan2')
      import :: c_double
      real(c_double), value :: y, x
      real(c_double) :: c_atan2
    end function c_atan2

    pure subroutine c_sincos(x, s, c) bind(C, name='sincos')
      import :: c_double
      real(c_double), value :: x
      real(c_double), intent(out) :: s, c
    end subroutine c_sincos
  end interface

contains

  FC_PURE_HD subroutine host_geom_eval(ra, dec, x, y, z, r_val, log_r, ang)
    real(c_double), intent(in) :: ra, dec
    real(c_double), intent(out) :: x, y, z, r_val, log_r, ang
    real(c_double) :: s_ra, c_ra, s_dec, c_dec

    call c_sincos(ra, s_ra, c_ra)
    call c_sincos(dec, s_dec, c_dec)
    x = c_dec * c_ra
    y = c_dec * s_ra
    z = s_dec
    r_val = c_sqrt(x*x + y*y + z*z + 0.123456789012345d0)
    log_r = c_log(r_val)
    ang = c_atan2(y, x) + c_asin(0.5d0 * z)
  end subroutine host_geom_eval

end module smoke_dual_mod
