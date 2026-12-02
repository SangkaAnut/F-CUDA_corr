! Position utilities: Sphere normalization, Periodic wrap, GenerateXYZ.
! Ported from reference/TreeCorr-5.1.4/include/Position.h and src/KMeans.cpp
#ifdef _CUDA
#define FC_PURE_HD attributes(host,device)
#else
#define FC_PURE_HD pure
#endif

module fc_position
  use fc_kinds, only: dp, i64, FC_FLAT, FC_THREED, FC_SPHERE
  use fc_math, only: fc_sqrt
#ifndef _CUDA
  use fc_libm, only: c_sincos
#endif
  implicit none

contains

  FC_PURE_HD subroutine fc_normalize_sphere(x, y, z)
    real(dp), intent(inout) :: x, y, z
    real(dp) :: n

    n = fc_sqrt(x*x + y*y + z*z)
    if (n == 0.0_dp) then
      x = 1.0_dp
      y = 0.0_dp
      z = 0.0_dp
    else
      x = x / n
      y = y / n
      z = z / n
    end if
  end subroutine fc_normalize_sphere

  FC_PURE_HD subroutine fc_periodic_wrap_2d(dx, dy, xp, yp)
    real(dp), intent(inout) :: dx, dy
    real(dp), intent(in) :: xp, yp
    real(dp) :: hxp, hyp

    if (xp > 0.0_dp) then
      hxp = xp / 2.0_dp
      do while (dx > hxp)
        dx = dx - xp
      end do
      do while (dx < -hxp)
        dx = dx + xp
      end do
    end if
    if (yp > 0.0_dp) then
      hyp = yp / 2.0_dp
      do while (dy > hyp)
        dy = dy - yp
      end do
      do while (dy < -hyp)
        dy = dy + yp
      end do
    end if
  end subroutine fc_periodic_wrap_2d

  FC_PURE_HD subroutine fc_periodic_wrap_3d(dx, dy, dz, xp, yp, zp)
    real(dp), intent(inout) :: dx, dy, dz
    real(dp), intent(in) :: xp, yp, zp
    real(dp) :: hxp, hyp, hzp

    if (xp > 0.0_dp) then
      hxp = xp / 2.0_dp
      do while (dx > hxp)
        dx = dx - xp
      end do
      do while (dx < -hxp)
        dx = dx + xp
      end do
    end if
    if (yp > 0.0_dp) then
      hyp = yp / 2.0_dp
      do while (dy > hyp)
        dy = dy - yp
      end do
      do while (dy < -hyp)
        dy = dy + yp
      end do
    end if
    if (zp > 0.0_dp) then
      hzp = zp / 2.0_dp
      do while (dz > hzp)
        dz = dz - zp
      end do
      do while (dz < -hzp)
        dz = dz + zp
      end do
    end if
  end subroutine fc_periodic_wrap_3d

#ifndef _CUDA
  subroutine fc_generate_xyz(n, ra, dec, r, has_r, x, y, z)
    integer(i64), intent(in) :: n
    real(dp), intent(in) :: ra(n), dec(n), r(*)
    logical, intent(in) :: has_r
    real(dp), intent(out) :: x(n), y(n), z(n)
    integer(i64) :: i
    real(dp) :: sr, cr, sd, cd, xi, yi, zi

    !$omp parallel do schedule(static) private(i, sr, cr, sd, cd, xi, yi, zi)
    do i = 1_i64, n
      call c_sincos(ra(i), sr, cr)
      call c_sincos(dec(i), sd, cd)
      xi = cd * cr
      yi = cd * sr
      zi = sd
      if (has_r) then
        xi = xi * r(i)
        yi = yi * r(i)
        zi = zi * r(i)
      end if
      x(i) = xi
      y(i) = yi
      z(i) = zi
    end do
    !$omp end parallel do
  end subroutine fc_generate_xyz
#endif

end module fc_position
