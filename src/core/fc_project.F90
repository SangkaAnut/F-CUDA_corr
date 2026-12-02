! Spin-s projections for Flat, Sphere, ThreeD and both_complex_prod.
! Ported from reference/TreeCorr-5.1.4/include/ProjectHelper.h
! Copyright (c) 2003-2024 by Mike Jarvis (TreeCorr LICENSE)
#ifdef _CUDA
#define FC_PURE_HD attributes(host,device) pure
#else
#define FC_PURE_HD pure
#endif

module fc_project
  use fc_kinds, only: dp, i32, FC_FLAT, FC_THREED, FC_SPHERE, &
                      FC_ZDATA, FC_VDATA, FC_GDATA, FC_TDATA, FC_QDATA
  use fc_math, only: fc_sqrt
  use fc_position, only: fc_normalize_sphere
  implicit none

contains

  FC_PURE_HD subroutine fc_expmsialpha(dtype, rx, ry, er, ei)
    integer(i32), intent(in) :: dtype
    real(dp), intent(in) :: rx, ry
    real(dp), intent(out) :: er, ei
    real(dp) :: n2, n, r2r, r2i, r3r, r3i, r4r, r4i

    select case (dtype)
    case (FC_ZDATA)
      er = 1.0_dp
      ei = 0.0_dp
    case (FC_VDATA)
      n2 = rx*rx + ry*ry
      if (n2 <= 0.0_dp) n2 = 1.0_dp
      n = fc_sqrt(n2)
      er = rx / n
      ei = -ry / n
    case (FC_GDATA)
      n2 = rx*rx + ry*ry
      if (n2 <= 0.0_dp) n2 = 1.0_dp
      r2r = rx*rx - ry*ry
      r2i = 2.0_dp * rx * ry
      er = r2r / n2
      ei = -r2i / n2
    case (FC_TDATA)
      r2r = rx*rx - ry*ry
      r2i = 2.0_dp * rx * ry
      r3r = r2r*rx - r2i*ry
      r3i = r2r*ry + r2i*rx
      n2 = r3r*r3r + r3i*r3i
      if (n2 <= 0.0_dp) n2 = 1.0_dp
      n = fc_sqrt(n2)
      er = r3r / n
      ei = -r3i / n
    case (FC_QDATA)
      r2r = rx*rx - ry*ry
      r2i = 2.0_dp * rx * ry
      n2 = r2r*r2r + r2i*r2i
      if (n2 <= 0.0_dp) n2 = 1.0_dp
      r4r = r2r*r2r - r2i*r2i
      r4i = 2.0_dp * r2r * r2i
      er = r4r / n2
      ei = -r4i / n2
    case default
      er = 1.0_dp
      ei = 0.0_dp
    end select
  end subroutine fc_expmsialpha

  FC_PURE_HD subroutine fc_calculate_direction_sphere(x1, y1, z1, x2, y2, z2, dr, di)
    real(dp), intent(in) :: x1, y1, z1, x2, y2, z2
    real(dp), intent(out) :: dr, di
    real(dp) :: dx, dy, dz, dsq, cosA, sinA

    dx = x1 - x2
    dy = y1 - y2
    dz = z1 - z2
    dsq = dx*dx + dy*dy + dz*dz
    cosA = (z1 - z2) + 0.5_dp * z2 * dsq
    sinA = y1 * x2 - x1 * y2
    dr = sinA
    di = -cosA
  end subroutine fc_calculate_direction_sphere

  FC_PURE_HD subroutine fc_project_one(coord, dtype2, x1, y1, z1, x2, y2, z2, &
                                       dx12, dy12, dz12, z2r, z2i)
    integer(i32), intent(in) :: coord, dtype2
    real(dp), intent(in) :: x1, y1, z1, x2, y2, z2, dx12, dy12, dz12
    real(dp), intent(inout) :: z2r, z2i
    real(dp) :: rx, ry, er, ei, nr, ni
    real(dp) :: q1x, q1y, q1z, q2x, q2y, q2z

    if (coord == FC_FLAT) then
      call fc_expmsialpha(dtype2, dx12, dy12, er, ei)
    else if (coord == FC_SPHERE) then
      call fc_calculate_direction_sphere(x1, y1, z1, x2, y2, z2, rx, ry)
      call fc_expmsialpha(dtype2, rx, ry, er, ei)
    else
      q1x = x1; q1y = y1; q1z = z1
      call fc_normalize_sphere(q1x, q1y, q1z)
      q2x = x1 + dx12; q2y = y1 + dy12; q2z = z1 + dz12
      call fc_normalize_sphere(q2x, q2y, q2z)
      call fc_calculate_direction_sphere(q1x, q1y, q1z, q2x, q2y, q2z, rx, ry)
      call fc_expmsialpha(dtype2, rx, ry, er, ei)
    end if
    nr = z2r * er - z2i * ei
    ni = z2r * ei + z2i * er
    z2r = nr
    z2i = ni
  end subroutine fc_project_one

  FC_PURE_HD subroutine fc_project_two(coord, dtype1, dtype2, x1, y1, z1, x2, y2, z2, &
                                       dx12, dy12, dz12, z1r, z1i, z2r, z2i)
    integer(i32), intent(in) :: coord, dtype1, dtype2
    real(dp), intent(in) :: x1, y1, z1, x2, y2, z2, dx12, dy12, dz12
    real(dp), intent(inout) :: z1r, z1i, z2r, z2i
    real(dp) :: rx, ry, er, ei, nr, ni
    real(dp) :: rx2, ry2, er2, ei2
    real(dp) :: q1x, q1y, q1z, q2x, q2y, q2z

    if (coord == FC_FLAT) then
      call fc_expmsialpha(dtype1, dx12, dy12, er, ei)
      nr = z1r * er - z1i * ei
      ni = z1r * ei + z1i * er
      z1r = nr; z1i = ni
      if (dtype2 == dtype1) then
        er2 = er; ei2 = ei
      else
        call fc_expmsialpha(dtype2, dx12, dy12, er2, ei2)
      end if
      nr = z2r * er2 - z2i * ei2
      ni = z2r * ei2 + z2i * er2
      z2r = nr; z2i = ni
    else if (coord == FC_SPHERE) then
      call fc_calculate_direction_sphere(x1, y1, z1, x2, y2, z2, rx, ry)
      call fc_expmsialpha(dtype2, rx, ry, er, ei)
      nr = z2r * er - z2i * ei
      ni = z2r * ei + z2i * er
      z2r = nr; z2i = ni

      call fc_calculate_direction_sphere(x2, y2, z2, x1, y1, z1, rx2, ry2)
      call fc_expmsialpha(dtype1, rx2, ry2, er2, ei2)
      nr = z1r * er2 - z1i * ei2
      ni = z1r * ei2 + z1i * er2
      if (dtype1 == FC_VDATA .or. dtype1 == FC_TDATA) then
        z1r = -nr; z1i = -ni
      else
        z1r = nr; z1i = ni
      end if
    else
      q1x = x1; q1y = y1; q1z = z1
      call fc_normalize_sphere(q1x, q1y, q1z)
      q2x = x1 + dx12; q2y = y1 + dy12; q2z = z1 + dz12
      call fc_normalize_sphere(q2x, q2y, q2z)

      call fc_calculate_direction_sphere(q1x, q1y, q1z, q2x, q2y, q2z, rx, ry)
      call fc_expmsialpha(dtype2, rx, ry, er, ei)
      nr = z2r * er - z2i * ei
      ni = z2r * ei + z2i * er
      z2r = nr; z2i = ni

      call fc_calculate_direction_sphere(q2x, q2y, q2z, q1x, q1y, q1z, rx2, ry2)
      call fc_expmsialpha(dtype1, rx2, ry2, er2, ei2)
      nr = z1r * er2 - z1i * ei2
      ni = z1r * ei2 + z1i * er2
      if (dtype1 == FC_VDATA .or. dtype1 == FC_TDATA) then
        z1r = -nr; z1i = -ni
      else
        z1r = nr; z1i = ni
      end if
    end if
  end subroutine fc_project_two

  ! Replicates both_complex_prod(z1, z2) returning z1*z2 and conj(z1)*z2
  FC_PURE_HD subroutine fc_both_complex_prod(z1r, z1i, z2r, z2i, p_r, p_i, cp_r, cp_i)
    real(dp), intent(in) :: z1r, z1i, z2r, z2i
    real(dp), intent(out) :: p_r, p_i, cp_r, cp_i
    real(dp) :: z1rz2r, z1rz2i, z1iz2r, z1iz2i

    z1rz2r = z1r * z2r
    z1rz2i = z1r * z2i
    z1iz2r = z1i * z2r
    z1iz2i = z1i * z2i

    p_r  = z1rz2r - z1iz2i
    p_i  = z1rz2i + z1iz2r
    cp_r = z1rz2r + z1iz2i
    cp_i = z1rz2i - z1iz2r
  end subroutine fc_both_complex_prod

end module fc_project
