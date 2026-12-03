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

  ! ProjectHelper::ExpIPhi (ProjectHelper.h:261, 531, 698)
  FC_PURE_HD subroutine fc_expiphi(coord, x1, y1, z1, x2, y2, z2, r, dx12, dy12, dz12, zr, zi)
    integer(i32), intent(in) :: coord
    real(dp), intent(in) :: x1, y1, z1, x2, y2, z2, r, dx12, dy12, dz12
    real(dp), intent(out) :: zr, zi
    real(dp) :: dr, di, sn, n, q1x, q1y, q1z, q2x, q2y, q2z

    if (coord == FC_FLAT) then
      zr = dx12 / r
      zi = dy12 / r
    else if (coord == FC_SPHERE) then
      call fc_calculate_direction_sphere(x2, y2, z2, x1, y1, z1, dr, di)
      sn = dr*dr + di*di
      if (sn <= 0.0_dp) sn = 1.0_dp
      n = fc_sqrt(sn)
      zr = dr / n
      zi = di / n
    else
      q1x = x1; q1y = y1; q1z = z1
      call fc_normalize_sphere(q1x, q1y, q1z)
      q2x = x1 + dx12; q2y = y1 + dy12; q2z = z1 + dz12
      call fc_normalize_sphere(q2x, q2y, q2z)
      call fc_calculate_direction_sphere(q2x, q2y, q2z, q1x, q1y, q1z, dr, di)
      sn = dr*dr + di*di
      if (sn <= 0.0_dp) sn = 1.0_dp
      n = fc_sqrt(sn)
      zr = dr / n
      zi = di / n
    end if
  end subroutine fc_expiphi

  ! ProjectHelper::ProjectWithSq (ProjectHelper.h:117, 357, 565)
  FC_PURE_HD subroutine fc_project_with_sq(coord, dtype2, x1, y1, z1, x2, y2, z2, &
                                           dx12, dy12, dz12, z2r, z2i, z2sqr, z2sqi)
    integer(i32), intent(in) :: coord, dtype2
    real(dp), intent(in) :: x1, y1, z1, x2, y2, z2, dx12, dy12, dz12
    real(dp), intent(inout) :: z2r, z2i, z2sqr, z2sqi
    real(dp) :: rx, ry, er, ei, esqr, esqi, nr, ni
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
    z2r = nr; z2i = ni
    esqr = er * er - ei * ei
    esqi = 2.0_dp * er * ei
    nr = z2sqr * esqr - z2sqi * esqi
    ni = z2sqr * esqi + z2sqi * esqr
    z2sqr = nr; z2sqi = ni
  end subroutine fc_project_with_sq

  ! 3-point centroid projection for 1 complex vertex z3 (ProjectHelper.h:170, 406, 614)
  FC_PURE_HD subroutine fc_project3_centroid_1(coord, d3, &
      x1, y1, z1, x2, y2, z2, x3, y3, z3, &
      dx12, dy12, dz12, dx13, dy13, dz13, g3r, g3i)
    integer(i32), intent(in) :: coord, d3
    real(dp), intent(in) :: x1, y1, z1, x2, y2, z2, x3, y3, z3
    real(dp), intent(in) :: dx12, dy12, dz12, dx13, dy13, dz13
    real(dp), intent(inout) :: g3r, g3i
    real(dp) :: p2x, p2y, p3x, p3y, cenx, ceny, cenz, rx, ry, er, ei, nr, ni
    real(dp) :: q1x, q1y, q1z, q2x, q2y, q2z, q3x, q3y, q3z

    if (coord == FC_FLAT) then
      p2x = x1 + dx12; p2y = y1 + dy12
      p3x = x1 + dx13; p3y = y1 + dy13
      cenx = (x1 + p2x + p3x) / 3.0_dp
      ceny = (y1 + p2y + p3y) / 3.0_dp
      call fc_expmsialpha(d3, cenx - p3x, ceny - p3y, er, ei)
    else if (coord == FC_SPHERE) then
      cenx = (x1 + x2 + x3) / 3.0_dp
      ceny = (y1 + y2 + y3) / 3.0_dp
      cenz = (z1 + z2 + z3) / 3.0_dp
      call fc_normalize_sphere(cenx, ceny, cenz)
      call fc_calculate_direction_sphere(cenx, ceny, cenz, x3, y3, z3, rx, ry)
      call fc_expmsialpha(d3, rx, ry, er, ei)
    else
      q1x = x1; q1y = y1; q1z = z1
      call fc_normalize_sphere(q1x, q1y, q1z)
      q2x = x1 + dx12; q2y = y1 + dy12; q2z = z1 + dz12
      call fc_normalize_sphere(q2x, q2y, q2z)
      q3x = x1 + dx13; q3y = y1 + dy13; q3z = z1 + dz13
      call fc_normalize_sphere(q3x, q3y, q3z)
      cenx = (q1x + q2x + q3x) / 3.0_dp
      ceny = (q1y + q2y + q3y) / 3.0_dp
      cenz = (q1z + q2z + q3z) / 3.0_dp
      call fc_normalize_sphere(cenx, ceny, cenz)
      call fc_normalize_sphere(cenx, ceny, cenz)
      call fc_calculate_direction_sphere(cenx, ceny, cenz, q3x, q3y, q3z, rx, ry)
      call fc_expmsialpha(d3, rx, ry, er, ei)
    end if
    nr = g3r * er - g3i * ei
    ni = g3r * ei + g3i * er
    g3r = nr; g3i = ni
  end subroutine fc_project3_centroid_1

  ! 3-point centroid projection for 2 complex vertices z2, z3 (ProjectHelper.h:184, 418, 629)
  FC_PURE_HD subroutine fc_project3_centroid_2(coord, d2, d3, &
      x1, y1, z1, x2, y2, z2, x3, y3, z3, &
      dx12, dy12, dz12, dx13, dy13, dz13, g2r, g2i, g3r, g3i)
    integer(i32), intent(in) :: coord, d2, d3
    real(dp), intent(in) :: x1, y1, z1, x2, y2, z2, x3, y3, z3
    real(dp), intent(in) :: dx12, dy12, dz12, dx13, dy13, dz13
    real(dp), intent(inout) :: g2r, g2i, g3r, g3i
    real(dp) :: p2x, p2y, p3x, p3y, cenx, ceny, cenz, rx, ry, er, ei, nr, ni
    real(dp) :: q1x, q1y, q1z, q2x, q2y, q2z, q3x, q3y, q3z

    if (coord == FC_FLAT) then
      p2x = x1 + dx12; p2y = y1 + dy12
      p3x = x1 + dx13; p3y = y1 + dy13
      cenx = (x1 + p2x + p3x) / 3.0_dp
      ceny = (y1 + p2y + p3y) / 3.0_dp
      call fc_expmsialpha(d2, cenx - p2x, ceny - p2y, er, ei)
      nr = g2r * er - g2i * ei; ni = g2r * ei + g2i * er; g2r = nr; g2i = ni
      call fc_expmsialpha(d3, cenx - p3x, ceny - p3y, er, ei)
      nr = g3r * er - g3i * ei; ni = g3r * ei + g3i * er; g3r = nr; g3i = ni
    else if (coord == FC_SPHERE) then
      cenx = (x1 + x2 + x3) / 3.0_dp
      ceny = (y1 + y2 + y3) / 3.0_dp
      cenz = (z1 + z2 + z3) / 3.0_dp
      call fc_normalize_sphere(cenx, ceny, cenz)
      call fc_calculate_direction_sphere(cenx, ceny, cenz, x2, y2, z2, rx, ry)
      call fc_expmsialpha(d2, rx, ry, er, ei)
      nr = g2r * er - g2i * ei; ni = g2r * ei + g2i * er; g2r = nr; g2i = ni
      call fc_calculate_direction_sphere(cenx, ceny, cenz, x3, y3, z3, rx, ry)
      call fc_expmsialpha(d3, rx, ry, er, ei)
      nr = g3r * er - g3i * ei; ni = g3r * ei + g3i * er; g3r = nr; g3i = ni
    else
      q1x = x1; q1y = y1; q1z = z1
      call fc_normalize_sphere(q1x, q1y, q1z)
      q2x = x1 + dx12; q2y = y1 + dy12; q2z = z1 + dz12
      call fc_normalize_sphere(q2x, q2y, q2z)
      q3x = x1 + dx13; q3y = y1 + dy13; q3z = z1 + dz13
      call fc_normalize_sphere(q3x, q3y, q3z)
      cenx = (q1x + q2x + q3x) / 3.0_dp
      ceny = (q1y + q2y + q3y) / 3.0_dp
      cenz = (q1z + q2z + q3z) / 3.0_dp
      call fc_normalize_sphere(cenx, ceny, cenz)
      call fc_normalize_sphere(cenx, ceny, cenz)
      call fc_calculate_direction_sphere(cenx, ceny, cenz, q2x, q2y, q2z, rx, ry)
      call fc_expmsialpha(d2, rx, ry, er, ei)
      nr = g2r * er - g2i * ei; ni = g2r * ei + g2i * er; g2r = nr; g2i = ni
      call fc_calculate_direction_sphere(cenx, ceny, cenz, q3x, q3y, q3z, rx, ry)
      call fc_expmsialpha(d3, rx, ry, er, ei)
      nr = g3r * er - g3i * ei; ni = g3r * ei + g3i * er; g3r = nr; g3i = ni
    end if
  end subroutine fc_project3_centroid_2

  ! 3-point centroid projection for 3 complex vertices z1, z2, z3 (ProjectHelper.h:151, 391, 597)
  FC_PURE_HD subroutine fc_project3_centroid_3(coord, d1, d2, d3, &
      x1, y1, z1, x2, y2, z2, x3, y3, z3, &
      dx12, dy12, dz12, dx13, dy13, dz13, g1r, g1i, g2r, g2i, g3r, g3i)
    integer(i32), intent(in) :: coord, d1, d2, d3
    real(dp), intent(in) :: x1, y1, z1, x2, y2, z2, x3, y3, z3
    real(dp), intent(in) :: dx12, dy12, dz12, dx13, dy13, dz13
    real(dp), intent(inout) :: g1r, g1i, g2r, g2i, g3r, g3i
    real(dp) :: p2x, p2y, p3x, p3y, cenx, ceny, cenz, rx, ry, er, ei, nr, ni
    real(dp) :: q1x, q1y, q1z, q2x, q2y, q2z, q3x, q3y, q3z

    if (coord == FC_FLAT) then
      p2x = x1 + dx12; p2y = y1 + dy12
      p3x = x1 + dx13; p3y = y1 + dy13
      cenx = (x1 + p2x + p3x) / 3.0_dp
      ceny = (y1 + p2y + p3y) / 3.0_dp
      call fc_expmsialpha(d1, cenx - x1, ceny - y1, er, ei)
      nr = g1r * er - g1i * ei; ni = g1r * ei + g1i * er; g1r = nr; g1i = ni
      call fc_expmsialpha(d2, cenx - p2x, ceny - p2y, er, ei)
      nr = g2r * er - g2i * ei; ni = g2r * ei + g2i * er; g2r = nr; g2i = ni
      call fc_expmsialpha(d3, cenx - p3x, ceny - p3y, er, ei)
      nr = g3r * er - g3i * ei; ni = g3r * ei + g3i * er; g3r = nr; g3i = ni
    else if (coord == FC_SPHERE) then
      cenx = (x1 + x2 + x3) / 3.0_dp
      ceny = (y1 + y2 + y3) / 3.0_dp
      cenz = (z1 + z2 + z3) / 3.0_dp
      call fc_normalize_sphere(cenx, ceny, cenz)
      call fc_calculate_direction_sphere(cenx, ceny, cenz, x1, y1, z1, rx, ry)
      call fc_expmsialpha(d1, rx, ry, er, ei)
      nr = g1r * er - g1i * ei; ni = g1r * ei + g1i * er; g1r = nr; g1i = ni
      call fc_calculate_direction_sphere(cenx, ceny, cenz, x2, y2, z2, rx, ry)
      call fc_expmsialpha(d2, rx, ry, er, ei)
      nr = g2r * er - g2i * ei; ni = g2r * ei + g2i * er; g2r = nr; g2i = ni
      call fc_calculate_direction_sphere(cenx, ceny, cenz, x3, y3, z3, rx, ry)
      call fc_expmsialpha(d3, rx, ry, er, ei)
      nr = g3r * er - g3i * ei; ni = g3r * ei + g3i * er; g3r = nr; g3i = ni
    else
      q1x = x1; q1y = y1; q1z = z1
      call fc_normalize_sphere(q1x, q1y, q1z)
      q2x = x1 + dx12; q2y = y1 + dy12; q2z = z1 + dz12
      call fc_normalize_sphere(q2x, q2y, q2z)
      q3x = x1 + dx13; q3y = y1 + dy13; q3z = z1 + dz13
      call fc_normalize_sphere(q3x, q3y, q3z)
      cenx = (q1x + q2x + q3x) / 3.0_dp
      ceny = (q1y + q2y + q3y) / 3.0_dp
      cenz = (q1z + q2z + q3z) / 3.0_dp
      call fc_normalize_sphere(cenx, ceny, cenz)
      call fc_normalize_sphere(cenx, ceny, cenz)
      call fc_calculate_direction_sphere(cenx, ceny, cenz, q1x, q1y, q1z, rx, ry)
      call fc_expmsialpha(d1, rx, ry, er, ei)
      nr = g1r * er - g1i * ei; ni = g1r * ei + g1i * er; g1r = nr; g1i = ni
      call fc_calculate_direction_sphere(cenx, ceny, cenz, q2x, q2y, q2z, rx, ry)
      call fc_expmsialpha(d2, rx, ry, er, ei)
      nr = g2r * er - g2i * ei; ni = g2r * ei + g2i * er; g2r = nr; g2i = ni
      call fc_calculate_direction_sphere(cenx, ceny, cenz, q3x, q3y, q3z, rx, ry)
      call fc_expmsialpha(d3, rx, ry, er, ei)
      nr = g3r * er - g3i * ei; ni = g3r * ei + g3i * er; g3r = nr; g3i = ni
    end if
  end subroutine fc_project3_centroid_3

end module fc_project
