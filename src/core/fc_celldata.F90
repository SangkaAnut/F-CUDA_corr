! Cell averages, size^2 calculation, and spin-s parallel transport sums.
! Ported from reference/TreeCorr-5.1.4/src/Cell.cpp:89-402
! Copyright (c) 2003-2024 by Mike Jarvis (TreeCorr LICENSE)
#ifdef _CUDA
#define FC_PURE_HD attributes(host,device) pure
#else
#define FC_PURE_HD pure
#endif

module fc_celldata
  use fc_kinds, only: dp, sp, i32, i64, FC_FLAT, FC_THREED, FC_SPHERE, &
                      FC_NDATA, FC_KDATA, FC_ZDATA, FC_VDATA, FC_GDATA, FC_TDATA, FC_QDATA, &
                      fc_fix_upstream_quirks
  use fc_math, only: fc_sqrt
  use fc_position, only: fc_normalize_sphere
  implicit none

contains

  FC_PURE_HD subroutine fc_expmsialpha_inline(dtype, rx, ry, er, ei)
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
  end subroutine fc_expmsialpha_inline

  ! Replicates BuildCellData (Cell.cpp:171-200)
  FC_PURE_HD subroutine fc_build_cell_pos_w(coord, lo, hi, px, py, pz, pw, pwpos, &
                                            cx, cy, cz, cw)
    integer(i32), intent(in) :: coord
    integer(i64), intent(in) :: lo, hi
    real(dp), intent(in) :: px(*), py(*), pz(*), pwpos(*)
    real(sp), intent(in) :: pw(*)
    real(dp), intent(out) :: cx, cy, cz
    real(sp), intent(out) :: cw
    integer(i64) :: i
    real(dp) :: wp, sumwp, ww

    wp = pwpos(lo)
    cx = px(lo) * wp
    cy = py(lo) * wp
    if (coord /= FC_FLAT) then
      cz = pz(lo) * wp
    else
      cz = 0.0_dp
    end if
    ww = real(pw(lo), dp)
    sumwp = wp

    do i = lo + 1_i64, hi
      wp = pwpos(i)
      cx = cx + px(i) * wp
      cy = cy + py(i) * wp
      if (coord /= FC_FLAT) then
        cz = cz + pz(i) * wp
      end if
      sumwp = sumwp + wp
      ww = ww + real(pw(i), dp)
    end do

    cw = real(ww, sp)
    if (sumwp /= 0.0_dp) then
      cx = cx / sumwp
      cy = cy / sumwp
      if (coord /= FC_FLAT) then
        cz = cz / sumwp
      end if
      if (coord == FC_SPHERE) then
        call fc_normalize_sphere(cx, cy, cz)
      end if
    else
      cx = px(lo)
      cy = py(lo)
      if (coord /= FC_FLAT) then
        cz = pz(lo)
      end if
    end if
  end subroutine fc_build_cell_pos_w

  ! Replicates CalculateSizeSq (Cell.cpp:90-100)
  FC_PURE_HD function fc_calculate_sizesq(coord, cx, cy, cz, lo, hi, px, py, pz) result(sizesq)
    integer(i32), intent(in) :: coord
    real(dp), intent(in) :: cx, cy, cz
    integer(i64), intent(in) :: lo, hi
    real(dp), intent(in) :: px(*), py(*), pz(*)
    real(dp) :: sizesq
    integer(i64) :: i
    real(dp) :: dx, dy, dz, devsq

    sizesq = 0.0_dp
    if (coord == FC_FLAT) then
      do i = lo, hi
        dx = cx - px(i)
        dy = cy - py(i)
        devsq = dx*dx + dy*dy
        if (devsq > sizesq) sizesq = devsq
      end do
    else
      do i = lo, hi
        dx = cx - px(i)
        dy = cy - py(i)
        dz = cz - pz(i)
        devsq = dx*dx + dy*dy + dz*dz
        if (devsq > sizesq) sizesq = devsq
      end do
    end if
  end function fc_calculate_sizesq

  ! Replicates CellData::finishAverages (Cell.cpp:209-402)
  subroutine fc_finish_averages(dtype, coord, lo, hi, px, py, pz, pwk, pwz1, pwz2, &
                                cx, cy, cz, cwk, cwz1, cwz2)
    integer(i32), intent(in) :: dtype, coord
    integer(i64), intent(in) :: lo, hi
    real(dp), intent(in) :: px(*), py(*), pz(*)
    real(sp), intent(in) :: pwk(*), pwz1(*), pwz2(*)
    real(dp), intent(in) :: cx, cy, cz
    real(sp), intent(out) :: cwk, cwz1, cwz2
    integer(i64) :: i
    real(dp) :: sum_wk, sum_r, sum_i
    real(dp) :: cenx, ceny, cenz, pix, piy, piz
    real(dp) :: z1, z2, dx, dy, dz, dsq
    real(dp) :: cosA, sinA, cosB, sinB, cosbeta, sinbeta, er, ei
    real(dp) :: wzr, wzi

    cwk = 0.0_sp
    cwz1 = 0.0_sp
    cwz2 = 0.0_sp

    if (dtype == FC_NDATA) then
      return
    else if (dtype == FC_KDATA) then
      sum_wk = 0.0_dp
      do i = lo, hi
        sum_wk = sum_wk + real(pwk(i), dp)
      end do
      cwk = real(sum_wk, sp)
      return
    end if

    if (coord == FC_FLAT) then
      sum_r = 0.0_dp
      sum_i = 0.0_dp
      do i = lo, hi
        sum_r = sum_r + real(pwz1(i), dp)
        sum_i = sum_i + real(pwz2(i), dp)
      end do
      cwz1 = real(sum_r, sp)
      cwz2 = real(sum_i, sp)
      return
    end if

    ! ThreeD or Sphere: ParallelTransportSum (Cell.cpp:278-321)
    cenx = cx; ceny = cy; cenz = cz
    call fc_normalize_sphere(cenx, ceny, cenz)
    ! Upstream quirk at Cell.cpp:297: uses center.getZ() (unnormalized in ThreeD) rather than cen.getZ()
    if (fc_fix_upstream_quirks) then
      z1 = cenz
    else
      z1 = cz
    end if

    sum_r = 0.0_dp
    sum_i = 0.0_dp
    do i = lo, hi
      pix = px(i); piy = py(i); piz = pz(i)
      call fc_normalize_sphere(pix, piy, piz)
      z2 = piz
      dx = cenx - pix
      dy = ceny - piy
      dz = cenz - piz
      dsq = dx*dx + dy*dy + dz*dz
      wzr = real(pwz1(i), dp)
      wzi = real(pwz2(i), dp)
      if (dsq < 1.0e-12_dp) then
        sum_r = sum_r + wzr
        sum_i = sum_i + wzi
      else
        cosA = (z1 - z2) + 0.5_dp * z2 * dsq
        sinA = ceny * pix - cenx * piy
        cosB = (z2 - z1) + 0.5_dp * z1 * dsq
        sinB = sinA
        cosbeta = -cosA * cosB + sinA * sinB
        sinbeta = sinA * cosB + cosA * sinB
        call fc_expmsialpha_inline(dtype, cosbeta, sinbeta, er, ei)
        sum_r = sum_r + (wzr * er - wzi * ei)
        sum_i = sum_i + (wzr * ei + wzi * er)
      end if
    end do
    cwz1 = real(sum_r, sp)
    cwz2 = real(sum_i, sp)
  end subroutine fc_finish_averages

end module fc_celldata
