! BinType helpers (Log, Linear, TwoD): range tests, singleBin, bin index k, effective bsq.
! Ported from reference/TreeCorr-5.1.4/include/BinType.h
! Copyright (c) 2003-2024 by Mike Jarvis (TreeCorr LICENSE)
#ifdef _CUDA
#define FC_PURE_HD attributes(host,device) pure
#else
#define FC_PURE_HD pure
#endif

module fc_bintype
  use fc_kinds, only: dp, i32, FC_PI, FC_LOG, FC_LINEAR, FC_TWOD, &
                      FC_LOGRUV, FC_LOGSAS, FC_LOGMULTIPOLE, fc_fix_upstream_quirks
  use fc_math, only: fc_sqrt, fc_ln, fc_acos
  use fc_metric, only: fc_metric_ccw_raw, fc_metric_calc_cosphi_raw
  implicit none

contains

  FC_PURE_HD function fc_bin_do_reverse(bin_type) result(rev)
    integer(i32), intent(in) :: bin_type
    logical :: rev
    rev = (bin_type == FC_TWOD)
  end function fc_bin_do_reverse

  FC_PURE_HD function fc_bin_full_max_sep(bin_type, maxsep) result(fms)
    integer(i32), intent(in) :: bin_type
    real(dp), intent(in) :: maxsep
    real(dp) :: fms
    if (bin_type == FC_TWOD) then
      fms = maxsep * fc_sqrt(2.0_dp)
    else
      fms = maxsep
    end if
  end function fc_bin_full_max_sep

  FC_PURE_HD function fc_bin_effective_bsq(bin_type, rsq, bsq, asq) result(beff)
    integer(i32), intent(in) :: bin_type
    real(dp), intent(in) :: rsq, bsq, asq
    real(dp) :: beff
    if (bin_type == FC_LOG) then
      beff = rsq * min(bsq, asq)
    else
      beff = min(bsq, asq * rsq)
    end if
  end function fc_bin_effective_bsq

  FC_PURE_HD function fc_bin_too_small_dist(bin_type, rsq, s1ps2, minsep, minsepsq) result(res)
    integer(i32), intent(in) :: bin_type
    real(dp), intent(in) :: rsq, s1ps2, minsep, minsepsq
    logical :: res
    real(dp) :: d
    d = minsep - s1ps2
    res = (rsq < minsepsq .and. s1ps2 < minsep .and. rsq < d * d)
  end function fc_bin_too_small_dist

  FC_PURE_HD function fc_bin_too_large_dist(bin_type, rsq, s1ps2, maxsep, maxsepsq) result(res)
    integer(i32), intent(in) :: bin_type
    real(dp), intent(in) :: rsq, s1ps2, maxsep, maxsepsq
    logical :: res
    real(dp) :: d
    if (bin_type == FC_TWOD) then
      d = fc_sqrt(2.0_dp) * maxsep + s1ps2
      res = (rsq >= 2.0_dp * maxsepsq .and. rsq >= d * d)
    else
      d = maxsep + s1ps2
      res = (rsq >= maxsepsq .and. rsq >= d * d)
    end if
  end function fc_bin_too_large_dist

  FC_PURE_HD function fc_bin_is_rsq_in_range(bin_type, rsq, x1, y1, x2, y2, &
                                             minsepsq, maxsep, maxsepsq) result(res)
    integer(i32), intent(in) :: bin_type
    real(dp), intent(in) :: rsq, x1, y1, x2, y2, minsepsq, maxsep, maxsepsq
    logical :: res
    real(dp) :: r

    if (bin_type == FC_TWOD) then
      if (rsq == 0.0_dp .or. rsq < minsepsq) then
        res = .false.
      else
        r = max(abs(x1 - x2), abs(y1 - y2))
        res = (r < maxsep)
      end if
    else
      res = (rsq >= minsepsq .and. rsq < maxsepsq)
    end if
  end function fc_bin_is_rsq_in_range

  FC_PURE_HD function fc_bin_calculate_k(bin_type, x1, y1, x2, y2, r, logr, &
                                         binsize, minsep, maxsep, logminsep) result(k)
    integer(i32), intent(in) :: bin_type
    real(dp), intent(in) :: x1, y1, x2, y2, r, logr, binsize, minsep, maxsep, logminsep
    integer(i32) :: k, i, j, n
    real(dp) :: dx, dy

    select case (bin_type)
    case (FC_LOG)
      k = int((logr - logminsep) / binsize, i32)
    case (FC_LINEAR)
      k = int((r - minsep) / binsize, i32)
    case (FC_TWOD)
      dx = x2 - x1
      dy = y2 - y1
      i = int((dx + maxsep) / binsize, i32)
      j = int((dy + maxsep) / binsize, i32)
      n = int(2.0_dp * maxsep / binsize + 0.5_dp, i32)
      if (i == n) i = i - 1_i32
      if (j == n) j = j - 1_i32
      k = j * n + i
    case default
      k = 0_i32
    end select
  end function fc_bin_calculate_k

  ! Note: fix_quirks is passed explicitly so this stays FC_PURE_HD on device too
  FC_PURE_HD subroutine fc_bin_single_bin(bin_type, rsq, s1ps2, x1, y1, x2, y2, &
                                          binsize, b, bsq, a, asq, minsep, maxsep, logminsep, &
                                          fix_quirks, ik, r, logr, ok)
    integer(i32), intent(in) :: bin_type
    real(dp), intent(in) :: rsq, s1ps2, x1, y1, x2, y2
    real(dp), intent(in) :: binsize, b, bsq, a, asq, minsep, maxsep, logminsep
    logical, intent(in) :: fix_quirks
    integer(i32), intent(inout) :: ik
    real(dp), intent(inout) :: r, logr
    logical, intent(out) :: ok
    real(dp) :: s1ps2sq, kk, frackk, f, tmp, dx, dy, ii, jj
    integer(i32) :: i, j, mid, n

    select case (bin_type)
    case (FC_LOG)
      if (s1ps2 == 0.0_dp) then
        ok = .true.; return
      end if
      s1ps2sq = s1ps2 * s1ps2
      if (s1ps2sq > asq * rsq) then
        ok = .false.; return
      end if
      if (s1ps2sq <= bsq * rsq) then
        ok = .true.; return
      end if
      if (s1ps2sq > 0.25_dp * (binsize + b) * (binsize + b) * rsq) then
        ok = .false.; return
      end if
      logr = 0.5_dp * fc_ln(rsq)
      kk = (logr - logminsep) / binsize
      ik = int(kk, i32)
      frackk = kk - real(ik, dp)
      f = min(frackk, 1.0_dp - frackk)
      tmp = f * binsize + b
      if (s1ps2sq > tmp * tmp * rsq) then
        ok = .false.; return
      end if
      tmp = frackk * binsize + b - s1ps2sq / rsq
      if (s1ps2sq > tmp * tmp * rsq) then
        ok = .false.; return
      end if
      r = fc_sqrt(rsq)
      ok = .true.

    case (FC_LINEAR)
      if (s1ps2 * s1ps2 > asq * rsq) then
        ok = .false.; return
      end if
      if (s1ps2 <= b) then
        ok = .true.; return
      end if
      if (s1ps2 > 0.5_dp * (binsize + b)) then
        ok = .false.; return
      end if
      r = fc_sqrt(rsq)
      kk = (r - minsep) / binsize
      ik = int(kk, i32)
      frackk = kk - real(ik, dp)
      f = min(frackk, 1.0_dp - frackk)
      if (s1ps2 > f * binsize + b) then
        ok = .false.; return
      end if
      logr = fc_ln(r)
      ok = .true.

    case (FC_TWOD)
      if (s1ps2 * s1ps2 > asq * rsq) then
        ok = .false.; return
      end if
      if (s1ps2 <= b) then
        ok = .true.; return
      end if
      if (s1ps2 > 0.5_dp * (binsize + b)) then
        ok = .false.; return
      end if
      dx = x2 - x1
      dy = y2 - y1
      ii = (dx + maxsep) / binsize
      jj = (dy + maxsep) / binsize
      i = int(ii, i32)
      j = int(jj, i32)
      mid = int(maxsep / binsize, i32)
      if (i == mid .and. j == mid) then
        ok = .false.; return
      end if
      if (ii - s1ps2 / binsize < real(i, dp)) then
        ok = .false.; return
      end if
      if (ii + s1ps2 / binsize >= real(i + 1_i32, dp)) then
        ok = .false.; return
      end if
      if (jj - s1ps2 / binsize < real(j, dp)) then
        ok = .false.; return
      end if
      if (jj + s1ps2 / binsize >= real(j + 1_i32, dp)) then
        ok = .false.; return
      end if
      n = int(2.0_dp * maxsep / binsize + 0.5_dp, i32)
      ik = j * n + i
      logr = 0.5_dp * fc_ln(rsq)
      ! Upstream quirk at BinType.h:370-373: TwoD::singleBin omits r = sqrt(rsq)
      if (fix_quirks) r = fc_sqrt(rsq)
      ok = .true.

    case default
      ok = .false.
    end select
  end subroutine fc_bin_single_bin

  ! ------------------------------------------------------------------
  ! 3-point BinType helpers: LogRUV, LogSAS, LogMultipole
  ! Ported from reference/TreeCorr-5.1.4/include/BinType.h:381-1480
  ! ------------------------------------------------------------------

  FC_PURE_HD function fc_bin3_ntot(bin_type, nbins, nubins, nvbins) result(ntot)
    integer(i32), intent(in) :: bin_type, nbins, nubins, nvbins
    integer(i32) :: ntot
    select case (bin_type)
    case (FC_LOGRUV)
      ntot = nbins * nubins * nvbins * 2_i32
    case (FC_LOGSAS)
      ntot = nbins * nbins * nubins
    case (FC_LOGMULTIPOLE)
      ntot = nbins * nbins * (2_i32 * nubins + 1_i32)
    case default
      ntot = 0_i32
    end select
  end function fc_bin3_ntot

  FC_PURE_HD function fc_bin3_too_small_s2(bin_type, s2, halfminsep, minu) result(res)
    integer(i32), intent(in) :: bin_type
    real(dp), intent(in) :: s2, halfminsep, minu
    logical :: res
    if (bin_type == FC_LOGMULTIPOLE) then
      res = (s2 == 0.0_dp)
    else
      res = (s2 == 0.0_dp .or. s2 < halfminsep * minu)
    end if
  end function fc_bin3_too_small_s2

  FC_PURE_HD function fc_bin3_no_allowed_angles(bin_type, ocode, rsq, s1ps2, s1, s2, &
                                                halfminsep, minu, minusq, maxv) result(res)
    integer(i32), intent(in) :: bin_type, ocode
    real(dp), intent(in) :: rsq, s1ps2, s1, s2, halfminsep, minu, minusq, maxv
    logical :: res
    real(dp) :: t, h, cosphi

    if (bin_type == FC_LOGRUV) then
      t = 2.0_dp * s2 + minu * s1ps2
      res = (rsq > s1ps2 * s1ps2 .and. minusq * rsq > t * t)
    else if (bin_type == FC_LOGSAS) then
      if (maxv < 1.0_dp .and. (ocode /= 0_i32 .or. s2 < halfminsep) .and. (s1 * s1 < rsq)) then
        h = fc_sqrt(rsq) - s1
        cosphi = 1.0_dp - 2.0_dp * (s2 / h) * (s2 / h)
        res = (cosphi > maxv)
      else
        res = .false.
      end if
    else
      res = .false.
    end if
  end function fc_bin3_no_allowed_angles

  FC_PURE_HD subroutine fc_bin3_stop111(bin_type, ocode, metric, coord, xp, yp, zp, fix_quirks, &
      d1sq, d2sq, d3sq, s1, s2, s3, &
      x1, y1, z1, x2, y2, z2, x3, y3, z3, &
      d1, d2, d3, u, v, &
      minsep, minsepsq, maxsep, maxsepsq, &
      minu, minusq, maxu, maxusq, &
      minv, minvsq, maxv, maxvsq, stop_flag)
    integer(i32), intent(in) :: bin_type, ocode, metric, coord
    real(dp), intent(in) :: xp, yp, zp
    logical, intent(in) :: fix_quirks
    real(dp), intent(in) :: d1sq, d2sq, d3sq, s1, s2, s3
    real(dp), intent(in) :: x1, y1, z1, x2, y2, z2, x3, y3, z3
    real(dp), intent(inout) :: d1, d2, d3, u, v
    real(dp), intent(in) :: minsep, minsepsq, maxsep, maxsepsq
    real(dp), intent(in) :: minu, minusq, maxu, maxusq
    real(dp), intent(in) :: minv, minvsq, maxv, maxvsq
    logical, intent(out) :: stop_flag

    real(dp) :: s13, s12, s23, ss, temp, minusq_d1sq, sums, t
    real(dp) :: cosphi, sindphi2, sindphi3, cosdphi2sq, cosdphi3sq
    real(dp) :: cosdphi2, cosdphi3, cosdphi, sindphi, sinphi, cosphimax, cosphimin, s23sq
    real(dp) :: thresh_q

    stop_flag = .false.
    s13 = s1 + s3
    s12 = s1 + s2
    s23 = s2 + s3

    if (bin_type == FC_LOGRUV) then
      if (d2sq < minsepsq .and. s13 < minsep .and. s12 < minsep) then
        if ((s13 == 0.0_dp .or. d2sq < (minsep - s13) * (minsep - s13)) .and. &
            (s12 == 0.0_dp .or. d3sq < (minsep - s12) * (minsep - s12))) then
          stop_flag = .true.; return
        end if
      end if

      if (d2sq >= maxsepsq) then
        if ((s13 == 0.0_dp .or. d2sq >= (maxsep + s13) * (maxsep + s13)) .and. &
            (s23 == 0.0_dp .or. d1sq >= (maxsep + s23) * (maxsep + s23))) then
          stop_flag = .true.; return
        end if
      end if

      d2 = fc_sqrt(d2sq)
      if (ocode /= 0_i32) then
        t = d2 + 2.0_dp * s1 + s2 + s3
        if (ocode == 4_i32 .and. d3sq > t * t) then
          stop_flag = .true.; return
        end if
        ss = s1 + s2 + 2.0_dp * s3
        if (ss < d2 .and. d1sq < (d2 - ss) * (d2 - ss)) then
          stop_flag = .true.; return
        end if
        d1 = fc_sqrt(d1sq)
        t = d1 + s1 + 2.0_dp * s2 + s3
        if (d3sq > t * t) then
          stop_flag = .true.; return
        end if
      end if

      if (minu > 0.0_dp .and. d3sq < minusq * d2sq .and. d2 > s13) then
        temp = minu * (d2 - s13)
        if (temp > s12 .and. d3sq < (temp - s12) * (temp - s12)) then
          minusq_d1sq = minusq * d1sq
          t = s12 + minu * s23
          if (d3sq < minusq_d1sq .and. d1sq > 2.0_dp * s23 * s23 .and. &
              minusq_d1sq > 2.0_dp * d3sq + 2.0_dp * t * t) then
            stop_flag = .true.; return
          end if
        end if
      end if

      if (maxu < 1.0_dp .and. d3sq >= maxusq * d2sq) then
        t = maxu * (d2 + s13) + s12
        if (d3sq >= t * t) then
          if (d2sq > s13 * s13 .and. d1sq > s23 * s23 .and. &
              (s2 > s3 .or. d3sq <= (d2 - s3 + s2) * (d2 - s3 + s2)) .and. &
              (s1 > s3 .or. d1sq >= 2.0_dp * d3sq + 2.0_dp * (s3 - s1) * (s3 - s1))) then
            stop_flag = .true.; return
          end if
        end if
      end if

      sums = s1 + s2 + s3
      if (maxv < 1.0_dp) then
        t = (1.0_dp + maxv) * d2 + sums + maxv * s12
        if (d1sq > t * t) then
          stop_flag = .true.; return
        end if
      end if

      if (minv > 0.0_dp .and. d3sq > s12 * s12) then
        t = (d1sq - d2sq) / (2.0_dp * d2) + sums + minv * s12
        if (minvsq * d3sq > t * t) then
          stop_flag = .true.; return
        end if
      end if

      if (s2 == 0.0_dp .and. s3 == 0.0_dp .and. d1sq == 0.0_dp) then; stop_flag = .true.; return; end if
      if (s1 == 0.0_dp .and. s3 == 0.0_dp .and. d2sq == 0.0_dp) then; stop_flag = .true.; return; end if
      if (s1 == 0.0_dp .and. s2 == 0.0_dp .and. d3sq == 0.0_dp) then; stop_flag = .true.; return; end if

    else if (bin_type == FC_LOGSAS) then
      if (d2sq < minsepsq .and. s13 < minsep .and. &
          (s13 == 0.0_dp .or. d2sq < (minsep - s13) * (minsep - s13))) then
        stop_flag = .true.; return
      end if
      if (d3sq < minsepsq .and. s12 < minsep .and. &
          (s12 == 0.0_dp .or. d3sq < (minsep - s12) * (minsep - s12))) then
        stop_flag = .true.; return
      end if
      if (d2sq >= maxsepsq .and. (s13 == 0.0_dp .or. d2sq >= (maxsep + s13) * (maxsep + s13))) then
        stop_flag = .true.; return
      end if
      if (d3sq >= maxsepsq .and. (s12 == 0.0_dp .or. d3sq >= (maxsep + s12) * (maxsep + s12))) then
        stop_flag = .true.; return
      end if

      if (s2 == 0.0_dp .and. s3 == 0.0_dp .and. d1sq == 0.0_dp) then; stop_flag = .true.; return; end if
      if (s1 == 0.0_dp .and. s3 == 0.0_dp .and. d2sq == 0.0_dp) then; stop_flag = .true.; return; end if
      if (s1 == 0.0_dp .and. s2 == 0.0_dp .and. d3sq == 0.0_dp) then; stop_flag = .true.; return; end if

      d3 = fc_sqrt(d3sq)
      if (s12 >= d3) return
      d2 = fc_sqrt(d2sq)
      if (s13 >= d2) return

      cosphi = fc_metric_calc_cosphi_raw(metric, coord, xp, yp, zp, &
                                         x1, y1, z1, x2, y2, z2, x3, y3, z3, &
                                         d1sq, d2sq, d3sq, d1, d2, d3)
      v = cosphi

      if (ocode > 1_i32 .and. .not. fc_metric_ccw_raw(metric, coord, xp, yp, zp, &
                                                      x1, y1, z1, x3, y3, z3, x2, y2, z2)) then
        sindphi2 = 0.0_dp; sindphi3 = 0.0_dp
        cosdphi2sq = 0.0_dp; cosdphi3sq = 0.0_dp
        if (s12 > 0.0_dp) then
          sindphi2 = s12 / d3
          cosdphi2sq = 1.0_dp - sindphi2 * sindphi2
          if (cosdphi2sq < cosphi * cosphi) return
        end if
        if (s13 > 0.0_dp) then
          sindphi3 = s13 / d2
          cosdphi3sq = 1.0_dp - sindphi3 * sindphi3
          if (cosdphi3sq < cosphi * cosphi) return
        end if
        if (sindphi2 > 0.0_dp .and. sindphi3 > 0.0_dp) then
          cosdphi2 = fc_sqrt(cosdphi2sq)
          cosdphi3 = fc_sqrt(cosdphi3sq)
          cosdphi = cosdphi2 * cosdphi3 - sindphi3 * sindphi2
          if (cosdphi < abs(cosphi)) return
        end if
        stop_flag = .true.; return
      end if

      s23sq = s23 * s23
      if (minu > 0.0_dp .and. cosphi > maxv) then
        if (s23sq >= d1sq .and. (d2sq + d3sq - s23sq) > (2.0_dp * d2 * d3) * maxv) return
        cosphimax = cosphi
        if (s12 > 0.0_dp) then
          sindphi2 = s12 / d3
          cosdphi2sq = 1.0_dp - sindphi2 * sindphi2
          if (cosdphi2sq < maxvsq) return
          cosdphi2 = fc_sqrt(cosdphi2sq)
          if (s13 > 0.0_dp) then
            sindphi3 = s13 / d2
            cosdphi3sq = 1.0_dp - sindphi3 * sindphi3
            if (cosdphi3sq < maxvsq) return
            cosdphi3 = fc_sqrt(cosdphi3sq)
            cosdphi = cosdphi2 * cosdphi3 - sindphi3 * sindphi2
            if (cosdphi < maxv) return
            sindphi = sindphi2 * cosdphi3 + sindphi3 * cosdphi2
            sinphi = fc_sqrt(1.0_dp - cosphi * cosphi)
            cosphimax = cosphi * cosdphi - sinphi * sindphi
          else
            sinphi = fc_sqrt(1.0_dp - cosphi * cosphi)
            cosphimax = cosphi * cosdphi2 - sinphi * sindphi2
          end if
        else if (s13 > 0.0_dp) then
          sindphi3 = s13 / d2
          cosdphi3sq = 1.0_dp - sindphi3 * sindphi3
          if (cosdphi3sq < maxvsq) return
          cosdphi3 = fc_sqrt(cosdphi3sq)
          sinphi = fc_sqrt(1.0_dp - cosphi * cosphi)
          cosphimax = cosphi * cosdphi3 - sinphi * sindphi3
        end if
        if (cosphimax > maxv) then
          stop_flag = .true.; return
        end if
      end if

      if (s23sq >= d1sq) return

      if (maxu < FC_PI .and. cosphi < minv) then
        cosphimin = cosphi
        if (s12 > 0.0_dp) then
          sindphi2 = s12 / d3
          cosdphi2sq = 1.0_dp - sindphi2 * sindphi2
          if (cosdphi2sq < -minvsq) return
          cosdphi2 = fc_sqrt(cosdphi2sq)
          if (s13 > 0.0_dp) then
            sindphi3 = s13 / d2
            cosdphi3sq = 1.0_dp - sindphi3 * sindphi3
            if (cosdphi3sq < -minvsq) return
            cosdphi3 = fc_sqrt(cosdphi3sq)
            cosdphi = cosdphi2 * cosdphi3 - sindphi3 * sindphi2
            if (cosdphi < -minv) return
            sindphi = sindphi2 * cosdphi3 + sindphi3 * cosdphi2
            sinphi = fc_sqrt(1.0_dp - cosphi * cosphi)
            cosphimin = cosphi * cosdphi + sinphi * sindphi
          else
            sinphi = fc_sqrt(1.0_dp - cosphi * cosphi)
            cosphimin = cosphi * cosdphi2 + sinphi * sindphi2
          end if
        else if (s13 > 0.0_dp) then
          sindphi3 = s13 / d2
          cosdphi3sq = 1.0_dp - sindphi3 * sindphi3
          ! Upstream quirk BinType.h:1091: uses maxcosphisq instead of -mincosphisq
          if (fix_quirks) then
            thresh_q = -minvsq
          else
            thresh_q = maxvsq
          end if
          if (cosdphi3sq < thresh_q) return
          cosdphi3 = fc_sqrt(cosdphi3sq)
          sinphi = fc_sqrt(1.0_dp - cosphi * cosphi)
          cosphimin = cosphi * cosdphi3 + sinphi * sindphi3
        end if
        if (cosphimin < minv) then
          stop_flag = .true.; return
        end if
      end if
    end if
  end subroutine fc_bin3_stop111

  FC_PURE_HD subroutine fc_bin3_single_bin(bin_type, d1sq, d2sq, d3sq, s1, s2, s3, &
      b, a, bu, bv, bsq, asq, busq, bvsq, split1, split2, split3, d1, d2, d3, u, v, ok)
    integer(i32), intent(in) :: bin_type
    real(dp), intent(in) :: d1sq, d2sq, d3sq, s1, s2, s3
    real(dp), intent(in) :: b, a, bu, bv, bsq, asq, busq, bvsq
    logical, intent(inout) :: split1, split2, split3
    real(dp), intent(inout) :: d1, d2, d3, u, v
    logical, intent(out) :: ok

    real(dp), parameter :: splitfactor = 0.7_dp
    real(dp) :: s1ps2, s1ps3, temp, bphi_eff, ad1, t
    logical :: d2split, d3split, do_split

    if (bin_type == FC_LOGRUV) then
      s1ps2 = 0.0_dp; s1ps3 = 0.0_dp
      d2split = .false.
      split3 = .false.
      if (s3 > 0.0_dp) then
        if (s3 > d2 * b) then
          split3 = .true.
        else
          s1ps3 = s1 + s3
          if (s1ps3 > 0.0_dp .and. s1ps3 > d2 * b) then
            d2split = .true.
            if (s3 >= s1) split3 = .true.
          end if
          if (.not. split3) then
            if (bu < b .and. (s3 * s3) * d3sq > (bu * d2sq) * (bu * d2sq)) split3 = .true.
          end if
          if (.not. split3) then
            if (s3 * s3 > asq * d2sq) split3 = .true.
          end if
          if (.not. split3) then
            if (bv < b .and. s3 > d2 * bv) split3 = .true.
          end if
        end if
      end if

      if (split3) then
        temp = splitfactor * (s3 * s3) * d3sq
        split1 = (s1 * s1) * d2sq > temp
        split2 = (s2 * s2) * d2sq > temp
        ok = .false.
      else if (s1 > 0.0_dp .or. s2 > 0.0_dp) then
        split1 = (s1 > 0.0_dp) .and. (d2split .or. (s1 > b * d2) .or. (s1 * s1 > asq * d3sq))
        split2 = (s2 > 0.0_dp) .and. ( &
          (s2 * s2 > asq * d3sq) .or. &
          (s2 > s3 .and. d3sq > (d2 - s2 + s3) * (d2 - s2 + s3)) .or. &
          (s2 > s1 .and. d1sq < (d2 + s2 - s1) * (d2 + s2 - s1)))
        do_split = split1 .or. split2
        if (.not. do_split) then
          d3 = fc_sqrt(d3sq)
          u = d3 / d2
          s1ps2 = s1 + s2
          t = s1ps2 + s1ps3 * u
          if (t * t > d2sq * busq) do_split = .true.
        end if
        if (.not. do_split) then
          d1 = fc_sqrt(d1sq)
          v = (d1 - d2) / d3
          t = s1ps2 * (1.0_dp + v)
          if (t * t > d3sq * bvsq) do_split = .true.
        end if
        if (do_split) then
          split1 = split1 .or. (s1 >= s2)
          split2 = split2 .or. (s2 >= s1)
          ok = .false.
        else
          ok = .true.
        end if
      else
        d1 = fc_sqrt(d1sq)
        d3 = fc_sqrt(d3sq)
        u = d3 / d2
        v = (d1 - d2) / d3
        ok = .true.
      end if

    else if (bin_type == FC_LOGSAS) then
      s1ps2 = s2; s1ps3 = s3
      d2split = .false.; d3split = .false.
      bphi_eff = min(bu, a)
      split1 = .false.
      if (s1 > 0.0_dp) then
        if (s1 > d2 * b) then
          split1 = .true.
        else if (s1 > d3 * b) then
          split1 = .true.
        else
          s1ps2 = s1 + s2
          if (s1ps2 > d3 * b) then
            d2split = .true.
            if (s1 >= s2) split1 = .true.
          end if
          if (.not. split1) then
            s1ps3 = s1 + s3
            if (s1ps3 > d2 * b) then
              d3split = .true.
              if (s1 >= s3) split1 = .true.
            end if
          end if
          if (.not. split1) then
            ! v holds cosphi; preserve exact IEEE-754 semantics without generating NaN
            if (v > -1.0_dp .and. v < 1.0_dp) then
              if ((1.0_dp + v) * (d2 + d3) / (fc_sqrt(1.0_dp - v * v) * d2 * d3) * s1 > bphi_eff) then
                split1 = .true.
              end if
            else if (v == 1.0_dp) then
              if (d2 > 0.0_dp .and. d3 > 0.0_dp) split1 = .true.
            end if
          end if
        end if
      end if

      if (split1) then
        split2 = s2 > splitfactor * s1
        split3 = s3 > splitfactor * s1
        ok = .false.
      else if (s2 > 0.0_dp .or. s3 > 0.0_dp) then
        d1 = fc_sqrt(d1sq)
        ad1 = a * d1
        split2 = (s2 > 0.0_dp) .and. ( &
          d2split .or. (s1 == 0.0_dp .and. s2 > d3 * b) .or. &
          (s2 > ad1) .or. (s2 + s3 > ad1 .and. s2 >= s3) .or. &
          (s1ps2 > bphi_eff * d3))
        split3 = (s3 > 0.0_dp) .and. ( &
          d3split .or. (s1 == 0.0_dp .and. s3 > d2 * b) .or. &
          (s3 > ad1) .or. (s2 + s3 > ad1 .and. s3 >= s2) .or. &
          (s1ps3 > bphi_eff * d2))
        if (split2 .or. split3) then
          split2 = split2 .or. (s2 >= s3)
          split3 = split3 .or. (s3 >= s2)
          ok = .false.
        else
          ok = .true.
        end if
      else
        d1 = fc_sqrt(d1sq)
        ok = .true.
      end if
    else
      ok = .false.
    end if
  end subroutine fc_bin3_single_bin

  FC_PURE_HD subroutine fc_bin3_is_triangle_in_range(bin_type, ocode, metric, coord, xp, yp, zp, &
      x1, y1, z1, x2, y2, z2, x3, y3, z3, &
      d1, d2, d3, u, v, &
      logminsep, minsep, maxsep, binsize, nbins, &
      minu, maxu, ubinsize, nubins, &
      minv, maxv, vbinsize, nvbins, &
      ntot, logd1, logd2, logd3, idx_out, ok)
    integer(i32), intent(in) :: bin_type, ocode, metric, coord
    real(dp), intent(in) :: xp, yp, zp
    real(dp), intent(in) :: x1, y1, z1, x2, y2, z2, x3, y3, z3
    real(dp), intent(in) :: d1, d2, d3
    real(dp), intent(inout) :: u, v
    real(dp), intent(in) :: logminsep, minsep, maxsep, binsize
    integer(i32), intent(in) :: nbins, nubins, nvbins, ntot
    real(dp), intent(in) :: minu, maxu, ubinsize, minv, maxv, vbinsize
    real(dp), intent(out) :: logd1, logd2, logd3
    integer(i32), intent(out) :: idx_out
    logical, intent(out) :: ok

    integer(i32) :: kr, ku, kv, kr2, kr3, kphi
    real(dp) :: phi

    ok = .false.
    idx_out = -1_i32
    logd1 = 0.0_dp; logd2 = 0.0_dp; logd3 = 0.0_dp

    if (bin_type == FC_LOGRUV) then
      if (ocode /= 0_i32 .and. .not. (d1 >= d2 .and. d2 >= d3)) return
      if (d2 < minsep .or. d2 >= maxsep) return
      if (u < minu .or. u >= maxu) return
      if (v < minv .or. v >= maxv) return

      logd2 = fc_ln(d2)
      kr = int(floor((logd2 - logminsep) / binsize), i32)
      if (kr == nbins) kr = kr - 1_i32
      ku = int(floor((u - minu) / ubinsize), i32)
      if (ku >= nubins) ku = ku - 1_i32
      kv = int(floor((v - minv) / vbinsize), i32)
      if (kv >= nvbins) kv = kv - 1_i32

      if (.not. fc_metric_ccw_raw(metric, coord, xp, yp, zp, x1, y1, z1, x2, y2, z2, x3, y3, z3)) then
        v = -v
        kv = nvbins - kv - 1_i32
      else
        kv = kv + nvbins
      end if

      idx_out = (kr * nubins + ku) * nvbins * 2_i32 + kv
      if (idx_out < 0_i32 .or. idx_out >= ntot) return
      logd1 = fc_ln(d1)
      logd3 = fc_ln(d3)
      ok = .true.

    else if (bin_type == FC_LOGSAS) then
      if (v <= -1.0_dp) then
        phi = FC_PI
      else if (v >= 1.0_dp) then
        phi = 0.0_dp
      else
        phi = fc_acos(v)
      end if
      u = phi

      if (d2 < minsep .or. d2 >= maxsep) return
      if (d3 < minsep .or. d3 >= maxsep) return
      if (ocode > 1_i32 .and. .not. fc_metric_ccw_raw(metric, coord, xp, yp, zp, &
                                                      x1, y1, z1, x3, y3, z3, x2, y2, z2)) return
      if (.not. (phi >= minu .and. phi < maxu)) return

      logd2 = fc_ln(d2)
      logd3 = fc_ln(d3)
      kr2 = int(floor((logd2 - logminsep) / binsize), i32)
      kr3 = int(floor((logd3 - logminsep) / binsize), i32)
      if (kr2 == nbins) kr2 = kr2 - 1_i32
      if (kr3 == nbins) kr3 = kr3 - 1_i32
      kphi = int(floor((phi - minu) / ubinsize), i32)
      if (kphi >= nubins) kphi = kphi - 1_i32

      idx_out = (kr2 * nbins + kr3) * nubins + kphi
      if (idx_out < 0_i32 .or. idx_out >= ntot) return
      logd1 = fc_ln(d1)
      ok = .true.
    end if
  end subroutine fc_bin3_is_triangle_in_range

  FC_PURE_HD function fc_bin3_trivial_stop(bin_type, d1sq_in, d2sq_in, d3sq_in, &
      s1_in, s2_in, s3_in, ordered, minsep, minsepsq, maxsep, maxsepsq) result(res)
    integer(i32), intent(in) :: bin_type, ordered
    real(dp), intent(in) :: d1sq_in, d2sq_in, d3sq_in, s1_in, s2_in, s3_in
    real(dp), intent(in) :: minsep, minsepsq, maxsep, maxsepsq
    logical :: res
    real(dp) :: d1sq, d2sq, d3sq, s1, s2, s3, td, ts, s13, s12, s23
    integer(i32) :: small_cnt, large_cnt

    res = .false.
    d1sq = d1sq_in; d2sq = d2sq_in; d3sq = d3sq_in
    s1 = s1_in; s2 = s2_in; s3 = s3_in

    if (bin_type == FC_LOGRUV) then
      if (ordered == 0_i32) then
        if (d1sq < d2sq) then
          td = d1sq; d1sq = d2sq; d2sq = td; ts = s1; s1 = s2; s2 = ts
        end if
        if (d2sq < d3sq) then
          td = d2sq; d2sq = d3sq; d3sq = td; ts = s2; s2 = s3; s3 = ts
        end if
        if (d1sq < d2sq) then
          td = d1sq; d1sq = d2sq; d2sq = td; ts = s1; s1 = s2; s2 = ts
        end if
      end if
      s13 = s1 + s3; s12 = s1 + s2; s23 = s2 + s3
      if (d2sq < minsepsq .and. s13 < minsep .and. s12 < minsep .and. &
          (s13 == 0.0_dp .or. d2sq < (minsep - s13) * (minsep - s13)) .and. &
          (s12 == 0.0_dp .or. d3sq < (minsep - s12) * (minsep - s12))) then
        res = .true.; return
      end if
      if (d2sq >= maxsepsq .and. &
          (s13 == 0.0_dp .or. d2sq >= (maxsep + s13) * (maxsep + s13)) .and. &
          (s23 == 0.0_dp .or. d1sq >= (maxsep + s23) * (maxsep + s23))) then
        res = .true.; return
      end if
    else
      ! LogSAS and LogMultipole share identical trivial_stop logic
      s13 = s1 + s3; s12 = s1 + s2; s23 = s2 + s3
      small_cnt = 0_i32
      if (d2sq < minsepsq .and. s13 < minsep .and. &
          (s13 == 0.0_dp .or. d2sq < (minsep - s13) * (minsep - s13))) then
        if (ordered /= 0_i32) then; res = .true.; return; else; small_cnt = small_cnt + 1_i32; end if
      end if
      if (d3sq < minsepsq .and. s12 < minsep .and. &
          (s12 == 0.0_dp .or. d3sq < (minsep - s12) * (minsep - s12))) then
        if (ordered /= 0_i32) then; res = .true.; return; else; small_cnt = small_cnt + 1_i32; end if
      end if
      if (ordered == 0_i32 .and. d1sq < minsepsq .and. s23 < minsep .and. &
          (s23 == 0.0_dp .or. d1sq < (minsep - s23) * (minsep - s23))) then
        small_cnt = small_cnt + 1_i32
      end if
      if (ordered == 0_i32 .and. small_cnt >= 2_i32) then
        res = .true.; return
      end if

      large_cnt = 0_i32
      if (d2sq >= maxsepsq .and. (s13 == 0.0_dp .or. d2sq >= (maxsep + s13) * (maxsep + s13))) then
        if (ordered /= 0_i32) then; res = .true.; return; else; large_cnt = large_cnt + 1_i32; end if
      end if
      if (d3sq >= maxsepsq .and. (s12 == 0.0_dp .or. d3sq >= (maxsep + s12) * (maxsep + s12))) then
        if (ordered /= 0_i32) then; res = .true.; return; else; large_cnt = large_cnt + 1_i32; end if
      end if
      if (ordered == 0_i32 .and. d1sq >= maxsepsq .and. &
          (s23 == 0.0_dp .or. d1sq >= (maxsep + s23) * (maxsep + s23))) then
        large_cnt = large_cnt + 1_i32
      end if
      if (ordered == 0_i32 .and. large_cnt >= 2_i32) then
        res = .true.; return
      end if
    end if
  end function fc_bin3_trivial_stop

end module fc_bintype
