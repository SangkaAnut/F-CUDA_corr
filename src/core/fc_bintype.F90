! BinType helpers (Log, Linear, TwoD): range tests, singleBin, bin index k, effective bsq.
! Ported from reference/TreeCorr-5.1.4/include/BinType.h
! Copyright (c) 2003-2024 by Mike Jarvis (TreeCorr LICENSE)
#ifdef _CUDA
#define FC_PURE_HD attributes(host,device) pure
#else
#define FC_PURE_HD pure
#endif

module fc_bintype
  use fc_kinds, only: dp, i32, FC_LOG, FC_LINEAR, FC_TWOD, fc_fix_upstream_quirks
  use fc_math, only: fc_sqrt, fc_ln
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

end module fc_bintype
