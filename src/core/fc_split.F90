! Tree splitting logic: CalcSplit, CalcSplitSq, and in-place SplitData over SoA arrays.
! Ported from reference/TreeCorr-5.1.4/include/Split.h and src/Cell.cpp:430-554
! Copyright (c) 2003-2024 by Mike Jarvis (TreeCorr LICENSE)
#ifdef _CUDA
#define FC_PURE_HD attributes(host,device) pure
#else
#define FC_PURE_HD pure
#endif

module fc_split
  use fc_kinds, only: dp, sp, i32, i64, FC_FLAT, FC_NDATA, FC_KDATA, &
                      FC_MIDDLE, FC_MEDIAN, FC_MEAN, FC_RANDOM
#ifndef _CUDA
  use fc_bounds, only: fc_bounds_t, fc_bounds_from_range, fc_bounds_get_split, fc_bounds_get_middle
  use fc_libm, only: fc_urand
#endif
  implicit none

contains

  ! Single-level swap (s2 > s1) is done explicitly instead of via recursion so the
  ! routine is device-callable; the logic is bit-for-bit identical to the recursive form.
  FC_PURE_HD subroutine fc_calc_split(split1, split2, s1, s2, s1ps2, b)
    logical, intent(inout) :: split1, split2
    real(dp), intent(in) :: s1, s2, s1ps2, b
    real(dp), parameter :: splitfactor = 0.585_dp

    if (split1 .and. split2) return
    if (s2 > s1) then
      ! Swapped roles: (split2, split1, s2, s1) — explicit form of the former recursive call.
      if (s2 > 2.0_dp * s1) then
        split2 = .true.
      else
        split2 = .true.
        split1 = split1 .or. (s1 > splitfactor * b)
      end if
    else if (s1 > 2.0_dp * s2) then
      split1 = .true.
    else
      split1 = .true.
      split2 = split2 .or. (s2 > splitfactor * b)
    end if
  end subroutine fc_calc_split

  FC_PURE_HD subroutine fc_calc_split_sq(split1, split2, s1, s2, s1ps2, bsq)
    logical, intent(inout) :: split1, split2
    real(dp), intent(in) :: s1, s2, s1ps2, bsq
    real(dp), parameter :: splitfactorsq = 0.3422_dp

    if (split1 .and. split2) return
    if (s2 > s1) then
      ! Swapped roles: (split2, split1, s2, s1) — explicit form of the former recursive call.
      if (s2 > 2.0_dp * s1) then
        split2 = .true.
      else
        split2 = .true.
        split1 = (s1 * s1 > splitfactorsq * bsq)
      end if
    else if (s1 > 2.0_dp * s2) then
      split1 = .true.
    else
      split1 = .true.
      split2 = (s2 * s2 > splitfactorsq * bsq)
    end if
  end subroutine fc_calc_split_sq

#ifndef _CUDA
  subroutine swap_point(coord, dtype, i, j, px, py, pz, pw, pwpos, pwk, pwz1, pwz2, perm)
    integer(i32), intent(in) :: coord, dtype
    integer(i64), intent(in) :: i, j
    real(dp), intent(inout) :: px(*), py(*), pz(*), pwpos(*)
    real(sp), intent(inout) :: pw(*), pwk(*), pwz1(*), pwz2(*)
    integer(i64), intent(inout) :: perm(*)
    real(dp) :: td
    real(sp) :: ts
    integer(i64) :: ti

    if (i == j) return
    td = px(i); px(i) = px(j); px(j) = td
    td = py(i); py(i) = py(j); py(j) = td
    if (coord /= FC_FLAT) then
      td = pz(i); pz(i) = pz(j); pz(j) = td
    end if
    ts = pw(i); pw(i) = pw(j); pw(j) = ts
    td = pwpos(i); pwpos(i) = pwpos(j); pwpos(j) = td
    if (dtype == FC_KDATA) then
      ts = pwk(i); pwk(i) = pwk(j); pwk(j) = ts
    else if (dtype /= FC_NDATA) then
      ts = pwz1(i); pwz1(i) = pwz1(j); pwz1(j) = ts
      ts = pwz2(i); pwz2(i) = pwz2(j); pwz2(j) = ts
    end if
    ti = perm(i); perm(i) = perm(j); perm(j) = ti
  end subroutine swap_point

  pure function get_coord_val(split, i, px, py, pz) result(v)
    integer(i32), intent(in) :: split
    integer(i64), intent(in) :: i
    real(dp), intent(in) :: px(*), py(*), pz(*)
    real(dp) :: v

    if (split == 2_i32) then
      v = pz(i)
    else if (split == 1_i32) then
      v = py(i)
    else
      v = px(i)
    end if
  end function get_coord_val

  function partition_by_val(coord, dtype, split, splitval, lo, hi, &
                            px, py, pz, pw, pwpos, pwk, pwz1, pwz2, perm) result(mid)
    integer(i32), intent(in) :: coord, dtype, split
    real(dp), intent(in) :: splitval
    integer(i64), intent(in) :: lo, hi
    real(dp), intent(inout) :: px(*), py(*), pz(*), pwpos(*)
    real(sp), intent(inout) :: pw(*), pwk(*), pwz1(*), pwz2(*)
    integer(i64), intent(inout) :: perm(*)
    integer(i64) :: mid, i, j

    i = lo
    j = hi
    do
      do while (i <= hi)
        if (get_coord_val(split, i, px, py, pz) >= splitval) exit
        i = i + 1_i64
      end do
      do while (j >= lo)
        if (get_coord_val(split, j, px, py, pz) < splitval) exit
        j = j - 1_i64
      end do
      if (i >= j) exit
      call swap_point(coord, dtype, i, j, px, py, pz, pw, pwpos, pwk, pwz1, pwz2, perm)
      i = i + 1_i64
      j = j - 1_i64
    end do
    mid = i
  end function partition_by_val

  subroutine nth_element_range(coord, dtype, split, lo, hi, target_idx, &
                               px, py, pz, pw, pwpos, pwk, pwz1, pwz2, perm)
    integer(i32), intent(in) :: coord, dtype, split
    integer(i64), intent(in) :: lo, hi, target_idx
    real(dp), intent(inout) :: px(*), py(*), pz(*), pwpos(*)
    real(sp), intent(inout) :: pw(*), pwk(*), pwz1(*), pwz2(*)
    integer(i64), intent(inout) :: perm(*)
    integer(i64) :: l, r, piv_idx, store, i
    real(dp) :: piv, vmid, vlo, vhi

    l = lo
    r = hi
    do while (l < r)
      ! Median-of-three pivot selection for O(N) average without quadratic blowup
      piv_idx = l + (r - l) / 2_i64
      vlo = get_coord_val(split, l, px, py, pz)
      vmid = get_coord_val(split, piv_idx, px, py, pz)
      vhi = get_coord_val(split, r, px, py, pz)
      if ((vlo <= vmid .and. vmid <= vhi) .or. (vhi <= vmid .and. vmid <= vlo)) then
        piv_idx = piv_idx
      else if ((vmid <= vlo .and. vlo <= vhi) .or. (vhi <= vlo .and. vlo <= vmid)) then
        piv_idx = l
      else
        piv_idx = r
      end if

      piv = get_coord_val(split, piv_idx, px, py, pz)
      call swap_point(coord, dtype, piv_idx, r, px, py, pz, pw, pwpos, pwk, pwz1, pwz2, perm)

      ! 3-way Dutch National Flag partition to handle duplicates in O(N)
      store = l
      i = l
      block
        integer(i64) :: gt_bound
        real(dp) :: vi
        gt_bound = r - 1_i64
        do while (i <= gt_bound)
          vi = get_coord_val(split, i, px, py, pz)
          if (vi < piv) then
            call swap_point(coord, dtype, i, store, px, py, pz, pw, pwpos, pwk, pwz1, pwz2, perm)
            store = store + 1_i64
            i = i + 1_i64
          else if (vi > piv) then
            call swap_point(coord, dtype, i, gt_bound, px, py, pz, pw, pwpos, pwk, pwz1, pwz2, perm)
            gt_bound = gt_bound - 1_i64
          else
            i = i + 1_i64
          end if
        end do
        call swap_point(coord, dtype, i, r, px, py, pz, pw, pwpos, pwk, pwz1, pwz2, perm)
        ! Now [l .. store-1] < piv, [store .. i] == piv, [i+1 .. r] > piv
        if (target_idx < store) then
          r = store - 1_i64
        else if (target_idx > i) then
          l = i + 1_i64
        else
          return
        end if
      end block
    end do
  end subroutine nth_element_range

  function fc_select_random(lo0, hi0) result(mid0)
    integer(i64), intent(in) :: lo0, hi0
    integer(i64) :: mid0
    real(dp) :: r

    if (lo0 == hi0) then
      mid0 = lo0
    else
      r = fc_urand(0_i64)
      mid0 = int(r * real(hi0 - lo0 + 1_i64, dp), i64) + lo0
      if (mid0 > hi0) mid0 = hi0
    end if
  end function fc_select_random

  ! Replicates SplitData (Cell.cpp:520-554) in 1-based [lo, hi].
  ! Returns mid such that left is [lo, mid-1] and right is [mid, hi], lo < mid <= hi.
  function fc_split_data(coord, dtype, sm, lo, hi, meanx, meany, meanz, &
                         px, py, pz, pw, pwpos, pwk, pwz1, pwz2, perm) result(mid)
    integer(i32), intent(in) :: coord, dtype, sm
    integer(i64), intent(in) :: lo, hi
    real(dp), intent(in) :: meanx, meany, meanz
    real(dp), intent(inout) :: px(*), py(*), pz(*), pwpos(*)
    real(sp), intent(inout) :: pw(*), pwk(*), pwz1(*), pwz2(*)
    integer(i64), intent(inout) :: perm(*)
    integer(i64) :: mid, n, lo0, hi0, mid0
    type(fc_bounds_t) :: b
    integer(i32) :: split
    real(dp) :: splitval

    b = fc_bounds_from_range(coord, lo, hi, px, py, pz)
    split = fc_bounds_get_split(coord, b)
    n = hi - lo + 1_i64

    select case (sm)
    case (FC_MIDDLE)
      splitval = fc_bounds_get_middle(b, split)
      mid = partition_by_val(coord, dtype, split, splitval, lo, hi, &
                             px, py, pz, pw, pwpos, pwk, pwz1, pwz2, perm)
    case (FC_MEDIAN)
      mid = lo + n / 2_i64
      call nth_element_range(coord, dtype, split, lo, hi, mid, &
                             px, py, pz, pw, pwpos, pwk, pwz1, pwz2, perm)
    case (FC_MEAN)
      if (split == 2_i32) then
        splitval = meanz
      else if (split == 1_i32) then
        splitval = meany
      else
        splitval = meanx
      end if
      mid = partition_by_val(coord, dtype, split, splitval, lo, hi, &
                             px, py, pz, pw, pwpos, pwk, pwz1, pwz2, perm)
    case (FC_RANDOM)
      ! Cell.cpp:511 in 0-based [start, end) with start = lo-1, end = hi, n = hi - lo + 1
      lo0 = hi - (3_i64 * n) / 5_i64
      hi0 = (lo - 1_i64) + (3_i64 * n) / 5_i64
      mid0 = fc_select_random(lo0, hi0)
      mid = mid0 + 1_i64
      call nth_element_range(coord, dtype, split, lo, hi, mid, &
                             px, py, pz, pw, pwpos, pwk, pwz1, pwz2, perm)
    case default
      mid = lo + n / 2_i64
      call nth_element_range(coord, dtype, split, lo, hi, mid, &
                             px, py, pz, pw, pwpos, pwk, pwz1, pwz2, perm)
    end select

    if (mid <= lo .or. mid > hi) then
      ! Degenerate split fallback to Median (Cell.cpp:533-550)
      mid = lo + n / 2_i64
      call nth_element_range(coord, dtype, split, lo, hi, mid, &
                             px, py, pz, pw, pwpos, pwk, pwz1, pwz2, perm)
    end if
  end function fc_split_data
#endif

end module fc_split
