! Uniform pair sampling (SelectRandomFrom + Sampler traversal).
! Ported from reference/TreeCorr-5.1.4/src/Corr2.cpp:604-834, 1015-1040
! Copyright (c) 2003-2024 by Mike Jarvis (TreeCorr LICENSE)
module fc_sample
  use fc_kinds, only: dp, i32, i64, FC_FLAT, fc_fix_upstream_quirks
  use fc_math, only: fc_sqrt
  use fc_libm, only: fc_urand
  use fc_tree, only: fc_field_t
  use fc_field, only: fc_field_build_cells
  use fc_metric, only: fc_metric_ctx_t, fc_metric_distsq, &
                       fc_metric_is_rpar_outside, fc_metric_is_rpar_inside, &
                       fc_metric_too_small_dist, fc_metric_too_large_dist
  use fc_bintype, only: fc_bin_effective_bsq, fc_bin_too_small_dist, fc_bin_too_large_dist, &
                        fc_bin_is_rsq_in_range, fc_bin_single_bin
  use fc_split, only: fc_calc_split_sq
  use fc_corr2, only: fc_corr2_cfg_t, fc_corr2_cfg_init, fc_make_metric_ctx
  implicit none

contains

  ! Replicates SelectRandomFrom(long m, std::vector<long>& selection) (0-based output)
  subroutine fc_select_random_from(m, n, selection)
    integer(i64), intent(in) :: m, n
    integer(i64), intent(out) :: selection(n)
    integer(i64) :: i, j, cnt, tmp
    integer(i64) :: hcap, hidx
    integer(i64), allocatable :: htab(:), full(:)
    real(dp) :: urd

    if (n <= 0_i64 .or. m <= 0_i64) return

    if (m > 3_i64 * n) then
      ! Floyd's / unique random draw with open-addressing hash set (empty = -1)
      hcap = 16_i64
      do while (hcap < 4_i64 * n)
        hcap = hcap * 2_i64
      end do
      allocate(htab(0:hcap - 1_i64))
      htab = -1_i64
      cnt = 0_i64
      do while (cnt < n)
        urd = fc_urand(0_i64)
        j = int(urd * real(m, dp), i64)
        if (j >= m) j = m - 1_i64
        hidx = iand(ieor(j, ishft(j, -17)), hcap - 1_i64)
        do
          if (htab(hidx) == -1_i64) then
            htab(hidx) = j
            cnt = cnt + 1_i64
            selection(cnt) = j
            exit
          else if (htab(hidx) == j) then
            exit
          end if
          hidx = iand(hidx + 1_i64, hcap - 1_i64)
        end do
      end do
      deallocate(htab)
    else
      ! Fisher-Yates shuffle up through n elements
      allocate(full(m))
      do i = 1_i64, m
        full(i) = i - 1_i64
      end do
      do i = 1_i64, n
        urd = fc_urand(0_i64)
        j = int(urd * real(m - (i - 1_i64), dp), i64) + i
        if (j > m) j = m
        tmp = full(i); full(i) = full(j); full(j) = tmp
      end do
      selection(1:n) = full(1:n)
      deallocate(full)
    end if
  end subroutine fc_select_random_from

  subroutine sort_pairs_by_first(n, keys, vals)
    integer(i64), intent(in) :: n
    integer(i64), intent(inout) :: keys(n), vals(n)
    integer(i64) :: i, j, ktmp, vtmp

    ! Insertion/shell sort (n is small, typically <= few thousand)
    do i = 2_i64, n
      ktmp = keys(i)
      vtmp = vals(i)
      j = i - 1_i64
      do while (j >= 1_i64)
        if (keys(j) <= ktmp) exit
        keys(j + 1_i64) = keys(j)
        vals(j + 1_i64) = vals(j)
        j = j - 1_i64
      end do
      keys(j + 1_i64) = ktmp
      vals(j + 1_i64) = vtmp
    end do
  end subroutine sort_pairs_by_first

  subroutine sampler_finish_process(f1, f2, c1, c2, rsq, r_in, i1, i2, sep, n, k_tot)
    type(fc_field_t), intent(in) :: f1, f2
    integer(i64), intent(in) :: c1, c2, n
    real(dp), intent(in) :: rsq, r_in
    integer(i64), intent(inout) :: i1(n), i2(n), k_tot
    real(dp), intent(inout) :: sep(n)

    integer(i64) :: n1, n2, m, p1, p2, j, idx, n_places, next_p, tmp
    integer(i64), allocatable :: selection(:), place_k(:), place_j(:)
    real(dp) :: r, urd

    n1 = f1%cn(c1)
    n2 = f2%cn(c2)
    m = n1 * n2
    if (r_in == 0.0_dp) then
      r = fc_sqrt(rsq)
    else
      r = r_in
    end if

    if (k_tot + m <= n) then
      do p1 = f1%cpstart(c1), f1%cpend(c1)
        do p2 = f2%cpstart(c2), f2%cpend(c2)
          k_tot = k_tot + 1_i64
          i1(k_tot) = f1%perm(p1)
          i2(k_tot) = f2%perm(p2)
          sep(k_tot) = r
        end do
      end do
    else if (m <= n) then
      do p1 = f1%cpstart(c1), f1%cpend(c1)
        do p2 = f2%cpstart(c2), f2%cpend(c2)
          j = k_tot
          if (k_tot >= n) then
            urd = fc_urand(0_i64)
            j = int(urd * real(k_tot + 1_i64, dp), i64)
          end if
          if (j < n) then
            i1(j + 1_i64) = f1%perm(p1)
            i2(j + 1_i64) = f2%perm(p2)
            sep(j + 1_i64) = r
          end if
          k_tot = k_tot + 1_i64
        end do
      end do
    else
      allocate(selection(n))
      call fc_select_random_from(k_tot + m, n, selection)
      do idx = k_tot + 1_i64, n
        j = selection(idx)
        if (j < n) then
          tmp = selection(idx)
          selection(idx) = selection(j + 1_i64)
          selection(j + 1_i64) = tmp
        end if
      end do

      n_places = 0_i64
      do idx = 1_i64, n
        if (selection(idx) >= k_tot) n_places = n_places + 1_i64
      end do
      if (n_places == 0_i64) then
        k_tot = k_tot + m
        deallocate(selection)
        return
      end if

      allocate(place_k(n_places), place_j(n_places))
      next_p = 0_i64
      do idx = 1_i64, n
        if (selection(idx) >= k_tot) then
          next_p = next_p + 1_i64
          place_k(next_p) = selection(idx)
          place_j(next_p) = idx
        end if
      end do
      call sort_pairs_by_first(n_places, place_k, place_j)

      next_p = 1_i64
      idx = k_tot
      outer: do p1 = f1%cpstart(c1), f1%cpend(c1)
        if (place_k(next_p) >= idx + n2) then
          idx = idx + n2
          cycle
        end if
        do p2 = f2%cpstart(c2), f2%cpend(c2)
          if (idx == place_k(next_p)) then
            j = place_j(next_p)
            i1(j) = f1%perm(p1)
            i2(j) = f2%perm(p2)
            sep(j) = r
            next_p = next_p + 1_i64
            if (next_p > n_places) exit outer
          end if
          idx = idx + 1_i64
        end do
      end do outer

      deallocate(selection, place_k, place_j)
      k_tot = k_tot + m
    end if
  end subroutine sampler_finish_process

  recursive subroutine sample_process11(cfg, f1, f2, c1, c2, ctx, i1, i2, sep, n, k_tot)
    type(fc_corr2_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1, f2
    integer(i64), intent(in) :: c1, c2, n
    type(fc_metric_ctx_t), intent(inout) :: ctx
    integer(i64), intent(inout) :: i1(n), i2(n), k_tot
    real(dp), intent(inout) :: sep(n)

    real(dp) :: x1, y1, z1, x2, y2, z2, s1, s2, rsq, s1ps2, rpar
    real(dp) :: r, logr, bsq_eff
    integer(i32) :: k
    logical :: split1, split2, out_flag, ok_single

    if (f1%cw(c1) == 0.0 .or. f2%cw(c2) == 0.0) return

    x1 = f1%cx(c1); y1 = f1%cy(c1)
    x2 = f2%cx(c2); y2 = f2%cy(c2)
    if (f1%coord /= FC_FLAT) then
      z1 = f1%cz(c1); z2 = f2%cz(c2)
    else
      z1 = 0.0_dp; z2 = 0.0_dp
    end if
    s1 = real(f1%csize(c1), dp)
    s2 = real(f2%csize(c2), dp)

    call fc_metric_distsq(ctx, x1, y1, z1, x2, y2, z2, s1, s2, rsq)
    s1ps2 = s1 + s2

    rpar = 0.0_dp
    call fc_metric_is_rpar_outside(ctx, x1, y1, z1, x2, y2, z2, s1ps2, rpar, out_flag)
    if (out_flag) return

    if (fc_bin_too_small_dist(cfg%bin_type, rsq, s1ps2, cfg%minsep, cfg%minsepsq)) then
      call fc_metric_too_small_dist(ctx, x1, y1, z1, x2, y2, z2, rsq, rpar, &
                                    s1ps2, cfg%minsep, cfg%minsepsq, out_flag)
      if (out_flag) return
    end if

    if (fc_bin_too_large_dist(cfg%bin_type, rsq, s1ps2, cfg%maxsep, cfg%maxsepsq)) then
      if (fc_metric_too_large_dist(ctx, x1, y1, z1, x2, y2, z2, rsq, rpar, &
                                   s1ps2, cfg%fullmaxsep, cfg%fullmaxsepsq)) return
    end if

    k = -1_i32
    r = 0.0_dp
    logr = 0.0_dp
    if (fc_metric_is_rpar_inside(ctx, x1, y1, z1, x2, y2, z2, s1ps2, rpar)) then
      call fc_bin_single_bin(cfg%bin_type, rsq, s1ps2, x1, y1, x2, y2, &
                             cfg%binsize, cfg%b, cfg%bsq, cfg%a, cfg%asq, &
                             cfg%minsep, cfg%maxsep, cfg%logminsep, &
                             fc_fix_upstream_quirks, k, r, logr, ok_single)
      if (ok_single) then
        if (fc_bin_is_rsq_in_range(cfg%bin_type, rsq, x1, y1, x2, y2, &
                                   cfg%minsepsq, cfg%maxsep, cfg%maxsepsq)) then
          call sampler_finish_process(f1, f2, c1, c2, rsq, r, i1, i2, sep, n, k_tot)
        end if
        return
      end if
    end if

    split1 = .false.
    split2 = .false.
    bsq_eff = fc_bin_effective_bsq(cfg%bin_type, rsq, cfg%bsq, cfg%asq)
    call fc_calc_split_sq(split1, split2, s1, s2, s1ps2, bsq_eff)

    if (split1 .and. split2) then
      call sample_process11(cfg, f1, f2, f1%cleft(c1),  f2%cleft(c2),  ctx, i1, i2, sep, n, k_tot)
      call sample_process11(cfg, f1, f2, f1%cleft(c1),  f2%cright(c2), ctx, i1, i2, sep, n, k_tot)
      call sample_process11(cfg, f1, f2, f1%cright(c1), f2%cleft(c2),  ctx, i1, i2, sep, n, k_tot)
      call sample_process11(cfg, f1, f2, f1%cright(c1), f2%cright(c2), ctx, i1, i2, sep, n, k_tot)
    else if (split1) then
      call sample_process11(cfg, f1, f2, f1%cleft(c1),  c2, ctx, i1, i2, sep, n, k_tot)
      call sample_process11(cfg, f1, f2, f1%cright(c1), c2, ctx, i1, i2, sep, n, k_tot)
    else
      call sample_process11(cfg, f1, f2, c1, f2%cleft(c2),  ctx, i1, i2, sep, n, k_tot)
      call sample_process11(cfg, f1, f2, c1, f2%cright(c2), ctx, i1, i2, sep, n, k_tot)
    end if
  end subroutine sample_process11

  function fc_corr2_sample_pairs(base_cfg, f1, f2, minsep, maxsep, metric, seed, &
                                 i1, i2, sep, n) result(k_tot)
    type(fc_corr2_cfg_t), intent(in) :: base_cfg
    type(fc_field_t), intent(inout) :: f1, f2
    real(dp), intent(in) :: minsep, maxsep
    integer(i32), intent(in) :: metric
    integer(i64), intent(in) :: seed, n
    integer(i64), intent(out) :: i1(n), i2(n)
    real(dp), intent(out) :: sep(n)
    integer(i64) :: k_tot

    type(fc_corr2_cfg_t) :: scfg
    type(fc_metric_ctx_t) :: ctx
    real(dp) :: dummy_r, s1, s2, rsq, s1ps2, rpar
    integer(i64) :: i, j, c1, c2
    logical :: out_flag

    dummy_r = fc_urand(seed)
    call fc_corr2_cfg_init(scfg, base_cfg%dtype1, base_cfg%dtype2, base_cfg%bin_type, &
                           minsep, maxsep, base_cfg%nbins, base_cfg%binsize, &
                           base_cfg%b, base_cfg%a, base_cfg%minrpar, base_cfg%maxrpar, &
                           base_cfg%xp, base_cfg%yp, base_cfg%zp)

    k_tot = 0_i64
    if (f1%nobj <= 0_i64 .or. f2%nobj <= 0_i64) return

    ctx = fc_make_metric_ctx(scfg, f1%coord, metric)
    s1 = f1%field_size
    s2 = f2%field_size
    call fc_metric_distsq(ctx, f1%center_x, f1%center_y, f1%center_z, &
                          f2%center_x, f2%center_y, f2%center_z, s1, s2, rsq)
    s1ps2 = s1 + s2
    rpar = 0.0_dp
    call fc_metric_is_rpar_outside(ctx, f1%center_x, f1%center_y, f1%center_z, &
                                   f2%center_x, f2%center_y, f2%center_z, s1ps2, rpar, out_flag)
    if (out_flag) return
    if (fc_bin_too_small_dist(scfg%bin_type, rsq, s1ps2, scfg%minsep, scfg%minsepsq)) then
      call fc_metric_too_small_dist(ctx, f1%center_x, f1%center_y, f1%center_z, &
                                    f2%center_x, f2%center_y, f2%center_z, &
                                    rsq, rpar, s1ps2, scfg%minsep, scfg%minsepsq, out_flag)
      if (out_flag) return
    end if
    if (fc_bin_too_large_dist(scfg%bin_type, rsq, s1ps2, scfg%maxsep, scfg%maxsepsq)) then
      if (fc_metric_too_large_dist(ctx, f1%center_x, f1%center_y, f1%center_z, &
                                   f2%center_x, f2%center_y, f2%center_z, &
                                   rsq, rpar, s1ps2, scfg%fullmaxsep, scfg%fullmaxsepsq)) return
    end if

    call fc_field_build_cells(f1)
    call fc_field_build_cells(f2)

    ! Sequential cross traversal matching TreeCorr SamplePairs (SetOMPThreads(1))
    do i = 1_i64, f1%ntop
      c1 = f1%top_nodes(i)
      do j = 1_i64, f2%ntop
        c2 = f2%top_nodes(j)
        call sample_process11(scfg, f1, f2, c1, c2, ctx, i1, i2, sep, n, k_tot)
      end do
    end do
  end function fc_corr2_sample_pairs

end module fc_sample
