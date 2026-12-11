! 2-point dual-tree correlation traversal and OpenMP accumulation.
! Ported from reference/TreeCorr-5.1.4/src/Corr2.cpp
! Copyright (c) 2003-2024 by Mike Jarvis (TreeCorr LICENSE)
module fc_corr2
  !$ use omp_lib
  use fc_kinds, only: dp, sp, i32, i64, FC_FLAT, FC_THREED, FC_SPHERE, &
                      FC_NDATA, FC_KDATA, FC_GDATA, &
                      FC_EUCLIDEAN, FC_ARC, FC_LOG, FC_LINEAR, &
                      fc_fix_upstream_quirks
  use fc_math, only: fc_sqrt, fc_ln, fc_asin
  use fc_tree, only: fc_field_t, fc_node_t
  use fc_field, only: fc_field_build_cells
  use fc_metric, only: fc_metric_ctx_t, fc_metric_distsq, fc_metric_displacement, &
                       fc_metric_is_rpar_outside, fc_metric_is_rpar_inside, &
                       fc_metric_too_small_dist, fc_metric_too_large_dist
  use fc_bintype, only: fc_bin_do_reverse, fc_bin_full_max_sep, fc_bin_effective_bsq, &
                        fc_bin_too_small_dist, fc_bin_too_large_dist, fc_bin_is_rsq_in_range, &
                        fc_bin_calculate_k, fc_bin_single_bin
  use fc_split, only: fc_calc_split_sq
  use fc_project, only: fc_project_one, fc_project_two, fc_both_complex_prod
  implicit none
  private

  public :: fc_corr2_cfg_t, fc_accum_t, fc_corr2_cfg_init, fc_make_metric_ctx, &
            fc_corr2_process_auto, fc_corr2_process_cross, fc_corr2_trivially_zero

  type :: fc_corr2_cfg_t
    integer(i32) :: dtype1 = 0_i32
    integer(i32) :: dtype2 = 0_i32
    integer(i32) :: bin_type = 0_i32
    real(dp) :: minsep = 0.0_dp
    real(dp) :: maxsep = 0.0_dp
    integer(i32) :: nbins = 0_i32
    real(dp) :: binsize = 0.0_dp
    real(dp) :: b = 0.0_dp
    real(dp) :: a = 0.0_dp
    real(dp) :: minrpar = -huge(0.0_dp)
    real(dp) :: maxrpar = huge(0.0_dp)
    real(dp) :: xp = 0.0_dp, yp = 0.0_dp, zp = 0.0_dp
    ! Derived
    real(dp) :: logminsep = 0.0_dp
    real(dp) :: halfminsep = 0.0_dp
    real(dp) :: minsepsq = 0.0_dp
    real(dp) :: maxsepsq = 0.0_dp
    real(dp) :: bsq = 0.0_dp
    real(dp) :: asq = 0.0_dp
    real(dp) :: fullmaxsep = 0.0_dp
    real(dp) :: fullmaxsepsq = 0.0_dp
    logical :: nontrivial_rpar = .false.
    logical :: do_reverse = .false.
    integer(i32) :: algo = 0_i32
  end type fc_corr2_cfg_t

  type :: fc_accum_t
    real(dp), allocatable :: xi0(:), xi1(:), xi2(:), xi3(:)
    real(dp), allocatable :: meanr(:), meanlogr(:), weight(:), npairs(:)
  end type fc_accum_t

contains

  subroutine fc_corr2_cfg_init(cfg, dtype1, dtype2, bin_type, minsep, maxsep, nbins, binsize, &
                               b, a, minrpar, maxrpar, xp, yp, zp)
    type(fc_corr2_cfg_t), intent(out) :: cfg
    integer(i32), intent(in) :: dtype1, dtype2, bin_type, nbins
    real(dp), intent(in) :: minsep, maxsep, binsize, b, a, minrpar, maxrpar, xp, yp, zp

    cfg%dtype1 = dtype1
    cfg%dtype2 = dtype2
    cfg%bin_type = bin_type
    cfg%minsep = minsep
    cfg%maxsep = maxsep
    cfg%nbins = nbins
    cfg%binsize = binsize
    cfg%b = b
    cfg%a = a
    cfg%minrpar = minrpar
    cfg%maxrpar = maxrpar
    cfg%xp = xp; cfg%yp = yp; cfg%zp = zp

    if (minsep > 0.0_dp) then
      cfg%logminsep = fc_ln(minsep)
    else
      cfg%logminsep = 0.0_dp
    end if
    cfg%halfminsep = 0.5_dp * minsep
    cfg%minsepsq = minsep * minsep
    cfg%maxsepsq = maxsep * maxsep
    cfg%bsq = b * b
    cfg%asq = a * a
    cfg%fullmaxsep = fc_bin_full_max_sep(bin_type, maxsep)
    cfg%fullmaxsepsq = cfg%fullmaxsep * cfg%fullmaxsep
    cfg%nontrivial_rpar = (minrpar /= -huge(0.0_dp) .or. maxrpar /= huge(0.0_dp))
    cfg%do_reverse = fc_bin_do_reverse(bin_type)

    if (dtype1 == FC_NDATA .and. dtype2 == FC_NDATA) then
      cfg%algo = 0_i32
    else if (dtype1 <= FC_KDATA .and. dtype2 <= FC_KDATA) then
      cfg%algo = 1_i32
    else if (dtype1 <= FC_KDATA .and. dtype2 > FC_KDATA) then
      cfg%algo = 2_i32
    else
      cfg%algo = 3_i32
    end if
  end subroutine fc_corr2_cfg_init

  function fc_make_metric_ctx(cfg, coord, metric) result(ctx)
    type(fc_corr2_cfg_t), intent(in) :: cfg
    integer(i32), intent(in) :: coord, metric
    type(fc_metric_ctx_t) :: ctx

    ctx%metric = metric
    ctx%coord = coord
    ctx%has_rpar = cfg%nontrivial_rpar .and. (coord == FC_THREED)
    ctx%minrpar = cfg%minrpar
    ctx%maxrpar = cfg%maxrpar
    ctx%xp = cfg%xp; ctx%yp = cfg%yp; ctx%zp = cfg%zp
    ctx%normLsq = 0.0_dp
  end function fc_make_metric_ctx

  subroutine accum_alloc(acc, algo, nbins)
    type(fc_accum_t), intent(out) :: acc
    integer(i32), intent(in) :: algo, nbins

    allocate(acc%meanr(nbins), acc%meanlogr(nbins), acc%weight(nbins), acc%npairs(nbins))
    acc%meanr = 0.0_dp; acc%meanlogr = 0.0_dp; acc%weight = 0.0_dp; acc%npairs = 0.0_dp
    if (algo == 1_i32) then
      allocate(acc%xi0(nbins))
      acc%xi0 = 0.0_dp
    else if (algo == 2_i32) then
      allocate(acc%xi0(nbins), acc%xi1(nbins))
      acc%xi0 = 0.0_dp; acc%xi1 = 0.0_dp
    else if (algo == 3_i32) then
      allocate(acc%xi0(nbins), acc%xi1(nbins), acc%xi2(nbins), acc%xi3(nbins))
      acc%xi0 = 0.0_dp; acc%xi1 = 0.0_dp; acc%xi2 = 0.0_dp; acc%xi3 = 0.0_dp
    end if
  end subroutine accum_alloc

  subroutine accum_dealloc(acc)
    type(fc_accum_t), intent(inout) :: acc
    if (allocated(acc%xi0)) deallocate(acc%xi0)
    if (allocated(acc%xi1)) deallocate(acc%xi1)
    if (allocated(acc%xi2)) deallocate(acc%xi2)
    if (allocated(acc%xi3)) deallocate(acc%xi3)
    if (allocated(acc%meanr)) deallocate(acc%meanr)
    if (allocated(acc%meanlogr)) deallocate(acc%meanlogr)
    if (allocated(acc%weight)) deallocate(acc%weight)
    if (allocated(acc%npairs)) deallocate(acc%npairs)
  end subroutine accum_dealloc

  subroutine direct_process11(cfg, f1, f2, c1, c2, rsq, dx12, dy12, dz12, &
                              k_in, r_in, logr_in, quick, rev, acc)
    type(fc_corr2_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1, f2
    integer(i64), intent(in) :: c1, c2
    real(dp), intent(in) :: rsq, dx12, dy12, dz12, r_in, logr_in
    integer(i32), intent(in) :: k_in
    logical, intent(in) :: quick, rev
    type(fc_accum_t), intent(inout) :: acc

    real(dp) :: x1, y1, z1, x2, y2, z2, r, logr, ww, nn, wwr, wwlogr
    real(dp) :: wk1, wk2, wkk, z1r, z1i, z2r, z2i, xip_r, xip_i, xim_r, xim_i
    integer(i32) :: k, k2, kb, kb2

    x1 = f1%cx(c1); y1 = f1%cy(c1)
    x2 = f2%cx(c2); y2 = f2%cy(c2)
    if (f1%coord /= FC_FLAT) then
      z1 = f1%cz(c1); z2 = f2%cz(c2)
    else
      z1 = 0.0_dp; z2 = 0.0_dp
    end if

    k = k_in
    r = r_in
    logr = logr_in
    if (k < 0_i32) then
      r = fc_sqrt(rsq)
      logr = fc_ln(r)
      k = fc_bin_calculate_k(cfg%bin_type, x1, y1, x2, y2, r, logr, &
                             cfg%binsize, cfg%minsep, cfg%maxsep, cfg%logminsep)
    end if
    if (k == cfg%nbins) k = k - 1_i32
    kb = k + 1_i32 ! 1-based Fortran bin index

    kb2 = 0_i32
    if (rev) then
      k2 = fc_bin_calculate_k(cfg%bin_type, x2, y2, x1, y1, r, logr, &
                              cfg%binsize, cfg%minsep, cfg%maxsep, cfg%logminsep)
      if (k2 == cfg%nbins) k2 = k2 - 1_i32
      kb2 = k2 + 1_i32
    end if

    ww = real(f1%cw(c1), dp) * real(f2%cw(c2), dp)
    acc%weight(kb) = acc%weight(kb) + ww
    if (rev) acc%weight(kb2) = acc%weight(kb2) + ww

    if (.not. quick) then
      nn = real(f1%cn(c1), dp) * real(f2%cn(c2), dp)
      acc%npairs(kb) = acc%npairs(kb) + nn
      wwr = ww * r
      wwlogr = ww * logr
      acc%meanr(kb) = acc%meanr(kb) + wwr
      acc%meanlogr(kb) = acc%meanlogr(kb) + wwlogr
      if (rev) then
        acc%npairs(kb2) = acc%npairs(kb2) + nn
        acc%meanr(kb2) = acc%meanr(kb2) + wwr
        acc%meanlogr(kb2) = acc%meanlogr(kb2) + wwlogr
      end if
    end if

    select case (cfg%algo)
    case (0_i32)
      return
    case (1_i32)
      if (cfg%dtype1 == FC_KDATA) then
        wk1 = real(f1%cwk(c1), dp)
      else
        wk1 = real(f1%cw(c1), dp)
      end if
      if (cfg%dtype2 == FC_KDATA) then
        wk2 = real(f2%cwk(c2), dp)
      else
        wk2 = real(f2%cw(c2), dp)
      end if
      wkk = wk1 * wk2
      acc%xi0(kb) = acc%xi0(kb) + wkk
      if (rev .and. cfg%dtype1 == cfg%dtype2) acc%xi0(kb2) = acc%xi0(kb2) + wkk
    case (2_i32)
      z2r = real(f2%cwz1(c2), dp)
      z2i = real(f2%cwz2(c2), dp)
      call fc_project_one(f1%coord, cfg%dtype2, x1, y1, z1, x2, y2, z2, &
                          dx12, dy12, dz12, z2r, z2i)
      if (cfg%dtype1 == FC_KDATA) then
        wk1 = real(f1%cwk(c1), dp)
      else
        wk1 = real(f1%cw(c1), dp)
      end if
      if (cfg%dtype2 == FC_GDATA) wk1 = -wk1
      acc%xi0(kb) = acc%xi0(kb) + z2r * wk1
      acc%xi1(kb) = acc%xi1(kb) + z2i * wk1
    case (3_i32)
      z1r = real(f1%cwz1(c1), dp); z1i = real(f1%cwz2(c1), dp)
      z2r = real(f2%cwz1(c2), dp); z2i = real(f2%cwz2(c2), dp)
      call fc_project_two(f1%coord, cfg%dtype1, cfg%dtype2, x1, y1, z1, x2, y2, z2, &
                          dx12, dy12, dz12, z1r, z1i, z2r, z2i)
      call fc_both_complex_prod(z2r, z2i, z1r, z1i, xim_r, xim_i, xip_r, xip_i)
      acc%xi0(kb) = acc%xi0(kb) + xip_r
      acc%xi1(kb) = acc%xi1(kb) + xip_i
      acc%xi2(kb) = acc%xi2(kb) + xim_r
      acc%xi3(kb) = acc%xi3(kb) + xim_i
      if (rev .and. cfg%dtype1 == cfg%dtype2) then
        acc%xi0(kb2) = acc%xi0(kb2) + xip_r
        acc%xi1(kb2) = acc%xi1(kb2) + xip_i
        acc%xi2(kb2) = acc%xi2(kb2) + xim_r
        acc%xi3(kb2) = acc%xi3(kb2) + xim_i
      end if
    end select
  end subroutine direct_process11

  recursive subroutine process11(cfg, f1, f2, c1, c2, ctx, quick, rev, acc)
    type(fc_corr2_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1, f2
    integer(i64), intent(in) :: c1, c2
    type(fc_metric_ctx_t), intent(inout) :: ctx
    logical, intent(in) :: quick, rev
    type(fc_accum_t), intent(inout) :: acc

    real(dp) :: x1, y1, z1, x2, y2, z2, s1, s2, rsq, s1ps2, rpar
    real(dp) :: r, logr, bsq_eff, dx12, dy12, dz12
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
          call fc_metric_displacement(ctx, x1, y1, z1, x2, y2, z2, dx12, dy12, dz12)
          call direct_process11(cfg, f1, f2, c1, c2, rsq, dx12, dy12, dz12, &
                                k, r, logr, quick, rev, acc)
        end if
        return
      end if
    end if

    split1 = .false.
    split2 = .false.
    bsq_eff = fc_bin_effective_bsq(cfg%bin_type, rsq, cfg%bsq, cfg%asq)
    call fc_calc_split_sq(split1, split2, s1, s2, s1ps2, bsq_eff)

    if (split1 .and. split2) then
      call process11(cfg, f1, f2, f1%cleft(c1),  f2%cleft(c2),  ctx, quick, rev, acc)
      call process11(cfg, f1, f2, f1%cleft(c1),  f2%cright(c2), ctx, quick, rev, acc)
      call process11(cfg, f1, f2, f1%cright(c1), f2%cleft(c2),  ctx, quick, rev, acc)
      call process11(cfg, f1, f2, f1%cright(c1), f2%cright(c2), ctx, quick, rev, acc)
    else if (split1) then
      call process11(cfg, f1, f2, f1%cleft(c1),  c2, ctx, quick, rev, acc)
      call process11(cfg, f1, f2, f1%cright(c1), c2, ctx, quick, rev, acc)
    else
      call process11(cfg, f1, f2, c1, f2%cleft(c2),  ctx, quick, rev, acc)
      call process11(cfg, f1, f2, c1, f2%cright(c2), ctx, quick, rev, acc)
    end if
  end subroutine process11

  recursive subroutine process2(cfg, f, c12, ctx, quick, rev, acc)
    type(fc_corr2_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f
    integer(i64), intent(in) :: c12
    type(fc_metric_ctx_t), intent(inout) :: ctx
    logical, intent(in) :: quick, rev
    type(fc_accum_t), intent(inout) :: acc

    if (f%cw(c12) == 0.0) return
    if (real(f%csize(c12), dp) <= cfg%halfminsep) return

    call process2(cfg, f, f%cleft(c12),  ctx, quick, rev, acc)
    call process2(cfg, f, f%cright(c12), ctx, quick, rev, acc)
    call process11(cfg, f, f, f%cleft(c12), f%cright(c12), ctx, quick, rev, acc)
  end subroutine process2

  ! Specialized fast-path instantiations (quick=.false., rev=.false., has_rpar=.false.)
  ! Log + Euclidean + Sphere (fast_id = 1..4)
#define FC_SPEC_BIN 0
#define FC_SPEC_METRIC 1
#define FC_SPEC_COORD 3
#define FC_SPEC_ALGO 0
#define FC_SPEC_P11 p11_log_es_0
#define FC_SPEC_P2 p2_log_es_0
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#define FC_SPEC_ALGO 1
#define FC_SPEC_P11 p11_log_es_1
#define FC_SPEC_P2 p2_log_es_1
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#define FC_SPEC_ALGO 2
#define FC_SPEC_P11 p11_log_es_2
#define FC_SPEC_P2 p2_log_es_2
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#define FC_SPEC_ALGO 3
#define FC_SPEC_P11 p11_log_es_3
#define FC_SPEC_P2 p2_log_es_3
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#undef FC_SPEC_METRIC
#undef FC_SPEC_COORD

  ! Log + Arc + Sphere (fast_id = 5..8)
#define FC_SPEC_METRIC 4
#define FC_SPEC_COORD 3
#define FC_SPEC_ALGO 0
#define FC_SPEC_P11 p11_log_as_0
#define FC_SPEC_P2 p2_log_as_0
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#define FC_SPEC_ALGO 1
#define FC_SPEC_P11 p11_log_as_1
#define FC_SPEC_P2 p2_log_as_1
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#define FC_SPEC_ALGO 2
#define FC_SPEC_P11 p11_log_as_2
#define FC_SPEC_P2 p2_log_as_2
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#define FC_SPEC_ALGO 3
#define FC_SPEC_P11 p11_log_as_3
#define FC_SPEC_P2 p2_log_as_3
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#undef FC_SPEC_METRIC
#undef FC_SPEC_COORD

  ! Log + Euclidean + Flat (fast_id = 9..12)
#define FC_SPEC_METRIC 1
#define FC_SPEC_COORD 1
#define FC_SPEC_ALGO 0
#define FC_SPEC_P11 p11_log_ef_0
#define FC_SPEC_P2 p2_log_ef_0
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#define FC_SPEC_ALGO 1
#define FC_SPEC_P11 p11_log_ef_1
#define FC_SPEC_P2 p2_log_ef_1
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#define FC_SPEC_ALGO 2
#define FC_SPEC_P11 p11_log_ef_2
#define FC_SPEC_P2 p2_log_ef_2
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#define FC_SPEC_ALGO 3
#define FC_SPEC_P11 p11_log_ef_3
#define FC_SPEC_P2 p2_log_ef_3
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#undef FC_SPEC_METRIC
#undef FC_SPEC_COORD
#undef FC_SPEC_BIN

  ! Linear + Euclidean + Sphere (fast_id = 13..16)
#define FC_SPEC_BIN 1
#define FC_SPEC_METRIC 1
#define FC_SPEC_COORD 3
#define FC_SPEC_ALGO 0
#define FC_SPEC_P11 p11_lin_es_0
#define FC_SPEC_P2 p2_lin_es_0
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#define FC_SPEC_ALGO 1
#define FC_SPEC_P11 p11_lin_es_1
#define FC_SPEC_P2 p2_lin_es_1
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#define FC_SPEC_ALGO 2
#define FC_SPEC_P11 p11_lin_es_2
#define FC_SPEC_P2 p2_lin_es_2
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#define FC_SPEC_ALGO 3
#define FC_SPEC_P11 p11_lin_es_3
#define FC_SPEC_P2 p2_lin_es_3
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#undef FC_SPEC_METRIC
#undef FC_SPEC_COORD

  ! Linear + Arc + Sphere (fast_id = 17..20)
#define FC_SPEC_METRIC 4
#define FC_SPEC_COORD 3
#define FC_SPEC_ALGO 0
#define FC_SPEC_P11 p11_lin_as_0
#define FC_SPEC_P2 p2_lin_as_0
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#define FC_SPEC_ALGO 1
#define FC_SPEC_P11 p11_lin_as_1
#define FC_SPEC_P2 p2_lin_as_1
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#define FC_SPEC_ALGO 2
#define FC_SPEC_P11 p11_lin_as_2
#define FC_SPEC_P2 p2_lin_as_2
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#define FC_SPEC_ALGO 3
#define FC_SPEC_P11 p11_lin_as_3
#define FC_SPEC_P2 p2_lin_as_3
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#undef FC_SPEC_METRIC
#undef FC_SPEC_COORD

  ! Linear + Euclidean + Flat (fast_id = 21..24)
#define FC_SPEC_METRIC 1
#define FC_SPEC_COORD 1
#define FC_SPEC_ALGO 0
#define FC_SPEC_P11 p11_lin_ef_0
#define FC_SPEC_P2 p2_lin_ef_0
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#define FC_SPEC_ALGO 1
#define FC_SPEC_P11 p11_lin_ef_1
#define FC_SPEC_P2 p2_lin_ef_1
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#define FC_SPEC_ALGO 2
#define FC_SPEC_P11 p11_lin_ef_2
#define FC_SPEC_P2 p2_lin_ef_2
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#define FC_SPEC_ALGO 3
#define FC_SPEC_P11 p11_lin_ef_3
#define FC_SPEC_P2 p2_lin_ef_3
#include "fc_corr2_spec.inc"
#undef FC_SPEC_ALGO
#undef FC_SPEC_P11
#undef FC_SPEC_P2
#undef FC_SPEC_METRIC
#undef FC_SPEC_COORD
#undef FC_SPEC_BIN

  pure function select_fast_kernel(cfg, coord, metric, quick, rev) result(fid)
    type(fc_corr2_cfg_t), intent(in) :: cfg
    integer(i32), intent(in) :: coord, metric
    logical, intent(in) :: quick, rev
    integer(i32) :: fid, bin_idx, mc_idx

    fid = 0_i32
    if (quick .or. rev .or. cfg%nontrivial_rpar) return

    if (cfg%bin_type == FC_LOG) then
      bin_idx = 0_i32
    else if (cfg%bin_type == FC_LINEAR) then
      bin_idx = 1_i32
    else
      return
    end if

    if (metric == FC_EUCLIDEAN .and. coord == FC_SPHERE) then
      mc_idx = 0_i32
    else if (metric == FC_ARC .and. coord == FC_SPHERE) then
      mc_idx = 1_i32
    else if (metric == FC_EUCLIDEAN .and. coord == FC_FLAT) then
      mc_idx = 2_i32
    else
      return
    end if

    if (cfg%algo == 2_i32 .and. cfg%dtype2 /= FC_GDATA) return
    if (cfg%algo == 3_i32 .and. (cfg%dtype1 /= FC_GDATA .or. cfg%dtype2 /= FC_GDATA)) return
    if (cfg%algo < 0_i32 .or. cfg%algo > 3_i32) return

    fid = 1_i32 + cfg%algo + 4_i32 * mc_idx + 12_i32 * bin_idx
  end function select_fast_kernel

  subroutine run_auto_node(fast_id, cfg, f, i, ntop, ctx, quick, rev, acc)
    integer(i32), intent(in) :: fast_id
    type(fc_corr2_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f
    integer(i64), intent(in) :: i, ntop
    type(fc_metric_ctx_t), intent(inout) :: ctx
    logical, intent(in) :: quick, rev
    type(fc_accum_t), intent(inout) :: acc
    integer(i64) :: j, c1, c2

    c1 = f%top_nodes(i)
    select case (fast_id)
    case (1_i32)
      call p2_log_es_0(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_log_es_0(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case (2_i32)
      call p2_log_es_1(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_log_es_1(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case (3_i32)
      call p2_log_es_2(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_log_es_2(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case (4_i32)
      call p2_log_es_3(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_log_es_3(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case (5_i32)
      call p2_log_as_0(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_log_as_0(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case (6_i32)
      call p2_log_as_1(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_log_as_1(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case (7_i32)
      call p2_log_as_2(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_log_as_2(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case (8_i32)
      call p2_log_as_3(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_log_as_3(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case (9_i32)
      call p2_log_ef_0(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_log_ef_0(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case (10_i32)
      call p2_log_ef_1(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_log_ef_1(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case (11_i32)
      call p2_log_ef_2(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_log_ef_2(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case (12_i32)
      call p2_log_ef_3(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_log_ef_3(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case (13_i32)
      call p2_lin_es_0(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_lin_es_0(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case (14_i32)
      call p2_lin_es_1(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_lin_es_1(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case (15_i32)
      call p2_lin_es_2(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_lin_es_2(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case (16_i32)
      call p2_lin_es_3(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_lin_es_3(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case (17_i32)
      call p2_lin_as_0(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_lin_as_0(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case (18_i32)
      call p2_lin_as_1(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_lin_as_1(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case (19_i32)
      call p2_lin_as_2(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_lin_as_2(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case (20_i32)
      call p2_lin_as_3(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_lin_as_3(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case (21_i32)
      call p2_lin_ef_0(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_lin_ef_0(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case (22_i32)
      call p2_lin_ef_1(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_lin_ef_1(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case (23_i32)
      call p2_lin_ef_2(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_lin_ef_2(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case (24_i32)
      call p2_lin_ef_3(cfg, f, f%nodes, c1, acc)
      do j = i + 1_i64, ntop
        call p11_lin_ef_3(cfg, f, f, f%nodes, f%nodes, c1, f%top_nodes(j), acc)
      end do
    case default
      call process2(cfg, f, c1, ctx, quick, rev, acc)
      do j = i + 1_i64, ntop
        c2 = f%top_nodes(j)
        call process11(cfg, f, f, c1, c2, ctx, quick, rev, acc)
      end do
    end select
  end subroutine run_auto_node

  subroutine run_cross_node(fast_id, cfg, f1, f2, i, n2, ctx, quick, acc)
    integer(i32), intent(in) :: fast_id
    type(fc_corr2_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1, f2
    integer(i64), intent(in) :: i, n2
    type(fc_metric_ctx_t), intent(inout) :: ctx
    logical, intent(in) :: quick
    type(fc_accum_t), intent(inout) :: acc
    integer(i64) :: j, c1, c2

    c1 = f1%top_nodes(i)
    select case (fast_id)
    case (1_i32)
      do j = 1_i64, n2
        call p11_log_es_0(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case (2_i32)
      do j = 1_i64, n2
        call p11_log_es_1(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case (3_i32)
      do j = 1_i64, n2
        call p11_log_es_2(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case (4_i32)
      do j = 1_i64, n2
        call p11_log_es_3(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case (5_i32)
      do j = 1_i64, n2
        call p11_log_as_0(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case (6_i32)
      do j = 1_i64, n2
        call p11_log_as_1(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case (7_i32)
      do j = 1_i64, n2
        call p11_log_as_2(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case (8_i32)
      do j = 1_i64, n2
        call p11_log_as_3(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case (9_i32)
      do j = 1_i64, n2
        call p11_log_ef_0(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case (10_i32)
      do j = 1_i64, n2
        call p11_log_ef_1(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case (11_i32)
      do j = 1_i64, n2
        call p11_log_ef_2(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case (12_i32)
      do j = 1_i64, n2
        call p11_log_ef_3(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case (13_i32)
      do j = 1_i64, n2
        call p11_lin_es_0(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case (14_i32)
      do j = 1_i64, n2
        call p11_lin_es_1(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case (15_i32)
      do j = 1_i64, n2
        call p11_lin_es_2(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case (16_i32)
      do j = 1_i64, n2
        call p11_lin_es_3(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case (17_i32)
      do j = 1_i64, n2
        call p11_lin_as_0(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case (18_i32)
      do j = 1_i64, n2
        call p11_lin_as_1(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case (19_i32)
      do j = 1_i64, n2
        call p11_lin_as_2(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case (20_i32)
      do j = 1_i64, n2
        call p11_lin_as_3(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case (21_i32)
      do j = 1_i64, n2
        call p11_lin_ef_0(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case (22_i32)
      do j = 1_i64, n2
        call p11_lin_ef_1(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case (23_i32)
      do j = 1_i64, n2
        call p11_lin_ef_2(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case (24_i32)
      do j = 1_i64, n2
        call p11_lin_ef_3(cfg, f1, f2, f1%nodes, f2%nodes, c1, f2%top_nodes(j), acc)
      end do
    case default
      do j = 1_i64, n2
        c2 = f2%top_nodes(j)
        call process11(cfg, f1, f2, c1, c2, ctx, quick, .false., acc)
      end do
    end select
  end subroutine run_cross_node

  subroutine merge_accum_into(cfg, src, xi0, xi1, xi2, xi3, meanr, meanlogr, weight, npairs)
    type(fc_corr2_cfg_t), intent(in) :: cfg
    type(fc_accum_t), intent(in) :: src
    real(dp), intent(inout) :: xi0(*), xi1(*), xi2(*), xi3(*)
    real(dp), intent(inout) :: meanr(*), meanlogr(*), weight(*), npairs(*)
    integer(i32) :: k

    do k = 1_i32, cfg%nbins
      weight(k) = weight(k) + src%weight(k)
      meanr(k) = meanr(k) + src%meanr(k)
      meanlogr(k) = meanlogr(k) + src%meanlogr(k)
      npairs(k) = npairs(k) + src%npairs(k)
    end do
    if (cfg%algo == 1_i32) then
      do k = 1_i32, cfg%nbins
        xi0(k) = xi0(k) + src%xi0(k)
      end do
    else if (cfg%algo == 2_i32) then
      do k = 1_i32, cfg%nbins
        xi0(k) = xi0(k) + src%xi0(k)
        xi1(k) = xi1(k) + src%xi1(k)
      end do
    else if (cfg%algo == 3_i32) then
      do k = 1_i32, cfg%nbins
        xi0(k) = xi0(k) + src%xi0(k)
        xi1(k) = xi1(k) + src%xi1(k)
        xi2(k) = xi2(k) + src%xi2(k)
        xi3(k) = xi3(k) + src%xi3(k)
      end do
    end if
  end subroutine merge_accum_into

  subroutine fc_corr2_process_auto(cfg, f, metric, quick, xi0, xi1, xi2, xi3, &
                                   meanr, meanlogr, weight, npairs)
    type(fc_corr2_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(inout) :: f
    integer(i32), intent(in) :: metric
    logical, intent(in) :: quick
    real(dp), intent(inout) :: xi0(*), xi1(*), xi2(*), xi3(*)
    real(dp), intent(inout) :: meanr(*), meanlogr(*), weight(*), npairs(*)

    type(fc_accum_t), allocatable :: thread_accs(:)
    integer :: max_t, tid
    integer(i32) :: fast_id
    integer(i64) :: i, ntop
    logical :: rev
    type(fc_metric_ctx_t) :: ctx

    call fc_field_build_cells(f)
    ntop = f%ntop
    if (ntop <= 0_i64) return
    rev = cfg%do_reverse
    fast_id = select_fast_kernel(cfg, f%coord, metric, quick, rev)

    max_t = 1
    !$ max_t = omp_get_max_threads()
    allocate(thread_accs(max_t))

    !$omp parallel private(tid, i, ctx)
    tid = 1
    !$ tid = omp_get_thread_num() + 1
    call accum_alloc(thread_accs(tid), cfg%algo, cfg%nbins)
    ctx = fc_make_metric_ctx(cfg, f%coord, metric)
    !$omp do schedule(dynamic)
    do i = 1_i64, ntop
      call run_auto_node(fast_id, cfg, f, i, ntop, ctx, quick, rev, thread_accs(tid))
    end do
    !$omp end do
    !$omp end parallel

    ! Deterministic ordered merge over threads
    do tid = 1, max_t
      if (.not. allocated(thread_accs(tid)%weight)) cycle
      call merge_accum_into(cfg, thread_accs(tid), xi0, xi1, xi2, xi3, &
                            meanr, meanlogr, weight, npairs)
      call accum_dealloc(thread_accs(tid))
    end do
    deallocate(thread_accs)
  end subroutine fc_corr2_process_auto

  subroutine fc_corr2_process_cross(cfg, f1, f2, metric, quick, xi0, xi1, xi2, xi3, &
                                    meanr, meanlogr, weight, npairs)
    type(fc_corr2_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(inout) :: f1, f2
    integer(i32), intent(in) :: metric
    logical, intent(in) :: quick
    real(dp), intent(inout) :: xi0(*), xi1(*), xi2(*), xi3(*)
    real(dp), intent(inout) :: meanr(*), meanlogr(*), weight(*), npairs(*)

    type(fc_metric_ctx_t) :: ctx1, ctx
    real(dp) :: s1, s2, rsq, s1ps2, rpar
    type(fc_accum_t), allocatable :: thread_accs(:)
    integer :: max_t, tid
    integer(i32) :: fast_id
    integer(i64) :: i, n1, n2
    logical :: out_flag

    if (f1%nobj <= 0_i64 .or. f2%nobj <= 0_i64) return

    ! Whole-field early exit (Corr2.cpp:215-231)
    ctx1 = fc_make_metric_ctx(cfg, f1%coord, metric)
    s1 = f1%field_size
    s2 = f2%field_size
    call fc_metric_distsq(ctx1, f1%center_x, f1%center_y, f1%center_z, &
                          f2%center_x, f2%center_y, f2%center_z, s1, s2, rsq)
    s1ps2 = s1 + s2
    rpar = 0.0_dp
    call fc_metric_is_rpar_outside(ctx1, f1%center_x, f1%center_y, f1%center_z, &
                                   f2%center_x, f2%center_y, f2%center_z, s1ps2, rpar, out_flag)
    if (out_flag) return
    if (fc_bin_too_small_dist(cfg%bin_type, rsq, s1ps2, cfg%minsep, cfg%minsepsq)) then
      call fc_metric_too_small_dist(ctx1, f1%center_x, f1%center_y, f1%center_z, &
                                    f2%center_x, f2%center_y, f2%center_z, &
                                    rsq, rpar, s1ps2, cfg%minsep, cfg%minsepsq, out_flag)
      if (out_flag) return
    end if
    if (fc_bin_too_large_dist(cfg%bin_type, rsq, s1ps2, cfg%maxsep, cfg%maxsepsq)) then
      if (fc_metric_too_large_dist(ctx1, f1%center_x, f1%center_y, f1%center_z, &
                                   f2%center_x, f2%center_y, f2%center_z, &
                                   rsq, rpar, s1ps2, cfg%fullmaxsep, cfg%fullmaxsepsq)) return
    end if

    call fc_field_build_cells(f1)
    call fc_field_build_cells(f2)
    n1 = f1%ntop
    n2 = f2%ntop
    if (n1 <= 0_i64 .or. n2 <= 0_i64) return

    fast_id = select_fast_kernel(cfg, f1%coord, metric, quick, .false.)

    max_t = 1
    !$ max_t = omp_get_max_threads()
    allocate(thread_accs(max_t))

    !$omp parallel private(tid, i, ctx)
    tid = 1
    !$ tid = omp_get_thread_num() + 1
    call accum_alloc(thread_accs(tid), cfg%algo, cfg%nbins)
    ctx = fc_make_metric_ctx(cfg, f1%coord, metric)
    !$omp do schedule(dynamic)
    do i = 1_i64, n1
      call run_cross_node(fast_id, cfg, f1, f2, i, n2, ctx, quick, thread_accs(tid))
    end do
    !$omp end do
    !$omp end parallel

    do tid = 1, max_t
      if (.not. allocated(thread_accs(tid)%weight)) cycle
      call merge_accum_into(cfg, thread_accs(tid), xi0, xi1, xi2, xi3, &
                            meanr, meanlogr, weight, npairs)
      call accum_dealloc(thread_accs(tid))
    end do
    deallocate(thread_accs)
  end subroutine fc_corr2_process_cross

  function fc_corr2_trivially_zero(cfg, metric, coord, x1, y1, z1, s1_in, x2, y2, z2, s2_in) result(res)
    type(fc_corr2_cfg_t), intent(in) :: cfg
    integer(i32), intent(in) :: metric, coord
    real(dp), intent(in) :: x1, y1, z1, s1_in, x2, y2, z2, s2_in
    integer(i32) :: res
    type(fc_metric_ctx_t) :: ctx
    real(dp) :: s1, s2, rsq, s1ps2

    ctx%metric = metric
    ctx%coord = coord
    ctx%has_rpar = .false.
    ctx%minrpar = -huge(0.0_dp)
    ctx%maxrpar = huge(0.0_dp)
    ctx%xp = cfg%xp; ctx%yp = cfg%yp; ctx%zp = cfg%zp
    ctx%normLsq = 0.0_dp

    s1 = s1_in
    s2 = s2_in
    call fc_metric_distsq(ctx, x1, y1, z1, x2, y2, z2, s1, s2, rsq)
    s1ps2 = s1 + s2
    if (fc_bin_too_large_dist(cfg%bin_type, rsq, s1ps2, cfg%maxsep, cfg%maxsepsq) .and. &
        fc_metric_too_large_dist(ctx, x1, y1, z1, x2, y2, z2, rsq, 0.0_dp, &
                                 s1ps2, cfg%fullmaxsep, cfg%fullmaxsepsq)) then
      res = 1_i32
    else
      res = 0_i32
    end if
  end function fc_corr2_trivially_zero

end module fc_corr2
