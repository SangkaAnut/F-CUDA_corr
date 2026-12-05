! 3-point correlation traversal (LogRUV, LogSAS, and dispatch to LogMultipole).
! Ported from reference/TreeCorr-5.1.4/src/Corr3.cpp
! Copyright (c) 2003-2024 by Mike Jarvis (TreeCorr LICENSE)
module fc_corr3
  !$ use omp_lib
  use fc_kinds, only: dp, sp, i32, i64, FC_PI, FC_FLAT, FC_THREED, FC_SPHERE, &
                      FC_EUCLIDEAN, FC_ARC, FC_NDATA, FC_KDATA, FC_ZDATA, FC_GDATA, &
                      FC_LOG, FC_LOGRUV, FC_LOGSAS, FC_LOGMULTIPOLE, &
                      fc_fix_upstream_quirks
  use fc_math, only: fc_sqrt, fc_ln, fc_asin, fc_acos
  use fc_tree, only: fc_field_t, fc_node_t
  use fc_field, only: fc_field_build_cells
  use fc_metric, only: fc_metric_ctx_t, fc_metric_distsq, fc_metric_displacement, &
                       fc_metric_is_rpar_outside, fc_metric_is_rpar_inside, &
                       fc_metric_too_large_dist, fc_metric_triple_distsq_raw, &
                       fc_metric_ccw_raw
  use fc_bintype, only: fc_bin_too_small_dist, fc_bin_too_large_dist, &
                        fc_bin3_too_small_s2, fc_bin3_no_allowed_angles, &
                        fc_bin3_stop111, fc_bin3_single_bin, &
                        fc_bin3_is_triangle_in_range, fc_bin3_trivial_stop
  use fc_project, only: fc_both_complex_prod, fc_project3_centroid_1, &
                        fc_project3_centroid_2, fc_project3_centroid_3
  use fc_multipole, only: fc_corr3_cfg_t, fc_corr3_accum_t, &
                          fc_corr3_cfg_init, fc_corr3_make_metric_ctx, &
                          fc_corr3_accum_alloc, fc_corr3_accum_destroy, fc_corr3_accum_add, &
                          fc_multipole_auto, fc_multipole_cross12, &
                          fc_multipole_cross21, fc_multipole_cross
  implicit none

contains

  pure function get_wk(f, u) result(val)
    type(fc_field_t), intent(in) :: f
    integer(i64), intent(in) :: u
    real(dp) :: val
    if (f%dtype == FC_NDATA) then
      val = real(f%cw(u), dp)
    else
      val = real(f%cwk(u), dp)
    end if
  end function get_wk

  pure function get_cz(f, u) result(val)
    type(fc_field_t), intent(in) :: f
    integer(i64), intent(in) :: u
    real(dp) :: val
    if (f%coord == FC_FLAT) then
      val = 0.0_dp
    else
      val = f%cz(u)
    end if
  end function get_cz

  ! ------------------------------------------------------------------
  ! triviallyZero (Corr3.cpp:276-298)
  ! ------------------------------------------------------------------

  function fc_corr3_trivially_zero(cfg, metric, coord, &
      x1, y1, z1, s1_in, x2, y2, z2, s2_in, x3, y3, z3, s3_in, &
      ordered, p13) result(res)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    integer(i32), intent(in) :: metric, coord, ordered
    real(dp), intent(in) :: x1, y1, z1, s1_in, x2, y2, z2, s2_in, x3, y3, z3, s3_in
    logical, intent(in) :: p13
    logical :: res

    type(fc_metric_ctx_t) :: ctx
    real(dp) :: s1, s2, s3, dsq, d1sq, d2sq, d3sq

    ctx%metric = metric
    ctx%coord = coord
    ctx%has_rpar = .false.
    ctx%minrpar = -huge(0.0_dp)
    ctx%maxrpar = huge(0.0_dp)
    ctx%xp = cfg%xp; ctx%yp = cfg%yp; ctx%zp = cfg%zp
    ctx%normLsq = 0.0_dp

    s1 = s1_in; s2 = s2_in; s3 = s3_in
    if (p13) then
      call fc_metric_distsq(ctx, x1, y1, z1, x3, y3, z3, s1, s3, dsq)
      if (fc_bin_too_large_dist(FC_LOG, dsq, s1 + s3, cfg%maxsep, cfg%maxsepsq)) then
        res = fc_metric_too_large_dist(ctx, x1, y1, z1, x3, y3, z3, dsq, 0.0_dp, &
                                       s1 + s3, cfg%maxsep, cfg%maxsepsq)
      else
        res = .false.
      end if
    else
      d1sq = 0.0_dp; d2sq = 0.0_dp; d3sq = 0.0_dp
      call fc_metric_triple_distsq_raw(metric, coord, cfg%xp, cfg%yp, cfg%zp, &
          fc_fix_upstream_quirks, x1, y1, z1, x2, y2, z2, x3, y3, z3, &
          ctx%normLsq, d1sq, d2sq, d3sq)
      res = fc_bin3_trivial_stop(cfg%bin_type, d1sq, d2sq, d3sq, s1, s2, s3, ordered, &
                                 cfg%minsep, cfg%minsepsq, cfg%maxsep, cfg%maxsepsq)
    end if
  end function fc_corr3_trivially_zero

  ! ------------------------------------------------------------------
  ! finishProcess (DirectHelper<0,1,2,3,13,4,5,6,16>) (Corr3.cpp:3113-3621)
  ! ------------------------------------------------------------------

  subroutine tri_finish_process(cfg, f1, u1, f2, u2, f3, u3, coord, &
      d1, d2, d3, r23x, r23y, r23z, r13x, r13y, r13z, r12x, r12y, r12z, &
      u_val, v_val, logd1, logd2, logd3, idx, quick, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1, f2, f3
    integer(i64), intent(in) :: u1, u2, u3
    integer(i32), intent(in) :: coord, idx
    real(dp), intent(in) :: d1, d2, d3
    real(dp), intent(in) :: r23x, r23y, r23z, r13x, r13y, r13z, r12x, r12y, r12z
    real(dp), intent(in) :: u_val, v_val, logd1, logd2, logd3
    logical, intent(in) :: quick
    type(fc_corr3_accum_t), intent(inout) :: acc

    real(dp) :: www, nnn, k1, k2, k3
    real(dp) :: g1r, g1i, g2r, g2i, g3r, g3i
    real(dp) :: p_r, p_i, cp_r, cp_i
    real(dp) :: g1g2r, g1g2i, g1cg2r, g1cg2i
    real(dp) :: gam0r, gam0i, gam1r, gam1i, gam2r, gam2i, gam3r, gam3i
    real(dp) :: x1, y1, z1, x2, y2, z2, x3, y3, z3

    www = real(f1%cw(u1), dp) * real(f2%cw(u2), dp) * real(f3%cw(u3), dp)
    acc%weight(idx) = acc%weight(idx) + www

    if (.not. quick) then
      nnn = real(f1%cn(u1), dp) * real(f2%cn(u2), dp) * real(f3%cn(u3), dp)
      acc%ntri(idx) = acc%ntri(idx) + nnn
      acc%meand1(idx) = acc%meand1(idx) + www * d1
      acc%meanlogd1(idx) = acc%meanlogd1(idx) + www * logd1
      acc%meand2(idx) = acc%meand2(idx) + www * d2
      acc%meanlogd2(idx) = acc%meanlogd2(idx) + www * logd2
      acc%meand3(idx) = acc%meand3(idx) + www * d3
      acc%meanlogd3(idx) = acc%meanlogd3(idx) + www * logd3
      acc%meanu(idx) = acc%meanu(idx) + www * u_val
      acc%meanv(idx) = acc%meanv(idx) + www * v_val
    end if

    if (cfg%direct_algo == 0_i32) return

    if (cfg%direct_algo == 1_i32) then
      acc%zeta(idx, 1) = acc%zeta(idx, 1) + get_wk(f1, u1) * get_wk(f2, u2) * get_wk(f3, u3)
      return
    end if

    x1 = f1%cx(u1); y1 = f1%cy(u1); z1 = get_cz(f1, u1)
    x2 = f2%cx(u2); y2 = f2%cy(u2); z2 = get_cz(f2, u2)
    x3 = f3%cx(u3); y3 = f3%cy(u3); z3 = get_cz(f3, u3)

    select case (cfg%direct_algo)
    case (2_i32)
      ! NGG / KGG
      k1 = get_wk(f1, u1)
      g2r = real(f2%cwz1(u2), dp); g2i = real(f2%cwz2(u2), dp)
      g3r = real(f3%cwz1(u3), dp); g3i = real(f3%cwz2(u3), dp)
      call fc_project3_centroid_2(coord, cfg%d2, cfg%d3, &
          x1, y1, z1, x2, y2, z2, x3, y3, z3, &
          r12x, r12y, r12z, r13x, r13y, r13z, g2r, g2i, g3r, g3i)
      call fc_both_complex_prod(g2r, g2i, g3r, g3i, p_r, p_i, cp_r, cp_i)
      acc%zeta(idx, 1) = acc%zeta(idx, 1) + k1 * p_r
      acc%zeta(idx, 2) = acc%zeta(idx, 2) + k1 * p_i
      acc%zeta(idx, 3) = acc%zeta(idx, 3) + k1 * cp_r
      acc%zeta(idx, 4) = acc%zeta(idx, 4) + k1 * cp_i

    case (3_i32)
      ! NNG / KKG / NKG / KNG
      g3r = real(f3%cwz1(u3), dp); g3i = real(f3%cwz2(u3), dp)
      call fc_project3_centroid_1(coord, cfg%d3, &
          x1, y1, z1, x2, y2, z2, x3, y3, z3, &
          r12x, r12y, r12z, r13x, r13y, r13z, g3r, g3i)
      k1 = get_wk(f1, u1) * get_wk(f2, u2)
      acc%zeta(idx, 1) = acc%zeta(idx, 1) + k1 * g3r
      acc%zeta(idx, 2) = acc%zeta(idx, 2) + k1 * g3i

    case (13_i32)
      ! NGN / KGK / NGK / KGN
      g2r = real(f2%cwz1(u2), dp); g2i = real(f2%cwz2(u2), dp)
      call fc_project3_centroid_1(coord, cfg%d2, &
          x3, y3, z3, x1, y1, z1, x2, y2, z2, &
          -r13x, -r13y, -r13z, -r23x, -r23y, -r23z, g2r, g2i)
      k1 = get_wk(f1, u1) * get_wk(f3, u3)
      acc%zeta(idx, 1) = acc%zeta(idx, 1) + k1 * g2r
      acc%zeta(idx, 2) = acc%zeta(idx, 2) + k1 * g2i

    case (4_i32)
      ! GNN / GKK / GNK / GKN
      g1r = real(f1%cwz1(u1), dp); g1i = real(f1%cwz2(u1), dp)
      call fc_project3_centroid_1(coord, cfg%d1, &
          x2, y2, z2, x3, y3, z3, x1, y1, z1, &
          r23x, r23y, r23z, -r12x, -r12y, -r12z, g1r, g1i)
      k2 = get_wk(f2, u2) * get_wk(f3, u3)
      acc%zeta(idx, 1) = acc%zeta(idx, 1) + g1r * k2
      acc%zeta(idx, 2) = acc%zeta(idx, 2) + g1i * k2

    case (5_i32)
      ! GGG
      g1r = real(f1%cwz1(u1), dp); g1i = real(f1%cwz2(u1), dp)
      g2r = real(f2%cwz1(u2), dp); g2i = real(f2%cwz2(u2), dp)
      g3r = real(f3%cwz1(u3), dp); g3i = real(f3%cwz2(u3), dp)
      call fc_project3_centroid_3(coord, cfg%d1, cfg%d2, cfg%d3, &
          x1, y1, z1, x2, y2, z2, x3, y3, z3, &
          r12x, r12y, r12z, r13x, r13y, r13z, g1r, g1i, g2r, g2i, g3r, g3i)
      call fc_both_complex_prod(g1r, g1i, g2r, g2i, g1g2r, g1g2i, g1cg2r, g1cg2i)
      call fc_both_complex_prod(g3r, g3i, g1g2r, g1g2i, gam0r, gam0i, gam3r, gam3i)
      call fc_both_complex_prod(g1cg2r, g1cg2i, g3r, g3i, gam1r, gam1i, gam2r, gam2i)
      acc%zeta(idx, 1) = acc%zeta(idx, 1) + gam0r
      acc%zeta(idx, 2) = acc%zeta(idx, 2) + gam0i
      acc%zeta(idx, 3) = acc%zeta(idx, 3) + gam1r
      acc%zeta(idx, 4) = acc%zeta(idx, 4) + gam1i
      acc%zeta(idx, 5) = acc%zeta(idx, 5) + gam2r
      acc%zeta(idx, 6) = acc%zeta(idx, 6) + gam2i
      acc%zeta(idx, 7) = acc%zeta(idx, 7) + gam3r
      acc%zeta(idx, 8) = acc%zeta(idx, 8) + gam3i

    case (6_i32)
      ! GNG / GKG
      g1r = real(f1%cwz1(u1), dp); g1i = real(f1%cwz2(u1), dp)
      g3r = real(f3%cwz1(u3), dp); g3i = real(f3%cwz2(u3), dp)
      call fc_project3_centroid_2(coord, cfg%d3, cfg%d1, &
          x2, y2, z2, x3, y3, z3, x1, y1, z1, &
          r23x, r23y, r23z, -r12x, -r12y, -r12z, g3r, g3i, g1r, g1i)
      k2 = get_wk(f2, u2)
      call fc_both_complex_prod(g1r, g1i, g3r, g3i, p_r, p_i, cp_r, cp_i)
      acc%zeta(idx, 1) = acc%zeta(idx, 1) + k2 * p_r
      acc%zeta(idx, 2) = acc%zeta(idx, 2) + k2 * p_i
      acc%zeta(idx, 3) = acc%zeta(idx, 3) + k2 * cp_r
      acc%zeta(idx, 4) = acc%zeta(idx, 4) + k2 * cp_i

    case (16_i32)
      ! GGN / GGK
      g1r = real(f1%cwz1(u1), dp); g1i = real(f1%cwz2(u1), dp)
      g2r = real(f2%cwz1(u2), dp); g2i = real(f2%cwz2(u2), dp)
      call fc_project3_centroid_2(coord, cfg%d1, cfg%d2, &
          x3, y3, z3, x1, y1, z1, x2, y2, z2, &
          -r13x, -r13y, -r13z, -r23x, -r23y, -r23z, g1r, g1i, g2r, g2i)
      k3 = get_wk(f3, u3)
      call fc_both_complex_prod(g1r, g1i, g2r, g2i, p_r, p_i, cp_r, cp_i)
      acc%zeta(idx, 1) = acc%zeta(idx, 1) + k3 * p_r
      acc%zeta(idx, 2) = acc%zeta(idx, 2) + k3 * p_i
      acc%zeta(idx, 3) = acc%zeta(idx, 3) + k3 * cp_r
      acc%zeta(idx, 4) = acc%zeta(idx, 4) + k3 * cp_i
    end select
  end subroutine tri_finish_process

  ! ------------------------------------------------------------------
  ! Recursive process111Sorted, process111, process12, process21, process3
  ! ------------------------------------------------------------------

  recursive subroutine tri_process111_sorted(cfg, f1, u1, f2, u2, f3, u3, &
      ocode, ctx, d1sq, d2sq, d3sq, quick, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1, f2, f3
    integer(i64), intent(in) :: u1, u2, u3
    integer(i32), intent(in) :: ocode
    type(fc_metric_ctx_t), intent(in) :: ctx
    real(dp), intent(in) :: d1sq, d2sq, d3sq
    logical, intent(in) :: quick
    type(fc_corr3_accum_t), intent(inout) :: acc

    real(dp) :: s1, s2, s3, x1, y1, z1, x2, y2, z2, x3, y3, z3
    real(dp) :: rpar2, rpar3, d1, d2, d3, u_val, v_val
    real(dp) :: logd1, logd2, logd3
    real(dp) :: r23x, r23y, r23z, r13x, r13y, r13z, r12x, r12y, r12z
    logical :: stop_flag, ok, split1, split2, split3, in_range, out2, out3
    integer(i32) :: idx0

    s1 = real(f1%csize(u1), dp)
    s2 = real(f2%csize(u2), dp)
    s3 = real(f3%csize(u3), dp)
    x1 = f1%cx(u1); y1 = f1%cy(u1); z1 = get_cz(f1, u1)
    x2 = f2%cx(u2); y2 = f2%cy(u2); z2 = get_cz(f2, u2)
    x3 = f3%cx(u3); y3 = f3%cy(u3); z3 = get_cz(f3, u3)

    rpar2 = 0.0_dp; rpar3 = 0.0_dp
    call fc_metric_is_rpar_outside(ctx, x1, y1, z1, x2, y2, z2, s1 + s2, rpar2, out2)
    if (out2) return
    call fc_metric_is_rpar_outside(ctx, x1, y1, z1, x3, y3, z3, s1 + s3, rpar3, out3)
    if (out3) return

    d1 = -1.0_dp; d2 = -1.0_dp; d3 = -1.0_dp; u_val = -1.0_dp; v_val = -1.0_dp
    call fc_bin3_stop111(cfg%bin_type, ocode, ctx%metric, ctx%coord, ctx%xp, ctx%yp, ctx%zp, &
        fc_fix_upstream_quirks, d1sq, d2sq, d3sq, s1, s2, s3, &
        x1, y1, z1, x2, y2, z2, x3, y3, z3, &
        d1, d2, d3, u_val, v_val, &
        cfg%minsep, cfg%minsepsq, cfg%maxsep, cfg%maxsepsq, &
        cfg%minu, cfg%minusq, cfg%maxu, cfg%maxusq, &
        cfg%minv, cfg%minvsq, cfg%maxv, cfg%maxvsq, stop_flag)
    if (stop_flag) return

    split1 = .false.; split2 = .false.; split3 = .false.
    ok = .false.
    if (fc_metric_is_rpar_inside(ctx, x1, y1, z1, x2, y2, z2, s1 + s2, rpar2)) then
      if (fc_metric_is_rpar_inside(ctx, x1, y1, z1, x3, y3, z3, s1 + s3, rpar3)) then
        call fc_bin3_single_bin(cfg%bin_type, d1sq, d2sq, d3sq, s1, s2, s3, &
            cfg%b, cfg%a, cfg%bu, cfg%bv, cfg%bsq, cfg%asq, cfg%busq, cfg%bvsq, &
            split1, split2, split3, d1, d2, d3, u_val, v_val, ok)
      end if
    end if

    if (ok) then
      if (f1%dtype /= cfg%d1 .or. f2%dtype /= cfg%d2 .or. f3%dtype /= cfg%d3) return
      call fc_bin3_is_triangle_in_range(cfg%bin_type, ocode, ctx%metric, ctx%coord, &
          ctx%xp, ctx%yp, ctx%zp, x1, y1, z1, x2, y2, z2, x3, y3, z3, &
          d1, d2, d3, u_val, v_val, &
          cfg%logminsep, cfg%minsep, cfg%maxsep, cfg%binsize, cfg%nbins, &
          cfg%minu, cfg%maxu, cfg%ubinsize, cfg%nubins, &
          cfg%minv, cfg%maxv, cfg%vbinsize, cfg%nvbins, cfg%ntot, &
          logd1, logd2, logd3, idx0, in_range)
      if (in_range) then
        call fc_metric_displacement(ctx, x2, y2, z2, x3, y3, z3, r23x, r23y, r23z)
        call fc_metric_displacement(ctx, x1, y1, z1, x3, y3, z3, r13x, r13y, r13z)
        call fc_metric_displacement(ctx, x1, y1, z1, x2, y2, z2, r12x, r12y, r12z)
        call tri_finish_process(cfg, f1, u1, f2, u2, f3, u3, ctx%coord, &
            d1, d2, d3, r23x, r23y, r23z, r13x, r13y, r13z, r12x, r12y, r12z, &
            u_val, v_val, logd1, logd2, logd3, idx0 + 1_i32, quick, acc)
      end if
    else
      if (ctx%has_rpar .and. .not. (split1 .or. split2 .or. split3)) then
        if (s2 > s3) then
          if (s2 > s1) then; split2 = .true.; else; split1 = .true.; end if
        else
          if (s3 > s1) then; split3 = .true.; else; split1 = .true.; end if
        end if
      end if

      if (split3) then
        if (split2) then
          if (split1) then
            call tri_process111(cfg, f1, f1%cleft(u1),  f2, f2%cleft(u2),  f3, f3%cleft(u3), &
                                ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
            call tri_process111(cfg, f1, f1%cleft(u1),  f2, f2%cleft(u2),  f3, f3%cright(u3), &
                                ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
            call tri_process111(cfg, f1, f1%cleft(u1),  f2, f2%cright(u2), f3, f3%cleft(u3), &
                                ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
            call tri_process111(cfg, f1, f1%cleft(u1),  f2, f2%cright(u2), f3, f3%cright(u3), &
                                ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
            call tri_process111(cfg, f1, f1%cright(u1), f2, f2%cleft(u2),  f3, f3%cleft(u3), &
                                ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
            call tri_process111(cfg, f1, f1%cright(u1), f2, f2%cleft(u2),  f3, f3%cright(u3), &
                                ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
            call tri_process111(cfg, f1, f1%cright(u1), f2, f2%cright(u2), f3, f3%cleft(u3), &
                                ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
            call tri_process111(cfg, f1, f1%cright(u1), f2, f2%cright(u2), f3, f3%cright(u3), &
                                ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
          else
            call tri_process111(cfg, f1, u1, f2, f2%cleft(u2),  f3, f3%cleft(u3),  ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
            call tri_process111(cfg, f1, u1, f2, f2%cleft(u2),  f3, f3%cright(u3), ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
            call tri_process111(cfg, f1, u1, f2, f2%cright(u2), f3, f3%cleft(u3),  ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
            call tri_process111(cfg, f1, u1, f2, f2%cright(u2), f3, f3%cright(u3), ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
          end if
        else
          if (split1) then
            call tri_process111(cfg, f1, f1%cleft(u1),  f2, u2, f3, f3%cleft(u3),  ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
            call tri_process111(cfg, f1, f1%cleft(u1),  f2, u2, f3, f3%cright(u3), ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
            call tri_process111(cfg, f1, f1%cright(u1), f2, u2, f3, f3%cleft(u3),  ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
            call tri_process111(cfg, f1, f1%cright(u1), f2, u2, f3, f3%cright(u3), ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
          else
            call tri_process111(cfg, f1, u1, f2, u2, f3, f3%cleft(u3),  ocode, ctx, 0.0_dp, 0.0_dp, d3sq, quick, acc)
            call tri_process111(cfg, f1, u1, f2, u2, f3, f3%cright(u3), ocode, ctx, 0.0_dp, 0.0_dp, d3sq, quick, acc)
          end if
        end if
      else
        if (split2) then
          if (split1) then
            call tri_process111(cfg, f1, f1%cleft(u1),  f2, f2%cleft(u2),  f3, u3, ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
            call tri_process111(cfg, f1, f1%cleft(u1),  f2, f2%cright(u2), f3, u3, ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
            call tri_process111(cfg, f1, f1%cright(u1), f2, f2%cleft(u2),  f3, u3, ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
            call tri_process111(cfg, f1, f1%cright(u1), f2, f2%cright(u2), f3, u3, ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
          else
            call tri_process111(cfg, f1, u1, f2, f2%cleft(u2),  f3, u3, ocode, ctx, 0.0_dp, d2sq, 0.0_dp, quick, acc)
            call tri_process111(cfg, f1, u1, f2, f2%cright(u2), f3, u3, ocode, ctx, 0.0_dp, d2sq, 0.0_dp, quick, acc)
          end if
        else
          call tri_process111(cfg, f1, f1%cleft(u1),  f2, u2, f3, u3, ocode, ctx, d1sq, 0.0_dp, 0.0_dp, quick, acc)
          call tri_process111(cfg, f1, f1%cright(u1), f2, u2, f3, u3, ocode, ctx, d1sq, 0.0_dp, 0.0_dp, quick, acc)
        end if
      end if
    end if
  end subroutine tri_process111_sorted

  recursive subroutine tri_process111(cfg, f1, u1, f2, u2, f3, u3, &
      ocode, ctx, d1sq_in, d2sq_in, d3sq_in, quick, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1, f2, f3
    integer(i64), intent(in) :: u1, u2, u3
    integer(i32), intent(in) :: ocode
    type(fc_metric_ctx_t), intent(in) :: ctx
    real(dp), intent(in) :: d1sq_in, d2sq_in, d3sq_in
    logical, intent(in) :: quick
    type(fc_corr3_accum_t), intent(inout) :: acc

    real(dp) :: d1sq, d2sq, d3sq, z1, z2, z3, normLsq_tmp
    logical :: sort_d123, swap_23, ccw

    if (real(f1%cw(u1), dp) == 0.0_dp .or. real(f2%cw(u2), dp) == 0.0_dp .or. &
        real(f3%cw(u3), dp) == 0.0_dp) return

    z1 = get_cz(f1, u1); z2 = get_cz(f2, u2); z3 = get_cz(f3, u3)
    d1sq = d1sq_in; d2sq = d2sq_in; d3sq = d3sq_in
    normLsq_tmp = ctx%normLsq
    call fc_metric_triple_distsq_raw(ctx%metric, ctx%coord, ctx%xp, ctx%yp, ctx%zp, &
        fc_fix_upstream_quirks, &
        f1%cx(u1), f1%cy(u1), z1, &
        f2%cx(u2), f2%cy(u2), z2, &
        f3%cx(u3), f3%cy(u3), z3, normLsq_tmp, d1sq, d2sq, d3sq)

    sort_d123 = (cfg%bin_type == FC_LOGRUV)
    swap_23 = (cfg%bin_type == FC_LOGSAS)

    if (ocode == 0_i32) then
      if (sort_d123) then
        if (d1sq > d2sq) then
          if (d2sq > d3sq) then
            call tri_process111_sorted(cfg, f1, u1, f2, u2, f3, u3, 0_i32, ctx, d1sq, d2sq, d3sq, quick, acc)
          else if (d1sq > d3sq) then
            call tri_process111_sorted(cfg, f1, u1, f3, u3, f2, u2, 0_i32, ctx, d1sq, d3sq, d2sq, quick, acc)
          else
            call tri_process111_sorted(cfg, f3, u3, f1, u1, f2, u2, 0_i32, ctx, d3sq, d1sq, d2sq, quick, acc)
          end if
        else
          if (d1sq > d3sq) then
            call tri_process111_sorted(cfg, f2, u2, f1, u1, f3, u3, 0_i32, ctx, d2sq, d1sq, d3sq, quick, acc)
          else if (d2sq > d3sq) then
            call tri_process111_sorted(cfg, f2, u2, f3, u3, f1, u1, 0_i32, ctx, d2sq, d3sq, d1sq, quick, acc)
          else
            call tri_process111_sorted(cfg, f3, u3, f2, u2, f1, u1, 0_i32, ctx, d3sq, d2sq, d1sq, quick, acc)
          end if
        end if
      else if (swap_23) then
        ccw = fc_metric_ccw_raw(ctx%metric, ctx%coord, ctx%xp, ctx%yp, ctx%zp, &
            f1%cx(u1), f1%cy(u1), z1, &
            f3%cx(u3), f3%cy(u3), z3, &
            f2%cx(u2), f2%cy(u2), z2)
        if (.not. ccw) then
          call tri_process111_sorted(cfg, f1, u1, f3, u3, f2, u2, 1_i32, ctx, d1sq, d3sq, d2sq, quick, acc)
          call tri_process111_sorted(cfg, f2, u2, f1, u1, f3, u3, 1_i32, ctx, d2sq, d1sq, d3sq, quick, acc)
          call tri_process111_sorted(cfg, f3, u3, f2, u2, f1, u1, 1_i32, ctx, d3sq, d2sq, d1sq, quick, acc)
        else
          call tri_process111_sorted(cfg, f1, u1, f2, u2, f3, u3, 1_i32, ctx, d1sq, d2sq, d3sq, quick, acc)
          call tri_process111_sorted(cfg, f3, u3, f1, u1, f2, u2, 1_i32, ctx, d3sq, d1sq, d2sq, quick, acc)
          call tri_process111_sorted(cfg, f2, u2, f3, u3, f1, u1, 1_i32, ctx, d2sq, d3sq, d1sq, quick, acc)
        end if
      else
        call tri_process111_sorted(cfg, f1, u1, f3, u3, f2, u2, 4_i32, ctx, d1sq, d3sq, d2sq, quick, acc)
        call tri_process111_sorted(cfg, f1, u1, f2, u2, f3, u3, 4_i32, ctx, d1sq, d2sq, d3sq, quick, acc)
        call tri_process111_sorted(cfg, f2, u2, f1, u1, f3, u3, 4_i32, ctx, d2sq, d1sq, d3sq, quick, acc)
        call tri_process111_sorted(cfg, f2, u2, f3, u3, f1, u1, 4_i32, ctx, d2sq, d3sq, d1sq, quick, acc)
        call tri_process111_sorted(cfg, f3, u3, f2, u2, f1, u1, 4_i32, ctx, d3sq, d2sq, d1sq, quick, acc)
        call tri_process111_sorted(cfg, f3, u3, f1, u1, f2, u2, 4_i32, ctx, d3sq, d1sq, d2sq, quick, acc)
      end if

    else if (ocode == 1_i32) then
      if (sort_d123) then
        if (d2sq > d3sq) then
          call tri_process111_sorted(cfg, f1, u1, f2, u2, f3, u3, 1_i32, ctx, d1sq, d2sq, d3sq, quick, acc)
        else
          call tri_process111_sorted(cfg, f1, u1, f3, u3, f2, u2, 1_i32, ctx, d1sq, d3sq, d2sq, quick, acc)
        end if
      else if (swap_23) then
        ccw = fc_metric_ccw_raw(ctx%metric, ctx%coord, ctx%xp, ctx%yp, ctx%zp, &
            f1%cx(u1), f1%cy(u1), z1, &
            f3%cx(u3), f3%cy(u3), z3, &
            f2%cx(u2), f2%cy(u2), z2)
        if (.not. ccw) then
          call tri_process111_sorted(cfg, f1, u1, f3, u3, f2, u2, 1_i32, ctx, d1sq, d3sq, d2sq, quick, acc)
        else
          call tri_process111_sorted(cfg, f1, u1, f2, u2, f3, u3, 1_i32, ctx, d1sq, d2sq, d3sq, quick, acc)
        end if
      else
        call tri_process111_sorted(cfg, f1, u1, f2, u2, f3, u3, 4_i32, ctx, d1sq, d2sq, d3sq, quick, acc)
        call tri_process111_sorted(cfg, f1, u1, f3, u3, f2, u2, 4_i32, ctx, d1sq, d3sq, d2sq, quick, acc)
      end if

    else if (ocode == 2_i32) then
      if (sort_d123) then
        if (d1sq > d3sq) then
          call tri_process111_sorted(cfg, f1, u1, f2, u2, f3, u3, 2_i32, ctx, d1sq, d2sq, d3sq, quick, acc)
        else
          call tri_process111_sorted(cfg, f3, u3, f2, u2, f1, u1, 2_i32, ctx, d3sq, d2sq, d1sq, quick, acc)
        end if
      else
        call tri_process111_sorted(cfg, f1, u1, f2, u2, f3, u3, 4_i32, ctx, d1sq, d2sq, d3sq, quick, acc)
        call tri_process111_sorted(cfg, f3, u3, f2, u2, f1, u1, 4_i32, ctx, d3sq, d2sq, d1sq, quick, acc)
      end if

    else if (ocode == 3_i32) then
      if (sort_d123) then
        if (d1sq > d2sq) then
          call tri_process111_sorted(cfg, f1, u1, f2, u2, f3, u3, 3_i32, ctx, d1sq, d2sq, d3sq, quick, acc)
        else
          call tri_process111_sorted(cfg, f2, u2, f1, u1, f3, u3, 3_i32, ctx, d2sq, d1sq, d3sq, quick, acc)
        end if
      else
        call tri_process111_sorted(cfg, f1, u1, f2, u2, f3, u3, 4_i32, ctx, d1sq, d2sq, d3sq, quick, acc)
        call tri_process111_sorted(cfg, f2, u2, f1, u1, f3, u3, 4_i32, ctx, d2sq, d1sq, d3sq, quick, acc)
      end if

    else
      call tri_process111_sorted(cfg, f1, u1, f2, u2, f3, u3, 4_i32, ctx, d1sq, d2sq, d3sq, quick, acc)
    end if
  end subroutine tri_process111

  recursive subroutine tri_process12(cfg, f1, u1, f2, u2, ocode, ctx, quick, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1, f2
    integer(i64), intent(in) :: u1, u2
    integer(i32), intent(in) :: ocode
    type(fc_metric_ctx_t), intent(in) :: ctx
    logical, intent(in) :: quick
    type(fc_corr3_accum_t), intent(inout) :: acc

    type(fc_metric_ctx_t) :: ctx_loc
    real(dp) :: s1, s2, rsq, s1ps2

    if (real(f1%cw(u1), dp) == 0.0_dp .or. real(f2%cw(u2), dp) == 0.0_dp) return
    s2 = real(f2%csize(u2), dp)
    if (fc_bin3_too_small_s2(cfg%bin_type, s2, cfg%halfminsep, cfg%minu)) return

    ctx_loc = ctx
    s1 = real(f1%csize(u1), dp)
    call fc_metric_distsq(ctx_loc, f1%cx(u1), f1%cy(u1), get_cz(f1, u1), &
                          f2%cx(u2), f2%cy(u2), get_cz(f2, u2), s1, s2, rsq)
    s1ps2 = s1 + s2

    if (fc_bin_too_small_dist(FC_LOG, rsq, s1ps2, cfg%minsep, cfg%minsepsq)) return
    if (fc_bin_too_large_dist(FC_LOG, rsq, s1ps2, cfg%maxsep, cfg%maxsepsq)) return
    if (fc_bin3_no_allowed_angles(cfg%bin_type, ocode, rsq, s1ps2, s1, s2, &
                                  cfg%halfminsep, cfg%minu, cfg%minusq, cfg%maxv)) return

    if (s1 > s2) then
      call tri_process12(cfg, f1, f1%cleft(u1),  f2, f2%cleft(u2),  ocode, ctx, quick, acc)
      call tri_process12(cfg, f1, f1%cleft(u1),  f2, f2%cright(u2), ocode, ctx, quick, acc)
      call tri_process12(cfg, f1, f1%cright(u1), f2, f2%cleft(u2),  ocode, ctx, quick, acc)
      call tri_process12(cfg, f1, f1%cright(u1), f2, f2%cright(u2), ocode, ctx, quick, acc)
      call tri_process111(cfg, f1, f1%cleft(u1),  f2, f2%cleft(u2), f2, f2%cright(u2), &
                          ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
      call tri_process111(cfg, f1, f1%cright(u1), f2, f2%cleft(u2), f2, f2%cright(u2), &
                          ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
    else
      call tri_process12(cfg, f1, u1, f2, f2%cleft(u2),  ocode, ctx, quick, acc)
      call tri_process12(cfg, f1, u1, f2, f2%cright(u2), ocode, ctx, quick, acc)
      call tri_process111(cfg, f1, u1, f2, f2%cleft(u2), f2, f2%cright(u2), ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
    end if
  end subroutine tri_process12

  recursive subroutine tri_process21(cfg, f1, u1, f2, u2, ocode, ctx, quick, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1, f2
    integer(i64), intent(in) :: u1, u2
    integer(i32), intent(in) :: ocode
    type(fc_metric_ctx_t), intent(in) :: ctx
    logical, intent(in) :: quick
    type(fc_corr3_accum_t), intent(inout) :: acc

    type(fc_metric_ctx_t) :: ctx_loc
    real(dp) :: s1, s2, rsq, s1ps2

    if (real(f1%cw(u1), dp) == 0.0_dp .or. real(f2%cw(u2), dp) == 0.0_dp) return
    s1 = real(f1%csize(u1), dp)
    if (fc_bin3_too_small_s2(cfg%bin_type, s1, cfg%halfminsep, cfg%minu)) return

    ctx_loc = ctx
    s2 = real(f2%csize(u2), dp)
    call fc_metric_distsq(ctx_loc, f1%cx(u1), f1%cy(u1), get_cz(f1, u1), &
                          f2%cx(u2), f2%cy(u2), get_cz(f2, u2), s1, s2, rsq)
    s1ps2 = s1 + s2

    if (fc_bin_too_small_dist(FC_LOG, rsq, s1ps2, cfg%minsep, cfg%minsepsq)) return
    if (fc_bin_too_large_dist(FC_LOG, rsq, s1ps2, cfg%maxsep, cfg%maxsepsq)) return
    if (fc_bin3_no_allowed_angles(cfg%bin_type, ocode, rsq, s1ps2, s2, s1, &
                                  cfg%halfminsep, cfg%minu, cfg%minusq, cfg%maxv)) return

    if (s2 > s1) then
      call tri_process21(cfg, f1, f1%cleft(u1),  f2, f2%cleft(u2),  ocode, ctx, quick, acc)
      call tri_process21(cfg, f1, f1%cleft(u1),  f2, f2%cright(u2), ocode, ctx, quick, acc)
      call tri_process21(cfg, f1, f1%cright(u1), f2, f2%cleft(u2),  ocode, ctx, quick, acc)
      call tri_process21(cfg, f1, f1%cright(u1), f2, f2%cright(u2), ocode, ctx, quick, acc)
      call tri_process111(cfg, f1, f1%cleft(u1), f1, f1%cright(u1), f2, f2%cleft(u2), &
                          ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
      call tri_process111(cfg, f1, f1%cleft(u1), f1, f1%cright(u1), f2, f2%cright(u2), &
                          ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
    else
      call tri_process21(cfg, f1, f1%cleft(u1),  f2, u2, ocode, ctx, quick, acc)
      call tri_process21(cfg, f1, f1%cright(u1), f2, u2, ocode, ctx, quick, acc)
      call tri_process111(cfg, f1, f1%cleft(u1), f1, f1%cright(u1), f2, u2, ocode, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, acc)
    end if
  end subroutine tri_process21

  recursive subroutine tri_process3(cfg, f1, u1, ctx, quick, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1
    integer(i64), intent(in) :: u1
    type(fc_metric_ctx_t), intent(in) :: ctx
    logical, intent(in) :: quick
    type(fc_corr3_accum_t), intent(inout) :: acc

    if (real(f1%cw(u1), dp) == 0.0_dp) return
    ! Corr3.cpp:589: strict '<' (unlike 2-pt '<=')
    if (real(f1%csize(u1), dp) < cfg%halfminsep) return

    call tri_process3(cfg, f1, f1%cleft(u1),  ctx, quick, acc)
    call tri_process3(cfg, f1, f1%cright(u1), ctx, quick, acc)
    call tri_process12(cfg, f1, f1%cleft(u1),  f1, f1%cright(u1), 0_i32, ctx, quick, acc)
    call tri_process12(cfg, f1, f1%cright(u1), f1, f1%cleft(u1),  0_i32, ctx, quick, acc)
  end subroutine tri_process3

  subroutine fallback_tri111(cfg, fA, fB, fC, fid1, fid2, fid3, u1, u2, u3, &
      oc, coord, metric, d1sq, d2sq, d3sq, is_sorted, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: fA, fB, fC
    integer(i32), intent(in) :: fid1, fid2, fid3, oc, coord, metric
    integer(i64), intent(in) :: u1, u2, u3
    real(dp), intent(in) :: d1sq, d2sq, d3sq
    logical, intent(in) :: is_sorted
    type(fc_corr3_accum_t), intent(inout) :: acc
    type(fc_metric_ctx_t) :: ctx
    integer(i32) :: pcode

    ctx = fc_corr3_make_metric_ctx(cfg, coord, metric)
    pcode = fid1 * 16_i32 + fid2 * 4_i32 + fid3
    select case (pcode)
    case (27_i32) ! (1, 2, 3)
      if (is_sorted) then
        call tri_process111_sorted(cfg, fA, u1, fB, u2, fC, u3, oc, ctx, d1sq, d2sq, d3sq, .false., acc)
      else
        call tri_process111(cfg, fA, u1, fB, u2, fC, u3, oc, ctx, d1sq, d2sq, d3sq, .false., acc)
      end if
    case (30_i32) ! (1, 3, 2)
      if (is_sorted) then
        call tri_process111_sorted(cfg, fA, u1, fC, u2, fB, u3, oc, ctx, d1sq, d2sq, d3sq, .false., acc)
      else
        call tri_process111(cfg, fA, u1, fC, u2, fB, u3, oc, ctx, d1sq, d2sq, d3sq, .false., acc)
      end if
    case (39_i32) ! (2, 1, 3)
      if (is_sorted) then
        call tri_process111_sorted(cfg, fB, u1, fA, u2, fC, u3, oc, ctx, d1sq, d2sq, d3sq, .false., acc)
      else
        call tri_process111(cfg, fB, u1, fA, u2, fC, u3, oc, ctx, d1sq, d2sq, d3sq, .false., acc)
      end if
    case (45_i32) ! (2, 3, 1)
      if (is_sorted) then
        call tri_process111_sorted(cfg, fB, u1, fC, u2, fA, u3, oc, ctx, d1sq, d2sq, d3sq, .false., acc)
      else
        call tri_process111(cfg, fB, u1, fC, u2, fA, u3, oc, ctx, d1sq, d2sq, d3sq, .false., acc)
      end if
    case (54_i32) ! (3, 1, 2)
      if (is_sorted) then
        call tri_process111_sorted(cfg, fC, u1, fA, u2, fB, u3, oc, ctx, d1sq, d2sq, d3sq, .false., acc)
      else
        call tri_process111(cfg, fC, u1, fA, u2, fB, u3, oc, ctx, d1sq, d2sq, d3sq, .false., acc)
      end if
    case default ! (3, 2, 1)
      if (is_sorted) then
        call tri_process111_sorted(cfg, fC, u1, fB, u2, fA, u3, oc, ctx, d1sq, d2sq, d3sq, .false., acc)
      else
        call tri_process111(cfg, fC, u1, fB, u2, fA, u3, oc, ctx, d1sq, d2sq, d3sq, .false., acc)
      end if
    end select
  end subroutine fallback_tri111

  ! ------------------------------------------------------------------
  ! Phase P12 specialized iterative AoS 3-point kernels (LogRUV & LogSAS)
  ! ------------------------------------------------------------------

  ! 1: LogRUV + Euclidean + Flat
#define FC_SPEC3_BIN 0
#define FC_SPEC3_MC 0
#define FC_SPEC3_P111_LOOP p3_ruv_ef_111
#define FC_SPEC3_P111_ONE  p3_ruv_ef_one
#define FC_SPEC3_P12       p3_ruv_ef_12
#define FC_SPEC3_P21       p3_ruv_ef_21
#define FC_SPEC3_P3        p3_ruv_ef_3
#include "fc_corr3_spec.inc"
#undef FC_SPEC3_BIN
#undef FC_SPEC3_MC
#undef FC_SPEC3_P111_LOOP
#undef FC_SPEC3_P111_ONE
#undef FC_SPEC3_P12
#undef FC_SPEC3_P21
#undef FC_SPEC3_P3

  ! 2: LogRUV + Euclidean + Sphere/ThreeD
#define FC_SPEC3_BIN 0
#define FC_SPEC3_MC 1
#define FC_SPEC3_P111_LOOP p3_ruv_es_111
#define FC_SPEC3_P111_ONE  p3_ruv_es_one
#define FC_SPEC3_P12       p3_ruv_es_12
#define FC_SPEC3_P21       p3_ruv_es_21
#define FC_SPEC3_P3        p3_ruv_es_3
#include "fc_corr3_spec.inc"
#undef FC_SPEC3_BIN
#undef FC_SPEC3_MC
#undef FC_SPEC3_P111_LOOP
#undef FC_SPEC3_P111_ONE
#undef FC_SPEC3_P12
#undef FC_SPEC3_P21
#undef FC_SPEC3_P3

  ! 3: LogRUV + Arc + Sphere
#define FC_SPEC3_BIN 0
#define FC_SPEC3_MC 2
#define FC_SPEC3_P111_LOOP p3_ruv_as_111
#define FC_SPEC3_P111_ONE  p3_ruv_as_one
#define FC_SPEC3_P12       p3_ruv_as_12
#define FC_SPEC3_P21       p3_ruv_as_21
#define FC_SPEC3_P3        p3_ruv_as_3
#include "fc_corr3_spec.inc"
#undef FC_SPEC3_BIN
#undef FC_SPEC3_MC
#undef FC_SPEC3_P111_LOOP
#undef FC_SPEC3_P111_ONE
#undef FC_SPEC3_P12
#undef FC_SPEC3_P21
#undef FC_SPEC3_P3

  ! 4: LogSAS + Euclidean + Flat
#define FC_SPEC3_BIN 1
#define FC_SPEC3_MC 0
#define FC_SPEC3_P111_LOOP p3_sas_ef_111
#define FC_SPEC3_P111_ONE  p3_sas_ef_one
#define FC_SPEC3_P12       p3_sas_ef_12
#define FC_SPEC3_P21       p3_sas_ef_21
#define FC_SPEC3_P3        p3_sas_ef_3
#include "fc_corr3_spec.inc"
#undef FC_SPEC3_BIN
#undef FC_SPEC3_MC
#undef FC_SPEC3_P111_LOOP
#undef FC_SPEC3_P111_ONE
#undef FC_SPEC3_P12
#undef FC_SPEC3_P21
#undef FC_SPEC3_P3

  ! 5: LogSAS + Euclidean + Sphere/ThreeD
#define FC_SPEC3_BIN 1
#define FC_SPEC3_MC 1
#define FC_SPEC3_P111_LOOP p3_sas_es_111
#define FC_SPEC3_P111_ONE  p3_sas_es_one
#define FC_SPEC3_P12       p3_sas_es_12
#define FC_SPEC3_P21       p3_sas_es_21
#define FC_SPEC3_P3        p3_sas_es_3
#include "fc_corr3_spec.inc"
#undef FC_SPEC3_BIN
#undef FC_SPEC3_MC
#undef FC_SPEC3_P111_LOOP
#undef FC_SPEC3_P111_ONE
#undef FC_SPEC3_P12
#undef FC_SPEC3_P21
#undef FC_SPEC3_P3

  ! 6: LogSAS + Arc + Sphere
#define FC_SPEC3_BIN 1
#define FC_SPEC3_MC 2
#define FC_SPEC3_P111_LOOP p3_sas_as_111
#define FC_SPEC3_P111_ONE  p3_sas_as_one
#define FC_SPEC3_P12       p3_sas_as_12
#define FC_SPEC3_P21       p3_sas_as_21
#define FC_SPEC3_P3        p3_sas_as_3
#include "fc_corr3_spec.inc"
#undef FC_SPEC3_BIN
#undef FC_SPEC3_MC
#undef FC_SPEC3_P111_LOOP
#undef FC_SPEC3_P111_ONE
#undef FC_SPEC3_P12
#undef FC_SPEC3_P21
#undef FC_SPEC3_P3

  pure function select_fast3_kernel(cfg, coord, metric, quick, has_rpar) result(fid)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    integer(i32), intent(in) :: coord, metric
    logical, intent(in) :: quick, has_rpar
    integer(i32) :: fid, bin_idx, mc_idx

    fid = 0_i32
    if (quick .or. has_rpar) return

    if (cfg%bin_type == FC_LOGRUV) then
      bin_idx = 0_i32
    else if (cfg%bin_type == FC_LOGSAS) then
      bin_idx = 1_i32
    else
      return
    end if

    if (metric == FC_EUCLIDEAN .and. coord == FC_FLAT) then
      mc_idx = 0_i32
    else if (metric == FC_EUCLIDEAN .and. (coord == FC_SPHERE .or. coord == FC_THREED)) then
      mc_idx = 1_i32
    else if (metric == FC_ARC .and. coord == FC_SPHERE) then
      mc_idx = 2_i32
    else
      return
    end if

    fid = 1_i32 + mc_idx + 3_i32 * bin_idx
  end function select_fast3_kernel

  subroutine run_auto3_node(fast_id, cfg, f1, i, n1, coord, acc)
    integer(i32), intent(in) :: fast_id, coord
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1
    integer(i64), intent(in) :: i, n1
    type(fc_corr3_accum_t), intent(inout) :: acc
    integer(i64) :: j, c1, c2

    c1 = f1%top_nodes(i)
    select case (fast_id)
    case (1_i32)
      call p3_ruv_ef_3(cfg, f1, f1%nodes, c1, coord, acc)
      do j = i + 1_i64, n1
        c2 = f1%top_nodes(j)
        call p3_ruv_ef_12(cfg, f1, f1, f1%nodes, f1%nodes, c1, c2, 0_i32, coord, acc)
        call p3_ruv_ef_12(cfg, f1, f1, f1%nodes, f1%nodes, c2, c1, 0_i32, coord, acc)
        if (j < n1) call p3_ruv_ef_111(cfg, f1, f1, f1, f1%nodes, f1%nodes, f1%nodes, &
            c1, c2, 0_i64, f1%top_nodes, j + 1_i64, n1, 3_i32, 0_i32, coord, acc)
      end do
    case (2_i32)
      call p3_ruv_es_3(cfg, f1, f1%nodes, c1, coord, acc)
      do j = i + 1_i64, n1
        c2 = f1%top_nodes(j)
        call p3_ruv_es_12(cfg, f1, f1, f1%nodes, f1%nodes, c1, c2, 0_i32, coord, acc)
        call p3_ruv_es_12(cfg, f1, f1, f1%nodes, f1%nodes, c2, c1, 0_i32, coord, acc)
        if (j < n1) call p3_ruv_es_111(cfg, f1, f1, f1, f1%nodes, f1%nodes, f1%nodes, &
            c1, c2, 0_i64, f1%top_nodes, j + 1_i64, n1, 3_i32, 0_i32, coord, acc)
      end do
    case (3_i32)
      call p3_ruv_as_3(cfg, f1, f1%nodes, c1, coord, acc)
      do j = i + 1_i64, n1
        c2 = f1%top_nodes(j)
        call p3_ruv_as_12(cfg, f1, f1, f1%nodes, f1%nodes, c1, c2, 0_i32, coord, acc)
        call p3_ruv_as_12(cfg, f1, f1, f1%nodes, f1%nodes, c2, c1, 0_i32, coord, acc)
        if (j < n1) call p3_ruv_as_111(cfg, f1, f1, f1, f1%nodes, f1%nodes, f1%nodes, &
            c1, c2, 0_i64, f1%top_nodes, j + 1_i64, n1, 3_i32, 0_i32, coord, acc)
      end do
    case (4_i32)
      call p3_sas_ef_3(cfg, f1, f1%nodes, c1, coord, acc)
      do j = i + 1_i64, n1
        c2 = f1%top_nodes(j)
        call p3_sas_ef_12(cfg, f1, f1, f1%nodes, f1%nodes, c1, c2, 0_i32, coord, acc)
        call p3_sas_ef_12(cfg, f1, f1, f1%nodes, f1%nodes, c2, c1, 0_i32, coord, acc)
        if (j < n1) call p3_sas_ef_111(cfg, f1, f1, f1, f1%nodes, f1%nodes, f1%nodes, &
            c1, c2, 0_i64, f1%top_nodes, j + 1_i64, n1, 3_i32, 0_i32, coord, acc)
      end do
    case (5_i32)
      call p3_sas_es_3(cfg, f1, f1%nodes, c1, coord, acc)
      do j = i + 1_i64, n1
        c2 = f1%top_nodes(j)
        call p3_sas_es_12(cfg, f1, f1, f1%nodes, f1%nodes, c1, c2, 0_i32, coord, acc)
        call p3_sas_es_12(cfg, f1, f1, f1%nodes, f1%nodes, c2, c1, 0_i32, coord, acc)
        if (j < n1) call p3_sas_es_111(cfg, f1, f1, f1, f1%nodes, f1%nodes, f1%nodes, &
            c1, c2, 0_i64, f1%top_nodes, j + 1_i64, n1, 3_i32, 0_i32, coord, acc)
      end do
    case (6_i32)
      call p3_sas_as_3(cfg, f1, f1%nodes, c1, coord, acc)
      do j = i + 1_i64, n1
        c2 = f1%top_nodes(j)
        call p3_sas_as_12(cfg, f1, f1, f1%nodes, f1%nodes, c1, c2, 0_i32, coord, acc)
        call p3_sas_as_12(cfg, f1, f1, f1%nodes, f1%nodes, c2, c1, 0_i32, coord, acc)
        if (j < n1) call p3_sas_as_111(cfg, f1, f1, f1, f1%nodes, f1%nodes, f1%nodes, &
            c1, c2, 0_i64, f1%top_nodes, j + 1_i64, n1, 3_i32, 0_i32, coord, acc)
      end do
    end select
  end subroutine run_auto3_node

  subroutine run_cross12_node(fast_id, cfg, f1, f2, i, n2, ordered, coord, acc)
    integer(i32), intent(in) :: fast_id, ordered, coord
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1, f2
    integer(i64), intent(in) :: i, n2
    type(fc_corr3_accum_t), intent(inout) :: acc
    integer(i64) :: j, c1, c2

    c1 = f1%top_nodes(i)
    select case (fast_id)
    case (1_i32)
      do j = 1_i64, n2
        c2 = f2%top_nodes(j)
        call p3_ruv_ef_12(cfg, f1, f2, f1%nodes, f2%nodes, c1, c2, ordered, coord, acc)
        if (j < n2) call p3_ruv_ef_111(cfg, f1, f2, f2, f1%nodes, f2%nodes, f2%nodes, &
            c1, c2, 0_i64, f2%top_nodes, j + 1_i64, n2, 3_i32, ordered, coord, acc)
      end do
    case (2_i32)
      do j = 1_i64, n2
        c2 = f2%top_nodes(j)
        call p3_ruv_es_12(cfg, f1, f2, f1%nodes, f2%nodes, c1, c2, ordered, coord, acc)
        if (j < n2) call p3_ruv_es_111(cfg, f1, f2, f2, f1%nodes, f2%nodes, f2%nodes, &
            c1, c2, 0_i64, f2%top_nodes, j + 1_i64, n2, 3_i32, ordered, coord, acc)
      end do
    case (3_i32)
      do j = 1_i64, n2
        c2 = f2%top_nodes(j)
        call p3_ruv_as_12(cfg, f1, f2, f1%nodes, f2%nodes, c1, c2, ordered, coord, acc)
        if (j < n2) call p3_ruv_as_111(cfg, f1, f2, f2, f1%nodes, f2%nodes, f2%nodes, &
            c1, c2, 0_i64, f2%top_nodes, j + 1_i64, n2, 3_i32, ordered, coord, acc)
      end do
    case (4_i32)
      do j = 1_i64, n2
        c2 = f2%top_nodes(j)
        call p3_sas_ef_12(cfg, f1, f2, f1%nodes, f2%nodes, c1, c2, ordered, coord, acc)
        if (j < n2) call p3_sas_ef_111(cfg, f1, f2, f2, f1%nodes, f2%nodes, f2%nodes, &
            c1, c2, 0_i64, f2%top_nodes, j + 1_i64, n2, 3_i32, ordered, coord, acc)
      end do
    case (5_i32)
      do j = 1_i64, n2
        c2 = f2%top_nodes(j)
        call p3_sas_es_12(cfg, f1, f2, f1%nodes, f2%nodes, c1, c2, ordered, coord, acc)
        if (j < n2) call p3_sas_es_111(cfg, f1, f2, f2, f1%nodes, f2%nodes, f2%nodes, &
            c1, c2, 0_i64, f2%top_nodes, j + 1_i64, n2, 3_i32, ordered, coord, acc)
      end do
    case (6_i32)
      do j = 1_i64, n2
        c2 = f2%top_nodes(j)
        call p3_sas_as_12(cfg, f1, f2, f1%nodes, f2%nodes, c1, c2, ordered, coord, acc)
        if (j < n2) call p3_sas_as_111(cfg, f1, f2, f2, f1%nodes, f2%nodes, f2%nodes, &
            c1, c2, 0_i64, f2%top_nodes, j + 1_i64, n2, 3_i32, ordered, coord, acc)
      end do
    end select
  end subroutine run_cross12_node

  subroutine run_cross21_node(fast_id, cfg, f1, f2, k, n1, ordered, coord, acc)
    integer(i32), intent(in) :: fast_id, ordered, coord
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1, f2
    integer(i64), intent(in) :: k, n1
    type(fc_corr3_accum_t), intent(inout) :: acc
    integer(i64) :: i, c1, c3

    c3 = f2%top_nodes(k)
    select case (fast_id)
    case (1_i32)
      do i = 1_i64, n1
        c1 = f1%top_nodes(i)
        call p3_ruv_ef_21(cfg, f1, f2, f1%nodes, f2%nodes, c1, c3, ordered, coord, acc)
        if (i < n1) call p3_ruv_ef_111(cfg, f1, f1, f2, f1%nodes, f1%nodes, f2%nodes, &
            c1, 0_i64, c3, f1%top_nodes, i + 1_i64, n1, 2_i32, ordered, coord, acc)
      end do
    case (2_i32)
      do i = 1_i64, n1
        c1 = f1%top_nodes(i)
        call p3_ruv_es_21(cfg, f1, f2, f1%nodes, f2%nodes, c1, c3, ordered, coord, acc)
        if (i < n1) call p3_ruv_es_111(cfg, f1, f1, f2, f1%nodes, f1%nodes, f2%nodes, &
            c1, 0_i64, c3, f1%top_nodes, i + 1_i64, n1, 2_i32, ordered, coord, acc)
      end do
    case (3_i32)
      do i = 1_i64, n1
        c1 = f1%top_nodes(i)
        call p3_ruv_as_21(cfg, f1, f2, f1%nodes, f2%nodes, c1, c3, ordered, coord, acc)
        if (i < n1) call p3_ruv_as_111(cfg, f1, f1, f2, f1%nodes, f1%nodes, f2%nodes, &
            c1, 0_i64, c3, f1%top_nodes, i + 1_i64, n1, 2_i32, ordered, coord, acc)
      end do
    case (4_i32)
      do i = 1_i64, n1
        c1 = f1%top_nodes(i)
        call p3_sas_ef_21(cfg, f1, f2, f1%nodes, f2%nodes, c1, c3, ordered, coord, acc)
        if (i < n1) call p3_sas_ef_111(cfg, f1, f1, f2, f1%nodes, f1%nodes, f2%nodes, &
            c1, 0_i64, c3, f1%top_nodes, i + 1_i64, n1, 2_i32, ordered, coord, acc)
      end do
    case (5_i32)
      do i = 1_i64, n1
        c1 = f1%top_nodes(i)
        call p3_sas_es_21(cfg, f1, f2, f1%nodes, f2%nodes, c1, c3, ordered, coord, acc)
        if (i < n1) call p3_sas_es_111(cfg, f1, f1, f2, f1%nodes, f1%nodes, f2%nodes, &
            c1, 0_i64, c3, f1%top_nodes, i + 1_i64, n1, 2_i32, ordered, coord, acc)
      end do
    case (6_i32)
      do i = 1_i64, n1
        c1 = f1%top_nodes(i)
        call p3_sas_as_21(cfg, f1, f2, f1%nodes, f2%nodes, c1, c3, ordered, coord, acc)
        if (i < n1) call p3_sas_as_111(cfg, f1, f1, f2, f1%nodes, f1%nodes, f2%nodes, &
            c1, 0_i64, c3, f1%top_nodes, i + 1_i64, n1, 2_i32, ordered, coord, acc)
      end do
    end select
  end subroutine run_cross21_node

  subroutine run_cross3_node(fast_id, cfg, f1, f2, f3, i, n2, n3, ordered, coord, acc)
    integer(i32), intent(in) :: fast_id, ordered, coord
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1, f2, f3
    integer(i64), intent(in) :: i, n2, n3
    type(fc_corr3_accum_t), intent(inout) :: acc
    integer(i64) :: j, c1, c2

    c1 = f1%top_nodes(i)
    select case (fast_id)
    case (1_i32)
      do j = 1_i64, n2
        c2 = f2%top_nodes(j)
        call p3_ruv_ef_111(cfg, f1, f2, f3, f1%nodes, f2%nodes, f3%nodes, &
            c1, c2, 0_i64, f3%top_nodes, 1_i64, n3, 3_i32, ordered, coord, acc)
      end do
    case (2_i32)
      do j = 1_i64, n2
        c2 = f2%top_nodes(j)
        call p3_ruv_es_111(cfg, f1, f2, f3, f1%nodes, f2%nodes, f3%nodes, &
            c1, c2, 0_i64, f3%top_nodes, 1_i64, n3, 3_i32, ordered, coord, acc)
      end do
    case (3_i32)
      do j = 1_i64, n2
        c2 = f2%top_nodes(j)
        call p3_ruv_as_111(cfg, f1, f2, f3, f1%nodes, f2%nodes, f3%nodes, &
            c1, c2, 0_i64, f3%top_nodes, 1_i64, n3, 3_i32, ordered, coord, acc)
      end do
    case (4_i32)
      do j = 1_i64, n2
        c2 = f2%top_nodes(j)
        call p3_sas_ef_111(cfg, f1, f2, f3, f1%nodes, f2%nodes, f3%nodes, &
            c1, c2, 0_i64, f3%top_nodes, 1_i64, n3, 3_i32, ordered, coord, acc)
      end do
    case (5_i32)
      do j = 1_i64, n2
        c2 = f2%top_nodes(j)
        call p3_sas_es_111(cfg, f1, f2, f3, f1%nodes, f2%nodes, f3%nodes, &
            c1, c2, 0_i64, f3%top_nodes, 1_i64, n3, 3_i32, ordered, coord, acc)
      end do
    case (6_i32)
      do j = 1_i64, n2
        c2 = f2%top_nodes(j)
        call p3_sas_as_111(cfg, f1, f2, f3, f1%nodes, f2%nodes, f3%nodes, &
            c1, c2, 0_i64, f3%top_nodes, 1_i64, n3, 3_i32, ordered, coord, acc)
      end do
    end select
  end subroutine run_cross3_node

  ! ------------------------------------------------------------------
  ! Top-level OpenMP 3-point drivers (dispatching LogMultipole vs triangle)
  ! ------------------------------------------------------------------

  subroutine fc_corr3_process_auto(cfg, f1, metric, coord, quick, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(inout) :: f1
    integer(i32), intent(in) :: metric, coord
    logical, intent(in) :: quick
    type(fc_corr3_accum_t), intent(inout) :: acc

    type(fc_metric_ctx_t) :: ctx
    type(fc_corr3_accum_t), allocatable :: thread_accs(:)
    integer(i64) :: n1, i, j, k, c1, c2, c3
    integer :: max_t, tid
    integer(i32) :: fast_id

    if (f1%nobj <= 0_i64) return
    if (cfg%bin_type == FC_LOGMULTIPOLE) then
      call fc_multipole_auto(cfg, f1, metric, coord, quick, acc)
      return
    end if

    call fc_field_build_cells(f1)
    n1 = f1%ntop
    if (n1 <= 0_i64) return
    ctx = fc_corr3_make_metric_ctx(cfg, coord, metric)
    fast_id = select_fast3_kernel(cfg, coord, metric, quick, ctx%has_rpar)

    max_t = 1
    !$ max_t = omp_get_max_threads()
    allocate(thread_accs(max_t))

    !$omp parallel default(none) &
    !$omp shared(cfg, f1, ctx, quick, coord, fast_id, thread_accs, acc, n1) &
    !$omp private(tid, i, j, k, c1, c2, c3)
    tid = 1
    !$ tid = omp_get_thread_num() + 1
    call fc_corr3_accum_alloc(thread_accs(tid), acc%ntot, acc%n_zeta, acc%has_weight_im)
    !$omp do schedule(dynamic)
    do i = 1_i64, n1
      if (fast_id > 0_i32) then
        call run_auto3_node(fast_id, cfg, f1, i, n1, coord, thread_accs(tid))
      else
        c1 = f1%top_nodes(i)
        call tri_process3(cfg, f1, c1, ctx, quick, thread_accs(tid))
        do j = i + 1_i64, n1
          c2 = f1%top_nodes(j)
          call tri_process12(cfg, f1, c1, f1, c2, 0_i32, ctx, quick, thread_accs(tid))
          call tri_process12(cfg, f1, c2, f1, c1, 0_i32, ctx, quick, thread_accs(tid))
          do k = j + 1_i64, n1
            c3 = f1%top_nodes(k)
            call tri_process111(cfg, f1, c1, f1, c2, f1, c3, 0_i32, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, thread_accs(tid))
          end do
        end do
      end if
    end do
    !$omp end do
    !$omp end parallel

    do tid = 1, max_t
      call fc_corr3_accum_add(acc, thread_accs(tid))
      call fc_corr3_accum_destroy(thread_accs(tid))
    end do
    deallocate(thread_accs)
  end subroutine fc_corr3_process_auto

  subroutine fc_corr3_process_cross12(cfg, f1, f2, ordered, metric, coord, quick, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(inout) :: f1, f2
    integer(i32), intent(in) :: ordered, metric, coord
    logical, intent(in) :: quick
    type(fc_corr3_accum_t), intent(inout) :: acc

    type(fc_metric_ctx_t) :: ctx
    type(fc_corr3_accum_t), allocatable :: thread_accs(:)
    integer(i64) :: n1, n2, i, j, k, c1, c2, c3
    integer :: max_t, tid
    integer(i32) :: fast_id

    if (f1%nobj <= 0_i64 .or. f2%nobj <= 0_i64) return
    if (cfg%bin_type == FC_LOGMULTIPOLE) then
      call fc_multipole_cross12(cfg, f1, f2, ordered, metric, coord, quick, acc)
      return
    end if

    call fc_field_build_cells(f1)
    call fc_field_build_cells(f2)
    n1 = f1%ntop; n2 = f2%ntop
    if (n1 <= 0_i64 .or. n2 <= 0_i64) return
    ctx = fc_corr3_make_metric_ctx(cfg, coord, metric)
    fast_id = select_fast3_kernel(cfg, coord, metric, quick, ctx%has_rpar)

    max_t = 1
    !$ max_t = omp_get_max_threads()
    allocate(thread_accs(max_t))

    !$omp parallel default(none) &
    !$omp shared(cfg, f1, f2, ordered, ctx, quick, coord, fast_id, thread_accs, acc, n1, n2) &
    !$omp private(tid, i, j, k, c1, c2, c3)
    tid = 1
    !$ tid = omp_get_thread_num() + 1
    call fc_corr3_accum_alloc(thread_accs(tid), acc%ntot, acc%n_zeta, acc%has_weight_im)
    !$omp do schedule(dynamic)
    do i = 1_i64, n1
      if (fast_id > 0_i32) then
        call run_cross12_node(fast_id, cfg, f1, f2, i, n2, ordered, coord, thread_accs(tid))
      else
        c1 = f1%top_nodes(i)
        do j = 1_i64, n2
          c2 = f2%top_nodes(j)
          call tri_process12(cfg, f1, c1, f2, c2, ordered, ctx, quick, thread_accs(tid))
          do k = j + 1_i64, n2
            c3 = f2%top_nodes(k)
            call tri_process111(cfg, f1, c1, f2, c2, f2, c3, ordered, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, thread_accs(tid))
          end do
        end do
      end if
    end do
    !$omp end do
    !$omp end parallel

    do tid = 1, max_t
      call fc_corr3_accum_add(acc, thread_accs(tid))
      call fc_corr3_accum_destroy(thread_accs(tid))
    end do
    deallocate(thread_accs)
  end subroutine fc_corr3_process_cross12

  subroutine fc_corr3_process_cross21(cfg, f1, f2, ordered, metric, coord, quick, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(inout) :: f1, f2
    integer(i32), intent(in) :: ordered, metric, coord
    logical, intent(in) :: quick
    type(fc_corr3_accum_t), intent(inout) :: acc

    type(fc_metric_ctx_t) :: ctx
    type(fc_corr3_accum_t), allocatable :: thread_accs(:)
    integer(i64) :: n1, n2, i, j, k, c1, c2, c3
    integer :: max_t, tid
    integer(i32) :: fast_id

    if (f1%nobj <= 0_i64 .or. f2%nobj <= 0_i64) return
    if (cfg%bin_type == FC_LOGMULTIPOLE) then
      call fc_multipole_cross21(cfg, f1, f2, ordered, metric, coord, quick, acc)
      return
    end if

    call fc_field_build_cells(f1)
    call fc_field_build_cells(f2)
    n1 = f1%ntop; n2 = f2%ntop
    if (n1 <= 0_i64 .or. n2 <= 0_i64) return
    ctx = fc_corr3_make_metric_ctx(cfg, coord, metric)
    fast_id = select_fast3_kernel(cfg, coord, metric, quick, ctx%has_rpar)

    max_t = 1
    !$ max_t = omp_get_max_threads()
    allocate(thread_accs(max_t))

    !$omp parallel default(none) &
    !$omp shared(cfg, f1, f2, ordered, ctx, quick, coord, fast_id, thread_accs, acc, n1, n2) &
    !$omp private(tid, i, j, k, c1, c2, c3)
    tid = 1
    !$ tid = omp_get_thread_num() + 1
    call fc_corr3_accum_alloc(thread_accs(tid), acc%ntot, acc%n_zeta, acc%has_weight_im)
    !$omp do schedule(dynamic)
    do k = 1_i64, n2
      if (fast_id > 0_i32) then
        call run_cross21_node(fast_id, cfg, f1, f2, k, n1, ordered, coord, thread_accs(tid))
      else
        c3 = f2%top_nodes(k)
        do i = 1_i64, n1
          c1 = f1%top_nodes(i)
          call tri_process21(cfg, f1, c1, f2, c3, ordered, ctx, quick, thread_accs(tid))
          do j = i + 1_i64, n1
            c2 = f1%top_nodes(j)
            call tri_process111(cfg, f1, c1, f1, c2, f2, c3, ordered, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, thread_accs(tid))
          end do
        end do
      end if
    end do
    !$omp end do
    !$omp end parallel

    do tid = 1, max_t
      call fc_corr3_accum_add(acc, thread_accs(tid))
      call fc_corr3_accum_destroy(thread_accs(tid))
    end do
    deallocate(thread_accs)
  end subroutine fc_corr3_process_cross21

  subroutine fc_corr3_process_cross(cfg, f1, f2, f3, ordered, metric, coord, quick, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(inout) :: f1, f2, f3
    integer(i32), intent(in) :: ordered, metric, coord
    logical, intent(in) :: quick
    type(fc_corr3_accum_t), intent(inout) :: acc

    type(fc_metric_ctx_t) :: ctx
    type(fc_corr3_accum_t), allocatable :: thread_accs(:)
    integer(i64) :: n1, n2, n3, i, j, k, c1, c2, c3
    integer :: max_t, tid
    integer(i32) :: fast_id

    if (f1%nobj <= 0_i64 .or. f2%nobj <= 0_i64 .or. f3%nobj <= 0_i64) return
    if (cfg%bin_type == FC_LOGMULTIPOLE) then
      call fc_multipole_cross(cfg, f1, f2, f3, ordered, metric, coord, quick, acc)
      return
    end if

    call fc_field_build_cells(f1)
    call fc_field_build_cells(f2)
    call fc_field_build_cells(f3)
    n1 = f1%ntop; n2 = f2%ntop; n3 = f3%ntop
    if (n1 <= 0_i64 .or. n2 <= 0_i64 .or. n3 <= 0_i64) return
    ctx = fc_corr3_make_metric_ctx(cfg, coord, metric)
    fast_id = select_fast3_kernel(cfg, coord, metric, quick, ctx%has_rpar)

    max_t = 1
    !$ max_t = omp_get_max_threads()
    allocate(thread_accs(max_t))

    !$omp parallel default(none) &
    !$omp shared(cfg, f1, f2, f3, ordered, ctx, quick, coord, fast_id, thread_accs, acc, n1, n2, n3) &
    !$omp private(tid, i, j, k, c1, c2, c3)
    tid = 1
    !$ tid = omp_get_thread_num() + 1
    call fc_corr3_accum_alloc(thread_accs(tid), acc%ntot, acc%n_zeta, acc%has_weight_im)
    !$omp do schedule(dynamic)
    do i = 1_i64, n1
      if (fast_id > 0_i32) then
        call run_cross3_node(fast_id, cfg, f1, f2, f3, i, n2, n3, ordered, coord, thread_accs(tid))
      else
        c1 = f1%top_nodes(i)
        do j = 1_i64, n2
          c2 = f2%top_nodes(j)
          do k = 1_i64, n3
            c3 = f3%top_nodes(k)
            call tri_process111(cfg, f1, c1, f2, c2, f3, c3, ordered, ctx, 0.0_dp, 0.0_dp, 0.0_dp, quick, thread_accs(tid))
          end do
        end do
      end if
    end do
    !$omp end do
    !$omp end parallel

    do tid = 1, max_t
      call fc_corr3_accum_add(acc, thread_accs(tid))
      call fc_corr3_accum_destroy(thread_accs(tid))
    end do
    deallocate(thread_accs)
  end subroutine fc_corr3_process_cross

end module fc_corr3
