! Specialized on-device 3-pt LogRUV / LogSAS subtree-DFS kernel template.
! Macros required:
!   FCD3_KERNEL_NAME : kernel subroutine name
!   FCD3_BIN_TYPE    : 3 (FC_LOGRUV) or 4 (FC_LOGSAS)
!   FCD3_MC          : 0 (Euc+Flat), 1 (Euc+Sphere/ThreeD), 2 (Arc+Sphere)
!   FCD3_TIER        : 1 (shared sh_acc) or 2 (global d_block_acc)

  attributes(global) subroutine FCD3_KERNEL_NAME( &
      metric, coord, fd1, fd2, fd3, cd1, cd2, cd3, direct_algo, fix_quirks_i32, &
      nbins, nubins, nvbins, ntot, n_cols, &
      xp, yp, zp, logminsep, minsep, maxsep, binsize, &
      minu, maxu, ubinsize, minv, maxv, vbinsize, &
      b_r, a_r, bu_v, bv_v, bsq_r, asq_r, busq_v, bvsq_v, &
      minsepsq, maxsepsq, minusq, maxusq, minvsq, maxvsq, &
      nseeds, d_su1, d_su2, d_su3, d_stag, &
      spill_cap, d_sp_u1, d_sp_u2, d_sp_u3, d_sp_tag, d_sp_cnt, &
      d_nodes1, d_nodes2, d_nodes3, d_err, n_pblocks, d_block_acc)
    integer(i32), value :: metric, coord, fd1, fd2, fd3, cd1, cd2, cd3
    integer(i32), value :: direct_algo, fix_quirks_i32
    integer(i32), value :: nbins, nubins, nvbins, ntot, n_cols, nseeds, spill_cap, n_pblocks
    real(dp), value :: xp, yp, zp, logminsep, minsep, maxsep, binsize
    real(dp), value :: minu, maxu, ubinsize, minv, maxv, vbinsize
    real(dp), value :: b_r, a_r, bu_v, bv_v, bsq_r, asq_r, busq_v, bvsq_v
    real(dp), value :: minsepsq, maxsepsq, minusq, maxusq, minvsq, maxvsq
    integer(i32), intent(in) :: d_su1(*), d_su2(*), d_su3(*), d_stag(*)
    integer(i32), intent(inout) :: d_sp_u1(*), d_sp_u2(*), d_sp_u3(*), d_sp_tag(*), d_sp_cnt(1)
    type(fc_node_t), intent(in) :: d_nodes1(*), d_nodes2(*), d_nodes3(*)
    integer(i32), intent(inout) :: d_err(1)
    real(dp), intent(inout) :: d_block_acc(*)

#if (FCD3_TIER == 1)
    real(dp), shared :: sh_acc(*)
#endif

    integer(i32), parameter :: STK_CAP = 64_i32
    integer(i32) :: stk_u1(STK_CAP), stk_u2(STK_CAP), stk_u3(STK_CAP), stk_tag(STK_CAP)

    integer(i32) :: tid, bid, acc_len, s_idx, sp, u1, u2, u3, tag, ocode, fid1, fid2, fid3
    integer(i32) :: fdt1, fdt2, fdt3, l1, r1, l2, r2, l3, r3, idx0, idx, c, old_err
    integer(i32) :: tag_p1, tag_p2, tag_o1, n_push, sp_pos, q
    integer(i32) :: eu1(8), eu2(8), eu3(8), etag(8)
    integer(i64) :: boff
    real(dp) :: d1sq, d2sq, d3sq, dx, dy, dz, ch_l
    real(dp) :: x1, y1, z1, s1, w1, wk1, g1r, g1i, cn1
    real(dp) :: x2, y2, z2, s2, w2, wk2, g2r, g2i, cn2
    real(dp) :: x3, y3, z3, s3, w3, wk3, g3r, g3i, cn3
    real(dp) :: d1, d2, d3, uv, vv, logd1, logd2, logd3
    real(dp) :: s13, s12, s23, ss, temp, minusq_d1sq, sums, t, s1ps2, s1ps3, bphi_eff, ad1
    real(dp) :: cosphi, sindphi2, sindphi3, cosdphi2sq, cosdphi3sq, cosdphi2, cosdphi3
    real(dp) :: cosdphi, sindphi, sinphi, cosphimax, cosphimin, s23sq, thresh_q
    real(dp) :: c1sq, c2sq, c3sq, r21x, r21y, r21z, r31x, r31y, r31z, cx, cy, cz
    real(dp) :: phi, r23x, r23y, r23z, r13x, r13y, r13z, r12x, r12y, r12z
    real(dp) :: www, nnn, k1, k2, k3, p_r, p_i, cp_r, cp_i
    real(dp) :: g1g2r, g1g2i, g1cg2r, g1cg2i, gam0r, gam0i, gam1r, gam1i, gam2r, gam2i, gam3r, gam3i
    real(dp) :: vals(19), oldv
    integer(i32) :: kr, ku, kv, kr2, kr3, kphi
    logical :: stop_flag, ok, split1, split2, split3, d2split, d3split, do_split, in_range, ccw

    tid = threadIdx%x
    bid = blockIdx%x
    acc_len = n_cols * ntot
#if (FCD3_TIER == 1)
    do idx = tid, acc_len, blockDim%x
      sh_acc(idx) = 0.0_dp
    end do
    call syncthreads()
#else
    boff = int(mod(bid - 1_i32, n_pblocks), i64) * int(acc_len, i64)
#endif

    do s_idx = (bid - 1_i32) * blockDim%x + tid, nseeds, gridDim%x * blockDim%x
      sp = 1_i32
      stk_u1(1) = d_su1(s_idx)
      stk_u2(1) = d_su2(s_idx)
      stk_u3(1) = d_su3(s_idx)
      stk_tag(1) = d_stag(s_idx)

      do while (sp > 0_i32)
        u1 = stk_u1(sp); u2 = stk_u2(sp); u3 = stk_u3(sp)
        tag = stk_tag(sp)
        sp = sp - 1_i32

        ocode = mod(tag, 16_i32)
        fid1 = mod(tag / 16_i32, 4_i32)
        fid2 = mod(tag / 64_i32, 4_i32)
        fid3 = mod(tag / 256_i32, 4_i32)

        call dev_read_node_tri(fid1, u1, coord, fd1, fd2, fd3, &
            d_nodes1, d_nodes2, d_nodes3, x1, y1, z1, s1, w1, wk1, g1r, g1i, cn1, l1, r1, fdt1)
        if (w1 == 0.0_dp) cycle
        call dev_read_node_tri(fid2, u2, coord, fd1, fd2, fd3, &
            d_nodes1, d_nodes2, d_nodes3, x2, y2, z2, s2, w2, wk2, g2r, g2i, cn2, l2, r2, fdt2)
        if (w2 == 0.0_dp) cycle
        call dev_read_node_tri(fid3, u3, coord, fd1, fd2, fd3, &
            d_nodes1, d_nodes2, d_nodes3, x3, y3, z3, s3, w3, wk3, g3r, g3i, cn3, l3, r3, fdt3)
        if (w3 == 0.0_dp) cycle

#if (FCD3_MC == 0)
        dx = x3 - x2; dy = y3 - y2; d1sq = dx*dx + dy*dy
        dx = x3 - x1; dy = y3 - y1; d2sq = dx*dx + dy*dy
        dx = x2 - x1; dy = y2 - y1; d3sq = dx*dx + dy*dy
#elif (FCD3_MC == 1)
        dx = x3 - x2; dy = y3 - y2; dz = z3 - z2; d1sq = dx*dx + dy*dy + dz*dz
        dx = x3 - x1; dy = y3 - y1; dz = z3 - z1; d2sq = dx*dx + dy*dy + dz*dz
        dx = x2 - x1; dy = y2 - y1; dz = z2 - z1; d3sq = dx*dx + dy*dy + dz*dz
#else
        dx = x3 - x2; dy = y3 - y2; dz = z3 - z2; c1sq = dx*dx + dy*dy + dz*dz
        ch_l = 2.0_dp * asin(min(1.0_dp, 0.5_dp * sqrt(c1sq))); d1sq = ch_l * ch_l
        dx = x3 - x1; dy = y3 - y1; dz = z3 - z1; c2sq = dx*dx + dy*dy + dz*dz
        ch_l = 2.0_dp * asin(min(1.0_dp, 0.5_dp * sqrt(c2sq))); d2sq = ch_l * ch_l
        dx = x2 - x1; dy = y2 - y1; dz = z2 - z1; c3sq = dx*dx + dy*dy + dz*dz
        ch_l = 2.0_dp * asin(min(1.0_dp, 0.5_dp * sqrt(c3sq))); d3sq = ch_l * ch_l
#endif

        if (ocode == 0_i32) then
#if (FCD3_BIN_TYPE == 3)
          if (d1sq > d2sq) then
            if (d2sq > d3sq) then
              ! already sorted
            else if (d1sq > d3sq) then
              call dev_swap_vtx_tri(u2, u3, fid2, fid3, fdt2, fdt3, d2sq, d3sq, &
                  x2, y2, z2, s2, w2, wk2, g2r, g2i, cn2, l2, r2, &
                  x3, y3, z3, s3, w3, wk3, g3r, g3i, cn3, l3, r3)
            else
              call dev_rot_right3_tri(u1, u2, u3, fid1, fid2, fid3, fdt1, fdt2, fdt3, d1sq, d2sq, d3sq, &
                  x1, y1, z1, s1, w1, wk1, g1r, g1i, cn1, l1, r1, &
                  x2, y2, z2, s2, w2, wk2, g2r, g2i, cn2, l2, r2, &
                  x3, y3, z3, s3, w3, wk3, g3r, g3i, cn3, l3, r3)
            end if
          else
            if (d1sq > d3sq) then
              call dev_swap_vtx_tri(u1, u2, fid1, fid2, fdt1, fdt2, d1sq, d2sq, &
                  x1, y1, z1, s1, w1, wk1, g1r, g1i, cn1, l1, r1, &
                  x2, y2, z2, s2, w2, wk2, g2r, g2i, cn2, l2, r2)
            else if (d2sq > d3sq) then
              call dev_rot_left3_tri(u1, u2, u3, fid1, fid2, fid3, fdt1, fdt2, fdt3, d1sq, d2sq, d3sq, &
                  x1, y1, z1, s1, w1, wk1, g1r, g1i, cn1, l1, r1, &
                  x2, y2, z2, s2, w2, wk2, g2r, g2i, cn2, l2, r2, &
                  x3, y3, z3, s3, w3, wk3, g3r, g3i, cn3, l3, r3)
            else
              call dev_swap_vtx_tri(u1, u3, fid1, fid3, fdt1, fdt3, d1sq, d3sq, &
                  x1, y1, z1, s1, w1, wk1, g1r, g1i, cn1, l1, r1, &
                  x3, y3, z3, s3, w3, wk3, g3r, g3i, cn3, l3, r3)
            end if
          end if
#else
          ccw = fc_metric_ccw_raw(metric, coord, xp, yp, zp, &
              x1, y1, z1, x3, y3, z3, x2, y2, z2)
          if (.not. ccw) then
            tag_p1 = 5_i32 + 16_i32 * (fid2 + 4_i32 * fid1 + 16_i32 * fid3)
            tag_p2 = 5_i32 + 16_i32 * (fid3 + 4_i32 * fid2 + 16_i32 * fid1)
            eu1(1) = u2; eu2(1) = u1; eu3(1) = u3; etag(1) = tag_p1
            eu1(2) = u3; eu2(2) = u2; eu3(2) = u1; etag(2) = tag_p2
            call dev_push_or_spill(2_i32, eu1, eu2, eu3, etag, &
                STK_CAP, sp, stk_u1, stk_u2, stk_u3, stk_tag, &
                spill_cap, d_sp_u1, d_sp_u2, d_sp_u3, d_sp_tag, d_sp_cnt, d_err)
            ocode = 1_i32
            call dev_swap_vtx_tri(u2, u3, fid2, fid3, fdt2, fdt3, d2sq, d3sq, &
                x2, y2, z2, s2, w2, wk2, g2r, g2i, cn2, l2, r2, &
                x3, y3, z3, s3, w3, wk3, g3r, g3i, cn3, l3, r3)
          else
            tag_p1 = 5_i32 + 16_i32 * (fid3 + 4_i32 * fid1 + 16_i32 * fid2)
            tag_p2 = 5_i32 + 16_i32 * (fid2 + 4_i32 * fid3 + 16_i32 * fid1)
            eu1(1) = u3; eu2(1) = u1; eu3(1) = u2; etag(1) = tag_p1
            eu1(2) = u2; eu2(2) = u3; eu3(2) = u1; etag(2) = tag_p2
            call dev_push_or_spill(2_i32, eu1, eu2, eu3, etag, &
                STK_CAP, sp, stk_u1, stk_u2, stk_u3, stk_tag, &
                spill_cap, d_sp_u1, d_sp_u2, d_sp_u3, d_sp_tag, d_sp_cnt, d_err)
            ocode = 1_i32
          end if
#endif
        else if (ocode == 1_i32) then
#if (FCD3_BIN_TYPE == 3)
          if (d2sq <= d3sq) then
            call dev_swap_vtx_tri(u2, u3, fid2, fid3, fdt2, fdt3, d2sq, d3sq, &
                x2, y2, z2, s2, w2, wk2, g2r, g2i, cn2, l2, r2, &
                x3, y3, z3, s3, w3, wk3, g3r, g3i, cn3, l3, r3)
          end if
#else
          ccw = fc_metric_ccw_raw(metric, coord, xp, yp, zp, &
              x1, y1, z1, x3, y3, z3, x2, y2, z2)
          if (.not. ccw) then
            call dev_swap_vtx_tri(u2, u3, fid2, fid3, fdt2, fdt3, d2sq, d3sq, &
                x2, y2, z2, s2, w2, wk2, g2r, g2i, cn2, l2, r2, &
                x3, y3, z3, s3, w3, wk3, g3r, g3i, cn3, l3, r3)
          end if
#endif
        else if (ocode == 2_i32) then
#if (FCD3_BIN_TYPE == 3)
          if (d1sq <= d3sq) then
            call dev_swap_vtx_tri(u1, u3, fid1, fid3, fdt1, fdt3, d1sq, d3sq, &
                x1, y1, z1, s1, w1, wk1, g1r, g1i, cn1, l1, r1, &
                x3, y3, z3, s3, w3, wk3, g3r, g3i, cn3, l3, r3)
          end if
#else
          ocode = 4_i32
          tag_p1 = 4_i32 + 16_i32 * (fid3 + 4_i32 * fid2 + 16_i32 * fid1)
          eu1(1) = u3; eu2(1) = u2; eu3(1) = u1; etag(1) = tag_p1
          call dev_push_or_spill(1_i32, eu1, eu2, eu3, etag, &
              STK_CAP, sp, stk_u1, stk_u2, stk_u3, stk_tag, &
              spill_cap, d_sp_u1, d_sp_u2, d_sp_u3, d_sp_tag, d_sp_cnt, d_err)
#endif
        else if (ocode == 3_i32) then
#if (FCD3_BIN_TYPE == 3)
          if (d1sq <= d2sq) then
            call dev_swap_vtx_tri(u1, u2, fid1, fid2, fdt1, fdt2, d1sq, d2sq, &
                x1, y1, z1, s1, w1, wk1, g1r, g1i, cn1, l1, r1, &
                x2, y2, z2, s2, w2, wk2, g2r, g2i, cn2, l2, r2)
          end if
#else
          ocode = 4_i32
          tag_p1 = 4_i32 + 16_i32 * (fid2 + 4_i32 * fid1 + 16_i32 * fid3)
          eu1(1) = u2; eu2(1) = u1; eu3(1) = u3; etag(1) = tag_p1
          call dev_push_or_spill(1_i32, eu1, eu2, eu3, etag, &
              STK_CAP, sp, stk_u1, stk_u2, stk_u3, stk_tag, &
              spill_cap, d_sp_u1, d_sp_u2, d_sp_u3, d_sp_tag, d_sp_cnt, d_err)
#endif
        else if (ocode == 5_i32) then
          ocode = 1_i32
        end if

        ! Inlined fc_bin3_stop111
        stop_flag = .false.
        s13 = s1 + s3; s12 = s1 + s2; s23 = s2 + s3
        d1 = -1.0_dp; d2 = -1.0_dp; d3 = -1.0_dp; uv = -1.0_dp; vv = -1.0_dp

#if (FCD3_BIN_TYPE == 3)
        if (d2sq < minsepsq .and. s13 < minsep .and. s12 < minsep) then
          if ((s13 == 0.0_dp .or. d2sq < (minsep - s13) * (minsep - s13)) .and. &
              (s12 == 0.0_dp .or. d3sq < (minsep - s12) * (minsep - s12))) stop_flag = .true.
        end if
        if (.not. stop_flag .and. d2sq >= maxsepsq) then
          if ((s13 == 0.0_dp .or. d2sq >= (maxsep + s13) * (maxsep + s13)) .and. &
              (s23 == 0.0_dp .or. d1sq >= (maxsep + s23) * (maxsep + s23))) stop_flag = .true.
        end if
        if (.not. stop_flag) then
          d2 = sqrt(d2sq)
          if (ocode /= 0_i32) then
            t = d2 + 2.0_dp * s1 + s2 + s3
            if (ocode == 4_i32 .and. d3sq > t * t) stop_flag = .true.
            if (.not. stop_flag) then
              ss = s1 + s2 + 2.0_dp * s3
              if (ss < d2 .and. d1sq < (d2 - ss) * (d2 - ss)) stop_flag = .true.
            end if
            if (.not. stop_flag) then
              d1 = sqrt(d1sq)
              t = d1 + s1 + 2.0_dp * s2 + s3
              if (d3sq > t * t) stop_flag = .true.
            end if
          end if
        end if
        if (.not. stop_flag .and. minu > 0.0_dp .and. d3sq < minusq * d2sq .and. d2 > s13) then
          temp = minu * (d2 - s13)
          if (temp > s12 .and. d3sq < (temp - s12) * (temp - s12)) then
            minusq_d1sq = minusq * d1sq
            t = s12 + minu * s23
            if (d3sq < minusq_d1sq .and. d1sq > 2.0_dp * s23 * s23 .and. &
                minusq_d1sq > 2.0_dp * d3sq + 2.0_dp * t * t) stop_flag = .true.
          end if
        end if
        if (.not. stop_flag .and. maxu < 1.0_dp .and. d3sq >= maxusq * d2sq) then
          t = maxu * (d2 + s13) + s12
          if (d3sq >= t * t) then
            if (d2sq > s13 * s13 .and. d1sq > s23 * s23 .and. &
                (s2 > s3 .or. d3sq <= (d2 - s3 + s2) * (d2 - s3 + s2)) .and. &
                (s1 > s3 .or. d1sq >= 2.0_dp * d3sq + 2.0_dp * (s3 - s1) * (s3 - s1))) stop_flag = .true.
          end if
        end if
        if (.not. stop_flag) then
          sums = s1 + s2 + s3
          if (maxv < 1.0_dp) then
            t = (1.0_dp + maxv) * d2 + sums + maxv * s12
            if (d1sq > t * t) stop_flag = .true.
          end if
          if (.not. stop_flag .and. minv > 0.0_dp .and. d3sq > s12 * s12) then
            t = (d1sq - d2sq) / (2.0_dp * d2) + sums + minv * s12
            if (minvsq * d3sq > t * t) stop_flag = .true.
          end if
          if ((s2 == 0.0_dp .and. s3 == 0.0_dp .and. d1sq == 0.0_dp) .or. &
              (s1 == 0.0_dp .and. s3 == 0.0_dp .and. d2sq == 0.0_dp) .or. &
              (s1 == 0.0_dp .and. s2 == 0.0_dp .and. d3sq == 0.0_dp)) stop_flag = .true.
        end if
        if (stop_flag) cycle

        ! Inlined fc_bin3_single_bin (FC_LOGRUV)
        s1ps2 = 0.0_dp; s1ps3 = 0.0_dp; d2split = .false.; split3 = .false.
        if (s3 > 0.0_dp) then
          if (s3 > d2 * b_r) then
            split3 = .true.
          else
            s1ps3 = s1 + s3
            if (s1ps3 > 0.0_dp .and. s1ps3 > d2 * b_r) then
              d2split = .true.
              if (s3 >= s1) split3 = .true.
            end if
            if (.not. split3 .and. bu_v < b_r .and. (s3*s3)*d3sq > (bu_v*d2sq)*(bu_v*d2sq)) split3 = .true.
            if (.not. split3 .and. s3*s3 > asq_r*d2sq) split3 = .true.
            if (.not. split3 .and. bv_v < b_r .and. s3 > d2*bv_v) split3 = .true.
          end if
        end if
        if (split3) then
          temp = 0.7_dp * (s3 * s3) * d3sq
          split1 = (s1 * s1) * d2sq > temp
          split2 = (s2 * s2) * d2sq > temp
          ok = .false.
        else if (s1 > 0.0_dp .or. s2 > 0.0_dp) then
          split1 = (s1 > 0.0_dp) .and. (d2split .or. (s1 > b_r * d2) .or. (s1 * s1 > asq_r * d3sq))
          split2 = (s2 > 0.0_dp) .and. ( &
            (s2 * s2 > asq_r * d3sq) .or. &
            (s2 > s3 .and. d3sq > (d2 - s2 + s3) * (d2 - s2 + s3)) .or. &
            (s2 > s1 .and. d1sq < (d2 + s2 - s1) * (d2 + s2 - s1)))
          do_split = split1 .or. split2
          if (.not. do_split) then
            d3 = sqrt(d3sq); uv = d3 / d2
            s1ps2 = s1 + s2; t = s1ps2 + s1ps3 * uv
            if (t * t > d2sq * busq_v) do_split = .true.
          end if
          if (.not. do_split) then
            d1 = sqrt(d1sq); vv = (d1 - d2) / d3
            t = s1ps2 * (1.0_dp + vv)
            if (t * t > d3sq * bvsq_v) do_split = .true.
          end if
          if (do_split) then
            split1 = split1 .or. (s1 >= s2)
            split2 = split2 .or. (s2 >= s1)
            ok = .false.
          else
            ok = .true.
          end if
        else
          d1 = sqrt(d1sq); d3 = sqrt(d3sq)
          uv = d3 / d2; vv = (d1 - d2) / d3
          ok = .true.
        end if

#else
        ! FC_LOGSAS stop111
        if (d2sq < minsepsq .and. s13 < minsep .and. (s13 == 0.0_dp .or. d2sq < (minsep - s13)**2)) stop_flag = .true.
        if (.not. stop_flag .and. d3sq < minsepsq .and. s12 < minsep .and. &
            (s12 == 0.0_dp .or. d3sq < (minsep - s12)**2)) stop_flag = .true.
        if (.not. stop_flag .and. d2sq >= maxsepsq .and. &
            (s13 == 0.0_dp .or. d2sq >= (maxsep + s13)**2)) stop_flag = .true.
        if (.not. stop_flag .and. d3sq >= maxsepsq .and. &
            (s12 == 0.0_dp .or. d3sq >= (maxsep + s12)**2)) stop_flag = .true.
        if (.not. stop_flag) then
          if ((s2 == 0.0_dp .and. s3 == 0.0_dp .and. d1sq == 0.0_dp) .or. &
              (s1 == 0.0_dp .and. s3 == 0.0_dp .and. d2sq == 0.0_dp) .or. &
              (s1 == 0.0_dp .and. s2 == 0.0_dp .and. d3sq == 0.0_dp)) stop_flag = .true.
        end if
        if (stop_flag) cycle

        d3 = sqrt(d3sq)
        if (s12 < d3) then
          d2 = sqrt(d2sq)
          if (s13 < d2) then
#if (FCD3_MC == 2)
            cosphi = (c2sq + c3sq - 0.5_dp * c2sq * c3sq - c1sq) / &
                     (2.0_dp * sqrt(c2sq * c3sq * (1.0_dp - 0.25_dp * c2sq) * (1.0_dp - 0.25_dp * c3sq)))
#else
            cosphi = (d2sq + d3sq - d1sq) / (2.0_dp * d2 * d3)
#endif
            vv = cosphi

            if (ocode > 1_i32) then
              ccw = fc_metric_ccw_raw(metric, coord, xp, yp, zp, &
                  x1, y1, z1, x3, y3, z3, x2, y2, z2)
              if (.not. ccw) then
                sindphi2 = 0.0_dp; sindphi3 = 0.0_dp; cosdphi2sq = 0.0_dp; cosdphi3sq = 0.0_dp
                if (s12 > 0.0_dp) then
                  sindphi2 = s12 / d3; cosdphi2sq = 1.0_dp - sindphi2 * sindphi2
                  if (cosdphi2sq < cosphi * cosphi) goto 101
                end if
                if (s13 > 0.0_dp) then
                  sindphi3 = s13 / d2; cosdphi3sq = 1.0_dp - sindphi3 * sindphi3
                  if (cosdphi3sq < cosphi * cosphi) goto 101
                end if
                if (sindphi2 > 0.0_dp .and. sindphi3 > 0.0_dp) then
                  cosdphi2 = sqrt(cosdphi2sq); cosdphi3 = sqrt(cosdphi3sq)
                  cosdphi = cosdphi2 * cosdphi3 - sindphi3 * sindphi2
                  if (cosdphi < abs(cosphi)) goto 101
                end if
                cycle
              end if
            end if

            s23sq = s23 * s23
            if (minu > 0.0_dp .and. cosphi > maxv) then
              if (s23sq >= d1sq .and. (d2sq + d3sq - s23sq) > (2.0_dp * d2 * d3) * maxv) goto 101
              cosphimax = cosphi
              if (s12 > 0.0_dp) then
                sindphi2 = s12 / d3; cosdphi2sq = 1.0_dp - sindphi2 * sindphi2
                if (cosdphi2sq < maxvsq) goto 101
                cosdphi2 = sqrt(cosdphi2sq)
                if (s13 > 0.0_dp) then
                  sindphi3 = s13 / d2; cosdphi3sq = 1.0_dp - sindphi3 * sindphi3
                  if (cosdphi3sq < maxvsq) goto 101
                  cosdphi3 = sqrt(cosdphi3sq)
                  cosdphi = cosdphi2 * cosdphi3 - sindphi3 * sindphi2
                  if (cosdphi < maxv) goto 101
                  sindphi = sindphi2 * cosdphi3 + sindphi3 * cosdphi2
                  sinphi = sqrt(1.0_dp - cosphi * cosphi)
                  cosphimax = cosphi * cosdphi - sinphi * sindphi
                else
                  sinphi = sqrt(1.0_dp - cosphi * cosphi)
                  cosphimax = cosphi * cosdphi2 - sinphi * sindphi2
                end if
              else if (s13 > 0.0_dp) then
                sindphi3 = s13 / d2; cosdphi3sq = 1.0_dp - sindphi3 * sindphi3
                if (cosdphi3sq < maxvsq) goto 101
                cosdphi3 = sqrt(cosdphi3sq)
                sinphi = sqrt(1.0_dp - cosphi * cosphi)
                cosphimax = cosphi * cosdphi3 - sinphi * sindphi3
              end if
              if (cosphimax > maxv) cycle
            end if

            if (s23sq < d1sq .and. maxu < FC_PI .and. cosphi < minv) then
              cosphimin = cosphi
              if (s12 > 0.0_dp) then
                sindphi2 = s12 / d3; cosdphi2sq = 1.0_dp - sindphi2 * sindphi2
                if (cosdphi2sq < -minvsq) goto 101
                cosdphi2 = sqrt(cosdphi2sq)
                if (s13 > 0.0_dp) then
                  sindphi3 = s13 / d2; cosdphi3sq = 1.0_dp - sindphi3 * sindphi3
                  if (cosdphi3sq < -minvsq) goto 101
                  cosdphi3 = sqrt(cosdphi3sq)
                  cosdphi = cosdphi2 * cosdphi3 - sindphi3 * sindphi2
                  if (cosdphi < -minv) goto 101
                  sindphi = sindphi2 * cosdphi3 + sindphi3 * cosdphi2
                  sinphi = sqrt(1.0_dp - cosphi * cosphi)
                  cosphimin = cosphi * cosdphi + sinphi * sindphi
                else
                  sinphi = sqrt(1.0_dp - cosphi * cosphi)
                  cosphimin = cosphi * cosdphi2 + sinphi * sindphi2
                end if
              else if (s13 > 0.0_dp) then
                sindphi3 = s13 / d2; cosdphi3sq = 1.0_dp - sindphi3 * sindphi3
                if (fix_quirks_i32 /= 0_i32) then; thresh_q = -minvsq; else; thresh_q = maxvsq; end if
                if (cosdphi3sq < thresh_q) goto 101
                cosdphi3 = sqrt(cosdphi3sq)
                sinphi = sqrt(1.0_dp - cosphi * cosphi)
                cosphimin = cosphi * cosdphi3 + sinphi * sindphi3
              end if
              if (cosphimin < minv) cycle
            end if
          end if
        end if
101     continue

        ! Inlined fc_bin3_single_bin (FC_LOGSAS)
        s1ps2 = s2; s1ps3 = s3; d2split = .false.; d3split = .false.
        bphi_eff = min(bu_v, a_r)
        split1 = .false.
        if (s1 > 0.0_dp) then
          if (s1 > d2 * b_r .or. s1 > d3 * b_r) then
            split1 = .true.
          else
            s1ps2 = s1 + s2
            if (s1ps2 > d3 * b_r) then
              d2split = .true.
              if (s1 >= s2) split1 = .true.
            end if
            if (.not. split1) then
              s1ps3 = s1 + s3
              if (s1ps3 > d2 * b_r) then
                d3split = .true.
                if (s1 >= s3) split1 = .true.
              end if
            end if
            if (.not. split1) then
              if (vv > -1.0_dp .and. vv < 1.0_dp) then
                if ((1.0_dp + vv) * (d2 + d3) / (sqrt(1.0_dp - vv * vv) * d2 * d3) * s1 > bphi_eff) split1 = .true.
              else if (vv == 1.0_dp) then
                if (d2 > 0.0_dp .and. d3 > 0.0_dp) split1 = .true.
              end if
            end if
          end if
        end if
        if (split1) then
          split2 = s2 > 0.7_dp * s1; split3 = s3 > 0.7_dp * s1; ok = .false.
        else if (s2 > 0.0_dp .or. s3 > 0.0_dp) then
          d1 = sqrt(d1sq); ad1 = a_r * d1
          split2 = (s2 > 0.0_dp) .and. (d2split .or. (s1 == 0.0_dp .and. s2 > d3 * b_r) .or. &
                   (s2 > ad1) .or. (s2 + s3 > ad1 .and. s2 >= s3) .or. (s1ps2 > bphi_eff * d3))
          split3 = (s3 > 0.0_dp) .and. (d3split .or. (s1 == 0.0_dp .and. s3 > d2 * b_r) .or. &
                   (s3 > ad1) .or. (s2 + s3 > ad1 .and. s3 >= s2) .or. (s1ps3 > bphi_eff * d2))
          if (split2 .or. split3) then
            split2 = split2 .or. (s2 >= s3); split3 = split3 .or. (s3 >= s2); ok = .false.
          else
            ok = .true.
          end if
        else
          d1 = sqrt(d1sq); ok = .true.
        end if
#endif

        if (ok) then
          if (fdt1 /= cd1 .or. fdt2 /= cd2 .or. fdt3 /= cd3) cycle

          in_range = .false.; idx0 = -1_i32
#if (FCD3_BIN_TYPE == 3)
          if ((ocode == 0_i32 .or. (d1 >= d2 .and. d2 >= d3)) .and. &
              d2 >= minsep .and. d2 < maxsep .and. &
              uv >= minu .and. uv < maxu .and. vv >= minv .and. vv < maxv) then
            logd2 = log(d2)
            kr = int(floor((logd2 - logminsep) / binsize), i32); if (kr == nbins) kr = kr - 1_i32
            ku = int(floor((uv - minu) / ubinsize), i32); if (ku >= nubins) ku = ku - 1_i32
            kv = int(floor((vv - minv) / vbinsize), i32); if (kv >= nvbins) kv = kv - 1_i32
            ccw = fc_metric_ccw_raw(metric, coord, xp, yp, zp, &
                x1, y1, z1, x2, y2, z2, x3, y3, z3)
            if (.not. ccw) then
              vv = -vv; kv = nvbins - kv - 1_i32
            else
              kv = kv + nvbins
            end if
            idx0 = (kr * nubins + ku) * nvbins * 2_i32 + kv
            if (idx0 >= 0_i32 .and. idx0 < ntot) then
              logd1 = log(d1); logd3 = log(d3); in_range = .true.
            end if
          end if
#else
          if (vv <= -1.0_dp) then; phi = FC_PI
          else if (vv >= 1.0_dp) then; phi = 0.0_dp
          else; phi = acos(vv); end if
          uv = phi
          if (d2 >= minsep .and. d2 < maxsep .and. d3 >= minsep .and. d3 < maxsep .and. &
              phi >= minu .and. phi < maxu) then
            ccw = .true.
            if (ocode > 1_i32) then
              ccw = fc_metric_ccw_raw(metric, coord, xp, yp, zp, &
                  x1, y1, z1, x3, y3, z3, x2, y2, z2)
            end if
            if (ccw) then
              logd2 = log(d2); logd3 = log(d3)
              kr2 = int(floor((logd2 - logminsep) / binsize), i32); if (kr2 == nbins) kr2 = kr2 - 1_i32
              kr3 = int(floor((logd3 - logminsep) / binsize), i32); if (kr3 == nbins) kr3 = kr3 - 1_i32
              kphi = int(floor((phi - minu) / ubinsize), i32); if (kphi >= nubins) kphi = kphi - 1_i32
              idx0 = (kr2 * nbins + kr3) * nubins + kphi
              if (idx0 >= 0_i32 .and. idx0 < ntot) then
                logd1 = log(d1); in_range = .true.
              end if
            end if
          end if
#endif
          if (.not. in_range) cycle

          do c = 1_i32, n_cols
            vals(c) = 0.0_dp
          end do
#if (FCD3_MC == 0)
          r23x = x3 - x2; r23y = y3 - y2; r23z = 0.0_dp
          r13x = x3 - x1; r13y = y3 - y1; r13z = 0.0_dp
          r12x = x2 - x1; r12y = y2 - y1; r12z = 0.0_dp
#else
          r23x = x3 - x2; r23y = y3 - y2; r23z = z3 - z2
          r13x = x3 - x1; r13y = y3 - y1; r13z = z3 - z1
          r12x = x2 - x1; r12y = y2 - y1; r12z = z2 - z1
#endif
          www = w1 * w2 * w3
          nnn = cn1 * cn2 * cn3
          vals(1) = www; vals(2) = www * d1; vals(3) = www * logd1
          vals(4) = www * d2; vals(5) = www * logd2
          vals(6) = www * d3; vals(7) = www * logd3
          vals(8) = www * uv; vals(9) = www * vv; vals(10) = nnn

          select case (direct_algo)
          case (1_i32)
            vals(12) = wk1 * wk2 * wk3
          case (2_i32)
            k1 = wk1
            call fc_project3_centroid_2(coord, fdt2, fdt3, &
                x1, y1, z1, x2, y2, z2, x3, y3, z3, &
                r12x, r12y, r12z, r13x, r13y, r13z, g2r, g2i, g3r, g3i)
            call fc_both_complex_prod(g2r, g2i, g3r, g3i, p_r, p_i, cp_r, cp_i)
            vals(12) = k1 * p_r; vals(13) = k1 * p_i; vals(14) = k1 * cp_r; vals(15) = k1 * cp_i
          case (3_i32)
            call fc_project3_centroid_1(coord, fdt3, &
                x1, y1, z1, x2, y2, z2, x3, y3, z3, &
                r12x, r12y, r12z, r13x, r13y, r13z, g3r, g3i)
            k1 = wk1 * wk2; vals(12) = k1 * g3r; vals(13) = k1 * g3i
          case (13_i32)
            call fc_project3_centroid_1(coord, fdt2, &
                x3, y3, z3, x1, y1, z1, x2, y2, z2, &
                -r13x, -r13y, -r13z, -r23x, -r23y, -r23z, g2r, g2i)
            k1 = wk1 * wk3; vals(12) = k1 * g2r; vals(13) = k1 * g2i
          case (4_i32)
            call fc_project3_centroid_1(coord, fdt1, &
                x2, y2, z2, x3, y3, z3, x1, y1, z1, &
                r23x, r23y, r23z, -r12x, -r12y, -r12z, g1r, g1i)
            k2 = wk2 * wk3; vals(12) = g1r * k2; vals(13) = g1i * k2
          case (5_i32)
            call fc_project3_centroid_3(coord, fdt1, fdt2, fdt3, &
                x1, y1, z1, x2, y2, z2, x3, y3, z3, &
                r12x, r12y, r12z, r13x, r13y, r13z, g1r, g1i, g2r, g2i, g3r, g3i)
            call fc_both_complex_prod(g1r, g1i, g2r, g2i, g1g2r, g1g2i, g1cg2r, g1cg2i)
            call fc_both_complex_prod(g3r, g3i, g1g2r, g1g2i, gam0r, gam0i, gam3r, gam3i)
            call fc_both_complex_prod(g1cg2r, g1cg2i, g3r, g3i, gam1r, gam1i, gam2r, gam2i)
            vals(12) = gam0r; vals(13) = gam0i; vals(14) = gam1r; vals(15) = gam1i
            vals(16) = gam2r; vals(17) = gam2i; vals(18) = gam3r; vals(19) = gam3i
          case (6_i32)
            call fc_project3_centroid_2(coord, fdt3, fdt1, &
                x2, y2, z2, x3, y3, z3, x1, y1, z1, &
                r23x, r23y, r23z, -r12x, -r12y, -r12z, g3r, g3i, g1r, g1i)
            k2 = wk2
            call fc_both_complex_prod(g1r, g1i, g3r, g3i, p_r, p_i, cp_r, cp_i)
            vals(12) = k2 * p_r; vals(13) = k2 * p_i; vals(14) = k2 * cp_r; vals(15) = k2 * cp_i
          case (16_i32)
            call fc_project3_centroid_2(coord, fdt1, fdt2, &
                x3, y3, z3, x1, y1, z1, x2, y2, z2, &
                -r13x, -r13y, -r13z, -r23x, -r23y, -r23z, g1r, g1i, g2r, g2i)
            k3 = wk3
            call fc_both_complex_prod(g1r, g1i, g2r, g2i, p_r, p_i, cp_r, cp_i)
            vals(12) = k3 * p_r; vals(13) = k3 * p_i; vals(14) = k3 * cp_r; vals(15) = k3 * cp_i
          end select

          q = idx0 * n_cols
          do c = 1_i32, 10_i32
#if (FCD3_TIER == 1)
            oldv = atomicAdd(sh_acc(q + c), vals(c))
#else
            oldv = atomicAdd(d_block_acc(boff + int(q + c, i64)), vals(c))
#endif
          end do
          do c = 12_i32, n_cols
            if (vals(c) /= 0.0_dp) then
#if (FCD3_TIER == 1)
              oldv = atomicAdd(sh_acc(q + c), vals(c))
#else
              oldv = atomicAdd(d_block_acc(boff + int(q + c, i64)), vals(c))
#endif
            end if
          end do
          cycle
        end if

        tag_o1 = ocode + 16_i32 * (fid1 + 4_i32 * fid2 + 16_i32 * fid3)
        if (split3) then
          if (split2) then
            if (split1) then
              n_push = 8_i32
              eu1(1) = r1; eu2(1) = r2; eu3(1) = r3; etag(1) = tag_o1
              eu1(2) = r1; eu2(2) = r2; eu3(2) = l3; etag(2) = tag_o1
              eu1(3) = r1; eu2(3) = l2; eu3(3) = r3; etag(3) = tag_o1
              eu1(4) = r1; eu2(4) = l2; eu3(4) = l3; etag(4) = tag_o1
              eu1(5) = l1; eu2(5) = r2; eu3(5) = r3; etag(5) = tag_o1
              eu1(6) = l1; eu2(6) = r2; eu3(6) = l3; etag(6) = tag_o1
              eu1(7) = l1; eu2(7) = l2; eu3(7) = r3; etag(7) = tag_o1
              eu1(8) = l1; eu2(8) = l2; eu3(8) = l3; etag(8) = tag_o1
            else
              n_push = 4_i32
              eu1(1) = u1; eu2(1) = r2; eu3(1) = r3; etag(1) = tag_o1
              eu1(2) = u1; eu2(2) = r2; eu3(2) = l3; etag(2) = tag_o1
              eu1(3) = u1; eu2(3) = l2; eu3(3) = r3; etag(3) = tag_o1
              eu1(4) = u1; eu2(4) = l2; eu3(4) = l3; etag(4) = tag_o1
            end if
          else
            if (split1) then
              n_push = 4_i32
              eu1(1) = r1; eu2(1) = u2; eu3(1) = r3; etag(1) = tag_o1
              eu1(2) = r1; eu2(2) = u2; eu3(2) = l3; etag(2) = tag_o1
              eu1(3) = l1; eu2(3) = u2; eu3(3) = r3; etag(3) = tag_o1
              eu1(4) = l1; eu2(4) = u2; eu3(4) = l3; etag(4) = tag_o1
            else
              n_push = 2_i32
              eu1(1) = u1; eu2(1) = u2; eu3(1) = r3; etag(1) = tag_o1
              eu1(2) = u1; eu2(2) = u2; eu3(2) = l3; etag(2) = tag_o1
            end if
          end if
        else
          if (split2) then
            if (split1) then
              n_push = 4_i32
              eu1(1) = r1; eu2(1) = r2; eu3(1) = u3; etag(1) = tag_o1
              eu1(2) = r1; eu2(2) = l2; eu3(2) = u3; etag(2) = tag_o1
              eu1(3) = l1; eu2(3) = r2; eu3(3) = u3; etag(3) = tag_o1
              eu1(4) = l1; eu2(4) = l2; eu3(4) = u3; etag(4) = tag_o1
            else
              n_push = 2_i32
              eu1(1) = u1; eu2(1) = r2; eu3(1) = u3; etag(1) = tag_o1
              eu1(2) = u1; eu2(2) = l2; eu3(2) = u3; etag(2) = tag_o1
            end if
          else
            n_push = 2_i32
            eu1(1) = r1; eu2(1) = u2; eu3(1) = u3; etag(1) = tag_o1
            eu1(2) = l1; eu2(2) = u2; eu3(2) = u3; etag(2) = tag_o1
          end if
        end if

        call dev_push_or_spill(n_push, eu1, eu2, eu3, etag, &
            STK_CAP, sp, stk_u1, stk_u2, stk_u3, stk_tag, &
            spill_cap, d_sp_u1, d_sp_u2, d_sp_u3, d_sp_tag, d_sp_cnt, d_err)
      end do
    end do

#if (FCD3_TIER == 1)
    call syncthreads()
    boff = int(mod(bid - 1_i32, n_pblocks), i64) * int(acc_len, i64)
    do idx = tid, acc_len, blockDim%x
      if (sh_acc(idx) /= 0.0_dp) then
        oldv = atomicAdd(d_block_acc(boff + int(idx, i64)), sh_acc(idx))
      end if
    end do
#endif
  end subroutine FCD3_KERNEL_NAME
