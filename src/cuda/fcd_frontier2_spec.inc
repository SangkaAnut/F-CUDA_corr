! Specialized Tier-1 CUDA Fortran 2-point frontier + in-thread subtree-DFS kernel.
! Preprocessor parameters required before #include:
!   FCD2_NAME, FCD2_BIN (0=Log, 1=Linear),
!   FCD2_MC (0=Euc+Flat, 1=Euc+Sphere/3D-scalar, 2=Arc+Sphere),
!   FCD2_ALGO (0=NN/NK/KK, 1=NG/KG-G, 2=GG).
  attributes(global) subroutine FCD2_NAME( &
      dtype1, dtype2, nbins, algo, fix_quirks_i32, &
      minsep, maxsep, binsize, halfminsep, logminsep, minsepsq, maxsepsq, &
      b, bsq, a, asq, n_arrays, &
      pop_start, n_pop, d_stk_c1, d_stk_c2, d_emit_c1, d_emit_c2, d_emit_cnt, &
      d_nodes1, d_nodes2, n_pblocks, d_block_buf)
    integer(i32), value :: dtype1, dtype2, nbins, algo, fix_quirks_i32, n_arrays
    integer(i32), value :: pop_start, n_pop, n_pblocks
    real(dp), value :: minsep, maxsep, binsize, halfminsep, logminsep, minsepsq, maxsepsq
    real(dp), value :: b, bsq, a, asq
    integer(i32), intent(in) :: d_stk_c1(*), d_stk_c2(*)
    integer(i32), intent(inout) :: d_emit_c1(*), d_emit_c2(*), d_emit_cnt(1)
    type(fc_node_t), intent(in) :: d_nodes1(*), d_nodes2(*)
    real(dp), intent(inout) :: d_block_buf(*)
    integer(i32), shared :: blk_cnt, blk_off
    integer(i32), shared :: s_ec1(1024), s_ec2(1024)
    real(dp), shared :: sh_hist(*)
    integer(i32) :: tid, bid, hist_len, base_idx, idx, c1, c2, my_emit, loc, q
    integer(i32) :: l1, r1_ch, l2, r2_ch, k, base, e1_1, e1_2, e1_3, e1_4, e2_1, e2_2, e2_3, e2_4
    integer(i64) :: boff
    real(dp) :: x1, y1, x2, y2, s1, s2, dx, dy, rsq, s1ps2, d, bsq_eff, bsq_min
    real(dp) :: r, logr, kk, frackk, f_d, tmp, qbsb, hbsb, s1ps2sq
    real(dp) :: ww, nn, wk1, wk2, oldv
#if FCD2_MC != 0
    real(dp) :: z1, z2, dz, dsq
#endif
#if FCD2_MC == 2
    real(dp) :: theta
#endif
#if FCD2_ALGO >= 1
    real(dp) :: z1r, z1i, z2r, z2i, n2_p, r2r, r2i, er, ei, nr, ni
    real(dp) :: xip_r, xip_i, xim_r, xim_i
#if FCD2_MC != 0
    real(dp) :: rx, ry
#endif
#endif
    logical :: ok_single, split1, split2, out_flag
    tid = threadIdx%x
    bid = blockIdx%x
    hist_len = nbins * n_arrays
    bsq_min = min(bsq, asq)
    qbsb = 0.25_dp * (binsize + b) * (binsize + b)
    hbsb = 0.5_dp * (binsize + b)
    do idx = tid, hist_len, blockDim%x
      sh_hist(idx) = 0.0_dp
    end do
    call syncthreads()
    do base_idx = (bid - 1_i32) * blockDim%x, n_pop - 1_i32, gridDim%x * blockDim%x
      idx = base_idx + tid
      my_emit = 0_i32
      if (idx <= n_pop) then
        c1 = d_stk_c1(pop_start - 1_i32 + idx)
        c2 = d_stk_c2(pop_start - 1_i32 + idx)
        if (c2 == 0_i32) then
          if (d_nodes1(c1)%w /= 0.0_sp .and. real(d_nodes1(c1)%size, dp) > halfminsep) then
            l1 = int(d_nodes1(c1)%left, i32); r1_ch = int(d_nodes1(c1)%right, i32)
            my_emit = 3_i32
            e1_1 = l1;    e2_1 = 0_i32
            e1_2 = r1_ch; e2_2 = 0_i32
            e1_3 = l1;    e2_3 = r1_ch
          end if
        else
          if (d_nodes1(c1)%w /= 0.0_sp .and. d_nodes2(c2)%w /= 0.0_sp) then
            x1 = d_nodes1(c1)%x; y1 = d_nodes1(c1)%y; x2 = d_nodes2(c2)%x; y2 = d_nodes2(c2)%y
            s1 = real(d_nodes1(c1)%size, dp); s2 = real(d_nodes2(c2)%size, dp)
            dx = x2 - x1; dy = y2 - y1
#if FCD2_MC == 0
            rsq = dx*dx + dy*dy
#elif FCD2_MC == 1
            z1 = d_nodes1(c1)%z; z2 = d_nodes2(c2)%z; dz = z2 - z1
            rsq = dx*dx + dy*dy + dz*dz
#else
            z1 = d_nodes1(c1)%z; z2 = d_nodes2(c2)%z; dz = z2 - z1
            dsq = dx*dx + dy*dy + dz*dz
            theta = 2.0_dp * asin(sqrt(dsq) / 2.0_dp)
            rsq = theta * theta
#endif
            s1ps2 = s1 + s2
            out_flag = .false.
            d = minsep - s1ps2
            if (rsq < minsepsq .and. s1ps2 < minsep .and. rsq < d * d) out_flag = .true.
            if (.not. out_flag) then
              d = maxsep + s1ps2
              if (rsq >= maxsepsq .and. rsq >= d * d) out_flag = .true.
            end if
            if (.not. out_flag) then
            k = -1_i32; r = 0.0_dp; logr = 0.0_dp
#if FCD2_BIN == 0
            if (s1ps2 == 0.0_dp) then
              ok_single = .true.
            else
              s1ps2sq = s1ps2 * s1ps2
              if (s1ps2sq > asq * rsq) then
                ok_single = .false.
              else if (s1ps2sq <= bsq * rsq) then
                ok_single = .true.
              else if (s1ps2sq > qbsb * rsq) then
                ok_single = .false.
              else
                logr = 0.5_dp * log(rsq)
                kk = (logr - logminsep) / binsize
                k = int(kk, i32)
                frackk = kk - real(k, dp)
                f_d = min(frackk, 1.0_dp - frackk)
                tmp = f_d * binsize + b
                if (s1ps2sq > tmp * tmp * rsq) then
                  ok_single = .false.
                else
                  ! 2nd-order Taylor term (s/r)^2 = s1ps2sq/rsq is upstream-correct math
                  ! (BinType.h:144, fc_bintype.F90 fc_bin_single_bin), NOT a quirk: identical
                  ! under fix_upstream_quirks = 0 and 1 (fix_quirks_i32 only affects TwoD).
                  tmp = frackk * binsize + b - s1ps2sq / rsq
                  if (s1ps2sq > tmp * tmp * rsq) then
                    ok_single = .false.
                  else
                    r = sqrt(rsq)
                    ok_single = .true.
                  end if
                end if
              end if
            end if
#else
            if (s1ps2 * s1ps2 > asq * rsq) then
              ok_single = .false.
            else if (s1ps2 <= b) then
              ok_single = .true.
            else if (s1ps2 > hbsb) then
              ok_single = .false.
            else
              r = sqrt(rsq)
              kk = (r - minsep) / binsize
              k = int(kk, i32)
              frackk = kk - real(k, dp)
              f_d = min(frackk, 1.0_dp - frackk)
              if (s1ps2 > f_d * binsize + b) then
                ok_single = .false.
              else
                logr = log(r)
                ok_single = .true.
              end if
            end if
#endif
            if (ok_single) then
              if (rsq >= minsepsq .and. rsq < maxsepsq) then
                if (k < 0_i32) then
                  r = sqrt(rsq)
                  logr = log(r)
#if FCD2_BIN == 0
                  k = int((logr - logminsep) / binsize, i32)
#else
                  k = int((r - minsep) / binsize, i32)
#endif
                end if
                if (k == nbins) k = k - 1_i32
                if (k >= 0_i32 .and. k < nbins) then
                  base = k * n_arrays
                  ww = real(d_nodes1(c1)%w, dp) * real(d_nodes2(c2)%w, dp)
                  oldv = atomicAdd(sh_hist(base + 1_i32), ww)
                  oldv = atomicAdd(sh_hist(base + 2_i32), ww * r)
                  oldv = atomicAdd(sh_hist(base + 3_i32), ww * logr)
                  nn = real(d_nodes1(c1)%n, dp) * real(d_nodes2(c2)%n, dp)
                  oldv = atomicAdd(sh_hist(base + 4_i32), nn)
#if FCD2_ALGO == 0
                  if (algo == 1_i32) then
                    if (dtype1 == FC_KDATA) then; wk1 = real(d_nodes1(c1)%v1, dp); else; wk1 = real(d_nodes1(c1)%w, dp); end if
                    if (dtype2 == FC_KDATA) then; wk2 = real(d_nodes2(c2)%v1, dp); else; wk2 = real(d_nodes2(c2)%w, dp); end if
                    oldv = atomicAdd(sh_hist(base + 5_i32), wk1 * wk2)
                  end if
#elif FCD2_ALGO == 1
                  z2r = real(d_nodes2(c2)%v1, dp); z2i = real(d_nodes2(c2)%v2, dp)
#if FCD2_MC == 0
                  n2_p = dx*dx + dy*dy
                  if (n2_p <= 0.0_dp) n2_p = 1.0_dp
                  r2r = dx*dx - dy*dy; r2i = 2.0_dp * dx * dy
#else
                  rx = y1 * x2 - x1 * y2
#if FCD2_MC == 1
                  dsq = dx*dx + dy*dy + dz*dz
#endif
                  ry = -((z1 - z2) + 0.5_dp * z2 * dsq)
                  n2_p = rx*rx + ry*ry
                  if (n2_p <= 0.0_dp) n2_p = 1.0_dp
                  r2r = rx*rx - ry*ry; r2i = 2.0_dp * rx * ry
#endif
                  er = r2r / n2_p; ei = -r2i / n2_p
                  nr = z2r * er - z2i * ei; ni = z2r * ei + z2i * er
                  if (dtype1 == FC_KDATA) then; wk1 = real(d_nodes1(c1)%v1, dp); else; wk1 = real(d_nodes1(c1)%w, dp); end if
                  wk1 = -wk1
                  oldv = atomicAdd(sh_hist(base + 5_i32), nr * wk1)
                  oldv = atomicAdd(sh_hist(base + 6_i32), ni * wk1)
#elif FCD2_ALGO == 2
                  z1r = real(d_nodes1(c1)%v1, dp); z1i = real(d_nodes1(c1)%v2, dp)
                  z2r = real(d_nodes2(c2)%v1, dp); z2i = real(d_nodes2(c2)%v2, dp)
#if FCD2_MC == 0
                  n2_p = dx*dx + dy*dy
                  if (n2_p <= 0.0_dp) n2_p = 1.0_dp
                  r2r = dx*dx - dy*dy; r2i = 2.0_dp * dx * dy
                  er = r2r / n2_p; ei = -r2i / n2_p
                  nr = z1r * er - z1i * ei; ni = z1r * ei + z1i * er
                  z1r = nr; z1i = ni
                  nr = z2r * er - z2i * ei; ni = z2r * ei + z2i * er
                  z2r = nr; z2i = ni
#else
#if FCD2_MC == 1
                  dsq = dx*dx + dy*dy + dz*dz
#endif
                  rx = y1 * x2 - x1 * y2
                  ry = -((z1 - z2) + 0.5_dp * z2 * dsq)
                  n2_p = rx*rx + ry*ry
                  if (n2_p <= 0.0_dp) n2_p = 1.0_dp
                  r2r = rx*rx - ry*ry; r2i = 2.0_dp * rx * ry
                  er = r2r / n2_p; ei = -r2i / n2_p
                  nr = z2r * er - z2i * ei; ni = z2r * ei + z2i * er
                  z2r = nr; z2i = ni
                  rx = y2 * x1 - x2 * y1
                  ry = -((z2 - z1) + 0.5_dp * z1 * dsq)
                  n2_p = rx*rx + ry*ry
                  if (n2_p <= 0.0_dp) n2_p = 1.0_dp
                  r2r = rx*rx - ry*ry; r2i = 2.0_dp * rx * ry
                  er = r2r / n2_p; ei = -r2i / n2_p
                  nr = z1r * er - z1i * ei; ni = z1r * ei + z1i * er
                  z1r = nr; z1i = ni
#endif
                  xip_r = z2r * z1r + z2i * z1i
                  xip_i = z2r * z1i - z2i * z1r
                  xim_r = z2r * z1r - z2i * z1i
                  xim_i = z2r * z1i + z2i * z1r
                  oldv = atomicAdd(sh_hist(base + 5_i32), xip_r)
                  oldv = atomicAdd(sh_hist(base + 6_i32), xip_i)
                  oldv = atomicAdd(sh_hist(base + 7_i32), xim_r)
                  oldv = atomicAdd(sh_hist(base + 8_i32), xim_i)
#endif
                end if
              end if
            else
#if FCD2_BIN == 0
              bsq_eff = rsq * bsq_min
#else
              bsq_eff = min(bsq, asq * rsq)
#endif
              if (s2 > s1) then
                split2 = .true.
                if (s2 > 2.0_dp * s1) then
                  split1 = .false.
                else
                  split1 = (s1 * s1 > 0.3422_dp * bsq_eff)
                end if
              else
                split1 = .true.
                if (s1 > 2.0_dp * s2) then
                  split2 = .false.
                else
                  split2 = (s2 * s2 > 0.3422_dp * bsq_eff)
                end if
              end if
              if (split1 .and. split2) then
                l1 = int(d_nodes1(c1)%left, i32); r1_ch = int(d_nodes1(c1)%right, i32)
                l2 = int(d_nodes2(c2)%left, i32); r2_ch = int(d_nodes2(c2)%right, i32)
                my_emit = 4_i32
                e1_1 = l1;    e2_1 = l2
                e1_2 = l1;    e2_2 = r2_ch
                e1_3 = r1_ch; e2_3 = l2
                e1_4 = r1_ch; e2_4 = r2_ch
              else if (split1) then
                l1 = int(d_nodes1(c1)%left, i32); r1_ch = int(d_nodes1(c1)%right, i32)
                my_emit = 2_i32
                e1_1 = l1;    e2_1 = c2
                e1_2 = r1_ch; e2_2 = c2
              else
                l2 = int(d_nodes2(c2)%left, i32); r2_ch = int(d_nodes2(c2)%right, i32)
                my_emit = 2_i32
                e1_1 = c1; e2_1 = l2
                e1_2 = c1; e2_2 = r2_ch
              end if
            end if
            end if
          end if
        end if
      end if
      if (tid == 1_i32) blk_cnt = 0_i32
      call syncthreads()
      if (my_emit > 0_i32) then
        loc = atomicAdd(blk_cnt, my_emit)
        s_ec1(loc + 1_i32) = e1_1; s_ec2(loc + 1_i32) = e2_1
        if (my_emit >= 2_i32) then; s_ec1(loc + 2_i32) = e1_2; s_ec2(loc + 2_i32) = e2_2; end if
        if (my_emit >= 3_i32) then; s_ec1(loc + 3_i32) = e1_3; s_ec2(loc + 3_i32) = e2_3; end if
        if (my_emit >= 4_i32) then; s_ec1(loc + 4_i32) = e1_4; s_ec2(loc + 4_i32) = e2_4; end if
      end if
      call syncthreads()
      if (tid == 1_i32 .and. blk_cnt > 0_i32) then
        blk_off = atomicAdd(d_emit_cnt(1), blk_cnt)
      end if
      call syncthreads()
      if (blk_cnt > 0_i32) then
        do q = tid, blk_cnt, blockDim%x
          d_emit_c1(blk_off + q) = s_ec1(q)
          d_emit_c2(blk_off + q) = s_ec2(q)
        end do
      end if
      call syncthreads()
    end do
    boff = int(bid - 1_i32, i64) * int(hist_len, i64)
    do idx = tid, hist_len, blockDim%x
      d_block_buf(boff + int(idx, i64)) = d_block_buf(boff + int(idx, i64)) + sh_hist(idx)
    end do
  end subroutine FCD2_NAME
