! Specialized 2-point traversal template (quick=.false., rev=.false., has_rpar=.false.).
! Preprocessor parameters required before #include:
!   FC_SPEC_P11, FC_SPEC_P2, FC_SPEC_BIN (0=Log, 1=Linear),
!   FC_SPEC_METRIC (1=Euclidean, 4=Arc), FC_SPEC_COORD (1=Flat, 3=Sphere),
!   FC_SPEC_ALGO (0=NN, 1=NK/KK, 2=NG/KG with G, 3=GG).

  subroutine FC_SPEC_P11(cfg, f1, f2, nodes1, nodes2, c1_in, c2_in, acc)
    type(fc_corr2_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1, f2
    type(fc_node_t), intent(in) :: nodes1(*), nodes2(*)
    integer(i64), intent(in) :: c1_in, c2_in
    type(fc_accum_t), intent(inout) :: acc

    real(dp) :: minsep, maxsep, minsepsq, maxsepsq, binsize, b, bsq, asq
    real(dp) :: x1, y1, x2, y2, s1, s2, dx, dy, rsq, s1ps2, d, bsq_eff
    real(dp) :: r, logr, kk, frackk, f, ww, nn
    real(sp) :: w1, w2
#if FC_SPEC_COORD == 3
    real(dp) :: z1, z2, dz, dsq
#endif
#if FC_SPEC_METRIC == 4
    real(dp) :: theta
#endif
#if FC_SPEC_BIN == 0
    real(dp) :: logminsep, bsq_min, quarter_bsb_sq, s1ps2sq, tmp
#else
    real(dp) :: half_bsb
#endif
#if FC_SPEC_ALGO == 1
    integer(i32) :: dtype1, dtype2
    real(dp) :: wk1, wk2
#elif FC_SPEC_ALGO == 2
    integer(i32) :: dtype1
    real(dp) :: z2r, z2i, n2, r2r, r2i, er, ei, nr, ni, wk1
#if FC_SPEC_COORD == 3
    real(dp) :: rx, ry
#endif
#elif FC_SPEC_ALGO == 3
    real(dp) :: z1r, z1i, z2r, z2i, n2, r2r, r2i, er, ei, nr, ni
    real(dp) :: z1rz2r, z1rz2i, z1iz2r, z1iz2i
#if FC_SPEC_COORD == 3
    real(dp) :: rx, ry
#endif
#endif
    integer(i32) :: nbins, k, kb, stk_top
    integer(i64) :: stk1(1024), stk2(1024), c1, c2, l1, r1, l2, r2
    type(fc_metric_ctx_t) :: ctx_fb
    logical :: ok_single, split1, split2

    minsep = cfg%minsep
    maxsep = cfg%maxsep
    minsepsq = cfg%minsepsq
    maxsepsq = cfg%maxsepsq
    binsize = cfg%binsize
    b = cfg%b
    bsq = cfg%bsq
    asq = cfg%asq
    nbins = cfg%nbins
#if FC_SPEC_BIN == 0
    logminsep = cfg%logminsep
    bsq_min = min(bsq, asq)
    quarter_bsb_sq = 0.25_dp * (binsize + b) * (binsize + b)
#else
    half_bsb = 0.5_dp * (binsize + b)
#endif
#if FC_SPEC_ALGO == 1
    dtype1 = cfg%dtype1
    dtype2 = cfg%dtype2
#elif FC_SPEC_ALGO == 2
    dtype1 = cfg%dtype1
#endif

    stk_top = 1_i32
    stk1(1) = c1_in
    stk2(1) = c2_in

    do while (stk_top > 0_i32)
      c1 = stk1(stk_top)
      c2 = stk2(stk_top)
      stk_top = stk_top - 1_i32

      w1 = nodes1(c1)%w
      w2 = nodes2(c2)%w
      if (w1 == 0.0 .or. w2 == 0.0) cycle

      x1 = nodes1(c1)%x; y1 = nodes1(c1)%y
      x2 = nodes2(c2)%x; y2 = nodes2(c2)%y
#if FC_SPEC_COORD == 3
      z1 = nodes1(c1)%z; z2 = nodes2(c2)%z
#endif
      s1 = real(nodes1(c1)%size, dp)
      s2 = real(nodes2(c2)%size, dp)

      dx = x2 - x1
      dy = y2 - y1
#if FC_SPEC_COORD == 1
      rsq = dx*dx + dy*dy
#else
      dz = z2 - z1
      dsq = dx*dx + dy*dy + dz*dz
#if FC_SPEC_METRIC == 4
      theta = 2.0_dp * fc_asin(fc_sqrt(dsq) / 2.0_dp)
      rsq = theta * theta
#else
      rsq = dsq
#endif
#endif
      s1ps2 = s1 + s2

      d = minsep - s1ps2
      if (rsq < minsepsq .and. s1ps2 < minsep .and. rsq < d * d) cycle

      d = maxsep + s1ps2
      if (rsq >= maxsepsq .and. rsq >= d * d) cycle

      k = -1_i32
      r = 0.0_dp
      logr = 0.0_dp
#if FC_SPEC_BIN == 0
      if (s1ps2 == 0.0_dp) then
        ok_single = .true.
      else
        s1ps2sq = s1ps2 * s1ps2
        if (s1ps2sq > asq * rsq) then
          ok_single = .false.
        else if (s1ps2sq <= bsq * rsq) then
          ok_single = .true.
        else if (s1ps2sq > quarter_bsb_sq * rsq) then
          ok_single = .false.
        else
          logr = 0.5_dp * fc_ln(rsq)
          kk = (logr - logminsep) / binsize
          k = int(kk, i32)
          frackk = kk - real(k, dp)
          f = min(frackk, 1.0_dp - frackk)
          tmp = f * binsize + b
          if (s1ps2sq > tmp * tmp * rsq) then
            ok_single = .false.
          else
            tmp = frackk * binsize + b - s1ps2sq / rsq
            if (s1ps2sq > tmp * tmp * rsq) then
              ok_single = .false.
            else
              r = fc_sqrt(rsq)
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
      else if (s1ps2 > half_bsb) then
        ok_single = .false.
      else
        r = fc_sqrt(rsq)
        kk = (r - minsep) / binsize
        k = int(kk, i32)
        frackk = kk - real(k, dp)
        f = min(frackk, 1.0_dp - frackk)
        if (s1ps2 > f * binsize + b) then
          ok_single = .false.
        else
          logr = fc_ln(r)
          ok_single = .true.
        end if
      end if
#endif

      if (ok_single) then
        if (rsq >= minsepsq .and. rsq < maxsepsq) then
          if (k < 0_i32) then
            r = fc_sqrt(rsq)
            logr = fc_ln(r)
#if FC_SPEC_BIN == 0
            k = int((logr - logminsep) / binsize, i32)
#else
            k = int((r - minsep) / binsize, i32)
#endif
          end if
          if (k == nbins) k = k - 1_i32
          kb = k + 1_i32

          ww = real(w1, dp) * real(w2, dp)
          acc%weight(kb) = acc%weight(kb) + ww
          nn = real(nodes1(c1)%n, dp) * real(nodes2(c2)%n, dp)
          acc%npairs(kb) = acc%npairs(kb) + nn
          acc%meanr(kb) = acc%meanr(kb) + ww * r
          acc%meanlogr(kb) = acc%meanlogr(kb) + ww * logr

#if FC_SPEC_ALGO == 1
          if (dtype1 == FC_KDATA) then
            wk1 = real(nodes1(c1)%v1, dp)
          else
            wk1 = real(w1, dp)
          end if
          if (dtype2 == FC_KDATA) then
            wk2 = real(nodes2(c2)%v1, dp)
          else
            wk2 = real(w2, dp)
          end if
          acc%xi0(kb) = acc%xi0(kb) + wk1 * wk2
#elif FC_SPEC_ALGO == 2
          z2r = real(nodes2(c2)%v1, dp)
          z2i = real(nodes2(c2)%v2, dp)
#if FC_SPEC_COORD == 1
          n2 = dx*dx + dy*dy
          if (n2 <= 0.0_dp) n2 = 1.0_dp
          r2r = dx*dx - dy*dy
          r2i = 2.0_dp * dx * dy
#else
          rx = y1 * x2 - x1 * y2
          ry = -((z1 - z2) + 0.5_dp * z2 * dsq)
          n2 = rx*rx + ry*ry
          if (n2 <= 0.0_dp) n2 = 1.0_dp
          r2r = rx*rx - ry*ry
          r2i = 2.0_dp * rx * ry
#endif
          er = r2r / n2
          ei = -r2i / n2
          nr = z2r * er - z2i * ei
          ni = z2r * ei + z2i * er
          if (dtype1 == FC_KDATA) then
            wk1 = real(nodes1(c1)%v1, dp)
          else
            wk1 = real(w1, dp)
          end if
          wk1 = -wk1
          acc%xi0(kb) = acc%xi0(kb) + nr * wk1
          acc%xi1(kb) = acc%xi1(kb) + ni * wk1
#elif FC_SPEC_ALGO == 3
          z1r = real(nodes1(c1)%v1, dp)
          z1i = real(nodes1(c1)%v2, dp)
          z2r = real(nodes2(c2)%v1, dp)
          z2i = real(nodes2(c2)%v2, dp)
#if FC_SPEC_COORD == 1
          n2 = dx*dx + dy*dy
          if (n2 <= 0.0_dp) n2 = 1.0_dp
          r2r = dx*dx - dy*dy
          r2i = 2.0_dp * dx * dy
          er = r2r / n2
          ei = -r2i / n2
          nr = z1r * er - z1i * ei
          ni = z1r * ei + z1i * er
          z1r = nr; z1i = ni
          nr = z2r * er - z2i * ei
          ni = z2r * ei + z2i * er
          z2r = nr; z2i = ni
#else
          rx = y1 * x2 - x1 * y2
          ry = -((z1 - z2) + 0.5_dp * z2 * dsq)
          n2 = rx*rx + ry*ry
          if (n2 <= 0.0_dp) n2 = 1.0_dp
          r2r = rx*rx - ry*ry
          r2i = 2.0_dp * rx * ry
          er = r2r / n2
          ei = -r2i / n2
          nr = z2r * er - z2i * ei
          ni = z2r * ei + z2i * er
          z2r = nr; z2i = ni

          rx = y2 * x1 - x2 * y1
          ry = -((z2 - z1) + 0.5_dp * z1 * dsq)
          n2 = rx*rx + ry*ry
          if (n2 <= 0.0_dp) n2 = 1.0_dp
          r2r = rx*rx - ry*ry
          r2i = 2.0_dp * rx * ry
          er = r2r / n2
          ei = -r2i / n2
          nr = z1r * er - z1i * ei
          ni = z1r * ei + z1i * er
          z1r = nr; z1i = ni
#endif
          z1rz2r = z2r * z1r
          z1rz2i = z2r * z1i
          z1iz2r = z2i * z1r
          z1iz2i = z2i * z1i
          acc%xi0(kb) = acc%xi0(kb) + (z1rz2r + z1iz2i)
          acc%xi1(kb) = acc%xi1(kb) + (z1rz2i - z1iz2r)
          acc%xi2(kb) = acc%xi2(kb) + (z1rz2r - z1iz2i)
          acc%xi3(kb) = acc%xi3(kb) + (z1rz2i + z1iz2r)
#endif
        end if
        cycle
      end if

#if FC_SPEC_BIN == 0
      bsq_eff = rsq * bsq_min
#else
      bsq_eff = min(bsq, asq * rsq)
#endif
      if (s2 > s1) then
        if (s2 > 2.0_dp * s1) then
          split1 = .false.
          split2 = .true.
        else
          split2 = .true.
          split1 = (s1 * s1 > 0.3422_dp * bsq_eff)
        end if
      else if (s1 > 2.0_dp * s2) then
        split1 = .true.
        split2 = .false.
      else
        split1 = .true.
        split2 = (s2 * s2 > 0.3422_dp * bsq_eff)
      end if

      if (stk_top > 1020_i32) then
        ctx_fb = fc_make_metric_ctx(cfg, FC_SPEC_COORD, FC_SPEC_METRIC)
        call process11(cfg, f1, f2, c1, c2, ctx_fb, .false., .false., acc)
        cycle
      end if

      ! Push in reverse DFS order so LL -> LR -> RL -> RR pops first
      if (split1 .and. split2) then
        l1 = nodes1(c1)%left; r1 = nodes1(c1)%right
        l2 = nodes2(c2)%left; r2 = nodes2(c2)%right
        stk_top = stk_top + 1_i32; stk1(stk_top) = r1; stk2(stk_top) = r2
        stk_top = stk_top + 1_i32; stk1(stk_top) = r1; stk2(stk_top) = l2
        stk_top = stk_top + 1_i32; stk1(stk_top) = l1; stk2(stk_top) = r2
        stk_top = stk_top + 1_i32; stk1(stk_top) = l1; stk2(stk_top) = l2
      else if (split1) then
        l1 = nodes1(c1)%left; r1 = nodes1(c1)%right
        stk_top = stk_top + 1_i32; stk1(stk_top) = r1; stk2(stk_top) = c2
        stk_top = stk_top + 1_i32; stk1(stk_top) = l1; stk2(stk_top) = c2
      else
        l2 = nodes2(c2)%left; r2 = nodes2(c2)%right
        stk_top = stk_top + 1_i32; stk1(stk_top) = c1; stk2(stk_top) = r2
        stk_top = stk_top + 1_i32; stk1(stk_top) = c1; stk2(stk_top) = l2
      end if
    end do
  end subroutine FC_SPEC_P11

  recursive subroutine FC_SPEC_P2(cfg, f, nodes, c12, acc)
    type(fc_corr2_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f
    type(fc_node_t), intent(in) :: nodes(*)
    integer(i64), intent(in) :: c12
    type(fc_accum_t), intent(inout) :: acc
    integer(i64) :: lc, rc

    if (nodes(c12)%w == 0.0) return
    if (real(nodes(c12)%size, dp) <= cfg%halfminsep) return

    lc = nodes(c12)%left
    rc = nodes(c12)%right
    call FC_SPEC_P2(cfg, f, nodes, lc, acc)
    call FC_SPEC_P2(cfg, f, nodes, rc, acc)
    call FC_SPEC_P11(cfg, f, f, nodes, nodes, lc, rc, acc)
  end subroutine FC_SPEC_P2
