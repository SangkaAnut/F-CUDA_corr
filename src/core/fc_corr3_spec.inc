! Specialized 3-point direct triangle traversal (LogRUV and LogSAS, quick=.false., has_rpar=.false.).
! Preprocessor parameters required before #include:
!   FC_SPEC3_BIN       (0=LogRUV, 1=LogSAS)
!   FC_SPEC3_MC        (0=Euclidean+Flat, 1=Euclidean+Sphere/ThreeD, 2=Arc+Sphere)
!   FC_SPEC3_P111_LOOP, FC_SPEC3_P111_ONE, FC_SPEC3_P12, FC_SPEC3_P21, FC_SPEC3_P3

  subroutine FC_SPEC3_P111_LOOP(cfg, fA, fB, fC, nodesA, nodesB, nodesC, &
      u1_in, u2_in, u3_in, top_vary, idx_lo, idx_hi, vary_slot, ocode_in, coord_in, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: fA, fB, fC
    type(fc_node_t), intent(in) :: nodesA(*), nodesB(*), nodesC(*)
    integer(i64), intent(in) :: u1_in, u2_in, u3_in, top_vary(*)
    integer(i64), intent(in) :: idx_lo, idx_hi
    integer(i32), intent(in) :: vary_slot, ocode_in, coord_in
    type(fc_corr3_accum_t), intent(inout) :: acc

    integer(i32), parameter :: MAX_STK = 1024_i32
    real(dp), parameter :: splitfactor = 0.7_dp

    real(dp) :: minsep, minsepsq, maxsep, maxsepsq
    real(dp) :: minu, minusq, maxu, maxusq, minv, minvsq, maxv, maxvsq
    real(dp) :: b, a, bu, bv, bsq, asq, busq, bvsq
    real(dp) :: logminsep, binsize, ubinsize, vbinsize
    integer(i32) :: nbins, nubins, nvbins, ntot, cfg_d1, cfg_d2, cfg_d3, direct_algo, coord_eff, metric_eff
    integer(i32) :: dt(3)
    logical :: all_gdata

    type(fc_node_t) :: n1_fix, n2_fix, n3_fix, n1, n2, n3, n_tmp
    real(dp) :: d2sq_fix, d3sq_fix
    integer(i64) :: idx_v, u1_0, u2_0, u3_0
    integer(i64) :: stk_u1(MAX_STK), stk_u2(MAX_STK), stk_u3(MAX_STK)
    real(dp) :: stk_d1(MAX_STK), stk_d2(MAX_STK), stk_d3(MAX_STK)
    integer(i32) :: stk_tag(MAX_STK), stk_top

    integer(i64) :: u1, u2, u3, u_tmp, l1, r1, l2, r2, l3, r3
    real(dp) :: d1sq, d2sq, d3sq, d_tmp, dx, dy
#if FC_SPEC3_MC != 0
    real(dp) :: dz, r21x, r21y, r21z, r31x, r31y, r31z, cx_c, cy_c, cz_c
#endif
#if FC_SPEC3_MC == 2
    real(dp) :: theta
#endif
    integer(i32) :: tag, oc, fid1, fid2, fid3, f_tmp, presort
    real(dp) :: s1, s2, s3, s12, s13, s23, s1ps2, s1ps3, d1, d2, d3, u_val, v_val
    logical :: stop_flag, ccw, split1, split2, split3, ok, in_range, d2split

#if FC_SPEC3_BIN == 0
    real(dp) :: ss, t, minusq_d1sq, sums, temp, logd1, logd2, logd3
    integer(i32) :: kr, ku, kv, kb
#else
    real(dp) :: thresh_q, cosphi, sindphi2, sindphi3, cosdphi2sq, cosdphi3sq
    real(dp) :: cosdphi2, cosdphi3, cosdphi, sindphi, sinphi, cosphimax, cosphimin, s23sq
    real(dp) :: bphi_eff, ad1, phi, logd1, logd2, logd3
#if FC_SPEC3_MC == 2
    real(dp) :: c1sq, c2sq, c3sq
#endif
    logical :: d3split
    integer(i32) :: kr2, kr3, kphi, kb
#endif
    real(dp) :: www, nnn, k1, k2, k3
    real(dp) :: r23x, r23y, r23z, r13x, r13y, r13z, r12x, r12y, r12z
    real(dp) :: g1r, g1i, g2r, g2i, g3r, g3i, p_r, p_i, cp_r, cp_i
    real(dp) :: g1g2r, g1g2i, g1cg2r, g1cg2i
    real(dp) :: gam0r, gam0i, gam1r, gam1i, gam2r, gam2i, gam3r, gam3i
#if FC_SPEC3_MC == 0
    real(dp) :: p2x, p2y, p3x, p3y, cenx, ceny, rx_p, ry_p, n2_p, er_p, ei_p, nr_p, ni_p
#elif FC_SPEC3_MC == 2
    real(dp) :: cenx, ceny, cenz, norm_c, ds_c, cosA_c, sinA_c, rx_p, ry_p, n2_p, er_p, ei_p, nr_p, ni_p
#endif

    minsep = cfg%minsep; minsepsq = cfg%minsepsq
    maxsep = cfg%maxsep; maxsepsq = cfg%maxsepsq
    minu = cfg%minu; minusq = cfg%minusq
    maxu = cfg%maxu; maxusq = cfg%maxusq
    minv = cfg%minv; minvsq = cfg%minvsq
    maxv = cfg%maxv; maxvsq = cfg%maxvsq
    b = cfg%b; a = cfg%a; bu = cfg%bu; bv = cfg%bv
    bsq = cfg%bsq; asq = cfg%asq; busq = cfg%busq; bvsq = cfg%bvsq
    logminsep = cfg%logminsep; binsize = cfg%binsize
    ubinsize = cfg%ubinsize; vbinsize = cfg%vbinsize
    nbins = cfg%nbins; nubins = cfg%nubins; nvbins = cfg%nvbins; ntot = cfg%ntot
    cfg_d1 = cfg%d1; cfg_d2 = cfg%d2; cfg_d3 = cfg%d3
    direct_algo = cfg%direct_algo
    dt(1) = fA%dtype; dt(2) = fB%dtype; dt(3) = fC%dtype
    all_gdata = (cfg_d1 == FC_GDATA .and. cfg_d2 == FC_GDATA .and. cfg_d3 == FC_GDATA)
#if FC_SPEC3_MC == 0
    coord_eff = FC_FLAT
    metric_eff = FC_EUCLIDEAN
#elif FC_SPEC3_MC == 2
    coord_eff = FC_SPHERE
    metric_eff = FC_ARC
#else
    coord_eff = coord_in
    metric_eff = FC_EUCLIDEAN
#endif
#if FC_SPEC3_BIN == 1
    thresh_q = merge(-minvsq, maxvsq, fc_fix_upstream_quirks)
#endif

    d2sq_fix = 0.0_dp
    d3sq_fix = 0.0_dp
    if (vary_slot == 3_i32) then
      n1_fix = nodesA(u1_in)
      n2_fix = nodesB(u2_in)
      if (n1_fix%w == 0.0_sp .or. n2_fix%w == 0.0_sp) return
      dx = n2_fix%x - n1_fix%x; dy = n2_fix%y - n1_fix%y
#if FC_SPEC3_MC == 0
      d3sq_fix = dx*dx + dy*dy
#elif FC_SPEC3_MC == 1
      dz = n2_fix%z - n1_fix%z
      d3sq_fix = dx*dx + dy*dy + dz*dz
#else
      dz = n2_fix%z - n1_fix%z
      theta = 2.0_dp * fc_asin(fc_sqrt(dx*dx + dy*dy + dz*dz) / 2.0_dp)
      d3sq_fix = theta * theta
#endif
#if FC_SPEC3_BIN == 1
      if (ocode_in == 1_i32 .or. ocode_in == 3_i32 .or. ocode_in == 4_i32) then
        s12 = real(n1_fix%size, dp) + real(n2_fix%size, dp)
        if (d3sq_fix < minsepsq .and. s12 < minsep .and. &
            (s12 == 0.0_dp .or. d3sq_fix < (minsep - s12) * (minsep - s12))) return
        if (d3sq_fix >= maxsepsq .and. &
            (s12 == 0.0_dp .or. d3sq_fix >= (maxsep + s12) * (maxsep + s12))) return
      end if
#endif
    else if (vary_slot == 2_i32) then
      n1_fix = nodesA(u1_in)
      n3_fix = nodesC(u3_in)
      if (n1_fix%w == 0.0_sp .or. n3_fix%w == 0.0_sp) return
      dx = n3_fix%x - n1_fix%x; dy = n3_fix%y - n1_fix%y
#if FC_SPEC3_MC == 0
      d2sq_fix = dx*dx + dy*dy
#elif FC_SPEC3_MC == 1
      dz = n3_fix%z - n1_fix%z
      d2sq_fix = dx*dx + dy*dy + dz*dz
#else
      dz = n3_fix%z - n1_fix%z
      theta = 2.0_dp * fc_asin(fc_sqrt(dx*dx + dy*dy + dz*dz) / 2.0_dp)
      d2sq_fix = theta * theta
#endif
#if FC_SPEC3_BIN == 1
      if (ocode_in == 1_i32 .or. ocode_in == 2_i32 .or. ocode_in == 4_i32) then
        s13 = real(n1_fix%size, dp) + real(n3_fix%size, dp)
        if (d2sq_fix < minsepsq .and. s13 < minsep .and. &
            (s13 == 0.0_dp .or. d2sq_fix < (minsep - s13) * (minsep - s13))) return
        if (d2sq_fix >= maxsepsq .and. &
            (s13 == 0.0_dp .or. d2sq_fix >= (maxsep + s13) * (maxsep + s13))) return
      end if
#endif
    end if

    do idx_v = idx_lo, idx_hi
      if (vary_slot == 3_i32) then
        u1_0 = u1_in; u2_0 = u2_in; u3_0 = top_vary(idx_v)
        if (nodesC(u3_0)%w == 0.0_sp) cycle
      else if (vary_slot == 2_i32) then
        u1_0 = u1_in; u2_0 = top_vary(idx_v); u3_0 = u3_in
        if (nodesB(u2_0)%w == 0.0_sp) cycle
      else
        u1_0 = u1_in; u2_0 = u2_in; u3_0 = u3_in
        if (nodesA(u1_0)%w == 0.0_sp .or. nodesB(u2_0)%w == 0.0_sp .or. nodesC(u3_0)%w == 0.0_sp) cycle
      end if

      stk_top = 1_i32
      stk_u1(1) = u1_0; stk_u2(1) = u2_0; stk_u3(1) = u3_0
      stk_d1(1) = 0.0_dp; stk_d2(1) = d2sq_fix; stk_d3(1) = d3sq_fix
      stk_tag(1) = ocode_in + ishft(1_i32, 3) + ishft(2_i32, 5) + ishft(3_i32, 7)

      do while (stk_top > 0_i32)
        u1 = stk_u1(stk_top); u2 = stk_u2(stk_top); u3 = stk_u3(stk_top)
        d1sq = stk_d1(stk_top); d2sq = stk_d2(stk_top); d3sq = stk_d3(stk_top)
        tag = stk_tag(stk_top)
        stk_top = stk_top - 1_i32

        oc = iand(tag, 7_i32)
        fid1 = iand(ishft(tag, -3_i32), 3_i32)
        fid2 = iand(ishft(tag, -5_i32), 3_i32)
        fid3 = iand(ishft(tag, -7_i32), 3_i32)
        presort = iand(ishft(tag, -9_i32), 1_i32)

        if (fid1 == 1_i32) then; n1 = nodesA(u1); else if (fid1 == 2_i32) then; n1 = nodesB(u1); else; n1 = nodesC(u1); end if
        if (fid2 == 1_i32) then; n2 = nodesA(u2); else if (fid2 == 2_i32) then; n2 = nodesB(u2); else; n2 = nodesC(u2); end if
        if (fid3 == 1_i32) then; n3 = nodesA(u3); else if (fid3 == 2_i32) then; n3 = nodesB(u3); else; n3 = nodesC(u3); end if
        if (n1%w == 0.0_sp .or. n2%w == 0.0_sp .or. n3%w == 0.0_sp) cycle

        if (presort == 0_i32) then
          if (d1sq == 0.0_dp) then
            dx = n3%x - n2%x; dy = n3%y - n2%y
#if FC_SPEC3_MC == 0
            d1sq = dx*dx + dy*dy
#elif FC_SPEC3_MC == 1
            dz = n3%z - n2%z; d1sq = dx*dx + dy*dy + dz*dz
#else
            dz = n3%z - n2%z
            theta = 2.0_dp * fc_asin(fc_sqrt(dx*dx + dy*dy + dz*dz) / 2.0_dp); d1sq = theta * theta
#endif
          end if
          if (d2sq == 0.0_dp) then
            dx = n3%x - n1%x; dy = n3%y - n1%y
#if FC_SPEC3_MC == 0
            d2sq = dx*dx + dy*dy
#elif FC_SPEC3_MC == 1
            dz = n3%z - n1%z; d2sq = dx*dx + dy*dy + dz*dz
#else
            dz = n3%z - n1%z
            theta = 2.0_dp * fc_asin(fc_sqrt(dx*dx + dy*dy + dz*dz) / 2.0_dp); d2sq = theta * theta
#endif
          end if
          if (d3sq == 0.0_dp) then
            dx = n2%x - n1%x; dy = n2%y - n1%y
#if FC_SPEC3_MC == 0
            d3sq = dx*dx + dy*dy
#elif FC_SPEC3_MC == 1
            dz = n2%z - n1%z; d3sq = dx*dx + dy*dy + dz*dz
#else
            dz = n2%z - n1%z
            theta = 2.0_dp * fc_asin(fc_sqrt(dx*dx + dy*dy + dz*dz) / 2.0_dp); d3sq = theta * theta
#endif
          end if

#if FC_SPEC3_BIN == 0
          if (oc == 0_i32) then
            if (d1sq > d2sq) then
              if (d2sq <= d3sq) then
                if (d1sq > d3sq) then
                  u_tmp = u2; u2 = u3; u3 = u_tmp
                  n_tmp = n2; n2 = n3; n3 = n_tmp
                  f_tmp = fid2; fid2 = fid3; fid3 = f_tmp
                  d_tmp = d2sq; d2sq = d3sq; d3sq = d_tmp
                else
                  u_tmp = u3; u3 = u2; u2 = u1; u1 = u_tmp
                  n_tmp = n3; n3 = n2; n2 = n1; n1 = n_tmp
                  f_tmp = fid3; fid3 = fid2; fid2 = fid1; fid1 = f_tmp
                  d_tmp = d3sq; d3sq = d2sq; d2sq = d1sq; d1sq = d_tmp
                end if
              end if
            else
              if (d1sq > d3sq) then
                u_tmp = u1; u1 = u2; u2 = u_tmp
                n_tmp = n1; n1 = n2; n2 = n_tmp
                f_tmp = fid1; fid1 = fid2; fid2 = f_tmp
                d_tmp = d1sq; d1sq = d2sq; d2sq = d_tmp
              else if (d2sq > d3sq) then
                u_tmp = u1; u1 = u2; u2 = u3; u3 = u_tmp
                n_tmp = n1; n1 = n2; n2 = n3; n3 = n_tmp
                f_tmp = fid1; fid1 = fid2; fid2 = fid3; fid3 = f_tmp
                d_tmp = d1sq; d1sq = d2sq; d2sq = d3sq; d3sq = d_tmp
              else
                u_tmp = u1; u1 = u3; u3 = u_tmp
                n_tmp = n1; n1 = n3; n3 = n_tmp
                f_tmp = fid1; fid1 = fid3; fid3 = f_tmp
                d_tmp = d1sq; d1sq = d3sq; d3sq = d_tmp
              end if
            end if
          else if (oc == 1_i32) then
            if (d2sq <= d3sq) then
              u_tmp = u2; u2 = u3; u3 = u_tmp
              n_tmp = n2; n2 = n3; n3 = n_tmp
              f_tmp = fid2; fid2 = fid3; fid3 = f_tmp
              d_tmp = d2sq; d2sq = d3sq; d3sq = d_tmp
            end if
          else if (oc == 2_i32) then
            if (d1sq <= d3sq) then
              u_tmp = u1; u1 = u3; u3 = u_tmp
              n_tmp = n1; n1 = n3; n3 = n_tmp
              f_tmp = fid1; fid1 = fid3; fid3 = f_tmp
              d_tmp = d1sq; d1sq = d3sq; d3sq = d_tmp
            end if
          else if (oc == 3_i32) then
            if (d1sq <= d2sq) then
              u_tmp = u1; u1 = u2; u2 = u_tmp
              n_tmp = n1; n1 = n2; n2 = n_tmp
              f_tmp = fid1; fid1 = fid2; fid2 = f_tmp
              d_tmp = d1sq; d1sq = d2sq; d2sq = d_tmp
            end if
          end if
#else
          if (oc == 0_i32) then
            if (stk_top > MAX_STK - 12_i32) then
              call fallback_tri111(cfg, fA, fB, fC, fid1, fid2, fid3, u1, u2, u3, &
                  oc, coord_eff, metric_eff, d1sq, d2sq, d3sq, .false., acc)
              cycle
            end if
#if FC_SPEC3_MC == 0
            ccw = ((n3%x - n1%x) * (n2%y - n1%y) - (n3%y - n1%y) * (n2%x - n1%x)) > 0.0_dp
#else
            r21x = n3%x - n1%x; r21y = n3%y - n1%y; r21z = n3%z - n1%z
            r31x = n2%x - n1%x; r31y = n2%y - n1%y; r31z = n2%z - n1%z
            cx_c = r21y*r31z - r21z*r31y; cy_c = r21z*r31x - r21x*r31z; cz_c = r21x*r31y - r21y*r31x
            ccw = (cx_c*n1%x + cy_c*n1%y + cz_c*n1%z) < 0.0_dp
#endif
            if (.not. ccw) then
              stk_top = stk_top + 1_i32
              stk_u1(stk_top) = u3; stk_u2(stk_top) = u2; stk_u3(stk_top) = u1
              stk_d1(stk_top) = d3sq; stk_d2(stk_top) = d2sq; stk_d3(stk_top) = d1sq
              stk_tag(stk_top) = 1_i32 + ishft(fid3, 3) + ishft(fid2, 5) + ishft(fid1, 7) + 512_i32
              stk_top = stk_top + 1_i32
              stk_u1(stk_top) = u2; stk_u2(stk_top) = u1; stk_u3(stk_top) = u3
              stk_d1(stk_top) = d2sq; stk_d2(stk_top) = d1sq; stk_d3(stk_top) = d3sq
              stk_tag(stk_top) = 1_i32 + ishft(fid2, 3) + ishft(fid1, 5) + ishft(fid3, 7) + 512_i32
              u_tmp = u2; u2 = u3; u3 = u_tmp
              n_tmp = n2; n2 = n3; n3 = n_tmp
              f_tmp = fid2; fid2 = fid3; fid3 = f_tmp
              d_tmp = d2sq; d2sq = d3sq; d3sq = d_tmp
              oc = 1_i32
            else
              stk_top = stk_top + 1_i32
              stk_u1(stk_top) = u2; stk_u2(stk_top) = u3; stk_u3(stk_top) = u1
              stk_d1(stk_top) = d2sq; stk_d2(stk_top) = d3sq; stk_d3(stk_top) = d1sq
              stk_tag(stk_top) = 1_i32 + ishft(fid2, 3) + ishft(fid3, 5) + ishft(fid1, 7) + 512_i32
              stk_top = stk_top + 1_i32
              stk_u1(stk_top) = u3; stk_u2(stk_top) = u1; stk_u3(stk_top) = u2
              stk_d1(stk_top) = d3sq; stk_d2(stk_top) = d1sq; stk_d3(stk_top) = d2sq
              stk_tag(stk_top) = 1_i32 + ishft(fid3, 3) + ishft(fid1, 5) + ishft(fid2, 7) + 512_i32
              oc = 1_i32
            end if
          else if (oc == 1_i32) then
#if FC_SPEC3_MC == 0
            ccw = ((n3%x - n1%x) * (n2%y - n1%y) - (n3%y - n1%y) * (n2%x - n1%x)) > 0.0_dp
#else
            r21x = n3%x - n1%x; r21y = n3%y - n1%y; r21z = n3%z - n1%z
            r31x = n2%x - n1%x; r31y = n2%y - n1%y; r31z = n2%z - n1%z
            cx_c = r21y*r31z - r21z*r31y; cy_c = r21z*r31x - r21x*r31z; cz_c = r21x*r31y - r21y*r31x
            ccw = (cx_c*n1%x + cy_c*n1%y + cz_c*n1%z) < 0.0_dp
#endif
            if (.not. ccw) then
              u_tmp = u2; u2 = u3; u3 = u_tmp
              n_tmp = n2; n2 = n3; n3 = n_tmp
              f_tmp = fid2; fid2 = fid3; fid3 = f_tmp
              d_tmp = d2sq; d2sq = d3sq; d3sq = d_tmp
            end if
          else if (oc == 2_i32) then
            if (stk_top > MAX_STK - 10_i32) then
              call fallback_tri111(cfg, fA, fB, fC, fid1, fid2, fid3, u1, u2, u3, &
                  oc, coord_eff, metric_eff, d1sq, d2sq, d3sq, .false., acc)
              cycle
            end if
            stk_top = stk_top + 1_i32
            stk_u1(stk_top) = u3; stk_u2(stk_top) = u2; stk_u3(stk_top) = u1
            stk_d1(stk_top) = d3sq; stk_d2(stk_top) = d2sq; stk_d3(stk_top) = d1sq
            stk_tag(stk_top) = 4_i32 + ishft(fid3, 3) + ishft(fid2, 5) + ishft(fid1, 7) + 512_i32
            oc = 4_i32
          else if (oc == 3_i32) then
            if (stk_top > MAX_STK - 10_i32) then
              call fallback_tri111(cfg, fA, fB, fC, fid1, fid2, fid3, u1, u2, u3, &
                  oc, coord_eff, metric_eff, d1sq, d2sq, d3sq, .false., acc)
              cycle
            end if
            stk_top = stk_top + 1_i32
            stk_u1(stk_top) = u2; stk_u2(stk_top) = u1; stk_u3(stk_top) = u3
            stk_d1(stk_top) = d2sq; stk_d2(stk_top) = d1sq; stk_d3(stk_top) = d3sq
            stk_tag(stk_top) = 4_i32 + ishft(fid2, 3) + ishft(fid1, 5) + ishft(fid3, 7) + 512_i32
            oc = 4_i32
          end if
#endif
        end if

        s1 = real(n1%size, dp); s2 = real(n2%size, dp); s3 = real(n3%size, dp)
        s13 = s1 + s3; s12 = s1 + s2; s23 = s2 + s3
        d1 = -1.0_dp; d2 = -1.0_dp; d3 = -1.0_dp; u_val = -1.0_dp; v_val = -1.0_dp

        stop_flag = .false.
        do
#if FC_SPEC3_BIN == 0
          if (d2sq < minsepsq .and. s13 < minsep .and. s12 < minsep) then
            if ((s13 == 0.0_dp .or. d2sq < (minsep - s13) * (minsep - s13)) .and. &
                (s12 == 0.0_dp .or. d3sq < (minsep - s12) * (minsep - s12))) then
              stop_flag = .true.; exit
            end if
          end if
          if (d2sq >= maxsepsq) then
            if ((s13 == 0.0_dp .or. d2sq >= (maxsep + s13) * (maxsep + s13)) .and. &
                (s23 == 0.0_dp .or. d1sq >= (maxsep + s23) * (maxsep + s23))) then
              stop_flag = .true.; exit
            end if
          end if
          d2 = fc_sqrt(d2sq)
          if (oc /= 0_i32) then
            t = d2 + 2.0_dp * s1 + s2 + s3
            if (oc == 4_i32 .and. d3sq > t * t) then; stop_flag = .true.; exit; end if
            ss = s1 + s2 + 2.0_dp * s3
            if (ss < d2 .and. d1sq < (d2 - ss) * (d2 - ss)) then; stop_flag = .true.; exit; end if
            d1 = fc_sqrt(d1sq)
            t = d1 + s1 + 2.0_dp * s2 + s3
            if (d3sq > t * t) then; stop_flag = .true.; exit; end if
          end if
          if (minu > 0.0_dp .and. d3sq < minusq * d2sq .and. d2 > s13) then
            temp = minu * (d2 - s13)
            if (temp > s12 .and. d3sq < (temp - s12) * (temp - s12)) then
              minusq_d1sq = minusq * d1sq
              t = s12 + minu * s23
              if (d3sq < minusq_d1sq .and. d1sq > 2.0_dp * s23 * s23 .and. &
                  minusq_d1sq > 2.0_dp * d3sq + 2.0_dp * t * t) then
                stop_flag = .true.; exit
              end if
            end if
          end if
          if (maxu < 1.0_dp .and. d3sq >= maxusq * d2sq) then
            t = maxu * (d2 + s13) + s12
            if (d3sq >= t * t) then
              if (d2sq > s13 * s13 .and. d1sq > s23 * s23 .and. &
                  (s2 > s3 .or. d3sq <= (d2 - s3 + s2) * (d2 - s3 + s2)) .and. &
                  (s1 > s3 .or. d1sq >= 2.0_dp * d3sq + 2.0_dp * (s3 - s1) * (s3 - s1))) then
                stop_flag = .true.; exit
              end if
            end if
          end if
          sums = s1 + s2 + s3
          if (maxv < 1.0_dp) then
            t = (1.0_dp + maxv) * d2 + sums + maxv * s12
            if (d1sq > t * t) then; stop_flag = .true.; exit; end if
          end if
          if (minv > 0.0_dp .and. d3sq > s12 * s12) then
            t = (d1sq - d2sq) / (2.0_dp * d2) + sums + minv * s12
            if (minvsq * d3sq > t * t) then; stop_flag = .true.; exit; end if
          end if
          if (s2 == 0.0_dp .and. s3 == 0.0_dp .and. d1sq == 0.0_dp) then; stop_flag = .true.; exit; end if
          if (s1 == 0.0_dp .and. s3 == 0.0_dp .and. d2sq == 0.0_dp) then; stop_flag = .true.; exit; end if
          if (s1 == 0.0_dp .and. s2 == 0.0_dp .and. d3sq == 0.0_dp) then; stop_flag = .true.; exit; end if
          exit
#else
          if (d2sq < minsepsq .and. s13 < minsep .and. &
              (s13 == 0.0_dp .or. d2sq < (minsep - s13) * (minsep - s13))) then
            stop_flag = .true.; exit
          end if
          if (d3sq < minsepsq .and. s12 < minsep .and. &
              (s12 == 0.0_dp .or. d3sq < (minsep - s12) * (minsep - s12))) then
            stop_flag = .true.; exit
          end if
          if (d2sq >= maxsepsq .and. (s13 == 0.0_dp .or. d2sq >= (maxsep + s13) * (maxsep + s13))) then
            stop_flag = .true.; exit
          end if
          if (d3sq >= maxsepsq .and. (s12 == 0.0_dp .or. d3sq >= (maxsep + s12) * (maxsep + s12))) then
            stop_flag = .true.; exit
          end if
          if (s2 == 0.0_dp .and. s3 == 0.0_dp .and. d1sq == 0.0_dp) then; stop_flag = .true.; exit; end if
          if (s1 == 0.0_dp .and. s3 == 0.0_dp .and. d2sq == 0.0_dp) then; stop_flag = .true.; exit; end if
          if (s1 == 0.0_dp .and. s2 == 0.0_dp .and. d3sq == 0.0_dp) then; stop_flag = .true.; exit; end if
          d3 = fc_sqrt(d3sq)
          if (s12 >= d3) exit
          d2 = fc_sqrt(d2sq)
          if (s13 >= d2) exit
#if FC_SPEC3_MC == 2
          dx = n3%x - n2%x; dy = n3%y - n2%y; dz = n3%z - n2%z; c1sq = dx*dx + dy*dy + dz*dz
          dx = n3%x - n1%x; dy = n3%y - n1%y; dz = n3%z - n1%z; c2sq = dx*dx + dy*dy + dz*dz
          dx = n2%x - n1%x; dy = n2%y - n1%y; dz = n2%z - n1%z; c3sq = dx*dx + dy*dy + dz*dz
          cosphi = (c2sq + c3sq - 0.5_dp * c2sq * c3sq - c1sq) / &
              (2.0_dp * fc_sqrt(c2sq * c3sq * (1.0_dp - 0.25_dp * c2sq) * (1.0_dp - 0.25_dp * c3sq)))
#else
          cosphi = (d2sq + d3sq - d1sq) / (2.0_dp * d2 * d3)
#endif
          v_val = cosphi
          if (oc > 1_i32) then
#if FC_SPEC3_MC == 0
            ccw = ((n3%x - n1%x) * (n2%y - n1%y) - (n3%y - n1%y) * (n2%x - n1%x)) > 0.0_dp
#else
            r21x = n3%x - n1%x; r21y = n3%y - n1%y; r21z = n3%z - n1%z
            r31x = n2%x - n1%x; r31y = n2%y - n1%y; r31z = n2%z - n1%z
            cx_c = r21y*r31z - r21z*r31y; cy_c = r21z*r31x - r21x*r31z; cz_c = r21x*r31y - r21y*r31x
            ccw = (cx_c*n1%x + cy_c*n1%y + cz_c*n1%z) < 0.0_dp
#endif
            if (.not. ccw) then
              sindphi2 = 0.0_dp; sindphi3 = 0.0_dp; cosdphi2sq = 0.0_dp; cosdphi3sq = 0.0_dp
              if (s12 > 0.0_dp) then
                sindphi2 = s12 / d3; cosdphi2sq = 1.0_dp - sindphi2 * sindphi2
                if (cosdphi2sq < cosphi * cosphi) exit
              end if
              if (s13 > 0.0_dp) then
                sindphi3 = s13 / d2; cosdphi3sq = 1.0_dp - sindphi3 * sindphi3
                if (cosdphi3sq < cosphi * cosphi) exit
              end if
              if (sindphi2 > 0.0_dp .and. sindphi3 > 0.0_dp) then
                cosdphi2 = fc_sqrt(cosdphi2sq); cosdphi3 = fc_sqrt(cosdphi3sq)
                cosdphi = cosdphi2 * cosdphi3 - sindphi3 * sindphi2
                if (cosdphi < abs(cosphi)) exit
              end if
              stop_flag = .true.; exit
            end if
          end if
          s23sq = s23 * s23
          if (minu > 0.0_dp .and. cosphi > maxv) then
            if (s23sq >= d1sq .and. (d2sq + d3sq - s23sq) > (2.0_dp * d2 * d3) * maxv) exit
            cosphimax = cosphi
            if (s12 > 0.0_dp) then
              sindphi2 = s12 / d3; cosdphi2sq = 1.0_dp - sindphi2 * sindphi2
              if (cosdphi2sq < maxvsq) exit
              cosdphi2 = fc_sqrt(cosdphi2sq)
              if (s13 > 0.0_dp) then
                sindphi3 = s13 / d2; cosdphi3sq = 1.0_dp - sindphi3 * sindphi3
                if (cosdphi3sq < maxvsq) exit
                cosdphi3 = fc_sqrt(cosdphi3sq)
                cosdphi = cosdphi2 * cosdphi3 - sindphi3 * sindphi2
                if (cosdphi < maxv) exit
                sindphi = sindphi2 * cosdphi3 + sindphi3 * cosdphi2
                sinphi = fc_sqrt(1.0_dp - cosphi * cosphi)
                cosphimax = cosphi * cosdphi - sinphi * sindphi
              else
                sinphi = fc_sqrt(1.0_dp - cosphi * cosphi)
                cosphimax = cosphi * cosdphi2 - sinphi * sindphi2
              end if
            else if (s13 > 0.0_dp) then
              sindphi3 = s13 / d2; cosdphi3sq = 1.0_dp - sindphi3 * sindphi3
              if (cosdphi3sq < maxvsq) exit
              cosdphi3 = fc_sqrt(cosdphi3sq)
              sinphi = fc_sqrt(1.0_dp - cosphi * cosphi)
              cosphimax = cosphi * cosdphi3 - sinphi * sindphi3
            end if
            if (cosphimax > maxv) then; stop_flag = .true.; exit; end if
          end if
          if (s23sq >= d1sq) exit
          if (maxu < FC_PI .and. cosphi < minv) then
            cosphimin = cosphi
            if (s12 > 0.0_dp) then
              sindphi2 = s12 / d3; cosdphi2sq = 1.0_dp - sindphi2 * sindphi2
              if (cosdphi2sq < -minvsq) exit
              cosdphi2 = fc_sqrt(cosdphi2sq)
              if (s13 > 0.0_dp) then
                sindphi3 = s13 / d2; cosdphi3sq = 1.0_dp - sindphi3 * sindphi3
                if (cosdphi3sq < -minvsq) exit
                cosdphi3 = fc_sqrt(cosdphi3sq)
                cosdphi = cosdphi2 * cosdphi3 - sindphi3 * sindphi2
                if (cosdphi < -minv) exit
                sindphi = sindphi2 * cosdphi3 + sindphi3 * cosdphi2
                sinphi = fc_sqrt(1.0_dp - cosphi * cosphi)
                cosphimin = cosphi * cosdphi + sinphi * sindphi
              else
                sinphi = fc_sqrt(1.0_dp - cosphi * cosphi)
                cosphimin = cosphi * cosdphi2 + sinphi * sindphi2
              end if
            else if (s13 > 0.0_dp) then
              sindphi3 = s13 / d2; cosdphi3sq = 1.0_dp - sindphi3 * sindphi3
              if (cosdphi3sq < thresh_q) exit
              cosdphi3 = fc_sqrt(cosdphi3sq)
              sinphi = fc_sqrt(1.0_dp - cosphi * cosphi)
              cosphimin = cosphi * cosdphi3 + sinphi * sindphi3
            end if
            if (cosphimin < minv) then; stop_flag = .true.; exit; end if
          end if
          exit
#endif
        end do
        if (stop_flag) cycle

        split1 = .false.; split2 = .false.; split3 = .false.
        ok = .false.
#if FC_SPEC3_BIN == 0
        s1ps2 = 0.0_dp; s1ps3 = 0.0_dp
        d2split = .false.; split3 = .false.
        if (s3 > 0.0_dp) then
          if (s3 > d2 * b) then
            split3 = .true.
          else
            s1ps3 = s1 + s3
            if (s1ps3 > 0.0_dp .and. s1ps3 > d2 * b) then
              d2split = .true.; if (s3 >= s1) split3 = .true.
            end if
            if (.not. split3 .and. bu < b .and. (s3 * s3) * d3sq > (bu * d2sq) * (bu * d2sq)) split3 = .true.
            if (.not. split3 .and. s3 * s3 > asq * d2sq) split3 = .true.
            if (.not. split3 .and. bv < b .and. s3 > d2 * bv) split3 = .true.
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
          ok = .not. (split1 .or. split2)
          if (ok) then
            d3 = fc_sqrt(d3sq); u_val = d3 / d2
            s1ps2 = s1 + s2; t = s1ps2 + s1ps3 * u_val
            if (t * t > d2sq * busq) ok = .false.
          end if
          if (ok) then
            d1 = fc_sqrt(d1sq); v_val = (d1 - d2) / d3
            t = s1ps2 * (1.0_dp + v_val)
            if (t * t > d3sq * bvsq) ok = .false.
          end if
          if (.not. ok) then
            split1 = split1 .or. (s1 >= s2)
            split2 = split2 .or. (s2 >= s1)
          end if
        else
          d1 = fc_sqrt(d1sq); d3 = fc_sqrt(d3sq)
          u_val = d3 / d2; v_val = (d1 - d2) / d3
          ok = .true.
        end if
#else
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
              d2split = .true.; if (s1 >= s2) split1 = .true.
            end if
            if (.not. split1) then
              s1ps3 = s1 + s3
              if (s1ps3 > d2 * b) then
                d3split = .true.; if (s1 >= s3) split1 = .true.
              end if
            end if
            if (.not. split1) then
              if (v_val > -1.0_dp .and. v_val < 1.0_dp) then
                if ((1.0_dp + v_val) * (d2 + d3) / &
                    (fc_sqrt(1.0_dp - v_val * v_val) * d2 * d3) * s1 > bphi_eff) split1 = .true.
              else if (v_val == 1.0_dp) then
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
          d1 = fc_sqrt(d1sq); ad1 = a * d1
          split2 = (s2 > 0.0_dp) .and. ( &
            d2split .or. (s1 == 0.0_dp .and. s2 > d3 * b) .or. &
            (s2 > ad1) .or. (s2 + s3 > ad1 .and. s2 >= s3) .or. (s1ps2 > bphi_eff * d3))
          split3 = (s3 > 0.0_dp) .and. ( &
            d3split .or. (s1 == 0.0_dp .and. s3 > d2 * b) .or. &
            (s3 > ad1) .or. (s2 + s3 > ad1 .and. s3 >= s2) .or. (s1ps3 > bphi_eff * d2))
          if (split2 .or. split3) then
            split2 = split2 .or. (s2 >= s3)
            split3 = split3 .or. (s3 >= s2)
            ok = .false.
          else
            ok = .true.
          end if
        else
          d1 = fc_sqrt(d1sq); ok = .true.
        end if
#endif

        if (ok) then
          if (dt(fid1) /= cfg_d1 .or. dt(fid2) /= cfg_d2 .or. dt(fid3) /= cfg_d3) cycle

          in_range = .false.
          do
#if FC_SPEC3_BIN == 0
            if (oc /= 0_i32 .and. .not. (d1 >= d2 .and. d2 >= d3)) exit
            if (d2 < minsep .or. d2 >= maxsep) exit
            if (u_val < minu .or. u_val >= maxu) exit
            if (v_val < minv .or. v_val >= maxv) exit
            logd2 = fc_ln(d2)
            kr = int(floor((logd2 - logminsep) / binsize), i32)
            if (kr == nbins) kr = kr - 1_i32
            ku = int(floor((u_val - minu) / ubinsize), i32)
            if (ku >= nubins) ku = ku - 1_i32
            kv = int(floor((v_val - minv) / vbinsize), i32)
            if (kv >= nvbins) kv = kv - 1_i32
#if FC_SPEC3_MC == 0
            ccw = ((n2%x - n1%x) * (n3%y - n1%y) - (n2%y - n1%y) * (n3%x - n1%x)) > 0.0_dp
#else
            r21x = n2%x - n1%x; r21y = n2%y - n1%y; r21z = n2%z - n1%z
            r31x = n3%x - n1%x; r31y = n3%y - n1%y; r31z = n3%z - n1%z
            cx_c = r21y*r31z - r21z*r31y; cy_c = r21z*r31x - r21x*r31z; cz_c = r21x*r31y - r21y*r31x
            ccw = (cx_c*n1%x + cy_c*n1%y + cz_c*n1%z) < 0.0_dp
#endif
            if (.not. ccw) then
              v_val = -v_val; kv = nvbins - kv - 1_i32
            else
              kv = kv + nvbins
            end if
            kb = (kr * nubins + ku) * nvbins * 2_i32 + kv + 1_i32
            if (kb < 1_i32 .or. kb > ntot) exit
            logd1 = fc_ln(d1); logd3 = fc_ln(d3)
            in_range = .true.; exit
#else
            if (v_val <= -1.0_dp) then; phi = FC_PI
            else if (v_val >= 1.0_dp) then; phi = 0.0_dp
            else; phi = fc_acos(v_val); end if
            u_val = phi
            if (d2 < minsep .or. d2 >= maxsep) exit
            if (d3 < minsep .or. d3 >= maxsep) exit
            if (oc > 1_i32) then
#if FC_SPEC3_MC == 0
              ccw = ((n3%x - n1%x) * (n2%y - n1%y) - (n3%y - n1%y) * (n2%x - n1%x)) > 0.0_dp
#else
              r21x = n3%x - n1%x; r21y = n3%y - n1%y; r21z = n3%z - n1%z
              r31x = n2%x - n1%x; r31y = n2%y - n1%y; r31z = n2%z - n1%z
              cx_c = r21y*r31z - r21z*r31y; cy_c = r21z*r31x - r21x*r31z; cz_c = r21x*r31y - r21y*r31x
              ccw = (cx_c*n1%x + cy_c*n1%y + cz_c*n1%z) < 0.0_dp
#endif
              if (.not. ccw) exit
            end if
            if (.not. (phi >= minu .and. phi < maxu)) exit
            logd2 = fc_ln(d2); logd3 = fc_ln(d3)
            kr2 = int(floor((logd2 - logminsep) / binsize), i32)
            kr3 = int(floor((logd3 - logminsep) / binsize), i32)
            if (kr2 == nbins) kr2 = kr2 - 1_i32
            if (kr3 == nbins) kr3 = kr3 - 1_i32
            kphi = int(floor((phi - minu) / ubinsize), i32)
            if (kphi >= nubins) kphi = kphi - 1_i32
            kb = (kr2 * nbins + kr3) * nubins + kphi + 1_i32
            if (kb < 1_i32 .or. kb > ntot) exit
            logd1 = fc_ln(d1)
            in_range = .true.; exit
#endif
          end do

          if (in_range) then
            www = real(n1%w, dp) * real(n2%w, dp) * real(n3%w, dp)
            acc%weight(kb) = acc%weight(kb) + www
            nnn = real(n1%n, dp) * real(n2%n, dp) * real(n3%n, dp)
            acc%ntri(kb) = acc%ntri(kb) + nnn
            acc%meand1(kb) = acc%meand1(kb) + www * d1
            acc%meanlogd1(kb) = acc%meanlogd1(kb) + www * logd1
            acc%meand2(kb) = acc%meand2(kb) + www * d2
            acc%meanlogd2(kb) = acc%meanlogd2(kb) + www * logd2
            acc%meand3(kb) = acc%meand3(kb) + www * d3
            acc%meanlogd3(kb) = acc%meanlogd3(kb) + www * logd3
            acc%meanu(kb) = acc%meanu(kb) + www * u_val
            acc%meanv(kb) = acc%meanv(kb) + www * v_val

            if (direct_algo == 1_i32) then
              k1 = merge(real(n1%w, dp), real(n1%v1, dp), cfg_d1 == FC_NDATA)
              k2 = merge(real(n2%w, dp), real(n2%v1, dp), cfg_d2 == FC_NDATA)
              k3 = merge(real(n3%w, dp), real(n3%v1, dp), cfg_d3 == FC_NDATA)
              acc%zeta(kb, 1) = acc%zeta(kb, 1) + k1 * k2 * k3
            else if (direct_algo /= 0_i32) then
              r23x = n3%x - n2%x; r23y = n3%y - n2%y
              r13x = n3%x - n1%x; r13y = n3%y - n1%y
              r12x = n2%x - n1%x; r12y = n2%y - n1%y
#if FC_SPEC3_MC == 0
              r23z = 0.0_dp; r13z = 0.0_dp; r12z = 0.0_dp
#else
              r23z = n3%z - n2%z; r13z = n3%z - n1%z; r12z = n2%z - n1%z
#endif
              select case (direct_algo)
              case (2_i32)
                k1 = merge(real(n1%w, dp), real(n1%v1, dp), cfg_d1 == FC_NDATA)
                g2r = real(n2%v1, dp); g2i = real(n2%v2, dp)
                g3r = real(n3%v1, dp); g3i = real(n3%v2, dp)
                call fc_project3_centroid_2(coord_eff, cfg_d2, cfg_d3, &
                    n1%x, n1%y, n1%z, n2%x, n2%y, n2%z, n3%x, n3%y, n3%z, &
                    r12x, r12y, r12z, r13x, r13y, r13z, g2r, g2i, g3r, g3i)
                call fc_both_complex_prod(g2r, g2i, g3r, g3i, p_r, p_i, cp_r, cp_i)
                acc%zeta(kb, 1) = acc%zeta(kb, 1) + k1 * p_r
                acc%zeta(kb, 2) = acc%zeta(kb, 2) + k1 * p_i
                acc%zeta(kb, 3) = acc%zeta(kb, 3) + k1 * cp_r
                acc%zeta(kb, 4) = acc%zeta(kb, 4) + k1 * cp_i
              case (3_i32)
                g3r = real(n3%v1, dp); g3i = real(n3%v2, dp)
                call fc_project3_centroid_1(coord_eff, cfg_d3, &
                    n1%x, n1%y, n1%z, n2%x, n2%y, n2%z, n3%x, n3%y, n3%z, &
                    r12x, r12y, r12z, r13x, r13y, r13z, g3r, g3i)
                k1 = merge(real(n1%w, dp), real(n1%v1, dp), cfg_d1 == FC_NDATA) * &
                     merge(real(n2%w, dp), real(n2%v1, dp), cfg_d2 == FC_NDATA)
                acc%zeta(kb, 1) = acc%zeta(kb, 1) + k1 * g3r
                acc%zeta(kb, 2) = acc%zeta(kb, 2) + k1 * g3i
              case (13_i32)
                g2r = real(n2%v1, dp); g2i = real(n2%v2, dp)
                call fc_project3_centroid_1(coord_eff, cfg_d2, &
                    n3%x, n3%y, n3%z, n1%x, n1%y, n1%z, n2%x, n2%y, n2%z, &
                    -r13x, -r13y, -r13z, -r23x, -r23y, -r23z, g2r, g2i)
                k1 = merge(real(n1%w, dp), real(n1%v1, dp), cfg_d1 == FC_NDATA) * &
                     merge(real(n3%w, dp), real(n3%v1, dp), cfg_d3 == FC_NDATA)
                acc%zeta(kb, 1) = acc%zeta(kb, 1) + k1 * g2r
                acc%zeta(kb, 2) = acc%zeta(kb, 2) + k1 * g2i
              case (4_i32)
                g1r = real(n1%v1, dp); g1i = real(n1%v2, dp)
                call fc_project3_centroid_1(coord_eff, cfg_d1, &
                    n2%x, n2%y, n2%z, n3%x, n3%y, n3%z, n1%x, n1%y, n1%z, &
                    r23x, r23y, r23z, -r12x, -r12y, -r12z, g1r, g1i)
                k2 = merge(real(n2%w, dp), real(n2%v1, dp), cfg_d2 == FC_NDATA) * &
                     merge(real(n3%w, dp), real(n3%v1, dp), cfg_d3 == FC_NDATA)
                acc%zeta(kb, 1) = acc%zeta(kb, 1) + g1r * k2
                acc%zeta(kb, 2) = acc%zeta(kb, 2) + g1i * k2
              case (5_i32)
                g1r = real(n1%v1, dp); g1i = real(n1%v2, dp)
                g2r = real(n2%v1, dp); g2i = real(n2%v2, dp)
                g3r = real(n3%v1, dp); g3i = real(n3%v2, dp)
#if FC_SPEC3_MC == 0
                if (all_gdata) then
                  p2x = n1%x + r12x; p2y = n1%y + r12y
                  p3x = n1%x + r13x; p3y = n1%y + r13y
                  cenx = (n1%x + p2x + p3x) / 3.0_dp
                  ceny = (n1%y + p2y + p3y) / 3.0_dp
                  rx_p = cenx - n1%x; ry_p = ceny - n1%y
                  n2_p = rx_p*rx_p + ry_p*ry_p; if (n2_p <= 0.0_dp) n2_p = 1.0_dp
                  er_p = (rx_p*rx_p - ry_p*ry_p) / n2_p; ei_p = -(2.0_dp * rx_p * ry_p) / n2_p
                  nr_p = g1r * er_p - g1i * ei_p; ni_p = g1r * ei_p + g1i * er_p; g1r = nr_p; g1i = ni_p
                  rx_p = cenx - p2x; ry_p = ceny - p2y
                  n2_p = rx_p*rx_p + ry_p*ry_p; if (n2_p <= 0.0_dp) n2_p = 1.0_dp
                  er_p = (rx_p*rx_p - ry_p*ry_p) / n2_p; ei_p = -(2.0_dp * rx_p * ry_p) / n2_p
                  nr_p = g2r * er_p - g2i * ei_p; ni_p = g2r * ei_p + g2i * er_p; g2r = nr_p; g2i = ni_p
                  rx_p = cenx - p3x; ry_p = ceny - p3y
                  n2_p = rx_p*rx_p + ry_p*ry_p; if (n2_p <= 0.0_dp) n2_p = 1.0_dp
                  er_p = (rx_p*rx_p - ry_p*ry_p) / n2_p; ei_p = -(2.0_dp * rx_p * ry_p) / n2_p
                  nr_p = g3r * er_p - g3i * ei_p; ni_p = g3r * ei_p + g3i * er_p; g3r = nr_p; g3i = ni_p
                else
                  call fc_project3_centroid_3(coord_eff, cfg_d1, cfg_d2, cfg_d3, &
                      n1%x, n1%y, n1%z, n2%x, n2%y, n2%z, n3%x, n3%y, n3%z, &
                      r12x, r12y, r12z, r13x, r13y, r13z, g1r, g1i, g2r, g2i, g3r, g3i)
                end if
#elif FC_SPEC3_MC == 2
                if (all_gdata) then
                  cenx = (n1%x + n2%x + n3%x) / 3.0_dp
                  ceny = (n1%y + n2%y + n3%y) / 3.0_dp
                  cenz = (n1%z + n2%z + n3%z) / 3.0_dp
                  norm_c = fc_sqrt(cenx*cenx + ceny*ceny + cenz*cenz)
                  if (norm_c > 0.0_dp) then
                    cenx = cenx / norm_c; ceny = ceny / norm_c; cenz = cenz / norm_c
                  end if
                  ds_c = (cenx-n1%x)*(cenx-n1%x) + (ceny-n1%y)*(ceny-n1%y) + (cenz-n1%z)*(cenz-n1%z)
                  cosA_c = (cenz - n1%z) + 0.5_dp * n1%z * ds_c; sinA_c = ceny * n1%x - cenx * n1%y
                  rx_p = sinA_c; ry_p = -cosA_c
                  n2_p = rx_p*rx_p + ry_p*ry_p; if (n2_p <= 0.0_dp) n2_p = 1.0_dp
                  er_p = (rx_p*rx_p - ry_p*ry_p) / n2_p; ei_p = -(2.0_dp * rx_p * ry_p) / n2_p
                  nr_p = g1r * er_p - g1i * ei_p; ni_p = g1r * ei_p + g1i * er_p; g1r = nr_p; g1i = ni_p
                  ds_c = (cenx-n2%x)*(cenx-n2%x) + (ceny-n2%y)*(ceny-n2%y) + (cenz-n2%z)*(cenz-n2%z)
                  cosA_c = (cenz - n2%z) + 0.5_dp * n2%z * ds_c; sinA_c = ceny * n2%x - cenx * n2%y
                  rx_p = sinA_c; ry_p = -cosA_c
                  n2_p = rx_p*rx_p + ry_p*ry_p; if (n2_p <= 0.0_dp) n2_p = 1.0_dp
                  er_p = (rx_p*rx_p - ry_p*ry_p) / n2_p; ei_p = -(2.0_dp * rx_p * ry_p) / n2_p
                  nr_p = g2r * er_p - g2i * ei_p; ni_p = g2r * ei_p + g2i * er_p; g2r = nr_p; g2i = ni_p
                  ds_c = (cenx-n3%x)*(cenx-n3%x) + (ceny-n3%y)*(ceny-n3%y) + (cenz-n3%z)*(cenz-n3%z)
                  cosA_c = (cenz - n3%z) + 0.5_dp * n3%z * ds_c; sinA_c = ceny * n3%x - cenx * n3%y
                  rx_p = sinA_c; ry_p = -cosA_c
                  n2_p = rx_p*rx_p + ry_p*ry_p; if (n2_p <= 0.0_dp) n2_p = 1.0_dp
                  er_p = (rx_p*rx_p - ry_p*ry_p) / n2_p; ei_p = -(2.0_dp * rx_p * ry_p) / n2_p
                  nr_p = g3r * er_p - g3i * ei_p; ni_p = g3r * ei_p + g3i * er_p; g3r = nr_p; g3i = ni_p
                else
                  call fc_project3_centroid_3(coord_eff, cfg_d1, cfg_d2, cfg_d3, &
                      n1%x, n1%y, n1%z, n2%x, n2%y, n2%z, n3%x, n3%y, n3%z, &
                      r12x, r12y, r12z, r13x, r13y, r13z, g1r, g1i, g2r, g2i, g3r, g3i)
                end if
#else
                call fc_project3_centroid_3(coord_eff, cfg_d1, cfg_d2, cfg_d3, &
                    n1%x, n1%y, n1%z, n2%x, n2%y, n2%z, n3%x, n3%y, n3%z, &
                    r12x, r12y, r12z, r13x, r13y, r13z, g1r, g1i, g2r, g2i, g3r, g3i)
#endif
                call fc_both_complex_prod(g1r, g1i, g2r, g2i, g1g2r, g1g2i, g1cg2r, g1cg2i)
                call fc_both_complex_prod(g3r, g3i, g1g2r, g1g2i, gam0r, gam0i, gam3r, gam3i)
                call fc_both_complex_prod(g1cg2r, g1cg2i, g3r, g3i, gam1r, gam1i, gam2r, gam2i)
                acc%zeta(kb, 1) = acc%zeta(kb, 1) + gam0r
                acc%zeta(kb, 2) = acc%zeta(kb, 2) + gam0i
                acc%zeta(kb, 3) = acc%zeta(kb, 3) + gam1r
                acc%zeta(kb, 4) = acc%zeta(kb, 4) + gam1i
                acc%zeta(kb, 5) = acc%zeta(kb, 5) + gam2r
                acc%zeta(kb, 6) = acc%zeta(kb, 6) + gam2i
                acc%zeta(kb, 7) = acc%zeta(kb, 7) + gam3r
                acc%zeta(kb, 8) = acc%zeta(kb, 8) + gam3i
              case (6_i32)
                g1r = real(n1%v1, dp); g1i = real(n1%v2, dp)
                g3r = real(n3%v1, dp); g3i = real(n3%v2, dp)
                call fc_project3_centroid_2(coord_eff, cfg_d3, cfg_d1, &
                    n2%x, n2%y, n2%z, n3%x, n3%y, n3%z, n1%x, n1%y, n1%z, &
                    r23x, r23y, r23z, -r12x, -r12y, -r12z, g3r, g3i, g1r, g1i)
                k2 = merge(real(n2%w, dp), real(n2%v1, dp), cfg_d2 == FC_NDATA)
                call fc_both_complex_prod(g1r, g1i, g3r, g3i, p_r, p_i, cp_r, cp_i)
                acc%zeta(kb, 1) = acc%zeta(kb, 1) + k2 * p_r
                acc%zeta(kb, 2) = acc%zeta(kb, 2) + k2 * p_i
                acc%zeta(kb, 3) = acc%zeta(kb, 3) + k2 * cp_r
                acc%zeta(kb, 4) = acc%zeta(kb, 4) + k2 * cp_i
              case (16_i32)
                g1r = real(n1%v1, dp); g1i = real(n1%v2, dp)
                g2r = real(n2%v1, dp); g2i = real(n2%v2, dp)
                call fc_project3_centroid_2(coord_eff, cfg_d1, cfg_d2, &
                    n3%x, n3%y, n3%z, n1%x, n1%y, n1%z, n2%x, n2%y, n2%z, &
                    -r13x, -r13y, -r13z, -r23x, -r23y, -r23z, g1r, g1i, g2r, g2i)
                k3 = merge(real(n3%w, dp), real(n3%v1, dp), cfg_d3 == FC_NDATA)
                call fc_both_complex_prod(g1r, g1i, g2r, g2i, p_r, p_i, cp_r, cp_i)
                acc%zeta(kb, 1) = acc%zeta(kb, 1) + k3 * p_r
                acc%zeta(kb, 2) = acc%zeta(kb, 2) + k3 * p_i
                acc%zeta(kb, 3) = acc%zeta(kb, 3) + k3 * cp_r
                acc%zeta(kb, 4) = acc%zeta(kb, 4) + k3 * cp_i
              end select
            end if
          end if
          cycle
        end if

        if (stk_top > MAX_STK - 8_i32) then
          call fallback_tri111(cfg, fA, fB, fC, fid1, fid2, fid3, u1, u2, u3, &
              oc, coord_eff, metric_eff, d1sq, d2sq, d3sq, .true., acc)
          cycle
        end if

        tag = oc + ishft(fid1, 3) + ishft(fid2, 5) + ishft(fid3, 7)
        if (split3) then
          l3 = n3%left; r3 = n3%right
          if (split2) then
            l2 = n2%left; r2 = n2%right
            if (split1) then
              l1 = n1%left; r1 = n1%right
              stk_top = stk_top + 1_i32; stk_u1(stk_top) = r1; stk_u2(stk_top) = r2; stk_u3(stk_top) = r3
              stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
              stk_top = stk_top + 1_i32; stk_u1(stk_top) = r1; stk_u2(stk_top) = r2; stk_u3(stk_top) = l3
              stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
              stk_top = stk_top + 1_i32; stk_u1(stk_top) = r1; stk_u2(stk_top) = l2; stk_u3(stk_top) = r3
              stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
              stk_top = stk_top + 1_i32; stk_u1(stk_top) = r1; stk_u2(stk_top) = l2; stk_u3(stk_top) = l3
              stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
              stk_top = stk_top + 1_i32; stk_u1(stk_top) = l1; stk_u2(stk_top) = r2; stk_u3(stk_top) = r3
              stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
              stk_top = stk_top + 1_i32; stk_u1(stk_top) = l1; stk_u2(stk_top) = r2; stk_u3(stk_top) = l3
              stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
              stk_top = stk_top + 1_i32; stk_u1(stk_top) = l1; stk_u2(stk_top) = l2; stk_u3(stk_top) = r3
              stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
              stk_top = stk_top + 1_i32; stk_u1(stk_top) = l1; stk_u2(stk_top) = l2; stk_u3(stk_top) = l3
              stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
            else
              stk_top = stk_top + 1_i32; stk_u1(stk_top) = u1; stk_u2(stk_top) = r2; stk_u3(stk_top) = r3
              stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
              stk_top = stk_top + 1_i32; stk_u1(stk_top) = u1; stk_u2(stk_top) = r2; stk_u3(stk_top) = l3
              stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
              stk_top = stk_top + 1_i32; stk_u1(stk_top) = u1; stk_u2(stk_top) = l2; stk_u3(stk_top) = r3
              stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
              stk_top = stk_top + 1_i32; stk_u1(stk_top) = u1; stk_u2(stk_top) = l2; stk_u3(stk_top) = l3
              stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
            end if
          else if (split1) then
            l1 = n1%left; r1 = n1%right
            stk_top = stk_top + 1_i32; stk_u1(stk_top) = r1; stk_u2(stk_top) = u2; stk_u3(stk_top) = r3
            stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
            stk_top = stk_top + 1_i32; stk_u1(stk_top) = r1; stk_u2(stk_top) = u2; stk_u3(stk_top) = l3
            stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
            stk_top = stk_top + 1_i32; stk_u1(stk_top) = l1; stk_u2(stk_top) = u2; stk_u3(stk_top) = r3
            stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
            stk_top = stk_top + 1_i32; stk_u1(stk_top) = l1; stk_u2(stk_top) = u2; stk_u3(stk_top) = l3
            stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
          else
            stk_top = stk_top + 1_i32; stk_u1(stk_top) = u1; stk_u2(stk_top) = u2; stk_u3(stk_top) = r3
            stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = d3sq; stk_tag(stk_top) = tag
            stk_top = stk_top + 1_i32; stk_u1(stk_top) = u1; stk_u2(stk_top) = u2; stk_u3(stk_top) = l3
            stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = d3sq; stk_tag(stk_top) = tag
          end if
        else if (split2) then
          l2 = n2%left; r2 = n2%right
          if (split1) then
            l1 = n1%left; r1 = n1%right
            stk_top = stk_top + 1_i32; stk_u1(stk_top) = r1; stk_u2(stk_top) = r2; stk_u3(stk_top) = u3
            stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
            stk_top = stk_top + 1_i32; stk_u1(stk_top) = r1; stk_u2(stk_top) = l2; stk_u3(stk_top) = u3
            stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
            stk_top = stk_top + 1_i32; stk_u1(stk_top) = l1; stk_u2(stk_top) = r2; stk_u3(stk_top) = u3
            stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
            stk_top = stk_top + 1_i32; stk_u1(stk_top) = l1; stk_u2(stk_top) = l2; stk_u3(stk_top) = u3
            stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
          else
            stk_top = stk_top + 1_i32; stk_u1(stk_top) = u1; stk_u2(stk_top) = r2; stk_u3(stk_top) = u3
            stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = d2sq; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
            stk_top = stk_top + 1_i32; stk_u1(stk_top) = u1; stk_u2(stk_top) = l2; stk_u3(stk_top) = u3
            stk_d1(stk_top) = 0.0_dp; stk_d2(stk_top) = d2sq; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
          end if
        else
          l1 = n1%left; r1 = n1%right
          stk_top = stk_top + 1_i32; stk_u1(stk_top) = r1; stk_u2(stk_top) = u2; stk_u3(stk_top) = u3
          stk_d1(stk_top) = d1sq; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
          stk_top = stk_top + 1_i32; stk_u1(stk_top) = l1; stk_u2(stk_top) = u2; stk_u3(stk_top) = u3
          stk_d1(stk_top) = d1sq; stk_d2(stk_top) = 0.0_dp; stk_d3(stk_top) = 0.0_dp; stk_tag(stk_top) = tag
        end if
      end do
    end do
  end subroutine FC_SPEC3_P111_LOOP

  subroutine FC_SPEC3_P111_ONE(cfg, f1, f2, f3, nodes1, nodes2, nodes3, u1, u2, u3, ocode, coord, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1, f2, f3
    type(fc_node_t), intent(in) :: nodes1(*), nodes2(*), nodes3(*)
    integer(i64), intent(in) :: u1, u2, u3
    integer(i32), intent(in) :: ocode, coord
    type(fc_corr3_accum_t), intent(inout) :: acc
    integer(i64) :: dummy(1)
    dummy(1) = u3
    call FC_SPEC3_P111_LOOP(cfg, f1, f2, f3, nodes1, nodes2, nodes3, &
        u1, u2, u3, dummy, 1_i64, 1_i64, 0_i32, ocode, coord, acc)
  end subroutine FC_SPEC3_P111_ONE

  recursive subroutine FC_SPEC3_P12(cfg, f1, f2, nodes1, nodes2, u1, u2, ocode, coord, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1, f2
    type(fc_node_t), intent(in) :: nodes1(*), nodes2(*)
    integer(i64), intent(in) :: u1, u2
    integer(i32), intent(in) :: ocode, coord
    type(fc_corr3_accum_t), intent(inout) :: acc

    type(fc_node_t) :: n1, n2
    real(dp) :: s1, s2, rsq, s1ps2, dx, dy, d_tmp
#if FC_SPEC3_MC != 0
    real(dp) :: dz
#endif
#if FC_SPEC3_MC == 2
    real(dp) :: theta
#endif
#if FC_SPEC3_BIN == 0
    real(dp) :: t
#else
    real(dp) :: h, cosphi
#endif

    n1 = nodes1(u1); n2 = nodes2(u2)
    if (n1%w == 0.0_sp .or. n2%w == 0.0_sp) return
    s2 = real(n2%size, dp)
    if (s2 == 0.0_dp .or. s2 < cfg%halfminsep * cfg%minu) return

    s1 = real(n1%size, dp)
    dx = n2%x - n1%x; dy = n2%y - n1%y
#if FC_SPEC3_MC == 0
    rsq = dx*dx + dy*dy
#elif FC_SPEC3_MC == 1
    dz = n2%z - n1%z; rsq = dx*dx + dy*dy + dz*dz
#else
    dz = n2%z - n1%z
    theta = 2.0_dp * fc_asin(fc_sqrt(dx*dx + dy*dy + dz*dz) / 2.0_dp); rsq = theta * theta
#endif
    s1ps2 = s1 + s2

    d_tmp = cfg%minsep - s1ps2
    if (rsq < cfg%minsepsq .and. s1ps2 < cfg%minsep .and. rsq < d_tmp * d_tmp) return
    d_tmp = cfg%maxsep + s1ps2
    if (rsq >= cfg%maxsepsq .and. rsq >= d_tmp * d_tmp) return

#if FC_SPEC3_BIN == 0
    t = 2.0_dp * s2 + cfg%minu * s1ps2
    if (rsq > s1ps2 * s1ps2 .and. cfg%minusq * rsq > t * t) return
#else
    if (cfg%maxv < 1.0_dp .and. (ocode /= 0_i32 .or. s2 < cfg%halfminsep) .and. (s1 * s1 < rsq)) then
      h = fc_sqrt(rsq) - s1
      cosphi = 1.0_dp - 2.0_dp * (s2 / h) * (s2 / h)
      if (cosphi > cfg%maxv) return
    end if
#endif

    if (s1 > s2) then
      call FC_SPEC3_P12(cfg, f1, f2, nodes1, nodes2, n1%left,  n2%left,  ocode, coord, acc)
      call FC_SPEC3_P12(cfg, f1, f2, nodes1, nodes2, n1%left,  n2%right, ocode, coord, acc)
      call FC_SPEC3_P12(cfg, f1, f2, nodes1, nodes2, n1%right, n2%left,  ocode, coord, acc)
      call FC_SPEC3_P12(cfg, f1, f2, nodes1, nodes2, n1%right, n2%right, ocode, coord, acc)
      call FC_SPEC3_P111_ONE(cfg, f1, f2, f2, nodes1, nodes2, nodes2, n1%left,  n2%left, n2%right, ocode, coord, acc)
      call FC_SPEC3_P111_ONE(cfg, f1, f2, f2, nodes1, nodes2, nodes2, n1%right, n2%left, n2%right, ocode, coord, acc)
    else
      call FC_SPEC3_P12(cfg, f1, f2, nodes1, nodes2, u1, n2%left,  ocode, coord, acc)
      call FC_SPEC3_P12(cfg, f1, f2, nodes1, nodes2, u1, n2%right, ocode, coord, acc)
      call FC_SPEC3_P111_ONE(cfg, f1, f2, f2, nodes1, nodes2, nodes2, u1, n2%left, n2%right, ocode, coord, acc)
    end if
  end subroutine FC_SPEC3_P12

  recursive subroutine FC_SPEC3_P21(cfg, f1, f2, nodes1, nodes2, u1, u2, ocode, coord, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1, f2
    type(fc_node_t), intent(in) :: nodes1(*), nodes2(*)
    integer(i64), intent(in) :: u1, u2
    integer(i32), intent(in) :: ocode, coord
    type(fc_corr3_accum_t), intent(inout) :: acc

    type(fc_node_t) :: n1, n2
    real(dp) :: s1, s2, rsq, s1ps2, dx, dy, d_tmp
#if FC_SPEC3_MC != 0
    real(dp) :: dz
#endif
#if FC_SPEC3_MC == 2
    real(dp) :: theta
#endif
#if FC_SPEC3_BIN == 0
    real(dp) :: t
#else
    real(dp) :: h, cosphi
#endif

    n1 = nodes1(u1); n2 = nodes2(u2)
    if (n1%w == 0.0_sp .or. n2%w == 0.0_sp) return
    s1 = real(n1%size, dp)
    if (s1 == 0.0_dp .or. s1 < cfg%halfminsep * cfg%minu) return

    s2 = real(n2%size, dp)
    dx = n2%x - n1%x; dy = n2%y - n1%y
#if FC_SPEC3_MC == 0
    rsq = dx*dx + dy*dy
#elif FC_SPEC3_MC == 1
    dz = n2%z - n1%z; rsq = dx*dx + dy*dy + dz*dz
#else
    dz = n2%z - n1%z
    theta = 2.0_dp * fc_asin(fc_sqrt(dx*dx + dy*dy + dz*dz) / 2.0_dp); rsq = theta * theta
#endif
    s1ps2 = s1 + s2

    d_tmp = cfg%minsep - s1ps2
    if (rsq < cfg%minsepsq .and. s1ps2 < cfg%minsep .and. rsq < d_tmp * d_tmp) return
    d_tmp = cfg%maxsep + s1ps2
    if (rsq >= cfg%maxsepsq .and. rsq >= d_tmp * d_tmp) return

#if FC_SPEC3_BIN == 0
    t = 2.0_dp * s1 + cfg%minu * s1ps2
    if (rsq > s1ps2 * s1ps2 .and. cfg%minusq * rsq > t * t) return
#else
    if (cfg%maxv < 1.0_dp .and. (ocode /= 0_i32 .or. s1 < cfg%halfminsep) .and. (s2 * s2 < rsq)) then
      h = fc_sqrt(rsq) - s2
      cosphi = 1.0_dp - 2.0_dp * (s1 / h) * (s1 / h)
      if (cosphi > cfg%maxv) return
    end if
#endif

    if (s2 > s1) then
      call FC_SPEC3_P21(cfg, f1, f2, nodes1, nodes2, n1%left,  n2%left,  ocode, coord, acc)
      call FC_SPEC3_P21(cfg, f1, f2, nodes1, nodes2, n1%left,  n2%right, ocode, coord, acc)
      call FC_SPEC3_P21(cfg, f1, f2, nodes1, nodes2, n1%right, n2%left,  ocode, coord, acc)
      call FC_SPEC3_P21(cfg, f1, f2, nodes1, nodes2, n1%right, n2%right, ocode, coord, acc)
      call FC_SPEC3_P111_ONE(cfg, f1, f1, f2, nodes1, nodes1, nodes2, n1%left, n1%right, n2%left,  ocode, coord, acc)
      call FC_SPEC3_P111_ONE(cfg, f1, f1, f2, nodes1, nodes1, nodes2, n1%left, n1%right, n2%right, ocode, coord, acc)
    else
      call FC_SPEC3_P21(cfg, f1, f2, nodes1, nodes2, n1%left,  u2, ocode, coord, acc)
      call FC_SPEC3_P21(cfg, f1, f2, nodes1, nodes2, n1%right, u2, ocode, coord, acc)
      call FC_SPEC3_P111_ONE(cfg, f1, f1, f2, nodes1, nodes1, nodes2, n1%left, n1%right, u2, ocode, coord, acc)
    end if
  end subroutine FC_SPEC3_P21

  recursive subroutine FC_SPEC3_P3(cfg, f1, nodes1, u1, coord, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1
    type(fc_node_t), intent(in) :: nodes1(*)
    integer(i64), intent(in) :: u1
    integer(i32), intent(in) :: coord
    type(fc_corr3_accum_t), intent(inout) :: acc
    type(fc_node_t) :: n1

    n1 = nodes1(u1)
    if (n1%w == 0.0_sp) return
    if (real(n1%size, dp) < cfg%halfminsep) return

    call FC_SPEC3_P3(cfg, f1, nodes1, n1%left,  coord, acc)
    call FC_SPEC3_P3(cfg, f1, nodes1, n1%right, coord, acc)
    call FC_SPEC3_P12(cfg, f1, f1, nodes1, nodes1, n1%left,  n1%right, 0_i32, coord, acc)
    call FC_SPEC3_P12(cfg, f1, f1, nodes1, nodes1, n1%right, n1%left,  0_i32, coord, acc)
  end subroutine FC_SPEC3_P3
