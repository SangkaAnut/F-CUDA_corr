! 3-point binning resolution, finalization, toSAS + phase rotation, NNN zeta,
! Map3 (JBJ/SKL), and C ABI bindings for standalone fcorr3 CLI.
module fc_estimators3
  use iso_c_binding, only: c_int32_t, c_double, c_ptr, c_loc
  use fc_kinds, only: dp, i32, i64, FC_PI, FC_TWOPI, FC_IOTA, &
                      FC_SPHERE, FC_EUCLIDEAN, FC_LOGRUV, FC_LOGSAS, FC_LOGMULTIPOLE, &
                      FC_NDATA, FC_KDATA, fc_datatype_spin
  use fc_config, only: fc_cli_cfg_t
  use fc_estimators, only: angle_unit_to_rad
  implicit none

  type :: fc_binning3_t
    integer(i32) :: bin_type = FC_LOGSAS
    integer(i32) :: nbins_1d = 0_i32
    integer(i32) :: nu = 0_i32
    integer(i32) :: nv = 0_i32
    integer(i32) :: nvbins_half = 0_i32
    integer(i32) :: max_n = 0_i32
    integer(i32) :: total_bins = 0_i32
    real(dp) :: min_sep = 0.0_dp, max_sep = 0.0_dp, bin_size = 0.0_dp
    real(dp) :: sep_units_rad = 1.0_dp, log_sep_units = 0.0_dp
    real(dp) :: rad_min_sep = 0.0_dp, rad_max_sep = 0.0_dp, rad_bin_size = 0.0_dp
    real(dp) :: min_u = 0.0_dp, max_u = 0.0_dp, ubin_size = 0.0_dp
    real(dp) :: min_v = 0.0_dp, max_v = 0.0_dp, vbin_size = 0.0_dp
    real(dp) :: phi_units_rad = 1.0_dp
    real(dp) :: bin_slop = 1.0_dp, angle_slop = 0.1_dp
    real(dp) :: b = 0.0_dp, bu = 0.0_dp, bv = 0.0_dp, a = 0.0_dp
    real(dp), allocatable :: rnom1d(:), logr1d(:), u1d(:), v1d(:), phi1d(:)
    integer(i32), allocatable :: n1d(:)
  end type fc_binning3_t

  type :: fc_corr3_res_t
    integer(i32) :: bin_type = FC_LOGSAS
    integer(i32) :: nbins = 0_i32
    integer(i32) :: nz = 0_i32
    real(dp) :: tot = 0.0_dp
    real(dp) :: var_num = 0.0_dp
    real(dp), allocatable :: z0(:), z1(:), z2(:), z3(:), z4(:), z5(:), z6(:), z7(:)
    real(dp), allocatable :: meand1(:), meanlogd1(:), meand2(:), meanlogd2(:)
    real(dp), allocatable :: meand3(:), meanlogd3(:), meanu(:), meanv(:)
    real(dp), allocatable :: weightr(:), weighti(:), ntri(:)
    real(dp), allocatable :: varzeta(:,:)
    real(dp), allocatable :: zeta(:), sigma_zeta(:), rrr_w(:), drr_w(:), rdd_w(:)
    logical :: has_zeta = .false.
  end type fc_corr3_res_t

  interface
    function c_fc_corr3_process_auto(dtype, bin_type, minsep, maxsep, nbins, binsize, b, a, &
                                     minu, maxu, nubins, ubinsize, bu, &
                                     minv, maxv, nvbins, vbinsize, bv, &
                                     minrpar, maxrpar, xp, yp, zp, &
                                     field_handle, metric, quick, &
                                     z0_p, z1_p, z2_p, z3_p, z4_p, z5_p, z6_p, z7_p, &
                                     md1_p, mld1_p, md2_p, mld2_p, md3_p, mld3_p, &
                                     mu_p, mv_p, w_p, wi_p, nt_p) result(rc) &
        bind(C, name='fc_corr3_process_auto')
      import :: c_int32_t, c_double, c_ptr
      integer(c_int32_t), value :: dtype, bin_type, nbins, nubins, nvbins
      integer(c_int32_t), value :: field_handle, metric, quick
      real(c_double), value :: minsep, maxsep, binsize, b, a
      real(c_double), value :: minu, maxu, ubinsize, bu
      real(c_double), value :: minv, maxv, vbinsize, bv
      real(c_double), value :: minrpar, maxrpar, xp, yp, zp
      type(c_ptr), value :: z0_p, z1_p, z2_p, z3_p, z4_p, z5_p, z6_p, z7_p
      type(c_ptr), value :: md1_p, mld1_p, md2_p, mld2_p, md3_p, mld3_p
      type(c_ptr), value :: mu_p, mv_p, w_p, wi_p, nt_p
      integer(c_int32_t) :: rc
    end function

    function c_fc_corr3_process_cross12(dtype1, dtype2, dtype3, bin_type, &
                                        minsep, maxsep, nbins, binsize, b, a, &
                                        minu, maxu, nubins, ubinsize, bu, &
                                        minv, maxv, nvbins, vbinsize, bv, &
                                        minrpar, maxrpar, xp, yp, zp, &
                                        f1_handle, f2_handle, ordered, metric, quick, &
                                        z0_p, z1_p, z2_p, z3_p, z4_p, z5_p, z6_p, z7_p, &
                                        md1_p, mld1_p, md2_p, mld2_p, md3_p, mld3_p, &
                                        mu_p, mv_p, w_p, wi_p, nt_p) result(rc) &
        bind(C, name='fc_corr3_process_cross12')
      import :: c_int32_t, c_double, c_ptr
      integer(c_int32_t), value :: dtype1, dtype2, dtype3, bin_type, nbins, nubins, nvbins
      integer(c_int32_t), value :: f1_handle, f2_handle, ordered, metric, quick
      real(c_double), value :: minsep, maxsep, binsize, b, a
      real(c_double), value :: minu, maxu, ubinsize, bu
      real(c_double), value :: minv, maxv, vbinsize, bv
      real(c_double), value :: minrpar, maxrpar, xp, yp, zp
      type(c_ptr), value :: z0_p, z1_p, z2_p, z3_p, z4_p, z5_p, z6_p, z7_p
      type(c_ptr), value :: md1_p, mld1_p, md2_p, mld2_p, md3_p, mld3_p
      type(c_ptr), value :: mu_p, mv_p, w_p, wi_p, nt_p
      integer(c_int32_t) :: rc
    end function

    function c_fc_corr3_process_cross21(dtype1, dtype2, dtype3, bin_type, &
                                        minsep, maxsep, nbins, binsize, b, a, &
                                        minu, maxu, nubins, ubinsize, bu, &
                                        minv, maxv, nvbins, vbinsize, bv, &
                                        minrpar, maxrpar, xp, yp, zp, &
                                        f1_handle, f2_handle, ordered, metric, quick, &
                                        z0_p, z1_p, z2_p, z3_p, z4_p, z5_p, z6_p, z7_p, &
                                        md1_p, mld1_p, md2_p, mld2_p, md3_p, mld3_p, &
                                        mu_p, mv_p, w_p, wi_p, nt_p) result(rc) &
        bind(C, name='fc_corr3_process_cross21')
      import :: c_int32_t, c_double, c_ptr
      integer(c_int32_t), value :: dtype1, dtype2, dtype3, bin_type, nbins, nubins, nvbins
      integer(c_int32_t), value :: f1_handle, f2_handle, ordered, metric, quick
      real(c_double), value :: minsep, maxsep, binsize, b, a
      real(c_double), value :: minu, maxu, ubinsize, bu
      real(c_double), value :: minv, maxv, vbinsize, bv
      real(c_double), value :: minrpar, maxrpar, xp, yp, zp
      type(c_ptr), value :: z0_p, z1_p, z2_p, z3_p, z4_p, z5_p, z6_p, z7_p
      type(c_ptr), value :: md1_p, mld1_p, md2_p, mld2_p, md3_p, mld3_p
      type(c_ptr), value :: mu_p, mv_p, w_p, wi_p, nt_p
      integer(c_int32_t) :: rc
    end function

    function c_fc_corr3_process_cross(dtype1, dtype2, dtype3, bin_type, &
                                      minsep, maxsep, nbins, binsize, b, a, &
                                      minu, maxu, nubins, ubinsize, bu, &
                                      minv, maxv, nvbins, vbinsize, bv, &
                                      minrpar, maxrpar, xp, yp, zp, &
                                      f1_handle, f2_handle, f3_handle, ordered, metric, quick, &
                                      z0_p, z1_p, z2_p, z3_p, z4_p, z5_p, z6_p, z7_p, &
                                      md1_p, mld1_p, md2_p, mld2_p, md3_p, mld3_p, &
                                      mu_p, mv_p, w_p, wi_p, nt_p) result(rc) &
        bind(C, name='fc_corr3_process_cross')
      import :: c_int32_t, c_double, c_ptr
      integer(c_int32_t), value :: dtype1, dtype2, dtype3, bin_type, nbins, nubins, nvbins
      integer(c_int32_t), value :: f1_handle, f2_handle, f3_handle, ordered, metric, quick
      real(c_double), value :: minsep, maxsep, binsize, b, a
      real(c_double), value :: minu, maxu, ubinsize, bu
      real(c_double), value :: minv, maxv, vbinsize, bv
      real(c_double), value :: minrpar, maxrpar, xp, yp, zp
      type(c_ptr), value :: z0_p, z1_p, z2_p, z3_p, z4_p, z5_p, z6_p, z7_p
      type(c_ptr), value :: md1_p, mld1_p, md2_p, mld2_p, md3_p, mld3_p
      type(c_ptr), value :: mu_p, mv_p, w_p, wi_p, nt_p
      integer(c_int32_t) :: rc
    end function
  end interface

contains

  pure function count_nz3(d1, d2, d3) result(nz)
    integer(i32), intent(in) :: d1, d2, d3
    integer(i32) :: nz, ns
    ns = 0_i32
    if (fc_datatype_spin(d1) > 0_i32) ns = ns + 1_i32
    if (fc_datatype_spin(d2) > 0_i32) ns = ns + 1_i32
    if (fc_datatype_spin(d3) > 0_i32) ns = ns + 1_i32
    if (ns == 3_i32) then
      nz = 4_i32
    else if (ns == 2_i32) then
      nz = 2_i32
    else
      nz = 1_i32
    end if
  end function count_nz3

  subroutine alloc_corr3_res(res, b3, d1, d2, d3)
    type(fc_corr3_res_t), intent(out) :: res
    type(fc_binning3_t), intent(in) :: b3
    integer(i32), intent(in) :: d1, d2, d3
    integer(i32) :: n

    n = b3%total_bins
    res%bin_type = b3%bin_type
    res%nbins = n
    res%nz = count_nz3(d1, d2, d3)
    res%tot = 0.0_dp
    res%var_num = 0.0_dp
    res%has_zeta = .false.
    allocate(res%z0(n), res%z1(n), res%z2(n), res%z3(n), res%z4(n), res%z5(n), res%z6(n), res%z7(n))
    allocate(res%meand1(n), res%meanlogd1(n), res%meand2(n), res%meanlogd2(n))
    allocate(res%meand3(n), res%meanlogd3(n), res%meanu(n), res%meanv(n))
    allocate(res%weightr(n), res%weighti(n), res%ntri(n), res%varzeta(n, 4))
    res%z0 = 0.0_dp; res%z1 = 0.0_dp; res%z2 = 0.0_dp; res%z3 = 0.0_dp
    res%z4 = 0.0_dp; res%z5 = 0.0_dp; res%z6 = 0.0_dp; res%z7 = 0.0_dp
    res%meand1 = 0.0_dp; res%meanlogd1 = 0.0_dp
    res%meand2 = 0.0_dp; res%meanlogd2 = 0.0_dp
    res%meand3 = 0.0_dp; res%meanlogd3 = 0.0_dp
    res%meanu = 0.0_dp; res%meanv = 0.0_dp
    res%weightr = 0.0_dp; res%weighti = 0.0_dp; res%ntri = 0.0_dp
    res%varzeta = 0.0_dp
  end subroutine alloc_corr3_res

  subroutine resolve_binning3(cfg, d1, d2, d3, b3)
    type(fc_cli_cfg_t), intent(in) :: cfg
    integer(i32), intent(in) :: d1, d2, d3
    type(fc_binning3_t), intent(out) :: b3

    real(dp) :: min_s, max_s, bsize, nom_bsize, minu, maxu, du, minv, maxv, dv
    real(dp) :: minphi, maxphi, dphi, vpos
    integer(i32) :: n, i

    b3%bin_type = cfg%bin_type
    b3%sep_units_rad = angle_unit_to_rad(cfg%sep_units)
    b3%log_sep_units = log(b3%sep_units_rad)
    b3%phi_units_rad = angle_unit_to_rad(cfg%phi_units)

    min_s = cfg%min_sep; max_s = cfg%max_sep
    bsize = cfg%bin_size; n = cfg%nbins

    if (.not. cfg%has_nbins) then
      n = int(ceiling(log(max_s / min_s) / bsize), i32)
      bsize = log(max_s / min_s) / real(n, dp)
      nom_bsize = cfg%bin_size
    else if (.not. cfg%has_bin_size) then
      bsize = log(max_s / min_s) / real(n, dp)
      nom_bsize = bsize
    else if (.not. cfg%has_max_sep) then
      max_s = exp(real(n, dp) * bsize) * min_s
      nom_bsize = bsize
    else
      min_s = max_s * exp(-real(n, dp) * bsize)
      nom_bsize = bsize
    end if

    b3%nbins_1d = n
    b3%min_sep = min_s; b3%max_sep = max_s; b3%bin_size = bsize
    b3%rad_min_sep = min_s * b3%sep_units_rad
    b3%rad_max_sep = max_s * b3%sep_units_rad
    b3%rad_bin_size = bsize

    allocate(b3%logr1d(n), b3%rnom1d(n))
    do i = 1_i32, n
      b3%logr1d(i) = real(i - 1_i32, dp) * bsize + log(min_s) + 0.5_dp * bsize
      b3%rnom1d(i) = exp(b3%logr1d(i))
    end do

    if (b3%bin_type == FC_LOGRUV) then
      minu = 0.0_dp; if (cfg%has_min_u) minu = cfg%min_u
      maxu = 1.0_dp; if (cfg%has_max_u) maxu = cfg%max_u
      du = nom_bsize; if (cfg%has_ubin_size) du = cfg%ubin_size
      if (.not. cfg%has_nubins) then
        b3%nu = int(ceiling((maxu - minu - FC_IOTA) / du), i32)
      else
        b3%nu = cfg%nubins
        if (cfg%has_ubin_size) then
          if (.not. cfg%has_min_u) minu = max(maxu - real(b3%nu, dp) * du, 0.0_dp)
          if (.not. cfg%has_max_u) maxu = min(minu + real(b3%nu, dp) * du, 1.0_dp)
        end if
      end if
      du = (maxu - minu) / real(b3%nu, dp)
      b3%min_u = minu; b3%max_u = maxu; b3%ubin_size = du
      allocate(b3%u1d(b3%nu))
      do i = 1_i32, b3%nu
        b3%u1d(i) = minu + (real(i - 1_i32, dp) + 0.5_dp) * du
      end do

      minv = 0.0_dp; if (cfg%has_min_v) minv = cfg%min_v
      maxv = 1.0_dp; if (cfg%has_max_v) maxv = cfg%max_v
      dv = nom_bsize; if (cfg%has_vbin_size) dv = cfg%vbin_size
      if (.not. cfg%has_nvbins) then
        b3%nvbins_half = int(ceiling((maxv - minv - FC_IOTA) / dv), i32)
      else
        b3%nvbins_half = cfg%nvbins
        if (cfg%has_vbin_size) then
          if (.not. cfg%has_max_v) then
            maxv = min(minv + real(b3%nvbins_half, dp) * dv, 1.0_dp)
          else
            minv = max(maxv - real(b3%nvbins_half, dp) * dv, -1.0_dp)
          end if
        end if
      end if
      dv = (maxv - minv) / real(b3%nvbins_half, dp)
      b3%min_v = minv; b3%max_v = maxv; b3%vbin_size = dv
      b3%nv = 2_i32 * b3%nvbins_half
      allocate(b3%v1d(b3%nv))
      do i = 1_i32, b3%nvbins_half
        vpos = minv + (real(i - 1_i32, dp) + 0.5_dp) * dv
        b3%v1d(b3%nvbins_half + i) = vpos
        b3%v1d(b3%nvbins_half - i + 1_i32) = -vpos
      end do
      b3%total_bins = n * b3%nu * b3%nv

    else if (b3%bin_type == FC_LOGSAS) then
      minphi = 0.0_dp; if (cfg%has_min_phi) minphi = cfg%min_phi * b3%phi_units_rad
      maxphi = FC_PI; if (cfg%has_max_phi) maxphi = cfg%max_phi * b3%phi_units_rad
      dphi = nom_bsize; if (cfg%has_phi_bin_size) dphi = cfg%phi_bin_size
      if (.not. cfg%has_nphi_bins) then
        b3%nu = int(ceiling((maxphi - minphi - FC_IOTA) / dphi), i32)
      else
        b3%nu = cfg%nphi_bins
        if (cfg%has_phi_bin_size) then
          if (.not. cfg%has_max_phi) then
            maxphi = min(minphi + real(b3%nu, dp) * dphi, FC_PI)
          else
            minphi = max(maxphi - real(b3%nu, dp) * dphi, 0.0_dp)
          end if
        end if
      end if
      dphi = (maxphi - minphi) / real(b3%nu, dp)
      b3%min_u = minphi; b3%max_u = maxphi; b3%ubin_size = dphi
      b3%min_v = 0.0_dp; b3%max_v = 0.0_dp; b3%vbin_size = 0.0_dp; b3%nvbins_half = 0_i32
      b3%nv = b3%nu
      allocate(b3%phi1d(b3%nu))
      do i = 1_i32, b3%nu
        b3%phi1d(i) = minphi + (real(i - 1_i32, dp) + 0.5_dp) * dphi
      end do
      b3%total_bins = n * n * b3%nu

    else ! FC_LOGMULTIPOLE
      b3%max_n = cfg%max_n
      b3%nu = b3%max_n
      b3%nvbins_half = 0_i32
      b3%nv = 2_i32 * b3%max_n + 1_i32
      b3%min_u = 0.0_dp; b3%max_u = 0.0_dp; b3%ubin_size = 0.0_dp
      b3%min_v = 0.0_dp; b3%max_v = 0.0_dp; b3%vbin_size = 0.0_dp
      allocate(b3%n1d(b3%nv))
      do i = 1_i32, b3%nv
        b3%n1d(i) = (i - 1_i32) - b3%max_n
      end do
      b3%total_bins = n * n * b3%nv
    end if

    if (cfg%has_bin_slop .and. cfg%bin_slop >= 0.0_dp) then
      b3%bin_slop = cfg%bin_slop
    else if (bsize <= 0.1_dp) then
      b3%bin_slop = 1.0_dp
    else
      b3%bin_slop = 0.1_dp / bsize
    end if

    if (cfg%has_angle_slop) then
      b3%angle_slop = cfg%angle_slop
    else if (b3%bin_type == FC_LOGMULTIPOLE) then
      b3%angle_slop = FC_PI / real(2_i32 * b3%max_n + 1_i32, dp)
    else if (d1 <= FC_KDATA .and. d2 <= FC_KDATA .and. d3 <= FC_KDATA) then
      b3%angle_slop = 1.0_dp
    else
      b3%angle_slop = 0.1_dp
    end if

    b3%b = bsize * b3%bin_slop
    if (cfg%bin_slop < 0.0_dp) then
      if (b3%bin_type == FC_LOGRUV) then
        b3%bu = min(b3%ubin_size, 0.1_dp)
        b3%bv = min(b3%vbin_size, 0.1_dp)
      else if (b3%bin_type == FC_LOGSAS) then
        b3%bu = min(b3%ubin_size, 0.1_dp)
        b3%bv = 0.0_dp
      else
        b3%bu = 0.0_dp; b3%bv = 0.0_dp
      end if
    else
      if (b3%bin_type == FC_LOGRUV) then
        b3%bu = b3%ubin_size * b3%bin_slop
        b3%bv = b3%vbin_size * b3%bin_slop
      else if (b3%bin_type == FC_LOGSAS) then
        b3%bu = b3%ubin_size * b3%bin_slop
        b3%bv = 0.0_dp
      else
        b3%bu = 0.0_dp; b3%bv = 0.0_dp
      end if
    end if
    b3%a = b3%angle_slop
    if (cfg%brute) then
      b3%b = 0.0_dp; b3%bu = 0.0_dp; b3%bv = 0.0_dp; b3%a = 0.0_dp
    end if
  end subroutine resolve_binning3

  subroutine get_minmax_size3(b3, metric, minsize, maxsize)
    type(fc_binning3_t), intent(in) :: b3
    integer(i32), intent(in) :: metric
    real(dp), intent(out) :: minsize, maxsize
    real(dp) :: b1, b2, ms1, ms2

    if (metric == FC_EUCLIDEAN) then
      if (b3%bin_type == FC_LOGRUV) then
        b1 = min(b3%a, b3%b, b3%bu, b3%bv)
        minsize = b3%rad_min_sep * b3%min_u * b1 / (2.0_dp + 3.0_dp * b1)
        b2 = min(b3%a, b3%b)
        maxsize = 2.0_dp * b3%rad_max_sep * b2
      else if (b3%bin_type == FC_LOGSAS) then
        b1 = min(b3%a, b3%b)
        ms1 = b3%rad_min_sep * b1 / (2.0_dp + 3.0_dp * b1)
        b2 = min(b3%a, b3%bu)
        ms2 = 2.0_dp * b3%rad_min_sep * tan(0.5_dp * b3%min_u) * b2 / (2.0_dp + 3.0_dp * b2)
        minsize = min(ms1, ms2)
        maxsize = b3%rad_max_sep * b1
      else
        b1 = min(b3%a, b3%b)
        minsize = 2.0_dp * b3%rad_min_sep * b1 / (2.0_dp + 3.0_dp * b1)
        maxsize = b3%rad_max_sep * b1
      end if
    else
      minsize = 0.0_dp
      maxsize = 0.0_dp
    end if
  end subroutine get_minmax_size3

  subroutine apply_corr3_units_and_nominals(res, b3, coord, metric)
    type(fc_corr3_res_t), intent(inout) :: res
    type(fc_binning3_t), intent(in) :: b3
    integer(i32), intent(in) :: coord, metric

    integer(i32) :: n1, k, i1, i2, i3, idx0
    real(dp) :: w, cp, d1, d2, d3, u, v, phi

    n1 = b3%nbins_1d
    do k = 1_i32, res%nbins
      w = res%weightr(k)
      if (w /= 0.0_dp) then
        if (b3%bin_type /= FC_LOGMULTIPOLE) then
          res%z0(k) = res%z0(k) / w; res%z1(k) = res%z1(k) / w
          res%z2(k) = res%z2(k) / w; res%z3(k) = res%z3(k) / w
          res%z4(k) = res%z4(k) / w; res%z5(k) = res%z5(k) / w
          res%z6(k) = res%z6(k) / w; res%z7(k) = res%z7(k) / w
          res%meand1(k) = res%meand1(k) / w
          res%meanlogd1(k) = res%meanlogd1(k) / w
          res%meanu(k) = res%meanu(k) / w
        end if
        res%meand2(k) = res%meand2(k) / w
        res%meanlogd2(k) = res%meanlogd2(k) / w
        res%meand3(k) = res%meand3(k) / w
        res%meanlogd3(k) = res%meanlogd3(k) / w
        if (b3%bin_type == FC_LOGRUV) res%meanv(k) = res%meanv(k) / w

        if (coord == FC_SPHERE .and. metric == FC_EUCLIDEAN) then
          if (b3%bin_type == FC_LOGSAS) then
            cp = cos(res%meanu(k)) - 0.25_dp * res%meand2(k) * res%meand3(k)
            cp = cp / sqrt((1.0_dp - 0.25_dp * res%meand2(k)**2) * (1.0_dp - 0.25_dp * res%meand3(k)**2))
            cp = max(-1.0_dp, min(1.0_dp, cp))
            res%meanu(k) = acos(cp)
          end if
          if (b3%bin_type /= FC_LOGMULTIPOLE) then
            res%meand1(k) = 2.0_dp * asin(min(1.0_dp, 0.5_dp * res%meand1(k)))
            res%meanlogd1(k) = log(2.0_dp * asin(min(1.0_dp, 0.5_dp * exp(res%meanlogd1(k)))))
          end if
          res%meand2(k) = 2.0_dp * asin(min(1.0_dp, 0.5_dp * res%meand2(k)))
          res%meanlogd2(k) = log(2.0_dp * asin(min(1.0_dp, 0.5_dp * exp(res%meanlogd2(k)))))
          res%meand3(k) = 2.0_dp * asin(min(1.0_dp, 0.5_dp * res%meand3(k)))
          res%meanlogd3(k) = log(2.0_dp * asin(min(1.0_dp, 0.5_dp * exp(res%meanlogd3(k)))))
        end if

        if (b3%bin_type == FC_LOGSAS) res%meanu(k) = res%meanu(k) / b3%phi_units_rad
        if (b3%bin_type /= FC_LOGMULTIPOLE) then
          res%meand1(k) = res%meand1(k) / b3%sep_units_rad
          res%meanlogd1(k) = res%meanlogd1(k) - b3%log_sep_units
        end if
        res%meand2(k) = res%meand2(k) / b3%sep_units_rad
        res%meanlogd2(k) = res%meanlogd2(k) - b3%log_sep_units
        res%meand3(k) = res%meand3(k) / b3%sep_units_rad
        res%meanlogd3(k) = res%meanlogd3(k) - b3%log_sep_units
      else
        if (b3%bin_type == FC_LOGRUV) then
          i1 = (k - 1_i32) / (b3%nu * b3%nv) + 1_i32
          i2 = mod((k - 1_i32) / b3%nv, b3%nu) + 1_i32
          i3 = mod(k - 1_i32, b3%nv) + 1_i32
          d2 = b3%rnom1d(i1); u = b3%u1d(i2); v = b3%v1d(i3)
          d3 = u * d2; d1 = abs(v) * d3 + d2
          res%meand2(k) = d2; res%meanlogd2(k) = b3%logr1d(i1)
          res%meanu(k) = u; res%meanv(k) = v
          res%meand3(k) = d3; res%meanlogd3(k) = log(d3)
          res%meand1(k) = d1; res%meanlogd1(k) = log(d1)
        else if (b3%bin_type == FC_LOGSAS) then
          i1 = (k - 1_i32) / (n1 * b3%nu) + 1_i32
          i2 = mod((k - 1_i32) / b3%nu, n1) + 1_i32
          i3 = mod(k - 1_i32, b3%nu) + 1_i32
          d2 = b3%rnom1d(i1); d3 = b3%rnom1d(i2); phi = b3%phi1d(i3)
          d1 = sqrt(d2*d2 + d3*d3 - 2.0_dp * d2 * d3 * cos(phi))
          res%meand2(k) = d2; res%meanlogd2(k) = b3%logr1d(i1)
          res%meand3(k) = d3; res%meanlogd3(k) = b3%logr1d(i2)
          res%meanu(k) = phi
          res%meand1(k) = d1; res%meanlogd1(k) = log(d1)
        else
          i1 = (k - 1_i32) / (n1 * b3%nv) + 1_i32
          i2 = mod((k - 1_i32) / b3%nv, n1) + 1_i32
          res%meand2(k) = b3%rnom1d(i1); res%meanlogd2(k) = b3%logr1d(i1)
          res%meand3(k) = b3%rnom1d(i2); res%meanlogd3(k) = b3%logr1d(i2)
          res%meanu(k) = 0.0_dp; res%meand1(k) = 0.0_dp; res%meanlogd1(k) = 0.0_dp
        end if
      end if
    end do

    if (b3%bin_type == FC_LOGMULTIPOLE) then
      do i1 = 1_i32, n1
        do i2 = 1_i32, n1
          idx0 = ((i1 - 1_i32) * n1 + (i2 - 1_i32)) * b3%nv + b3%max_n + 1_i32
          do i3 = 1_i32, b3%nv
            k = ((i1 - 1_i32) * n1 + (i2 - 1_i32)) * b3%nv + i3
            res%ntri(k) = res%ntri(idx0)
            res%meand2(k) = res%meand2(idx0)
            res%meanlogd2(k) = res%meanlogd2(idx0)
            res%meand3(k) = res%meand3(idx0)
            res%meanlogd3(k) = res%meanlogd3(idx0)
          end do
        end do
      end do
    end if
  end subroutine apply_corr3_units_and_nominals

  subroutine compute_varzeta_shot(res, d1, d2, d3, v1, v2, v3)
    type(fc_corr3_res_t), intent(inout) :: res
    integer(i32), intent(in) :: d1, d2, d3
    real(dp), intent(in) :: v1, v2, v3
    integer(i32) :: ng, k, j
    real(dp) :: vnum, wabs

    ng = 0_i32
    if (fc_datatype_spin(d1) == 2_i32) ng = ng + 1_i32
    if (fc_datatype_spin(d2) == 2_i32) ng = ng + 1_i32
    if (fc_datatype_spin(d3) == 2_i32) ng = ng + 1_i32

    vnum = 1.0_dp
    if (d1 /= FC_NDATA) vnum = vnum * v1
    if (d2 /= FC_NDATA) vnum = vnum * v2
    if (d3 /= FC_NDATA) vnum = vnum * v3
    if (d1 == FC_NDATA .and. d2 == FC_NDATA .and. d3 == FC_NDATA) vnum = 0.0_dp
    if (ng >= 2_i32) vnum = vnum * real(2**(ng - 1_i32), dp)
    if (res%bin_type == FC_LOGSAS .or. res%bin_type == FC_LOGMULTIPOLE) vnum = vnum * 2.0_dp
    res%var_num = vnum

    res%varzeta = 0.0_dp
    if (vnum /= 0.0_dp) then
      do k = 1_i32, res%nbins
        wabs = hypot(res%weightr(k), res%weighti(k))
        if (wabs /= 0.0_dp) then
          do j = 1_i32, res%nz
            res%varzeta(k, j) = vnum / wabs
          end do
        end if
      end do
    end if
  end subroutine compute_varzeta_shot

  subroutine finalize_corr3(res, b3, coord, metric, d1, d2, d3, v1, v2, v3)
    type(fc_corr3_res_t), intent(inout) :: res
    type(fc_binning3_t), intent(in) :: b3
    integer(i32), intent(in) :: coord, metric, d1, d2, d3
    real(dp), intent(in) :: v1, v2, v3

    call apply_corr3_units_and_nominals(res, b3, coord, metric)
    call compute_varzeta_shot(res, d1, d2, d3, v1, v2, v3)
  end subroutine finalize_corr3

  subroutine to_sas_corr3(mp_res, b_mp, b_sas, coord, metric, d1, d2, d3, sas_res)
    type(fc_corr3_res_t), intent(in) :: mp_res
    type(fc_binning3_t), intent(in) :: b_mp, b_sas
    integer(i32), intent(in) :: coord, metric, d1, d2, d3
    type(fc_corr3_res_t), intent(out) :: sas_res

    integer(i32) :: n1, nn, np, i2, i3, ip, n_idx, mp_idx, mp0_idx, sas_idx
    integer(i32) :: s1, s2, s3
    real(dp) :: vd2, vd3, phi, denom, ratio, phi_frac, fac, wr, cnp, snp
    complex(dp) :: ep, w_c, zc(4), s_c, t_c, u_c, q1_c, q2_c, q3_c
    complex(dp) :: g1p, g2p, g3p, ph(4)

    call alloc_corr3_res(sas_res, b_sas, d1, d2, d3)
    sas_res%tot = mp_res%tot
    sas_res%var_num = mp_res%var_num

    n1 = b_sas%nbins_1d
    nn = b_mp%nv
    np = b_sas%nu
    phi_frac = (b_sas%max_u - b_sas%min_u) / FC_TWOPI
    fac = b_sas%ubin_size / FC_TWOPI

    s1 = fc_datatype_spin(d1)
    s2 = fc_datatype_spin(d2)
    s3 = fc_datatype_spin(d3)

    do i2 = 1_i32, n1
      do i3 = 1_i32, n1
        mp0_idx = ((i2 - 1_i32) * n1 + (i3 - 1_i32)) * nn + 1_i32
        vd2 = mp_res%meand2(mp0_idx)
        vd3 = mp_res%meand3(mp0_idx)

        denom = 0.0_dp
        do ip = 1_i32, np
          sas_idx = ((i2 - 1_i32) * n1 + (i3 - 1_i32)) * np + ip
          phi = b_sas%phi1d(ip)
          sas_res%meand2(sas_idx) = vd2
          sas_res%meanlogd2(sas_idx) = mp_res%meanlogd2(mp0_idx)
          sas_res%meand3(sas_idx) = vd3
          sas_res%meanlogd3(sas_idx) = mp_res%meanlogd3(mp0_idx)
          sas_res%meanu(sas_idx) = phi / b_sas%phi_units_rad
          sas_res%meand1(sas_idx) = sqrt(vd2*vd2 + vd3*vd3 - 2.0_dp * vd2 * vd3 * cos(phi))
          sas_res%meanlogd1(sas_idx) = log(sas_res%meand1(sas_idx))

          w_c = cmplx(0.0_dp, 0.0_dp, kind=dp)
          zc = cmplx(0.0_dp, 0.0_dp, kind=dp)
          do n_idx = 1_i32, nn
            mp_idx = mp0_idx + n_idx - 1_i32
            cnp = cos(real(b_mp%n1d(n_idx), dp) * phi)
            snp = sin(real(b_mp%n1d(n_idx), dp) * phi)
            ep = cmplx(cnp, snp, kind=dp)
            w_c = w_c + cmplx(mp_res%weightr(mp_idx), mp_res%weighti(mp_idx), kind=dp) * ep
            if (sas_res%nz >= 1_i32) zc(1) = zc(1) + cmplx(mp_res%z0(mp_idx), mp_res%z1(mp_idx), kind=dp) * ep
            if (sas_res%nz >= 2_i32) zc(2) = zc(2) + cmplx(mp_res%z2(mp_idx), mp_res%z3(mp_idx), kind=dp) * ep
            if (sas_res%nz >= 3_i32) then
              zc(3) = zc(3) + cmplx(mp_res%z4(mp_idx), mp_res%z5(mp_idx), kind=dp) * ep
              zc(4) = zc(4) + cmplx(mp_res%z6(mp_idx), mp_res%z7(mp_idx), kind=dp) * ep
            end if
          end do
          wr = real(w_c, kind=dp) * fac
          sas_res%weightr(sas_idx) = wr
          denom = denom + wr

          if (.not. (d1 == FC_NDATA .and. d2 == FC_NDATA .and. d3 == FC_NDATA)) then
            zc(1:sas_res%nz) = zc(1:sas_res%nz) * fac
            if (wr /= 0.0_dp) zc(1:sas_res%nz) = zc(1:sas_res%nz) / wr

            if (s1 > 0_i32 .or. s2 > 0_i32 .or. s3 > 0_i32) then
              s_c = cmplx(vd2, 0.0_dp, kind=dp)
              t_c = vd3 * cmplx(cos(phi), sin(phi), kind=dp)
              u_c = 0.5_dp * (cmplx(1.0_dp, 0.0_dp, kind=dp) + t_c / abs(t_c))
              q1_c = (s_c + t_c) / 3.0_dp
              q2_c = q1_c - t_c
              q3_c = q1_c - s_c
              g1p = cmplx(1.0_dp, 0.0_dp, kind=dp)
              g2p = cmplx(1.0_dp, 0.0_dp, kind=dp)
              g3p = cmplx(1.0_dp, 0.0_dp, kind=dp)
              if (s1 > 0_i32) then
                g1p = (u_c * conjg(q1_c)) ** s1
                if (abs(g1p) > 0.0_dp) g1p = g1p / abs(g1p)
              end if
              if (s2 > 0_i32) then
                g2p = (t_c * conjg(q2_c)) ** s2
                if (abs(g2p) > 0.0_dp) g2p = g2p / abs(g2p)
              end if
              if (s3 > 0_i32) then
                g3p = (s_c * conjg(q3_c)) ** s3
                if (abs(g3p) > 0.0_dp) g3p = g3p / abs(g3p)
              end if
              ph(1) = g1p * g2p * g3p
              if (sas_res%nz == 4_i32) then
                ph(2) = conjg(g1p) * g2p * g3p
                ph(3) = g1p * conjg(g2p) * g3p
                ph(4) = g1p * g2p * conjg(g3p)
              else if (sas_res%nz == 2_i32) then
                if (s1 == 0_i32) then
                  ph(2) = conjg(g2p) * g3p
                else
                  ph(2) = conjg(g1p) * g2p * g3p
                end if
              end if
              zc(1:sas_res%nz) = zc(1:sas_res%nz) * ph(1:sas_res%nz)
            end if

            if (sas_res%nz >= 1_i32) then
              sas_res%z0(sas_idx) = real(zc(1), kind=dp)
              sas_res%z1(sas_idx) = aimag(zc(1))
            end if
            if (sas_res%nz >= 2_i32) then
              sas_res%z2(sas_idx) = real(zc(2), kind=dp)
              sas_res%z3(sas_idx) = aimag(zc(2))
            end if
            if (sas_res%nz >= 3_i32) then
              sas_res%z4(sas_idx) = real(zc(3), kind=dp)
              sas_res%z5(sas_idx) = aimag(zc(3))
              sas_res%z6(sas_idx) = real(zc(4), kind=dp)
              sas_res%z7(sas_idx) = aimag(zc(4))
            end if
          end if
        end do

        if (denom == 0.0_dp) denom = 1.0_dp
        ratio = (mp_res%ntri(mp0_idx) / denom) * phi_frac
        do ip = 1_i32, np
          sas_idx = ((i2 - 1_i32) * n1 + (i3 - 1_i32)) * np + ip
          sas_res%ntri(sas_idx) = sas_res%weightr(sas_idx) * ratio
        end do
      end do
    end do

    sas_res%varzeta = 0.0_dp
    if (sas_res%var_num /= 0.0_dp) then
      do sas_idx = 1_i32, sas_res%nbins
        wr = abs(sas_res%weightr(sas_idx))
        if (wr /= 0.0_dp) sas_res%varzeta(sas_idx, 1:sas_res%nz) = sas_res%var_num / wr
      end do
    end if
  end subroutine to_sas_corr3

  pure function mean_w_bin3(weight, ntri, n) result(mw)
    real(dp), intent(in) :: weight(:), ntri(:)
    integer(i32), intent(in) :: n
    real(dp) :: mw, sw, sn
    sw = sum(weight(1:n))
    sn = sum(ntri(1:n))
    if (sn == 0.0_dp) then
      mw = 1.0_dp
    else
      mw = sw / sn
    end if
  end function mean_w_bin3

  subroutine compute_nnn_zeta3(ddd, rrr, drr, rdd, has_drr, has_rdd)
    type(fc_corr3_res_t), intent(inout) :: ddd
    type(fc_corr3_res_t), intent(in) :: rrr, drr, rdd
    logical, intent(in) :: has_drr, has_rdd

    integer(i32) :: k, n
    real(dp) :: rrrf, drrf, rddf, dddw, rrrw, drrw, rddw, vf, denom

    n = ddd%nbins
    if (.not. allocated(ddd%zeta)) allocate(ddd%zeta(n), ddd%sigma_zeta(n), ddd%rrr_w(n), ddd%drr_w(n), ddd%rdd_w(n))
    rrrf = ddd%tot / rrr%tot
    drrf = 0.0_dp; rddf = 0.0_dp
    if (has_drr) drrf = ddd%tot / drr%tot
    if (has_rdd) rddf = ddd%tot / rdd%tot

    dddw = mean_w_bin3(ddd%weightr, ddd%ntri, n)
    rrrw = mean_w_bin3(rrr%weightr, rrr%ntri, n)
    if (has_drr .and. has_rdd) then
      drrw = mean_w_bin3(drr%weightr, drr%ntri, n)
      rddw = mean_w_bin3(rdd%weightr, rdd%ntri, n)
      vf = 1.0_dp + drrf * drrw / dddw + rddf * rddw / dddw + rrrf * rrrw / dddw
    else
      vf = 1.0_dp + rrrf * rrrw / dddw
    end if
    ddd%var_num = dddw * (vf * vf)

    do k = 1_i32, n
      ddd%rrr_w(k) = rrr%weightr(k) * rrrf
      denom = ddd%rrr_w(k)
      if (has_drr .and. has_rdd) then
        ddd%drr_w(k) = drr%weightr(k) * drrf
        ddd%rdd_w(k) = rdd%weightr(k) * rddf
        ddd%zeta(k) = ddd%weightr(k) - ddd%rdd_w(k) + ddd%drr_w(k) - denom
      else
        ddd%zeta(k) = ddd%weightr(k) - denom
      end if
      if (rrr%weightr(k) == 0.0_dp) denom = 1.0_dp
      ddd%zeta(k) = ddd%zeta(k) / denom
      if (abs(denom) > 0.0_dp .and. rrr%weightr(k) /= 0.0_dp) then
        ddd%sigma_zeta(k) = sqrt(max(0.0_dp, ddd%var_num / abs(ddd%rrr_w(k))))
      else
        ddd%sigma_zeta(k) = 0.0_dp
      end if
    end do
    ddd%has_zeta = .true.
  end subroutine compute_nnn_zeta3

  subroutine compute_map3_cols(ggg, b3, out_cols)
    type(fc_corr3_res_t), intent(in) :: ggg
    type(fc_binning3_t), intent(in) :: b3
    real(dp), intent(out) :: out_cols(:,:)

    integer(i32) :: i, k, n1, nb
    real(dp) :: r, d1, d2, d3, u, v, phi, tx, ty, jac, d2t, sds, norm
    real(dp) :: a1, a2, a3, a123
    complex(dp) :: t, q1, q2, q3, b1, b2, b3c, ef, t0, t1, t2, t3
    complex(dp) :: g0, g1, g2, g3, mmm, mcmm, mmcm, mmmc
    real(dp) :: var0, var1, var2, var3, vtotal
    logical :: bad

    n1 = b3%nbins_1d
    nb = ggg%nbins
    out_cols = 0.0_dp

    do i = 1_i32, n1
      r = b3%rnom1d(i)
      mmm = cmplx(0.0_dp, 0.0_dp, kind=dp)
      mcmm = cmplx(0.0_dp, 0.0_dp, kind=dp)
      mmcm = cmplx(0.0_dp, 0.0_dp, kind=dp)
      mmmc = cmplx(0.0_dp, 0.0_dp, kind=dp)
      vtotal = 0.0_dp

      do k = 1_i32, nb
        d2 = ggg%meand2(k) / r
        d3 = ggg%meand3(k) / r
        d1 = ggg%meand1(k) / r

        if (b3%bin_type == FC_LOGRUV) then
          u = ggg%meanu(k); v = ggg%meanv(k)
          tx = d3 * (0.5_dp * u * (1.0_dp - v*v) - abs(v))
          bad = (tx <= -d3 .or. tx >= d3)
          if (bad) cycle
          ty = sqrt(max(0.0_dp, d3*d3 - tx*tx))
          if (v > 0.0_dp) ty = -ty
          t = cmplx(tx, ty, kind=dp)
          jac = abs(d3 * d3 * d1 / ty)
          d2t = jac * b3%ubin_size * b3%vbin_size / FC_TWOPI
          norm = 6.0_dp
        else
          phi = ggg%meanu(k) * b3%phi_units_rad
          t = d3 * cmplx(cos(phi), sin(phi), kind=dp)
          d2t = (d3 * d3) * b3%bin_size * b3%ubin_size / FC_TWOPI
          norm = 2.0_dp
        end if

        q1 = (cmplx(d2, 0.0_dp, kind=dp) + t) / 3.0_dp
        q2 = q1 - t
        q3 = q1 - cmplx(d2, 0.0_dp, kind=dp)
        a1 = real(q1 * conjg(q1), kind=dp)
        a2 = real(q2 * conjg(q2), kind=dp)
        a3 = real(q3 * conjg(q3), kind=dp)
        a123 = a1 * a2 * a3
        if (a123 == 0.0_dp) cycle
        b1 = conjg(q1)**2 * q2 * q3
        b2 = conjg(q2)**2 * q1 * q3
        b3c = conjg(q3)**2 * q1 * q2
        ef = -exp(-0.5_dp * (a1 + a2 + a3))
        sds = d2 * d2 * b3%bin_size * d2t

        t0 = ef * (a123 / 24.0_dp) * sds
        t1 = ef * (a123 / 24.0_dp - b1 / 9.0_dp + (b1*b1 + 2.0_dp * a2 * a3 * b1) / (a123 * 27.0_dp)) * sds
        t2 = ef * (a123 / 24.0_dp - b2 / 9.0_dp + (b2*b2 + 2.0_dp * a1 * a3 * b2) / (a123 * 27.0_dp)) * sds
        t3 = ef * (a123 / 24.0_dp - b3c / 9.0_dp + (b3c*b3c + 2.0_dp * a1 * a2 * b3c) / (a123 * 27.0_dp)) * sds

        g0 = cmplx(ggg%z0(k), ggg%z1(k), kind=dp)
        g1 = cmplx(ggg%z2(k), ggg%z3(k), kind=dp)
        g2 = cmplx(ggg%z4(k), ggg%z5(k), kind=dp)
        g3 = cmplx(ggg%z6(k), ggg%z7(k), kind=dp)

        mmm = mmm + norm * t0 * g0
        if (b3%bin_type == FC_LOGRUV) then
          mcmm = mcmm + 2.0_dp * (t1 * g1 + t2 * g2 + t3 * g3)
        else
          mcmm = mcmm + 2.0_dp * (t1 * g1)
          mmcm = mmcm + (t2 * g2 + t3 * g3)
        end if

        var0 = (norm / 4.0_dp)**2 * real(t0 * conjg(t0), kind=dp)
        var1 = (norm / 4.0_dp)**2 * real(t1 * conjg(t1), kind=dp)
        var2 = (norm / 4.0_dp)**2 * real(t2 * conjg(t2), kind=dp)
        var3 = (norm / 4.0_dp)**2 * real(t3 * conjg(t3), kind=dp)
        vtotal = vtotal + var0 * ggg%varzeta(k, 1) + var1 * ggg%varzeta(k, 2) + &
                          var2 * ggg%varzeta(k, 3) + var3 * ggg%varzeta(k, 4)
      end do

      if (b3%bin_type == FC_LOGRUV) then
        mmcm = mcmm
        mmmc = mcmm
      else
        mmmc = mmcm
      end if

      out_cols(i, 1) = r
      out_cols(i, 2) = 0.25_dp * real(mcmm + mmcm + mmmc + mmm, kind=dp)
      out_cols(i, 3) = 0.25_dp * aimag(mcmm + mmcm - mmmc + mmm)
      out_cols(i, 4) = 0.25_dp * real(mcmm + mmcm - mmmc - mmm, kind=dp)
      out_cols(i, 5) = 0.25_dp * aimag(mcmm + mmcm + mmmc - mmm)
      out_cols(i, 6) = sqrt(max(0.0_dp, vtotal))
    end do
  end subroutine compute_map3_cols

end module fc_estimators3
