! Finalization, binning resolution, catalog variance, NN/N?/GG/NG estimators,
! and C ABI bindings to libfcorr_cpu / libfcorr_gpu for fcorr2.
module fc_estimators
  use iso_c_binding, only: c_int32_t, c_int64_t, c_double, c_ptr, c_loc, c_null_ptr
  use fc_kinds, only: dp, i32, i64, FC_FLAT, FC_THREED, FC_SPHERE, &
                      FC_NDATA, FC_KDATA, FC_ZDATA, FC_VDATA, FC_GDATA, FC_TDATA, FC_QDATA, &
                      FC_EUCLIDEAN, FC_RLENS, FC_ARC, FC_LOG, FC_LINEAR, FC_TWOD
  use fc_config, only: fc_cli_cfg_t, to_lower
  use fc_io, only: fc_cat_data_t, free_cat_data
  implicit none

  real(dp), parameter :: PI = 3.14159265358979323846_dp

  type :: fc_binning_t
    integer(i32) :: bin_type = FC_LOG
    integer(i32) :: nbins_1d = 0_i32
    integer(i32) :: total_bins = 0_i32
    real(dp) :: min_sep = 0.0_dp, max_sep = 0.0_dp, bin_size = 0.0_dp
    real(dp) :: sep_units_rad = 1.0_dp, log_sep_units = 0.0_dp
    real(dp) :: rad_min_sep = 0.0_dp, rad_max_sep = 0.0_dp, rad_bin_size = 0.0_dp
    real(dp) :: bin_slop = 1.0_dp, angle_slop = 1.0_dp, b = 0.0_dp, a = 0.0_dp
    real(dp), allocatable :: rnom(:), logr(:)
  end type fc_binning_t

  type :: fc_cat_stats_t
    integer(i64) :: ntot = 0_i64, nobj = 0_i64
    real(dp) :: sumw = 0.0_dp, sumw2 = 0.0_dp, meanw = 1.0_dp
    real(dp) :: m_k = 0.0_dp, altm_k = 0.0_dp, var_k = 0.0_dp
    real(dp) :: m_1 = 0.0_dp, altm_1 = 0.0_dp, var_1 = 0.0_dp
    real(dp) :: m_2 = 0.0_dp, altm_2 = 0.0_dp, var_2 = 0.0_dp
  end type fc_cat_stats_t

  type :: fc_corr_res_t
    integer(i32) :: nbins = 0_i32, algo = 0_i32
    real(dp) :: tot = 0.0_dp
    real(dp), allocatable :: rnom(:), logr(:), meanr(:), meanlogr(:)
    real(dp), allocatable :: weight(:), npairs(:)
    real(dp), allocatable :: xi0(:), xi1(:), xi2(:), xi3(:)
    real(dp), allocatable :: xi(:), xi_im(:), varxi(:)
    real(dp), allocatable :: xip(:), xip_im(:), xim(:), xim_im(:), varxip(:), varxim(:)
  end type fc_corr_res_t

  interface
    function c_fc_set_omp_threads(num_threads) result(res) bind(C, name='fc_set_omp_threads')
      import :: c_int32_t
      integer(c_int32_t), value :: num_threads
      integer(c_int32_t) :: res
    end function

    function c_fc_get_omp_threads() result(res) bind(C, name='fc_get_omp_threads')
      import :: c_int32_t
      integer(c_int32_t) :: res
    end function

    subroutine c_fc_set_gpu_precision(mode) bind(C, name='fc_set_gpu_precision')
      import :: c_int32_t
      integer(c_int32_t), value :: mode
    end subroutine

    subroutine c_fc_set_gpu_deterministic(flag) bind(C, name='fc_set_gpu_deterministic')
      import :: c_int32_t
      integer(c_int32_t), value :: flag
    end subroutine

    subroutine c_fc_generate_xyz(n, ra_p, dec_p, r_p, has_r, x_p, y_p, z_p) &
        bind(C, name='fc_generate_xyz')
      import :: c_int64_t, c_int32_t, c_ptr
      integer(c_int64_t), value :: n
      type(c_ptr), value :: ra_p, dec_p, r_p, x_p, y_p, z_p
      integer(c_int32_t), value :: has_r
    end subroutine

    function c_fc_field_create(dtype, coord, nobj, x_p, y_p, z_p, has_z, &
                               d1_p, d2_p, has_d1, has_d2, w_p, wpos_p, has_wpos, &
                               minsize, maxsize, sm, seed, brute, mintop, maxtop) &
        result(handle) bind(C, name='fc_field_create')
      import :: c_int32_t, c_int64_t, c_double, c_ptr
      integer(c_int32_t), value :: dtype, coord, has_z, has_d1, has_d2, has_wpos
      integer(c_int32_t), value :: sm, brute, mintop, maxtop
      integer(c_int64_t), value :: nobj, seed
      real(c_double), value :: minsize, maxsize
      type(c_ptr), value :: x_p, y_p, z_p, d1_p, d2_p, w_p, wpos_p
      integer(c_int32_t) :: handle
    end function

    function c_fc_field_free(handle) result(rc) bind(C, name='fc_field_free')
      import :: c_int32_t
      integer(c_int32_t), value :: handle
      integer(c_int32_t) :: rc
    end function

    function c_fc_corr2_process_auto(dtype, bin_type, minsep, maxsep, nbins, binsize, b, a, &
                                     minrpar, maxrpar, xp, yp, zp, field_handle, metric, quick, &
                                     xi0_p, xi1_p, xi2_p, xi3_p, meanr_p, meanlogr_p, &
                                     weight_p, npairs_p) result(rc) &
        bind(C, name='fc_corr2_process_auto')
      import :: c_int32_t, c_double, c_ptr
      integer(c_int32_t), value :: dtype, bin_type, nbins, field_handle, metric, quick
      real(c_double), value :: minsep, maxsep, binsize, b, a, minrpar, maxrpar, xp, yp, zp
      type(c_ptr), value :: xi0_p, xi1_p, xi2_p, xi3_p, meanr_p, meanlogr_p, weight_p, npairs_p
      integer(c_int32_t) :: rc
    end function

    function c_fc_corr2_process_cross(dtype1, dtype2, bin_type, minsep, maxsep, nbins, binsize, &
                                      b, a, minrpar, maxrpar, xp, yp, zp, &
                                      f1_handle, f2_handle, metric, quick, &
                                      xi0_p, xi1_p, xi2_p, xi3_p, meanr_p, meanlogr_p, &
                                      weight_p, npairs_p) result(rc) &
        bind(C, name='fc_corr2_process_cross')
      import :: c_int32_t, c_double, c_ptr
      integer(c_int32_t), value :: dtype1, dtype2, bin_type, nbins, f1_handle, f2_handle, metric, quick
      real(c_double), value :: minsep, maxsep, binsize, b, a, minrpar, maxrpar, xp, yp, zp
      type(c_ptr), value :: xi0_p, xi1_p, xi2_p, xi3_p, meanr_p, meanlogr_p, weight_p, npairs_p
      integer(c_int32_t) :: rc
    end function
  end interface

contains

  pure function angle_unit_to_rad(uname) result(val)
    character(len=*), intent(in) :: uname
    real(dp) :: val
    character(len=32) :: lo
    lo = to_lower(trim(adjustl(uname)))
    if (len_trim(lo) == 0) then
      val = 1.0_dp
    else if (lo(1:3) == 'rad') then
      val = 1.0_dp
    else if (lo(1:3) == 'deg') then
      val = PI / 180.0_dp
    else if (index(lo, 'arcmin') == 1) then
      val = PI / (180.0_dp * 60.0_dp)
    else if (index(lo, 'arcsec') == 1) then
      val = PI / (180.0_dp * 3600.0_dp)
    else if (lo(1:2) == 'hr' .or. index(lo, 'hour') == 1) then
      val = PI / 12.0_dp
    else
      val = 1.0_dp
    end if
  end function angle_unit_to_rad

  subroutine prepare_cat_xyz_and_stats(cat, cfg, coord, stats)
    type(fc_cat_data_t), intent(inout), target :: cat
    type(fc_cli_cfg_t), intent(in) :: cfg
    integer(i32), intent(out) :: coord
    type(fc_cat_stats_t), intent(out) :: stats

    real(dp) :: ux, uy, ura, udec, wi
    real(dp), allocatable, target :: ra_rad(:), dec_rad(:), r_buf(:)
    real(dp), allocatable :: x2(:), y2(:), z2(:), w2(:), wp2(:), k2(:), d1_2(:), d2_2(:)
    integer(i64) :: i, keep_n, j
    logical :: keep_flag, trivial_w

    if (cat%has_ra .and. cat%has_dec) then
      if (cat%has_r) then
        coord = FC_THREED
      else
        coord = FC_SPHERE
      end if
      ura = angle_unit_to_rad(cfg%ra_units)
      udec = angle_unit_to_rad(cfg%dec_units)
      allocate(ra_rad(max(1_i64, cat%n)), dec_rad(max(1_i64, cat%n)), r_buf(max(1_i64, cat%n)))
      if (.not. allocated(cat%z)) allocate(cat%z(max(1_i64, cat%n)))
      do i = 1_i64, cat%n
        ra_rad(i) = cat%x(i) * ura
        dec_rad(i) = cat%y(i) * udec
        if (cat%has_r) then
          r_buf(i) = cat%z(i)
        else
          r_buf(i) = 0.0_dp
        end if
      end do
      call c_fc_generate_xyz(cat%n, c_loc(ra_rad(1)), c_loc(dec_rad(1)), c_loc(r_buf(1)), &
                             merge(1_c_int32_t, 0_c_int32_t, cat%has_r), &
                             c_loc(cat%x(1)), c_loc(cat%y(1)), c_loc(cat%z(1)))
      deallocate(ra_rad, dec_rad, r_buf)
    else
      if (cat%has_z) then
        coord = FC_THREED
      else
        coord = FC_FLAT
      end if
      ux = angle_unit_to_rad(cfg%x_units)
      uy = angle_unit_to_rad(cfg%y_units)
      if (ux /= 1.0_dp) cat%x(1:cat%n) = cat%x(1:cat%n) * ux
      if (uy /= 1.0_dp) cat%y(1:cat%n) = cat%y(1:cat%n) * uy
    end if

    ! Filter zero-weight / zero-wpos rows matching TreeCorr default keep_zero_weight=False
    keep_n = 0_i64
    do i = 1_i64, cat%n
      if (cat%has_wpos) then
        keep_flag = (cat%wpos(i) /= 0.0_dp)
      else if (cat%has_w) then
        keep_flag = (cat%w(i) /= 0.0_dp)
      else
        keep_flag = .true.
      end if
      if (keep_flag) keep_n = keep_n + 1_i64
    end do

    if (keep_n < cat%n) then
      allocate(x2(max(1_i64, keep_n)), y2(max(1_i64, keep_n)), w2(max(1_i64, keep_n)))
      if (allocated(cat%z)) allocate(z2(max(1_i64, keep_n)))
      if (cat%has_wpos) allocate(wp2(max(1_i64, keep_n)))
      if (cat%has_k) allocate(k2(max(1_i64, keep_n)))
      if (allocated(cat%d1)) allocate(d1_2(max(1_i64, keep_n)), d2_2(max(1_i64, keep_n)))
      j = 0_i64
      do i = 1_i64, cat%n
        if (cat%has_wpos) then
          keep_flag = (cat%wpos(i) /= 0.0_dp)
        else if (cat%has_w) then
          keep_flag = (cat%w(i) /= 0.0_dp)
        else
          keep_flag = .true.
        end if
        if (.not. keep_flag) cycle
        j = j + 1_i64
        x2(j) = cat%x(i); y2(j) = cat%y(i); w2(j) = cat%w(i)
        if (allocated(z2)) z2(j) = cat%z(i)
        if (allocated(wp2)) wp2(j) = cat%wpos(i)
        if (allocated(k2)) k2(j) = cat%k(i)
        if (allocated(d1_2)) then; d1_2(j) = cat%d1(i); d2_2(j) = cat%d2(i); end if
      end do
      call move_alloc(x2, cat%x); call move_alloc(y2, cat%y); call move_alloc(w2, cat%w)
      if (allocated(z2)) call move_alloc(z2, cat%z)
      if (allocated(wp2)) call move_alloc(wp2, cat%wpos)
      if (allocated(k2)) call move_alloc(k2, cat%k)
      if (allocated(d1_2)) then
        call move_alloc(d1_2, cat%d1); call move_alloc(d2_2, cat%d2)
      end if
      cat%n = keep_n
    end if

    stats%ntot = cat%n
    trivial_w = (.not. cat%has_w)
    if (trivial_w) then
      stats%nobj = cat%n
      stats%sumw = real(cat%n, dp)
      stats%sumw2 = real(cat%n, dp)
      stats%meanw = 1.0_dp
    else
      stats%nobj = 0_i64
      stats%sumw = 0.0_dp
      stats%sumw2 = 0.0_dp
      do i = 1_i64, cat%n
        wi = cat%w(i)
        if (wi /= 0.0_dp) then
          stats%nobj = stats%nobj + 1_i64
          stats%sumw = stats%sumw + wi
          stats%sumw2 = stats%sumw2 + wi * wi
        end if
      end do
      if (stats%nobj > 0_i64) then
        stats%meanw = stats%sumw / real(stats%nobj, dp)
      else
        stats%meanw = 1.0_dp
      end if
    end if

    if (cat%has_k .and. stats%sumw > 0.0_dp) then
      call weighted_var(cat%k, cat%w, trivial_w, cat%n, stats%sumw, stats%sumw2, &
                        stats%m_k, stats%altm_k, stats%var_k)
    end if
    if (allocated(cat%d1) .and. stats%sumw > 0.0_dp) then
      call weighted_var(cat%d1, cat%w, trivial_w, cat%n, stats%sumw, stats%sumw2, &
                        stats%m_1, stats%altm_1, stats%var_1)
      call weighted_var(cat%d2, cat%w, trivial_w, cat%n, stats%sumw, stats%sumw2, &
                        stats%m_2, stats%altm_2, stats%var_2)
    end if
  end subroutine prepare_cat_xyz_and_stats

  subroutine weighted_var(a, w, trivial_w, n, sw, sw2, m, am, v)
    real(dp), intent(in) :: a(:), w(:), sw, sw2
    logical, intent(in) :: trivial_w
    integer(i64), intent(in) :: n
    real(dp), intent(out) :: m, am, v
    integer(i64) :: i
    real(dp) :: sm, sam, sv, wi, diff, c1, c2, yv, tv

    sm = 0.0_dp; sam = 0.0_dp; c1 = 0.0_dp; c2 = 0.0_dp
    if (trivial_w) then
      do i = 1_i64, n
        yv = a(i) - c1
        tv = sm + yv
        c1 = (tv - sm) - yv
        sm = tv
      end do
      m = sm / sw
      am = m
      sv = 0.0_dp; c1 = 0.0_dp
      do i = 1_i64, n
        diff = a(i) - m
        yv = diff * diff - c1
        tv = sv + yv
        c1 = (tv - sv) - yv
        sv = tv
      end do
      v = sv / sw
    else
      do i = 1_i64, n
        wi = w(i)
        if (wi /= 0.0_dp) then
          yv = wi * a(i) - c1
          tv = sm + yv
          c1 = (tv - sm) - yv
          sm = tv
          yv = (wi * wi) * a(i) - c2
          tv = sam + yv
          c2 = (tv - sam) - yv
          sam = tv
        end if
      end do
      m = sm / sw
      am = sam / sw2
      sv = 0.0_dp; c1 = 0.0_dp
      do i = 1_i64, n
        wi = w(i)
        if (wi /= 0.0_dp) then
          diff = a(i) - m
          yv = (wi * wi) * (diff * diff) - c1
          tv = sv + yv
          c1 = (tv - sv) - yv
          sv = tv
        end if
      end do
      v = sv / sw
    end if
  end subroutine weighted_var

  subroutine merge_multi_cat_var(stats, nc, use_scalar, use_comp2, tot_sw, tot_nobj, var_out)
    type(fc_cat_stats_t), intent(in) :: stats(:)
    integer, intent(in) :: nc
    logical, intent(in) :: use_scalar, use_comp2
    real(dp), intent(out) :: tot_sw, var_out
    integer(i64), intent(out) :: tot_nobj

    real(dp) :: sw2_tot, m_tot, a_tot, num, m_tot2, a_tot2, num2, v1, v2
    integer :: c

    tot_sw = 0.0_dp; sw2_tot = 0.0_dp; tot_nobj = 0_i64
    do c = 1, nc
      tot_sw = tot_sw + stats(c)%sumw
      sw2_tot = sw2_tot + stats(c)%sumw2
      tot_nobj = tot_nobj + stats(c)%nobj
    end do
    var_out = 0.0_dp
    if (tot_sw <= 0.0_dp .or. sw2_tot <= 0.0_dp) return

    if (use_scalar) then
      m_tot = 0.0_dp; a_tot = 0.0_dp; num = 0.0_dp
      do c = 1, nc
        m_tot = m_tot + stats(c)%m_k * stats(c)%sumw
        a_tot = a_tot + stats(c)%altm_k * stats(c)%sumw2
        num = num + stats(c)%var_k * stats(c)%sumw + &
                    stats(c)%m_k * stats(c)%sumw2 * (2.0_dp * stats(c)%altm_k - stats(c)%m_k)
      end do
      m_tot = m_tot / tot_sw
      a_tot = a_tot / sw2_tot
      var_out = (num - m_tot * sw2_tot * (2.0_dp * a_tot - m_tot)) / tot_sw
    else if (use_comp2) then
      m_tot = 0.0_dp; a_tot = 0.0_dp; num = 0.0_dp
      m_tot2 = 0.0_dp; a_tot2 = 0.0_dp; num2 = 0.0_dp
      do c = 1, nc
        m_tot = m_tot + stats(c)%m_1 * stats(c)%sumw
        a_tot = a_tot + stats(c)%altm_1 * stats(c)%sumw2
        num = num + stats(c)%var_1 * stats(c)%sumw + &
                    stats(c)%m_1 * stats(c)%sumw2 * (2.0_dp * stats(c)%altm_1 - stats(c)%m_1)
        m_tot2 = m_tot2 + stats(c)%m_2 * stats(c)%sumw
        a_tot2 = a_tot2 + stats(c)%altm_2 * stats(c)%sumw2
        num2 = num2 + stats(c)%var_2 * stats(c)%sumw + &
                      stats(c)%m_2 * stats(c)%sumw2 * (2.0_dp * stats(c)%altm_2 - stats(c)%m_2)
      end do
      m_tot = m_tot / tot_sw; a_tot = a_tot / sw2_tot
      m_tot2 = m_tot2 / tot_sw; a_tot2 = a_tot2 / sw2_tot
      v1 = (num - m_tot * sw2_tot * (2.0_dp * a_tot - m_tot)) / tot_sw
      v2 = (num2 - m_tot2 * sw2_tot * (2.0_dp * a_tot2 - m_tot2)) / tot_sw
      var_out = 0.5_dp * (v1 + v2)
    end if
  end subroutine merge_multi_cat_var

  subroutine resolve_binning(cfg, d1, d2, bin_info)
    type(fc_cli_cfg_t), intent(in) :: cfg
    integer(i32), intent(in) :: d1, d2
    type(fc_binning_t), intent(out) :: bin_info

    real(dp) :: min_s, max_s, bsize, max_good, dx, dy
    integer(i32) :: n, i, j, k

    bin_info%bin_type = cfg%bin_type
    bin_info%sep_units_rad = angle_unit_to_rad(cfg%sep_units)
    bin_info%log_sep_units = log(bin_info%sep_units_rad)

    min_s = cfg%min_sep; max_s = cfg%max_sep
    bsize = cfg%bin_size; n = cfg%nbins

    if (cfg%bin_type == FC_LOG) then
      if (.not. cfg%has_nbins) then
        n = int(ceiling(log(max_s / min_s) / bsize), i32)
        bsize = log(max_s / min_s) / real(n, dp)
      else if (.not. cfg%has_bin_size) then
        bsize = log(max_s / min_s) / real(n, dp)
      else if (.not. cfg%has_max_sep) then
        max_s = exp(real(n, dp) * bsize) * min_s
      else if (.not. cfg%has_min_sep) then
        min_s = max_s * exp(-real(n, dp) * bsize)
      end if
      bin_info%nbins_1d = n
      bin_info%total_bins = n
      bin_info%min_sep = min_s; bin_info%max_sep = max_s; bin_info%bin_size = bsize
      bin_info%rad_min_sep = min_s * bin_info%sep_units_rad
      bin_info%rad_max_sep = max_s * bin_info%sep_units_rad
      bin_info%rad_bin_size = bsize
      allocate(bin_info%logr(n), bin_info%rnom(n))
      do i = 1_i32, n
        bin_info%logr(i) = real(i - 1_i32, dp) * bsize + log(min_s) + 0.5_dp * bsize
        bin_info%rnom(i) = exp(bin_info%logr(i))
      end do
      max_good = 0.1_dp / bsize
    else if (cfg%bin_type == FC_LINEAR) then
      if (.not. cfg%has_nbins) then
        n = int(ceiling((max_s - min_s) / bsize), i32)
        bsize = (max_s - min_s) / real(n, dp)
      else if (.not. cfg%has_bin_size) then
        bsize = (max_s - min_s) / real(n, dp)
      else if (.not. cfg%has_max_sep) then
        max_s = min_s + real(n, dp) * bsize
      else if (.not. cfg%has_min_sep) then
        min_s = max_s - real(n, dp) * bsize
      end if
      bin_info%nbins_1d = n
      bin_info%total_bins = n
      bin_info%min_sep = min_s; bin_info%max_sep = max_s; bin_info%bin_size = bsize
      bin_info%rad_min_sep = min_s * bin_info%sep_units_rad
      bin_info%rad_max_sep = max_s * bin_info%sep_units_rad
      bin_info%rad_bin_size = bsize * bin_info%sep_units_rad
      allocate(bin_info%logr(n), bin_info%rnom(n))
      do i = 1_i32, n
        bin_info%rnom(i) = min_s + (real(i - 1_i32, dp) + 0.5_dp) * bsize
        bin_info%logr(i) = log(bin_info%rnom(i))
      end do
      max_good = 0.1_dp * (min_s + 0.5_dp * bsize) / bsize
    else ! FC_TWOD
      if (.not. cfg%has_min_sep) min_s = 0.0_dp
      if (.not. cfg%has_nbins) then
        n = int(ceiling(2.0_dp * max_s / bsize), i32)
        bsize = 2.0_dp * max_s / real(n, dp)
      else if (.not. cfg%has_bin_size) then
        bsize = 2.0_dp * max_s / real(n, dp)
      else if (.not. cfg%has_max_sep) then
        max_s = real(n, dp) * bsize * 0.5_dp
      end if
      bin_info%nbins_1d = n
      bin_info%total_bins = n * n
      bin_info%min_sep = min_s; bin_info%max_sep = max_s; bin_info%bin_size = bsize
      bin_info%rad_min_sep = min_s * bin_info%sep_units_rad
      bin_info%rad_max_sep = max_s * bin_info%sep_units_rad
      bin_info%rad_bin_size = bsize * bin_info%sep_units_rad
      allocate(bin_info%rnom(n * n), bin_info%logr(n * n))
      do j = 1_i32, n
        dy = -max_s + (real(j - 1_i32, dp) + 0.5_dp) * bsize
        do i = 1_i32, n
          dx = -max_s + (real(i - 1_i32, dp) + 0.5_dp) * bsize
          k = (j - 1_i32) * n + i
          bin_info%rnom(k) = sqrt(dx*dx + dy*dy)
          if (bin_info%rnom(k) > 0.0_dp) then
            bin_info%logr(k) = log(bin_info%rnom(k))
          else
            bin_info%logr(k) = -huge(0.0_dp)
          end if
        end do
      end do
      max_good = 0.1_dp
    end if

    if (cfg%has_bin_slop .and. cfg%bin_slop >= 0.0_dp) then
      bin_info%bin_slop = cfg%bin_slop
    else
      bin_info%bin_slop = min(max_good, 1.0_dp)
    end if
    if (cfg%has_angle_slop) then
      bin_info%angle_slop = cfg%angle_slop
    else if (d1 <= FC_KDATA .and. d2 <= FC_KDATA) then
      bin_info%angle_slop = 1.0_dp
    else
      bin_info%angle_slop = 0.1_dp
    end if
    bin_info%b = bin_info%rad_bin_size * bin_info%bin_slop
    bin_info%a = bin_info%angle_slop
    if (cfg%brute) then
      bin_info%b = 0.0_dp
      bin_info%a = 0.0_dp
    end if
  end subroutine resolve_binning

  subroutine get_minmax_size(b, metric, minsize, maxsize)
    type(fc_binning_t), intent(in) :: b
    integer(i32), intent(in) :: metric
    real(dp), intent(out) :: minsize, maxsize
    real(dp) :: b1

    if (metric == FC_EUCLIDEAN) then
      if (b%bin_type == FC_LOG) then
        b1 = min(b%a, b%b)
        minsize = b%rad_min_sep * b1 / (2.0_dp + 3.0_dp * b1)
        maxsize = b%rad_max_sep * b1
      else
        minsize = min(b%a * b%rad_min_sep / (2.0_dp + 3.0_dp * b%a), 0.5_dp * b%b)
        maxsize = min(b%a * b%rad_max_sep, b%b)
      end if
    else
      minsize = 0.0_dp
      maxsize = 0.0_dp
    end if
  end subroutine get_minmax_size

  subroutine finalize_corr(res, b, coord, metric, var1, var2, has_var1)
    type(fc_corr_res_t), intent(inout) :: res
    type(fc_binning_t), intent(in) :: b
    integer(i32), intent(in) :: coord, metric
    real(dp), intent(in) :: var1, var2
    logical, intent(in) :: has_var1

    integer(i32) :: k
    real(dp) :: w, mr, ml, vnum

    do k = 1_i32, res%nbins
      w = res%weight(k)
      if (w /= 0.0_dp) then
        if (res%algo == 1_i32) then
          res%xi(k) = res%xi0(k) / w
        else if (res%algo == 2_i32) then
          res%xi(k) = res%xi0(k) / w
          res%xi_im(k) = res%xi1(k) / w
        else if (res%algo == 3_i32) then
          res%xip(k) = res%xi0(k) / w
          res%xip_im(k) = res%xi1(k) / w
          res%xim(k) = res%xi2(k) / w
          res%xim_im(k) = res%xi3(k) / w
        end if
        mr = res%meanr(k) / w
        ml = res%meanlogr(k) / w
        if (coord == FC_SPHERE .and. metric == FC_EUCLIDEAN) then
          mr = 2.0_dp * asin(min(1.0_dp, 0.5_dp * mr))
          ml = log(2.0_dp * asin(min(1.0_dp, 0.5_dp * exp(ml))))
        end if
        res%meanr(k) = mr / b%sep_units_rad
        res%meanlogr(k) = ml - b%log_sep_units
      else
        res%meanr(k) = res%rnom(k)
        res%meanlogr(k) = res%logr(k)
      end if
    end do

    if (res%algo == 1_i32 .or. res%algo == 2_i32) then
      if (has_var1) then
        vnum = var1 * var2
      else
        vnum = var2
      end if
      do k = 1_i32, res%nbins
        if (res%weight(k) > 0.0_dp) then
          res%varxi(k) = vnum / res%weight(k)
        else
          res%varxi(k) = 0.0_dp
        end if
      end do
    else if (res%algo == 3_i32) then
      vnum = 2.0_dp * var1 * var2
      do k = 1_i32, res%nbins
        if (res%weight(k) > 0.0_dp) then
          res%varxip(k) = vnum / res%weight(k)
          res%varxim(k) = vnum / res%weight(k)
        else
          res%varxip(k) = 0.0_dp
          res%varxim(k) = 0.0_dp
        end if
      end do
    end if
  end subroutine finalize_corr

  pure function mean_w_bin(weight, npairs, n) result(mw)
    real(dp), intent(in) :: weight(:), npairs(:)
    integer(i32), intent(in) :: n
    real(dp) :: mw, sw, sn
    sw = sum(weight(1:n))
    sn = sum(npairs(1:n))
    if (sn == 0.0_dp) then
      mw = 1.0_dp
    else
      mw = sw / sn
    end if
  end function mean_w_bin

  subroutine compute_nn_xi(dd, rr, dr, rd, has_rr, has_dr, has_rd, xi, sigma_xi, rr_w, dr_w, rd_w)
    type(fc_corr_res_t), intent(in) :: dd, rr, dr, rd
    logical, intent(in) :: has_rr, has_dr, has_rd
    real(dp), intent(out) :: xi(:), sigma_xi(:), rr_w(:), dr_w(:), rd_w(:)

    real(dp) :: rrf, drf, rdf, ddw, rrw, drw, rdw, vf, vnum, denom, num
    integer(i32) :: k, n

    n = dd%nbins
    xi(1:n) = 0.0_dp; sigma_xi(1:n) = 0.0_dp
    rr_w(1:n) = 0.0_dp; dr_w(1:n) = 0.0_dp; rd_w(1:n) = 0.0_dp
    if (.not. has_rr .or. rr%tot <= 0.0_dp) return

    rrf = dd%tot / rr%tot
    ddw = mean_w_bin(dd%weight, dd%npairs, n)
    rrw = mean_w_bin(rr%weight, rr%npairs, n)

    if (has_dr .and. dr%tot > 0.0_dp) then
      drf = dd%tot / dr%tot
      drw = mean_w_bin(dr%weight, dr%npairs, n)
      dr_w(1:n) = dr%weight(1:n) * drf
    else
      drf = 0.0_dp; drw = 0.0_dp
    end if
    if (has_rd .and. rd%tot > 0.0_dp) then
      rdf = dd%tot / rd%tot
      rdw = mean_w_bin(rd%weight, rd%npairs, n)
      rd_w(1:n) = rd%weight(1:n) * rdf
    else
      rdf = 0.0_dp; rdw = 0.0_dp
    end if

    vf = 1.0_dp + rrf * rrw / ddw
    if (has_dr .and. has_rd) then
      vf = vf + drf * drw / ddw + rdf * rdw / ddw
    else if (has_dr) then
      vf = vf + 2.0_dp * drf * drw / ddw
    else if (has_rd) then
      vf = vf + 2.0_dp * rdf * rdw / ddw
    end if
    vnum = ddw * (vf * vf)

    do k = 1_i32, n
      rr_w(k) = rr%weight(k) * rrf
      denom = rr_w(k)
      if (has_dr .and. has_rd) then
        num = dd%weight(k) - dr_w(k) - rd_w(k) + denom
      else if (has_dr) then
        num = dd%weight(k) - 2.0_dp * dr_w(k) + denom
      else if (has_rd) then
        num = dd%weight(k) - 2.0_dp * rd_w(k) + denom
      else
        num = dd%weight(k) - denom
      end if
      if (denom == 0.0_dp) then
        ! TreeCorr nncorrelation.py:309-312 guards denom=1.0 when RR==0, keeping xi=num and varxi=0
        xi(k) = num
        sigma_xi(k) = 0.0_dp
      else
        xi(k) = num / denom
        sigma_xi(k) = sqrt(vnum / denom)
      end if
    end do
  end subroutine compute_nn_xi

  subroutine aperture_kernels_crittenden(s, tp, tm, tx)
    real(dp), intent(in) :: s
    real(dp), intent(out) :: tp, tm, tx
    real(dp) :: s2, ex
    s2 = s * s
    ex = exp(-0.25_dp * s2)
    tp = ((32.0_dp + s2 * (-16.0_dp + s2)) / 128.0_dp) * ex * s2
    tm = ((s2 * s2) / 128.0_dp) * ex * s2
    tx = ((s2 * (12.0_dp - s2)) / 128.0_dp) * ex * s2
  end subroutine aperture_kernels_crittenden

  subroutine aperture_kernels_schneider(s, tp, tm, tx, sp_g, sm_g)
    real(dp), intent(in) :: s
    real(dp), intent(out) :: tp, tm, tx, sp_g, sm_g
    real(dp) :: s2, q, sq, ac
    s2 = s * s
    if (s < 2.0_dp) then
      q = 4.0_dp - s2
      sq = sqrt(q)
      ac = acos(0.5_dp * s)
      tp = (12.0_dp / (5.0_dp * PI) * (2.0_dp - 15.0_dp * s2) * ac + &
            1.0_dp / (100.0_dp * PI) * s * sq * (120.0_dp + s2 * (2320.0_dp + &
            s2 * (-754.0_dp + s2 * (132.0_dp - 9.0_dp * s2))))) * s2
      tm = (3.0_dp / (70.0_dp * PI) * s * s2 * (q ** 3.5_dp)) * s2
      tx = (18.0_dp / PI * s2 * ac - &
            3.0_dp / (40.0_dp * PI) * s * s2 * sq * (196.0_dp + s2 * (-74.0_dp + &
            s2 * (14.0_dp - s2)))) * s2
      sp_g = (1.0_dp / PI) * s2 * (4.0_dp * ac - s * sq)
      sm_g = (1.0_dp / (PI * s2)) * (s * sq * (6.0_dp - s2) - 8.0_dp * (3.0_dp - s2) * asin(0.5_dp * s))
    else
      tp = 0.0_dp; tm = 0.0_dp; tx = 0.0_dp; sp_g = 0.0_dp
      sm_g = 4.0_dp * (s2 - 3.0_dp) / s2
    end if
  end subroutine aperture_kernels_schneider

  subroutine compute_mapsq_cols(gg, b, m2_uform, out_cols)
    type(fc_corr_res_t), intent(in) :: gg
    type(fc_binning_t), intent(in) :: b
    character(len=*), intent(in) :: m2_uform
    real(dp), intent(out) :: out_cols(:,:)

    integer(i32) :: i, j, n
    real(dp) :: bs, s, tp, tm, tx, sp_g, sm_g, r_i
    real(dp) :: msq, mxsq, msq_i, mxsq_i, vmsq, gsq, vgsq
    logical :: is_schneider

    is_schneider = (to_lower(trim(m2_uform)) == 'schneider')
    n = gg%nbins
    bs = b%bin_size
    do i = 1_i32, n
      r_i = gg%rnom(i)
      msq = 0.0_dp; mxsq = 0.0_dp; msq_i = 0.0_dp; mxsq_i = 0.0_dp
      vmsq = 0.0_dp; gsq = 0.0_dp; vgsq = 0.0_dp
      do j = 1_i32, n
        s = gg%meanr(j) / r_i
        call aperture_kernels_schneider(s, tp, tm, tx, sp_g, sm_g)
        if (.not. is_schneider) then
          call aperture_kernels_crittenden(s, tp, tm, tx)
        end if
        msq = msq + 0.5_dp * bs * (tp * gg%xip(j) + tm * gg%xim(j))
        mxsq = mxsq + 0.5_dp * bs * (tp * gg%xip(j) - tm * gg%xim(j))
        msq_i = msq_i + 0.5_dp * bs * (tp * gg%xip_im(j) + tm * gg%xim_im(j))
        mxsq_i = mxsq_i + 0.5_dp * bs * (tp * gg%xip_im(j) - tm * gg%xim_im(j))
        vmsq = vmsq + 0.25_dp * bs * bs * (tp * tp * gg%varxip(j) + tm * tm * gg%varxim(j))
        gsq = gsq + bs * sp_g * gg%xip(j)
        vgsq = vgsq + bs * bs * sp_g * sp_g * gg%varxip(j)
      end do
      out_cols(i, 1) = r_i
      out_cols(i, 2) = msq
      out_cols(i, 3) = mxsq
      out_cols(i, 4) = msq_i
      out_cols(i, 5) = -mxsq_i
      out_cols(i, 6) = sqrt(max(0.0_dp, vmsq))
      out_cols(i, 7) = gsq
      out_cols(i, 8) = sqrt(max(0.0_dp, vgsq))
    end do
  end subroutine compute_mapsq_cols

  subroutine compute_nmap_and_norm_cols(ng_xi, ng_xi_im, ng_varxi, ng_meanr, rnom, bs, &
                                        has_norm, gg, dd_napsq, dd_varnapsq, m2_uform, &
                                        nm_cols, norm_cols)
    real(dp), intent(in) :: ng_xi(:), ng_xi_im(:), ng_varxi(:), ng_meanr(:), rnom(:), bs
    logical, intent(in) :: has_norm
    type(fc_corr_res_t), intent(in) :: gg
    real(dp), intent(in) :: dd_napsq(:), dd_varnapsq(:)
    character(len=*), intent(in) :: m2_uform
    real(dp), intent(out) :: nm_cols(:,:), norm_cols(:,:)

    integer(i32) :: i, j, n
    real(dp) :: s, tp, tm, tx, sp_g, sm_g, r_i
    real(dp) :: nm, nmx, vnm, msq, vmsq, nmnorm, vnmnorm, nnnorm, vnnnorm, rel1, rel2, rel3
    logical :: is_schneider

    is_schneider = (to_lower(trim(m2_uform)) == 'schneider')
    n = size(rnom)
    do i = 1_i32, n
      r_i = rnom(i)
      nm = 0.0_dp; nmx = 0.0_dp; vnm = 0.0_dp
      msq = 0.0_dp; vmsq = 0.0_dp
      do j = 1_i32, n
        s = ng_meanr(j) / r_i
        if (is_schneider) then
          call aperture_kernels_schneider(s, tp, tm, tx, sp_g, sm_g)
        else
          call aperture_kernels_crittenden(s, tp, tm, tx)
        end if
        nm = nm + bs * tx * ng_xi(j)
        nmx = nmx + bs * tx * ng_xi_im(j)
        vnm = vnm + bs * bs * tx * tx * ng_varxi(j)
        if (has_norm) then
          s = gg%meanr(j) / r_i
          if (is_schneider) then
            call aperture_kernels_schneider(s, tp, tm, tx, sp_g, sm_g)
          else
            call aperture_kernels_crittenden(s, tp, tm, tx)
          end if
          msq = msq + 0.5_dp * bs * (tp * gg%xip(j) + tm * gg%xim(j))
          vmsq = vmsq + 0.25_dp * bs * bs * (tp * tp * gg%varxip(j) + tm * tm * gg%varxim(j))
        end if
      end do
      nm_cols(i, 1) = r_i
      nm_cols(i, 2) = nm
      nm_cols(i, 3) = nmx
      nm_cols(i, 4) = sqrt(max(0.0_dp, vnm))

      if (has_norm) then
        if (dd_napsq(i) /= 0.0_dp .and. msq /= 0.0_dp) then
          nmnorm = (nm * nm) / (dd_napsq(i) * msq)
          rel1 = merge(4.0_dp * vnm / (nm * nm), 0.0_dp, nm /= 0.0_dp)
          rel2 = dd_varnapsq(i) / (dd_napsq(i) * dd_napsq(i))
          rel3 = vmsq / (msq * msq)
          vnmnorm = (nmnorm * nmnorm) * (rel1 + rel2 + rel3)
          nnnorm = dd_napsq(i) / msq
          vnnnorm = (nnnorm * nnnorm) * (rel2 + rel3)
        else
          nmnorm = 0.0_dp; vnmnorm = 0.0_dp; nnnorm = 0.0_dp; vnnnorm = 0.0_dp
        end if
        norm_cols(i, 1) = r_i
        norm_cols(i, 2) = nm
        norm_cols(i, 3) = nmx
        norm_cols(i, 4) = sqrt(max(0.0_dp, vnm))
        norm_cols(i, 5) = dd_napsq(i)
        norm_cols(i, 6) = sqrt(max(0.0_dp, dd_varnapsq(i)))
        norm_cols(i, 7) = msq
        norm_cols(i, 8) = sqrt(max(0.0_dp, vmsq))
        norm_cols(i, 9) = nmnorm
        norm_cols(i, 10) = sqrt(max(0.0_dp, vnmnorm))
        norm_cols(i, 11) = nnnorm
        norm_cols(i, 12) = sqrt(max(0.0_dp, vnnnorm))
      end if
    end do
  end subroutine compute_nmap_and_norm_cols

end module fc_estimators
