! Standalone Fortran 2018 CLI driver equivalent to TreeCorr's corr2 script.
program fcorr2_main
  use iso_fortran_env, only: error_unit
  use iso_c_binding, only: c_int32_t, c_int64_t, c_ptr, c_loc, c_null_ptr
  use fc_kinds, only: dp, i32, i64, FC_FLAT, FC_THREED, FC_SPHERE, &
                      FC_NDATA, FC_KDATA, FC_ZDATA, FC_VDATA, FC_GDATA, FC_TDATA, FC_QDATA, &
                      FC_ARC, FC_RLENS
  use fc_config, only: fc_cli_cfg_t, MAX_FILES, parse_cli_args, to_lower, resolve_gpu_controls
  use fc_io, only: fc_cat_data_t, free_cat_data, read_catalog_auto, write_corr_file
  use fc_estimators, only: fc_binning_t, fc_cat_stats_t, fc_corr_res_t, &
                           c_fc_set_omp_threads, c_fc_get_omp_threads, &
                           c_fc_set_gpu_precision, c_fc_set_gpu_deterministic, &
                           c_fc_field_create, c_fc_field_free, &
                           c_fc_corr2_process_auto, c_fc_corr2_process_cross, &
                           prepare_cat_xyz_and_stats, merge_multi_cat_var, &
                           resolve_binning, get_minmax_size, finalize_corr, compute_nn_xi, &
                           compute_mapsq_cols, compute_nmap_and_norm_cols, &
                           aperture_kernels_crittenden, aperture_kernels_schneider
  implicit none

  type :: fc_cat_group_t
    integer :: nc = 0
    integer(i32) :: coord = FC_FLAT
    type(fc_cat_data_t), allocatable :: cats(:)
    type(fc_cat_stats_t), allocatable :: stats(:)
    integer(i32) :: handles(MAX_FILES, 0:6) = -1_i32
    real(dp) :: h_minsize(MAX_FILES, 0:6) = -1.0_dp
    real(dp) :: h_maxsize(MAX_FILES, 0:6) = -1.0_dp
  end type fc_cat_group_t

  type(fc_cli_cfg_t) :: cfg
  type(fc_cat_group_t) :: cat1, cat2, rand1, rand2
  integer(i32) :: rc, n_cpu, mintop_eff, gpu_prec_mode, gpu_det_flag

  call parse_cli_args(cfg)
  ! Explicit invalid gpu_precision / gpu_deterministic keys are fatal; invalid FCORR_GPU_* env
  ! values warn on stderr and fall back to fp64 / 0 (same policy as fcorr.install()).
  call resolve_gpu_controls(cfg, gpu_prec_mode, gpu_det_flag)
  call c_fc_set_gpu_precision(gpu_prec_mode)
  call c_fc_set_gpu_deterministic(gpu_det_flag)
  if (cfg%num_threads > 0_i32) then
    rc = c_fc_set_omp_threads(cfg%num_threads)
  end if
  n_cpu = max(1_i32, c_fc_get_omp_threads())
  if (cfg%min_top >= 0_i32) then
    mintop_eff = cfg%min_top
  else
    mintop_eff = max(3_i32, 32_i32 - leadz(max(1_i32, n_cpu - 1_i32)))
  end if

  if (cfg%nfiles1 <= 0) then
    write(0, '(a)') 'ERROR: Either file_name or file_list is required.'
    stop 1
  end if
  call load_group(cfg%files1, cfg%nfiles1, 1, .false., cat1)
  if (cfg%nfiles2 > 0) call load_group(cfg%files2, cfg%nfiles2, 2, .false., cat2)
  if (cfg%nrfiles1 > 0) call load_group(cfg%rfiles1, cfg%nrfiles1, 1, .true., rand1)
  if (cfg%nrfiles2 > 0) call load_group(cfg%rfiles2, cfg%nrfiles2, 2, .true., rand2)

  ! Execution order matching TreeCorr's exec_corr2.py
  if (len_trim(cfg%nn_file_name) > 0) call run_nn(cfg%nn_file_name)
  if (len_trim(cfg%nk_file_name) > 0) call run_n_cross('NK', FC_KDATA, cfg%nk_statistic, cfg%nk_file_name)
  if (len_trim(cfg%kk_file_name) > 0) call run_simple_auto_or_cross('KK', FC_KDATA, FC_KDATA, 1_i32, cfg%kk_file_name)
  if (len_trim(cfg%ng_file_name) > 0 .or. len_trim(cfg%nm_file_name) > 0 .or. len_trim(cfg%norm_file_name) > 0) then
    call run_ng_suite()
  end if
  if (len_trim(cfg%kg_file_name) > 0) call run_k_spin('KG', FC_GDATA, cfg%kg_file_name)
  if (len_trim(cfg%gg_file_name) > 0 .or. len_trim(cfg%m2_file_name) > 0) call run_gg_suite()
  if (len_trim(cfg%nz_file_name) > 0) call run_n_cross('NZ', FC_ZDATA, cfg%nz_statistic, cfg%nz_file_name)
  if (len_trim(cfg%kz_file_name) > 0) call run_k_spin('KZ', FC_ZDATA, cfg%kz_file_name)
  if (len_trim(cfg%zz_file_name) > 0) call run_simple_auto_or_cross('ZZ', FC_ZDATA, FC_ZDATA, 3_i32, cfg%zz_file_name)
  if (len_trim(cfg%nv_file_name) > 0) call run_n_cross('NV', FC_VDATA, cfg%nv_statistic, cfg%nv_file_name)
  if (len_trim(cfg%kv_file_name) > 0) call run_k_spin('KV', FC_VDATA, cfg%kv_file_name)
  if (len_trim(cfg%vv_file_name) > 0) call run_simple_auto_or_cross('VV', FC_VDATA, FC_VDATA, 3_i32, cfg%vv_file_name)
  if (len_trim(cfg%nt_file_name) > 0) call run_n_cross('NT', FC_TDATA, cfg%nt_statistic, cfg%nt_file_name)
  if (len_trim(cfg%kt_file_name) > 0) call run_k_spin('KT', FC_TDATA, cfg%kt_file_name)
  if (len_trim(cfg%tt_file_name) > 0) call run_simple_auto_or_cross('TT', FC_TDATA, FC_TDATA, 3_i32, cfg%tt_file_name)
  if (len_trim(cfg%nq_file_name) > 0) call run_n_cross('NQ', FC_QDATA, cfg%nq_statistic, cfg%nq_file_name)
  if (len_trim(cfg%kq_file_name) > 0) call run_k_spin('KQ', FC_QDATA, cfg%kq_file_name)
  if (len_trim(cfg%qq_file_name) > 0) call run_simple_auto_or_cross('QQ', FC_QDATA, FC_QDATA, 3_i32, cfg%qq_file_name)

  call free_group(cat1)
  call free_group(cat2)
  call free_group(rand1)
  call free_group(rand2)

contains

  ! Abort (stderr + exit status 1) on a failed C-API call before any output file is written.
  subroutine check_cli_rc(rc_in, context)
    integer(i32), intent(in) :: rc_in
    character(len=*), intent(in) :: context
    if (rc_in < 0_i32) then
      write(error_unit, '(a,a,a,i0)') 'ERROR: fcorr2: ', trim(context), ' failed with error code ', rc_in
      stop 1
    end if
  end subroutine check_cli_rc

  ! Abort (stderr + exit status 1) when fc_field_create returns an invalid handle (< 1).
  subroutine check_cli_handle(h, context)
    integer(i32), intent(in) :: h
    character(len=*), intent(in) :: context
    if (h < 1_i32) then
      write(error_unit, '(a,a,a,i0)') 'ERROR: fcorr2: ', trim(context), ' returned invalid field handle ', h
      stop 1
    end if
  end subroutine check_cli_handle

  subroutine load_group(files, nf, cat_num, is_rand, grp)
    character(len=*), intent(in) :: files(:)
    integer, intent(in) :: nf, cat_num
    logical, intent(in) :: is_rand
    type(fc_cat_group_t), intent(out) :: grp
    integer :: i
    grp%nc = nf
    allocate(grp%cats(nf), grp%stats(nf))
    grp%handles = -1_i32
    do i = 1, nf
      call read_catalog_auto(files(i), cfg, cat_num, is_rand, grp%cats(i))
      call prepare_cat_xyz_and_stats(grp%cats(i), cfg, grp%coord, grp%stats(i))
    end do
  end subroutine load_group

  subroutine free_group(grp)
    type(fc_cat_group_t), intent(inout) :: grp
    integer :: i, d
    integer(i32) :: frc
    do i = 1, grp%nc
      do d = 0, 6
        if (grp%handles(i, d) >= 1_i32) then
          frc = c_fc_field_free(grp%handles(i, d))
          grp%handles(i, d) = -1_i32
        end if
      end do
      call free_cat_data(grp%cats(i))
    end do
    if (allocated(grp%cats)) deallocate(grp%cats)
    if (allocated(grp%stats)) deallocate(grp%stats)
    grp%nc = 0
  end subroutine free_group

  subroutine ensure_handle(grp, idx, dtype, coord_ovr, minsize, maxsize, h)
    type(fc_cat_group_t), intent(inout), target :: grp
    integer, intent(in) :: idx
    integer(i32), intent(in) :: dtype, coord_ovr
    real(dp), intent(in) :: minsize, maxsize
    integer(i32), intent(out) :: h

    type(fc_cat_data_t), pointer :: c
    integer(i32) :: has_z, has_d1, has_d2, has_wpos, brute_i, frc
    real(dp), target :: dum(1)
    type(c_ptr) :: px, py, pz, pd1, pd2, pw, pwpos

    if (grp%handles(idx, dtype) >= 1_i32) then
      if (grp%h_minsize(idx, dtype) == minsize .and. grp%h_maxsize(idx, dtype) == maxsize) then
        h = grp%handles(idx, dtype)
        return
      else
        frc = c_fc_field_free(grp%handles(idx, dtype))
        grp%handles(idx, dtype) = -1_i32
      end if
    end if
    c => grp%cats(idx)
    dum = 0.0_dp
    has_z = merge(1_c_int32_t, 0_c_int32_t, allocated(c%z))
    has_d1 = merge(1_c_int32_t, 0_c_int32_t, (dtype == FC_KDATA .and. allocated(c%k)) .or. &
                                             (dtype > FC_KDATA .and. allocated(c%d1)))
    has_d2 = merge(1_c_int32_t, 0_c_int32_t, dtype > FC_KDATA .and. allocated(c%d2))
    has_wpos = merge(1_c_int32_t, 0_c_int32_t, allocated(c%wpos))
    brute_i = merge(1_c_int32_t, 0_c_int32_t, cfg%brute)

    px = c_loc(dum(1)); py = c_loc(dum(1)); pz = c_loc(dum(1))
    pd1 = c_loc(dum(1)); pd2 = c_loc(dum(1)); pw = c_loc(dum(1)); pwpos = c_loc(dum(1))
    if (c%n > 0_i64) then
      px = c_loc(c%x(1)); py = c_loc(c%y(1)); pw = c_loc(c%w(1))
      if (has_z /= 0_i32) pz = c_loc(c%z(1))
      if (has_wpos /= 0_i32) pwpos = c_loc(c%wpos(1))
      if (dtype == FC_KDATA .and. allocated(c%k)) then
        pd1 = c_loc(c%k(1))
      else if (dtype > FC_KDATA .and. allocated(c%d1)) then
        pd1 = c_loc(c%d1(1))
        if (has_d2 /= 0_i32) pd2 = c_loc(c%d2(1))
      end if
    end if

    h = c_fc_field_create(dtype, coord_ovr, max(0_i64, c%n), px, py, pz, has_z, &
          pd1, pd2, has_d1, has_d2, pw, pwpos, has_wpos, &
          minsize, maxsize, cfg%split_method, 0_i64, brute_i, mintop_eff, cfg%max_top)
    call check_cli_handle(h, 'fc_field_create')
    grp%handles(idx, dtype) = h
    grp%h_minsize(idx, dtype) = minsize
    grp%h_maxsize(idx, dtype) = maxsize
  end subroutine ensure_handle

  pure function coords_name(coord) result(s)
    integer(i32), intent(in) :: coord
    character(len=16) :: s
    if (coord == FC_FLAT) then
      s = 'flat'
    else if (coord == FC_SPHERE) then
      s = 'spherical'
    else
      s = '3d'
    end if
  end function coords_name

  subroutine alloc_corr_res(res, b, algo)
    type(fc_corr_res_t), intent(out) :: res
    type(fc_binning_t), intent(in) :: b
    integer(i32), intent(in) :: algo
    integer(i32) :: n
    n = b%total_bins
    res%nbins = n
    res%algo = algo
    res%tot = 0.0_dp
    allocate(res%rnom(n), res%logr(n), res%meanr(n), res%meanlogr(n), res%weight(n), res%npairs(n))
    res%rnom = b%rnom; res%logr = b%logr
    res%meanr = 0.0_dp; res%meanlogr = 0.0_dp; res%weight = 0.0_dp; res%npairs = 0.0_dp
    if (algo == 1_i32) then
      allocate(res%xi0(n), res%xi(n), res%varxi(n))
      res%xi0 = 0.0_dp; res%xi = 0.0_dp; res%varxi = 0.0_dp
    else if (algo == 2_i32) then
      allocate(res%xi0(n), res%xi1(n), res%xi(n), res%xi_im(n), res%varxi(n))
      res%xi0 = 0.0_dp; res%xi1 = 0.0_dp; res%xi = 0.0_dp; res%xi_im = 0.0_dp; res%varxi = 0.0_dp
    else if (algo == 3_i32) then
      allocate(res%xi0(n), res%xi1(n), res%xi2(n), res%xi3(n))
      allocate(res%xip(n), res%xip_im(n), res%xim(n), res%xim_im(n), res%varxip(n), res%varxim(n))
      res%xi0 = 0.0_dp; res%xi1 = 0.0_dp; res%xi2 = 0.0_dp; res%xi3 = 0.0_dp
      res%xip = 0.0_dp; res%xip_im = 0.0_dp; res%xim = 0.0_dp; res%xim_im = 0.0_dp
      res%varxip = 0.0_dp; res%varxim = 0.0_dp
    end if
  end subroutine alloc_corr_res

  subroutine process_group_auto(grp, dtype, b, algo, res, coord_eff)
    type(fc_cat_group_t), intent(inout) :: grp
    integer(i32), intent(in) :: dtype, algo
    type(fc_binning_t), intent(in) :: b
    type(fc_corr_res_t), intent(out), target :: res
    integer(i32), intent(out) :: coord_eff

    integer :: i, j
    integer(i32) :: h1, h2, rci
    integer(i64) :: dummy_n
    real(dp) :: dummy_v, sw1, f_minsize, f_maxsize
    real(dp), target :: dum(1)

    coord_eff = grp%coord
    call alloc_corr_res(res, b, algo)
    call get_minmax_size(b, cfg%metric, f_minsize, f_maxsize)
    dum = 0.0_dp

    do i = 1, grp%nc
      call ensure_handle(grp, i, dtype, coord_eff, f_minsize, f_maxsize, h1)
      if (algo == 0_i32) then
        rci = c_fc_corr2_process_auto(dtype, b%bin_type, b%rad_min_sep, b%rad_max_sep, b%nbins_1d, b%rad_bin_size, &
                b%b, b%a, cfg%min_rpar, cfg%max_rpar, cfg%xperiod, cfg%yperiod, cfg%zperiod, &
                h1, cfg%metric, 0_c_int32_t, c_null_ptr, c_null_ptr, c_null_ptr, c_null_ptr, &
                c_loc(res%meanr(1)), c_loc(res%meanlogr(1)), c_loc(res%weight(1)), c_loc(res%npairs(1)))
      else if (algo == 1_i32) then
        rci = c_fc_corr2_process_auto(dtype, b%bin_type, b%rad_min_sep, b%rad_max_sep, b%nbins_1d, b%rad_bin_size, &
                b%b, b%a, cfg%min_rpar, cfg%max_rpar, cfg%xperiod, cfg%yperiod, cfg%zperiod, &
                h1, cfg%metric, 0_c_int32_t, c_loc(res%xi0(1)), c_null_ptr, c_null_ptr, c_null_ptr, &
                c_loc(res%meanr(1)), c_loc(res%meanlogr(1)), c_loc(res%weight(1)), c_loc(res%npairs(1)))
      else
        rci = c_fc_corr2_process_auto(dtype, b%bin_type, b%rad_min_sep, b%rad_max_sep, b%nbins_1d, b%rad_bin_size, &
                b%b, b%a, cfg%min_rpar, cfg%max_rpar, cfg%xperiod, cfg%yperiod, cfg%zperiod, &
                h1, cfg%metric, 0_c_int32_t, c_loc(res%xi0(1)), c_loc(res%xi1(1)), &
                c_loc(res%xi2(1)), c_loc(res%xi3(1)), &
                c_loc(res%meanr(1)), c_loc(res%meanlogr(1)), c_loc(res%weight(1)), c_loc(res%npairs(1)))
      end if
      call check_cli_rc(rci, 'fc_corr2_process_auto')
      do j = i + 1, grp%nc
        call ensure_handle(grp, j, dtype, coord_eff, f_minsize, f_maxsize, h2)
        if (algo == 0_i32) then
          rci = c_fc_corr2_process_cross(dtype, dtype, b%bin_type, b%rad_min_sep, b%rad_max_sep, b%nbins_1d, b%rad_bin_size, &
                  b%b, b%a, cfg%min_rpar, cfg%max_rpar, cfg%xperiod, cfg%yperiod, cfg%zperiod, &
                  h1, h2, cfg%metric, 0_c_int32_t, c_null_ptr, c_null_ptr, c_null_ptr, c_null_ptr, &
                  c_loc(res%meanr(1)), c_loc(res%meanlogr(1)), c_loc(res%weight(1)), c_loc(res%npairs(1)))
        else if (algo == 1_i32) then
          rci = c_fc_corr2_process_cross(dtype, dtype, b%bin_type, b%rad_min_sep, b%rad_max_sep, b%nbins_1d, b%rad_bin_size, &
                  b%b, b%a, cfg%min_rpar, cfg%max_rpar, cfg%xperiod, cfg%yperiod, cfg%zperiod, &
                  h1, h2, cfg%metric, 0_c_int32_t, c_loc(res%xi0(1)), c_null_ptr, c_null_ptr, c_null_ptr, &
                  c_loc(res%meanr(1)), c_loc(res%meanlogr(1)), c_loc(res%weight(1)), c_loc(res%npairs(1)))
        else
          rci = c_fc_corr2_process_cross(dtype, dtype, b%bin_type, b%rad_min_sep, b%rad_max_sep, b%nbins_1d, b%rad_bin_size, &
                  b%b, b%a, cfg%min_rpar, cfg%max_rpar, cfg%xperiod, cfg%yperiod, cfg%zperiod, &
                  h1, h2, cfg%metric, 0_c_int32_t, c_loc(res%xi0(1)), c_loc(res%xi1(1)), &
                  c_loc(res%xi2(1)), c_loc(res%xi3(1)), &
                  c_loc(res%meanr(1)), c_loc(res%meanlogr(1)), c_loc(res%weight(1)), c_loc(res%npairs(1)))
        end if
        call check_cli_rc(rci, 'fc_corr2_process_cross')
      end do
    end do

    call merge_multi_cat_var(grp%stats, grp%nc, (dtype == FC_KDATA), (dtype > FC_KDATA), &
                             sw1, dummy_n, dummy_v)
    ! TreeCorr Corr2._process_all_auto sets tot = 0.5 * sumw^2 across self and cross pairs.
    res%tot = 0.5_dp * (sw1 * sw1)
    call finalize_corr(res, b, coord_eff, cfg%metric, dummy_v, dummy_v, .true.)
  end subroutine process_group_auto

  subroutine process_group_cross(g1, g2, d1, d2, b, algo, res, coord_eff)
    type(fc_cat_group_t), intent(inout) :: g1, g2
    integer(i32), intent(in) :: d1, d2, algo
    type(fc_binning_t), intent(in) :: b
    type(fc_corr_res_t), intent(out), target :: res
    integer(i32), intent(out) :: coord_eff

    integer :: i, j
    integer(i32) :: h1, h2, rci, c1_use, c2_use
    integer(i64) :: dummy_n
    real(dp) :: sw1, sw2, v1, v2, f_minsize, f_maxsize

    c1_use = g1%coord; c2_use = g2%coord
    if (cfg%metric == FC_ARC .and. (c1_use == FC_SPHERE .or. c2_use == FC_SPHERE)) then
      c1_use = FC_SPHERE; c2_use = FC_SPHERE
    else if (cfg%metric == FC_RLENS .and. c1_use == FC_THREED) then
      c2_use = FC_THREED
    end if
    coord_eff = c1_use
    call alloc_corr_res(res, b, algo)
    call get_minmax_size(b, cfg%metric, f_minsize, f_maxsize)

    do i = 1, g1%nc
      call ensure_handle(g1, i, d1, c1_use, f_minsize, f_maxsize, h1)
      do j = 1, g2%nc
        call ensure_handle(g2, j, d2, c2_use, f_minsize, f_maxsize, h2)
        if (algo == 0_i32) then
          rci = c_fc_corr2_process_cross(d1, d2, b%bin_type, b%rad_min_sep, b%rad_max_sep, b%nbins_1d, b%rad_bin_size, &
                  b%b, b%a, cfg%min_rpar, cfg%max_rpar, cfg%xperiod, cfg%yperiod, cfg%zperiod, &
                  h1, h2, cfg%metric, 0_c_int32_t, c_null_ptr, c_null_ptr, c_null_ptr, c_null_ptr, &
                  c_loc(res%meanr(1)), c_loc(res%meanlogr(1)), c_loc(res%weight(1)), c_loc(res%npairs(1)))
        else if (algo == 1_i32) then
          rci = c_fc_corr2_process_cross(d1, d2, b%bin_type, b%rad_min_sep, b%rad_max_sep, b%nbins_1d, b%rad_bin_size, &
                  b%b, b%a, cfg%min_rpar, cfg%max_rpar, cfg%xperiod, cfg%yperiod, cfg%zperiod, &
                  h1, h2, cfg%metric, 0_c_int32_t, c_loc(res%xi0(1)), c_null_ptr, c_null_ptr, c_null_ptr, &
                  c_loc(res%meanr(1)), c_loc(res%meanlogr(1)), c_loc(res%weight(1)), c_loc(res%npairs(1)))
        else if (algo == 2_i32) then
          rci = c_fc_corr2_process_cross(d1, d2, b%bin_type, b%rad_min_sep, b%rad_max_sep, b%nbins_1d, b%rad_bin_size, &
                  b%b, b%a, cfg%min_rpar, cfg%max_rpar, cfg%xperiod, cfg%yperiod, cfg%zperiod, &
                  h1, h2, cfg%metric, 0_c_int32_t, c_loc(res%xi0(1)), c_loc(res%xi1(1)), c_null_ptr, c_null_ptr, &
                  c_loc(res%meanr(1)), c_loc(res%meanlogr(1)), c_loc(res%weight(1)), c_loc(res%npairs(1)))
        else
          rci = c_fc_corr2_process_cross(d1, d2, b%bin_type, b%rad_min_sep, b%rad_max_sep, b%nbins_1d, b%rad_bin_size, &
                  b%b, b%a, cfg%min_rpar, cfg%max_rpar, cfg%xperiod, cfg%yperiod, cfg%zperiod, &
                  h1, h2, cfg%metric, 0_c_int32_t, c_loc(res%xi0(1)), c_loc(res%xi1(1)), &
                  c_loc(res%xi2(1)), c_loc(res%xi3(1)), &
                  c_loc(res%meanr(1)), c_loc(res%meanlogr(1)), c_loc(res%weight(1)), c_loc(res%npairs(1)))
        end if
        call check_cli_rc(rci, 'fc_corr2_process_cross')
      end do
    end do

    call merge_multi_cat_var(g1%stats, g1%nc, (d1 == FC_KDATA), (d1 > FC_KDATA), sw1, dummy_n, v1)
    call merge_multi_cat_var(g2%stats, g2%nc, (d2 == FC_KDATA), (d2 > FC_KDATA), sw2, dummy_n, v2)
    res%tot = sw1 * sw2
    call finalize_corr(res, b, coord_eff, cfg%metric, v1, v2, (d1 /= FC_NDATA))
  end subroutine process_group_cross

  subroutine run_nn(out_path)
    character(len=*), intent(in) :: out_path
    type(fc_binning_t) :: b
    type(fc_corr_res_t) :: dd, rr, dr, rd
    integer(i32) :: coord_eff, n
    logical :: has_rr, has_dr, has_rd
    real(dp), allocatable :: xi(:), sig(:), rrw(:), drw(:), rdw(:), cols(:,:)
    character(len=32) :: cnames(10)
    integer :: ncols

    call resolve_binning(cfg, FC_NDATA, FC_NDATA, b)
    if (cat2%nc == 0) then
      call process_group_auto(cat1, FC_NDATA, b, 0_i32, dd, coord_eff)
    else
      call process_group_cross(cat1, cat2, FC_NDATA, FC_NDATA, b, 0_i32, dd, coord_eff)
    end if

    has_rr = (rand1%nc > 0)
    has_dr = .false.; has_rd = .false.
    if (has_rr) then
      if (cat2%nc == 0) then
        call process_group_auto(rand1, FC_NDATA, b, 0_i32, rr, coord_eff)
        if (trim(cfg%nn_statistic) == 'compensated') then
          has_dr = .true.
          call process_group_cross(cat1, rand1, FC_NDATA, FC_NDATA, b, 0_i32, dr, coord_eff)
        end if
      else
        call process_group_cross(rand1, rand2, FC_NDATA, FC_NDATA, b, 0_i32, rr, coord_eff)
        if (trim(cfg%nn_statistic) == 'compensated') then
          has_dr = .true.; has_rd = .true.
          call process_group_cross(cat1, rand2, FC_NDATA, FC_NDATA, b, 0_i32, dr, coord_eff)
          call process_group_cross(rand1, cat2, FC_NDATA, FC_NDATA, b, 0_i32, rd, coord_eff)
        end if
      end if
    end if

    n = dd%nbins
    allocate(xi(n), sig(n), rrw(n), drw(n), rdw(n), cols(n, 10))
    call compute_nn_xi(dd, rr, dr, rd, has_rr, has_dr, has_rd, xi, sig, rrw, drw, rdw)

    cols(:, 1) = dd%rnom; cols(:, 2) = dd%meanr; cols(:, 3) = dd%meanlogr
    cnames(1:3) = ['r_nom   ', 'meanr   ', 'meanlogr']
    if (has_rr) then
      cnames(4:6) = ['xi      ', 'sigma_xi', 'DD      ']
      cols(:, 4) = xi; cols(:, 5) = sig; cols(:, 6) = dd%weight
      if (has_dr .and. has_rd) then
        cnames(7:10) = ['RR    ', 'DR    ', 'RD    ', 'npairs']
        cols(:, 7) = rrw; cols(:, 8) = drw; cols(:, 9) = rdw; cols(:, 10) = dd%npairs
        ncols = 10
      else if (has_dr) then
        cnames(7:9) = ['RR    ', 'DR    ', 'npairs']
        cols(:, 7) = rrw; cols(:, 8) = drw; cols(:, 9) = dd%npairs
        ncols = 9
      else
        cnames(7:8) = ['RR    ', 'npairs']
        cols(:, 7) = rrw; cols(:, 8) = dd%npairs
        ncols = 8
      end if
    else
      cnames(4:5) = ['DD    ', 'npairs']
      cols(:, 4) = dd%weight; cols(:, 5) = dd%npairs
      ncols = 5
    end if

    call write_corr_file(out_path, cnames(1:ncols), cols(:, 1:ncols), n, ncols, cfg%precision, &
                         'NN', trim(coords_name(coord_eff)), trim(cfg%metric_str), b%min_sep, b%max_sep, b%nbins_1d)
  end subroutine run_nn

  subroutine run_n_cross(code, d2, stat_cfg, out_path)
    character(len=*), intent(in) :: code, stat_cfg, out_path
    integer(i32), intent(in) :: d2
    type(fc_binning_t) :: b
    type(fc_corr_res_t) :: main_r, rnd_r
    integer(i32) :: coord_eff, algo, n, ncols
    real(dp), allocatable :: cols(:,:), xi(:), xi_im(:), sig(:)
    character(len=32) :: cnames(8)
    logical :: do_comp

    algo = merge(1_i32, 2_i32, d2 == FC_KDATA)
    call resolve_binning(cfg, FC_NDATA, d2, b)
    call process_group_cross(cat1, cat2, FC_NDATA, d2, b, algo, main_r, coord_eff)

    n = main_r%nbins
    allocate(xi(n), xi_im(n), sig(n))
    xi = main_r%xi
    if (algo == 2_i32) xi_im = main_r%xi_im
    sig = sqrt(max(0.0_dp, main_r%varxi))

    do_comp = (rand1%nc > 0 .and. trim(stat_cfg) /= 'simple')
    if (do_comp) then
      call process_group_cross(rand1, cat2, FC_NDATA, d2, b, algo, rnd_r, coord_eff)
      xi = xi - rnd_r%xi
      if (algo == 2_i32) xi_im = xi_im - rnd_r%xi_im
      sig = sqrt(max(0.0_dp, main_r%varxi + rnd_r%varxi))
    end if

    if (trim(code) == 'NK') then
      ncols = 7
      cnames(1:7) = ['r_nom   ', 'meanr   ', 'meanlogr', 'kappa   ', 'sigma   ', 'weight  ', 'npairs  ']
      allocate(cols(n, 7))
      cols(:, 4) = xi; cols(:, 5) = sig; cols(:, 6) = main_r%weight; cols(:, 7) = main_r%npairs
    else
      ncols = 8
      select case (trim(code))
      case ('NZ'); cnames(1:8) = ['r_nom   ', 'meanr   ', 'meanlogr', 'z_real  ', 'z_imag  ', 'sigma   ', 'weight  ', 'npairs  ']
      case ('NV'); cnames(1:8) = ['r_nom   ', 'meanr   ', 'meanlogr', 'vR      ', 'vT      ', 'sigma   ', 'weight  ', 'npairs  ']
      case ('NT'); cnames(1:8) = ['r_nom   ', 'meanr   ', 'meanlogr', 'tR      ', 'tR_im   ', 'sigma   ', 'weight  ', 'npairs  ']
      case ('NQ'); cnames(1:8) = ['r_nom   ', 'meanr   ', 'meanlogr', 'qR      ', 'qR_im   ', 'sigma   ', 'weight  ', 'npairs  ']
      case default; cnames(1:8) = ['r_nom   ', 'meanr   ', 'meanlogr', 'gamT    ', 'gamX    ', 'sigma   ', 'weight  ', 'npairs  ']
      end select
      allocate(cols(n, 8))
      cols(:, 4) = xi; cols(:, 5) = xi_im; cols(:, 6) = sig; cols(:, 7) = main_r%weight; cols(:, 8) = main_r%npairs
    end if
    cols(:, 1) = main_r%rnom; cols(:, 2) = main_r%meanr; cols(:, 3) = main_r%meanlogr
    call write_corr_file(out_path, cnames(1:ncols), cols, n, ncols, cfg%precision, &
                         trim(code), trim(coords_name(coord_eff)), trim(cfg%metric_str), b%min_sep, b%max_sep, b%nbins_1d)
  end subroutine run_n_cross

  subroutine run_k_spin(code, d2, out_path)
    character(len=*), intent(in) :: code, out_path
    integer(i32), intent(in) :: d2
    type(fc_binning_t) :: b
    type(fc_corr_res_t) :: r
    integer(i32) :: coord_eff, n
    real(dp), allocatable :: cols(:,:)
    character(len=32) :: cnames(8)

    call resolve_binning(cfg, FC_KDATA, d2, b)
    call process_group_cross(cat1, cat2, FC_KDATA, d2, b, 2_i32, r, coord_eff)
    n = r%nbins
    allocate(cols(n, 8))
    if (trim(code) == 'KG') then
      cnames = ['r_nom   ', 'meanr   ', 'meanlogr', 'kgamT   ', 'kgamX   ', 'sigma   ', 'weight  ', 'npairs  ']
    else
      cnames = ['r_nom   ', 'meanr   ', 'meanlogr', 'xi      ', 'xi_im   ', 'sigma   ', 'weight  ', 'npairs  ']
    end if
    cols(:, 1) = r%rnom; cols(:, 2) = r%meanr; cols(:, 3) = r%meanlogr
    cols(:, 4) = r%xi; cols(:, 5) = r%xi_im
    cols(:, 6) = sqrt(max(0.0_dp, r%varxi))
    cols(:, 7) = r%weight; cols(:, 8) = r%npairs
    call write_corr_file(out_path, cnames, cols, n, 8, cfg%precision, &
                         trim(code), trim(coords_name(coord_eff)), trim(cfg%metric_str), b%min_sep, b%max_sep, b%nbins_1d)
  end subroutine run_k_spin

  subroutine run_simple_auto_or_cross(code, d1, d2, algo, out_path)
    character(len=*), intent(in) :: code, out_path
    integer(i32), intent(in) :: d1, d2, algo
    type(fc_binning_t) :: b
    type(fc_corr_res_t) :: r
    integer(i32) :: coord_eff, n, ncols
    real(dp), allocatable :: cols(:,:)
    character(len=32) :: cnames(11)

    call resolve_binning(cfg, d1, d2, b)
    if (cat2%nc == 0) then
      call process_group_auto(cat1, d1, b, algo, r, coord_eff)
    else
      call process_group_cross(cat1, cat2, d1, d2, b, algo, r, coord_eff)
    end if
    n = r%nbins
    if (algo == 1_i32) then
      ncols = 7
      cnames(1:7) = ['r_nom   ', 'meanr   ', 'meanlogr', 'xi      ', 'sigma_xi', 'weight  ', 'npairs  ']
      allocate(cols(n, 7))
      cols(:, 4) = r%xi; cols(:, 5) = sqrt(max(0.0_dp, r%varxi))
      cols(:, 6) = r%weight; cols(:, 7) = r%npairs
    else
      ncols = 11
      cnames(1:11) = ['r_nom    ', 'meanr    ', 'meanlogr ', 'xip      ', 'xim      ', &
                      'xip_im   ', 'xim_im   ', 'sigma_xip', 'sigma_xim', 'weight   ', 'npairs   ']
      allocate(cols(n, 11))
      cols(:, 4) = r%xip; cols(:, 5) = r%xim; cols(:, 6) = r%xip_im; cols(:, 7) = r%xim_im
      cols(:, 8) = sqrt(max(0.0_dp, r%varxip)); cols(:, 9) = sqrt(max(0.0_dp, r%varxim))
      cols(:, 10) = r%weight; cols(:, 11) = r%npairs
    end if
    cols(:, 1) = r%rnom; cols(:, 2) = r%meanr; cols(:, 3) = r%meanlogr
    call write_corr_file(out_path, cnames(1:ncols), cols, n, ncols, cfg%precision, &
                         trim(code), trim(coords_name(coord_eff)), trim(cfg%metric_str), b%min_sep, b%max_sep, b%nbins_1d)
  end subroutine run_simple_auto_or_cross

  subroutine run_gg_suite()
    type(fc_binning_t) :: b
    type(fc_corr_res_t) :: r
    integer(i32) :: coord_eff, n
    real(dp), allocatable :: cols(:,:), m2_cols(:,:)
    character(len=32) :: cnames(11), m2_names(8)

    call resolve_binning(cfg, FC_GDATA, FC_GDATA, b)
    if (cat2%nc == 0) then
      call process_group_auto(cat1, FC_GDATA, b, 3_i32, r, coord_eff)
    else
      call process_group_cross(cat1, cat2, FC_GDATA, FC_GDATA, b, 3_i32, r, coord_eff)
    end if
    n = r%nbins
    if (len_trim(cfg%gg_file_name) > 0) then
      cnames = ['r_nom    ', 'meanr    ', 'meanlogr ', 'xip      ', 'xim      ', &
                'xip_im   ', 'xim_im   ', 'sigma_xip', 'sigma_xim', 'weight   ', 'npairs   ']
      allocate(cols(n, 11))
      cols(:, 1) = r%rnom; cols(:, 2) = r%meanr; cols(:, 3) = r%meanlogr
      cols(:, 4) = r%xip; cols(:, 5) = r%xim; cols(:, 6) = r%xip_im; cols(:, 7) = r%xim_im
      cols(:, 8) = sqrt(max(0.0_dp, r%varxip)); cols(:, 9) = sqrt(max(0.0_dp, r%varxim))
      cols(:, 10) = r%weight; cols(:, 11) = r%npairs
      call write_corr_file(cfg%gg_file_name, cnames, cols, n, 11, cfg%precision, &
                           'GG', trim(coords_name(coord_eff)), trim(cfg%metric_str), b%min_sep, b%max_sep, b%nbins_1d)
    end if
    if (len_trim(cfg%m2_file_name) > 0) then
      m2_names = ['R      ', 'Mapsq  ', 'Mxsq   ', 'MMxa   ', 'MMxb   ', 'sig_map', 'Gamsq  ', 'sig_gam']
      allocate(m2_cols(n, 8))
      call compute_mapsq_cols(r, b, cfg%m2_uform, m2_cols)
      call write_corr_file(cfg%m2_file_name, m2_names, m2_cols, n, 8, cfg%precision, &
                           'GG', trim(coords_name(coord_eff)), trim(cfg%metric_str), b%min_sep, b%max_sep, b%nbins_1d)
    end if
  end subroutine run_gg_suite

  subroutine run_ng_suite()
    type(fc_binning_t) :: b, b_dd
    type(fc_corr_res_t) :: ng, rg, gg, dd, rr, dr, rd_dum
    integer(i32) :: coord_eff, n, i, j
    real(dp), allocatable :: cols(:,:), xi(:), xi_im(:), vxi(:), rrw(:), drw(:), rdw(:)
    real(dp), allocatable :: dd_xi(:), dd_sig(:), napsq(:), vnapsq(:), nm_cols(:,:), norm_cols(:,:)
    character(len=32) :: cnames(8), nm_names(4), norm_names(12)
    logical :: do_comp, has_nm, has_norm, has_dr, is_sch
    real(dp) :: s, tp, tm, tx, sp_g, sm_g, bs

    has_nm = (len_trim(cfg%nm_file_name) > 0)
    has_norm = (len_trim(cfg%norm_file_name) > 0)

    call resolve_binning(cfg, FC_NDATA, FC_GDATA, b)
    call process_group_cross(cat1, cat2, FC_NDATA, FC_GDATA, b, 2_i32, ng, coord_eff)
    n = ng%nbins
    allocate(xi(n), xi_im(n), vxi(n))
    xi = ng%xi; xi_im = ng%xi_im; vxi = ng%varxi

    do_comp = (rand1%nc > 0 .and. trim(cfg%ng_statistic) /= 'simple')
    if (do_comp) then
      call process_group_cross(rand1, cat2, FC_NDATA, FC_GDATA, b, 2_i32, rg, coord_eff)
      xi = xi - rg%xi
      xi_im = xi_im - rg%xi_im
      vxi = ng%varxi + rg%varxi
    end if

    if (len_trim(cfg%ng_file_name) > 0) then
      cnames = ['r_nom   ', 'meanr   ', 'meanlogr', 'gamT    ', 'gamX    ', 'sigma   ', 'weight  ', 'npairs  ']
      allocate(cols(n, 8))
      cols(:, 1) = ng%rnom; cols(:, 2) = ng%meanr; cols(:, 3) = ng%meanlogr
      cols(:, 4) = xi; cols(:, 5) = xi_im; cols(:, 6) = sqrt(max(0.0_dp, vxi))
      cols(:, 7) = ng%weight; cols(:, 8) = ng%npairs
      call write_corr_file(cfg%ng_file_name, cnames, cols, n, 8, cfg%precision, &
                           'NG', trim(coords_name(coord_eff)), trim(cfg%metric_str), b%min_sep, b%max_sep, b%nbins_1d)
    end if

    if (has_nm .or. has_norm) then
      allocate(napsq(n), vnapsq(n), nm_cols(n, 4), norm_cols(n, 12))
      napsq = 0.0_dp; vnapsq = 0.0_dp
      if (has_norm) then
        call process_group_auto(cat2, FC_GDATA, b, 3_i32, gg, coord_eff)
        call resolve_binning(cfg, FC_NDATA, FC_NDATA, b_dd)
        call process_group_auto(cat1, FC_NDATA, b_dd, 0_i32, dd, coord_eff)
        call process_group_auto(rand1, FC_NDATA, b_dd, 0_i32, rr, coord_eff)
        has_dr = (trim(cfg%nn_statistic) == 'compensated')
        if (has_dr) call process_group_cross(cat1, rand1, FC_NDATA, FC_NDATA, b_dd, 0_i32, dr, coord_eff)

        allocate(dd_xi(n), dd_sig(n), rrw(n), drw(n), rdw(n))
        call compute_nn_xi(dd, rr, dr, rd_dum, .true., has_dr, .false., dd_xi, dd_sig, rrw, drw, rdw)
        is_sch = (to_lower(trim(cfg%m2_uform)) == 'schneider')
        bs = b_dd%bin_size
        do i = 1_i32, n
          do j = 1_i32, n
            s = dd%meanr(j) / dd%rnom(i)
            if (is_sch) then
              call aperture_kernels_schneider(s, tp, tm, tx, sp_g, sm_g)
            else
              call aperture_kernels_crittenden(s, tp, tm, tx)
            end if
            napsq(i) = napsq(i) + bs * tp * dd_xi(j)
            vnapsq(i) = vnapsq(i) + (bs * tp * dd_sig(j)) ** 2
          end do
        end do
      end if

      call compute_nmap_and_norm_cols(xi, xi_im, vxi, ng%meanr, ng%rnom, b%bin_size, &
                                      has_norm, gg, napsq, vnapsq, cfg%m2_uform, nm_cols, norm_cols)
      if (has_nm) then
        nm_names = ['R       ', 'NMap    ', 'NMx     ', 'sig_nmap']
        call write_corr_file(cfg%nm_file_name, nm_names, nm_cols, n, 4, cfg%precision, &
                             'NG', trim(coords_name(coord_eff)), trim(cfg%metric_str), b%min_sep, b%max_sep, b%nbins_1d)
      end if
      if (has_norm) then
        norm_names = ['R        ', 'NMap     ', 'NMx      ', 'sig_nmap ', 'Napsq    ', 'sig_napsq', &
                      'Mapsq    ', 'sig_mapsq', 'NMap_norm', 'sig_norm ', 'Nsq_Mapsq', 'sig_nn_mm']
        call write_corr_file(cfg%norm_file_name, norm_names, norm_cols, n, 12, cfg%precision, &
                             'NG', trim(coords_name(coord_eff)), trim(cfg%metric_str), b%min_sep, b%max_sep, b%nbins_1d)
      end if
    end if
  end subroutine run_ng_suite

end program fcorr2_main
