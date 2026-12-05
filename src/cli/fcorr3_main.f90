! Standalone pure-Fortran CLI entry point (fcorr3_cpu / fcorr3_gpu / fcorr3).
! Zero libpython linkage; matches TreeCorr 5.1.4 corr3 config files and columns.
program fcorr3_main
  use iso_fortran_env, only: error_unit
  use iso_c_binding, only: c_int32_t, c_int64_t, c_double, c_ptr, c_loc, c_null_ptr
  use fc_kinds, only: dp, i32, i64, FC_PI, FC_TWOPI, FC_FLAT, FC_THREED, FC_SPHERE, &
                      FC_NDATA, FC_KDATA, FC_GDATA, &
                      FC_EUCLIDEAN, FC_RLENS, FC_ARC, FC_LOGRUV, FC_LOGSAS, FC_LOGMULTIPOLE
  use fc_config, only: MAX_FILES, MAX_STR, fc_cli_cfg_t, parse_cli_args, resolve_gpu_controls
  use fc_io, only: fc_cat_data_t, free_cat_data, read_catalog_auto, write_corr_file
  use fc_estimators, only: fc_cat_stats_t, c_fc_set_omp_threads, c_fc_get_omp_threads, &
                           c_fc_set_gpu_precision, c_fc_set_gpu_deterministic, &
                           c_fc_field_create, c_fc_field_free, prepare_cat_xyz_and_stats, &
                           merge_multi_cat_var
  use fc_estimators3, only: fc_binning3_t, fc_corr3_res_t, alloc_corr3_res, resolve_binning3, &
                            get_minmax_size3, finalize_corr3, to_sas_corr3, &
                            compute_nnn_zeta3, compute_map3_cols, &
                            c_fc_corr3_process_auto, c_fc_corr3_process_cross12, &
                            c_fc_corr3_process_cross21, c_fc_corr3_process_cross
  implicit none

  type :: fc_cat_group_t
    integer :: nc = 0
    integer(i32) :: coord = FC_FLAT
    type(fc_cat_data_t), allocatable :: cats(:)
    type(fc_cat_stats_t), allocatable :: stats(:)
    integer(i32), allocatable :: handles(:,:)
    real(dp), allocatable :: h_minsize(:,:), h_maxsize(:,:)
  end type fc_cat_group_t

  type(fc_cli_cfg_t) :: cfg
  type(fc_cat_group_t) :: cat1, cat2, cat3, rand1
  integer(i32) :: rc, gpu_prec_mode, gpu_det_flag

  call parse_cli_args(cfg, 'fcorr3')
  ! Explicit invalid gpu_precision / gpu_deterministic keys are fatal; invalid FCORR_GPU_* env
  ! values warn on stderr and fall back to fp64 / 0 (same policy as fcorr.install()).
  call resolve_gpu_controls(cfg, gpu_prec_mode, gpu_det_flag)
  call c_fc_set_gpu_precision(gpu_prec_mode)
  call c_fc_set_gpu_deterministic(gpu_det_flag)
  if (cfg%num_threads > 0_i32) rc = c_fc_set_omp_threads(cfg%num_threads)

  if (cfg%nfiles1 <= 0) then
    write(0, '(a)') 'ERROR: file_name or file_list is required'
    stop 1
  end if
  if (cfg%nfiles2 == 0 .and. cfg%nfiles3 > 0) then
    write(0, '(a)') 'ERROR: file_name3 is invalid without file_name2'
    stop 1
  end if

  call load_cat_group(cfg%files1, cfg%nfiles1, 1, .false., cat1)
  if (cfg%nfiles2 > 0) call load_cat_group(cfg%files2, cfg%nfiles2, 2, .false., cat2)
  if (cfg%nfiles3 > 0) call load_cat_group(cfg%files3, cfg%nfiles3, 3, .false., cat3)
  if (cfg%nrfiles1 > 0) call load_cat_group(cfg%rfiles1, cfg%nrfiles1, 1, .true., rand1)

  if (len_trim(cfg%ggg_file_name) > 0 .or. len_trim(cfg%m3_file_name) > 0) then
    call run_corr3_job(FC_GDATA, FC_GDATA, FC_GDATA, 'GGG', cfg%ggg_file_name, .false., cfg%m3_file_name)
  end if
  if (len_trim(cfg%nnn_file_name) > 0) call run_nnn_job()
  if (len_trim(cfg%kkk_file_name) > 0) call run_corr3_job(FC_KDATA, FC_KDATA, FC_KDATA, 'KKK', cfg%kkk_file_name, .false., '')

  if (len_trim(cfg%nnk_file_name) > 0) call run_corr3_job(FC_NDATA, FC_NDATA, FC_KDATA, 'NNK', cfg%nnk_file_name, .false., '')
  if (len_trim(cfg%nkn_file_name) > 0) call run_corr3_job(FC_NDATA, FC_KDATA, FC_NDATA, 'NKN', cfg%nkn_file_name, .false., '')
  if (len_trim(cfg%knn_file_name) > 0) call run_corr3_job(FC_KDATA, FC_NDATA, FC_NDATA, 'KNN', cfg%knn_file_name, .false., '')

  if (len_trim(cfg%nkk_file_name) > 0) call run_corr3_job(FC_NDATA, FC_KDATA, FC_KDATA, 'NKK', cfg%nkk_file_name, .false., '')
  if (len_trim(cfg%knk_file_name) > 0) call run_corr3_job(FC_KDATA, FC_NDATA, FC_KDATA, 'KNK', cfg%knk_file_name, .false., '')
  if (len_trim(cfg%kkn_file_name) > 0) call run_corr3_job(FC_KDATA, FC_KDATA, FC_NDATA, 'KKN', cfg%kkn_file_name, .false., '')

  if (len_trim(cfg%nng_file_name) > 0) call run_corr3_job(FC_NDATA, FC_NDATA, FC_GDATA, 'NNG', cfg%nng_file_name, .false., '')
  if (len_trim(cfg%ngn_file_name) > 0) call run_corr3_job(FC_NDATA, FC_GDATA, FC_NDATA, 'NGN', cfg%ngn_file_name, .false., '')
  if (len_trim(cfg%gnn_file_name) > 0) call run_corr3_job(FC_GDATA, FC_NDATA, FC_NDATA, 'GNN', cfg%gnn_file_name, .false., '')

  if (len_trim(cfg%ngg_file_name) > 0) call run_corr3_job(FC_NDATA, FC_GDATA, FC_GDATA, 'NGG', cfg%ngg_file_name, .false., '')
  if (len_trim(cfg%gng_file_name) > 0) call run_corr3_job(FC_GDATA, FC_NDATA, FC_GDATA, 'GNG', cfg%gng_file_name, .false., '')
  if (len_trim(cfg%ggn_file_name) > 0) call run_corr3_job(FC_GDATA, FC_GDATA, FC_NDATA, 'GGN', cfg%ggn_file_name, .false., '')

  if (len_trim(cfg%kkg_file_name) > 0) call run_corr3_job(FC_KDATA, FC_KDATA, FC_GDATA, 'KKG', cfg%kkg_file_name, .false., '')
  if (len_trim(cfg%kgk_file_name) > 0) call run_corr3_job(FC_KDATA, FC_GDATA, FC_KDATA, 'KGK', cfg%kgk_file_name, .false., '')
  if (len_trim(cfg%gkk_file_name) > 0) call run_corr3_job(FC_GDATA, FC_KDATA, FC_KDATA, 'GKK', cfg%gkk_file_name, .false., '')

  if (len_trim(cfg%kgg_file_name) > 0) call run_corr3_job(FC_KDATA, FC_GDATA, FC_GDATA, 'KGG', cfg%kgg_file_name, .false., '')
  if (len_trim(cfg%gkg_file_name) > 0) call run_corr3_job(FC_GDATA, FC_KDATA, FC_GDATA, 'GKG', cfg%gkg_file_name, .false., '')
  if (len_trim(cfg%ggk_file_name) > 0) call run_corr3_job(FC_GDATA, FC_GDATA, FC_KDATA, 'GGK', cfg%ggk_file_name, .false., '')

  call free_cat_group(cat1)
  call free_cat_group(cat2)
  call free_cat_group(cat3)
  call free_cat_group(rand1)

contains

  ! Abort (stderr + exit status 1) on a failed C-API call before any output file is written.
  subroutine check_cli_rc(rc_in, context)
    integer(i32), intent(in) :: rc_in
    character(len=*), intent(in) :: context
    if (rc_in < 0_i32) then
      write(error_unit, '(a,a,a,i0)') 'ERROR: fcorr3: ', trim(context), ' failed with error code ', rc_in
      stop 1
    end if
  end subroutine check_cli_rc

  ! Abort (stderr + exit status 1) when fc_field_create returns an invalid handle (< 1).
  subroutine check_cli_handle(h, context)
    integer(i32), intent(in) :: h
    character(len=*), intent(in) :: context
    if (h < 1_i32) then
      write(error_unit, '(a,a,a,i0)') 'ERROR: fcorr3: ', trim(context), ' returned invalid field handle ', h
      stop 1
    end if
  end subroutine check_cli_handle

  subroutine load_cat_group(files, nfiles, cat_num, is_rand, grp)
    character(len=*), intent(in) :: files(:)
    integer, intent(in) :: nfiles, cat_num
    logical, intent(in) :: is_rand
    type(fc_cat_group_t), intent(out) :: grp

    integer :: i
    integer(i32) :: c_i

    grp%nc = nfiles
    if (nfiles <= 0) return
    allocate(grp%cats(nfiles), grp%stats(nfiles))
    allocate(grp%handles(nfiles, 0:6), grp%h_minsize(nfiles, 0:6), grp%h_maxsize(nfiles, 0:6))
    grp%handles = -1_i32
    grp%h_minsize = -1.0_dp
    grp%h_maxsize = -1.0_dp
    do i = 1, nfiles
      call read_catalog_auto(files(i), cfg, cat_num, is_rand, grp%cats(i))
      call prepare_cat_xyz_and_stats(grp%cats(i), cfg, c_i, grp%stats(i))
      if (i == 1) grp%coord = c_i
    end do
  end subroutine load_cat_group

  subroutine free_cat_group(grp)
    type(fc_cat_group_t), intent(inout) :: grp
    integer :: i, dt
    integer(i32) :: rci
    if (allocated(grp%handles)) then
      do i = 1, grp%nc
        do dt = 0, 6
          if (grp%handles(i, dt) >= 1_i32) rci = c_fc_field_free(grp%handles(i, dt))
        end do
      end do
      deallocate(grp%handles, grp%h_minsize, grp%h_maxsize)
    end if
    if (allocated(grp%cats)) then
      do i = 1, grp%nc
        call free_cat_data(grp%cats(i))
      end do
      deallocate(grp%cats, grp%stats)
    end if
    grp%nc = 0
  end subroutine free_cat_group

  subroutine ensure_handle(grp, idx, dtype, coord_use, minsize, maxsize, handle)
    type(fc_cat_group_t), intent(inout), target :: grp
    integer, intent(in) :: idx
    integer(i32), intent(in) :: dtype, coord_use
    real(dp), intent(in) :: minsize, maxsize
    integer(i32), intent(out) :: handle

    integer(i32) :: h, brute_i, mintop_eff, has_z, has_d1, has_d2, has_wp, ncpu, tval
    type(c_ptr) :: zp, d1p, d2p, wp, wpp

    if (grp%handles(idx, dtype) >= 1_i32) then
      if (abs(grp%h_minsize(idx, dtype) - minsize) <= 1.0e-14_dp .and. &
          abs(grp%h_maxsize(idx, dtype) - maxsize) <= 1.0e-14_dp) then
        handle = grp%handles(idx, dtype)
        return
      end if
      h = c_fc_field_free(grp%handles(idx, dtype))
      grp%handles(idx, dtype) = -1_i32
    end if

    zp = c_null_ptr; has_z = 0_c_int32_t
    if (allocated(grp%cats(idx)%z) .and. coord_use /= FC_FLAT) then
      zp = c_loc(grp%cats(idx)%z(1))
      has_z = 1_c_int32_t
    end if

    wp = c_loc(grp%cats(idx)%w(1))
    wpp = c_null_ptr; has_wp = 0_c_int32_t
    if (grp%cats(idx)%has_wpos) then
      wpp = c_loc(grp%cats(idx)%wpos(1))
      has_wp = 1_c_int32_t
    end if

    d1p = c_null_ptr; d2p = c_null_ptr; has_d1 = 0_c_int32_t; has_d2 = 0_c_int32_t
    if (dtype == FC_KDATA) then
      if (allocated(grp%cats(idx)%k)) then
        d1p = c_loc(grp%cats(idx)%k(1)); has_d1 = 1_c_int32_t
      end if
    else if (dtype > FC_KDATA) then
      if (allocated(grp%cats(idx)%d1) .and. allocated(grp%cats(idx)%d2)) then
        d1p = c_loc(grp%cats(idx)%d1(1)); d2p = c_loc(grp%cats(idx)%d2(1))
        has_d1 = 1_c_int32_t; has_d2 = 1_c_int32_t
      end if
    end if

    brute_i = merge(1_c_int32_t, 0_c_int32_t, cfg%brute)
    if (cfg%min_top < 0_i32) then
      ncpu = c_fc_get_omp_threads()
      mintop_eff = 0_i32
      tval = max(0_i32, ncpu - 1_i32)
      do while (tval > 0_i32)
        mintop_eff = mintop_eff + 1_i32
        tval = ishft(tval, -1)
      end do
      mintop_eff = max(3_i32, mintop_eff)
    else
      mintop_eff = cfg%min_top
    end if
    mintop_eff = min(mintop_eff, cfg%max_top)
    h = c_fc_field_create(dtype, coord_use, grp%cats(idx)%n, &
          c_loc(grp%cats(idx)%x(1)), c_loc(grp%cats(idx)%y(1)), zp, has_z, &
          d1p, d2p, has_d1, has_d2, wp, wpp, has_wp, &
          minsize, maxsize, cfg%split_method, 0_i64, brute_i, mintop_eff, cfg%max_top)
    call check_cli_handle(h, 'fc_field_create')
    grp%handles(idx, dtype) = h
    grp%h_minsize(idx, dtype) = minsize
    grp%h_maxsize(idx, dtype) = maxsize
    handle = h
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

  subroutine call_auto(res, b3, dtype, h1)
    type(fc_corr3_res_t), intent(inout), target :: res
    type(fc_binning3_t), intent(in) :: b3
    integer(i32), intent(in) :: dtype, h1
    integer(i32) :: rci
    rci = c_fc_corr3_process_auto(dtype, b3%bin_type, b3%rad_min_sep, b3%rad_max_sep, &
            b3%nbins_1d, b3%rad_bin_size, b3%b, b3%a, b3%min_u, b3%max_u, b3%nu, b3%ubin_size, b3%bu, &
            b3%min_v, b3%max_v, b3%nvbins_half, b3%vbin_size, b3%bv, &
            cfg%min_rpar, cfg%max_rpar, cfg%xperiod, cfg%yperiod, cfg%zperiod, h1, cfg%metric, 0_c_int32_t, &
            c_loc(res%z0(1)), c_loc(res%z1(1)), c_loc(res%z2(1)), c_loc(res%z3(1)), &
            c_loc(res%z4(1)), c_loc(res%z5(1)), c_loc(res%z6(1)), c_loc(res%z7(1)), &
            c_loc(res%meand1(1)), c_loc(res%meanlogd1(1)), c_loc(res%meand2(1)), c_loc(res%meanlogd2(1)), &
            c_loc(res%meand3(1)), c_loc(res%meanlogd3(1)), c_loc(res%meanu(1)), c_loc(res%meanv(1)), &
            c_loc(res%weightr(1)), c_loc(res%weighti(1)), c_loc(res%ntri(1)))
    call check_cli_rc(rci, 'fc_corr3_process_auto')
  end subroutine call_auto

  subroutine call_cross12(res, b3, d1, d2, d3, h1, h2, ocode)
    type(fc_corr3_res_t), intent(inout), target :: res
    type(fc_binning3_t), intent(in) :: b3
    integer(i32), intent(in) :: d1, d2, d3, h1, h2, ocode
    integer(i32) :: rci
    rci = c_fc_corr3_process_cross12(d1, d2, d3, b3%bin_type, b3%rad_min_sep, b3%rad_max_sep, &
            b3%nbins_1d, b3%rad_bin_size, b3%b, b3%a, b3%min_u, b3%max_u, b3%nu, b3%ubin_size, b3%bu, &
            b3%min_v, b3%max_v, b3%nvbins_half, b3%vbin_size, b3%bv, &
            cfg%min_rpar, cfg%max_rpar, cfg%xperiod, cfg%yperiod, cfg%zperiod, &
            h1, h2, ocode, cfg%metric, 0_c_int32_t, &
            c_loc(res%z0(1)), c_loc(res%z1(1)), c_loc(res%z2(1)), c_loc(res%z3(1)), &
            c_loc(res%z4(1)), c_loc(res%z5(1)), c_loc(res%z6(1)), c_loc(res%z7(1)), &
            c_loc(res%meand1(1)), c_loc(res%meanlogd1(1)), c_loc(res%meand2(1)), c_loc(res%meanlogd2(1)), &
            c_loc(res%meand3(1)), c_loc(res%meanlogd3(1)), c_loc(res%meanu(1)), c_loc(res%meanv(1)), &
            c_loc(res%weightr(1)), c_loc(res%weighti(1)), c_loc(res%ntri(1)))
    call check_cli_rc(rci, 'fc_corr3_process_cross12')
  end subroutine call_cross12

  subroutine call_cross21(res, b3, d1, d2, d3, h1, h2, ocode)
    type(fc_corr3_res_t), intent(inout), target :: res
    type(fc_binning3_t), intent(in) :: b3
    integer(i32), intent(in) :: d1, d2, d3, h1, h2, ocode
    integer(i32) :: rci
    rci = c_fc_corr3_process_cross21(d1, d2, d3, b3%bin_type, b3%rad_min_sep, b3%rad_max_sep, &
            b3%nbins_1d, b3%rad_bin_size, b3%b, b3%a, b3%min_u, b3%max_u, b3%nu, b3%ubin_size, b3%bu, &
            b3%min_v, b3%max_v, b3%nvbins_half, b3%vbin_size, b3%bv, &
            cfg%min_rpar, cfg%max_rpar, cfg%xperiod, cfg%yperiod, cfg%zperiod, &
            h1, h2, ocode, cfg%metric, 0_c_int32_t, &
            c_loc(res%z0(1)), c_loc(res%z1(1)), c_loc(res%z2(1)), c_loc(res%z3(1)), &
            c_loc(res%z4(1)), c_loc(res%z5(1)), c_loc(res%z6(1)), c_loc(res%z7(1)), &
            c_loc(res%meand1(1)), c_loc(res%meanlogd1(1)), c_loc(res%meand2(1)), c_loc(res%meanlogd2(1)), &
            c_loc(res%meand3(1)), c_loc(res%meanlogd3(1)), c_loc(res%meanu(1)), c_loc(res%meanv(1)), &
            c_loc(res%weightr(1)), c_loc(res%weighti(1)), c_loc(res%ntri(1)))
    call check_cli_rc(rci, 'fc_corr3_process_cross21')
  end subroutine call_cross21

  subroutine call_cross(res, b3, d1, d2, d3, h1, h2, h3, ocode)
    type(fc_corr3_res_t), intent(inout), target :: res
    type(fc_binning3_t), intent(in) :: b3
    integer(i32), intent(in) :: d1, d2, d3, h1, h2, h3, ocode
    integer(i32) :: rci
    rci = c_fc_corr3_process_cross(d1, d2, d3, b3%bin_type, b3%rad_min_sep, b3%rad_max_sep, &
            b3%nbins_1d, b3%rad_bin_size, b3%b, b3%a, b3%min_u, b3%max_u, b3%nu, b3%ubin_size, b3%bu, &
            b3%min_v, b3%max_v, b3%nvbins_half, b3%vbin_size, b3%bv, &
            cfg%min_rpar, cfg%max_rpar, cfg%xperiod, cfg%yperiod, cfg%zperiod, &
            h1, h2, h3, ocode, cfg%metric, 0_c_int32_t, &
            c_loc(res%z0(1)), c_loc(res%z1(1)), c_loc(res%z2(1)), c_loc(res%z3(1)), &
            c_loc(res%z4(1)), c_loc(res%z5(1)), c_loc(res%z6(1)), c_loc(res%z7(1)), &
            c_loc(res%meand1(1)), c_loc(res%meanlogd1(1)), c_loc(res%meand2(1)), c_loc(res%meanlogd2(1)), &
            c_loc(res%meand3(1)), c_loc(res%meanlogd3(1)), c_loc(res%meanu(1)), c_loc(res%meanv(1)), &
            c_loc(res%weightr(1)), c_loc(res%weighti(1)), c_loc(res%ntri(1)))
    call check_cli_rc(rci, 'fc_corr3_process_cross')
  end subroutine call_cross

  subroutine process_all_auto3(grp, d1, b3, res, coord_eff)
    type(fc_cat_group_t), intent(inout) :: grp
    integer(i32), intent(in) :: d1
    type(fc_binning3_t), intent(in) :: b3
    type(fc_corr3_res_t), intent(out) :: res
    integer(i32), intent(out) :: coord_eff

    integer :: i, j, k
    integer(i32) :: h1, h2, h3
    integer(i64) :: ntot
    real(dp) :: f_minsize, f_maxsize, sw, var1

    coord_eff = grp%coord
    call alloc_corr3_res(res, b3, d1, d1, d1)
    call get_minmax_size3(b3, cfg%metric, f_minsize, f_maxsize)

    do i = 1, grp%nc
      call ensure_handle(grp, i, d1, coord_eff, f_minsize, f_maxsize, h1)
      call call_auto(res, b3, d1, h1)
      do j = grp%nc, i + 1, -1
        call ensure_handle(grp, j, d1, coord_eff, f_minsize, f_maxsize, h2)
        call call_cross12(res, b3, d1, d1, d1, h1, h2, 0_i32)
        call call_cross12(res, b3, d1, d1, d1, h2, h1, 0_i32)
        do k = j + 1, grp%nc
          call ensure_handle(grp, k, d1, coord_eff, f_minsize, f_maxsize, h3)
          call call_cross(res, b3, d1, d1, d1, h1, h2, h3, 0_i32)
        end do
      end do
    end do

    call merge_multi_cat_var(grp%stats, grp%nc, (d1 == FC_KDATA), (d1 > FC_KDATA), sw, ntot, var1)
    res%tot = (1.0_dp / 6.0_dp) * (sw ** 3)
    call finalize_corr3(res, b3, coord_eff, cfg%metric, d1, d1, d1, var1, var1, var1)
  end subroutine process_all_auto3

  subroutine process_all_cross12_3(g1, g2, d1, d2, d3, ordered_in, b3, res, coord_eff)
    type(fc_cat_group_t), intent(inout) :: g1, g2
    integer(i32), intent(in) :: d1, d2, d3
    logical, intent(in) :: ordered_in
    type(fc_binning3_t), intent(in) :: b3
    type(fc_corr3_res_t), intent(out) :: res
    integer(i32), intent(out) :: coord_eff

    integer :: i, j, k
    integer(i32) :: h1, h2, h3, c1_use, c2_use, ocode, ocode1
    integer(i64) :: n1, n2
    real(dp) :: f_minsize, f_maxsize, sw1, sw2, v1, v2

    c1_use = g1%coord; c2_use = g2%coord
    if (cfg%metric == FC_ARC .and. (c1_use == FC_SPHERE .or. c2_use == FC_SPHERE)) then
      c1_use = FC_SPHERE; c2_use = FC_SPHERE
    else if (cfg%metric == FC_RLENS .and. c1_use == FC_THREED) then
      c2_use = FC_THREED
    end if
    coord_eff = c1_use

    call alloc_corr3_res(res, b3, d1, d2, d3)
    call get_minmax_size3(b3, cfg%metric, f_minsize, f_maxsize)
    ocode = merge(1_i32, 0_i32, ordered_in .or. d1 /= d2)
    ocode1 = merge(1_i32, 0_i32, ordered_in)

    do i = 1, g1%nc
      call ensure_handle(g1, i, d1, c1_use, f_minsize, f_maxsize, h1)
      do j = 1, g2%nc
        call ensure_handle(g2, j, d2, c2_use, f_minsize, f_maxsize, h2)
        call call_cross12(res, b3, d1, d2, d3, h1, h2, ocode)
        do k = j + 1, g2%nc
          call ensure_handle(g2, k, d3, c2_use, f_minsize, f_maxsize, h3)
          call call_cross(res, b3, d1, d2, d3, h1, h2, h3, ocode1)
        end do
      end do
    end do

    call merge_multi_cat_var(g1%stats, g1%nc, (d1 == FC_KDATA), (d1 > FC_KDATA), sw1, n1, v1)
    call merge_multi_cat_var(g2%stats, g2%nc, (d2 == FC_KDATA), (d2 > FC_KDATA), sw2, n2, v2)
    res%tot = 0.5_dp * sw1 * (sw2 * sw2)
    call finalize_corr3(res, b3, coord_eff, cfg%metric, d1, d2, d3, v1, v2, v2)
  end subroutine process_all_cross12_3

  subroutine process_all_cross21_3(g1, g2, d1, d2, d3, ordered_in, b3, res, coord_eff)
    type(fc_cat_group_t), intent(inout) :: g1, g2
    integer(i32), intent(in) :: d1, d2, d3
    logical, intent(in) :: ordered_in
    type(fc_binning3_t), intent(in) :: b3
    type(fc_corr3_res_t), intent(out) :: res
    integer(i32), intent(out) :: coord_eff

    integer :: i, j, k
    integer(i32) :: h1, h2, h3, c1_use, c2_use, ocode, ocode3
    integer(i64) :: n1, n2
    real(dp) :: f_minsize, f_maxsize, sw1, sw2, v1, v3

    c1_use = g1%coord; c2_use = g2%coord
    if (cfg%metric == FC_ARC .and. (c1_use == FC_SPHERE .or. c2_use == FC_SPHERE)) then
      c1_use = FC_SPHERE; c2_use = FC_SPHERE
    else if (cfg%metric == FC_RLENS .and. c1_use == FC_THREED) then
      c2_use = FC_THREED
    end if
    coord_eff = c1_use

    call alloc_corr3_res(res, b3, d1, d2, d3)
    call get_minmax_size3(b3, cfg%metric, f_minsize, f_maxsize)
    ocode = merge(3_i32, 0_i32, ordered_in .or. d2 /= d3)
    ocode3 = merge(3_i32, 0_i32, ordered_in)

    do i = 1, g1%nc
      call ensure_handle(g1, i, d1, c1_use, f_minsize, f_maxsize, h1)
      do k = 1, g2%nc
        call ensure_handle(g2, k, d3, c2_use, f_minsize, f_maxsize, h3)
        call call_cross21(res, b3, d1, d2, d3, h1, h3, ocode)
        do j = i + 1, g1%nc
          call ensure_handle(g1, j, d2, c1_use, f_minsize, f_maxsize, h2)
          call call_cross(res, b3, d1, d2, d3, h1, h2, h3, ocode3)
        end do
      end do
    end do

    call merge_multi_cat_var(g1%stats, g1%nc, (d1 == FC_KDATA), (d1 > FC_KDATA), sw1, n1, v1)
    call merge_multi_cat_var(g2%stats, g2%nc, (d3 == FC_KDATA), (d3 > FC_KDATA), sw2, n2, v3)
    res%tot = 0.5_dp * (sw1 * sw1) * sw2
    call finalize_corr3(res, b3, coord_eff, cfg%metric, d1, d1, d3, v1, v1, v3)
  end subroutine process_all_cross21_3

  subroutine process_all_cross3(g1, g2, g3, d1, d2, d3, ordered_in, b3, res, coord_eff)
    type(fc_cat_group_t), intent(inout) :: g1, g2, g3
    integer(i32), intent(in) :: d1, d2, d3
    logical, intent(in) :: ordered_in
    type(fc_binning3_t), intent(in) :: b3
    type(fc_corr3_res_t), intent(out) :: res
    integer(i32), intent(out) :: coord_eff

    integer :: i, j, k
    integer(i32) :: h1, h2, h3, c1_use, c2_use, c3_use, ocode
    integer(i64) :: n1, n2, n3
    real(dp) :: f_minsize, f_maxsize, sw1, sw2, sw3, v1, v2, v3

    c1_use = g1%coord; c2_use = g2%coord; c3_use = g3%coord
    if (cfg%metric == FC_ARC .and. &
        (c1_use == FC_SPHERE .or. c2_use == FC_SPHERE .or. c3_use == FC_SPHERE)) then
      c1_use = FC_SPHERE; c2_use = FC_SPHERE; c3_use = FC_SPHERE
    else if (cfg%metric == FC_RLENS .and. c1_use == FC_THREED) then
      c2_use = FC_THREED; c3_use = FC_THREED
    end if
    coord_eff = c1_use

    call alloc_corr3_res(res, b3, d1, d2, d3)
    call get_minmax_size3(b3, cfg%metric, f_minsize, f_maxsize)
    ocode = merge(4_i32, 0_i32, ordered_in)

    do i = 1, g1%nc
      call ensure_handle(g1, i, d1, c1_use, f_minsize, f_maxsize, h1)
      do j = 1, g2%nc
        call ensure_handle(g2, j, d2, c2_use, f_minsize, f_maxsize, h2)
        do k = 1, g3%nc
          call ensure_handle(g3, k, d3, c3_use, f_minsize, f_maxsize, h3)
          call call_cross(res, b3, d1, d2, d3, h1, h2, h3, ocode)
        end do
      end do
    end do

    call merge_multi_cat_var(g1%stats, g1%nc, (d1 == FC_KDATA), (d1 > FC_KDATA), sw1, n1, v1)
    call merge_multi_cat_var(g2%stats, g2%nc, (d2 == FC_KDATA), (d2 > FC_KDATA), sw2, n2, v2)
    call merge_multi_cat_var(g3%stats, g3%nc, (d3 == FC_KDATA), (d3 > FC_KDATA), sw3, n3, v3)
    res%tot = sw1 * sw2 * sw3
    call finalize_corr3(res, b3, coord_eff, cfg%metric, d1, d2, d3, v1, v2, v3)
  end subroutine process_all_cross3

  subroutine dispatch_group_corr3(d1, d2, d3, b3, res, coord_eff)
    integer(i32), intent(in) :: d1, d2, d3
    type(fc_binning3_t), intent(in) :: b3
    type(fc_corr3_res_t), intent(out) :: res
    integer(i32), intent(out) :: coord_eff

    if (cat2%nc == 0) then
      call process_all_auto3(cat1, d1, b3, res, coord_eff)
    else if (cat3%nc == 0) then
      if (d2 == d3) then
        call process_all_cross12_3(cat1, cat2, d1, d2, d3, cfg%ordered, b3, res, coord_eff)
      else
        call process_all_cross21_3(cat1, cat2, d1, d2, d3, cfg%ordered, b3, res, coord_eff)
      end if
    else
      call process_all_cross3(cat1, cat2, cat3, d1, d2, d3, cfg%ordered, b3, res, coord_eff)
    end if
  end subroutine dispatch_group_corr3

  subroutine make_work_cfg_and_bin(d1, d2, d3, b_out, b_work)
    integer(i32), intent(in) :: d1, d2, d3
    type(fc_binning3_t), intent(out) :: b_out, b_work
    type(fc_cli_cfg_t) :: cfg_mp

    call resolve_binning3(cfg, d1, d2, d3, b_out)
    if (cfg%bin_type == FC_LOGSAS) then
      cfg_mp = cfg
      cfg_mp%bin_type = FC_LOGMULTIPOLE
      cfg_mp%bin_type_str = 'LogMultipole'
      if (.not. cfg%has_max_n) then
        cfg_mp%max_n = int(FC_TWOPI / b_out%ubin_size, i32)
        cfg_mp%has_max_n = .true.
      end if
      call resolve_binning3(cfg_mp, d1, d2, d3, b_work)
    else
      b_work = b_out
    end if
  end subroutine make_work_cfg_and_bin

  subroutine populate_geom_cols(b3, res, col_names, cols, ncols)
    type(fc_binning3_t), intent(in) :: b3
    type(fc_corr3_res_t), intent(in) :: res
    character(len=*), intent(inout) :: col_names(:)
    real(dp), intent(inout) :: cols(:,:)
    integer, intent(out) :: ncols

    integer(i32) :: k, n1, i1, i2, i3

    n1 = b3%nbins_1d
    if (b3%bin_type == FC_LOGRUV) then
      col_names(1:11) = ['r_nom    ', 'u_nom    ', 'v_nom    ', 'meand1   ', 'meanlogd1', &
                         'meand2   ', 'meanlogd2', 'meand3   ', 'meanlogd3', 'meanu    ', 'meanv    ']
      do k = 1_i32, res%nbins
        i1 = (k - 1_i32) / (b3%nu * b3%nv) + 1_i32
        i2 = mod((k - 1_i32) / b3%nv, b3%nu) + 1_i32
        i3 = mod(k - 1_i32, b3%nv) + 1_i32
        cols(k, 1) = b3%rnom1d(i1)
        cols(k, 2) = b3%u1d(i2)
        cols(k, 3) = b3%v1d(i3)
      end do
      cols(:, 4) = res%meand1; cols(:, 5) = res%meanlogd1
      cols(:, 6) = res%meand2; cols(:, 7) = res%meanlogd2
      cols( :, 8) = res%meand3; cols(:, 9) = res%meanlogd3
      cols(:, 10) = res%meanu; cols(:, 11) = res%meanv
      ncols = 11
    else if (b3%bin_type == FC_LOGSAS) then
      col_names(1:10) = ['d2_nom   ', 'd3_nom   ', 'phi_nom  ', 'meand1   ', 'meanlogd1', &
                         'meand2   ', 'meanlogd2', 'meand3   ', 'meanlogd3', 'meanphi  ']
      do k = 1_i32, res%nbins
        i1 = (k - 1_i32) / (n1 * b3%nu) + 1_i32
        i2 = mod((k - 1_i32) / b3%nu, n1) + 1_i32
        i3 = mod(k - 1_i32, b3%nu) + 1_i32
        cols(k, 1) = b3%rnom1d(i1)
        cols(k, 2) = b3%rnom1d(i2)
        cols(k, 3) = b3%phi1d(i3)
      end do
      cols(:, 4) = res%meand1; cols(:, 5) = res%meanlogd1
      cols(:, 6) = res%meand2; cols(:, 7) = res%meanlogd2
      cols(:, 8) = res%meand3; cols(:, 9) = res%meanlogd3
      cols(:, 10) = res%meanu
      ncols = 10
    else
      col_names(1:9) = ['d2_nom   ', 'd3_nom   ', 'n        ', 'meand1   ', 'meanlogd1', &
                        'meand2   ', 'meanlogd2', 'meand3   ', 'meanlogd3']
      do k = 1_i32, res%nbins
        i1 = (k - 1_i32) / (n1 * b3%nv) + 1_i32
        i2 = mod((k - 1_i32) / b3%nv, n1) + 1_i32
        i3 = mod(k - 1_i32, b3%nv) + 1_i32
        cols(k, 1) = b3%rnom1d(i1)
        cols(k, 2) = b3%rnom1d(i2)
        cols(k, 3) = real(b3%n1d(i3), dp)
      end do
      cols(:, 4) = res%meand1; cols(:, 5) = res%meanlogd1
      cols(:, 6) = res%meand2; cols(:, 7) = res%meanlogd2
      cols(:, 8) = res%meand3; cols(:, 9) = res%meanlogd3
      ncols = 9
    end if
  end subroutine populate_geom_cols

  subroutine append_weight_ntri(b3, res, col_names, cols, ncols)
    type(fc_binning3_t), intent(in) :: b3
    type(fc_corr3_res_t), intent(in) :: res
    character(len=*), intent(inout) :: col_names(:)
    real(dp), intent(inout) :: cols(:,:)
    integer, intent(inout) :: ncols

    if (b3%bin_type == FC_LOGMULTIPOLE) then
      col_names(ncols + 1) = 'weightr'; cols(:, ncols + 1) = res%weightr
      col_names(ncols + 2) = 'weighti'; cols(:, ncols + 2) = res%weighti
      col_names(ncols + 3) = 'ntri';    cols(:, ncols + 3) = res%ntri
      ncols = ncols + 3
    else
      col_names(ncols + 1) = 'weight';  cols(:, ncols + 1) = res%weightr
      col_names(ncols + 2) = 'ntri';    cols(:, ncols + 2) = res%ntri
      ncols = ncols + 2
    end if
  end subroutine append_weight_ntri

  subroutine run_corr3_job(d1, d2, d3, corr_code, out_file, is_nnn, m3_file)
    integer(i32), intent(in) :: d1, d2, d3
    character(len=*), intent(in) :: corr_code, out_file, m3_file
    logical, intent(in) :: is_nnn

    type(fc_binning3_t) :: b_out, b_work
    type(fc_corr3_res_t) :: work_res, out_res
    integer(i32) :: coord_eff, n
    character(len=32) :: col_names(32), m3_names(6)
    real(dp), allocatable :: cols(:,:), m3_cols(:,:)
    integer :: ncols, j
    logical :: has_s1, has_s2, has_s3

    call make_work_cfg_and_bin(d1, d2, d3, b_out, b_work)
    call dispatch_group_corr3(d1, d2, d3, b_work, work_res, coord_eff)
    if (cfg%bin_type == FC_LOGSAS) then
      call to_sas_corr3(work_res, b_work, b_out, coord_eff, cfg%metric, d1, d2, d3, out_res)
    else
      out_res = work_res
    end if

    n = out_res%nbins
    if (len_trim(out_file) > 0) then
      allocate(cols(n, 32))
      call populate_geom_cols(b_out, out_res, col_names, cols, ncols)

      has_s1 = (d1 > FC_KDATA)
      has_s2 = (d2 > FC_KDATA)
      has_s3 = (d3 > FC_KDATA)

      if (out_res%nz == 4_i32) then
        col_names(ncols+1:ncols+12) = ['gam0r     ', 'gam0i     ', 'gam1r     ', 'gam1i     ', &
                                       'gam2r     ', 'gam2i     ', 'gam3r     ', 'gam3i     ', &
                                       'sigma_gam0', 'sigma_gam1', 'sigma_gam2', 'sigma_gam3']
        cols(:, ncols+1)  = out_res%z0; cols(:, ncols+2)  = out_res%z1
        cols(:, ncols+3)  = out_res%z2; cols(:, ncols+4)  = out_res%z3
        cols(:, ncols+5)  = out_res%z4; cols(:, ncols+6)  = out_res%z5
        cols(:, ncols+7)  = out_res%z6; cols(:, ncols+8)  = out_res%z7
        do j = 1, 4
          cols(:, ncols + 8 + j) = sqrt(max(0.0_dp, out_res%varzeta(:, j)))
        end do
        ncols = ncols + 12
      else if (out_res%nz == 2_i32) then
        if (.not. has_s1) then
          col_names(ncols+1:ncols+6) = ['gam0r     ', 'gam0i     ', 'gam2r     ', 'gam2i     ', &
                                        'sigma_gam0', 'sigma_gam2']
        else
          col_names(ncols+1:ncols+6) = ['gam0r     ', 'gam0i     ', 'gam1r     ', 'gam1i     ', &
                                        'sigma_gam0', 'sigma_gam1']
        end if
        cols(:, ncols+1) = out_res%z0; cols(:, ncols+2) = out_res%z1
        cols(:, ncols+3) = out_res%z2; cols(:, ncols+4) = out_res%z3
        cols(:, ncols+5) = sqrt(max(0.0_dp, out_res%varzeta(:, 1)))
        cols(:, ncols+6) = sqrt(max(0.0_dp, out_res%varzeta(:, 2)))
        ncols = ncols + 6
      else if (b_out%bin_type == FC_LOGMULTIPOLE .or. has_s1 .or. has_s2 .or. has_s3) then
        col_names(ncols+1:ncols+3) = ['zetar     ', 'zetai     ', 'sigma_zeta']
        cols(:, ncols+1) = out_res%z0; cols(:, ncols+2) = out_res%z1
        cols(:, ncols+3) = sqrt(max(0.0_dp, out_res%varzeta(:, 1)))
        ncols = ncols + 3
      else
        col_names(ncols+1:ncols+2) = ['zeta      ', 'sigma_zeta']
        cols(:, ncols+1) = out_res%z0
        cols(:, ncols+2) = sqrt(max(0.0_dp, out_res%varzeta(:, 1)))
        ncols = ncols + 2
      end if

      call append_weight_ntri(b_out, out_res, col_names, cols, ncols)
      call write_corr_file(out_file, col_names(1:ncols), cols(:, 1:ncols), n, ncols, cfg%precision, &
                           corr_code, trim(coords_name(coord_eff)), trim(cfg%metric_str), &
                           b_out%min_sep, b_out%max_sep, b_out%nbins_1d)
      deallocate(cols)
    end if

    if (len_trim(m3_file) > 0) then
      allocate(m3_cols(b_out%nbins_1d, 6))
      call compute_map3_cols(out_res, b_out, m3_cols)
      m3_names = ['R      ', 'Map3   ', 'Map2Mx ', 'MapMx2 ', 'Mx3    ', 'sig_map']
      call write_corr_file(m3_file, m3_names, m3_cols, b_out%nbins_1d, 6, cfg%precision, &
                           'GGG', trim(coords_name(coord_eff)), trim(cfg%metric_str), &
                           b_out%min_sep, b_out%max_sep, b_out%nbins_1d)
      deallocate(m3_cols)
    end if
  end subroutine run_corr3_job

  subroutine run_nnn_job()
    type(fc_binning3_t) :: b_out, b_work
    type(fc_corr3_res_t) :: ddd_w, ddd, rrr_w, rrr, drr_w, drr, rdd_w, rdd
    integer(i32) :: coord_eff, rc_r, n, k
    logical :: has_rrr, has_comp
    character(len=32) :: col_names(32)
    real(dp), allocatable :: cols(:,:)
    integer :: ncols

    call make_work_cfg_and_bin(FC_NDATA, FC_NDATA, FC_NDATA, b_out, b_work)
    call dispatch_group_corr3(FC_NDATA, FC_NDATA, FC_NDATA, b_work, ddd_w, coord_eff)
    if (cfg%bin_type == FC_LOGSAS) then
      call to_sas_corr3(ddd_w, b_work, b_out, coord_eff, cfg%metric, FC_NDATA, FC_NDATA, FC_NDATA, ddd)
    else
      ddd = ddd_w
    end if

    has_rrr = (rand1%nc > 0)
    has_comp = (has_rrr .and. trim(cfg%nnn_statistic) == 'compensated')
    if (has_rrr) then
      call process_all_auto3(rand1, FC_NDATA, b_work, rrr_w, rc_r)
      if (cfg%bin_type == FC_LOGSAS) then
        call to_sas_corr3(rrr_w, b_work, b_out, rc_r, cfg%metric, FC_NDATA, FC_NDATA, FC_NDATA, rrr)
      else
        rrr = rrr_w
      end if
      if (has_comp) then
        call process_all_cross12_3(cat1, rand1, FC_NDATA, FC_NDATA, FC_NDATA, .false., b_work, drr_w, rc_r)
        call process_all_cross12_3(rand1, cat1, FC_NDATA, FC_NDATA, FC_NDATA, .false., b_work, rdd_w, rc_r)
        if (cfg%bin_type == FC_LOGSAS) then
          call to_sas_corr3(drr_w, b_work, b_out, rc_r, cfg%metric, FC_NDATA, FC_NDATA, FC_NDATA, drr)
          call to_sas_corr3(rdd_w, b_work, b_out, rc_r, cfg%metric, FC_NDATA, FC_NDATA, FC_NDATA, rdd)
        else
          drr = drr_w
          rdd = rdd_w
        end if
      end if
      call compute_nnn_zeta3(ddd, rrr, drr, rdd, has_comp, has_comp)
    end if

    n = ddd%nbins
    allocate(cols(n, 32))
    call populate_geom_cols(b_out, ddd, col_names, cols, ncols)
    if (.not. has_rrr) then
      if (b_out%bin_type == FC_LOGMULTIPOLE) then
        col_names(ncols+1) = 'weightr'; cols(:, ncols+1) = ddd%weightr
        col_names(ncols+2) = 'weighti'; cols(:, ncols+2) = ddd%weighti
        col_names(ncols+3) = 'DDD'
        do k = 1_i32, n
          cols(k, ncols+3) = hypot(ddd%weightr(k), ddd%weighti(k))
        end do
        col_names(ncols+4) = 'ntri'; cols(:, ncols+4) = ddd%ntri
        ncols = ncols + 4
      else
        col_names(ncols+1) = 'DDD';  cols(:, ncols+1) = ddd%weightr
        col_names(ncols+2) = 'ntri'; cols(:, ncols+2) = ddd%ntri
        ncols = ncols + 2
      end if
    else
      col_names(ncols+1:ncols+4) = ['zeta      ', 'sigma_zeta', 'DDD       ', 'RRR       ']
      cols(:, ncols+1) = ddd%zeta
      cols(:, ncols+2) = ddd%sigma_zeta
      cols(:, ncols+3) = ddd%weightr
      cols(:, ncols+4) = ddd%rrr_w
      ncols = ncols + 4
      if (has_comp) then
        col_names(ncols+1:ncols+2) = ['DRR       ', 'RDD       ']
        cols(:, ncols+1) = ddd%drr_w
        cols(:, ncols+2) = ddd%rdd_w
        ncols = ncols + 2
      end if
      col_names(ncols+1) = 'ntri'; cols(:, ncols+1) = ddd%ntri
      ncols = ncols + 1
    end if

    call write_corr_file(cfg%nnn_file_name, col_names(1:ncols), cols(:, 1:ncols), n, ncols, cfg%precision, &
                         'NNN', trim(coords_name(coord_eff)), trim(cfg%metric_str), &
                         b_out%min_sep, b_out%max_sep, b_out%nbins_1d)
    deallocate(cols)
  end subroutine run_nnn_job

end program fcorr3_main
