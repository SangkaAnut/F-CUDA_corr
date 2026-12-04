! C ABI bindings for fcorr CPU/GPU core with opaque integer field handles.
module fc_capi
  !$ use omp_lib
  use iso_c_binding, only: c_int32_t, c_int64_t, c_double, c_ptr, c_f_pointer, c_associated
  use fc_kinds, only: dp, i32, i64, FC_FLAT, FC_EUCLIDEAN, FC_ARC, FC_LOG, FC_LINEAR, &
                      fc_fix_upstream_quirks
  use fc_position, only: fc_generate_xyz
  use fc_tree, only: fc_field_t
  use fc_field, only: fc_field_init, fc_field_build_cells, fc_field_destroy
  use fc_corr2, only: fc_corr2_cfg_t, fc_corr2_cfg_init, fc_corr2_process_auto, &
                      fc_corr2_process_cross, fc_corr2_trivially_zero
  use fc_multipole, only: fc_corr3_cfg_t, fc_corr3_accum_t, fc_corr3_cfg_init, &
                          fc_corr3_accum_alloc, fc_corr3_accum_destroy, &
                          fc_get_mp_k_clamp_count, fc_reset_mp_k_clamp_count
  use fc_corr3, only: fc_corr3_process_auto, fc_corr3_process_cross12, &
                      fc_corr3_process_cross21, fc_corr3_process_cross, &
                      fc_corr3_trivially_zero
  use fc_near, only: fc_field_count_near, fc_field_get_near
  use fc_sample, only: fc_corr2_sample_pairs
  use fc_kmeans, only: fc_kmeans_init_tree, fc_kmeans_init_rand, fc_kmeans_init_kmpp, &
                       fc_kmeans_run, fc_kmeans_assign, fc_quick_assign, fc_select_patch
#ifdef _CUDA
  use fcd_device, only: fcd_free_field, fcd_reset_stats, fcd_get_stats
  use fcd_exact2, only: fcd_exact2_process_auto, fcd_exact2_process_cross
  use fcd_frontier2, only: fcd_frontier2_process_auto, fcd_frontier2_process_cross
  use fcd_corr3, only: fcd_corr3_process_auto, fcd_corr3_process_cross12, &
                       fcd_corr3_process_cross21, fcd_corr3_process_cross
#elif defined(_STDPAR)
  use fc_stdpar_exact2, only: fc_stdpar_exact2_auto, fc_stdpar_exact2_cross, &
                              stdpar_reset_stats, stdpar_get_stats
#endif
  implicit none

  type(fc_field_t), allocatable, save :: g_fields(:)
  integer(i32), save :: g_fields_cap = 0_i32

contains

  subroutine ensure_field_pool()
    type(fc_field_t), allocatable :: tmp(:)
    integer(i32) :: new_cap, i
    if (g_fields_cap == 0_i32) then
      g_fields_cap = 64_i32
      allocate(g_fields(g_fields_cap))
    else
      do i = 1_i32, g_fields_cap
        if (.not. g_fields(i)%active) return
      end do
      new_cap = g_fields_cap * 2_i32
      allocate(tmp(new_cap))
      do i = 1_i32, g_fields_cap
        tmp(i) = g_fields(i)
      end do
      call move_alloc(tmp, g_fields)
      g_fields_cap = new_cap
    end if
  end subroutine ensure_field_pool

  logical function valid_handle(h)
    integer(c_int32_t), intent(in) :: h
    valid_handle = (h >= 1_c_int32_t .and. h <= g_fields_cap)
    if (valid_handle) valid_handle = g_fields(h)%active
  end function valid_handle

  function c_fc_set_omp_threads(num_threads) result(res) bind(C, name='fc_set_omp_threads')
    integer(c_int32_t), value :: num_threads
    integer(c_int32_t) :: res
    res = 1_c_int32_t
    !$ call omp_set_num_threads(int(num_threads))
    !$ res = int(omp_get_max_threads(), c_int32_t)
  end function c_fc_set_omp_threads

  function c_fc_get_omp_threads() result(res) bind(C, name='fc_get_omp_threads')
    integer(c_int32_t) :: res
    res = 1_c_int32_t
    !$ res = int(omp_get_max_threads(), c_int32_t)
  end function c_fc_get_omp_threads

  subroutine c_fc_set_fix_upstream_quirks(flag) bind(C, name='fc_set_fix_upstream_quirks')
    integer(c_int32_t), value :: flag
    fc_fix_upstream_quirks = (flag /= 0_c_int32_t)
  end subroutine c_fc_set_fix_upstream_quirks

  function c_fc_get_fix_upstream_quirks() result(res) bind(C, name='fc_get_fix_upstream_quirks')
    integer(c_int32_t) :: res
    if (fc_fix_upstream_quirks) then
      res = 1_c_int32_t
    else
      res = 0_c_int32_t
    end if
  end function c_fc_get_fix_upstream_quirks

  subroutine c_fc_gpu_reset_stats() bind(C, name='fc_gpu_reset_stats')
#ifdef _CUDA
    call fcd_reset_stats()
#elif defined(_STDPAR)
    call stdpar_reset_stats()
#endif
  end subroutine c_fc_gpu_reset_stats

  subroutine c_fc_gpu_get_stats(peak_vram_p, max_slice_ms_p, total_slices_p, gpu_calls_p) &
      bind(C, name='fc_gpu_get_stats')
    type(c_ptr), value :: peak_vram_p, max_slice_ms_p, total_slices_p, gpu_calls_p
    integer(i64), pointer :: pv, ts, gc
    real(dp), pointer :: ms
    integer(i64) :: v_pv, v_ts, v_gc
    real(dp) :: v_ms

#ifdef _CUDA
    call fcd_get_stats(v_pv, v_ms, v_ts, v_gc)
#elif defined(_STDPAR)
    call stdpar_get_stats(v_pv, v_ms, v_ts, v_gc)
#else
    v_pv = 0_i64; v_ms = 0.0_dp; v_ts = 0_i64; v_gc = 0_i64
#endif
    if (c_associated(peak_vram_p)) then
      call c_f_pointer(peak_vram_p, pv)
      pv = v_pv
    end if
    if (c_associated(max_slice_ms_p)) then
      call c_f_pointer(max_slice_ms_p, ms)
      ms = v_ms
    end if
    if (c_associated(total_slices_p)) then
      call c_f_pointer(total_slices_p, ts)
      ts = v_ts
    end if
    if (c_associated(gpu_calls_p)) then
      call c_f_pointer(gpu_calls_p, gc)
      gc = v_gc
    end if
  end subroutine c_fc_gpu_get_stats

  subroutine c_fc_generate_xyz(n, ra_p, dec_p, r_p, has_r, x_p, y_p, z_p) &
      bind(C, name='fc_generate_xyz')
    integer(c_int64_t), value :: n
    type(c_ptr), value :: ra_p, dec_p, r_p, x_p, y_p, z_p
    integer(c_int32_t), value :: has_r
    real(dp), pointer :: ra(:), dec(:), r(:), x(:), y(:), z(:)
    real(dp), target :: dummy(1)

    if (n <= 0_c_int64_t) return
    call c_f_pointer(ra_p, ra, [n])
    call c_f_pointer(dec_p, dec, [n])
    call c_f_pointer(x_p, x, [n])
    call c_f_pointer(y_p, y, [n])
    call c_f_pointer(z_p, z, [n])
    if (has_r /= 0_c_int32_t .and. c_associated(r_p)) then
      call c_f_pointer(r_p, r, [n])
      call fc_generate_xyz(n, ra, dec, r, .true., x, y, z)
    else
      dummy = 0.0_dp
      call fc_generate_xyz(n, ra, dec, dummy, .false., x, y, z)
    end if
  end subroutine c_fc_generate_xyz

  subroutine c_fc_quick_assign(cen_p, npatch, has_z, n, x_p, y_p, z_p, patches_p) &
      bind(C, name='fc_quick_assign')
    type(c_ptr), value :: cen_p, x_p, y_p, z_p, patches_p
    integer(c_int32_t), value :: npatch, has_z
    integer(c_int64_t), value :: n
    real(dp), pointer :: cen(:), x(:), y(:), z(:)
    integer(i64), pointer :: patches(:)
    real(dp), target :: dummy(1)
    integer(i64) :: ncen

    if (n <= 0_c_int64_t .or. npatch <= 0_c_int32_t) return
    if (has_z /= 0_c_int32_t .and. c_associated(z_p)) then
      ncen = int(npatch, i64) * 3_i64
      call c_f_pointer(cen_p, cen, [ncen])
      call c_f_pointer(x_p, x, [n])
      call c_f_pointer(y_p, y, [n])
      call c_f_pointer(z_p, z, [n])
      call c_f_pointer(patches_p, patches, [n])
      call fc_quick_assign(cen, npatch, .true., n, x, y, z, patches)
    else
      ncen = int(npatch, i64) * 2_i64
      call c_f_pointer(cen_p, cen, [ncen])
      call c_f_pointer(x_p, x, [n])
      call c_f_pointer(y_p, y, [n])
      call c_f_pointer(patches_p, patches, [n])
      dummy = 0.0_dp
      call fc_quick_assign(cen, npatch, .false., n, x, y, dummy, patches)
    end if
  end subroutine c_fc_quick_assign

  subroutine c_fc_select_patch(patch, cen_p, npatch, has_z, n, x_p, y_p, z_p, use_p) &
      bind(C, name='fc_select_patch')
    integer(c_int32_t), value :: patch, npatch, has_z
    type(c_ptr), value :: cen_p, x_p, y_p, z_p, use_p
    integer(c_int64_t), value :: n
    real(dp), pointer :: cen(:), x(:), y(:), z(:)
    integer(i64), pointer :: use_out(:)
    real(dp), target :: dummy(1)
    integer(i64) :: ncen

    if (n <= 0_c_int64_t .or. npatch <= 0_c_int32_t) return
    if (has_z /= 0_c_int32_t .and. c_associated(z_p)) then
      ncen = int(npatch, i64) * 3_i64
      call c_f_pointer(cen_p, cen, [ncen])
      call c_f_pointer(x_p, x, [n])
      call c_f_pointer(y_p, y, [n])
      call c_f_pointer(z_p, z, [n])
      call c_f_pointer(use_p, use_out, [n])
      call fc_select_patch(patch, cen, npatch, .true., n, x, y, z, use_out)
    else
      ncen = int(npatch, i64) * 2_i64
      call c_f_pointer(cen_p, cen, [ncen])
      call c_f_pointer(x_p, x, [n])
      call c_f_pointer(y_p, y, [n])
      call c_f_pointer(use_p, use_out, [n])
      dummy = 0.0_dp
      call fc_select_patch(patch, cen, npatch, .false., n, x, y, dummy, use_out)
    end if
  end subroutine c_fc_select_patch

  function c_fc_field_create(dtype, coord, nobj, x_p, y_p, z_p, has_z, &
                             d1_p, d2_p, has_d1, has_d2, w_p, wpos_p, has_wpos, &
                             minsize, maxsize, sm, seed, brute, mintop, maxtop) &
      result(handle) bind(C, name='fc_field_create')
    integer(c_int32_t), value :: dtype, coord, has_z, has_d1, has_d2, has_wpos
    integer(c_int32_t), value :: sm, brute, mintop, maxtop
    integer(c_int64_t), value :: nobj, seed
    real(c_double), value :: minsize, maxsize
    type(c_ptr), value :: x_p, y_p, z_p, d1_p, d2_p, w_p, wpos_p
    integer(c_int32_t) :: handle

    real(dp), pointer :: x(:), y(:), z(:), d1(:), d2(:), w(:), wpos(:)
    real(dp), target :: dummy(1)
    integer(i32) :: i, slot
    integer(i64) :: nn

    call ensure_field_pool()
    slot = -1_i32
    do i = 1_i32, g_fields_cap
      if (.not. g_fields(i)%active) then
        slot = i
        exit
      end if
    end do
    if (slot < 0_i32) then
      handle = -1_c_int32_t
      return
    end if

    dummy = 0.0_dp
    nn = max(1_i64, nobj)
    if (nobj > 0_c_int64_t) then
      call c_f_pointer(x_p, x, [nn])
      call c_f_pointer(y_p, y, [nn])
      call c_f_pointer(w_p, w, [nn])
    else
      x => dummy; y => dummy; w => dummy
    end if
    if (has_z /= 0_c_int32_t .and. c_associated(z_p) .and. nobj > 0_c_int64_t) then
      call c_f_pointer(z_p, z, [nn])
    else
      z => dummy
    end if
    if (has_d1 /= 0_c_int32_t .and. c_associated(d1_p) .and. nobj > 0_c_int64_t) then
      call c_f_pointer(d1_p, d1, [nn])
    else
      d1 => dummy
    end if
    if (has_d2 /= 0_c_int32_t .and. c_associated(d2_p) .and. nobj > 0_c_int64_t) then
      call c_f_pointer(d2_p, d2, [nn])
    else
      d2 => dummy
    end if
    if (has_wpos /= 0_c_int32_t .and. c_associated(wpos_p) .and. nobj > 0_c_int64_t) then
      call c_f_pointer(wpos_p, wpos, [nn])
    else
      wpos => dummy
    end if

    call fc_field_init(g_fields(slot), dtype, coord, nobj, x, y, z, (has_z /= 0_c_int32_t), &
                       d1, d2, (has_d1 /= 0_c_int32_t), (has_d2 /= 0_c_int32_t), &
                       w, wpos, (has_wpos /= 0_c_int32_t), &
                       minsize, maxsize, sm, seed, (brute /= 0_c_int32_t), mintop, maxtop)
    handle = slot
  end function c_fc_field_create

  function c_fc_field_free(handle) result(rc) bind(C, name='fc_field_free')
    integer(c_int32_t), value :: handle
    integer(c_int32_t) :: rc
    if (.not. valid_handle(handle)) then
      rc = -1_c_int32_t
      return
    end if
#ifdef _CUDA
    call fcd_free_field(handle)
#endif
    call fc_field_destroy(g_fields(handle))
    rc = 0_c_int32_t
  end function c_fc_field_free

  function c_fc_field_get_nobj(handle) result(res) bind(C, name='fc_field_get_nobj')
    integer(c_int32_t), value :: handle
    integer(c_int64_t) :: res
    if (.not. valid_handle(handle)) then
      res = -1_c_int64_t
      return
    end if
    res = g_fields(handle)%nobj
  end function c_fc_field_get_nobj

  function c_fc_field_get_size(handle) result(res) bind(C, name='fc_field_get_size')
    integer(c_int32_t), value :: handle
    real(c_double) :: res
    if (.not. valid_handle(handle)) then
      res = -1.0_dp
      return
    end if
    res = g_fields(handle)%field_size
  end function c_fc_field_get_size

  function c_fc_field_get_ntoplevel(handle) result(res) bind(C, name='fc_field_get_ntoplevel')
    integer(c_int32_t), value :: handle
    integer(c_int64_t) :: res
    if (.not. valid_handle(handle)) then
      res = -1_c_int64_t
      return
    end if
    call fc_field_build_cells(g_fields(handle))
    res = g_fields(handle)%ntop
  end function c_fc_field_get_ntoplevel

  function c_fc_field_get_tree_stats(handle, nnodes_p, ntop_p, top_n_p, top_size_p, &
                                     top_x_p, top_y_p, top_z_p, max_top_out) &
      result(rc) bind(C, name='fc_field_get_tree_stats')
    integer(c_int32_t), value :: handle
    type(c_ptr), value :: nnodes_p, ntop_p, top_n_p, top_size_p, top_x_p, top_y_p, top_z_p
    integer(c_int64_t), value :: max_top_out
    integer(c_int32_t) :: rc
    integer(i64), pointer :: nnodes_f, ntop_f, top_n(:)
    real(dp), pointer :: top_size(:), top_x(:), top_y(:), top_z(:)
    integer(i64) :: k, m, node

    if (.not. valid_handle(handle)) then
      rc = -1_c_int32_t; return
    end if
    call fc_field_build_cells(g_fields(handle))
    if (c_associated(nnodes_p)) then
      call c_f_pointer(nnodes_p, nnodes_f)
      nnodes_f = g_fields(handle)%nnodes
    end if
    if (c_associated(ntop_p)) then
      call c_f_pointer(ntop_p, ntop_f)
      ntop_f = g_fields(handle)%ntop
    end if
    m = min(g_fields(handle)%ntop, max_top_out)
    if (m > 0_i64) then
      if (c_associated(top_n_p)) call c_f_pointer(top_n_p, top_n, [m])
      if (c_associated(top_size_p)) call c_f_pointer(top_size_p, top_size, [m])
      if (c_associated(top_x_p)) call c_f_pointer(top_x_p, top_x, [m])
      if (c_associated(top_y_p)) call c_f_pointer(top_y_p, top_y, [m])
      if (c_associated(top_z_p)) call c_f_pointer(top_z_p, top_z, [m])
      do k = 1_i64, m
        node = g_fields(handle)%top_nodes(k)
        if (c_associated(top_n_p)) top_n(k) = g_fields(handle)%cn(node)
        if (c_associated(top_size_p)) top_size(k) = real(g_fields(handle)%csize(node), dp)
        if (c_associated(top_x_p)) top_x(k) = g_fields(handle)%cx(node)
        if (c_associated(top_y_p)) top_y(k) = g_fields(handle)%cy(node)
        if (c_associated(top_z_p)) then
          if (g_fields(handle)%coord /= FC_FLAT) then
            top_z(k) = g_fields(handle)%cz(node)
          else
            top_z(k) = 0.0_dp
          end if
        end if
      end do
    end if
    rc = 0_c_int32_t
  end function c_fc_field_get_tree_stats

  function c_fc_field_count_near(handle, x, y, z, sep) result(cnt) &
      bind(C, name='fc_field_count_near')
    integer(c_int32_t), value :: handle
    real(c_double), value :: x, y, z, sep
    integer(c_int64_t) :: cnt
    if (.not. valid_handle(handle)) then
      cnt = -1_c_int64_t; return
    end if
    cnt = fc_field_count_near(g_fields(handle), x, y, z, sep)
  end function c_fc_field_count_near

  function c_fc_field_get_near(handle, x, y, z, sep, indices_p, n) result(rc) &
      bind(C, name='fc_field_get_near')
    integer(c_int32_t), value :: handle
    real(c_double), value :: x, y, z, sep
    type(c_ptr), value :: indices_p
    integer(c_int64_t), value :: n
    integer(c_int32_t) :: rc
    integer(i64), pointer :: indices(:)

    if (.not. valid_handle(handle)) then
      rc = -1_c_int32_t; return
    end if
    if (n > 0_c_int64_t .and. c_associated(indices_p)) then
      call c_f_pointer(indices_p, indices, [n])
      call fc_field_get_near(g_fields(handle), x, y, z, sep, indices, n)
    end if
    rc = 0_c_int32_t
  end function c_fc_field_get_near

  function c_fc_field_kmeans_init_tree(handle, cen_p, npatch, seed) result(rc) &
      bind(C, name='fc_field_kmeans_init_tree')
    integer(c_int32_t), value :: handle, npatch
    type(c_ptr), value :: cen_p
    integer(c_int64_t), value :: seed
    integer(c_int32_t) :: rc
    real(dp), pointer :: cen(:)
    integer(i64) :: clen

    if (.not. valid_handle(handle)) then
      rc = -1_c_int32_t; return
    end if
    if (g_fields(handle)%coord == FC_FLAT) then
      clen = int(npatch, i64) * 2_i64
    else
      clen = int(npatch, i64) * 3_i64
    end if
    call c_f_pointer(cen_p, cen, [clen])
    call fc_kmeans_init_tree(g_fields(handle), cen, npatch, seed)
    rc = 0_c_int32_t
  end function c_fc_field_kmeans_init_tree

  function c_fc_field_kmeans_init_rand(handle, cen_p, npatch, seed) result(rc) &
      bind(C, name='fc_field_kmeans_init_rand')
    integer(c_int32_t), value :: handle, npatch
    type(c_ptr), value :: cen_p
    integer(c_int64_t), value :: seed
    integer(c_int32_t) :: rc
    real(dp), pointer :: cen(:)
    integer(i64) :: clen

    if (.not. valid_handle(handle)) then
      rc = -1_c_int32_t; return
    end if
    if (g_fields(handle)%coord == FC_FLAT) then
      clen = int(npatch, i64) * 2_i64
    else
      clen = int(npatch, i64) * 3_i64
    end if
    call c_f_pointer(cen_p, cen, [clen])
    call fc_kmeans_init_rand(g_fields(handle), cen, npatch, seed)
    rc = 0_c_int32_t
  end function c_fc_field_kmeans_init_rand

  function c_fc_field_kmeans_init_kmpp(handle, cen_p, npatch, seed) result(rc) &
      bind(C, name='fc_field_kmeans_init_kmpp')
    integer(c_int32_t), value :: handle, npatch
    type(c_ptr), value :: cen_p
    integer(c_int64_t), value :: seed
    integer(c_int32_t) :: rc
    real(dp), pointer :: cen(:)
    integer(i64) :: clen

    if (.not. valid_handle(handle)) then
      rc = -1_c_int32_t; return
    end if
    if (g_fields(handle)%coord == FC_FLAT) then
      clen = int(npatch, i64) * 2_i64
    else
      clen = int(npatch, i64) * 3_i64
    end if
    call c_f_pointer(cen_p, cen, [clen])
    call fc_kmeans_init_kmpp(g_fields(handle), cen, npatch, seed)
    rc = 0_c_int32_t
  end function c_fc_field_kmeans_init_kmpp

  function c_fc_field_kmeans_run(handle, cen_p, npatch, max_iter, tol, alt) result(rc) &
      bind(C, name='fc_field_kmeans_run')
    integer(c_int32_t), value :: handle, npatch, max_iter, alt
    type(c_ptr), value :: cen_p
    real(c_double), value :: tol
    integer(c_int32_t) :: rc
    real(dp), pointer :: cen(:)
    integer(i64) :: clen

    if (.not. valid_handle(handle)) then
      rc = -1_c_int32_t; return
    end if
    if (g_fields(handle)%coord == FC_FLAT) then
      clen = int(npatch, i64) * 2_i64
    else
      clen = int(npatch, i64) * 3_i64
    end if
    call c_f_pointer(cen_p, cen, [clen])
    call fc_kmeans_run(g_fields(handle), cen, npatch, max_iter, tol, (alt /= 0_c_int32_t))
    rc = 0_c_int32_t
  end function c_fc_field_kmeans_run

  function c_fc_field_kmeans_assign(handle, cen_p, npatch, patches_p, n) result(rc) &
      bind(C, name='fc_field_kmeans_assign')
    integer(c_int32_t), value :: handle, npatch
    type(c_ptr), value :: cen_p, patches_p
    integer(c_int64_t), value :: n
    integer(c_int32_t) :: rc
    real(dp), pointer :: cen(:)
    integer(i64), pointer :: patches(:)
    integer(i64) :: clen

    if (.not. valid_handle(handle)) then
      rc = -1_c_int32_t; return
    end if
    if (g_fields(handle)%coord == FC_FLAT) then
      clen = int(npatch, i64) * 2_i64
    else
      clen = int(npatch, i64) * 3_i64
    end if
    call c_f_pointer(cen_p, cen, [clen])
    call c_f_pointer(patches_p, patches, [n])
    call fc_kmeans_assign(g_fields(handle), cen, npatch, patches, n)
    rc = 0_c_int32_t
  end function c_fc_field_kmeans_assign

  function c_fc_corr2_process_auto(dtype, bin_type, minsep, maxsep, nbins, binsize, b, a, &
                                   minrpar, maxrpar, xp, yp, zp, field_handle, metric, quick, &
                                   xi0_p, xi1_p, xi2_p, xi3_p, meanr_p, meanlogr_p, &
                                   weight_p, npairs_p) result(rc) &
      bind(C, name='fc_corr2_process_auto')
    integer(c_int32_t), value :: dtype, bin_type, nbins, field_handle, metric, quick
    real(c_double), value :: minsep, maxsep, binsize, b, a, minrpar, maxrpar, xp, yp, zp
    type(c_ptr), value :: xi0_p, xi1_p, xi2_p, xi3_p, meanr_p, meanlogr_p, weight_p, npairs_p
    integer(c_int32_t) :: rc

    type(fc_corr2_cfg_t) :: cfg
    real(dp), pointer :: xi0(:), xi1(:), xi2(:), xi3(:), meanr(:), meanlogr(:), weight(:), npairs(:)
    real(dp), target :: dummy(1)
#ifdef _STDPAR
    logical :: stdpar_handled
#endif

    if (.not. valid_handle(field_handle)) then
      rc = -1_c_int32_t; return
    end if
    dummy = 0.0_dp
    if (c_associated(xi0_p)) then; call c_f_pointer(xi0_p, xi0, [nbins]); else; xi0 => dummy; end if
    if (c_associated(xi1_p)) then; call c_f_pointer(xi1_p, xi1, [nbins]); else; xi1 => dummy; end if
    if (c_associated(xi2_p)) then; call c_f_pointer(xi2_p, xi2, [nbins]); else; xi2 => dummy; end if
    if (c_associated(xi3_p)) then; call c_f_pointer(xi3_p, xi3, [nbins]); else; xi3 => dummy; end if
    call c_f_pointer(meanr_p, meanr, [nbins])
    call c_f_pointer(meanlogr_p, meanlogr, [nbins])
    call c_f_pointer(weight_p, weight, [nbins])
    call c_f_pointer(npairs_p, npairs, [nbins])

    call fc_corr2_cfg_init(cfg, dtype, dtype, bin_type, minsep, maxsep, nbins, binsize, &
                           b, a, minrpar, maxrpar, xp, yp, zp)
#ifdef _CUDA
    if (g_fields(field_handle)%brute) then
      call fcd_exact2_process_auto(cfg, field_handle, g_fields(field_handle), metric, &
                                   (quick /= 0_c_int32_t), xi0, xi1, xi2, xi3, &
                                   meanr, meanlogr, weight, npairs)
    else
      call fcd_frontier2_process_auto(cfg, field_handle, g_fields(field_handle), metric, &
                                      (quick /= 0_c_int32_t), xi0, xi1, xi2, xi3, &
                                      meanr, meanlogr, weight, npairs)
    end if
#elif defined(_STDPAR)
    stdpar_handled = .false.
    if (g_fields(field_handle)%brute .or. (b == 0.0_dp .and. a == 0.0_dp)) then
      call fc_stdpar_exact2_auto(cfg, g_fields(field_handle), metric, (quick /= 0_c_int32_t), &
                                 xi0, xi1, xi2, xi3, meanr, meanlogr, weight, npairs, stdpar_handled)
    end if
    if (.not. stdpar_handled) then
      call fc_corr2_process_auto(cfg, g_fields(field_handle), metric, (quick /= 0_c_int32_t), &
                                 xi0, xi1, xi2, xi3, meanr, meanlogr, weight, npairs)
    end if
#else
    call fc_corr2_process_auto(cfg, g_fields(field_handle), metric, (quick /= 0_c_int32_t), &
                               xi0, xi1, xi2, xi3, meanr, meanlogr, weight, npairs)
#endif
    rc = 0_c_int32_t
  end function c_fc_corr2_process_auto

  function c_fc_corr2_process_cross(dtype1, dtype2, bin_type, minsep, maxsep, nbins, binsize, &
                                    b, a, minrpar, maxrpar, xp, yp, zp, &
                                    f1_handle, f2_handle, metric, quick, &
                                    xi0_p, xi1_p, xi2_p, xi3_p, meanr_p, meanlogr_p, &
                                    weight_p, npairs_p) result(rc) &
      bind(C, name='fc_corr2_process_cross')
    integer(c_int32_t), value :: dtype1, dtype2, bin_type, nbins, f1_handle, f2_handle, metric, quick
    real(c_double), value :: minsep, maxsep, binsize, b, a, minrpar, maxrpar, xp, yp, zp
    type(c_ptr), value :: xi0_p, xi1_p, xi2_p, xi3_p, meanr_p, meanlogr_p, weight_p, npairs_p
    integer(c_int32_t) :: rc

    type(fc_corr2_cfg_t) :: cfg
    real(dp), pointer :: xi0(:), xi1(:), xi2(:), xi3(:), meanr(:), meanlogr(:), weight(:), npairs(:)
    real(dp), target :: dummy(1)
#ifdef _STDPAR
    logical :: stdpar_handled
#endif

    if (.not. valid_handle(f1_handle) .or. .not. valid_handle(f2_handle)) then
      rc = -1_c_int32_t; return
    end if
    dummy = 0.0_dp
    if (c_associated(xi0_p)) then; call c_f_pointer(xi0_p, xi0, [nbins]); else; xi0 => dummy; end if
    if (c_associated(xi1_p)) then; call c_f_pointer(xi1_p, xi1, [nbins]); else; xi1 => dummy; end if
    if (c_associated(xi2_p)) then; call c_f_pointer(xi2_p, xi2, [nbins]); else; xi2 => dummy; end if
    if (c_associated(xi3_p)) then; call c_f_pointer(xi3_p, xi3, [nbins]); else; xi3 => dummy; end if
    call c_f_pointer(meanr_p, meanr, [nbins])
    call c_f_pointer(meanlogr_p, meanlogr, [nbins])
    call c_f_pointer(weight_p, weight, [nbins])
    call c_f_pointer(npairs_p, npairs, [nbins])

    call fc_corr2_cfg_init(cfg, dtype1, dtype2, bin_type, minsep, maxsep, nbins, binsize, &
                           b, a, minrpar, maxrpar, xp, yp, zp)
#ifdef _CUDA
    if (g_fields(f1_handle)%brute .and. g_fields(f2_handle)%brute) then
      call fcd_exact2_process_cross(cfg, f1_handle, g_fields(f1_handle), &
                                    f2_handle, g_fields(f2_handle), metric, &
                                    (quick /= 0_c_int32_t), xi0, xi1, xi2, xi3, &
                                    meanr, meanlogr, weight, npairs)
    else
      call fcd_frontier2_process_cross(cfg, f1_handle, g_fields(f1_handle), &
                                       f2_handle, g_fields(f2_handle), metric, &
                                       (quick /= 0_c_int32_t), xi0, xi1, xi2, xi3, &
                                       meanr, meanlogr, weight, npairs)
    end if
#elif defined(_STDPAR)
    stdpar_handled = .false.
    if ((g_fields(f1_handle)%brute .and. g_fields(f2_handle)%brute) .or. &
        (b == 0.0_dp .and. a == 0.0_dp)) then
      call fc_stdpar_exact2_cross(cfg, g_fields(f1_handle), g_fields(f2_handle), &
                                  metric, (quick /= 0_c_int32_t), &
                                  xi0, xi1, xi2, xi3, meanr, meanlogr, weight, npairs, stdpar_handled)
    end if
    if (.not. stdpar_handled) then
      call fc_corr2_process_cross(cfg, g_fields(f1_handle), g_fields(f2_handle), &
                                  metric, (quick /= 0_c_int32_t), &
                                  xi0, xi1, xi2, xi3, meanr, meanlogr, weight, npairs)
    end if
#else
    call fc_corr2_process_cross(cfg, g_fields(f1_handle), g_fields(f2_handle), &
                                metric, (quick /= 0_c_int32_t), &
                                xi0, xi1, xi2, xi3, meanr, meanlogr, weight, npairs)
#endif
    rc = 0_c_int32_t
  end function c_fc_corr2_process_cross

  function c_fc_corr2_trivially_zero(bin_type, minsep, maxsep, nbins, binsize, b, a, &
                                     minrpar, maxrpar, xp, yp, zp, metric, coord, &
                                     x1, y1, z1, s1, x2, y2, z2, s2) result(res) &
      bind(C, name='fc_corr2_trivially_zero')
    integer(c_int32_t), value :: bin_type, nbins, metric, coord
    real(c_double), value :: minsep, maxsep, binsize, b, a, minrpar, maxrpar, xp, yp, zp
    real(c_double), value :: x1, y1, z1, s1, x2, y2, z2, s2
    integer(c_int32_t) :: res
    type(fc_corr2_cfg_t) :: cfg

    call fc_corr2_cfg_init(cfg, 0_i32, 0_i32, bin_type, minsep, maxsep, nbins, binsize, &
                           b, a, minrpar, maxrpar, xp, yp, zp)
    res = fc_corr2_trivially_zero(cfg, metric, coord, x1, y1, z1, s1, x2, y2, z2, s2)
  end function c_fc_corr2_trivially_zero

  function c_fc_corr2_sample_pairs(dtype1, dtype2, bin_type, minsep, maxsep, nbins, binsize, &
                                   b, a, minrpar, maxrpar, xp, yp, zp, &
                                   f1_handle, f2_handle, samp_minsep, samp_maxsep, &
                                   metric, seed, i1_p, i2_p, sep_p, n) result(k_tot) &
      bind(C, name='fc_corr2_sample_pairs')
    integer(c_int32_t), value :: dtype1, dtype2, bin_type, nbins, f1_handle, f2_handle, metric
    real(c_double), value :: minsep, maxsep, binsize, b, a, minrpar, maxrpar, xp, yp, zp
    real(c_double), value :: samp_minsep, samp_maxsep
    integer(c_int64_t), value :: seed, n
    type(c_ptr), value :: i1_p, i2_p, sep_p
    integer(c_int64_t) :: k_tot

    type(fc_corr2_cfg_t) :: cfg
    integer(i64), pointer :: i1(:), i2(:)
    real(dp), pointer :: sep(:)

    if (.not. valid_handle(f1_handle) .or. .not. valid_handle(f2_handle)) then
      k_tot = -1_c_int64_t; return
    end if
    call c_f_pointer(i1_p, i1, [n])
    call c_f_pointer(i2_p, i2, [n])
    call c_f_pointer(sep_p, sep, [n])
    call fc_corr2_cfg_init(cfg, dtype1, dtype2, bin_type, minsep, maxsep, nbins, binsize, &
                           b, a, minrpar, maxrpar, xp, yp, zp)
    k_tot = fc_corr2_sample_pairs(cfg, g_fields(f1_handle), g_fields(f2_handle), &
                                  samp_minsep, samp_maxsep, metric, seed, i1, i2, sep, n)
  end function c_fc_corr2_sample_pairs

  function c_fc_get_mp_k_clamp_count() result(cnt) bind(C, name='fc_get_mp_k_clamp_count')
    integer(c_int64_t) :: cnt
    cnt = fc_get_mp_k_clamp_count()
  end function c_fc_get_mp_k_clamp_count

  subroutine c_fc_reset_mp_k_clamp_count() bind(C, name='fc_reset_mp_k_clamp_count')
    call fc_reset_mp_k_clamp_count()
  end subroutine c_fc_reset_mp_k_clamp_count

  subroutine corr3_flush_accum(acc, z0_p, z1_p, z2_p, z3_p, z4_p, z5_p, z6_p, z7_p, &
      md1_p, mld1_p, md2_p, mld2_p, md3_p, mld3_p, mu_p, mv_p, w_p, wi_p, nt_p)
    type(fc_corr3_accum_t), intent(in) :: acc
    type(c_ptr), intent(in) :: z0_p, z1_p, z2_p, z3_p, z4_p, z5_p, z6_p, z7_p
    type(c_ptr), intent(in) :: md1_p, mld1_p, md2_p, mld2_p, md3_p, mld3_p, mu_p, mv_p, w_p, wi_p, nt_p
    real(dp), pointer :: p(:)
    integer(i32) :: n

    n = acc%ntot
    if (n <= 0_i32) return
    if (acc%n_zeta >= 1_i32 .and. c_associated(z0_p)) then; call c_f_pointer(z0_p, p, [n]); p = p + acc%zeta(:, 1); end if
    if (acc%n_zeta >= 2_i32 .and. c_associated(z1_p)) then; call c_f_pointer(z1_p, p, [n]); p = p + acc%zeta(:, 2); end if
    if (acc%n_zeta >= 3_i32 .and. c_associated(z2_p)) then; call c_f_pointer(z2_p, p, [n]); p = p + acc%zeta(:, 3); end if
    if (acc%n_zeta >= 4_i32 .and. c_associated(z3_p)) then; call c_f_pointer(z3_p, p, [n]); p = p + acc%zeta(:, 4); end if
    if (acc%n_zeta >= 5_i32 .and. c_associated(z4_p)) then; call c_f_pointer(z4_p, p, [n]); p = p + acc%zeta(:, 5); end if
    if (acc%n_zeta >= 6_i32 .and. c_associated(z5_p)) then; call c_f_pointer(z5_p, p, [n]); p = p + acc%zeta(:, 6); end if
    if (acc%n_zeta >= 7_i32 .and. c_associated(z6_p)) then; call c_f_pointer(z6_p, p, [n]); p = p + acc%zeta(:, 7); end if
    if (acc%n_zeta >= 8_i32 .and. c_associated(z7_p)) then; call c_f_pointer(z7_p, p, [n]); p = p + acc%zeta(:, 8); end if
    if (c_associated(md1_p))  then; call c_f_pointer(md1_p,  p, [n]); p = p + acc%meand1;    end if
    if (c_associated(mld1_p)) then; call c_f_pointer(mld1_p, p, [n]); p = p + acc%meanlogd1; end if
    if (c_associated(md2_p))  then; call c_f_pointer(md2_p,  p, [n]); p = p + acc%meand2;    end if
    if (c_associated(mld2_p)) then; call c_f_pointer(mld2_p, p, [n]); p = p + acc%meanlogd2; end if
    if (c_associated(md3_p))  then; call c_f_pointer(md3_p,  p, [n]); p = p + acc%meand3;    end if
    if (c_associated(mld3_p)) then; call c_f_pointer(mld3_p, p, [n]); p = p + acc%meanlogd3; end if
    if (c_associated(mu_p))   then; call c_f_pointer(mu_p,   p, [n]); p = p + acc%meanu;     end if
    if (c_associated(mv_p))   then; call c_f_pointer(mv_p,   p, [n]); p = p + acc%meanv;     end if
    if (c_associated(w_p))    then; call c_f_pointer(w_p,    p, [n]); p = p + acc%weight;    end if
    if (acc%has_weight_im .and. c_associated(wi_p)) then
      call c_f_pointer(wi_p, p, [n]); p = p + acc%weight_im
    end if
    if (c_associated(nt_p))   then; call c_f_pointer(nt_p,   p, [n]); p = p + acc%ntri;      end if
  end subroutine corr3_flush_accum

  function c_fc_corr3_process_auto(dtype, bin_type, &
      minsep, maxsep, nbins, binsize, b, a, &
      minu, maxu, nubins, ubinsize, bu, &
      minv, maxv, nvbins, vbinsize, bv, &
      minrpar, maxrpar, xp, yp, zp, &
      field_handle, metric, quick, &
      z0_p, z1_p, z2_p, z3_p, z4_p, z5_p, z6_p, z7_p, &
      md1_p, mld1_p, md2_p, mld2_p, md3_p, mld3_p, mu_p, mv_p, w_p, wi_p, nt_p) &
      result(rc) bind(C, name='fc_corr3_process_auto')
    integer(c_int32_t), value :: dtype, bin_type, nbins, nubins, nvbins, field_handle, metric, quick
    real(c_double), value :: minsep, maxsep, binsize, b, a, minu, maxu, ubinsize, bu
    real(c_double), value :: minv, maxv, vbinsize, bv, minrpar, maxrpar, xp, yp, zp
    type(c_ptr), value :: z0_p, z1_p, z2_p, z3_p, z4_p, z5_p, z6_p, z7_p
    type(c_ptr), value :: md1_p, mld1_p, md2_p, mld2_p, md3_p, mld3_p, mu_p, mv_p, w_p, wi_p, nt_p
    integer(c_int32_t) :: rc
    type(fc_corr3_cfg_t) :: cfg
    type(fc_corr3_accum_t) :: acc

    if (.not. valid_handle(field_handle)) then
      rc = -1_c_int32_t; return
    end if
    call fc_corr3_cfg_init(cfg, bin_type, dtype, dtype, dtype, &
        minsep, maxsep, nbins, binsize, b, a, &
        minu, maxu, nubins, ubinsize, bu, &
        minv, maxv, nvbins, vbinsize, bv, &
        minrpar, maxrpar, xp, yp, zp)
    call fc_corr3_accum_alloc(acc, cfg%ntot, cfg%n_zeta, c_associated(wi_p))
#ifdef _CUDA
    call fcd_corr3_process_auto(cfg, field_handle, g_fields(field_handle), metric, &
                                g_fields(field_handle)%coord, (quick /= 0_c_int32_t), acc)
#else
    call fc_corr3_process_auto(cfg, g_fields(field_handle), metric, g_fields(field_handle)%coord, &
                               (quick /= 0_c_int32_t), acc)
#endif
    call corr3_flush_accum(acc, z0_p, z1_p, z2_p, z3_p, z4_p, z5_p, z6_p, z7_p, &
        md1_p, mld1_p, md2_p, mld2_p, md3_p, mld3_p, mu_p, mv_p, w_p, wi_p, nt_p)
    call fc_corr3_accum_destroy(acc)
    rc = 0_c_int32_t
  end function c_fc_corr3_process_auto

  function c_fc_corr3_process_cross12(dtype1, dtype2, dtype3, bin_type, &
      minsep, maxsep, nbins, binsize, b, a, &
      minu, maxu, nubins, ubinsize, bu, &
      minv, maxv, nvbins, vbinsize, bv, &
      minrpar, maxrpar, xp, yp, zp, &
      f1_handle, f2_handle, ordered, metric, quick, &
      z0_p, z1_p, z2_p, z3_p, z4_p, z5_p, z6_p, z7_p, &
      md1_p, mld1_p, md2_p, mld2_p, md3_p, mld3_p, mu_p, mv_p, w_p, wi_p, nt_p) &
      result(rc) bind(C, name='fc_corr3_process_cross12')
    integer(c_int32_t), value :: dtype1, dtype2, dtype3, bin_type, nbins, nubins, nvbins
    integer(c_int32_t), value :: f1_handle, f2_handle, ordered, metric, quick
    real(c_double), value :: minsep, maxsep, binsize, b, a, minu, maxu, ubinsize, bu
    real(c_double), value :: minv, maxv, vbinsize, bv, minrpar, maxrpar, xp, yp, zp
    type(c_ptr), value :: z0_p, z1_p, z2_p, z3_p, z4_p, z5_p, z6_p, z7_p
    type(c_ptr), value :: md1_p, mld1_p, md2_p, mld2_p, md3_p, mld3_p, mu_p, mv_p, w_p, wi_p, nt_p
    integer(c_int32_t) :: rc
    type(fc_corr3_cfg_t) :: cfg
    type(fc_corr3_accum_t) :: acc

    if (.not. valid_handle(f1_handle) .or. .not. valid_handle(f2_handle)) then
      rc = -1_c_int32_t; return
    end if
    call fc_corr3_cfg_init(cfg, bin_type, dtype1, dtype2, dtype3, &
        minsep, maxsep, nbins, binsize, b, a, &
        minu, maxu, nubins, ubinsize, bu, &
        minv, maxv, nvbins, vbinsize, bv, &
        minrpar, maxrpar, xp, yp, zp)
    call fc_corr3_accum_alloc(acc, cfg%ntot, cfg%n_zeta, c_associated(wi_p))
#ifdef _CUDA
    call fcd_corr3_process_cross12(cfg, f1_handle, g_fields(f1_handle), f2_handle, g_fields(f2_handle), &
                                   ordered, metric, g_fields(f1_handle)%coord, (quick /= 0_c_int32_t), acc)
#else
    call fc_corr3_process_cross12(cfg, g_fields(f1_handle), g_fields(f2_handle), ordered, &
                                  metric, g_fields(f1_handle)%coord, (quick /= 0_c_int32_t), acc)
#endif
    call corr3_flush_accum(acc, z0_p, z1_p, z2_p, z3_p, z4_p, z5_p, z6_p, z7_p, &
        md1_p, mld1_p, md2_p, mld2_p, md3_p, mld3_p, mu_p, mv_p, w_p, wi_p, nt_p)
    call fc_corr3_accum_destroy(acc)
    rc = 0_c_int32_t
  end function c_fc_corr3_process_cross12

  function c_fc_corr3_process_cross21(dtype1, dtype2, dtype3, bin_type, &
      minsep, maxsep, nbins, binsize, b, a, &
      minu, maxu, nubins, ubinsize, bu, &
      minv, maxv, nvbins, vbinsize, bv, &
      minrpar, maxrpar, xp, yp, zp, &
      f1_handle, f2_handle, ordered, metric, quick, &
      z0_p, z1_p, z2_p, z3_p, z4_p, z5_p, z6_p, z7_p, &
      md1_p, mld1_p, md2_p, mld2_p, md3_p, mld3_p, mu_p, mv_p, w_p, wi_p, nt_p) &
      result(rc) bind(C, name='fc_corr3_process_cross21')
    integer(c_int32_t), value :: dtype1, dtype2, dtype3, bin_type, nbins, nubins, nvbins
    integer(c_int32_t), value :: f1_handle, f2_handle, ordered, metric, quick
    real(c_double), value :: minsep, maxsep, binsize, b, a, minu, maxu, ubinsize, bu
    real(c_double), value :: minv, maxv, vbinsize, bv, minrpar, maxrpar, xp, yp, zp
    type(c_ptr), value :: z0_p, z1_p, z2_p, z3_p, z4_p, z5_p, z6_p, z7_p
    type(c_ptr), value :: md1_p, mld1_p, md2_p, mld2_p, md3_p, mld3_p, mu_p, mv_p, w_p, wi_p, nt_p
    integer(c_int32_t) :: rc
    type(fc_corr3_cfg_t) :: cfg
    type(fc_corr3_accum_t) :: acc

    if (.not. valid_handle(f1_handle) .or. .not. valid_handle(f2_handle)) then
      rc = -1_c_int32_t; return
    end if
    call fc_corr3_cfg_init(cfg, bin_type, dtype1, dtype2, dtype3, &
        minsep, maxsep, nbins, binsize, b, a, &
        minu, maxu, nubins, ubinsize, bu, &
        minv, maxv, nvbins, vbinsize, bv, &
        minrpar, maxrpar, xp, yp, zp)
    call fc_corr3_accum_alloc(acc, cfg%ntot, cfg%n_zeta, c_associated(wi_p))
#ifdef _CUDA
    call fcd_corr3_process_cross21(cfg, f1_handle, g_fields(f1_handle), f2_handle, g_fields(f2_handle), &
                                   ordered, metric, g_fields(f1_handle)%coord, (quick /= 0_c_int32_t), acc)
#else
    call fc_corr3_process_cross21(cfg, g_fields(f1_handle), g_fields(f2_handle), ordered, &
                                  metric, g_fields(f1_handle)%coord, (quick /= 0_c_int32_t), acc)
#endif
    call corr3_flush_accum(acc, z0_p, z1_p, z2_p, z3_p, z4_p, z5_p, z6_p, z7_p, &
        md1_p, mld1_p, md2_p, mld2_p, md3_p, mld3_p, mu_p, mv_p, w_p, wi_p, nt_p)
    call fc_corr3_accum_destroy(acc)
    rc = 0_c_int32_t
  end function c_fc_corr3_process_cross21

  function c_fc_corr3_process_cross(dtype1, dtype2, dtype3, bin_type, &
      minsep, maxsep, nbins, binsize, b, a, &
      minu, maxu, nubins, ubinsize, bu, &
      minv, maxv, nvbins, vbinsize, bv, &
      minrpar, maxrpar, xp, yp, zp, &
      f1_handle, f2_handle, f3_handle, ordered, metric, quick, &
      z0_p, z1_p, z2_p, z3_p, z4_p, z5_p, z6_p, z7_p, &
      md1_p, mld1_p, md2_p, mld2_p, md3_p, mld3_p, mu_p, mv_p, w_p, wi_p, nt_p) &
      result(rc) bind(C, name='fc_corr3_process_cross')
    integer(c_int32_t), value :: dtype1, dtype2, dtype3, bin_type, nbins, nubins, nvbins
    integer(c_int32_t), value :: f1_handle, f2_handle, f3_handle, ordered, metric, quick
    real(c_double), value :: minsep, maxsep, binsize, b, a, minu, maxu, ubinsize, bu
    real(c_double), value :: minv, maxv, vbinsize, bv, minrpar, maxrpar, xp, yp, zp
    type(c_ptr), value :: z0_p, z1_p, z2_p, z3_p, z4_p, z5_p, z6_p, z7_p
    type(c_ptr), value :: md1_p, mld1_p, md2_p, mld2_p, md3_p, mld3_p, mu_p, mv_p, w_p, wi_p, nt_p
    integer(c_int32_t) :: rc
    type(fc_corr3_cfg_t) :: cfg
    type(fc_corr3_accum_t) :: acc

    if (.not. valid_handle(f1_handle) .or. .not. valid_handle(f2_handle) .or. &
        .not. valid_handle(f3_handle)) then
      rc = -1_c_int32_t; return
    end if
    call fc_corr3_cfg_init(cfg, bin_type, dtype1, dtype2, dtype3, &
        minsep, maxsep, nbins, binsize, b, a, &
        minu, maxu, nubins, ubinsize, bu, &
        minv, maxv, nvbins, vbinsize, bv, &
        minrpar, maxrpar, xp, yp, zp)
    call fc_corr3_accum_alloc(acc, cfg%ntot, cfg%n_zeta, c_associated(wi_p))
#ifdef _CUDA
    call fcd_corr3_process_cross(cfg, f1_handle, g_fields(f1_handle), f2_handle, g_fields(f2_handle), &
                                 f3_handle, g_fields(f3_handle), ordered, metric, &
                                 g_fields(f1_handle)%coord, (quick /= 0_c_int32_t), acc)
#else
    call fc_corr3_process_cross(cfg, g_fields(f1_handle), g_fields(f2_handle), g_fields(f3_handle), &
                                ordered, metric, g_fields(f1_handle)%coord, &
                                (quick /= 0_c_int32_t), acc)
#endif
    call corr3_flush_accum(acc, z0_p, z1_p, z2_p, z3_p, z4_p, z5_p, z6_p, z7_p, &
        md1_p, mld1_p, md2_p, mld2_p, md3_p, mld3_p, mu_p, mv_p, w_p, wi_p, nt_p)
    call fc_corr3_accum_destroy(acc)
    rc = 0_c_int32_t
  end function c_fc_corr3_process_cross

  function c_fc_corr3_trivially_zero(bin_type, &
      minsep, maxsep, nbins, binsize, b, a, &
      minu, maxu, nubins, ubinsize, bu, &
      minv, maxv, nvbins, vbinsize, bv, &
      minrpar, maxrpar, xp, yp, zp, metric, coord, &
      x1, y1, z1, s1, x2, y2, z2, s2, x3, y3, z3, s3, ordered, p13) &
      result(res) bind(C, name='fc_corr3_trivially_zero')
    integer(c_int32_t), value :: bin_type, nbins, nubins, nvbins, metric, coord, ordered, p13
    real(c_double), value :: minsep, maxsep, binsize, b, a, minu, maxu, ubinsize, bu
    real(c_double), value :: minv, maxv, vbinsize, bv, minrpar, maxrpar, xp, yp, zp
    real(c_double), value :: x1, y1, z1, s1, x2, y2, z2, s2, x3, y3, z3, s3
    integer(c_int32_t) :: res
    type(fc_corr3_cfg_t) :: cfg

    call fc_corr3_cfg_init(cfg, bin_type, 0_i32, 0_i32, 0_i32, &
        minsep, maxsep, nbins, binsize, b, a, &
        minu, maxu, nubins, ubinsize, bu, &
        minv, maxv, nvbins, vbinsize, bv, &
        minrpar, maxrpar, xp, yp, zp)
    if (fc_corr3_trivially_zero(cfg, metric, coord, &
        x1, y1, z1, s1, x2, y2, z2, s2, x3, y3, z3, s3, &
        ordered, (p13 /= 0_c_int32_t))) then
      res = 1_c_int32_t
    else
      res = 0_c_int32_t
    end if
  end function c_fc_corr3_trivially_zero

end module fc_capi
