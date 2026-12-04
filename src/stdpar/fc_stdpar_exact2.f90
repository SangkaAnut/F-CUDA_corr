! Pure ISO Fortran 2018 do concurrent 2-point exact-mode correlation engine.
! Uses DFS-ordered bounding-sphere bucket pruning + 2-stage fixed-worker-lane
! atomic-free reduction for fast, deterministic GPU/CPU execution.
module fc_stdpar_exact2
  use fc_kinds, only: dp, sp, i32, i64, FC_FLAT, FC_SPHERE, &
                      FC_NDATA, FC_KDATA, FC_GDATA, &
                      FC_EUCLIDEAN, FC_ARC, FC_LOG, FC_LINEAR
  use fc_tree, only: fc_field_t, fc_node_t
  use fc_field, only: fc_field_build_cells
  use fc_corr2, only: fc_corr2_cfg_t
  implicit none
  private

  public :: fc_stdpar_exact2_auto, fc_stdpar_exact2_cross, &
            stdpar_reset_stats, stdpar_get_stats

  integer(i32), parameter :: STDPAR_N_WORKERS = 2048_i32
  integer(i32), parameter :: MAX_SLICE_PAIRS = 32768_i32
  integer(i64), parameter :: MAX_PAIRS_PER_SLICE = 16000000_i64
  integer(i64), parameter :: MAX_LANE_BYTES = 33554432_i64

  ! Buffer-memory and launch-slice telemetry counters
  integer(i64), save :: g_peak_vram_bytes = 0_i64
  integer(i64), save :: g_total_slices = 0_i64
  integer(i64), save :: g_gpu_calls = 0_i64
  real(dp), save :: g_max_slice_ms = 0.0_dp

contains

  subroutine stdpar_reset_stats()
    g_peak_vram_bytes = 0_i64
    g_max_slice_ms = 0.0_dp
    g_total_slices = 0_i64
    g_gpu_calls = 0_i64
  end subroutine stdpar_reset_stats

  subroutine stdpar_get_stats(peak_vram_bytes, max_slice_ms, total_slices, gpu_calls)
    integer(i64), intent(out) :: peak_vram_bytes, total_slices, gpu_calls
    real(dp), intent(out) :: max_slice_ms

    peak_vram_bytes = g_peak_vram_bytes
    max_slice_ms = g_max_slice_ms
    total_slices = g_total_slices
    gpu_calls = g_gpu_calls
  end subroutine stdpar_get_stats

  pure function is_supported_exact2(cfg, coord, metric) result(ok)
    type(fc_corr2_cfg_t), intent(in) :: cfg
    integer(i32), intent(in) :: coord, metric
    logical :: ok

    ok = .false.
    if (cfg%bin_type /= FC_LOG .and. cfg%bin_type /= FC_LINEAR) return
    if (.not. ((metric == FC_EUCLIDEAN .and. (coord == FC_FLAT .or. coord == FC_SPHERE)) .or. &
               (metric == FC_ARC .and. coord == FC_SPHERE))) return

    select case (cfg%algo)
    case (0_i32, 1_i32)
      ok = .true.
    case (2_i32)
      ok = (cfg%dtype2 == FC_GDATA)
    case (3_i32)
      ok = (cfg%dtype1 == FC_GDATA .and. cfg%dtype2 == FC_GDATA)
    case default
      ok = .false.
    end select
  end function is_supported_exact2

  subroutine extract_active_leaves(f, nleaves, lx, ly, lz, lw, ld1, ld2, ln)
    type(fc_field_t), intent(in) :: f
    integer(i64), intent(out) :: nleaves
    real(dp), allocatable, intent(out) :: lx(:), ly(:), lz(:), lw(:), ld1(:), ld2(:)
    integer(i64), allocatable, intent(out) :: ln(:)

    integer(i64), allocatable :: stk(:), leaf_nodes(:)
    integer(i64) :: nn, k, sp_top, u, i
    type(fc_node_t) :: nd

    nleaves = 0_i64
    nn = f%nnodes
    if (nn <= 0_i64 .or. f%ntop <= 0_i64) return

    allocate(stk(nn), leaf_nodes(nn))
    sp_top = 0_i64
    do k = f%ntop, 1_i64, -1_i64
      sp_top = sp_top + 1_i64
      stk(sp_top) = f%top_nodes(k)
    end do

    do while (sp_top > 0_i64)
      u = stk(sp_top)
      sp_top = sp_top - 1_i64
      nd = f%nodes(u)
      if (nd%w == 0.0_sp) cycle
      if (nd%left == 0_i64) then
        nleaves = nleaves + 1_i64
        leaf_nodes(nleaves) = u
      else
        sp_top = sp_top + 1_i64
        stk(sp_top) = nd%right
        sp_top = sp_top + 1_i64
        stk(sp_top) = nd%left
      end if
    end do
    deallocate(stk)

    if (nleaves <= 0_i64) then
      deallocate(leaf_nodes)
      return
    end if

    allocate(lx(nleaves), ly(nleaves), lz(nleaves), lw(nleaves), &
             ld1(nleaves), ld2(nleaves), ln(nleaves))
    do i = 1_i64, nleaves
      nd = f%nodes(leaf_nodes(i))
      lx(i) = nd%x
      ly(i) = nd%y
      if (f%coord /= FC_FLAT) then
        lz(i) = nd%z
      else
        lz(i) = 0.0_dp
      end if
      lw(i) = real(nd%w, dp)
      ln(i) = nd%n
      if (f%dtype == FC_KDATA) then
        ld1(i) = real(nd%v1, dp)
        ld2(i) = 0.0_dp
      else if (f%dtype /= FC_NDATA) then
        ld1(i) = real(nd%v1, dp)
        ld2(i) = real(nd%v2, dp)
      else
        ld1(i) = real(nd%w, dp)
        ld2(i) = 0.0_dp
      end if
    end do
    deallocate(leaf_nodes)
  end subroutine extract_active_leaves

  subroutine build_leaf_buckets(coord, nleaves, tile_cap, lx, ly, lz, &
                                nb, b_start, b_end, b_cx, b_cy, b_cz, b_rad)
    integer(i32), intent(in) :: coord
    integer(i64), intent(in) :: nleaves, tile_cap
    real(dp), intent(in) :: lx(nleaves), ly(nleaves), lz(nleaves)
    integer(i64), intent(out) :: nb
    integer(i64), allocatable, intent(out) :: b_start(:), b_end(:)
    real(dp), allocatable, intent(out) :: b_cx(:), b_cy(:), b_cz(:), b_rad(:)

    integer(i64) :: b, s_idx, e_idx, i
    real(dp) :: cx, cy, cz, inv_cnt, dx, dy, dz, dsq, max_dsq

    nb = (nleaves + tile_cap - 1_i64) / tile_cap
    allocate(b_start(nb), b_end(nb), b_cx(nb), b_cy(nb), b_cz(nb), b_rad(nb))

    do b = 1_i64, nb
      s_idx = (b - 1_i64) * tile_cap + 1_i64
      e_idx = min(nleaves, b * tile_cap)
      b_start(b) = s_idx
      b_end(b) = e_idx
      cx = 0.0_dp; cy = 0.0_dp; cz = 0.0_dp
      do i = s_idx, e_idx
        cx = cx + lx(i)
        cy = cy + ly(i)
        if (coord /= FC_FLAT) cz = cz + lz(i)
      end do
      inv_cnt = 1.0_dp / real(e_idx - s_idx + 1_i64, dp)
      cx = cx * inv_cnt; cy = cy * inv_cnt; cz = cz * inv_cnt
      max_dsq = 0.0_dp
      do i = s_idx, e_idx
        dx = lx(i) - cx
        dy = ly(i) - cy
        if (coord /= FC_FLAT) then
          dz = lz(i) - cz
          dsq = dx*dx + dy*dy + dz*dz
        else
          dsq = dx*dx + dy*dy
        end if
        if (dsq > max_dsq) max_dsq = dsq
      end do
      b_cx(b) = cx
      b_cy(b) = cy
      b_cz(b) = cz
      b_rad(b) = sqrt(max_dsq) * (1.0_dp + 1.0e-12_dp) + 1.0e-14_dp
    end do
  end subroutine build_leaf_buckets

  pure function bucket_pair_keep(coord, metric, minsep, maxsep, &
                                 x1, y1, z1, r1, x2, y2, z2, r2) result(keep)
    integer(i32), intent(in) :: coord, metric
    real(dp), intent(in) :: minsep, maxsep, x1, y1, z1, r1, x2, y2, z2, r2
    logical :: keep
    real(dp) :: dx, dy, dz, d, d_min, d_max, theta_min, theta_max

    dx = x2 - x1
    dy = y2 - y1
    if (coord == FC_FLAT) then
      d = sqrt(dx*dx + dy*dy)
    else
      dz = z2 - z1
      d = sqrt(dx*dx + dy*dy + dz*dz)
    end if
    d_min = max(0.0_dp, d - r1 - r2)
    if (metric == FC_EUCLIDEAN) then
      d_max = d + r1 + r2
      keep = (d_max >= minsep .and. d_min < maxsep)
    else
      d_max = min(2.0_dp, d + r1 + r2)
      theta_min = 2.0_dp * asin(min(1.0_dp, 0.5_dp * d_min))
      theta_max = 2.0_dp * asin(min(1.0_dp, 0.5_dp * d_max))
      keep = (theta_max >= minsep .and. theta_min < maxsep)
    end if
  end function bucket_pair_keep

  subroutine launch_bucket_slice(coord, metric, bin_type, algo, nbins, n_slots, &
                                 minsep, logminsep, binsize, minsepsq, maxsepsq, &
                                 quick_loc, is_auto, n_workers, slice_cnt, &
                                 slice_b1, slice_b2, nb1, b1_start, b1_end, &
                                 nb2, b2_start, b2_end, &
                                 nleaves1, lx1, ly1, lz1, lw1, ld1_1, ld2_1, ln1, &
                                 nleaves2, lx2, ly2, lz2, lw2, ld1_2, ld2_2, ln2, lane)
    integer(i32), intent(in) :: coord, metric, bin_type, algo, nbins, n_slots
    real(dp), intent(in) :: minsep, logminsep, binsize, minsepsq, maxsepsq
    logical, intent(in) :: quick_loc, is_auto
    integer(i32), intent(in) :: n_workers, slice_cnt
    integer(i32), intent(in) :: slice_b1(slice_cnt), slice_b2(slice_cnt)
    integer(i64), intent(in) :: nb1, nb2, nleaves1, nleaves2
    integer(i64), intent(in) :: b1_start(nb1), b1_end(nb1), b2_start(nb2), b2_end(nb2)
    real(dp), intent(in) :: lx1(nleaves1), ly1(nleaves1), lz1(nleaves1), lw1(nleaves1)
    real(dp), intent(in) :: ld1_1(nleaves1), ld2_1(nleaves1)
    integer(i64), intent(in) :: ln1(nleaves1)
    real(dp), intent(in) :: lx2(nleaves2), ly2(nleaves2), lz2(nleaves2), lw2(nleaves2)
    real(dp), intent(in) :: ld1_2(nleaves2), ld2_2(nleaves2)
    integer(i64), intent(in) :: ln2(nleaves2)
    real(dp), intent(inout) :: lane(n_workers, nbins * n_slots)

    integer(i32) :: w, k, base
    integer(i64) :: bp, b1, b2, s1, e1, s2, e2, i1, i2, j_lo, t0, t1, trate
    real(dp) :: x1, y1, z1, w1, n1_dp, a1, b1_v, x2, y2, z2
    real(dp) :: dx, dy, dz, dsq, arg, theta, rsq, r, logr, ww, nn, wk1
    real(dp) :: z1r, z1i, z2r, z2i, rx, ry, n2, r2r, r2i, er, ei, nr, ni
    real(dp) :: z1rz2r, z1rz2i, z1iz2r, z1iz2i, slice_ms
    logical :: self_tile

    call system_clock(count=t0, count_rate=trate)
    do concurrent (w = 1_i32:n_workers) &
        local(bp, b1, b2, s1, e1, s2, e2, self_tile, i1, i2, j_lo, &
              x1, y1, z1, w1, n1_dp, a1, b1_v, x2, y2, z2, &
              dx, dy, dz, dsq, arg, theta, rsq, r, logr, k, base, ww, nn, wk1, &
              z1r, z1i, z2r, z2i, rx, ry, n2, r2r, r2i, er, ei, nr, ni, &
              z1rz2r, z1rz2i, z1iz2r, z1iz2i)
      do bp = int(w, i64), int(slice_cnt, i64), int(n_workers, i64)
        b1 = int(slice_b1(bp), i64)
        b2 = int(slice_b2(bp), i64)
        s1 = b1_start(b1); e1 = b1_end(b1)
        s2 = b2_start(b2); e2 = b2_end(b2)
        self_tile = (is_auto .and. b1 == b2)

        do i1 = s1, e1
          x1 = lx1(i1); y1 = ly1(i1); z1 = lz1(i1)
          w1 = lw1(i1); n1_dp = real(ln1(i1), dp)
          a1 = ld1_1(i1); b1_v = ld2_1(i1)
          if (self_tile) then
            j_lo = i1 + 1_i64
          else
            j_lo = s2
          end if

          do i2 = j_lo, e2
            x2 = lx2(i2); y2 = ly2(i2)
            dx = x2 - x1
            dy = y2 - y1
            if (coord == FC_FLAT) then
              rsq = dx*dx + dy*dy
            else
              z2 = lz2(i2)
              dz = z2 - z1
              dsq = dx*dx + dy*dy + dz*dz
              if (metric == FC_ARC) then
                arg = min(1.0_dp, 0.5_dp * sqrt(dsq))
                theta = 2.0_dp * asin(arg)
                rsq = theta * theta
              else
                rsq = dsq
              end if
            end if

            if (rsq < minsepsq .or. rsq >= maxsepsq) cycle

            r = sqrt(rsq)
            logr = log(r)
            if (bin_type == FC_LOG) then
              k = int((logr - logminsep) / binsize, i32)
            else
              k = int((r - minsep) / binsize, i32)
            end if
            if (k == nbins) k = k - 1_i32
            if (k < 0_i32 .or. k >= nbins) cycle

            base = k * n_slots
            ww = w1 * lw2(i2)
            lane(w, base + 1_i32) = lane(w, base + 1_i32) + ww
            if (.not. quick_loc) then
              nn = n1_dp * real(ln2(i2), dp)
              lane(w, base + 2_i32) = lane(w, base + 2_i32) + nn
              lane(w, base + 3_i32) = lane(w, base + 3_i32) + ww * r
              lane(w, base + 4_i32) = lane(w, base + 4_i32) + ww * logr
            end if

            if (algo == 1_i32) then
              lane(w, base + 5_i32) = lane(w, base + 5_i32) + a1 * ld1_2(i2)
            else if (algo == 2_i32) then
              z2r = ld1_2(i2); z2i = ld2_2(i2)
              if (coord == FC_FLAT) then
                n2 = dx*dx + dy*dy
                if (n2 <= 0.0_dp) n2 = 1.0_dp
                r2r = dx*dx - dy*dy
                r2i = 2.0_dp * dx * dy
              else
                rx = y1 * x2 - x1 * y2
                ry = -((z1 - z2) + 0.5_dp * z2 * dsq)
                n2 = rx*rx + ry*ry
                if (n2 <= 0.0_dp) n2 = 1.0_dp
                r2r = rx*rx - ry*ry
                r2i = 2.0_dp * rx * ry
              end if
              er = r2r / n2
              ei = -r2i / n2
              nr = z2r * er - z2i * ei
              ni = z2r * ei + z2i * er
              wk1 = -a1
              lane(w, base + 5_i32) = lane(w, base + 5_i32) + nr * wk1
              lane(w, base + 6_i32) = lane(w, base + 6_i32) + ni * wk1
            else if (algo == 3_i32) then
              z1r = a1; z1i = b1_v
              z2r = ld1_2(i2); z2i = ld2_2(i2)
              if (coord == FC_FLAT) then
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
              else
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
              end if
              z1rz2r = z2r * z1r
              z1rz2i = z2r * z1i
              z1iz2r = z2i * z1r
              z1iz2i = z2i * z1i
              lane(w, base + 5_i32) = lane(w, base + 5_i32) + (z1rz2r + z1iz2i)
              lane(w, base + 6_i32) = lane(w, base + 6_i32) + (z1rz2i - z1iz2r)
              lane(w, base + 7_i32) = lane(w, base + 7_i32) + (z1rz2r - z1iz2i)
              lane(w, base + 8_i32) = lane(w, base + 8_i32) + (z1rz2i + z1iz2r)
            end if
          end do
        end do
      end do
    end do
    call system_clock(count=t1)
    if (trate > 0_i64) then
      slice_ms = real(t1 - t0, dp) * 1000.0_dp / real(trate, dp)
      if (slice_ms > g_max_slice_ms) g_max_slice_ms = slice_ms
    end if
    g_total_slices = g_total_slices + 1_i64
  end subroutine launch_bucket_slice

  subroutine run_stdpar_exact2(cfg, coord, metric, quick, is_auto, &
                               nleaves1, lx1, ly1, lz1, lw1, ld1_1, ld2_1, ln1, &
                               nleaves2, lx2, ly2, lz2, lw2, ld1_2, ld2_2, ln2, &
                               nb1, b1_start, b1_end, b1_cx, b1_cy, b1_cz, b1_rad, &
                               nb2, b2_start, b2_end, b2_cx, b2_cy, b2_cz, b2_rad, &
                               leaf_bytes, xi0, xi1, xi2, xi3, meanr, meanlogr, weight, npairs)
    type(fc_corr2_cfg_t), intent(in) :: cfg
    integer(i32), intent(in) :: coord, metric
    logical, intent(in) :: quick, is_auto
    integer(i64), intent(in) :: nleaves1, nleaves2, nb1, nb2, leaf_bytes
    real(dp), intent(in) :: lx1(nleaves1), ly1(nleaves1), lz1(nleaves1), lw1(nleaves1)
    real(dp), intent(in) :: ld1_1(nleaves1), ld2_1(nleaves1)
    integer(i64), intent(in) :: ln1(nleaves1)
    real(dp), intent(in) :: lx2(nleaves2), ly2(nleaves2), lz2(nleaves2), lw2(nleaves2)
    real(dp), intent(in) :: ld1_2(nleaves2), ld2_2(nleaves2)
    integer(i64), intent(in) :: ln2(nleaves2)
    integer(i64), intent(in) :: b1_start(nb1), b1_end(nb1), b2_start(nb2), b2_end(nb2)
    real(dp), intent(in) :: b1_cx(nb1), b1_cy(nb1), b1_cz(nb1), b1_rad(nb1)
    real(dp), intent(in) :: b2_cx(nb2), b2_cy(nb2), b2_cz(nb2), b2_rad(nb2)
    real(dp), intent(inout) :: xi0(*), xi1(*), xi2(*), xi3(*)
    real(dp), intent(inout) :: meanr(*), meanlogr(*), weight(*), npairs(*)

    real(dp), allocatable :: lane(:,:), slice_out(:)
    integer(i32), allocatable :: slice_b1(:), slice_b2(:)
    integer(i32) :: nbins, algo, n_slots, hist_stride, n_workers, w, b_idx, k, base, slice_cnt
    integer(i64) :: buf_bytes, tot_bytes, b1, b2, b2_lo, n1_b, n2_b, slice_ops
    real(dp) :: s

    nbins = cfg%nbins
    algo = cfg%algo
    select case (algo)
    case (0_i32); n_slots = 4_i32
    case (1_i32); n_slots = 5_i32
    case (2_i32); n_slots = 6_i32
    case default; n_slots = 8_i32
    end select

    hist_stride = nbins * n_slots
    n_workers = min(STDPAR_N_WORKERS, max(256_i32, int(MAX_LANE_BYTES / (int(hist_stride, i64) * 8_i64), i32)))

    allocate(lane(n_workers, hist_stride), slice_out(hist_stride))
    allocate(slice_b1(MAX_SLICE_PAIRS), slice_b2(MAX_SLICE_PAIRS))
    buf_bytes = (int(n_workers, i64) * int(hist_stride, i64) + int(hist_stride, i64)) * 8_i64 &
              + int(MAX_SLICE_PAIRS, i64) * 8_i64
    tot_bytes = leaf_bytes + buf_bytes
    if (tot_bytes > g_peak_vram_bytes) g_peak_vram_bytes = tot_bytes
    g_gpu_calls = g_gpu_calls + 1_i64

    ! Kernel 1: zero worker-lane histogram buffer
    do concurrent (b_idx = 1_i32:hist_stride, w = 1_i32:n_workers)
      lane(w, b_idx) = 0.0_dp
    end do

    ! Kernel 2: conservative bucket-pruned WDDM-safe slices
    slice_cnt = 0_i32
    slice_ops = 0_i64
    do b1 = 1_i64, nb1
      n1_b = b1_end(b1) - b1_start(b1) + 1_i64
      if (is_auto) then
        b2_lo = b1
      else
        b2_lo = 1_i64
      end if
      do b2 = b2_lo, nb2
        if (.not. bucket_pair_keep(coord, metric, cfg%minsep, cfg%maxsep, &
                                   b1_cx(b1), b1_cy(b1), b1_cz(b1), b1_rad(b1), &
                                   b2_cx(b2), b2_cy(b2), b2_cz(b2), b2_rad(b2))) cycle
        n2_b = b2_end(b2) - b2_start(b2) + 1_i64
        slice_cnt = slice_cnt + 1_i32
        slice_b1(slice_cnt) = int(b1, i32)
        slice_b2(slice_cnt) = int(b2, i32)
        slice_ops = slice_ops + n1_b * n2_b

        if (slice_cnt == MAX_SLICE_PAIRS .or. slice_ops >= MAX_PAIRS_PER_SLICE) then
          call launch_bucket_slice(coord, metric, cfg%bin_type, algo, nbins, n_slots, &
                                   cfg%minsep, cfg%logminsep, cfg%binsize, cfg%minsepsq, cfg%maxsepsq, &
                                   quick, is_auto, n_workers, slice_cnt, &
                                   slice_b1(1:slice_cnt), slice_b2(1:slice_cnt), &
                                   nb1, b1_start, b1_end, nb2, b2_start, b2_end, &
                                   nleaves1, lx1, ly1, lz1, lw1, ld1_1, ld2_1, ln1, &
                                   nleaves2, lx2, ly2, lz2, lw2, ld1_2, ld2_2, ln2, lane)
          slice_cnt = 0_i32
          slice_ops = 0_i64
        end if
      end do
    end do
    if (slice_cnt > 0_i32) then
      call launch_bucket_slice(coord, metric, cfg%bin_type, algo, nbins, n_slots, &
                               cfg%minsep, cfg%logminsep, cfg%binsize, cfg%minsepsq, cfg%maxsepsq, &
                               quick, is_auto, n_workers, slice_cnt, &
                               slice_b1(1:slice_cnt), slice_b2(1:slice_cnt), &
                               nb1, b1_start, b1_end, nb2, b2_start, b2_end, &
                               nleaves1, lx1, ly1, lz1, lw1, ld1_1, ld2_1, ln1, &
                               nleaves2, lx2, ly2, lz2, lw2, ld1_2, ld2_2, ln2, lane)
    end if

    ! Kernel 3: deterministic reduction over worker lanes
    do concurrent (b_idx = 1_i32:hist_stride) local(w, s)
      s = 0.0_dp
      do w = 1_i32, n_workers
        s = s + lane(w, b_idx)
      end do
      slice_out(b_idx) = s
    end do

    do k = 1_i32, nbins
      base = (k - 1_i32) * n_slots
      weight(k) = weight(k) + slice_out(base + 1_i32)
      if (.not. quick) then
        npairs(k) = npairs(k) + slice_out(base + 2_i32)
        meanr(k) = meanr(k) + slice_out(base + 3_i32)
        meanlogr(k) = meanlogr(k) + slice_out(base + 4_i32)
      end if
      if (algo == 1_i32) then
        xi0(k) = xi0(k) + slice_out(base + 5_i32)
      else if (algo == 2_i32) then
        xi0(k) = xi0(k) + slice_out(base + 5_i32)
        xi1(k) = xi1(k) + slice_out(base + 6_i32)
      else if (algo == 3_i32) then
        xi0(k) = xi0(k) + slice_out(base + 5_i32)
        xi1(k) = xi1(k) + slice_out(base + 6_i32)
        xi2(k) = xi2(k) + slice_out(base + 7_i32)
        xi3(k) = xi3(k) + slice_out(base + 8_i32)
      end if
    end do

    deallocate(lane, slice_out, slice_b1, slice_b2)
  end subroutine run_stdpar_exact2

  subroutine fc_stdpar_exact2_auto(cfg, f, metric, quick, xi0, xi1, xi2, xi3, &
                                   meanr, meanlogr, weight, npairs, handled)
    type(fc_corr2_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(inout) :: f
    integer(i32), intent(in) :: metric
    logical, intent(in) :: quick
    real(dp), intent(inout) :: xi0(*), xi1(*), xi2(*), xi3(*)
    real(dp), intent(inout) :: meanr(*), meanlogr(*), weight(*), npairs(*)
    logical, intent(out) :: handled

    integer(i64) :: nleaves, nb, tile_cap, leaf_bytes
    real(dp), allocatable :: lx(:), ly(:), lz(:), lw(:), ld1(:), ld2(:)
    integer(i64), allocatable :: ln(:), b_start(:), b_end(:)
    real(dp), allocatable :: b_cx(:), b_cy(:), b_cz(:), b_rad(:)

    handled = .false.
    if (.not. is_supported_exact2(cfg, f%coord, metric)) return
    handled = .true.
    if (cfg%nbins <= 0_i32 .or. f%nobj <= 0_i64) return

    call fc_field_build_cells(f)
    call extract_active_leaves(f, nleaves, lx, ly, lz, lw, ld1, ld2, ln)
    if (nleaves < 2_i64) then
      if (allocated(lx)) deallocate(lx, ly, lz, lw, ld1, ld2, ln)
      return
    end if

    if (nleaves < 8192_i64) then
      tile_cap = 16_i64
    else
      tile_cap = 64_i64
    end if
    call build_leaf_buckets(f%coord, nleaves, tile_cap, lx, ly, lz, &
                            nb, b_start, b_end, b_cx, b_cy, b_cz, b_rad)
    leaf_bytes = nleaves * 7_i64 * 8_i64 + nb * 6_i64 * 8_i64
    call run_stdpar_exact2(cfg, f%coord, metric, quick, .true., &
                           nleaves, lx, ly, lz, lw, ld1, ld2, ln, &
                           nleaves, lx, ly, lz, lw, ld1, ld2, ln, &
                           nb, b_start, b_end, b_cx, b_cy, b_cz, b_rad, &
                           nb, b_start, b_end, b_cx, b_cy, b_cz, b_rad, &
                           leaf_bytes, xi0, xi1, xi2, xi3, meanr, meanlogr, weight, npairs)
    deallocate(lx, ly, lz, lw, ld1, ld2, ln, b_start, b_end, b_cx, b_cy, b_cz, b_rad)
  end subroutine fc_stdpar_exact2_auto

  subroutine fc_stdpar_exact2_cross(cfg, f1, f2, metric, quick, xi0, xi1, xi2, xi3, &
                                    meanr, meanlogr, weight, npairs, handled)
    type(fc_corr2_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(inout) :: f1, f2
    integer(i32), intent(in) :: metric
    logical, intent(in) :: quick
    real(dp), intent(inout) :: xi0(*), xi1(*), xi2(*), xi3(*)
    real(dp), intent(inout) :: meanr(*), meanlogr(*), weight(*), npairs(*)
    logical, intent(out) :: handled

    integer(i64) :: nleaves1, nleaves2, nb1, nb2, tile_cap, leaf_bytes
    real(dp), allocatable :: lx1(:), ly1(:), lz1(:), lw1(:), ld1_1(:), ld2_1(:)
    real(dp), allocatable :: lx2(:), ly2(:), lz2(:), lw2(:), ld1_2(:), ld2_2(:)
    integer(i64), allocatable :: ln1(:), ln2(:), b1_start(:), b1_end(:), b2_start(:), b2_end(:)
    real(dp), allocatable :: b1_cx(:), b1_cy(:), b1_cz(:), b1_rad(:)
    real(dp), allocatable :: b2_cx(:), b2_cy(:), b2_cz(:), b2_rad(:)

    handled = .false.
    if (.not. is_supported_exact2(cfg, f1%coord, metric)) return
    handled = .true.
    if (cfg%nbins <= 0_i32 .or. f1%nobj <= 0_i64 .or. f2%nobj <= 0_i64) return

    call fc_field_build_cells(f1)
    call fc_field_build_cells(f2)
    call extract_active_leaves(f1, nleaves1, lx1, ly1, lz1, lw1, ld1_1, ld2_1, ln1)
    if (nleaves1 <= 0_i64) then
      if (allocated(lx1)) deallocate(lx1, ly1, lz1, lw1, ld1_1, ld2_1, ln1)
      return
    end if
    call extract_active_leaves(f2, nleaves2, lx2, ly2, lz2, lw2, ld1_2, ld2_2, ln2)
    if (nleaves2 <= 0_i64) then
      deallocate(lx1, ly1, lz1, lw1, ld1_1, ld2_1, ln1)
      if (allocated(lx2)) deallocate(lx2, ly2, lz2, lw2, ld1_2, ld2_2, ln2)
      return
    end if

    if (max(nleaves1, nleaves2) < 8192_i64) then
      tile_cap = 16_i64
    else
      tile_cap = 64_i64
    end if
    call build_leaf_buckets(f1%coord, nleaves1, tile_cap, lx1, ly1, lz1, &
                            nb1, b1_start, b1_end, b1_cx, b1_cy, b1_cz, b1_rad)
    call build_leaf_buckets(f2%coord, nleaves2, tile_cap, lx2, ly2, lz2, &
                            nb2, b2_start, b2_end, b2_cx, b2_cy, b2_cz, b2_rad)

    leaf_bytes = (nleaves1 + nleaves2) * 7_i64 * 8_i64 + (nb1 + nb2) * 6_i64 * 8_i64
    call run_stdpar_exact2(cfg, f1%coord, metric, quick, .false., &
                           nleaves1, lx1, ly1, lz1, lw1, ld1_1, ld2_1, ln1, &
                           nleaves2, lx2, ly2, lz2, lw2, ld1_2, ld2_2, ln2, &
                           nb1, b1_start, b1_end, b1_cx, b1_cy, b1_cz, b1_rad, &
                           nb2, b2_start, b2_end, b2_cx, b2_cy, b2_cz, b2_rad, &
                           leaf_bytes, xi0, xi1, xi2, xi3, meanr, meanlogr, weight, npairs)
    deallocate(lx1, ly1, lz1, lw1, ld1_1, ld2_1, ln1, b1_start, b1_end, b1_cx, b1_cy, b1_cz, b1_rad)
    deallocate(lx2, ly2, lz2, lw2, ld1_2, ld2_2, ln2, b2_start, b2_end, b2_cx, b2_cy, b2_cz, b2_rad)
  end subroutine fc_stdpar_exact2_cross

end module fc_stdpar_exact2
