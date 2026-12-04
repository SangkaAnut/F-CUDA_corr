! Field construction, SetupTopLevelCells, and parallel BuildCell over SoA tree arrays.
! Ported from reference/TreeCorr-5.1.4/src/Field.cpp and src/Cell.cpp
! Copyright (c) 2003-2024 by Mike Jarvis (TreeCorr LICENSE)
module fc_field
  use ieee_arithmetic, only: ieee_value, ieee_positive_inf
  use fc_kinds, only: dp, sp, i32, i64, FC_FLAT, FC_SPHERE, FC_NDATA, FC_KDATA
  use fc_math, only: fc_sqrt
  use fc_libm, only: fc_urand
  use fc_position, only: fc_normalize_sphere
  use fc_celldata, only: fc_build_cell_pos_w, fc_calculate_sizesq, fc_finish_averages
  use fc_split, only: fc_split_data
  use fc_tree, only: fc_field_t, fc_node_t
  implicit none

  type :: top_vec_t
    integer(i64) :: count = 0_i64
    integer(i64) :: cap = 0_i64
    real(dp), allocatable :: cx(:), cy(:), cz(:), sizesq(:)
    real(sp), allocatable :: cw(:), cwk(:), cwz1(:), cwz2(:)
    integer(i64), allocatable :: lo(:), hi(:)
  end type top_vec_t

  type :: subtree_buf_t
    integer(i64) :: n = 0_i64
    integer(i64) :: cap = 0_i64
    real(dp), allocatable :: cx(:), cy(:), cz(:)
    real(sp), allocatable :: cw(:), csize(:), cwk(:), cwz1(:), cwz2(:)
    integer(i64), allocatable :: cn(:), cleft(:), cright(:), cpstart(:), cpend(:)
  end type subtree_buf_t

contains

  subroutine fc_field_destroy(f)
    type(fc_field_t), intent(inout) :: f
    if (allocated(f%px)) deallocate(f%px)
    if (allocated(f%py)) deallocate(f%py)
    if (allocated(f%pz)) deallocate(f%pz)
    if (allocated(f%pw)) deallocate(f%pw)
    if (allocated(f%pwk)) deallocate(f%pwk)
    if (allocated(f%pwz1)) deallocate(f%pwz1)
    if (allocated(f%pwz2)) deallocate(f%pwz2)
    if (allocated(f%pwpos)) deallocate(f%pwpos)
    if (allocated(f%perm)) deallocate(f%perm)
    if (allocated(f%top_nodes)) deallocate(f%top_nodes)
    if (allocated(f%cx)) deallocate(f%cx)
    if (allocated(f%cy)) deallocate(f%cy)
    if (allocated(f%cz)) deallocate(f%cz)
    if (allocated(f%cw)) deallocate(f%cw)
    if (allocated(f%csize)) deallocate(f%csize)
    if (allocated(f%cwk)) deallocate(f%cwk)
    if (allocated(f%cwz1)) deallocate(f%cwz1)
    if (allocated(f%cwz2)) deallocate(f%cwz2)
    if (allocated(f%cn)) deallocate(f%cn)
    if (allocated(f%cleft)) deallocate(f%cleft)
    if (allocated(f%cright)) deallocate(f%cright)
    if (allocated(f%cpstart)) deallocate(f%cpstart)
    if (allocated(f%cpend)) deallocate(f%cpend)
    if (allocated(f%nodes)) deallocate(f%nodes)
    if (allocated(f%csumwsq)) deallocate(f%csumwsq)
    if (allocated(f%csumwksq)) deallocate(f%csumwksq)
    if (allocated(f%csumwzsq_r)) deallocate(f%csumwzsq_r)
    if (allocated(f%csumwzsq_i)) deallocate(f%csumwzsq_i)
    if (allocated(f%csumabswzsq)) deallocate(f%csumabswzsq)
    f%active = .false.
    f%cells_built = .false.
    f%sumsq_built = .false.
    f%nobj = 0_i64
    f%ntop = 0_i64
    f%nnodes = 0_i64
  end subroutine fc_field_destroy

  subroutine fc_field_init(f, dtype, coord, nobj, x, y, z, has_z, d1, d2, has_d1, has_d2, &
                           w, wpos, has_wpos, minsize, maxsize, sm, seed, brute, mintop, maxtop)
    type(fc_field_t), intent(inout) :: f
    integer(i32), intent(in) :: dtype, coord, sm, mintop, maxtop
    integer(i64), intent(in) :: nobj, seed
    real(dp), intent(in) :: x(*), y(*), z(*), d1(*), d2(*), w(*), wpos(*)
    logical, intent(in) :: has_z, has_d1, has_d2, has_wpos, brute
    real(dp), intent(in) :: minsize, maxsize
    integer(i64) :: i
    real(dp) :: xi, yi, zi, d1i, d2i, wi, dummy_r
    real(sp) :: cwk_tmp, cwz1_tmp, cwz2_tmp

    call fc_field_destroy(f)

    f%active = .true.
    f%dtype = dtype
    f%coord = coord
    f%nobj = nobj
    f%minsize = minsize
    f%maxsize = maxsize
    f%sm = sm
    f%brute = brute
    f%mintop = mintop
    f%maxtop = maxtop
    f%cells_built = .false.
    f%sumsq_built = .false.
    f%ntop = 0_i64
    f%nnodes = 0_i64

    if (seed /= 0_i64) then
      dummy_r = fc_urand(seed)
    end if

    if (nobj <= 0_i64) then
      f%center_x = 0.0_dp; f%center_y = 0.0_dp; f%center_z = 0.0_dp
      f%sizesq = 0.0_dp
      f%field_size = 0.0_dp
      return
    end if

    allocate(f%px(nobj), f%py(nobj), f%pw(nobj), f%pwpos(nobj), f%perm(nobj))
    if (coord /= FC_FLAT) then
      allocate(f%pz(nobj))
    else
      allocate(f%pz(1))
      f%pz(1) = 0.0_dp
    end if

    if (dtype == FC_KDATA) then
      allocate(f%pwk(nobj))
      allocate(f%pwz1(1), f%pwz2(1))
    else if (dtype /= FC_NDATA) then
      allocate(f%pwk(1))
      allocate(f%pwz1(nobj), f%pwz2(nobj))
    else
      allocate(f%pwk(1), f%pwz1(1), f%pwz2(1))
    end if

    do i = 1_i64, nobj
      xi = x(i)
      yi = y(i)
      if (coord /= FC_FLAT .and. has_z) then
        zi = z(i)
      else
        zi = 0.0_dp
      end if
      if (coord == FC_SPHERE) then
        call fc_normalize_sphere(xi, yi, zi)
      end if
      f%px(i) = xi
      f%py(i) = yi
      if (coord /= FC_FLAT) f%pz(i) = zi

      wi = w(i)
      f%pw(i) = real(wi, sp)
      if (has_wpos) then
        f%pwpos(i) = wpos(i)
      else
        f%pwpos(i) = wi
      end if

      if (dtype == FC_KDATA) then
        if (has_d1) then
          d1i = d1(i)
        else
          d1i = 0.0_dp
        end if
        f%pwk(i) = real(wi * d1i, sp)
      else if (dtype /= FC_NDATA) then
        if (has_d1) then
          d1i = d1(i)
        else
          d1i = 0.0_dp
        end if
        if (has_d2) then
          d2i = d2(i)
        else
          d2i = 0.0_dp
        end if
        f%pwz1(i) = real(wi * d1i, sp)
        f%pwz2(i) = real(wi * d2i, sp)
      end if
      f%perm(i) = i - 1_i64
    end do

    ! Compute overall field center and size (Field.cpp:199-203)
    block
      real(sp) :: cw_tot
      call fc_build_cell_pos_w(coord, 1_i64, nobj, f%px, f%py, f%pz, f%pw, f%pwpos, &
                               f%center_x, f%center_y, f%center_z, cw_tot)
      call fc_finish_averages(dtype, coord, 1_i64, nobj, f%px, f%py, f%pz, &
                              f%pwk, f%pwz1, f%pwz2, &
                              f%center_x, f%center_y, f%center_z, cwk_tmp, cwz1_tmp, cwz2_tmp)
      f%sizesq = fc_calculate_sizesq(coord, f%center_x, f%center_y, f%center_z, &
                                     1_i64, nobj, f%px, f%py, f%pz)
      f%field_size = fc_sqrt(f%sizesq)
    end block
  end subroutine fc_field_init

  subroutine top_vec_push(tv, dtype, cx, cy, cz, cw, cwk, cwz1, cwz2, sizesq, lo, hi)
    type(top_vec_t), intent(inout) :: tv
    integer(i32), intent(in) :: dtype
    real(dp), intent(in) :: cx, cy, cz, sizesq
    real(sp), intent(in) :: cw, cwk, cwz1, cwz2
    integer(i64), intent(in) :: lo, hi
    integer(i64) :: new_cap, n
    real(dp), allocatable :: tmp_d(:)
    real(sp), allocatable :: tmp_s(:)
    integer(i64), allocatable :: tmp_i(:)

    if (tv%cap == 0_i64) then
      new_cap = 16_i64
      allocate(tv%cx(new_cap), tv%cy(new_cap), tv%cz(new_cap), tv%sizesq(new_cap))
      allocate(tv%cw(new_cap), tv%lo(new_cap), tv%hi(new_cap))
      if (dtype == FC_KDATA) then
        allocate(tv%cwk(new_cap), tv%cwz1(1), tv%cwz2(1))
      else if (dtype /= FC_NDATA) then
        allocate(tv%cwk(1), tv%cwz1(new_cap), tv%cwz2(new_cap))
      else
        allocate(tv%cwk(1), tv%cwz1(1), tv%cwz2(1))
      end if
      tv%cap = new_cap
    else if (tv%count >= tv%cap) then
      n = tv%count
      new_cap = tv%cap * 2_i64
      allocate(tmp_d(new_cap)); tmp_d(1:n) = tv%cx(1:n); call move_alloc(tmp_d, tv%cx)
      allocate(tmp_d(new_cap)); tmp_d(1:n) = tv%cy(1:n); call move_alloc(tmp_d, tv%cy)
      allocate(tmp_d(new_cap)); tmp_d(1:n) = tv%cz(1:n); call move_alloc(tmp_d, tv%cz)
      allocate(tmp_d(new_cap)); tmp_d(1:n) = tv%sizesq(1:n); call move_alloc(tmp_d, tv%sizesq)
      allocate(tmp_s(new_cap)); tmp_s(1:n) = tv%cw(1:n); call move_alloc(tmp_s, tv%cw)
      allocate(tmp_i(new_cap)); tmp_i(1:n) = tv%lo(1:n); call move_alloc(tmp_i, tv%lo)
      allocate(tmp_i(new_cap)); tmp_i(1:n) = tv%hi(1:n); call move_alloc(tmp_i, tv%hi)
      if (dtype == FC_KDATA) then
        allocate(tmp_s(new_cap)); tmp_s(1:n) = tv%cwk(1:n); call move_alloc(tmp_s, tv%cwk)
      else if (dtype /= FC_NDATA) then
        allocate(tmp_s(new_cap)); tmp_s(1:n) = tv%cwz1(1:n); call move_alloc(tmp_s, tv%cwz1)
        allocate(tmp_s(new_cap)); tmp_s(1:n) = tv%cwz2(1:n); call move_alloc(tmp_s, tv%cwz2)
      end if
      tv%cap = new_cap
    end if

    tv%count = tv%count + 1_i64
    n = tv%count
    tv%cx(n) = cx; tv%cy(n) = cy; tv%cz(n) = cz
    tv%sizesq(n) = sizesq
    tv%cw(n) = cw
    if (dtype == FC_KDATA) then
      tv%cwk(n) = cwk
    else if (dtype /= FC_NDATA) then
      tv%cwz1(n) = cwz1
      tv%cwz2(n) = cwz2
    end if
    tv%lo(n) = lo; tv%hi(n) = hi
  end subroutine top_vec_push

  recursive subroutine setup_top_level_cells(f, maxsizesq, lo, hi, mintop, maxtop, tv)
    type(fc_field_t), intent(inout) :: f
    real(dp), intent(in) :: maxsizesq
    integer(i64), intent(in) :: lo, hi
    integer(i32), intent(in) :: mintop, maxtop
    type(top_vec_t), intent(inout) :: tv
    real(dp) :: cx, cy, cz, sizesq
    real(sp) :: cw, cwk, cwz1, cwz2
    integer(i64) :: mid

    cwk = 0.0_sp; cwz1 = 0.0_sp; cwz2 = 0.0_sp
    if (lo == hi) then
      cx = f%px(lo); cy = f%py(lo)
      if (f%coord /= FC_FLAT) then
        cz = f%pz(lo)
      else
        cz = 0.0_dp
      end if
      cw = f%pw(lo)
      if (f%dtype == FC_KDATA) cwk = f%pwk(lo)
      if (f%dtype /= FC_NDATA .and. f%dtype /= FC_KDATA) then
        cwz1 = f%pwz1(lo); cwz2 = f%pwz2(lo)
      end if
      sizesq = 0.0_dp
    else
      call fc_build_cell_pos_w(f%coord, lo, hi, f%px, f%py, f%pz, f%pw, f%pwpos, cx, cy, cz, cw)
      sizesq = fc_calculate_sizesq(f%coord, cx, cy, cz, lo, hi, f%px, f%py, f%pz)
    end if

    if (sizesq == 0.0_dp .or. (sizesq <= maxsizesq .and. mintop <= 0_i32)) then
      if (hi > lo) then
        call fc_finish_averages(f%dtype, f%coord, lo, hi, f%px, f%py, f%pz, &
                                f%pwk, f%pwz1, f%pwz2, cx, cy, cz, cwk, cwz1, cwz2)
      end if
      call top_vec_push(tv, f%dtype, cx, cy, cz, cw, cwk, cwz1, cwz2, sizesq, lo, hi)
    else if (maxtop <= 0_i32) then
      if (hi > lo) then
        call fc_finish_averages(f%dtype, f%coord, lo, hi, f%px, f%py, f%pz, &
                                f%pwk, f%pwz1, f%pwz2, cx, cy, cz, cwk, cwz1, cwz2)
      end if
      call top_vec_push(tv, f%dtype, cx, cy, cz, cw, cwk, cwz1, cwz2, sizesq, lo, hi)
    else
      mid = fc_split_data(f%coord, f%dtype, f%sm, lo, hi, cx, cy, cz, &
                          f%px, f%py, f%pz, f%pw, f%pwpos, f%pwk, f%pwz1, f%pwz2, f%perm)
      call setup_top_level_cells(f, maxsizesq, lo, mid - 1_i64, mintop - 1_i32, maxtop - 1_i32, tv)
      call setup_top_level_cells(f, maxsizesq, mid, hi, mintop - 1_i32, maxtop - 1_i32, tv)
    end if
  end subroutine setup_top_level_cells

  subroutine subtree_init(buf, dtype, coord, init_cap)
    type(subtree_buf_t), intent(inout) :: buf
    integer(i32), intent(in) :: dtype, coord
    integer(i64), intent(in) :: init_cap
    integer(i64) :: c

    c = max(16_i64, init_cap)
    buf%n = 0_i64
    buf%cap = c
    allocate(buf%cx(c), buf%cy(c), buf%cw(c), buf%csize(c))
    allocate(buf%cn(c), buf%cleft(c), buf%cright(c), buf%cpstart(c), buf%cpend(c))
    if (coord /= FC_FLAT) then
      allocate(buf%cz(c))
    else
      allocate(buf%cz(1))
    end if
    if (dtype == FC_KDATA) then
      allocate(buf%cwk(c), buf%cwz1(1), buf%cwz2(1))
    else if (dtype /= FC_NDATA) then
      allocate(buf%cwk(1), buf%cwz1(c), buf%cwz2(c))
    else
      allocate(buf%cwk(1), buf%cwz1(1), buf%cwz2(1))
    end if
  end subroutine subtree_init

  subroutine subtree_ensure(buf, dtype, coord)
    type(subtree_buf_t), intent(inout) :: buf
    integer(i32), intent(in) :: dtype, coord
    integer(i64) :: n, new_cap
    real(dp), allocatable :: td(:)
    real(sp), allocatable :: ts(:)
    integer(i64), allocatable :: ti(:)

    if (buf%n < buf%cap) return
    n = buf%n
    new_cap = buf%cap * 2_i64
    allocate(td(new_cap)); td(1:n) = buf%cx(1:n); call move_alloc(td, buf%cx)
    allocate(td(new_cap)); td(1:n) = buf%cy(1:n); call move_alloc(td, buf%cy)
    if (coord /= FC_FLAT) then
      allocate(td(new_cap)); td(1:n) = buf%cz(1:n); call move_alloc(td, buf%cz)
    end if
    allocate(ts(new_cap)); ts(1:n) = buf%cw(1:n); call move_alloc(ts, buf%cw)
    allocate(ts(new_cap)); ts(1:n) = buf%csize(1:n); call move_alloc(ts, buf%csize)
    if (dtype == FC_KDATA) then
      allocate(ts(new_cap)); ts(1:n) = buf%cwk(1:n); call move_alloc(ts, buf%cwk)
    else if (dtype /= FC_NDATA) then
      allocate(ts(new_cap)); ts(1:n) = buf%cwz1(1:n); call move_alloc(ts, buf%cwz1)
      allocate(ts(new_cap)); ts(1:n) = buf%cwz2(1:n); call move_alloc(ts, buf%cwz2)
    end if
    allocate(ti(new_cap)); ti(1:n) = buf%cn(1:n); call move_alloc(ti, buf%cn)
    allocate(ti(new_cap)); ti(1:n) = buf%cleft(1:n); call move_alloc(ti, buf%cleft)
    allocate(ti(new_cap)); ti(1:n) = buf%cright(1:n); call move_alloc(ti, buf%cright)
    allocate(ti(new_cap)); ti(1:n) = buf%cpstart(1:n); call move_alloc(ti, buf%cpstart)
    allocate(ti(new_cap)); ti(1:n) = buf%cpend(1:n); call move_alloc(ti, buf%cpend)
    buf%cap = new_cap
  end subroutine subtree_ensure

  recursive function build_cell_rec(dtype, coord, sm, minsizesq, brute, lo, hi, &
                                    has_pre, pre_cx, pre_cy, pre_cz, pre_cw, pre_cwk, &
                                    pre_cwz1, pre_cwz2, pre_sizesq, &
                                    px, py, pz, pw, pwpos, pwk, pwz1, pwz2, perm, buf) result(idx)
    integer(i32), intent(in) :: dtype, coord, sm
    real(dp), intent(in) :: minsizesq
    logical, intent(in) :: brute, has_pre
    integer(i64), intent(in) :: lo, hi
    real(dp), intent(in) :: pre_cx, pre_cy, pre_cz, pre_sizesq
    real(sp), intent(in) :: pre_cw, pre_cwk, pre_cwz1, pre_cwz2
    real(dp), intent(inout) :: px(*), py(*), pz(*), pwpos(*)
    real(sp), intent(inout) :: pw(*), pwk(*), pwz1(*), pwz2(*)
    integer(i64), intent(inout) :: perm(*)
    type(subtree_buf_t), intent(inout) :: buf
    integer(i64) :: idx, mid, l_idx, r_idx
    real(dp) :: cx, cy, cz, sizesq
    real(sp) :: cw, cwk, cwz1, cwz2, sz_sp

    call subtree_ensure(buf, dtype, coord)
    buf%n = buf%n + 1_i64
    idx = buf%n

    cwk = 0.0_sp; cwz1 = 0.0_sp; cwz2 = 0.0_sp
    if (lo == hi) then
      cx = px(lo); cy = py(lo)
      if (coord /= FC_FLAT) then
        cz = pz(lo)
      else
        cz = 0.0_dp
      end if
      cw = pw(lo)
      if (dtype == FC_KDATA) cwk = pwk(lo)
      if (dtype /= FC_NDATA .and. dtype /= FC_KDATA) then
        cwz1 = pwz1(lo); cwz2 = pwz2(lo)
      end if
      buf%cx(idx) = cx; buf%cy(idx) = cy
      if (coord /= FC_FLAT) buf%cz(idx) = cz
      buf%cw(idx) = cw
      if (dtype == FC_KDATA) buf%cwk(idx) = cwk
      if (dtype /= FC_NDATA .and. dtype /= FC_KDATA) then
        buf%cwz1(idx) = cwz1; buf%cwz2(idx) = cwz2
      end if
      buf%csize(idx) = 0.0_sp
      buf%cn(idx) = 1_i64
      buf%cleft(idx) = 0_i64
      buf%cright(idx) = 0_i64
      buf%cpstart(idx) = lo
      buf%cpend(idx) = hi
      return
    end if

    if (has_pre) then
      cx = pre_cx; cy = pre_cy; cz = pre_cz
      cw = pre_cw; cwk = pre_cwk; cwz1 = pre_cwz1; cwz2 = pre_cwz2
      sizesq = pre_sizesq
    else
      call fc_build_cell_pos_w(coord, lo, hi, px, py, pz, pw, pwpos, cx, cy, cz, cw)
      call fc_finish_averages(dtype, coord, lo, hi, px, py, pz, pwk, pwz1, pwz2, &
                              cx, cy, cz, cwk, cwz1, cwz2)
      sizesq = fc_calculate_sizesq(coord, cx, cy, cz, lo, hi, px, py, pz)
    end if

    buf%cx(idx) = cx; buf%cy(idx) = cy
    if (coord /= FC_FLAT) buf%cz(idx) = cz
    buf%cw(idx) = cw
    if (dtype == FC_KDATA) buf%cwk(idx) = cwk
    if (dtype /= FC_NDATA .and. dtype /= FC_KDATA) then
      buf%cwz1(idx) = cwz1; buf%cwz2(idx) = cwz2
    end if
    buf%cn(idx) = hi - lo + 1_i64
    buf%cpstart(idx) = lo
    buf%cpend(idx) = hi

    if (sizesq > minsizesq) then
      if (brute) then
        sz_sp = ieee_value(0.0_sp, ieee_positive_inf)
      else
        sz_sp = real(fc_sqrt(sizesq), sp)
      end if
      buf%csize(idx) = sz_sp
      mid = fc_split_data(coord, dtype, sm, lo, hi, cx, cy, cz, &
                          px, py, pz, pw, pwpos, pwk, pwz1, pwz2, perm)
      l_idx = build_cell_rec(dtype, coord, sm, minsizesq, brute, lo, mid - 1_i64, &
                             .false., 0.0_dp, 0.0_dp, 0.0_dp, 0.0_sp, 0.0_sp, 0.0_sp, 0.0_sp, 0.0_dp, &
                             px, py, pz, pw, pwpos, pwk, pwz1, pwz2, perm, buf)
      r_idx = build_cell_rec(dtype, coord, sm, minsizesq, brute, mid, hi, &
                             .false., 0.0_dp, 0.0_dp, 0.0_dp, 0.0_sp, 0.0_sp, 0.0_sp, 0.0_sp, 0.0_dp, &
                             px, py, pz, pw, pwpos, pwk, pwz1, pwz2, perm, buf)
      buf%cleft(idx) = l_idx
      buf%cright(idx) = r_idx
    else
      ! Multi-point leaf (ListLeafInfo): size = 0 (include/Cell.h:297-298)
      buf%csize(idx) = 0.0_sp
      buf%cleft(idx) = 0_i64
      buf%cright(idx) = 0_i64
    end if
  end function build_cell_rec

  subroutine fc_field_build_cells(f)
    type(fc_field_t), intent(inout) :: f
    type(top_vec_t) :: tv
    type(subtree_buf_t), allocatable :: bufs(:)
    integer(i64), allocatable :: offsets(:)
    real(dp) :: minsizesq, maxsizesq
    integer(i64) :: k, ntop, nnodes, j, off, root_idx, n_k, init_cap, m, u
    real(sp) :: k_wk, k_wz1, k_wz2

    if (f%cells_built) return
    f%cells_built = .true.
    if (f%nobj <= 0_i64) return

    minsizesq = f%minsize * f%minsize
    maxsizesq = f%maxsize * f%maxsize

    call setup_top_level_cells(f, maxsizesq, 1_i64, f%nobj, f%mintop, f%maxtop, tv)
    ntop = tv%count
    f%ntop = ntop

    allocate(bufs(ntop))
    allocate(offsets(ntop))
    allocate(f%top_nodes(ntop))

    ! Build lower cells in parallel across disjoint top-level slices
    !$omp parallel do schedule(dynamic) private(k, n_k, init_cap, root_idx, k_wk, k_wz1, k_wz2)
    do k = 1_i64, ntop
      n_k = tv%hi(k) - tv%lo(k) + 1_i64
      if (f%minsize == 0.0_dp .or. f%brute) then
        init_cap = 2_i64 * n_k - 1_i64
      else
        init_cap = min(2_i64 * n_k - 1_i64, max(64_i64, n_k / 2_i64))
      end if
      call subtree_init(bufs(k), f%dtype, f%coord, init_cap)
      k_wk = 0.0_sp; k_wz1 = 0.0_sp; k_wz2 = 0.0_sp
      if (f%dtype == FC_KDATA) then
        k_wk = tv%cwk(k)
      else if (f%dtype /= FC_NDATA) then
        k_wz1 = tv%cwz1(k)
        k_wz2 = tv%cwz2(k)
      end if
      root_idx = build_cell_rec(f%dtype, f%coord, f%sm, minsizesq, f%brute, tv%lo(k), tv%hi(k), &
                                .true., tv%cx(k), tv%cy(k), tv%cz(k), tv%cw(k), k_wk, &
                                k_wz1, k_wz2, tv%sizesq(k), &
                                f%px, f%py, f%pz, f%pw, f%pwpos, f%pwk, f%pwz1, f%pwz2, f%perm, &
                                bufs(k))
    end do
    !$omp end parallel do

    ! Free top_vec_t buffers before allocating final SoA node arrays
    if (allocated(tv%cx)) deallocate(tv%cx, tv%cy, tv%cz, tv%sizesq, tv%cw, tv%lo, tv%hi)
    if (allocated(tv%cwk)) deallocate(tv%cwk)
    if (allocated(tv%cwz1)) deallocate(tv%cwz1)
    if (allocated(tv%cwz2)) deallocate(tv%cwz2)

    nnodes = 0_i64
    do k = 1_i64, ntop
      offsets(k) = nnodes
      f%top_nodes(k) = nnodes + 1_i64
      nnodes = nnodes + bufs(k)%n
    end do
    f%nnodes = nnodes

    allocate(f%cx(nnodes), f%cy(nnodes), f%cw(nnodes), f%csize(nnodes))
    allocate(f%cn(nnodes), f%cleft(nnodes), f%cright(nnodes), f%cpstart(nnodes), f%cpend(nnodes))
    if (f%coord /= FC_FLAT) then
      allocate(f%cz(nnodes))
    else
      allocate(f%cz(1))
      f%cz(1) = 0.0_dp
    end if
    if (f%dtype == FC_KDATA) then
      allocate(f%cwk(nnodes), f%cwz1(1), f%cwz2(1))
    else if (f%dtype /= FC_NDATA) then
      allocate(f%cwk(1), f%cwz1(nnodes), f%cwz2(nnodes))
    else
      allocate(f%cwk(1), f%cwz1(1), f%cwz2(1))
    end if

    do k = 1_i64, ntop
      off = offsets(k)
      m = bufs(k)%n
      f%cx(off+1_i64 : off+m) = bufs(k)%cx(1:m)
      f%cy(off+1_i64 : off+m) = bufs(k)%cy(1:m)
      if (f%coord /= FC_FLAT) f%cz(off+1_i64 : off+m) = bufs(k)%cz(1:m)
      f%cw(off+1_i64 : off+m) = bufs(k)%cw(1:m)
      f%csize(off+1_i64 : off+m) = bufs(k)%csize(1:m)
      if (f%dtype == FC_KDATA) f%cwk(off+1_i64 : off+m) = bufs(k)%cwk(1:m)
      if (f%dtype /= FC_NDATA .and. f%dtype /= FC_KDATA) then
        f%cwz1(off+1_i64 : off+m) = bufs(k)%cwz1(1:m)
        f%cwz2(off+1_i64 : off+m) = bufs(k)%cwz2(1:m)
      end if
      f%cn(off+1_i64 : off+m) = bufs(k)%cn(1:m)
      f%cpstart(off+1_i64 : off+m) = bufs(k)%cpstart(1:m)
      f%cpend(off+1_i64 : off+m) = bufs(k)%cpend(1:m)
      do j = 1_i64, m
        if (bufs(k)%cleft(j) > 0_i64) then
          f%cleft(off + j) = off + bufs(k)%cleft(j)
          f%cright(off + j) = off + bufs(k)%cright(j)
        else
          f%cleft(off + j) = 0_i64
          f%cright(off + j) = 0_i64
        end if
      end do
      deallocate(bufs(k)%cx, bufs(k)%cy, bufs(k)%cz, bufs(k)%cw, bufs(k)%csize)
      deallocate(bufs(k)%cwk, bufs(k)%cwz1, bufs(k)%cwz2)
      deallocate(bufs(k)%cn, bufs(k)%cleft, bufs(k)%cright, bufs(k)%cpstart, bufs(k)%cpend)
    end do
    deallocate(bufs, offsets)

    ! wpos is no longer needed once the tree is built
    if (allocated(f%pwpos)) deallocate(f%pwpos)

    ! Populate 64-byte cache-line-aligned AoS nodes for Phase-2 traversal
    allocate(f%nodes(nnodes))
    do u = 1_i64, nnodes
      f%nodes(u)%x = f%cx(u)
      f%nodes(u)%y = f%cy(u)
      if (f%coord /= FC_FLAT) then
        f%nodes(u)%z = f%cz(u)
      else
        f%nodes(u)%z = 0.0_dp
      end if
      f%nodes(u)%w = f%cw(u)
      f%nodes(u)%size = f%csize(u)
      if (f%dtype == FC_KDATA) then
        f%nodes(u)%v1 = f%cwk(u)
        f%nodes(u)%v2 = 0.0_sp
      else if (f%dtype /= FC_NDATA) then
        f%nodes(u)%v1 = f%cwz1(u)
        f%nodes(u)%v2 = f%cwz2(u)
      else
        f%nodes(u)%v1 = 0.0_sp
        f%nodes(u)%v2 = 0.0_sp
      end if
      f%nodes(u)%n = f%cn(u)
      f%nodes(u)%left = f%cleft(u)
      f%nodes(u)%right = f%cright(u)
    end do
  end subroutine fc_field_build_cells

  ! Lazy bottom-up computation of calculateSumWSq/WKSq/WZSq/AbsWZSq (Cell.cpp:138-168).
  ! Exact IEEE-754 left + right binary tree addition order; O(1) lookup during multipole.
  subroutine fc_field_build_sumsq(f)
    type(fc_field_t), intent(inout) :: f
    integer(i64) :: nn, u, lu, ru
    real(dp) :: w_dp, wk_dp, zr, zi

    call fc_field_build_cells(f)
    if (f%sumsq_built) return
    f%sumsq_built = .true.
    nn = f%nnodes
    if (nn <= 0_i64) return

    allocate(f%csumwsq(nn))
    if (f%dtype == FC_KDATA) then
      allocate(f%csumwksq(nn), f%csumwzsq_r(1), f%csumwzsq_i(1), f%csumabswzsq(1))
      f%csumwzsq_r(1) = 0.0_dp; f%csumwzsq_i(1) = 0.0_dp; f%csumabswzsq(1) = 0.0_dp
    else if (f%dtype /= FC_NDATA) then
      allocate(f%csumwksq(1), f%csumwzsq_r(nn), f%csumwzsq_i(nn), f%csumabswzsq(nn))
      f%csumwksq(1) = 0.0_dp
    else
      allocate(f%csumwksq(1), f%csumwzsq_r(1), f%csumwzsq_i(1), f%csumabswzsq(1))
      f%csumwksq(1) = 0.0_dp; f%csumwzsq_r(1) = 0.0_dp
      f%csumwzsq_i(1) = 0.0_dp; f%csumabswzsq(1) = 0.0_dp
    end if

    ! build_cell_rec assigns parent idx < cleft(idx), cright(idx), so reverse sweep is topological.
    do u = nn, 1_i64, -1_i64
      if (f%csize(u) == 0.0_sp .or. f%cn(u) == 1_i64) then
        w_dp = real(f%cw(u), dp)
        f%csumwsq(u) = w_dp * w_dp
        if (f%dtype == FC_KDATA) then
          wk_dp = real(f%cwk(u), dp)
          f%csumwksq(u) = wk_dp * wk_dp
        else if (f%dtype /= FC_NDATA) then
          zr = real(f%cwz1(u), dp)
          zi = real(f%cwz2(u), dp)
          f%csumwzsq_r(u) = zr * zr - zi * zi
          f%csumwzsq_i(u) = 2.0_dp * zr * zi
          f%csumabswzsq(u) = zr * zr + zi * zi
        end if
      else
        lu = f%cleft(u)
        ru = f%cright(u)
        f%csumwsq(u) = f%csumwsq(lu) + f%csumwsq(ru)
        if (f%dtype == FC_KDATA) then
          f%csumwksq(u) = f%csumwksq(lu) + f%csumwksq(ru)
        else if (f%dtype /= FC_NDATA) then
          f%csumwzsq_r(u) = f%csumwzsq_r(lu) + f%csumwzsq_r(ru)
          f%csumwzsq_i(u) = f%csumwzsq_i(lu) + f%csumwzsq_i(ru)
          f%csumabswzsq(u) = f%csumabswzsq(lu) + f%csumabswzsq(ru)
        end if
      end if
    end do
  end subroutine fc_field_build_sumsq

end module fc_field
