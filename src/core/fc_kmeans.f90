! KMeans patch initialization, clustering, assignment, QuickAssign, and SelectPatch.
! Ported from reference/TreeCorr-5.1.4/src/KMeans.cpp
! Copyright (c) 2003-2024 by Mike Jarvis (TreeCorr LICENSE)
module fc_kmeans
  !$ use omp_lib
  use fc_kinds, only: dp, i32, i64, FC_FLAT, FC_THREED, FC_SPHERE
  use fc_math, only: fc_sqrt
  use fc_libm, only: fc_urand
  use fc_position, only: fc_normalize_sphere
  use fc_tree, only: fc_field_t
  use fc_field, only: fc_field_build_cells
  use fc_sample, only: fc_select_random_from
  implicit none

contains

  pure function node_distsq_to(f, node, x, y, z) result(dsq)
    type(fc_field_t), intent(in) :: f
    integer(i64), intent(in) :: node
    real(dp), intent(in) :: x, y, z
    real(dp) :: dsq, dx, dy, dz
    dx = f%cx(node) - x
    dy = f%cy(node) - y
    if (f%coord == FC_FLAT) then
      dsq = dx*dx + dy*dy
    else
      dz = f%cz(node) - z
      dsq = dx*dx + dy*dy + dz*dz
    end if
  end function node_distsq_to

  pure function pos_distsq(coord, x1, y1, z1, x2, y2, z2) result(dsq)
    integer(i32), intent(in) :: coord
    real(dp), intent(in) :: x1, y1, z1, x2, y2, z2
    real(dp) :: dsq, dx, dy, dz
    dx = x1 - x2
    dy = y1 - y2
    if (coord == FC_FLAT) then
      dsq = dx*dx + dy*dy
    else
      dz = z1 - z2
      dsq = dx*dx + dy*dy + dz*dz
    end if
  end function pos_distsq

  subroutine read_centers(coord, npatch, pycen, cx, cy, cz)
    integer(i32), intent(in) :: coord, npatch
    real(dp), intent(in) :: pycen(*)
    real(dp), intent(out) :: cx(npatch), cy(npatch), cz(npatch)
    integer(i32) :: i

    if (coord == FC_FLAT) then
      do i = 1_i32, npatch
        cx(i) = pycen(2*i - 1)
        cy(i) = pycen(2*i)
        cz(i) = 0.0_dp
      end do
    else
      do i = 1_i32, npatch
        cx(i) = pycen(3*i - 2)
        cy(i) = pycen(3*i - 1)
        cz(i) = pycen(3*i)
        if (coord == FC_SPHERE) call fc_normalize_sphere(cx(i), cy(i), cz(i))
      end do
    end if
  end subroutine read_centers

  subroutine write_centers(coord, npatch, cx, cy, cz, pycen)
    integer(i32), intent(in) :: coord, npatch
    real(dp), intent(in) :: cx(npatch), cy(npatch), cz(npatch)
    real(dp), intent(out) :: pycen(*)
    integer(i32) :: i

    if (coord == FC_FLAT) then
      do i = 1_i32, npatch
        pycen(2*i - 1) = cx(i)
        pycen(2*i) = cy(i)
      end do
    else
      do i = 1_i32, npatch
        pycen(3*i - 2) = cx(i)
        pycen(3*i - 1) = cy(i)
        pycen(3*i) = cz(i)
      end do
    end if
  end subroutine write_centers

  recursive function get_leaf_number(f, node, m_in) result(leaf_node)
    type(fc_field_t), intent(in) :: f
    integer(i64), intent(in) :: node, m_in
    integer(i64) :: leaf_node, nl
    if (f%cleft(node) > 0_i64) then
      nl = f%cn(f%cleft(node))
      if (m_in < nl) then
        leaf_node = get_leaf_number(f, f%cleft(node), m_in)
      else
        leaf_node = get_leaf_number(f, f%cright(node), m_in - nl)
      end if
    else
      leaf_node = node
    end if
  end function get_leaf_number

  recursive subroutine init_centers_tree_rec(f, node, first, ncenters, cx, cy, cz)
    type(fc_field_t), intent(in) :: f
    integer(i64), intent(in) :: node
    integer(i32), intent(in) :: first, ncenters
    real(dp), intent(inout) :: cx(*), cy(*), cz(*)
    integer(i32) :: m1, m2, tmp, i
    real(dp) :: urd, scale, sx, sy, sz

    if (ncenters == 1_i32) then
      cx(first) = f%cx(node)
      cy(first) = f%cy(node)
      if (f%coord /= FC_FLAT) cz(first) = f%cz(node)
    else if (f%cleft(node) > 0_i64) then
      m1 = ncenters / 2_i32
      m2 = ncenters - m1
      urd = fc_urand(0_i64)
      if (urd < 0.5_dp) then
        tmp = m1; m1 = m2; m2 = tmp
      end if
      call init_centers_tree_rec(f, f%cleft(node), first, m1, cx, cy, cz)
      call init_centers_tree_rec(f, f%cright(node), first + m1, m2, cx, cy, cz)
    else
      do i = 0_i32, ncenters - 1_i32
        scale = 1.0_dp + fc_urand(0_i64) * 1.0e-8_dp
        sx = f%cx(node) * scale
        sy = f%cy(node) * scale
        if (f%coord /= FC_FLAT) then
          sz = f%cz(node) * scale
        else
          sz = 0.0_dp
        end if
        if (f%coord == FC_SPHERE) call fc_normalize_sphere(sx, sy, sz)
        cx(first + i) = sx
        cy(first + i) = sy
        if (f%coord /= FC_FLAT) cz(first + i) = sz
      end do
    end if
  end subroutine init_centers_tree_rec

  subroutine fc_kmeans_init_tree(f, pycen, npatch, seed)
    type(fc_field_t), intent(inout) :: f
    real(dp), intent(out) :: pycen(*)
    integer(i32), intent(in) :: npatch
    integer(i64), intent(in) :: seed

    real(dp), allocatable :: cx(:), cy(:), cz(:)
    integer(i64), allocatable :: selection(:), nvalues(:)
    integer(i64) :: ncen, ncells, i, n1, n2, k1, k2, k, j, tmp
    integer(i32) :: first
    real(dp) :: dummy_r

    call fc_field_build_cells(f)
    ncen = int(npatch, i64)
    ncells = f%ntop
    allocate(cx(npatch), cy(npatch), cz(npatch))
    cx = 0.0_dp; cy = 0.0_dp; cz = 0.0_dp

    dummy_r = fc_urand(seed)
    if (ncells > ncen) then
      allocate(selection(ncen))
      call fc_select_random_from(ncells, ncen, selection)
      do i = 1_i64, ncen
        j = f%top_nodes(selection(i) + 1_i64)
        cx(i) = f%cx(j); cy(i) = f%cy(j)
        if (f%coord /= FC_FLAT) cz(i) = f%cz(j)
      end do
      deallocate(selection)
    else
      n1 = ncen / ncells
      k2 = mod(ncen, ncells)
      n2 = n1 + 1_i64
      k1 = ncells - k2
      allocate(nvalues(ncells))
      do k = 1_i64, k1
        nvalues(k) = n1
      end do
      do k = k1 + 1_i64, ncells
        nvalues(k) = n2
      end do
      do k = ncells, 2_i64, -1_i64
        j = int(fc_urand(0_i64) * real(k, dp), i64) + 1_i64
        if (j > k) j = k
        if (j /= k) then
          tmp = nvalues(j); nvalues(j) = nvalues(k); nvalues(k) = tmp
        end if
      end do
      first = 1_i32
      do k = 1_i64, ncells
        call init_centers_tree_rec(f, f%top_nodes(k), first, int(nvalues(k), i32), cx, cy, cz)
        first = first + int(nvalues(k), i32)
      end do
      deallocate(nvalues)
    end if

    call write_centers(f%coord, npatch, cx, cy, cz, pycen)
    deallocate(cx, cy, cz)
  end subroutine fc_kmeans_init_tree

  subroutine fc_kmeans_init_rand(f, pycen, npatch, seed)
    type(fc_field_t), intent(inout) :: f
    real(dp), intent(out) :: pycen(*)
    integer(i32), intent(in) :: npatch
    integer(i64), intent(in) :: seed

    real(dp), allocatable :: cx(:), cy(:), cz(:)
    integer(i64), allocatable :: indices(:)
    integer(i64) :: ncen, ncells, ntot, i, k, m, leaf, i1
    real(dp) :: dummy_r, scale

    call fc_field_build_cells(f)
    ncen = int(npatch, i64)
    ncells = f%ntop
    ntot = 0_i64
    do k = 1_i64, ncells
      ntot = ntot + f%cn(f%top_nodes(k))
    end do

    allocate(cx(npatch), cy(npatch), cz(npatch), indices(ncen))
    cx = 0.0_dp; cy = 0.0_dp; cz = 0.0_dp

    dummy_r = fc_urand(seed)
    call fc_select_random_from(ntot, ncen, indices)

    do i = 1_i64, ncen
      m = indices(i)
      do k = 1_i64, ncells
        if (m < f%cn(f%top_nodes(k))) then
          leaf = get_leaf_number(f, f%top_nodes(k), m)
          cx(i) = f%cx(leaf); cy(i) = f%cy(leaf)
          if (f%coord /= FC_FLAT) cz(i) = f%cz(leaf)
          exit
        else
          m = m - f%cn(f%top_nodes(k))
        end if
      end do
      do i1 = 1_i64, i - 1_i64
        if (cx(i1) == cx(i) .and. cy(i1) == cy(i) .and. &
            (f%coord == FC_FLAT .or. cz(i1) == cz(i))) then
          scale = 1.0_dp + fc_urand(0_i64) * 1.0e-8_dp
          cx(i) = cx(i) * scale
          cy(i) = cy(i) * scale
          if (f%coord /= FC_FLAT) cz(i) = cz(i) * scale
        end if
      end do
    end do

    call write_centers(f%coord, npatch, cx, cy, cz, pycen)
    deallocate(cx, cy, cz, indices)
  end subroutine fc_kmeans_init_rand

  recursive function kmpp_pick_cell(f, node, cx, cy, cz, ncen, outx, outy, outz) result(ok)
    type(fc_field_t), intent(in) :: f
    integer(i64), intent(in) :: node
    real(dp), intent(in) :: cx(*), cy(*), cz(*)
    integer(i32), intent(in) :: ncen
    real(dp), intent(out) :: outx, outy, outz
    logical :: ok
    integer(i32) :: j
    integer(i64) :: lnode, rnode
    real(dp) :: dsq1, dsq2, dsq1j, dsq2j, u, czn

    if (f%csize(node) == 0.0) then
      if (f%coord /= FC_FLAT) then
        czn = f%cz(node)
      else
        czn = 0.0_dp
      end if
      do j = 1_i32, ncen
        if (f%cx(node) == cx(j) .and. f%cy(node) == cy(j) .and. &
            (f%coord == FC_FLAT .or. czn == cz(j))) then
          ok = .false.
          return
        end if
      end do
      outx = f%cx(node); outy = f%cy(node); outz = czn
      ok = .true.
      return
    end if

    lnode = f%cleft(node)
    rnode = f%cright(node)
    dsq1 = node_distsq_to(f, lnode, cx(1), cy(1), cz(1))
    dsq2 = node_distsq_to(f, rnode, cx(1), cy(1), cz(1))
    do j = 2_i32, ncen
      dsq1j = node_distsq_to(f, lnode, cx(j), cy(j), cz(j))
      dsq2j = node_distsq_to(f, rnode, cx(j), cy(j), cz(j))
      if (dsq1j < dsq1) dsq1 = dsq1j
      if (dsq2j < dsq2) dsq2 = dsq2j
    end do

    if (dsq1 + dsq2 == 0.0_dp) then
      ok = .false.
      return
    end if

    u = fc_urand(0_i64) * (dsq1 + dsq2)
    if (u < dsq1) then
      ok = kmpp_pick_cell(f, lnode, cx, cy, cz, ncen, outx, outy, outz)
      if (.not. ok) then
        ok = kmpp_pick_cell(f, rnode, cx, cy, cz, ncen, outx, outy, outz)
      end if
    else
      ok = kmpp_pick_cell(f, rnode, cx, cy, cz, ncen, outx, outy, outz)
      if (.not. ok) then
        ok = kmpp_pick_cell(f, lnode, cx, cy, cz, ncen, outx, outy, outz)
      end if
    end if
  end function kmpp_pick_cell

  subroutine fc_kmeans_init_kmpp(f, pycen, npatch, seed)
    type(fc_field_t), intent(inout) :: f
    real(dp), intent(out) :: pycen(*)
    integer(i32), intent(in) :: npatch
    integer(i64), intent(in) :: seed

    real(dp), allocatable :: cx(:), cy(:), cz(:), p(:)
    integer(i64), allocatable :: centers_per_cell(:)
    integer(i64) :: ncells, ntot, m, k, leaf
    integer(i32) :: i, i1
    real(dp) :: dummy_r, dsq1, dsq2, coef, sump, u, sz, ox, oy, oz
    logical :: ok

    call fc_field_build_cells(f)
    ncells = f%ntop
    ntot = 0_i64
    do k = 1_i64, ncells
      ntot = ntot + f%cn(f%top_nodes(k))
    end do

    allocate(cx(npatch), cy(npatch), cz(npatch), p(ncells), centers_per_cell(ncells))
    cx = 0.0_dp; cy = 0.0_dp; cz = 0.0_dp
    centers_per_cell = 0_i64

    dummy_r = fc_urand(seed)
    m = int(fc_urand(0_i64) * real(ntot, dp), i64)
    if (m >= ntot) m = ntot - 1_i64
    do k = 1_i64, ncells
      if (m < f%cn(f%top_nodes(k))) then
        leaf = get_leaf_number(f, f%top_nodes(k), m)
        cx(1) = f%cx(leaf); cy(1) = f%cy(leaf)
        if (f%coord /= FC_FLAT) cz(1) = f%cz(leaf)
        centers_per_cell(k) = centers_per_cell(k) + 1_i64
        exit
      else
        m = m - f%cn(f%top_nodes(k))
      end if
    end do

    if (f%coord == FC_THREED) then
      coef = 0.6_dp
    else
      coef = 0.5_dp
    end if

    do i = 2_i32, npatch
      sump = 0.0_dp
      do k = 1_i64, ncells
        dsq1 = node_distsq_to(f, f%top_nodes(k), cx(1), cy(1), cz(1))
        do i1 = 2_i32, i - 1_i32
          dsq2 = node_distsq_to(f, f%top_nodes(k), cx(i1), cy(i1), cz(i1))
          if (dsq2 < dsq1) dsq1 = dsq2
        end do
        sz = real(f%csize(f%top_nodes(k)), dp)
        p(k) = real(f%cn(f%top_nodes(k)) - centers_per_cell(k), dp) * (dsq1 + coef * sz * sz)
        sump = sump + p(k)
      end do

      u = fc_urand(0_i64)
      do k = 1_i64, ncells
        p(k) = p(k) / sump
        if (u < p(k) .or. k == ncells) then
          ok = kmpp_pick_cell(f, f%top_nodes(k), cx, cy, cz, i - 1_i32, ox, oy, oz)
          cx(i) = ox; cy(i) = oy; cz(i) = oz
          centers_per_cell(k) = centers_per_cell(k) + 1_i64
          exit
        else
          u = u - p(k)
        end if
      end do
    end do

    call write_centers(f%coord, npatch, cx, cy, cz, pycen)
    deallocate(cx, cy, cz, p, centers_per_cell)
  end subroutine fc_kmeans_init_kmpp

  recursive subroutine find_cells_update(f, node, npatch, cx, cy, cz, patches, ncand_in, &
                                         saved_dsq, has_inertia, inertia, mode, &
                                         new_cx, new_cy, new_cz, w_patch, &
                                         inertia_out, sumw_out, out_patches)
    ! mode: 1 = CalculateInertia, 2 = UpdateCenters, 3 = AssignPatches
    type(fc_field_t), intent(in) :: f
    integer(i64), intent(in) :: node
    integer(i32), intent(in) :: npatch, mode
    real(dp), intent(in) :: cx(npatch), cy(npatch), cz(npatch), inertia(*)
    integer(i32), intent(inout) :: patches(npatch)
    integer(i32), intent(in) :: ncand_in
    real(dp), intent(inout) :: saved_dsq(npatch)
    logical, intent(in) :: has_inertia
    real(dp), intent(inout) :: new_cx(*), new_cy(*), new_cz(*), w_patch(*), inertia_out(*), sumw_out
    integer(i64), intent(inout) :: out_patches(*)

    integer(i32) :: ncand, j, closest_i, idx, tmp_i
    real(dp) :: s, min_dsq, dsq, min_d, thresh_dsq, d, tmp_d, w, ssq, czn
    integer(i64) :: p

    ncand = ncand_in
    s = real(f%csize(node), dp)
    if (f%coord /= FC_FLAT) then
      czn = f%cz(node)
    else
      czn = 0.0_dp
    end if

    closest_i = patches(1)
    min_dsq = node_distsq_to(f, node, cx(closest_i), cy(closest_i), cz(closest_i))
    saved_dsq(1) = min_dsq
    if (has_inertia) min_dsq = min_dsq + inertia(closest_i)

    do j = 2_i32, ncand
      idx = patches(j)
      dsq = node_distsq_to(f, node, cx(idx), cy(idx), cz(idx))
      saved_dsq(j) = dsq
      if (has_inertia) dsq = dsq + inertia(idx)
      if (dsq < min_dsq) then
        tmp_d = saved_dsq(1); saved_dsq(1) = saved_dsq(j); saved_dsq(j) = tmp_d
        tmp_i = patches(1); patches(1) = patches(j); patches(j) = tmp_i
        closest_i = idx
        min_dsq = dsq
      end if
    end do

    min_d = fc_sqrt(saved_dsq(1))
    if (.not. has_inertia) then
      thresh_dsq = (min_d + 2.0_dp * s) ** 2
    else
      thresh_dsq = (min_d + s) ** 2 + inertia(closest_i)
    end if

    do j = ncand, 2_i32, -1_i32
      dsq = saved_dsq(j)
      if (has_inertia) then
        d = fc_sqrt(dsq)
        if (s > d) then
          dsq = 0.0_dp
        else
          dsq = (d - s) ** 2 + inertia(patches(j))
        end if
      end if
      if (dsq > thresh_dsq) then
        if (j /= ncand) then
          tmp_i = patches(j); patches(j) = patches(ncand); patches(ncand) = tmp_i
        end if
        ncand = ncand - 1_i32
      end if
    end do

    if (ncand == 1_i32 .or. s == 0.0_dp) then
      if (mode == 1_i32) then
        ssq = s * s
        w = real(f%cw(node), dp)
        inertia_out(closest_i) = inertia_out(closest_i) + &
          node_distsq_to(f, node, cx(closest_i), cy(closest_i), cz(closest_i)) * w
        if (ssq > 0.0_dp) inertia_out(closest_i) = inertia_out(closest_i) + 0.75_dp * ssq * w
        sumw_out = sumw_out + w
      else if (mode == 2_i32) then
        w = real(f%cw(node), dp)
        new_cx(closest_i) = new_cx(closest_i) + f%cx(node) * w
        new_cy(closest_i) = new_cy(closest_i) + f%cy(node) * w
        if (f%coord /= FC_FLAT) new_cz(closest_i) = new_cz(closest_i) + czn * w
        w_patch(closest_i) = w_patch(closest_i) + w
      else
        do p = f%cpstart(node), f%cpend(node)
          out_patches(f%perm(p) + 1_i64) = int(closest_i - 1_i32, i64)
        end do
      end if
    else
      call find_cells_update(f, f%cleft(node), npatch, cx, cy, cz, patches, ncand, saved_dsq, &
                             has_inertia, inertia, mode, new_cx, new_cy, new_cz, w_patch, &
                             inertia_out, sumw_out, out_patches)
      call find_cells_update(f, f%cright(node), npatch, cx, cy, cz, patches, ncand, saved_dsq, &
                             has_inertia, inertia, mode, new_cx, new_cy, new_cz, w_patch, &
                             inertia_out, sumw_out, out_patches)
    end if
  end subroutine find_cells_update

  subroutine fc_kmeans_run(f, pycen, npatch, max_iter, tol, alt)
    type(fc_field_t), intent(inout) :: f
    real(dp), intent(inout) :: pycen(*)
    integer(i32), intent(in) :: npatch, max_iter
    real(dp), intent(in) :: tol
    logical, intent(in) :: alt

    real(dp), allocatable :: cx(:), cy(:), cz(:), new_cx(:), new_cy(:), new_cz(:)
    real(dp), allocatable :: w_patch(:), inertia(:)
    real(dp), allocatable :: loc_ncx(:,:), loc_ncy(:,:), loc_ncz(:,:), loc_wp(:,:), loc_in(:,:)
    real(dp), allocatable :: loc_sumw(:), saved_dsq(:)
    integer(i32), allocatable :: patches(:)
    real(dp) :: dummy_out(1), dummy_in(1), tolsq, sumw, meanw, shiftsq, dummy_sw
    integer(i64) :: dummy_p(1), k
    integer(i32) :: iter, i
    integer :: max_t, tid

    call fc_field_build_cells(f)
    allocate(cx(npatch), cy(npatch), cz(npatch), new_cx(npatch), new_cy(npatch), new_cz(npatch))
    allocate(w_patch(npatch), inertia(npatch))
    call read_centers(f%coord, npatch, pycen, cx, cy, cz)

    tolsq = (tol * f%field_size) ** 2 * real(npatch, dp)
    max_t = 1
    !$ max_t = omp_get_max_threads()
    allocate(loc_ncx(npatch, max_t), loc_ncy(npatch, max_t), loc_ncz(npatch, max_t))
    allocate(loc_wp(npatch, max_t), loc_in(npatch, max_t), loc_sumw(max_t))

    do iter = 1_i32, max_iter
      if (alt) then
        loc_in = 0.0_dp
        loc_sumw = 0.0_dp
        !$omp parallel private(tid, k, patches, saved_dsq, i)
        tid = 1
        !$ tid = omp_get_thread_num() + 1
        allocate(patches(npatch), saved_dsq(npatch))
        do i = 1_i32, npatch
          patches(i) = i
        end do
        !$omp do schedule(static)
        do k = 1_i64, f%ntop
          call find_cells_update(f, f%top_nodes(k), npatch, cx, cy, cz, patches, npatch, saved_dsq, &
                                 .false., dummy_in, 1_i32, dummy_out, dummy_out, dummy_out, &
                                 dummy_out, loc_in(:, tid), loc_sumw(tid), dummy_p)
        end do
        !$omp end do
        deallocate(patches, saved_dsq)
        !$omp end parallel

        inertia = 0.0_dp
        sumw = 0.0_dp
        do tid = 1, max_t
          inertia = inertia + loc_in(:, tid)
          sumw = sumw + loc_sumw(tid)
        end do
        meanw = sumw / real(npatch, dp) / 3.0_dp
        inertia = inertia / meanw
      end if

      loc_ncx = 0.0_dp; loc_ncy = 0.0_dp; loc_ncz = 0.0_dp; loc_wp = 0.0_dp
      !$omp parallel private(tid, k, patches, saved_dsq, i, dummy_sw)
      tid = 1
      !$ tid = omp_get_thread_num() + 1
      dummy_sw = 0.0_dp
      allocate(patches(npatch), saved_dsq(npatch))
      do i = 1_i32, npatch
        patches(i) = i
      end do
      !$omp do schedule(static)
      do k = 1_i64, f%ntop
        call find_cells_update(f, f%top_nodes(k), npatch, cx, cy, cz, patches, npatch, saved_dsq, &
                               alt, inertia, 2_i32, loc_ncx(:, tid), loc_ncy(:, tid), &
                               loc_ncz(:, tid), loc_wp(:, tid), dummy_out, dummy_sw, dummy_p)
      end do
      !$omp end do
      deallocate(patches, saved_dsq)
      !$omp end parallel

      new_cx = 0.0_dp; new_cy = 0.0_dp; new_cz = 0.0_dp; w_patch = 0.0_dp
      do tid = 1, max_t
        new_cx = new_cx + loc_ncx(:, tid)
        new_cy = new_cy + loc_ncy(:, tid)
        new_cz = new_cz + loc_ncz(:, tid)
        w_patch = w_patch + loc_wp(:, tid)
      end do

      shiftsq = 0.0_dp
      do i = 1_i32, npatch
        if (w_patch(i) > 0.0_dp) then
          new_cx(i) = new_cx(i) / w_patch(i)
          new_cy(i) = new_cy(i) / w_patch(i)
          if (f%coord /= FC_FLAT) new_cz(i) = new_cz(i) / w_patch(i)
          if (f%coord == FC_SPHERE) call fc_normalize_sphere(new_cx(i), new_cy(i), new_cz(i))
        end if
        shiftsq = shiftsq + pos_distsq(f%coord, cx(i), cy(i), cz(i), new_cx(i), new_cy(i), new_cz(i))
      end do
      cx = new_cx; cy = new_cy; cz = new_cz
      if (shiftsq < tolsq) exit
    end do

    call write_centers(f%coord, npatch, cx, cy, cz, pycen)
    deallocate(cx, cy, cz, new_cx, new_cy, new_cz, w_patch, inertia)
    deallocate(loc_ncx, loc_ncy, loc_ncz, loc_wp, loc_in, loc_sumw)
  end subroutine fc_kmeans_run

  subroutine fc_kmeans_assign(f, pycen, npatch, patches_out, n)
    type(fc_field_t), intent(inout) :: f
    real(dp), intent(in) :: pycen(*)
    integer(i32), intent(in) :: npatch
    integer(i64), intent(in) :: n
    integer(i64), intent(out) :: patches_out(n)

    real(dp), allocatable :: cx(:), cy(:), cz(:), saved_dsq(:)
    integer(i32), allocatable :: patches(:)
    real(dp) :: dummy_arr(1), dummy_s
    integer(i64) :: k
    integer(i32) :: i

    call fc_field_build_cells(f)
    allocate(cx(npatch), cy(npatch), cz(npatch))
    call read_centers(f%coord, npatch, pycen, cx, cy, cz)

    !$omp parallel private(k, patches, saved_dsq, i, dummy_s)
    allocate(patches(npatch), saved_dsq(npatch))
    do i = 1_i32, npatch
      patches(i) = i
    end do
    dummy_s = 0.0_dp
    !$omp do schedule(static)
    do k = 1_i64, f%ntop
      call find_cells_update(f, f%top_nodes(k), npatch, cx, cy, cz, patches, npatch, saved_dsq, &
                             .false., dummy_arr, 3_i32, dummy_arr, dummy_arr, dummy_arr, &
                             dummy_arr, dummy_arr, dummy_s, patches_out)
    end do
    !$omp end do
    deallocate(patches, saved_dsq)
    !$omp end parallel

    deallocate(cx, cy, cz)
  end subroutine fc_kmeans_assign

  subroutine fc_quick_assign(cen, npatch, has_z, n, x, y, z, patches)
    real(dp), intent(in) :: cen(*)
    integer(i32), intent(in) :: npatch
    logical, intent(in) :: has_z
    integer(i64), intent(in) :: n
    real(dp), intent(in) :: x(n), y(n), z(*)
    integer(i64), intent(out) :: patches(n)
    integer(i64) :: i
    integer(i32) :: k, kmin
    real(dp) :: min_rsq, rsq, dx, dy, dz

    if (has_z) then
      !$omp parallel do schedule(static) private(i, k, kmin, min_rsq, rsq, dx, dy, dz)
      do i = 1_i64, n
        kmin = 0_i32
        dx = x(i) - cen(1); dy = y(i) - cen(2); dz = z(i) - cen(3)
        min_rsq = dx*dx + dy*dy + dz*dz
        do k = 1_i32, npatch - 1_i32
          dx = x(i) - cen(3*k + 1)
          dy = y(i) - cen(3*k + 2)
          dz = z(i) - cen(3*k + 3)
          rsq = dx*dx + dy*dy + dz*dz
          if (rsq < min_rsq) then
            kmin = k
            min_rsq = rsq
          end if
        end do
        patches(i) = int(kmin, i64)
      end do
      !$omp end parallel do
    else
      !$omp parallel do schedule(static) private(i, k, kmin, min_rsq, rsq, dx, dy)
      do i = 1_i64, n
        kmin = 0_i32
        dx = x(i) - cen(1); dy = y(i) - cen(2)
        min_rsq = dx*dx + dy*dy
        do k = 1_i32, npatch - 1_i32
          dx = x(i) - cen(2*k + 1)
          dy = y(i) - cen(2*k + 2)
          rsq = dx*dx + dy*dy
          if (rsq < min_rsq) then
            kmin = k
            min_rsq = rsq
          end if
        end do
        patches(i) = int(kmin, i64)
      end do
      !$omp end parallel do
    end if
  end subroutine fc_quick_assign

  subroutine fc_select_patch(patch, cen, npatch, has_z, n, x, y, z, use_out)
    integer(i32), intent(in) :: patch, npatch
    real(dp), intent(in) :: cen(*)
    logical, intent(in) :: has_z
    integer(i64), intent(in) :: n
    real(dp), intent(in) :: x(n), y(n), z(*)
    integer(i64), intent(out) :: use_out(n)
    integer(i64) :: i
    integer(i32) :: q
    real(dp) :: px, py, pz, qx, qy, qz, p_dsq, q_dsq, dx, dy, dz

    if (has_z) then
      px = cen(3*patch + 1); py = cen(3*patch + 2); pz = cen(3*patch + 3)
      !$omp parallel do schedule(static) private(i, q, qx, qy, qz, p_dsq, q_dsq, dx, dy, dz) firstprivate(px, py, pz)
      do i = 1_i64, n
        dx = x(i) - px; dy = y(i) - py; dz = z(i) - pz
        p_dsq = dx*dx + dy*dy + dz*dz
        use_out(i) = 1_i64
        do q = 0_i32, npatch - 1_i32
          if (q == patch) cycle
          qx = cen(3*q + 1); qy = cen(3*q + 2); qz = cen(3*q + 3)
          dx = x(i) - qx; dy = y(i) - qy; dz = z(i) - qz
          q_dsq = dx*dx + dy*dy + dz*dz
          if (q_dsq < p_dsq) then
            use_out(i) = 0_i64
            exit
          end if
        end do
      end do
      !$omp end parallel do
    else
      px = cen(2*patch + 1); py = cen(2*patch + 2)
      !$omp parallel do schedule(static) private(i, q, qx, qy, p_dsq, q_dsq, dx, dy) firstprivate(px, py)
      do i = 1_i64, n
        dx = x(i) - px; dy = y(i) - py
        p_dsq = dx*dx + dy*dy
        use_out(i) = 1_i64
        do q = 0_i32, npatch - 1_i32
          if (q == patch) cycle
          qx = cen(2*q + 1); qy = cen(2*q + 2)
          dx = x(i) - qx; dy = y(i) - qy
          q_dsq = dx*dx + dy*dy
          if (q_dsq < p_dsq) then
            use_out(i) = 0_i64
            exit
          end if
        end do
      end do
      !$omp end parallel do
    end if
  end subroutine fc_select_patch

end module fc_kmeans
