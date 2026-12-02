! countNear and getNear queries on a field's tree.
! Ported from reference/TreeCorr-5.1.4/src/Field.cpp:287-408
! Copyright (c) 2003-2024 by Mike Jarvis (TreeCorr LICENSE)
module fc_near
  use fc_kinds, only: dp, i32, i64, FC_FLAT, FC_SPHERE
  use fc_position, only: fc_normalize_sphere
  use fc_tree, only: fc_field_t
  use fc_field, only: fc_field_build_cells
  implicit none

contains

  pure function dist_sq_pos(coord, x1, y1, z1, x2, y2, z2) result(dsq)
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
  end function dist_sq_pos

  recursive function count_near_cell(f, node, px, py, pz, sep, sepsq) result(cnt)
    type(fc_field_t), intent(in) :: f
    integer(i64), intent(in) :: node
    real(dp), intent(in) :: px, py, pz, sep, sepsq
    integer(i64) :: cnt
    real(dp) :: s, dsq, cz_n, d1, d2

    s = real(f%csize(node), dp)
    if (f%coord /= FC_FLAT) then
      cz_n = f%cz(node)
    else
      cz_n = 0.0_dp
    end if
    dsq = dist_sq_pos(f%coord, f%cx(node), f%cy(node), cz_n, px, py, pz)

    if (s == 0.0_dp) then
      if (dsq <= sepsq) then
        cnt = f%cn(node)
      else
        cnt = 0_i64
      end if
    else
      d1 = sep + s
      if (dsq > sepsq .and. dsq > d1 * d1) then
        cnt = 0_i64
        return
      end if
      d2 = sep - s
      if (dsq <= sepsq .and. s < sep .and. dsq <= d2 * d2) then
        cnt = f%cn(node)
        return
      end if
      cnt = count_near_cell(f, f%cleft(node), px, py, pz, sep, sepsq) + &
            count_near_cell(f, f%cright(node), px, py, pz, sep, sepsq)
    end if
  end function count_near_cell

  function fc_field_count_near(f, x, y, z, sep) result(ntot)
    type(fc_field_t), intent(inout) :: f
    real(dp), intent(in) :: x, y, z, sep
    integer(i64) :: ntot, i
    real(dp) :: px, py, pz, sepsq

    call fc_field_build_cells(f)
    px = x; py = y; pz = z
    if (f%coord == FC_SPHERE) call fc_normalize_sphere(px, py, pz)
    sepsq = sep * sep
    ntot = 0_i64
    do i = 1_i64, f%ntop
      ntot = ntot + count_near_cell(f, f%top_nodes(i), px, py, pz, sep, sepsq)
    end do
  end function fc_field_count_near

  recursive subroutine get_near_cell(f, node, px, py, pz, sep, sepsq, indices, k, n)
    type(fc_field_t), intent(in) :: f
    integer(i64), intent(in) :: node, n
    real(dp), intent(in) :: px, py, pz, sep, sepsq
    integer(i64), intent(inout) :: indices(*), k
    real(dp) :: s, dsq, cz_n, d1
    integer(i64) :: n1, p

    s = real(f%csize(node), dp)
    if (f%coord /= FC_FLAT) then
      cz_n = f%cz(node)
    else
      cz_n = 0.0_dp
    end if
    dsq = dist_sq_pos(f%coord, f%cx(node), f%cy(node), cz_n, px, py, pz)

    if (s == 0.0_dp) then
      if (dsq <= sepsq) then
        n1 = f%cn(node)
        if (k + n1 > n) return
        do p = f%cpstart(node), f%cpend(node)
          k = k + 1_i64
          indices(k) = f%perm(p)
        end do
      end if
    else
      d1 = sep + s
      if (dsq > sepsq .and. dsq > d1 * d1) then
        return
      else
        call get_near_cell(f, f%cleft(node), px, py, pz, sep, sepsq, indices, k, n)
        call get_near_cell(f, f%cright(node), px, py, pz, sep, sepsq, indices, k, n)
      end if
    end if
  end subroutine get_near_cell

  subroutine fc_field_get_near(f, x, y, z, sep, indices, n)
    type(fc_field_t), intent(inout) :: f
    real(dp), intent(in) :: x, y, z, sep
    integer(i64), intent(in) :: n
    integer(i64), intent(out) :: indices(n)
    integer(i64) :: i, k
    real(dp) :: px, py, pz, sepsq

    call fc_field_build_cells(f)
    px = x; py = y; pz = z
    if (f%coord == FC_SPHERE) call fc_normalize_sphere(px, py, pz)
    sepsq = sep * sep
    k = 0_i64
    do i = 1_i64, f%ntop
      call get_near_cell(f, f%top_nodes(i), px, py, pz, sep, sepsq, indices, k, n)
    end do
  end subroutine fc_field_get_near

end module fc_near
