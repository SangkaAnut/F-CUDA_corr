! Bounding boxes and split-axis selection.
! Ported from reference/TreeCorr-5.1.4/include/Bounds.h
! Host-only (used during tree construction; avoids nvfortran fort2 SIGSEGV on
! attributes(host,device) functions returning default-initialized derived types).

module fc_bounds
  use fc_kinds, only: dp, i32, i64, FC_FLAT
  implicit none

  type :: fc_bounds_t
    logical :: defined = .false.
    real(dp) :: xmin = 0.0_dp, xmax = 0.0_dp
    real(dp) :: ymin = 0.0_dp, ymax = 0.0_dp
    real(dp) :: zmin = 0.0_dp, zmax = 0.0_dp
  end type fc_bounds_t

contains

  pure function fc_bounds_from_range(coord, lo, hi, px, py, pz) result(b)
    integer(i32), intent(in) :: coord
    integer(i64), intent(in) :: lo, hi
    real(dp), intent(in) :: px(*), py(*), pz(*)
    type(fc_bounds_t) :: b
    integer(i64) :: i
    real(dp) :: xv, yv, zv

    b%defined = .true.
    b%xmin = px(lo); b%xmax = px(lo)
    b%ymin = py(lo); b%ymax = py(lo)
    if (coord /= FC_FLAT) then
      b%zmin = pz(lo); b%zmax = pz(lo)
    else
      b%zmin = 0.0_dp; b%zmax = 0.0_dp
    end if

    do i = lo + 1_i64, hi
      xv = px(i)
      if (xv < b%xmin) then
        b%xmin = xv
      else if (xv > b%xmax) then
        b%xmax = xv
      end if
      yv = py(i)
      if (yv < b%ymin) then
        b%ymin = yv
      else if (yv > b%ymax) then
        b%ymax = yv
      end if
      if (coord /= FC_FLAT) then
        zv = pz(i)
        if (zv < b%zmin) then
          b%zmin = zv
        else if (zv > b%zmax) then
          b%zmax = zv
        end if
      end if
    end do
  end function fc_bounds_from_range

  ! Exact split axis tie rules from include/Bounds.h:65-66, 133-141
  ! Returns 0=x, 1=y, 2=z
  pure function fc_bounds_get_split(coord, b) result(split)
    integer(i32), intent(in) :: coord
    type(fc_bounds_t), intent(in) :: b
    integer(i32) :: split
    real(dp) :: xrange, yrange, zrange

    xrange = b%xmax - b%xmin
    yrange = b%ymax - b%ymin
    if (coord == FC_FLAT) then
      if (yrange > xrange) then
        split = 1_i32
      else
        split = 0_i32
      end if
    else
      zrange = b%zmax - b%zmin
      if (yrange > xrange) then
        if (zrange > yrange) then
          split = 2_i32
        else
          split = 1_i32
        end if
      else
        if (zrange > xrange) then
          split = 2_i32
        else
          split = 0_i32
        end if
      end if
    end if
  end function fc_bounds_get_split

  pure function fc_bounds_get_middle(b, split) result(midv)
    type(fc_bounds_t), intent(in) :: b
    integer(i32), intent(in) :: split
    real(dp) :: midv

    if (split == 2_i32) then
      midv = (b%zmax + b%zmin) / 2.0_dp
    else if (split == 1_i32) then
      midv = (b%ymax + b%ymin) / 2.0_dp
    else
      midv = (b%xmax + b%xmin) / 2.0_dp
    end if
  end function fc_bounds_get_middle

end module fc_bounds
