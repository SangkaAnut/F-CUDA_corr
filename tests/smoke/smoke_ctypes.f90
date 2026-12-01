! Smoke test (d): nvfortran shared library called from Python ctypes
module smoke_ctypes_mod
  use iso_c_binding, only: c_int64_t, c_double
  implicit none
contains
  subroutine fc_smoke_scale_inplace(n, arr, factor) bind(C, name='fc_smoke_scale_inplace')
    integer(c_int64_t), value :: n
    real(c_double), intent(inout) :: arr(n)
    real(c_double), value :: factor
    integer(c_int64_t) :: i
    do i = 1, n
      arr(i) = arr(i) * factor + 1.0d0
    end do
  end subroutine fc_smoke_scale_inplace
end module smoke_ctypes_mod
