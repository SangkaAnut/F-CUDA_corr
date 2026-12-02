! Quad-precision (real(16)) bin-edge boundary-tie detector for +-4 ulp checks.
module tie_check_q128_mod
  use iso_c_binding, only: c_double, c_int, c_int64_t
  implicit none
  integer, parameter :: q16 = selected_real_kind(33, 4931)
contains

  pure function radial_bin_q16(rsq_q, min_sep_q, max_sep_q, nbins, bin_size_q, is_log) result(k)
    real(q16), intent(in) :: rsq_q, min_sep_q, max_sep_q, bin_size_q
    integer(c_int), intent(in) :: nbins, is_log
    integer :: k
    real(q16) :: minsq, maxsq, r_q, logr_q, logmin_q, val_q

    minsq = min_sep_q * min_sep_q
    maxsq = max_sep_q * max_sep_q
    if (rsq_q < minsq .or. rsq_q >= maxsq) then
      k = -1
      return
    end if

    r_q = sqrt(rsq_q)
    if (is_log /= 0_c_int) then
      logr_q = log(r_q)
      logmin_q = log(min_sep_q)
      val_q = (logr_q - logmin_q) / bin_size_q
    else
      val_q = (r_q - min_sep_q) / bin_size_q
    end if

    if (val_q < 0.0_q16) then
      k = -1
    else
      k = int(val_q)
      if (k >= nbins) k = nbins - 1
    end if
  end function radial_bin_q16

  function fc_is_boundary_tie_radial(rsq, min_sep, max_sep, nbins, bin_size, is_log) &
      result(is_tie) bind(C, name='fc_is_boundary_tie_radial')
    real(c_double), value :: rsq, min_sep, max_sep, bin_size
    integer(c_int), value :: nbins, is_log
    integer(c_int) :: is_tie

    real(c_double) :: u
    real(q16) :: min_q, max_q, bs_q, r_lo, r_hi, r_mid
    integer :: k_lo, k_hi, k_mid

    if (rsq <= 0.0d0) then
      is_tie = 0_c_int
      return
    end if

    u = 4.0d0 * spacing(rsq)
    min_q = real(min_sep, q16)
    max_q = real(max_sep, q16)
    bs_q = real(bin_size, q16)

    r_lo = real(max(0.0d0, rsq - u), q16)
    r_mid = real(rsq, q16)
    r_hi = real(rsq + u, q16)

    k_lo = radial_bin_q16(r_lo, min_q, max_q, nbins, bs_q, is_log)
    k_mid = radial_bin_q16(r_mid, min_q, max_q, nbins, bs_q, is_log)
    k_hi = radial_bin_q16(r_hi, min_q, max_q, nbins, bs_q, is_log)

    if (k_lo /= k_mid .or. k_hi /= k_mid) then
      is_tie = 1_c_int
    else
      is_tie = 0_c_int
    end if
  end function fc_is_boundary_tie_radial

  pure function twod_bin_q16(dx_q, dy_q, min_sep_q, max_sep_q, nbins_1d, bin_size_q) result(k)
    real(q16), intent(in) :: dx_q, dy_q, min_sep_q, max_sep_q, bin_size_q
    integer(c_int), intent(in) :: nbins_1d
    integer :: k
    real(q16) :: rsq_q, minsq_q
    integer :: i, j

    rsq_q = dx_q * dx_q + dy_q * dy_q
    minsq_q = min_sep_q * min_sep_q
    if (rsq_q == 0.0_q16 .or. rsq_q < minsq_q) then
      k = -1
      return
    end if
    if (abs(dx_q) >= max_sep_q .or. abs(dy_q) >= max_sep_q) then
      k = -1
      return
    end if

    i = int((dx_q + max_sep_q) / bin_size_q)
    j = int((dy_q + max_sep_q) / bin_size_q)
    if (i < 0) i = 0
    if (j < 0) j = 0
    if (i >= nbins_1d) i = nbins_1d - 1
    if (j >= nbins_1d) j = nbins_1d - 1
    k = j * nbins_1d + i
  end function twod_bin_q16

  function fc_is_boundary_tie_twod(dx, dy, min_sep, max_sep, nbins_1d, bin_size) &
      result(is_tie) bind(C, name='fc_is_boundary_tie_twod')
    real(c_double), value :: dx, dy, min_sep, max_sep, bin_size
    integer(c_int), value :: nbins_1d
    integer(c_int) :: is_tie

    real(c_double) :: ux, uy
    real(q16) :: min_q, max_q, bs_q, dx_q, dy_q
    integer :: k0, kx_lo, kx_hi, ky_lo, ky_hi

    ux = 4.0d0 * spacing(max(abs(dx), 1.0d-300))
    uy = 4.0d0 * spacing(max(abs(dy), 1.0d-300))
    min_q = real(min_sep, q16)
    max_q = real(max_sep, q16)
    bs_q = real(bin_size, q16)
    dx_q = real(dx, q16)
    dy_q = real(dy, q16)

    k0 = twod_bin_q16(dx_q, dy_q, min_q, max_q, nbins_1d, bs_q)
    kx_lo = twod_bin_q16(real(dx - ux, q16), dy_q, min_q, max_q, nbins_1d, bs_q)
    kx_hi = twod_bin_q16(real(dx + ux, q16), dy_q, min_q, max_q, nbins_1d, bs_q)
    ky_lo = twod_bin_q16(dx_q, real(dy - uy, q16), min_q, max_q, nbins_1d, bs_q)
    ky_hi = twod_bin_q16(dx_q, real(dy + uy, q16), min_q, max_q, nbins_1d, bs_q)

    if (kx_lo /= k0 .or. kx_hi /= k0 .or. ky_lo /= k0 .or. ky_hi /= k0) then
      is_tie = 1_c_int
    else
      is_tie = 0_c_int
    end if
  end function fc_is_boundary_tie_twod

  function fc_count_boundary_ties_radial(n, rsq_arr, min_sep, max_sep, nbins, bin_size, is_log) &
      result(cnt) bind(C, name='fc_count_boundary_ties_radial')
    integer(c_int64_t), value :: n
    real(c_double), intent(in) :: rsq_arr(n)
    real(c_double), value :: min_sep, max_sep, bin_size
    integer(c_int), value :: nbins, is_log
    integer(c_int64_t) :: cnt
    integer(c_int64_t) :: idx

    cnt = 0_c_int64_t
    do idx = 1_c_int64_t, n
      if (fc_is_boundary_tie_radial(rsq_arr(idx), min_sep, max_sep, nbins, bin_size, is_log) /= 0_c_int) then
        cnt = cnt + 1_c_int64_t
      end if
    end do
  end function fc_count_boundary_ties_radial

end module tie_check_q128_mod
