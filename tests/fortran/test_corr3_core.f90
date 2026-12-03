! Unit tests for 3-point core (fc_field_build_sumsq, fc_multipole, fc_corr3).
program test_corr3_core
  use fc_kinds, only: dp, sp, i32, i64, FC_PI, FC_FLAT, FC_EUCLIDEAN, &
                      FC_NDATA, FC_KDATA, FC_GDATA, FC_MIDDLE, &
                      FC_LOGRUV, FC_LOGSAS, FC_LOGMULTIPOLE
  use fc_tree, only: fc_field_t
  use fc_field, only: fc_field_init, fc_field_build_cells, fc_field_build_sumsq, fc_field_destroy
  use fc_multipole, only: fc_corr3_cfg_t, fc_corr3_accum_t, fc_corr3_cfg_init, &
                          fc_corr3_accum_alloc, fc_corr3_accum_destroy
  use fc_corr3, only: fc_corr3_process_auto, fc_corr3_process_cross, fc_corr3_trivially_zero
  implicit none

  integer(i64), parameter :: N = 48_i64
  real(dp) :: x(N), y(N), z(N), k(N), g1(N), g2(N), w(N), dummy(1)
  integer(i64) :: i
  type(fc_field_t) :: fn, fk, fg
  type(fc_corr3_cfg_t) :: cfg
  type(fc_corr3_accum_t) :: acc
  real(dp) :: sum_wsq, sum_wksq, sum_wzsq_r, sum_wzsq_i, sum_abswzsq
  real(dp) :: tot_wsq, tot_wksq, tot_wzsq_r, tot_wzsq_i, tot_abswzsq
  real(dp) :: wi, wki, wg1i, wg2i
  integer(i64) :: t, u
  logical :: tz

  ! Deterministic pseudo-random points in [0, 10)^2
  do i = 1_i64, N
    x(i) = modulo(real(i * 37_i64 + 13_i64, dp) * 0.1732050807568877_dp, 10.0_dp)
    y(i) = modulo(real(i * 53_i64 + 7_i64, dp) * 0.22360679774997896_dp, 10.0_dp)
    z(i) = 0.0_dp
    w(i) = 0.5_dp + 0.1_dp * real(modulo(i, 7_i64), dp)
    k(i) = -0.3_dp + 0.02_dp * real(i, dp)
    g1(i) = 0.05_dp * sin(real(i, dp))
    g2(i) = 0.05_dp * cos(real(i, dp))
  end do
  dummy = 0.0_dp

  ! 1. Test fc_field_build_sumsq exactness
  call fc_field_init(fg, FC_GDATA, FC_FLAT, N, x, y, dummy, .false., &
                     g1, g2, .true., .true., w, dummy, .false., &
                     0.0_dp, 0.0_dp, FC_MIDDLE, 42_i64, .false., 0_i32, 10_i32)
  call fc_field_build_cells(fg)
  call fc_field_build_sumsq(fg)

  sum_wsq = 0.0_dp; sum_wzsq_r = 0.0_dp; sum_wzsq_i = 0.0_dp; sum_abswzsq = 0.0_dp
  do i = 1_i64, N
    wi = real(real(w(i), sp), dp)
    wg1i = real(real(w(i) * g1(i), sp), dp)
    wg2i = real(real(w(i) * g2(i), sp), dp)
    sum_wsq = sum_wsq + wi * wi
    sum_wzsq_r = sum_wzsq_r + wg1i*wg1i - wg2i*wg2i
    sum_wzsq_i = sum_wzsq_i + 2.0_dp * wg1i * wg2i
    sum_abswzsq = sum_abswzsq + wg1i*wg1i + wg2i*wg2i
  end do
  tot_wsq = 0.0_dp; tot_wzsq_r = 0.0_dp; tot_wzsq_i = 0.0_dp; tot_abswzsq = 0.0_dp
  do t = 1_i64, fg%ntop
    u = fg%top_nodes(t)
    tot_wsq = tot_wsq + fg%csumwsq(u)
    tot_wzsq_r = tot_wzsq_r + fg%csumwzsq_r(u)
    tot_wzsq_i = tot_wzsq_i + fg%csumwzsq_i(u)
    tot_abswzsq = tot_abswzsq + fg%csumabswzsq(u)
  end do
  if (abs(tot_wsq - sum_wsq) > 1.0e-13_dp * sum_wsq) error stop "sum_wsq mismatch"
  if (abs(tot_wzsq_r - sum_wzsq_r) > 1.0e-13_dp) error stop "sum_wzsq_r mismatch"
  if (abs(tot_wzsq_i - sum_wzsq_i) > 1.0e-13_dp) error stop "sum_wzsq_i mismatch"
  if (abs(tot_abswzsq - sum_abswzsq) > 1.0e-13_dp) error stop "sum_abswzsq mismatch"

  call fc_field_init(fk, FC_KDATA, FC_FLAT, N, x, y, dummy, .false., &
                     k, dummy, .true., .false., w, dummy, .false., &
                     0.0_dp, 0.0_dp, FC_MIDDLE, 42_i64, .false., 0_i32, 10_i32)
  call fc_field_build_cells(fk)
  call fc_field_build_sumsq(fk)
  sum_wksq = 0.0_dp
  do i = 1_i64, N
    wki = real(real(w(i) * k(i), sp), dp)
    sum_wksq = sum_wksq + wki * wki
  end do
  tot_wksq = 0.0_dp
  do t = 1_i64, fk%ntop
    tot_wksq = tot_wksq + fk%csumwksq(fk%top_nodes(t))
  end do
  if (abs(tot_wksq - sum_wksq) > 1.0e-13_dp * sum_wksq) error stop "sum_wksq mismatch"

  call fc_field_init(fn, FC_NDATA, FC_FLAT, N, x, y, dummy, .false., &
                     dummy, dummy, .false., .false., w, dummy, .false., &
                     0.0_dp, 0.0_dp, FC_MIDDLE, 42_i64, .false., 0_i32, 10_i32)

  ! 2. Test NNN LogRUV auto
  call fc_corr3_cfg_init(cfg, FC_LOGRUV, FC_NDATA, FC_NDATA, FC_NDATA, &
      0.5_dp, 8.0_dp, 4_i32, log(16.0_dp)/4.0_dp, 0.0_dp, 0.0_dp, &
      0.1_dp, 0.9_dp, 4_i32, 0.2_dp, 0.0_dp, &
      0.0_dp, 0.8_dp, 4_i32, 0.2_dp, 0.0_dp, &
      -huge(0.0_dp), huge(0.0_dp), 0.0_dp, 0.0_dp, 0.0_dp)
  call fc_corr3_accum_alloc(acc, cfg%ntot, cfg%n_zeta, .false.)
  call fc_corr3_process_auto(cfg, fn, FC_EUCLIDEAN, FC_FLAT, .false., acc)
  if (sum(acc%ntri) <= 0.0_dp) error stop "NNN LogRUV ntri == 0"
  call fc_corr3_accum_destroy(acc)

  ! 3. Test GGG LogSAS auto
  call fc_corr3_cfg_init(cfg, FC_LOGSAS, FC_GDATA, FC_GDATA, FC_GDATA, &
      0.5_dp, 8.0_dp, 4_i32, log(16.0_dp)/4.0_dp, 0.0_dp, 0.0_dp, &
      0.0_dp, FC_PI, 4_i32, FC_PI/4.0_dp, 0.0_dp, &
      0.0_dp, 0.0_dp, 0_i32, 0.0_dp, 0.0_dp, &
      -huge(0.0_dp), huge(0.0_dp), 0.0_dp, 0.0_dp, 0.0_dp)
  call fc_corr3_accum_alloc(acc, cfg%ntot, cfg%n_zeta, .false.)
  call fc_corr3_process_auto(cfg, fg, FC_EUCLIDEAN, FC_FLAT, .false., acc)
  if (sum(acc%ntri) <= 0.0_dp) error stop "GGG LogSAS ntri == 0"
  if (sum(abs(acc%zeta)) <= 0.0_dp) error stop "GGG LogSAS zeta == 0"
  call fc_corr3_accum_destroy(acc)

  ! 4. Test GGG LogMultipole auto
  call fc_corr3_cfg_init(cfg, FC_LOGMULTIPOLE, FC_GDATA, FC_GDATA, FC_GDATA, &
      0.5_dp, 8.0_dp, 4_i32, log(16.0_dp)/4.0_dp, 0.0_dp, 0.0_dp, &
      0.0_dp, 0.0_dp, 3_i32, 0.0_dp, 0.0_dp, &
      0.0_dp, 0.0_dp, 0_i32, 0.0_dp, 0.0_dp, &
      -huge(0.0_dp), huge(0.0_dp), 0.0_dp, 0.0_dp, 0.0_dp)
  call fc_corr3_accum_alloc(acc, cfg%ntot, cfg%n_zeta, .true.)
  call fc_corr3_process_auto(cfg, fg, FC_EUCLIDEAN, FC_FLAT, .false., acc)
  if (sum(acc%ntri) <= 0.0_dp) error stop "GGG LogMultipole ntri == 0"
  if (sum(abs(acc%zeta)) <= 0.0_dp) error stop "GGG LogMultipole zeta == 0"
  call fc_corr3_accum_destroy(acc)

  ! 5. Test NKG LogMultipole cross
  call fc_corr3_cfg_init(cfg, FC_LOGMULTIPOLE, FC_NDATA, FC_KDATA, FC_GDATA, &
      0.5_dp, 8.0_dp, 4_i32, log(16.0_dp)/4.0_dp, 0.0_dp, 0.0_dp, &
      0.0_dp, 0.0_dp, 3_i32, 0.0_dp, 0.0_dp, &
      0.0_dp, 0.0_dp, 0_i32, 0.0_dp, 0.0_dp, &
      -huge(0.0_dp), huge(0.0_dp), 0.0_dp, 0.0_dp, 0.0_dp)
  call fc_corr3_accum_alloc(acc, cfg%ntot, cfg%n_zeta, .true.)
  call fc_corr3_process_cross(cfg, fn, fk, fg, 4_i32, FC_EUCLIDEAN, FC_FLAT, .false., acc)
  if (sum(acc%ntri) <= 0.0_dp) error stop "NKG LogMultipole ntri == 0"
  call fc_corr3_accum_destroy(acc)

  ! 6. Test triviallyZero
  tz = fc_corr3_trivially_zero(cfg, FC_EUCLIDEAN, FC_FLAT, &
      0.0_dp, 0.0_dp, 0.0_dp, 0.1_dp, &
      100.0_dp, 0.0_dp, 0.0_dp, 0.1_dp, &
      200.0_dp, 0.0_dp, 0.0_dp, 0.1_dp, 4_i32, .false.)
  if (.not. tz) error stop "triviallyZero expected true"

  call fc_field_destroy(fn)
  call fc_field_destroy(fk)
  call fc_field_destroy(fg)
  print '(A)', "test_corr3_core: ALL PASS"
end program test_corr3_core
