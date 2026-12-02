program test_corr2_core
  use fc_kinds, only: dp, i32, i64, FC_FLAT, FC_SPHERE, FC_GDATA, FC_NDATA, &
                      FC_MEAN, FC_LOG, FC_ARC, FC_EUCLIDEAN
  use fc_tree, only: fc_field_t
  use fc_field, only: fc_field_init, fc_field_destroy
  use fc_corr2, only: fc_corr2_cfg_t, fc_corr2_cfg_init, fc_corr2_process_auto, &
                      fc_corr2_process_cross, fc_corr2_trivially_zero
  implicit none

  real(dp) :: x(6), y(6), z(6), w(6), g1(6), g2(6), dummy(1)
  real(dp) :: minsep, maxsep, binsize
  real(dp) :: xi0(4), xi1(4), xi2(4), xi3(4), mr(4), ml(4), wt(4), npa(4)
  real(dp) :: ref_xi0(4), ref_wt(4), ref_npa(4)
  type(fc_field_t) :: f_sph, f_n1, f_n2
  type(fc_corr2_cfg_t) :: cfg, cfg_nn
  integer(i32) :: tz

  x  = [0.1_dp, 0.2_dp, 0.8_dp, 0.9_dp, 1.5_dp, 1.6_dp]
  y  = [0.1_dp, 0.2_dp, 0.1_dp, 0.3_dp, 0.9_dp, 1.0_dp]
  z  = [0.3_dp, 0.4_dp, 0.5_dp, 0.6_dp, 0.7_dp, 0.8_dp]
  w  = [1.0_dp, 2.0_dp, 1.5_dp, 0.5_dp, 3.0_dp, 1.0_dp]
  g1 = [0.01_dp, -0.02_dp, 0.03_dp, 0.01_dp, -0.01_dp, 0.02_dp]
  g2 = [0.02_dp, 0.01_dp, -0.01_dp, 0.03_dp, 0.02_dp, -0.02_dp]
  dummy = 0.0_dp

  call fc_field_init(f_sph, FC_GDATA, FC_SPHERE, 6_i64, x, y, z, .true., &
                     g1, g2, .true., .true., w, dummy, .false., &
                     0.0_dp, 0.2_dp, FC_MEAN, 0_i64, .false., 1_i32, 4_i32)

  minsep = 0.05_dp
  maxsep = 0.8_dp
  binsize = log(maxsep / minsep) / 4.0_dp
  call fc_corr2_cfg_init(cfg, FC_GDATA, FC_GDATA, FC_LOG, minsep, maxsep, 4_i32, binsize, &
                         0.0_dp, 0.0_dp, -huge(0.0_dp), huge(0.0_dp), 0.0_dp, 0.0_dp, 0.0_dp)

  xi0 = 0.0_dp; xi1 = 0.0_dp; xi2 = 0.0_dp; xi3 = 0.0_dp
  mr = 0.0_dp; ml = 0.0_dp; wt = 0.0_dp; npa = 0.0_dp
  call fc_corr2_process_auto(cfg, f_sph, FC_ARC, .false., xi0, xi1, xi2, xi3, mr, ml, wt, npa)

  ! Expected values from TreeCorr 5.1.4 GGCorr(Arc, Log)
  ref_xi0 = [0.0_dp, 0.0001563763832209751_dp, 0.0006013718578922731_dp, 0.002343145865749383_dp]
  ref_wt  = [0.0_dp, 2.75_dp, 2.0_dp, 24.0_dp]
  ref_npa = [0.0_dp, 2.0_dp, 2.0_dp, 10.0_dp]

  if (maxval(abs(npa - ref_npa)) > 0.0_dp) stop 1
  if (maxval(abs(wt - ref_wt)) > 1.0e-13_dp) stop 2
  if (maxval(abs(xi0 - ref_xi0)) > 1.0e-14_dp) stop 3

  tz = fc_corr2_trivially_zero(cfg, FC_ARC, FC_SPHERE, &
                               1.0_dp, 0.0_dp, 0.0_dp, 0.05_dp, &
                               -1.0_dp, 0.0_dp, 0.0_dp, 0.05_dp)
  if (tz /= 1_i32) stop 4

  ! Cross NN sanity
  call fc_field_init(f_n1, FC_NDATA, FC_FLAT, 3_i64, x(1:3), y(1:3), dummy, .false., &
                     dummy, dummy, .false., .false., w(1:3), dummy, .false., &
                     0.0_dp, 0.5_dp, FC_MEAN, 0_i64, .false., 1_i32, 4_i32)
  call fc_field_init(f_n2, FC_NDATA, FC_FLAT, 3_i64, x(4:6), y(4:6), dummy, .false., &
                     dummy, dummy, .false., .false., w(4:6), dummy, .false., &
                     0.0_dp, 0.5_dp, FC_MEAN, 0_i64, .false., 1_i32, 4_i32)
  call fc_corr2_cfg_init(cfg_nn, FC_NDATA, FC_NDATA, FC_LOG, minsep, 2.0_dp, 4_i32, &
                         log(2.0_dp / minsep) / 4.0_dp, 0.0_dp, 0.0_dp, &
                         -huge(0.0_dp), huge(0.0_dp), 0.0_dp, 0.0_dp, 0.0_dp)
  xi0 = 0.0_dp; mr = 0.0_dp; ml = 0.0_dp; wt = 0.0_dp; npa = 0.0_dp
  call fc_corr2_process_cross(cfg_nn, f_n1, f_n2, FC_EUCLIDEAN, .false., &
                              xi0, xi1, xi2, xi3, mr, ml, wt, npa)
  if (sum(npa) <= 0.0_dp) stop 5

  call fc_field_destroy(f_sph)
  call fc_field_destroy(f_n1)
  call fc_field_destroy(f_n2)
  print *, "PASS test_corr2_core"
end program test_corr2_core
