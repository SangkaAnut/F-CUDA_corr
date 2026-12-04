program test_tree_core
  use ieee_arithmetic, only: ieee_is_finite
  use fc_kinds, only: dp, sp, i32, i64, FC_FLAT, FC_THREED, FC_SPHERE, &
                      FC_GDATA, FC_NDATA, FC_MEAN, FC_MEDIAN, FC_MIDDLE, FC_RANDOM
  use fc_tree, only: fc_field_t
  use fc_field, only: fc_field_init, fc_field_build_cells, fc_field_destroy
  implicit none

  real(dp) :: x(6), y(6), z(6), w(6), g1(6), g2(6), dummy(1)
  real(dp) :: dup_x(4), dup_y(4), dup_w(4)
  type(fc_field_t) :: f_flat, f_sph, f_3d, f_brute, f_dup
  integer(i64) :: i, sum_n

  x  = [0.1_dp, 0.2_dp, 0.8_dp, 0.9_dp, 1.5_dp, 1.6_dp]
  y  = [0.1_dp, 0.2_dp, 0.1_dp, 0.3_dp, 0.9_dp, 1.0_dp]
  z  = [0.3_dp, 0.4_dp, 0.5_dp, 0.6_dp, 0.7_dp, 0.8_dp]
  w  = [1.0_dp, 2.0_dp, 1.5_dp, 0.5_dp, 3.0_dp, 1.0_dp]
  g1 = [0.01_dp, -0.02_dp, 0.03_dp, 0.01_dp, -0.01_dp, 0.02_dp]
  g2 = [0.02_dp, 0.01_dp, -0.01_dp, 0.03_dp, 0.02_dp, -0.02_dp]
  dummy = 0.0_dp

  call fc_field_init(f_flat, FC_GDATA, FC_FLAT, 6_i64, x, y, dummy, .false., &
                     g1, g2, .true., .true., w, dummy, .false., &
                     0.05_dp, 0.5_dp, FC_MEAN, 0_i64, .false., 1_i32, 4_i32)
  call fc_field_build_cells(f_flat)
  if (f_flat%nobj /= 6_i64) stop 1
  if (.not. allocated(f_flat%nodes)) stop 11
  if (storage_size(f_flat%nodes(1)) /= 512) stop 12
  if (abs(f_flat%field_size - 0.9093648577135827_dp) > 1.0e-14_dp) stop 2
  if (f_flat%ntop /= 2_i64) stop 3

  sum_n = 0_i64
  do i = 1_i64, f_flat%ntop
    sum_n = sum_n + f_flat%cn(f_flat%top_nodes(i))
  end do
  if (sum_n /= 6_i64) stop 4

  call fc_field_init(f_sph, FC_GDATA, FC_SPHERE, 6_i64, x, y, z, .true., &
                     g1, g2, .true., .true., w, dummy, .false., &
                     0.0_dp, 0.2_dp, FC_MEDIAN, 0_i64, .false., 1_i32, 4_i32)
  call fc_field_build_cells(f_sph)
  if (abs(f_sph%field_size - 0.509328000810686_dp) > 1.0e-14_dp) stop 5
  if (f_sph%ntop /= 5_i64) stop 6

  call fc_field_init(f_3d, FC_GDATA, FC_THREED, 6_i64, x, y, z, .true., &
                     g1, g2, .true., .true., w, dummy, .false., &
                     0.0_dp, 0.5_dp, FC_MIDDLE, 0_i64, .false., 1_i32, 4_i32)
  call fc_field_build_cells(f_3d)
  if (f_3d%ntop < 1_i64) stop 7

  call fc_field_init(f_brute, FC_NDATA, FC_FLAT, 6_i64, x, y, dummy, .false., &
                     dummy, dummy, .false., .false., w, dummy, .false., &
                     0.0_dp, 0.5_dp, FC_RANDOM, 12345_i64, .true., 1_i32, 4_i32)
  call fc_field_build_cells(f_brute)
  if (ieee_is_finite(real(f_brute%csize(f_brute%top_nodes(1)), dp))) stop 8

  ! Exact duplicates -> size-0 multi-point leaf
  dup_x = 0.5_dp; dup_y = 0.5_dp; dup_w = 1.0_dp
  call fc_field_init(f_dup, FC_NDATA, FC_FLAT, 4_i64, dup_x, dup_y, dummy, .false., &
                     dummy, dummy, .false., .false., dup_w, dummy, .false., &
                     0.0_dp, 0.5_dp, FC_MEAN, 0_i64, .false., 1_i32, 4_i32)
  call fc_field_build_cells(f_dup)
  if (f_dup%ntop /= 1_i64 .or. f_dup%nnodes /= 1_i64) stop 9
  if (f_dup%csize(1) /= 0.0_sp .or. f_dup%cn(1) /= 4_i64) stop 10

  call fc_field_destroy(f_flat)
  call fc_field_destroy(f_sph)
  call fc_field_destroy(f_3d)
  call fc_field_destroy(f_brute)
  call fc_field_destroy(f_dup)
  print *, "PASS test_tree_core"
end program test_tree_core
