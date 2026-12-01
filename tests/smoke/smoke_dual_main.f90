program smoke_dual_main
  use iso_c_binding, only: c_double, c_int64_t
  use smoke_dual_mod
  implicit none
  real(c_double) :: x, y, z, r_val, log_r, ang
  integer(c_int64_t) :: ix, iy, iz, ir, ilr, iang

  call host_geom_eval(1.23456789012345d0, -0.45678901234567d0, x, y, z, r_val, log_r, ang)
  ix  = transfer(x, 0_c_int64_t)
  iy  = transfer(y, 0_c_int64_t)
  iz  = transfer(z, 0_c_int64_t)
  ir  = transfer(r_val, 0_c_int64_t)
  ilr = transfer(log_r, 0_c_int64_t)
  iang = transfer(ang, 0_c_int64_t)
  print '(6(Z16.16,1X))', ix, iy, iz, ir, ilr, iang
end program smoke_dual_main
