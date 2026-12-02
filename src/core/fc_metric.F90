! Distance metrics, size inflation, r_par bounds, and displacements.
! Ported from reference/TreeCorr-5.1.4/include/Metric.h
! Copyright (c) 2003-2024 by Mike Jarvis (TreeCorr LICENSE)
#ifdef _CUDA
#define FC_PURE_HD attributes(host,device) pure
#else
#define FC_PURE_HD pure
#endif

module fc_metric
  use fc_kinds, only: dp, i32, FC_FLAT, FC_THREED, FC_SPHERE, &
                      FC_EUCLIDEAN, FC_RPERP, FC_RLENS, FC_ARC, FC_OLDRPERP, FC_PERIODIC
  use fc_math, only: fc_sqrt, fc_asin, fc_atan2
  use fc_position, only: fc_periodic_wrap_2d, fc_periodic_wrap_3d
  implicit none

  type :: fc_metric_ctx_t
    integer(i32) :: metric = FC_EUCLIDEAN
    integer(i32) :: coord = FC_FLAT
    logical :: has_rpar = .false.
    real(dp) :: minrpar = -huge(0.0_dp)
    real(dp) :: maxrpar = huge(0.0_dp)
    real(dp) :: xp = 0.0_dp, yp = 0.0_dp, zp = 0.0_dp
    real(dp) :: normLsq = 0.0_dp
  end type fc_metric_ctx_t

contains

  FC_PURE_HD subroutine fc_metric_displacement_raw(metric, coord, xp, yp, zp, &
                                                  x1, y1, z1, x2, y2, z2, dx, dy, dz)
    integer(i32), intent(in) :: metric, coord
    real(dp), intent(in) :: xp, yp, zp, x1, y1, z1, x2, y2, z2
    real(dp), intent(out) :: dx, dy, dz

    dx = x2 - x1
    dy = y2 - y1
    if (coord == FC_FLAT) then
      dz = 0.0_dp
      if (metric == FC_PERIODIC) then
        call fc_periodic_wrap_2d(dx, dy, xp, yp)
      end if
    else
      dz = z2 - z1
      if (metric == FC_PERIODIC) then
        call fc_periodic_wrap_3d(dx, dy, dz, xp, yp, zp)
      end if
    end if
  end subroutine fc_metric_displacement_raw

  FC_PURE_HD subroutine fc_metric_displacement(ctx, x1, y1, z1, x2, y2, z2, dx, dy, dz)
    type(fc_metric_ctx_t), intent(in) :: ctx
    real(dp), intent(in) :: x1, y1, z1, x2, y2, z2
    real(dp), intent(out) :: dx, dy, dz

    call fc_metric_displacement_raw(ctx%metric, ctx%coord, ctx%xp, ctx%yp, ctx%zp, &
                                    x1, y1, z1, x2, y2, z2, dx, dy, dz)
  end subroutine fc_metric_displacement

  FC_PURE_HD subroutine fc_metric_distsq_raw(metric, coord, xp, yp, zp, &
                                            x1, y1, z1, x2, y2, z2, s1, s2, normLsq_out, rsq)
    integer(i32), intent(in) :: metric, coord
    real(dp), intent(in) :: xp, yp, zp, x1, y1, z1, x2, y2, z2
    real(dp), intent(inout) :: s1, s2
    real(dp), intent(inout) :: normLsq_out
    real(dp), intent(out) :: rsq
    real(dp) :: dx, dy, dz, Lx, Ly, Lz, cx, cy, cz
    real(dp) :: r1sq, r2sq, normLsq, d3sq, rparsq, crosssq, L, theta, sintheta, costheta
    real(dp) :: max_dp

    max_dp = huge(0.0_dp)

    select case (metric)
    case (FC_EUCLIDEAN)
      dx = x2 - x1
      dy = y2 - y1
      if (coord == FC_FLAT) then
        rsq = dx*dx + dy*dy
      else
        dz = z2 - z1
        rsq = dx*dx + dy*dy + dz*dz
      end if

    case (FC_PERIODIC)
      call fc_metric_displacement_raw(metric, coord, xp, yp, zp, &
                                      x1, y1, z1, x2, y2, z2, dx, dy, dz)
      if (coord == FC_FLAT) then
        rsq = dx*dx + dy*dy
      else
        rsq = dx*dx + dy*dy + dz*dz
      end if

    case (FC_ARC)
      if (coord == FC_SPHERE) then
        dx = x2 - x1
        dy = y2 - y1
        dz = z2 - z1
        L = fc_sqrt(dx*dx + dy*dy + dz*dz)
        theta = 2.0_dp * fc_asin(L / 2.0_dp)
        rsq = theta * theta
      else
        cx = y1*z2 - z1*y2
        cy = z1*x2 - x1*z2
        cz = x1*y2 - y1*x2
        sintheta = fc_sqrt(cx*cx + cy*cy + cz*cz)
        costheta = x1*x2 + y1*y2 + z1*z2
        theta = fc_atan2(sintheta, costheta)
        rsq = theta * theta
        s1 = s1 / fc_sqrt(x1*x1 + y1*y1 + z1*z1)
        s2 = s2 / fc_sqrt(x2*x2 + y2*y2 + z2*z2)
      end if

    case (FC_RPERP)
      cx = y1*z2 - z1*y2
      cy = z1*x2 - x1*z2
      cz = x1*y2 - y1*x2
      crosssq = cx*cx + cy*cy + cz*cz
      Lx = (x1 + x2) * 0.5_dp
      Ly = (y1 + y2) * 0.5_dp
      Lz = (z1 + z2) * 0.5_dp
      normLsq = Lx*Lx + Ly*Ly + Lz*Lz
      normLsq_out = normLsq
      r1sq = x1*x1 + y1*y1 + z1*z1
      r2sq = x2*x2 + y2*y2 + z2*z2
      if (normLsq > 0.0_dp) then
        rsq = crosssq / normLsq
      else
        rsq = 4.0_dp * r1sq
      end if
      if (r2sq > normLsq .and. s1 /= 0.0_dp) then
        s1 = s1 * fc_sqrt(r2sq / normLsq)
      end if
      if (r1sq > normLsq .and. s2 /= 0.0_dp) then
        s2 = s2 * fc_sqrt(r1sq / normLsq)
      end if

    case (FC_OLDRPERP)
      dx = x2 - x1
      dy = y2 - y1
      dz = z2 - z1
      d3sq = dx*dx + dy*dy + dz*dz
      r1sq = x1*x1 + y1*y1 + z1*z1
      r2sq = x2*x2 + y2*y2 + z2*z2
      rparsq = ((r1sq - r2sq)*(r1sq - r2sq)) / (r1sq + r2sq + 2.0_dp * fc_sqrt(r1sq * r2sq))
      if (r1sq < r2sq) then
        if (s1 /= 0.0_dp .and. s1 < max_dp) then
          s1 = s1 * (1.0_dp + 0.25_dp * (r2sq - r1sq) / r1sq)
        end if
      else
        if (s2 /= 0.0_dp .and. s2 < max_dp) then
          s2 = s2 * (1.0_dp + 0.25_dp * (r1sq - r2sq) / r2sq)
        end if
      end if
      rsq = abs(d3sq - rparsq)

    case (FC_RLENS)
      cx = y1*z2 - z1*y2
      cy = z1*x2 - x1*z2
      cz = x1*y2 - y1*x2
      crosssq = cx*cx + cy*cy + cz*cz
      r1sq = x1*x1 + y1*y1 + z1*z1
      r2sq = x2*x2 + y2*y2 + z2*z2
      rsq = crosssq / r2sq
      s2 = s2 * fc_sqrt(r1sq / r2sq)

    case default
      rsq = 0.0_dp
    end select
  end subroutine fc_metric_distsq_raw

  FC_PURE_HD subroutine fc_metric_distsq(ctx, x1, y1, z1, x2, y2, z2, s1, s2, rsq)
    type(fc_metric_ctx_t), intent(inout) :: ctx
    real(dp), intent(in) :: x1, y1, z1, x2, y2, z2
    real(dp), intent(inout) :: s1, s2
    real(dp), intent(out) :: rsq

    call fc_metric_distsq_raw(ctx%metric, ctx%coord, ctx%xp, ctx%yp, ctx%zp, &
                              x1, y1, z1, x2, y2, z2, s1, s2, ctx%normLsq, rsq)
  end subroutine fc_metric_distsq

  FC_PURE_HD subroutine fc_metric_is_rpar_outside_raw(metric, coord, has_rpar, minrpar, maxrpar, &
                                                      xp, yp, zp, x1, y1, z1, x2, y2, z2, &
                                                      s1ps2, rpar, res)
    integer(i32), intent(in) :: metric, coord
    logical, intent(in) :: has_rpar
    real(dp), intent(in) :: minrpar, maxrpar, xp, yp, zp, x1, y1, z1, x2, y2, z2, s1ps2
    real(dp), intent(inout) :: rpar
    logical, intent(out) :: res
    real(dp) :: dx, dy, dz, Lx, Ly, Lz, normL, r1, r2, eff_s1ps2

    if (.not. has_rpar) then
      res = .false.
      return
    end if

    if (metric == FC_OLDRPERP) then
      r1 = fc_sqrt(x1*x1 + y1*y1 + z1*z1)
      r2 = fc_sqrt(x2*x2 + y2*y2 + z2*z2)
      rpar = r2 - r1
      eff_s1ps2 = s1ps2
    else
      call fc_metric_displacement_raw(metric, coord, xp, yp, zp, &
                                      x1, y1, z1, x2, y2, z2, dx, dy, dz)
      Lx = x1 + dx * 0.5_dp
      Ly = y1 + dy * 0.5_dp
      Lz = z1 + dz * 0.5_dp
      normL = fc_sqrt(Lx*Lx + Ly*Ly + Lz*Lz)
      rpar = (dx*Lx + dy*Ly + dz*Lz) / normL
      if (metric == FC_ARC) then
        r1 = fc_sqrt(x1*x1 + y1*y1 + z1*z1)
        r2 = fc_sqrt(x2*x2 + y2*y2 + z2*z2)
        eff_s1ps2 = s1ps2 * max(r1, r2)
      else
        eff_s1ps2 = s1ps2
      end if
    end if

    if (rpar + eff_s1ps2 < minrpar) then
      res = .true.
    else if (rpar - eff_s1ps2 > maxrpar) then
      res = .true.
    else
      res = .false.
    end if
  end subroutine fc_metric_is_rpar_outside_raw

  FC_PURE_HD subroutine fc_metric_is_rpar_outside(ctx, x1, y1, z1, x2, y2, z2, s1ps2, rpar, res)
    type(fc_metric_ctx_t), intent(in) :: ctx
    real(dp), intent(in) :: x1, y1, z1, x2, y2, z2, s1ps2
    real(dp), intent(inout) :: rpar
    logical, intent(out) :: res

    call fc_metric_is_rpar_outside_raw(ctx%metric, ctx%coord, ctx%has_rpar, ctx%minrpar, &
                                       ctx%maxrpar, ctx%xp, ctx%yp, ctx%zp, &
                                       x1, y1, z1, x2, y2, z2, s1ps2, rpar, res)
  end subroutine fc_metric_is_rpar_outside

  FC_PURE_HD function fc_metric_is_rpar_inside_raw(metric, has_rpar, minrpar, maxrpar, &
                                                    x1, y1, z1, x2, y2, z2, s1ps2, rpar) &
      result(res)
    integer(i32), intent(in) :: metric
    logical, intent(in) :: has_rpar
    real(dp), intent(in) :: minrpar, maxrpar, x1, y1, z1, x2, y2, z2, s1ps2, rpar
    logical :: res
    real(dp) :: r1, r2, eff_s1ps2

    if (.not. has_rpar) then
      res = .true.
      return
    end if

    if (metric == FC_ARC) then
      r1 = fc_sqrt(x1*x1 + y1*y1 + z1*z1)
      r2 = fc_sqrt(x2*x2 + y2*y2 + z2*z2)
      eff_s1ps2 = s1ps2 * max(r1, r2)
    else
      eff_s1ps2 = s1ps2
    end if

    if (rpar - eff_s1ps2 < minrpar) then
      res = .false.
    else if (rpar + eff_s1ps2 > maxrpar) then
      res = .false.
    else
      res = .true.
    end if
  end function fc_metric_is_rpar_inside_raw

  FC_PURE_HD function fc_metric_is_rpar_inside(ctx, x1, y1, z1, x2, y2, z2, s1ps2, rpar) result(res)
    type(fc_metric_ctx_t), intent(in) :: ctx
    real(dp), intent(in) :: x1, y1, z1, x2, y2, z2, s1ps2, rpar
    logical :: res

    res = fc_metric_is_rpar_inside_raw(ctx%metric, ctx%has_rpar, ctx%minrpar, ctx%maxrpar, &
                                       x1, y1, z1, x2, y2, z2, s1ps2, rpar)
  end function fc_metric_is_rpar_inside

  FC_PURE_HD subroutine fc_metric_too_small_dist_raw(metric, normLsq, x1, y1, z1, x2, y2, z2, rsq, rpar, &
                                                     s1ps2, minsep, minsepsq, res)
    integer, intent(in) :: metric
    real(dp), intent(in) :: normLsq, x1, y1, z1, x2, y2, z2, rsq, s1ps2, minsep, minsepsq
    real(dp), intent(inout) :: rpar
    logical, intent(out) :: res
    real(dp) :: twoL, tmp, d3, r1, r2

    if (metric == FC_RPERP) then
      if (rsq < normLsq) then
        res = .true.
        return
      end if
      if (s1ps2 * s1ps2 > 4.0_dp * normLsq) then
        res = .false.
        return
      end if
      twoL = 2.0_dp * fc_sqrt(normLsq)
      tmp = minsep * (1.0_dp - s1ps2 / twoL) - s1ps2
      res = (rsq < tmp * tmp)
    else if (metric == FC_OLDRPERP) then
      if (rpar == 0.0_dp) then
        r1 = fc_sqrt(x1*x1 + y1*y1 + z1*z1)
        r2 = fc_sqrt(x2*x2 + y2*y2 + z2*z2)
        rpar = r2 - r1
      end if
      d3 = fc_sqrt(rpar*rpar + rsq)
      res = (rsq + 2.0_dp * (d3 + abs(rpar)) * s1ps2 < minsepsq)
    else
      res = .true.
    end if
  end subroutine fc_metric_too_small_dist_raw

  FC_PURE_HD subroutine fc_metric_too_small_dist(ctx, x1, y1, z1, x2, y2, z2, rsq, rpar, &
                                                 s1ps2, minsep, minsepsq, res)
    type(fc_metric_ctx_t), intent(in) :: ctx
    real(dp), intent(in) :: x1, y1, z1, x2, y2, z2, rsq, s1ps2, minsep, minsepsq
    real(dp), intent(inout) :: rpar
    logical, intent(out) :: res
    call fc_metric_too_small_dist_raw(ctx%metric, ctx%normLsq, x1, y1, z1, x2, y2, z2, rsq, rpar, &
                                      s1ps2, minsep, minsepsq, res)
  end subroutine fc_metric_too_small_dist

  FC_PURE_HD function fc_metric_too_large_dist_raw(metric, normLsq, x1, y1, z1, x2, y2, z2, rsq, rpar, &
                                                   s1ps2, fullmaxsep, fullmaxsepsq) result(res)
    integer, intent(in) :: metric
    real(dp), intent(in) :: normLsq, x1, y1, z1, x2, y2, z2, rsq, rpar, s1ps2, fullmaxsep, fullmaxsepsq
    logical :: res
    real(dp) :: twoL, tmp, d3, r1, r2, rp_loc

    if (metric == FC_RPERP) then
      if (rsq < normLsq) then
        res = .true.
        return
      end if
      twoL = 2.0_dp * fc_sqrt(normLsq)
      tmp = fullmaxsep * (1.0_dp + s1ps2 / twoL) + s1ps2
      res = (rsq > tmp * tmp)
    else if (metric == FC_OLDRPERP) then
      rp_loc = rpar
      if (rp_loc == 0.0_dp) then
        r1 = fc_sqrt(x1*x1 + y1*y1 + z1*z1)
        r2 = fc_sqrt(x2*x2 + y2*y2 + z2*z2)
        rp_loc = r2 - r1
      end if
      d3 = fc_sqrt(rp_loc*rp_loc + rsq)
      res = (rsq - 2.0_dp * (d3 + abs(rp_loc)) * s1ps2 > fullmaxsepsq)
    else
      res = .true.
    end if
  end function fc_metric_too_large_dist_raw

  FC_PURE_HD function fc_metric_too_large_dist(ctx, x1, y1, z1, x2, y2, z2, rsq, rpar, &
                                               s1ps2, fullmaxsep, fullmaxsepsq) result(res)
    type(fc_metric_ctx_t), intent(in) :: ctx
    real(dp), intent(in) :: x1, y1, z1, x2, y2, z2, rsq, rpar, s1ps2, fullmaxsep, fullmaxsepsq
    logical :: res
    res = fc_metric_too_large_dist_raw(ctx%metric, ctx%normLsq, x1, y1, z1, x2, y2, z2, rsq, rpar, &
                                       s1ps2, fullmaxsep, fullmaxsepsq)
  end function fc_metric_too_large_dist

end module fc_metric
