! 3-point configuration, accumulators, and fast LogMultipole O(N^2) traversal.
! Ported from reference/TreeCorr-5.1.4/src/Corr3.cpp & include/MultipoleScratch.h
! Copyright (c) 2003-2024 by Mike Jarvis (TreeCorr LICENSE)
module fc_multipole
  !$ use omp_lib
  use fc_kinds, only: dp, i32, i64, FC_PI, FC_FLAT, FC_THREED, FC_SPHERE, &
                      FC_NDATA, FC_KDATA, FC_ZDATA, FC_GDATA, &
                      FC_LOG, FC_LOGRUV, FC_LOGSAS, FC_LOGMULTIPOLE, &
                      fc_fix_upstream_quirks
  use fc_math, only: fc_sqrt, fc_ln, fc_cos
  use fc_tree, only: fc_field_t
  use fc_field, only: fc_field_build_cells, fc_field_build_sumsq
  use fc_metric, only: fc_metric_ctx_t, fc_metric_distsq, fc_metric_displacement, &
                       fc_metric_is_rpar_outside, fc_metric_is_rpar_inside, &
                       fc_metric_too_small_dist, fc_metric_too_large_dist
  use fc_bintype, only: fc_bin_effective_bsq, fc_bin_too_small_dist, fc_bin_too_large_dist, &
                        fc_bin_is_rsq_in_range, fc_bin_calculate_k, fc_bin_single_bin, &
                        fc_bin3_ntot
  use fc_split, only: fc_calc_split_sq
  use fc_project, only: fc_expiphi, fc_project_one, fc_project_with_sq, fc_both_complex_prod
  implicit none

  integer(i64), save :: fc_mp_k_clamp_count = 0_i64

  type :: fc_corr3_cfg_t
    integer(i32) :: bin_type = FC_LOGSAS
    integer(i32) :: d1 = FC_NDATA
    integer(i32) :: d2 = FC_NDATA
    integer(i32) :: d3 = FC_NDATA
    real(dp) :: minsep = 0.0_dp, maxsep = 0.0_dp
    integer(i32) :: nbins = 0_i32
    real(dp) :: binsize = 0.0_dp, b = 0.0_dp, a = 0.0_dp
    real(dp) :: minu = 0.0_dp, maxu = 0.0_dp
    integer(i32) :: nubins = 0_i32
    real(dp) :: ubinsize = 0.0_dp, bu = 0.0_dp
    real(dp) :: minv = 0.0_dp, maxv = 0.0_dp
    integer(i32) :: nvbins = 0_i32
    real(dp) :: vbinsize = 0.0_dp, bv = 0.0_dp
    real(dp) :: minrpar = -huge(0.0_dp), maxrpar = huge(0.0_dp)
    real(dp) :: xp = 0.0_dp, yp = 0.0_dp, zp = 0.0_dp
    ! Derived
    real(dp) :: logminsep = 0.0_dp, halfminsep = 0.0_dp
    real(dp) :: minsepsq = 0.0_dp, maxsepsq = 0.0_dp
    real(dp) :: minusq = 0.0_dp, maxusq = 0.0_dp
    real(dp) :: minvsq = 0.0_dp, maxvsq = 0.0_dp
    real(dp) :: bsq = 0.0_dp, asq = 0.0_dp, busq = 0.0_dp, bvsq = 0.0_dp
    integer(i32) :: ntot = 0_i32
    logical :: nontrivial_rpar = .false.
    integer(i32) :: algo = 0_i32
    integer(i32) :: direct_algo = 0_i32
    integer(i32) :: ztype = 0_i32
    integer(i32) :: n_zeta = 0_i32
  end type fc_corr3_cfg_t

  type :: fc_corr3_accum_t
    integer(i32) :: ntot = 0_i32
    integer(i32) :: n_zeta = 0_i32
    logical :: has_weight_im = .false.
    real(dp), allocatable :: zeta(:,:)   ! (ntot, n_zeta)
    real(dp), allocatable :: meand1(:), meanlogd1(:)
    real(dp), allocatable :: meand2(:), meanlogd2(:)
    real(dp), allocatable :: meand3(:), meanlogd3(:)
    real(dp), allocatable :: meanu(:), meanv(:)
    real(dp), allocatable :: weight(:), weight_im(:), ntri(:)
  end type fc_corr3_accum_t

  type :: fc_mp_scratch_t
    integer(i32) :: dtype = FC_NDATA
    integer(i32) :: nbins = 0_i32
    integer(i32) :: maxn = 0_i32
    integer(i32) :: buffer = 0_i32
    integer(i32) :: wbuffer = 0_i32
    logical :: ww = .false.
    complex(dp), allocatable :: Wn(:,:)      ! (0:maxn+wbuffer, 0:nbins-1)
    complex(dp), allocatable :: Gn(:,:)      ! (0:maxn+buffer, 0:nbins-1) for K; (-(maxn+buffer):maxn+buffer, 0:nbins-1) for G
    real(dp), allocatable :: npairs(:)       ! (0:nbins-1)
    real(dp), allocatable :: sumw(:), sumwr(:), sumwlogr(:)
    real(dp), allocatable :: sumww(:), sumwwr(:), sumwwlogr(:)
    complex(dp), allocatable :: sumwwzz(:)
    complex(dp), allocatable :: sumwwkk(:)
    complex(dp), allocatable :: sumwwgg0(:), sumwwgg1(:), sumwwgg2(:)
  end type fc_mp_scratch_t

contains

  function fc_get_mp_k_clamp_count() result(cnt)
    integer(i64) :: cnt
    cnt = fc_mp_k_clamp_count
  end function fc_get_mp_k_clamp_count

  subroutine fc_reset_mp_k_clamp_count()
    fc_mp_k_clamp_count = 0_i64
  end subroutine fc_reset_mp_k_clamp_count

  subroutine fc_corr3_cfg_init(cfg, bin_type, d1, d2, d3, &
      minsep, maxsep, nbins, binsize, b, a, &
      minu, maxu, nubins, ubinsize, bu, &
      minv, maxv, nvbins, vbinsize, bv, &
      minrpar, maxrpar, xp, yp, zp)
    type(fc_corr3_cfg_t), intent(out) :: cfg
    integer(i32), intent(in) :: bin_type, d1, d2, d3, nbins, nubins, nvbins
    real(dp), intent(in) :: minsep, maxsep, binsize, b, a
    real(dp), intent(in) :: minu, maxu, ubinsize, bu
    real(dp), intent(in) :: minv, maxv, vbinsize, bv
    real(dp), intent(in) :: minrpar, maxrpar, xp, yp, zp
    integer(i32) :: nreal

    cfg%bin_type = bin_type
    cfg%d1 = d1; cfg%d2 = d2; cfg%d3 = d3
    cfg%minsep = minsep; cfg%maxsep = maxsep; cfg%nbins = nbins
    cfg%binsize = binsize; cfg%b = b; cfg%a = a
    cfg%minu = minu; cfg%maxu = maxu; cfg%nubins = nubins
    cfg%ubinsize = ubinsize; cfg%bu = bu
    cfg%minv = minv; cfg%maxv = maxv; cfg%nvbins = nvbins
    cfg%vbinsize = vbinsize; cfg%bv = bv
    cfg%minrpar = minrpar; cfg%maxrpar = maxrpar
    cfg%xp = xp; cfg%yp = yp; cfg%zp = zp

    cfg%ntot = fc_bin3_ntot(bin_type, nbins, nubins, nvbins)

    if (bin_type == FC_LOGSAS) then
      if (cfg%minu < 0.0_dp .and. cfg%maxu > 0.0_dp) then
        cfg%maxv = 1.0_dp
      else
        cfg%maxv = max(fc_cos(cfg%minu), fc_cos(cfg%maxu))
      end if
      if (cfg%minu < FC_PI .and. cfg%maxu > FC_PI) then
        cfg%minv = -1.0_dp
      else
        cfg%minv = min(fc_cos(cfg%minu), fc_cos(cfg%maxu))
      end if
    else if (bin_type == FC_LOGMULTIPOLE) then
      cfg%nvbins = cfg%nbins * (2_i32 * cfg%nubins + 1_i32)
    end if

    if (minsep > 0.0_dp) then
      cfg%logminsep = fc_ln(minsep)
    else
      cfg%logminsep = 0.0_dp
    end if
    cfg%halfminsep = 0.5_dp * minsep
    cfg%bsq = b * b; cfg%asq = a * a
    cfg%busq = bu * bu; cfg%bvsq = bv * bv
    cfg%minsepsq = minsep * minsep
    cfg%maxsepsq = maxsep * maxsep
    cfg%minusq = minu * minu
    cfg%maxusq = maxu * maxu
    cfg%minvsq = cfg%minv * cfg%minv
    cfg%maxvsq = cfg%maxv * cfg%maxv
    if (bin_type == FC_LOGSAS) then
      if (cfg%minv < 0.0_dp) cfg%minvsq = -cfg%minvsq
      if (cfg%maxv < 0.0_dp) cfg%maxvsq = -cfg%maxvsq
    end if
    cfg%nontrivial_rpar = (minrpar /= -huge(0.0_dp) .or. maxrpar /= huge(0.0_dp))

    ! TripleTraits<D1,D2,D3>::algo (Corr3.cpp:1840)
    if (d1 == FC_NDATA) then
      if (d2 == FC_NDATA .and. d3 == FC_NDATA) then
        cfg%algo = 0_i32
      else if (d2 < FC_ZDATA .and. d3 < FC_ZDATA) then
        cfg%algo = 1_i32
      else if (d2 >= FC_ZDATA .and. d3 >= FC_ZDATA) then
        cfg%algo = 2_i32
      else
        cfg%algo = 3_i32
      end if
    else if (d1 == FC_KDATA) then
      if (d2 < FC_ZDATA .and. d3 < FC_ZDATA) then
        cfg%algo = 1_i32
      else if (d2 >= FC_ZDATA .and. d3 >= FC_ZDATA) then
        cfg%algo = 2_i32
      else
        cfg%algo = 3_i32
      end if
    else
      if (d2 < FC_ZDATA .and. d3 < FC_ZDATA) then
        cfg%algo = 4_i32
      else if (d2 >= FC_ZDATA .and. d3 >= FC_ZDATA) then
        cfg%algo = 5_i32
      else
        cfg%algo = 6_i32
      end if
    end if

    if (cfg%algo == 3_i32 .and. d2 > FC_KDATA) then
      cfg%direct_algo = 13_i32
    else if (cfg%algo == 6_i32 .and. d2 > FC_KDATA) then
      cfg%direct_algo = 16_i32
    else
      cfg%direct_algo = cfg%algo
    end if

    ! ZetaData<Z> (Corr3.h:617)
    nreal = 0_i32
    if (d1 <= FC_KDATA) nreal = nreal + 1_i32
    if (d2 <= FC_KDATA) nreal = nreal + 1_i32
    if (d3 <= FC_KDATA) nreal = nreal + 1_i32
    if (d1 == FC_NDATA .and. d2 == FC_NDATA .and. d3 == FC_NDATA) then
      cfg%ztype = 0_i32
      cfg%n_zeta = 0_i32
    else if (nreal == 3_i32) then
      cfg%ztype = 1_i32
      if (bin_type == FC_LOGMULTIPOLE) then
        cfg%n_zeta = 2_i32
      else
        cfg%n_zeta = 1_i32
      end if
    else if (nreal == 2_i32) then
      cfg%ztype = 2_i32
      cfg%n_zeta = 2_i32
    else if (nreal == 1_i32) then
      cfg%ztype = 3_i32
      cfg%n_zeta = 4_i32
    else
      cfg%ztype = 4_i32
      cfg%n_zeta = 8_i32
    end if
  end subroutine fc_corr3_cfg_init

  function fc_corr3_make_metric_ctx(cfg, coord, metric) result(ctx)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    integer(i32), intent(in) :: coord, metric
    type(fc_metric_ctx_t) :: ctx

    ctx%metric = metric
    ctx%coord = coord
    ctx%has_rpar = cfg%nontrivial_rpar .and. (coord == FC_THREED)
    ctx%minrpar = cfg%minrpar
    ctx%maxrpar = cfg%maxrpar
    ctx%xp = cfg%xp; ctx%yp = cfg%yp; ctx%zp = cfg%zp
    ctx%normLsq = 0.0_dp
  end function fc_corr3_make_metric_ctx

  subroutine fc_corr3_accum_alloc(acc, ntot, n_zeta, has_weight_im)
    type(fc_corr3_accum_t), intent(out) :: acc
    integer(i32), intent(in) :: ntot, n_zeta
    logical, intent(in) :: has_weight_im

    acc%ntot = ntot
    acc%n_zeta = n_zeta
    acc%has_weight_im = has_weight_im
    if (n_zeta > 0_i32) then
      allocate(acc%zeta(ntot, n_zeta))
      acc%zeta = 0.0_dp
    end if
    allocate(acc%meand1(ntot), acc%meanlogd1(ntot))
    allocate(acc%meand2(ntot), acc%meanlogd2(ntot))
    allocate(acc%meand3(ntot), acc%meanlogd3(ntot))
    allocate(acc%meanu(ntot), acc%meanv(ntot))
    allocate(acc%weight(ntot), acc%ntri(ntot))
    acc%meand1 = 0.0_dp; acc%meanlogd1 = 0.0_dp
    acc%meand2 = 0.0_dp; acc%meanlogd2 = 0.0_dp
    acc%meand3 = 0.0_dp; acc%meanlogd3 = 0.0_dp
    acc%meanu = 0.0_dp; acc%meanv = 0.0_dp
    acc%weight = 0.0_dp; acc%ntri = 0.0_dp
    if (has_weight_im) then
      allocate(acc%weight_im(ntot))
      acc%weight_im = 0.0_dp
    end if
  end subroutine fc_corr3_accum_alloc

  subroutine fc_corr3_accum_destroy(acc)
    type(fc_corr3_accum_t), intent(inout) :: acc
    if (allocated(acc%zeta)) deallocate(acc%zeta)
    if (allocated(acc%meand1)) deallocate(acc%meand1)
    if (allocated(acc%meanlogd1)) deallocate(acc%meanlogd1)
    if (allocated(acc%meand2)) deallocate(acc%meand2)
    if (allocated(acc%meanlogd2)) deallocate(acc%meanlogd2)
    if (allocated(acc%meand3)) deallocate(acc%meand3)
    if (allocated(acc%meanlogd3)) deallocate(acc%meanlogd3)
    if (allocated(acc%meanu)) deallocate(acc%meanu)
    if (allocated(acc%meanv)) deallocate(acc%meanv)
    if (allocated(acc%weight)) deallocate(acc%weight)
    if (allocated(acc%weight_im)) deallocate(acc%weight_im)
    if (allocated(acc%ntri)) deallocate(acc%ntri)
  end subroutine fc_corr3_accum_destroy

  subroutine fc_corr3_accum_add(dst, src)
    type(fc_corr3_accum_t), intent(inout) :: dst
    type(fc_corr3_accum_t), intent(in) :: src
    if (dst%n_zeta > 0_i32) dst%zeta = dst%zeta + src%zeta
    dst%meand1 = dst%meand1 + src%meand1
    dst%meanlogd1 = dst%meanlogd1 + src%meanlogd1
    dst%meand2 = dst%meand2 + src%meand2
    dst%meanlogd2 = dst%meanlogd2 + src%meanlogd2
    dst%meand3 = dst%meand3 + src%meand3
    dst%meanlogd3 = dst%meanlogd3 + src%meanlogd3
    dst%meanu = dst%meanu + src%meanu
    dst%meanv = dst%meanv + src%meanv
    dst%weight = dst%weight + src%weight
    if (dst%has_weight_im) dst%weight_im = dst%weight_im + src%weight_im
    dst%ntri = dst%ntri + src%ntri
  end subroutine fc_corr3_accum_add

  ! ------------------------------------------------------------------
  ! MultipoleScratch allocation / clear / copy / lookup helpers
  ! ------------------------------------------------------------------

  subroutine mp_init(mp, dtype, nbins, maxn, use_ww, buffer)
    type(fc_mp_scratch_t), intent(out) :: mp
    integer(i32), intent(in) :: dtype, nbins, maxn, buffer
    logical, intent(in) :: use_ww

    mp%dtype = dtype
    mp%nbins = nbins
    mp%maxn = maxn
    mp%ww = use_ww
    mp%buffer = buffer
    if (dtype == FC_NDATA) then
      mp%wbuffer = buffer
    else
      mp%wbuffer = 0_i32
    end if

    allocate(mp%Wn(0:maxn + mp%wbuffer, 0:nbins - 1))
    allocate(mp%npairs(0:nbins - 1))
    allocate(mp%sumw(0:nbins - 1), mp%sumwr(0:nbins - 1), mp%sumwlogr(0:nbins - 1))
    if (use_ww) then
      allocate(mp%sumww(0:nbins - 1), mp%sumwwr(0:nbins - 1), mp%sumwwlogr(0:nbins - 1))
    end if

    if (dtype == FC_NDATA) then
      if (use_ww .and. mp%wbuffer > 0_i32) then
        allocate(mp%sumwwzz(0:nbins - 1))
      end if
    else if (dtype == FC_KDATA) then
      allocate(mp%Gn(0:maxn + buffer, 0:nbins - 1))
      if (use_ww) then
        allocate(mp%sumwwkk(0:nbins - 1))
      end if
    else
      allocate(mp%Gn(-(maxn + buffer):(maxn + buffer), 0:nbins - 1))
      if (use_ww) then
        allocate(mp%sumwwgg0(0:nbins - 1), mp%sumwwgg1(0:nbins - 1), mp%sumwwgg2(0:nbins - 1))
      end if
    end if
    call mp_clear(mp)
  end subroutine mp_init

  subroutine mp_clear(mp)
    type(fc_mp_scratch_t), intent(inout) :: mp
    mp%Wn = (0.0_dp, 0.0_dp)
    mp%npairs = 0.0_dp
    mp%sumw = 0.0_dp; mp%sumwr = 0.0_dp; mp%sumwlogr = 0.0_dp
    if (mp%ww) then
      mp%sumww = 0.0_dp; mp%sumwwr = 0.0_dp; mp%sumwwlogr = 0.0_dp
    end if
    if (allocated(mp%Gn)) mp%Gn = (0.0_dp, 0.0_dp)
    if (allocated(mp%sumwwzz)) mp%sumwwzz = (0.0_dp, 0.0_dp)
    if (allocated(mp%sumwwkk)) mp%sumwwkk = (0.0_dp, 0.0_dp)
    if (allocated(mp%sumwwgg0)) then
      mp%sumwwgg0 = (0.0_dp, 0.0_dp)
      mp%sumwwgg1 = (0.0_dp, 0.0_dp)
      mp%sumwwgg2 = (0.0_dp, 0.0_dp)
    end if
  end subroutine mp_clear

  subroutine mp_copy(dst, src)
    type(fc_mp_scratch_t), intent(out) :: dst
    type(fc_mp_scratch_t), intent(in) :: src

    dst%dtype = src%dtype
    dst%nbins = src%nbins
    dst%maxn = src%maxn
    dst%buffer = src%buffer
    dst%wbuffer = src%wbuffer
    dst%ww = src%ww
    allocate(dst%Wn(0:src%maxn + src%wbuffer, 0:src%nbins - 1))
    dst%Wn = src%Wn
    allocate(dst%npairs(0:src%nbins - 1))
    dst%npairs = src%npairs
    allocate(dst%sumw(0:src%nbins - 1), dst%sumwr(0:src%nbins - 1), dst%sumwlogr(0:src%nbins - 1))
    dst%sumw = src%sumw; dst%sumwr = src%sumwr; dst%sumwlogr = src%sumwlogr
    if (src%ww) then
      allocate(dst%sumww(0:src%nbins - 1), dst%sumwwr(0:src%nbins - 1), dst%sumwwlogr(0:src%nbins - 1))
      dst%sumww = src%sumww; dst%sumwwr = src%sumwwr; dst%sumwwlogr = src%sumwwlogr
    end if
    if (allocated(src%Gn)) then
      allocate(dst%Gn(lbound(src%Gn, 1):ubound(src%Gn, 1), 0:src%nbins - 1))
      dst%Gn = src%Gn
    end if
    if (allocated(src%sumwwzz)) then
      allocate(dst%sumwwzz(0:src%nbins - 1)); dst%sumwwzz = src%sumwwzz
    end if
    if (allocated(src%sumwwkk)) then
      allocate(dst%sumwwkk(0:src%nbins - 1)); dst%sumwwkk = src%sumwwkk
    end if
    if (allocated(src%sumwwgg0)) then
      allocate(dst%sumwwgg0(0:src%nbins - 1), dst%sumwwgg1(0:src%nbins - 1), dst%sumwwgg2(0:src%nbins - 1))
      dst%sumwwgg0 = src%sumwwgg0; dst%sumwwgg1 = src%sumwwgg1; dst%sumwwgg2 = src%sumwwgg2
    end if
  end subroutine mp_copy

  subroutine mp_destroy(mp)
    type(fc_mp_scratch_t), intent(inout) :: mp
    if (allocated(mp%Wn)) deallocate(mp%Wn)
    if (allocated(mp%Gn)) deallocate(mp%Gn)
    if (allocated(mp%npairs)) deallocate(mp%npairs)
    if (allocated(mp%sumw)) deallocate(mp%sumw)
    if (allocated(mp%sumwr)) deallocate(mp%sumwr)
    if (allocated(mp%sumwlogr)) deallocate(mp%sumwlogr)
    if (allocated(mp%sumww)) deallocate(mp%sumww)
    if (allocated(mp%sumwwr)) deallocate(mp%sumwwr)
    if (allocated(mp%sumwwlogr)) deallocate(mp%sumwwlogr)
    if (allocated(mp%sumwwzz)) deallocate(mp%sumwwzz)
    if (allocated(mp%sumwwkk)) deallocate(mp%sumwwkk)
    if (allocated(mp%sumwwgg0)) deallocate(mp%sumwwgg0)
    if (allocated(mp%sumwwgg1)) deallocate(mp%sumwwgg1)
    if (allocated(mp%sumwwgg2)) deallocate(mp%sumwwgg2)
  end subroutine mp_destroy

  pure function mp_get_gn(mp, k, n) result(val)
    type(fc_mp_scratch_t), intent(in) :: mp
    integer(i32), intent(in) :: k, n
    complex(dp) :: val
    if (mp%dtype == FC_NDATA) then
      if (n >= 0_i32) then
        val = mp%Wn(n, k)
      else
        val = conjg(mp%Wn(-n, k))
      end if
    else if (mp%dtype == FC_KDATA) then
      if (n >= 0_i32) then
        val = mp%Gn(n, k)
      else
        val = conjg(mp%Gn(-n, k))
      end if
    else
      val = mp%Gn(n, k)
    end if
  end function mp_get_gn

  pure function mp_corr0r(mp, k) result(val)
    type(fc_mp_scratch_t), intent(in) :: mp
    integer(i32), intent(in) :: k
    real(dp) :: val
    if (mp%dtype == FC_NDATA) then
      val = mp%sumww(k)
    else if (mp%dtype == FC_KDATA) then
      val = real(mp%sumwwkk(k), dp)
    else
      val = real(mp%sumwwgg0(k), dp)
    end if
  end function mp_corr0r

  pure function mp_corr0(mp, k) result(val)
    type(fc_mp_scratch_t), intent(in) :: mp
    integer(i32), intent(in) :: k
    complex(dp) :: val
    if (mp%dtype == FC_NDATA) then
      if (mp%wbuffer > 0_i32) then
        val = mp%sumwwzz(k)
      else
        val = cmplx(mp%sumww(k), 0.0_dp, dp)
      end if
    else if (mp%dtype == FC_KDATA) then
      val = mp%sumwwkk(k)
    else
      val = mp%sumwwgg0(k)
    end if
  end function mp_corr0

  pure function get_cell_wk(f, u) result(val)
    type(fc_field_t), intent(in) :: f
    integer(i64), intent(in) :: u
    real(dp) :: val
    if (f%dtype == FC_NDATA) then
      val = real(f%cw(u), dp)
    else
      val = real(f%cwk(u), dp)
    end if
  end function get_cell_wk

  pure function get_cell_z(f, u) result(val)
    type(fc_field_t), intent(in) :: f
    integer(i64), intent(in) :: u
    real(dp) :: val
    if (f%coord == FC_FLAT) then
      val = 0.0_dp
    else
      val = f%cz(u)
    end if
  end function get_cell_z

  ! ------------------------------------------------------------------
  ! calculateGn (Corr3.cpp:1686-1832)
  ! ------------------------------------------------------------------

  subroutine mp_calculate_gn(f1, u1, f2, u2, coord, dx12, dy12, dz12, r, logr, k, mp)
    type(fc_field_t), intent(in) :: f1, f2
    integer(i64), intent(in) :: u1, u2
    integer(i32), intent(in) :: coord, k
    real(dp), intent(in) :: dx12, dy12, dz12, r, logr
    type(fc_mp_scratch_t), intent(inout) :: mp

    real(dp) :: n2, w2, wsq, wk2, zr, zi, wgr, wgi, wgsqr, wgsqi, abswgsq, z1, z2
    complex(dp) :: z, zc, zsq, wzt, wkzt, wg, wgzt, ww_c
    integer(i32) :: n

    n2 = real(f2%cn(u2), dp)
    w2 = real(f2%cw(u2), dp)
    z1 = get_cell_z(f1, u1); z2 = get_cell_z(f2, u2)
    mp%npairs(k) = mp%npairs(k) + n2
    mp%sumw(k) = mp%sumw(k) + w2
    mp%sumwr(k) = mp%sumwr(k) + w2 * r
    mp%sumwlogr(k) = mp%sumwlogr(k) + w2 * logr
    if (mp%ww) then
      wsq = f2%csumwsq(u2)
      mp%sumww(k) = mp%sumww(k) + wsq
      mp%sumwwr(k) = mp%sumwwr(k) + wsq * r
      mp%sumwwlogr(k) = mp%sumwwlogr(k) + wsq * logr
    end if

    call fc_expiphi(coord, f1%cx(u1), f1%cy(u1), z1, &
                    f2%cx(u2), f2%cy(u2), z2, r, dx12, dy12, dz12, zr, zi)
    z = cmplx(zr, zi, dp)

    if (mp%dtype == FC_NDATA) then
      if (mp%ww .and. mp%wbuffer > 0_i32) then
        ww_c = cmplx(f2%csumwsq(u2), 0.0_dp, dp) * conjg(z * z)
        mp%sumwwzz(k) = mp%sumwwzz(k) + ww_c
      end if
      mp%Wn(0, k) = mp%Wn(0, k) + cmplx(w2, 0.0_dp, dp)
      wzt = cmplx(w2, 0.0_dp, dp)
      do n = 1_i32, mp%maxn + mp%wbuffer
        wzt = wzt * z
        mp%Wn(n, k) = mp%Wn(n, k) + wzt
      end do

    else if (mp%dtype == FC_KDATA) then
      wk2 = real(f2%cwk(u2), dp)
      if (mp%ww) then
        ww_c = cmplx(f2%csumwksq(u2), 0.0_dp, dp)
        if (mp%buffer > 0_i32) then
          ww_c = ww_c * conjg(z * z)
        end if
        mp%sumwwkk(k) = mp%sumwwkk(k) + ww_c
      end if
      mp%Wn(0, k) = mp%Wn(0, k) + cmplx(w2, 0.0_dp, dp)
      mp%Gn(0, k) = mp%Gn(0, k) + cmplx(wk2, 0.0_dp, dp)
      wzt = cmplx(w2, 0.0_dp, dp)
      wkzt = cmplx(wk2, 0.0_dp, dp)
      do n = 1_i32, mp%maxn
        wzt = wzt * z
        wkzt = wkzt * z
        mp%Wn(n, k) = mp%Wn(n, k) + wzt
        mp%Gn(n, k) = mp%Gn(n, k) + wkzt
      end do
      do n = mp%maxn + 1_i32, mp%maxn + mp%buffer
        wkzt = wkzt * z
        mp%Gn(n, k) = mp%Gn(n, k) + wkzt
      end do

    else
      ! GData (or spin-s complex data)
      wgr = real(f2%cwz1(u2), dp); wgi = real(f2%cwz2(u2), dp)
      if (mp%ww) then
        wgsqr = f2%csumwzsq_r(u2); wgsqi = f2%csumwzsq_i(u2)
        call fc_project_with_sq(coord, mp%dtype, f1%cx(u1), f1%cy(u1), z1, &
                                f2%cx(u2), f2%cy(u2), z2, dx12, dy12, dz12, &
                                wgr, wgi, wgsqr, wgsqi)
        abswgsq = f2%csumabswzsq(u2)
        if (mp%buffer > 0_i32) then
          zsq = z * z
          mp%sumwwgg0(k) = mp%sumwwgg0(k) + cmplx(wgsqr, wgsqi, dp) * conjg(zsq)
          mp%sumwwgg1(k) = mp%sumwwgg1(k) + cmplx(wgsqr, wgsqi, dp) * zsq
          mp%sumwwgg2(k) = mp%sumwwgg2(k) + cmplx(abswgsq, 0.0_dp, dp) * conjg(zsq)
        else
          mp%sumwwgg0(k) = mp%sumwwgg0(k) + cmplx(wgsqr, wgsqi, dp)
          mp%sumwwgg2(k) = mp%sumwwgg2(k) + cmplx(abswgsq, 0.0_dp, dp)
        end if
      else
        call fc_project_one(coord, mp%dtype, f1%cx(u1), f1%cy(u1), z1, &
                            f2%cx(u2), f2%cy(u2), z2, dx12, dy12, dz12, wgr, wgi)
      end if

      mp%Wn(0, k) = mp%Wn(0, k) + cmplx(w2, 0.0_dp, dp)
      wzt = cmplx(w2, 0.0_dp, dp)
      do n = 1_i32, mp%maxn
        wzt = wzt * z
        mp%Wn(n, k) = mp%Wn(n, k) + wzt
      end do

      wg = cmplx(wgr, wgi, dp)
      mp%Gn(0, k) = mp%Gn(0, k) + wg
      wgzt = wg
      do n = 1_i32, mp%maxn + mp%buffer
        wgzt = wgzt * z
        mp%Gn(n, k) = mp%Gn(n, k) + wgzt
      end do
      wgzt = wg
      zc = conjg(z)
      do n = 1_i32, mp%maxn + mp%buffer
        wgzt = wgzt * zc
        mp%Gn(-n, k) = mp%Gn(-n, k) + wgzt
      end do
    end if
  end subroutine mp_calculate_gn

  ! ------------------------------------------------------------------
  ! splitC2Cells & splitC2CellsOrCalculateGn (Corr3.cpp:1328, 1457)
  ! ------------------------------------------------------------------

  subroutine mp_split_c2_cells(cfg, f1, u1, f2, c2list, n2, ctx, newc2, nnew)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1, f2
    integer(i64), intent(in) :: u1, n2
    integer(i64), intent(in) :: c2list(n2)
    type(fc_metric_ctx_t), intent(in) :: ctx
    integer(i64), allocatable, intent(out) :: newc2(:)
    integer(i64), intent(out) :: nnew

    type(fc_metric_ctx_t) :: ctx_loc
    real(dp) :: x1, y1, z1, z2, s1, s2, rsq, s1ps2, rpar, r, logr
    integer(i64) :: i, u2
    integer(i32) :: k
    logical :: ok, outside, too_small

    ctx_loc = ctx
    allocate(newc2(max(1_i64, 2_i64 * n2)))
    nnew = 0_i64
    x1 = f1%cx(u1); y1 = f1%cy(u1); z1 = get_cell_z(f1, u1)
    ! Quirk #8 (Corr3.cpp:1335): s1 hoisted outside loop; DistSq may mutate s1
    s1 = real(f1%csize(u1), dp)

    do i = 1_i64, n2
      u2 = c2list(i)
      if (fc_fix_upstream_quirks) s1 = real(f1%csize(u1), dp)
      s2 = real(f2%csize(u2), dp)
      z2 = get_cell_z(f2, u2)
      call fc_metric_distsq(ctx_loc, x1, y1, z1, f2%cx(u2), f2%cy(u2), z2, s1, s2, rsq)
      s1ps2 = s1 + s2

      rpar = 0.0_dp
      call fc_metric_is_rpar_outside(ctx_loc, x1, y1, z1, f2%cx(u2), f2%cy(u2), z2, s1ps2, rpar, outside)
      if (outside) cycle

      if (fc_bin_too_small_dist(FC_LOG, rsq, s1ps2, cfg%minsep, cfg%minsepsq)) then
        call fc_metric_too_small_dist(ctx_loc, x1, y1, z1, f2%cx(u2), f2%cy(u2), z2, &
                                      rsq, rpar, s1ps2, cfg%minsep, cfg%minsepsq, too_small)
        if (too_small) cycle
      end if

      if (fc_bin_too_large_dist(FC_LOG, rsq, s1ps2, cfg%maxsep, cfg%maxsepsq)) then
        if (fc_metric_too_large_dist(ctx_loc, x1, y1, z1, f2%cx(u2), f2%cy(u2), z2, &
                                     rsq, rpar, s1ps2, cfg%maxsep, cfg%maxsepsq)) cycle
      end if

      k = -1_i32; r = 0.0_dp; logr = 0.0_dp
      call fc_bin_single_bin(FC_LOG, rsq, s1ps2, x1, y1, f2%cx(u2), f2%cy(u2), &
                             cfg%binsize, cfg%b, cfg%bsq, cfg%a, cfg%asq, &
                             cfg%minsep, cfg%maxsep, cfg%logminsep, &
                             fc_fix_upstream_quirks, k, r, logr, ok)
      if ((.not. ok) .and. s2 > s1) then
        nnew = nnew + 1_i64; newc2(nnew) = f2%cleft(u2)
        nnew = nnew + 1_i64; newc2(nnew) = f2%cright(u2)
      else
        nnew = nnew + 1_i64; newc2(nnew) = u2
      end if
    end do
  end subroutine mp_split_c2_cells

  subroutine mp_split_c2_or_gn(cfg, f1, u1, f2, c2list, n2, ctx, newc2, nnew, &
                               anysplit1, mp, prev_max_r, max_rem_r)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1, f2
    integer(i64), intent(in) :: u1, n2
    integer(i64), intent(in) :: c2list(n2)
    type(fc_metric_ctx_t), intent(in) :: ctx
    integer(i64), allocatable, intent(out) :: newc2(:)
    integer(i64), intent(out) :: nnew
    logical, intent(inout) :: anysplit1
    type(fc_mp_scratch_t), intent(inout) :: mp
    real(dp), intent(in) :: prev_max_r
    real(dp), intent(out) :: max_rem_r

    type(fc_metric_ctx_t) :: ctx_loc
    real(dp) :: x1, y1, z1, z2, s1, s2, rsq, s1ps2, rpar, r, logr, rtot, bsq_eff, thresh1
    real(dp) :: dx12, dy12, dz12
    integer(i64) :: i, u2
    integer(i32) :: k
    logical :: ok, split1, split2, outside, too_small

    ctx_loc = ctx
    allocate(newc2(max(1_i64, 2_i64 * n2)))
    nnew = 0_i64
    max_rem_r = 0.0_dp
    x1 = f1%cx(u1); y1 = f1%cy(u1); z1 = get_cell_z(f1, u1)
    ! Quirk #8 (Corr3.cpp:1466): s1 hoisted outside loop; DistSq may mutate s1
    s1 = real(f1%csize(u1), dp)
    thresh1 = (1.0_dp - cfg%binsize) * prev_max_r

    do i = 1_i64, n2
      u2 = c2list(i)
      if (fc_fix_upstream_quirks) s1 = real(f1%csize(u1), dp)
      s2 = real(f2%csize(u2), dp)
      z2 = get_cell_z(f2, u2)
      call fc_metric_distsq(ctx_loc, x1, y1, z1, f2%cx(u2), f2%cy(u2), z2, s1, s2, rsq)
      s1ps2 = s1 + s2

      rpar = 0.0_dp
      call fc_metric_is_rpar_outside(ctx_loc, x1, y1, z1, f2%cx(u2), f2%cy(u2), z2, s1ps2, rpar, outside)
      if (outside) cycle

      if (fc_bin_too_small_dist(FC_LOG, rsq, s1ps2, cfg%minsep, cfg%minsepsq)) then
        call fc_metric_too_small_dist(ctx_loc, x1, y1, z1, f2%cx(u2), f2%cy(u2), z2, &
                                      rsq, rpar, s1ps2, cfg%minsep, cfg%minsepsq, too_small)
        if (too_small) cycle
      end if

      if (fc_bin_too_large_dist(FC_LOG, rsq, s1ps2, cfg%maxsep, cfg%maxsepsq)) then
        if (fc_metric_too_large_dist(ctx_loc, x1, y1, z1, f2%cx(u2), f2%cy(u2), z2, &
                                     rsq, rpar, s1ps2, cfg%maxsep, cfg%maxsepsq)) cycle
      end if

      k = -1_i32
      r = fc_sqrt(rsq)
      logr = 0.0_dp
      ok = .false.
      if (fc_metric_is_rpar_inside(ctx_loc, x1, y1, z1, f2%cx(u2), f2%cy(u2), z2, s1ps2, rpar)) then
        call fc_bin_single_bin(FC_LOG, rsq, s1ps2, x1, y1, f2%cx(u2), f2%cy(u2), &
                               cfg%binsize, cfg%b, cfg%bsq, cfg%a, cfg%asq, &
                               cfg%minsep, cfg%maxsep, cfg%logminsep, &
                               fc_fix_upstream_quirks, k, r, logr, ok)
      end if

      if (ok) then
        if (fc_bin_is_rsq_in_range(FC_LOG, rsq, x1, y1, f2%cx(u2), f2%cy(u2), &
                                   cfg%minsepsq, cfg%maxsep, cfg%maxsepsq)) then
          if (k < 0_i32) then
            logr = fc_ln(r)
            k = fc_bin_calculate_k(FC_LOG, x1, y1, f2%cx(u2), f2%cy(u2), r, logr, &
                                   cfg%binsize, cfg%minsep, cfg%maxsep, cfg%logminsep)
          end if
          ! Quirk #6: clamp k into [0, nbins-1] and record if clamped
          if (k < 0_i32) then
            k = 0_i32
            !$omp atomic update
            fc_mp_k_clamp_count = fc_mp_k_clamp_count + 1_i64
          else if (k >= cfg%nbins) then
            k = cfg%nbins - 1_i32
            !$omp atomic update
            fc_mp_k_clamp_count = fc_mp_k_clamp_count + 1_i64
          end if
          call fc_metric_displacement(ctx, x1, y1, z1, f2%cx(u2), f2%cy(u2), z2, &
                                      dx12, dy12, dz12)
          call mp_calculate_gn(f1, u1, f2, u2, ctx%coord, dx12, dy12, dz12, r, logr, k, mp)
        end if
        cycle
      end if

      rtot = r + s1ps2
      if (rtot > max_rem_r) max_rem_r = rtot

      split1 = .false.; split2 = .false.
      bsq_eff = fc_bin_effective_bsq(FC_LOG, rsq, cfg%bsq, cfg%asq)
      call fc_calc_split_sq(split1, split2, s1, s2, s1ps2, bsq_eff)
      if (split1 .and. rtot > thresh1) anysplit1 = .true.

      if (split2) then
        nnew = nnew + 1_i64; newc2(nnew) = f2%cleft(u2)
        nnew = nnew + 1_i64; newc2(nnew) = f2%cright(u2)
      else
        nnew = nnew + 1_i64; newc2(nnew) = u2
      end if
    end do
  end subroutine mp_split_c2_or_gn

  ! ------------------------------------------------------------------
  ! calculateZeta — single-mp (auto & cross12 ordered=1) (Corr3.cpp:1866)
  ! ------------------------------------------------------------------

  subroutine mp_calculate_zeta_1(cfg, f1, u1, mp, kstart, mink_zeta, quick, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1
    integer(i64), intent(in) :: u1
    integer(i32), intent(in) :: kstart, mink_zeta
    type(fc_mp_scratch_t), intent(in) :: mp
    logical, intent(in) :: quick
    type(fc_corr3_accum_t), intent(inout) :: acc

    real(dp) :: w1, n1, wk1, nnn, ww12, ww13, wwwd2, wwwlogd2, wwwd3, wwwlogd3, www_r, wwwk_r
    real(dp) :: g0r, g0i, g2r, g2i, g3r, g3i
    complex(dp) :: wg1, www, wwwk, wwwkp, wwwkm, c0, c2, gam0, gam1, gam2, gam3
    complex(dp) :: gam0p, gam1p, gam2p, gam3p, gam0m, gam1m, gam2m, gam3m
    complex(dp) :: G2p, G2m, G3p, G3m, G2pp, G2pm, G2mp, G2mm, G3pp, G3pm, G3mp, G3mm
    complex(dp) :: g1wwgg0, g1cwwgg1, g1wwgg2, g1G2m, g1cG2p, g1G2pm, g1cG2pp, g1G2mpc, g1G2mm, g1wwkk
    integer(i32) :: nbins, maxn, nnbins, step23, step32, step22
    integer(i32) :: k2, k3, n, i22, i23, i32_idx, iz22, iz23, iz32

    if (kstart >= mink_zeta) return
    w1 = real(f1%cw(u1), dp)
    nbins = cfg%nbins
    maxn = cfg%nubins
    nnbins = 2_i32 * maxn + 1_i32

    if (.not. quick) then
      n1 = real(f1%cn(u1), dp)
      do k2 = kstart, mink_zeta - 1_i32
        i22 = (k2 * nbins + k2) * nnbins + maxn + 1_i32
        acc%ntri(i22) = acc%ntri(i22) + n1 * mp%npairs(k2) * (mp%npairs(k2) - 1.0_dp)
        acc%meand2(i22) = acc%meand2(i22) + w1 * (mp%sumw(k2) * mp%sumwr(k2) - mp%sumwwr(k2))
        acc%meanlogd2(i22) = acc%meanlogd2(i22) + w1 * (mp%sumw(k2) * mp%sumwlogr(k2) - mp%sumwwlogr(k2))
        acc%meand3(i22) = acc%meand3(i22) + w1 * (mp%sumw(k2) * mp%sumwr(k2) - mp%sumwwr(k2))
        acc%meanlogd3(i22) = acc%meanlogd3(i22) + w1 * (mp%sumw(k2) * mp%sumwlogr(k2) - mp%sumwwlogr(k2))
        do k3 = k2 + 1_i32, nbins - 1_i32
          i23 = (k2 * nbins + k3) * nnbins + maxn + 1_i32
          i32_idx = (k3 * nbins + k2) * nnbins + maxn + 1_i32
          nnn = n1 * mp%npairs(k2) * mp%npairs(k3)
          acc%ntri(i23) = acc%ntri(i23) + nnn
          acc%ntri(i32_idx) = acc%ntri(i32_idx) + nnn
          ww12 = w1 * mp%sumw(k2)
          ww13 = w1 * mp%sumw(k3)
          wwwd2 = ww13 * mp%sumwr(k2)
          acc%meand2(i23) = acc%meand2(i23) + wwwd2
          acc%meand3(i32_idx) = acc%meand3(i32_idx) + wwwd2
          wwwlogd2 = ww13 * mp%sumwlogr(k2)
          acc%meanlogd2(i23) = acc%meanlogd2(i23) + wwwlogd2
          acc%meanlogd3(i32_idx) = acc%meanlogd3(i32_idx) + wwwlogd2
          wwwd3 = ww12 * mp%sumwr(k3)
          acc%meand3(i23) = acc%meand3(i23) + wwwd3
          acc%meand2(i32_idx) = acc%meand2(i32_idx) + wwwd3
          wwwlogd3 = ww12 * mp%sumwlogr(k3)
          acc%meanlogd3(i23) = acc%meanlogd3(i23) + wwwlogd3
          acc%meanlogd2(i32_idx) = acc%meanlogd2(i32_idx) + wwwlogd3
        end do
      end do
    end if

    step23 = 2_i32 * maxn + 1_i32
    step32 = nbins * step23
    step22 = step32 + step23

    ! Weight array
    iz22 = maxn + 1_i32 + kstart * step22
    do k2 = kstart, mink_zeta - 1_i32
      acc%weight(iz22) = acc%weight(iz22) + w1 * (real(mp%Wn(0, k2), dp)**2 + aimag(mp%Wn(0, k2))**2 - mp%sumww(k2))
      do n = 1_i32, maxn
        www_r = w1 * (real(mp%Wn(n, k2), dp)**2 + aimag(mp%Wn(n, k2))**2 - mp%sumww(k2))
        acc%weight(iz22 + n) = acc%weight(iz22 + n) + www_r
        acc%weight(iz22 - n) = acc%weight(iz22 - n) + www_r
      end do
      iz23 = iz22 + step23
      iz32 = iz22 + step32
      do k3 = k2 + 1_i32, nbins - 1_i32
        www = w1 * mp%Wn(0, k2) * conjg(mp%Wn(0, k3))
        acc%weight(iz23) = acc%weight(iz23) + real(www, dp)
        acc%weight_im(iz23) = acc%weight_im(iz23) + aimag(www)
        acc%weight(iz32) = acc%weight(iz32) + real(www, dp)
        acc%weight_im(iz32) = acc%weight_im(iz32) - aimag(www)
        do n = 1_i32, maxn
          www = w1 * mp%Wn(n, k2) * conjg(mp%Wn(n, k3))
          acc%weight(iz23 + n) = acc%weight(iz23 + n) + real(www, dp)
          acc%weight_im(iz23 + n) = acc%weight_im(iz23 + n) + aimag(www)
          acc%weight(iz32 + n) = acc%weight(iz32 + n) + real(www, dp)
          acc%weight_im(iz32 + n) = acc%weight_im(iz32 + n) - aimag(www)
          acc%weight(iz23 - n) = acc%weight(iz23 - n) + real(www, dp)
          acc%weight_im(iz23 - n) = acc%weight_im(iz23 - n) - aimag(www)
          acc%weight(iz32 - n) = acc%weight(iz32 - n) + real(www, dp)
          acc%weight_im(iz32 - n) = acc%weight_im(iz32 - n) + aimag(www)
        end do
        iz23 = iz23 + step23
        iz32 = iz32 + step32
      end do
      iz22 = iz22 + step22
    end do

    ! MultipoleHelper<algo>::CalculateZeta (single-mp)
    select case (cfg%algo)
    case (0_i32)
      ! NNN: nothing else
    case (1_i32)
      ! KKK, NKK, KNN, etc.
      wk1 = get_cell_wk(f1, u1)
      iz22 = maxn + 1_i32 + kstart * step22
      do k2 = kstart, mink_zeta - 1_i32
        G2p = mp_get_gn(mp, k2, 0_i32)
        acc%zeta(iz22, 1) = acc%zeta(iz22, 1) + wk1 * (real(G2p, dp)**2 + aimag(G2p)**2 - mp_corr0r(mp, k2))
        do n = 1_i32, maxn
          G2p = mp_get_gn(mp, k2, n)
          wwwk_r = wk1 * (real(G2p, dp)**2 + aimag(G2p)**2 - mp_corr0r(mp, k2))
          acc%zeta(iz22 + n, 1) = acc%zeta(iz22 + n, 1) + wwwk_r
          acc%zeta(iz22 - n, 1) = acc%zeta(iz22 - n, 1) + wwwk_r
        end do
        iz23 = iz22 + step23
        iz32 = iz22 + step32
        do k3 = k2 + 1_i32, nbins - 1_i32
          wwwk = wk1 * mp_get_gn(mp, k2, 0_i32) * mp_get_gn(mp, k3, 0_i32)
          acc%zeta(iz23, 1) = acc%zeta(iz23, 1) + real(wwwk, dp)
          acc%zeta(iz23, 2) = acc%zeta(iz23, 2) + aimag(wwwk)
          acc%zeta(iz32, 1) = acc%zeta(iz32, 1) + real(wwwk, dp)
          acc%zeta(iz32, 2) = acc%zeta(iz32, 2) - aimag(wwwk)
          do n = 1_i32, maxn
            wwwk = wk1 * mp_get_gn(mp, k2, n) * mp_get_gn(mp, k3, -n)
            acc%zeta(iz23 + n, 1) = acc%zeta(iz23 + n, 1) + real(wwwk, dp)
            acc%zeta(iz23 + n, 2) = acc%zeta(iz23 + n, 2) + aimag(wwwk)
            acc%zeta(iz32 + n, 1) = acc%zeta(iz32 + n, 1) + real(wwwk, dp)
            acc%zeta(iz32 + n, 2) = acc%zeta(iz32 + n, 2) - aimag(wwwk)
            acc%zeta(iz23 - n, 1) = acc%zeta(iz23 - n, 1) + real(wwwk, dp)
            acc%zeta(iz23 - n, 2) = acc%zeta(iz23 - n, 2) - aimag(wwwk)
            acc%zeta(iz32 - n, 1) = acc%zeta(iz32 - n, 1) + real(wwwk, dp)
            acc%zeta(iz32 - n, 2) = acc%zeta(iz32 - n, 2) + aimag(wwwk)
          end do
          iz23 = iz23 + step23
          iz32 = iz32 + step32
        end do
        iz22 = iz22 + step22
      end do

    case (2_i32)
      ! NGG, KGG (ZetaData<3>: gam0r, gam0i, gam1r, gam1i)
      wk1 = get_cell_wk(f1, u1)
      iz22 = maxn + 1_i32 + kstart * step22
      do k2 = kstart, mink_zeta - 1_i32
        c0 = wk1 * mp%sumwwgg0(k2)
        c2 = wk1 * mp%sumwwgg2(k2)
        G2p = mp%Gn(0, k2)
        call fc_both_complex_prod(wk1 * real(G2p, dp), wk1 * aimag(G2p), &
                                  real(G2p, dp), aimag(G2p), g0r, g0i, g2r, g2i)
        gam0 = cmplx(g0r, g0i, dp) - c0
        gam2 = cmplx(g2r, g2i, dp) - c2
        acc%zeta(iz22, 1) = acc%zeta(iz22, 1) + real(gam0, dp)
        acc%zeta(iz22, 2) = acc%zeta(iz22, 2) + aimag(gam0)
        acc%zeta(iz22, 3) = acc%zeta(iz22, 3) + real(gam2, dp)
        acc%zeta(iz22, 4) = acc%zeta(iz22, 4) + aimag(gam2)
        do n = 1_i32, maxn
          gam0 = wk1 * mp%Gn(n, k2) * mp%Gn(-n, k2) - c0
          gam2p = wk1 * mp%Gn(n, k2) * conjg(mp%Gn(n, k2)) - c2
          gam2m = wk1 * mp%Gn(-n, k2) * conjg(mp%Gn(-n, k2)) - c2
          acc%zeta(iz22 + n, 1) = acc%zeta(iz22 + n, 1) + real(gam0, dp)
          acc%zeta(iz22 + n, 2) = acc%zeta(iz22 + n, 2) + aimag(gam0)
          acc%zeta(iz22 + n, 3) = acc%zeta(iz22 + n, 3) + real(gam2p, dp)
          acc%zeta(iz22 + n, 4) = acc%zeta(iz22 + n, 4) + aimag(gam2p)
          acc%zeta(iz22 - n, 1) = acc%zeta(iz22 - n, 1) + real(gam0, dp)
          acc%zeta(iz22 - n, 2) = acc%zeta(iz22 - n, 2) + aimag(gam0)
          acc%zeta(iz22 - n, 3) = acc%zeta(iz22 - n, 3) + real(gam2m, dp)
          acc%zeta(iz22 - n, 4) = acc%zeta(iz22 - n, 4) + aimag(gam2m)
        end do
        iz23 = iz22 + step23
        iz32 = iz22 + step32
        do k3 = k2 + 1_i32, nbins - 1_i32
          G2p = mp%Gn(0, k2); G3p = mp%Gn(0, k3)
          call fc_both_complex_prod(wk1 * real(G3p, dp), wk1 * aimag(G3p), &
                                    real(G2p, dp), aimag(G2p), g0r, g0i, g2r, g2i)
          g3r = g2r; g3i = -g2i
          acc%zeta(iz23, 1) = acc%zeta(iz23, 1) + g0r
          acc%zeta(iz23, 2) = acc%zeta(iz23, 2) + g0i
          acc%zeta(iz23, 3) = acc%zeta(iz23, 3) + g2r
          acc%zeta(iz23, 4) = acc%zeta(iz23, 4) + g2i
          acc%zeta(iz32, 1) = acc%zeta(iz32, 1) + g0r
          acc%zeta(iz32, 2) = acc%zeta(iz32, 2) + g0i
          acc%zeta(iz32, 3) = acc%zeta(iz32, 3) + g3r
          acc%zeta(iz32, 4) = acc%zeta(iz32, 4) + g3i
          do n = 1_i32, maxn
            gam0p = wk1 * mp%Gn(n, k2) * mp%Gn(-n, k3)
            gam2p = wk1 * mp%Gn(n, k2) * conjg(mp%Gn(n, k3))
            gam3p = wk1 * conjg(mp%Gn(-n, k2)) * mp%Gn(-n, k3)
            acc%zeta(iz23 + n, 1) = acc%zeta(iz23 + n, 1) + real(gam0p, dp)
            acc%zeta(iz23 + n, 2) = acc%zeta(iz23 + n, 2) + aimag(gam0p)
            acc%zeta(iz23 + n, 3) = acc%zeta(iz23 + n, 3) + real(gam2p, dp)
            acc%zeta(iz23 + n, 4) = acc%zeta(iz23 + n, 4) + aimag(gam2p)
            acc%zeta(iz32 - n, 1) = acc%zeta(iz32 - n, 1) + real(gam0p, dp)
            acc%zeta(iz32 - n, 2) = acc%zeta(iz32 - n, 2) + aimag(gam0p)
            acc%zeta(iz32 - n, 3) = acc%zeta(iz32 - n, 3) + real(gam3p, dp)
            acc%zeta(iz32 - n, 4) = acc%zeta(iz32 - n, 4) + aimag(gam3p)

            gam0m = wk1 * mp%Gn(-n, k2) * mp%Gn(n, k3)
            gam2m = conjg(gam2p)
            gam3m = conjg(gam3p)
            acc%zeta(iz23 - n, 1) = acc%zeta(iz23 - n, 1) + real(gam0m, dp)
            acc%zeta(iz23 - n, 2) = acc%zeta(iz23 - n, 2) + aimag(gam0m)
            acc%zeta(iz23 - n, 3) = acc%zeta(iz23 - n, 3) + real(gam3m, dp)
            acc%zeta(iz23 - n, 4) = acc%zeta(iz23 - n, 4) + aimag(gam3m)
            acc%zeta(iz32 + n, 1) = acc%zeta(iz32 + n, 1) + real(gam0m, dp)
            acc%zeta(iz32 + n, 2) = acc%zeta(iz32 + n, 2) + aimag(gam0m)
            acc%zeta(iz32 + n, 3) = acc%zeta(iz32 + n, 3) + real(gam2m, dp)
            acc%zeta(iz32 + n, 4) = acc%zeta(iz32 + n, 4) + aimag(gam2m)
          end do
          iz23 = iz23 + step23
          iz32 = iz32 + step32
        end do
        iz22 = iz22 + step22
      end do

    case (4_i32)
      ! GNN, GKK (ZetaData<2>: zeta, zeta_im)
      wg1 = cmplx(real(f1%cwz1(u1), dp), real(f1%cwz2(u1), dp), dp)
      iz22 = maxn + 1_i32 + kstart * step22
      do k2 = kstart, mink_zeta - 1_i32
        g1wwkk = wg1 * mp_corr0(mp, k2)
        G2m = mp_get_gn(mp, k2, -1_i32)
        wwwk = wg1 * (G2m * G2m) - g1wwkk
        acc%zeta(iz22, 1) = acc%zeta(iz22, 1) + real(wwwk, dp)
        acc%zeta(iz22, 2) = acc%zeta(iz22, 2) + aimag(wwwk)
        do n = 1_i32, maxn
          G2mm = mp_get_gn(mp, k2, -n - 1_i32)
          G2pm = mp_get_gn(mp, k2, n - 1_i32)
          wwwk = wg1 * G2mm * G2pm - g1wwkk
          acc%zeta(iz22 + n, 1) = acc%zeta(iz22 + n, 1) + real(wwwk, dp)
          acc%zeta(iz22 + n, 2) = acc%zeta(iz22 + n, 2) + aimag(wwwk)
          acc%zeta(iz22 - n, 1) = acc%zeta(iz22 - n, 1) + real(wwwk, dp)
          acc%zeta(iz22 - n, 2) = acc%zeta(iz22 - n, 2) + aimag(wwwk)
        end do
        iz23 = iz22 + step23
        iz32 = iz22 + step32
        do k3 = k2 + 1_i32, nbins - 1_i32
          G2m = mp_get_gn(mp, k2, -1_i32)
          G3m = mp_get_gn(mp, k3, -1_i32)
          wwwk = wg1 * G2m * G3m
          acc%zeta(iz23, 1) = acc%zeta(iz23, 1) + real(wwwk, dp)
          acc%zeta(iz23, 2) = acc%zeta(iz23, 2) + aimag(wwwk)
          acc%zeta(iz32, 1) = acc%zeta(iz32, 1) + real(wwwk, dp)
          acc%zeta(iz32, 2) = acc%zeta(iz32, 2) + aimag(wwwk)
          do n = 1_i32, maxn
            G2pm = mp_get_gn(mp, k2, n - 1_i32)
            G2mm = mp_get_gn(mp, k2, -n - 1_i32)
            G3pm = mp_get_gn(mp, k3, n - 1_i32)
            G3mm = mp_get_gn(mp, k3, -n - 1_i32)
            wwwkp = wg1 * G2pm * G3mm
            wwwkm = wg1 * G2mm * G3pm
            acc%zeta(iz23 + n, 1) = acc%zeta(iz23 + n, 1) + real(wwwkp, dp)
            acc%zeta(iz23 + n, 2) = acc%zeta(iz23 + n, 2) + aimag(wwwkp)
            acc%zeta(iz23 - n, 1) = acc%zeta(iz23 - n, 1) + real(wwwkm, dp)
            acc%zeta(iz23 - n, 2) = acc%zeta(iz23 - n, 2) + aimag(wwwkm)
            acc%zeta(iz32 - n, 1) = acc%zeta(iz32 - n, 1) + real(wwwkp, dp)
            acc%zeta(iz32 - n, 2) = acc%zeta(iz32 - n, 2) + aimag(wwwkp)
            acc%zeta(iz32 + n, 1) = acc%zeta(iz32 + n, 1) + real(wwwkm, dp)
            acc%zeta(iz32 + n, 2) = acc%zeta(iz32 + n, 2) + aimag(wwwkm)
          end do
          iz23 = iz23 + step23
          iz32 = iz32 + step32
        end do
        iz22 = iz22 + step22
      end do

    case (5_i32)
      ! GGG (ZetaData<4>: gam0..3 r,i)
      wg1 = cmplx(real(f1%cwz1(u1), dp), real(f1%cwz2(u1), dp), dp)
      iz22 = maxn + 1_i32 + kstart * step22
      do k2 = kstart, mink_zeta - 1_i32
        g1wwgg0 = wg1 * mp%sumwwgg0(k2)
        g1cwwgg1 = conjg(wg1) * mp%sumwwgg1(k2)
        g1wwgg2 = wg1 * mp%sumwwgg2(k2)
        g1G2m = wg1 * mp%Gn(-1, k2)
        g1cG2p = conjg(wg1) * mp%Gn(1, k2)
        gam0 = g1G2m * mp%Gn(-1, k2) - g1wwgg0
        gam1 = g1cG2p * mp%Gn(1, k2) - g1cwwgg1
        gam2 = g1G2m * conjg(mp%Gn(1, k2)) - g1wwgg2
        acc%zeta(iz22, 1) = acc%zeta(iz22, 1) + real(gam0, dp)
        acc%zeta(iz22, 2) = acc%zeta(iz22, 2) + aimag(gam0)
        acc%zeta(iz22, 3) = acc%zeta(iz22, 3) + real(gam1, dp)
        acc%zeta(iz22, 4) = acc%zeta(iz22, 4) + aimag(gam1)
        acc%zeta(iz22, 5) = acc%zeta(iz22, 5) + real(gam2, dp)
        acc%zeta(iz22, 6) = acc%zeta(iz22, 6) + aimag(gam2)
        acc%zeta(iz22, 7) = acc%zeta(iz22, 7) + real(gam2, dp)
        acc%zeta(iz22, 8) = acc%zeta(iz22, 8) + aimag(gam2)

        do n = 1_i32, maxn
          G2pp = mp%Gn(n + 1, k2)
          G2pm = mp%Gn(n - 1, k2)
          G2mp = mp%Gn(-n + 1, k2)
          G2mm = mp%Gn(-n - 1, k2)
          g1G2mm = wg1 * G2mm
          g1cG2pp = conjg(wg1) * G2pp
          gam0 = g1G2mm * G2pm - g1wwgg0
          gam1 = g1cG2pp * G2mp - g1cwwgg1
          gam2 = conjg(g1cG2pp) * G2pm - g1wwgg2
          gam3 = g1G2mm * conjg(G2mp) - g1wwgg2
          acc%zeta(iz22 + n, 1) = acc%zeta(iz22 + n, 1) + real(gam0, dp)
          acc%zeta(iz22 + n, 2) = acc%zeta(iz22 + n, 2) + aimag(gam0)
          acc%zeta(iz22 + n, 3) = acc%zeta(iz22 + n, 3) + real(gam1, dp)
          acc%zeta(iz22 + n, 4) = acc%zeta(iz22 + n, 4) + aimag(gam1)
          acc%zeta(iz22 + n, 5) = acc%zeta(iz22 + n, 5) + real(gam2, dp)
          acc%zeta(iz22 + n, 6) = acc%zeta(iz22 + n, 6) + aimag(gam2)
          acc%zeta(iz22 + n, 7) = acc%zeta(iz22 + n, 7) + real(gam3, dp)
          acc%zeta(iz22 + n, 8) = acc%zeta(iz22 + n, 8) + aimag(gam3)
          acc%zeta(iz22 - n, 1) = acc%zeta(iz22 - n, 1) + real(gam0, dp)
          acc%zeta(iz22 - n, 2) = acc%zeta(iz22 - n, 2) + aimag(gam0)
          acc%zeta(iz22 - n, 3) = acc%zeta(iz22 - n, 3) + real(gam1, dp)
          acc%zeta(iz22 - n, 4) = acc%zeta(iz22 - n, 4) + aimag(gam1)
          acc%zeta(iz22 - n, 5) = acc%zeta(iz22 - n, 5) + real(gam3, dp)
          acc%zeta(iz22 - n, 6) = acc%zeta(iz22 - n, 6) + aimag(gam3)
          acc%zeta(iz22 - n, 7) = acc%zeta(iz22 - n, 7) + real(gam2, dp)
          acc%zeta(iz22 - n, 8) = acc%zeta(iz22 - n, 8) + aimag(gam2)
        end do

        iz23 = iz22 + step23
        iz32 = iz22 + step32
        do k3 = k2 + 1_i32, nbins - 1_i32
          G2p = mp%Gn(1, k2); G2m = mp%Gn(-1, k2)
          G3p = mp%Gn(1, k3); G3m = mp%Gn(-1, k3)
          g1G2m = wg1 * G2m
          g1cG2p = conjg(wg1) * G2p
          gam0 = g1G2m * G3m
          gam1 = g1cG2p * G3p
          gam2 = g1G2m * conjg(G3p)
          gam3 = conjg(g1cG2p) * G3m
          acc%zeta(iz23, 1) = acc%zeta(iz23, 1) + real(gam0, dp)
          acc%zeta(iz23, 2) = acc%zeta(iz23, 2) + aimag(gam0)
          acc%zeta(iz23, 3) = acc%zeta(iz23, 3) + real(gam1, dp)
          acc%zeta(iz23, 4) = acc%zeta(iz23, 4) + aimag(gam1)
          acc%zeta(iz23, 5) = acc%zeta(iz23, 5) + real(gam2, dp)
          acc%zeta(iz23, 6) = acc%zeta(iz23, 6) + aimag(gam2)
          acc%zeta(iz23, 7) = acc%zeta(iz23, 7) + real(gam3, dp)
          acc%zeta(iz23, 8) = acc%zeta(iz23, 8) + aimag(gam3)
          acc%zeta(iz32, 1) = acc%zeta(iz32, 1) + real(gam0, dp)
          acc%zeta(iz32, 2) = acc%zeta(iz32, 2) + aimag(gam0)
          acc%zeta(iz32, 3) = acc%zeta(iz32, 3) + real(gam1, dp)
          acc%zeta(iz32, 4) = acc%zeta(iz32, 4) + aimag(gam1)
          acc%zeta(iz32, 5) = acc%zeta(iz32, 5) + real(gam3, dp)
          acc%zeta(iz32, 6) = acc%zeta(iz32, 6) + aimag(gam3)
          acc%zeta(iz32, 7) = acc%zeta(iz32, 7) + real(gam2, dp)
          acc%zeta(iz32, 8) = acc%zeta(iz32, 8) + aimag(gam2)

          do n = 1_i32, maxn
            G2pp = mp%Gn(n + 1, k2); G2pm = mp%Gn(n - 1, k2)
            G2mp = mp%Gn(-n + 1, k2); G2mm = mp%Gn(-n - 1, k2)
            G3pp = mp%Gn(n + 1, k3); G3pm = mp%Gn(n - 1, k3)
            G3mp = mp%Gn(-n + 1, k3); G3mm = mp%Gn(-n - 1, k3)

            g1G2pm = wg1 * G2pm
            g1cG2pp = conjg(wg1) * G2pp
            g1G2mpc = wg1 * conjg(G2mp)
            g1G2mm = wg1 * G2mm

            gam0p = g1G2pm * G3mm
            gam1p = g1cG2pp * G3mp
            gam2p = g1G2pm * conjg(G3pp)
            gam3p = g1G2mpc * G3mm

            acc%zeta(iz23 + n, 1) = acc%zeta(iz23 + n, 1) + real(gam0p, dp)
            acc%zeta(iz23 + n, 2) = acc%zeta(iz23 + n, 2) + aimag(gam0p)
            acc%zeta(iz23 + n, 3) = acc%zeta(iz23 + n, 3) + real(gam1p, dp)
            acc%zeta(iz23 + n, 4) = acc%zeta(iz23 + n, 4) + aimag(gam1p)
            acc%zeta(iz23 + n, 5) = acc%zeta(iz23 + n, 5) + real(gam2p, dp)
            acc%zeta(iz23 + n, 6) = acc%zeta(iz23 + n, 6) + aimag(gam2p)
            acc%zeta(iz23 + n, 7) = acc%zeta(iz23 + n, 7) + real(gam3p, dp)
            acc%zeta(iz23 + n, 8) = acc%zeta(iz23 + n, 8) + aimag(gam3p)

            acc%zeta(iz32 - n, 1) = acc%zeta(iz32 - n, 1) + real(gam0p, dp)
            acc%zeta(iz32 - n, 2) = acc%zeta(iz32 - n, 2) + aimag(gam0p)
            acc%zeta(iz32 - n, 3) = acc%zeta(iz32 - n, 3) + real(gam1p, dp)
            acc%zeta(iz32 - n, 4) = acc%zeta(iz32 - n, 4) + aimag(gam1p)
            acc%zeta(iz32 - n, 5) = acc%zeta(iz32 - n, 5) + real(gam3p, dp)
            acc%zeta(iz32 - n, 6) = acc%zeta(iz32 - n, 6) + aimag(gam3p)
            acc%zeta(iz32 - n, 7) = acc%zeta(iz32 - n, 7) + real(gam2p, dp)
            acc%zeta(iz32 - n, 8) = acc%zeta(iz32 - n, 8) + aimag(gam2p)

            gam0m = g1G2mm * G3pm
            gam1m = conjg(g1G2mpc) * G3pp
            gam2m = conjg(g1cG2pp) * G3pm
            gam3m = g1G2mm * conjg(G3mp)

            acc%zeta(iz32 + n, 1) = acc%zeta(iz32 + n, 1) + real(gam0m, dp)
            acc%zeta(iz32 + n, 2) = acc%zeta(iz32 + n, 2) + aimag(gam0m)
            acc%zeta(iz32 + n, 3) = acc%zeta(iz32 + n, 3) + real(gam1m, dp)
            acc%zeta(iz32 + n, 4) = acc%zeta(iz32 + n, 4) + aimag(gam1m)
            acc%zeta(iz32 + n, 5) = acc%zeta(iz32 + n, 5) + real(gam2m, dp)
            acc%zeta(iz32 + n, 6) = acc%zeta(iz32 + n, 6) + aimag(gam2m)
            acc%zeta(iz32 + n, 7) = acc%zeta(iz32 + n, 7) + real(gam3m, dp)
            acc%zeta(iz32 + n, 8) = acc%zeta(iz32 + n, 8) + aimag(gam3m)

            acc%zeta(iz23 - n, 1) = acc%zeta(iz23 - n, 1) + real(gam0m, dp)
            acc%zeta(iz23 - n, 2) = acc%zeta(iz23 - n, 2) + aimag(gam0m)
            acc%zeta(iz23 - n, 3) = acc%zeta(iz23 - n, 3) + real(gam1m, dp)
            acc%zeta(iz23 - n, 4) = acc%zeta(iz23 - n, 4) + aimag(gam1m)
            acc%zeta(iz23 - n, 5) = acc%zeta(iz23 - n, 5) + real(gam3m, dp)
            acc%zeta(iz23 - n, 6) = acc%zeta(iz23 - n, 6) + aimag(gam3m)
            acc%zeta(iz23 - n, 7) = acc%zeta(iz23 - n, 7) + real(gam2m, dp)
            acc%zeta(iz23 - n, 8) = acc%zeta(iz23 - n, 8) + aimag(gam2m)
          end do
          iz23 = iz23 + step23
          iz32 = iz32 + step32
        end do
        iz22 = iz22 + step22
      end do
    end select
  end subroutine mp_calculate_zeta_1

  ! ------------------------------------------------------------------
  ! calculateZeta — dual-mp (cross) (Corr3.cpp:1981)
  ! ------------------------------------------------------------------

  subroutine mp_calculate_zeta_2(cfg, f1, u1, ordered, mp2, mp3, kstart, mink_zeta, quick, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1
    integer(i64), intent(in) :: u1
    integer(i32), intent(in) :: ordered, kstart, mink_zeta
    type(fc_mp_scratch_t), intent(in) :: mp2, mp3
    logical, intent(in) :: quick
    type(fc_corr3_accum_t), intent(inout) :: acc

    real(dp) :: w1, n1, wk1, ww12, ww13
    real(dp) :: g0r, g0i, g2r, g2i, g0xr, g0xi, g2xr, g2xi
    complex(dp) :: wg1, www, wwwk, wwwkp, wwwkm
    complex(dp) :: gam0, gam1, gam2, gam3, gam0p, gam1p, gam2p, gam3p, gam0m, gam1m, gam2m, gam3m
    complex(dp) :: G32p, G32m, G23p, G23m, G22p, G22m, G33p, G33m
    complex(dp) :: G32pp, G32pm, G32mp, G32mm, G23pp, G23pm, G23mp, G23mm
    complex(dp) :: G22pp, G22pm, G22mp, G22mm, G33pp, G33pm, G33mp, G33mm
    complex(dp) :: g1G32m, g1cG32p, g1G22m, g1cG22p
    complex(dp) :: g1G32pm, g1cG32pp, g1G32mpc, g1G32mm
    complex(dp) :: g1G22pm, g1cG22pp, g1G22mpc, g1G22mm
    integer(i32) :: nbins, maxn, step, k2, k3, k3end, n, iz
    logical :: swap23

    if (kstart >= mink_zeta) return
    w1 = real(f1%cw(u1), dp)
    nbins = cfg%nbins
    maxn = cfg%nubins
    step = 2_i32 * maxn + 1_i32
    swap23 = (ordered == 1_i32)

    if (.not. quick) then
      n1 = real(f1%cn(u1), dp)
      if (ordered == 4_i32) then
        do k2 = kstart, nbins - 1_i32
          if (k2 < mink_zeta) then
            k3end = nbins
          else
            k3end = mink_zeta
          end if
          do k3 = kstart, k3end - 1_i32
            iz = (k2 * nbins + k3) * step + maxn + 1_i32
            acc%ntri(iz) = acc%ntri(iz) + n1 * mp3%npairs(k2) * mp2%npairs(k3)
            ww12 = w1 * mp3%sumw(k2)
            ww13 = w1 * mp2%sumw(k3)
            acc%meand2(iz) = acc%meand2(iz) + ww13 * mp3%sumwr(k2)
            acc%meanlogd2(iz) = acc%meanlogd2(iz) + ww13 * mp3%sumwlogr(k2)
            acc%meand3(iz) = acc%meand3(iz) + ww12 * mp2%sumwr(k3)
            acc%meanlogd3(iz) = acc%meanlogd3(iz) + ww12 * mp2%sumwlogr(k3)
          end do
        end do
      else
        do k2 = kstart, nbins - 1_i32
          if (k2 < mink_zeta) then
            k3end = nbins
          else
            k3end = mink_zeta
          end if
          do k3 = kstart, k3end - 1_i32
            iz = (k2 * nbins + k3) * step + maxn + 1_i32
            acc%ntri(iz) = acc%ntri(iz) + n1 * (mp2%npairs(k2) * mp3%npairs(k3) + &
                                                mp3%npairs(k2) * mp2%npairs(k3))
            acc%meand2(iz) = acc%meand2(iz) + w1 * (mp2%sumw(k3) * mp3%sumwr(k2) + &
                                                    mp3%sumw(k3) * mp2%sumwr(k2))
            acc%meanlogd2(iz) = acc%meanlogd2(iz) + w1 * (mp2%sumw(k3) * mp3%sumwlogr(k2) + &
                                                          mp3%sumw(k3) * mp2%sumwlogr(k2))
            acc%meand3(iz) = acc%meand3(iz) + w1 * (mp2%sumw(k2) * mp3%sumwr(k3) + &
                                                    mp3%sumw(k2) * mp2%sumwr(k3))
            ! Quirk #4 (Corr3.cpp:2037): upstream uses mp3.sumw[k3] instead of mp3.sumw[k2]
            if (fc_fix_upstream_quirks) then
              acc%meanlogd3(iz) = acc%meanlogd3(iz) + w1 * (mp2%sumw(k2) * mp3%sumwlogr(k3) + &
                                                            mp3%sumw(k2) * mp2%sumwlogr(k3))
            else
              acc%meanlogd3(iz) = acc%meanlogd3(iz) + w1 * (mp2%sumw(k2) * mp3%sumwlogr(k3) + &
                                                            mp3%sumw(k3) * mp2%sumwlogr(k3))
            end if
          end do
        end do
      end if
    end if

    ! Weight array
    do k2 = kstart, nbins - 1_i32
      if (k2 < mink_zeta) then
        k3end = nbins
      else
        k3end = mink_zeta
      end if
      do k3 = kstart, k3end - 1_i32
        iz = (k2 * nbins + k3) * step + maxn + 1_i32
        www = w1 * mp3%Wn(0, k2) * conjg(mp2%Wn(0, k3))
        if (swap23) www = www + w1 * mp2%Wn(0, k2) * conjg(mp3%Wn(0, k3))
        acc%weight(iz) = acc%weight(iz) + real(www, dp)
        acc%weight_im(iz) = acc%weight_im(iz) + aimag(www)
        do n = 1_i32, maxn
          www = w1 * mp3%Wn(n, k2) * conjg(mp2%Wn(n, k3))
          if (swap23) www = www + w1 * mp2%Wn(n, k2) * conjg(mp3%Wn(n, k3))
          acc%weight(iz + n) = acc%weight(iz + n) + real(www, dp)
          acc%weight_im(iz + n) = acc%weight_im(iz + n) + aimag(www)
          acc%weight(iz - n) = acc%weight(iz - n) + real(www, dp)
          acc%weight_im(iz - n) = acc%weight_im(iz - n) - aimag(www)
        end do
      end do
    end do

    ! MultipoleHelper<algo>::CalculateZeta (dual-mp)
    select case (cfg%algo)
    case (0_i32)
      ! NNN
    case (1_i32)
      wk1 = get_cell_wk(f1, u1)
      do k2 = kstart, nbins - 1_i32
        k3end = merge(nbins, mink_zeta, k2 < mink_zeta)
        do k3 = kstart, k3end - 1_i32
          iz = (k2 * nbins + k3) * step + maxn + 1_i32
          wwwk = wk1 * mp_get_gn(mp3, k2, 0_i32) * mp_get_gn(mp2, k3, 0_i32)
          if (swap23) wwwk = wwwk + wk1 * mp_get_gn(mp2, k2, 0_i32) * mp_get_gn(mp3, k3, 0_i32)
          acc%zeta(iz, 1) = acc%zeta(iz, 1) + real(wwwk, dp)
          acc%zeta(iz, 2) = acc%zeta(iz, 2) + aimag(wwwk)
          do n = 1_i32, maxn
            wwwk = wk1 * mp_get_gn(mp3, k2, n) * mp_get_gn(mp2, k3, -n)
            if (swap23) wwwk = wwwk + wk1 * mp_get_gn(mp2, k2, n) * mp_get_gn(mp3, k3, -n)
            acc%zeta(iz + n, 1) = acc%zeta(iz + n, 1) + real(wwwk, dp)
            acc%zeta(iz + n, 2) = acc%zeta(iz + n, 2) + aimag(wwwk)
            acc%zeta(iz - n, 1) = acc%zeta(iz - n, 1) + real(wwwk, dp)
            acc%zeta(iz - n, 2) = acc%zeta(iz - n, 2) - aimag(wwwk)
          end do
        end do
      end do

    case (2_i32)
      wk1 = get_cell_wk(f1, u1)
      do k2 = kstart, nbins - 1_i32
        k3end = merge(nbins, mink_zeta, k2 < mink_zeta)
        do k3 = kstart, k3end - 1_i32
          iz = (k2 * nbins + k3) * step + maxn + 1_i32
          call fc_both_complex_prod(real(mp2%Gn(0, k3), dp), aimag(mp2%Gn(0, k3)), &
                                    real(mp3%Gn(0, k2), dp), aimag(mp3%Gn(0, k2)), &
                                    g0r, g0i, g2r, g2i)
          if (swap23) then
            call fc_both_complex_prod(real(mp3%Gn(0, k3), dp), aimag(mp3%Gn(0, k3)), &
                                      real(mp2%Gn(0, k2), dp), aimag(mp2%Gn(0, k2)), &
                                      g0xr, g0xi, g2xr, g2xi)
            g0r = g0r + g0xr; g0i = g0i + g0xi
            g2r = g2r + g2xr; g2i = g2i + g2xi
          end if
          acc%zeta(iz, 1) = acc%zeta(iz, 1) + wk1 * g0r
          acc%zeta(iz, 2) = acc%zeta(iz, 2) + wk1 * g0i
          acc%zeta(iz, 3) = acc%zeta(iz, 3) + wk1 * g2r
          acc%zeta(iz, 4) = acc%zeta(iz, 4) + wk1 * g2i
          do n = 1_i32, maxn
            gam0p = mp3%Gn(n, k2) * mp2%Gn(-n, k3)
            gam2p = mp3%Gn(n, k2) * conjg(mp2%Gn(n, k3))
            gam0m = mp3%Gn(-n, k2) * mp2%Gn(n, k3)
            gam2m = mp3%Gn(-n, k2) * conjg(mp2%Gn(-n, k3))
            if (swap23) then
              gam0p = gam0p + mp2%Gn(n, k2) * mp3%Gn(-n, k3)
              gam2p = gam2p + mp2%Gn(n, k2) * conjg(mp3%Gn(n, k3))
              gam0m = gam0m + mp2%Gn(-n, k2) * mp3%Gn(n, k3)
              gam2m = gam2m + mp2%Gn(-n, k2) * conjg(mp3%Gn(-n, k3))
            end if
            gam0p = gam0p * wk1; gam2p = gam2p * wk1
            gam0m = gam0m * wk1; gam2m = gam2m * wk1
            acc%zeta(iz + n, 1) = acc%zeta(iz + n, 1) + real(gam0p, dp)
            acc%zeta(iz + n, 2) = acc%zeta(iz + n, 2) + aimag(gam0p)
            acc%zeta(iz + n, 3) = acc%zeta(iz + n, 3) + real(gam2p, dp)
            acc%zeta(iz + n, 4) = acc%zeta(iz + n, 4) + aimag(gam2p)
            acc%zeta(iz - n, 1) = acc%zeta(iz - n, 1) + real(gam0m, dp)
            acc%zeta(iz - n, 2) = acc%zeta(iz - n, 2) + aimag(gam0m)
            acc%zeta(iz - n, 3) = acc%zeta(iz - n, 3) + real(gam2m, dp)
            acc%zeta(iz - n, 4) = acc%zeta(iz - n, 4) + aimag(gam2m)
          end do
        end do
      end do

    case (3_i32)
      wk1 = get_cell_wk(f1, u1)
      do k2 = kstart, nbins - 1_i32
        k3end = merge(nbins, mink_zeta, k2 < mink_zeta)
        do k3 = kstart, k3end - 1_i32
          iz = (k2 * nbins + k3) * step + maxn + 1_i32
          wwwk = wk1 * mp_get_gn(mp3, k2, 0_i32) * mp_get_gn(mp2, k3, 0_i32)
          acc%zeta(iz, 1) = acc%zeta(iz, 1) + real(wwwk, dp)
          acc%zeta(iz, 2) = acc%zeta(iz, 2) + aimag(wwwk)
          do n = 1_i32, maxn
            wwwkp = wk1 * mp_get_gn(mp3, k2, n) * mp_get_gn(mp2, k3, -n)
            acc%zeta(iz + n, 1) = acc%zeta(iz + n, 1) + real(wwwkp, dp)
            acc%zeta(iz + n, 2) = acc%zeta(iz + n, 2) + aimag(wwwkp)
            wwwkm = wk1 * mp_get_gn(mp3, k2, -n) * mp_get_gn(mp2, k3, n)
            acc%zeta(iz - n, 1) = acc%zeta(iz - n, 1) + real(wwwkm, dp)
            acc%zeta(iz - n, 2) = acc%zeta(iz - n, 2) + aimag(wwwkm)
          end do
        end do
      end do

    case (4_i32)
      wg1 = cmplx(real(f1%cwz1(u1), dp), real(f1%cwz2(u1), dp), dp)
      do k2 = kstart, nbins - 1_i32
        k3end = merge(nbins, mink_zeta, k2 < mink_zeta)
        do k3 = kstart, k3end - 1_i32
          iz = (k2 * nbins + k3) * step + maxn + 1_i32
          wwwk = wg1 * mp_get_gn(mp3, k2, -1_i32) * mp_get_gn(mp2, k3, -1_i32)
          acc%zeta(iz, 1) = acc%zeta(iz, 1) + real(wwwk, dp)
          acc%zeta(iz, 2) = acc%zeta(iz, 2) + aimag(wwwk)
          do n = 1_i32, maxn
            wwwkp = wg1 * mp_get_gn(mp3, k2, n - 1_i32) * mp_get_gn(mp2, k3, -n - 1_i32)
            acc%zeta(iz + n, 1) = acc%zeta(iz + n, 1) + real(wwwkp, dp)
            acc%zeta(iz + n, 2) = acc%zeta(iz + n, 2) + aimag(wwwkp)
            wwwkm = wg1 * mp_get_gn(mp3, k2, -n - 1_i32) * mp_get_gn(mp2, k3, n - 1_i32)
            acc%zeta(iz - n, 1) = acc%zeta(iz - n, 1) + real(wwwkm, dp)
            acc%zeta(iz - n, 2) = acc%zeta(iz - n, 2) + aimag(wwwkm)
          end do
        end do
      end do

    case (5_i32)
      wg1 = cmplx(real(f1%cwz1(u1), dp), real(f1%cwz2(u1), dp), dp)
      do k2 = kstart, nbins - 1_i32
        k3end = merge(nbins, mink_zeta, k2 < mink_zeta)
        do k3 = kstart, k3end - 1_i32
          iz = (k2 * nbins + k3) * step + maxn + 1_i32
          G32p = mp3%Gn(1, k2); G32m = mp3%Gn(-1, k2)
          G23p = mp2%Gn(1, k3); G23m = mp2%Gn(-1, k3)
          g1G32m = wg1 * G32m
          g1cG32p = conjg(wg1) * G32p
          gam0 = g1G32m * G23m
          gam1 = g1cG32p * G23p
          gam2 = g1G32m * conjg(G23p)
          gam3 = conjg(g1cG32p) * G23m
          if (swap23) then
            G22p = mp2%Gn(1, k2); G22m = mp2%Gn(-1, k2)
            G33p = mp3%Gn(1, k3); G33m = mp3%Gn(-1, k3)
            g1G22m = wg1 * G22m
            g1cG22p = conjg(wg1) * G22p
            gam0 = gam0 + g1G22m * G33m
            gam1 = gam1 + g1cG22p * G33p
            gam2 = gam2 + g1G22m * conjg(G33p)
            gam3 = gam3 + conjg(g1cG22p) * G33m
          end if
          acc%zeta(iz, 1) = acc%zeta(iz, 1) + real(gam0, dp)
          acc%zeta(iz, 2) = acc%zeta(iz, 2) + aimag(gam0)
          acc%zeta(iz, 3) = acc%zeta(iz, 3) + real(gam1, dp)
          acc%zeta(iz, 4) = acc%zeta(iz, 4) + aimag(gam1)
          acc%zeta(iz, 5) = acc%zeta(iz, 5) + real(gam2, dp)
          acc%zeta(iz, 6) = acc%zeta(iz, 6) + aimag(gam2)
          acc%zeta(iz, 7) = acc%zeta(iz, 7) + real(gam3, dp)
          acc%zeta(iz, 8) = acc%zeta(iz, 8) + aimag(gam3)

          do n = 1_i32, maxn
            G32pp = mp3%Gn(n + 1, k2); G32pm = mp3%Gn(n - 1, k2)
            G32mp = mp3%Gn(-n + 1, k2); G32mm = mp3%Gn(-n - 1, k2)
            G23pp = mp2%Gn(n + 1, k3); G23pm = mp2%Gn(n - 1, k3)
            G23mp = mp2%Gn(-n + 1, k3); G23mm = mp2%Gn(-n - 1, k3)

            g1G32pm = wg1 * G32pm
            g1cG32pp = conjg(wg1) * G32pp
            g1G32mpc = wg1 * conjg(G32mp)
            g1G32mm = wg1 * G32mm

            gam0p = g1G32pm * G23mm
            gam1p = g1cG32pp * G23mp
            gam2p = g1G32pm * conjg(G23pp)
            gam3p = g1G32mpc * G23mm

            gam0m = g1G32mm * G23pm
            gam1m = conjg(g1G32mpc) * G23pp
            gam2m = g1G32mm * conjg(G23mp)
            gam3m = conjg(g1cG32pp) * G23pm

            if (swap23) then
              G22pp = mp2%Gn(n + 1, k2); G22pm = mp2%Gn(n - 1, k2)
              G22mp = mp2%Gn(-n + 1, k2); G22mm = mp2%Gn(-n - 1, k2)
              G33pp = mp3%Gn(n + 1, k3); G33pm = mp3%Gn(n - 1, k3)
              G33mp = mp3%Gn(-n + 1, k3); G33mm = mp3%Gn(-n - 1, k3)

              g1G22pm = wg1 * G22pm
              g1cG22pp = conjg(wg1) * G22pp
              g1G22mpc = wg1 * conjg(G22mp)
              g1G22mm = wg1 * G22mm

              gam0p = gam0p + g1G22pm * G33mm
              gam1p = gam1p + g1cG22pp * G33mp
              gam2p = gam2p + g1G22pm * conjg(G33pp)
              gam3p = gam3p + g1G22mpc * G33mm

              gam0m = gam0m + g1G22mm * G33pm
              gam1m = gam1m + conjg(g1G22mpc) * G33pp
              gam2m = gam2m + g1G22mm * conjg(G33mp)
              gam3m = gam3m + conjg(g1cG22pp) * G33pm
            end if

            acc%zeta(iz + n, 1) = acc%zeta(iz + n, 1) + real(gam0p, dp)
            acc%zeta(iz + n, 2) = acc%zeta(iz + n, 2) + aimag(gam0p)
            acc%zeta(iz + n, 3) = acc%zeta(iz + n, 3) + real(gam1p, dp)
            acc%zeta(iz + n, 4) = acc%zeta(iz + n, 4) + aimag(gam1p)
            acc%zeta(iz + n, 5) = acc%zeta(iz + n, 5) + real(gam2p, dp)
            acc%zeta(iz + n, 6) = acc%zeta(iz + n, 6) + aimag(gam2p)
            acc%zeta(iz + n, 7) = acc%zeta(iz + n, 7) + real(gam3p, dp)
            acc%zeta(iz + n, 8) = acc%zeta(iz + n, 8) + aimag(gam3p)

            acc%zeta(iz - n, 1) = acc%zeta(iz - n, 1) + real(gam0m, dp)
            acc%zeta(iz - n, 2) = acc%zeta(iz - n, 2) + aimag(gam0m)
            acc%zeta(iz - n, 3) = acc%zeta(iz - n, 3) + real(gam1m, dp)
            acc%zeta(iz - n, 4) = acc%zeta(iz - n, 4) + aimag(gam1m)
            acc%zeta(iz - n, 5) = acc%zeta(iz - n, 5) + real(gam2m, dp)
            acc%zeta(iz - n, 6) = acc%zeta(iz - n, 6) + aimag(gam2m)
            acc%zeta(iz - n, 7) = acc%zeta(iz - n, 7) + real(gam3m, dp)
            acc%zeta(iz - n, 8) = acc%zeta(iz - n, 8) + aimag(gam3m)
          end do
        end do
      end do

    case (6_i32)
      wg1 = cmplx(real(f1%cwz1(u1), dp), real(f1%cwz2(u1), dp), dp)
      do k2 = kstart, nbins - 1_i32
        k3end = merge(nbins, mink_zeta, k2 < mink_zeta)
        do k3 = kstart, k3end - 1_i32
          iz = (k2 * nbins + k3) * step + maxn + 1_i32
          gam0 = wg1 * mp_get_gn(mp3, k2, -1_i32) * mp_get_gn(mp2, k3, -1_i32)
          gam1 = conjg(wg1) * mp_get_gn(mp3, k2, 1_i32) * mp_get_gn(mp2, k3, 1_i32)
          acc%zeta(iz, 1) = acc%zeta(iz, 1) + real(gam0, dp)
          acc%zeta(iz, 2) = acc%zeta(iz, 2) + aimag(gam0)
          acc%zeta(iz, 3) = acc%zeta(iz, 3) + real(gam1, dp)
          acc%zeta(iz, 4) = acc%zeta(iz, 4) + aimag(gam1)
          do n = 1_i32, maxn
            gam0p = wg1 * mp_get_gn(mp3, k2, n - 1_i32) * mp_get_gn(mp2, k3, -n - 1_i32)
            gam1p = conjg(wg1) * mp_get_gn(mp3, k2, n + 1_i32) * mp_get_gn(mp2, k3, -n + 1_i32)
            gam0m = wg1 * mp_get_gn(mp3, k2, -n - 1_i32) * mp_get_gn(mp2, k3, n - 1_i32)
            gam1m = conjg(wg1) * mp_get_gn(mp3, k2, -n + 1_i32) * mp_get_gn(mp2, k3, n + 1_i32)
            acc%zeta(iz + n, 1) = acc%zeta(iz + n, 1) + real(gam0p, dp)
            acc%zeta(iz + n, 2) = acc%zeta(iz + n, 2) + aimag(gam0p)
            acc%zeta(iz + n, 3) = acc%zeta(iz + n, 3) + real(gam1p, dp)
            acc%zeta(iz + n, 4) = acc%zeta(iz + n, 4) + aimag(gam1p)
            acc%zeta(iz - n, 1) = acc%zeta(iz - n, 1) + real(gam0m, dp)
            acc%zeta(iz - n, 2) = acc%zeta(iz - n, 2) + aimag(gam0m)
            acc%zeta(iz - n, 3) = acc%zeta(iz - n, 3) + real(gam1m, dp)
            acc%zeta(iz - n, 4) = acc%zeta(iz - n, 4) + aimag(gam1m)
          end do
        end do
      end do
    end select
  end subroutine mp_calculate_zeta_2

  ! ------------------------------------------------------------------
  ! Recursive multipoleSplit1 & multipoleFinish (1-list & 2-list)
  ! ------------------------------------------------------------------

  recursive subroutine mp_finish_1(cfg, f1, u1, f2, c2list, n2, ctx, mp, mink_zeta_in, maxr_in, quick, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1, f2
    integer(i64), intent(in) :: u1, n2
    integer(i32), intent(in) :: mink_zeta_in
    integer(i64), intent(in) :: c2list(n2)
    type(fc_metric_ctx_t), intent(in) :: ctx
    type(fc_mp_scratch_t), intent(inout) :: mp
    real(dp), intent(in) :: maxr_in
    logical, intent(in) :: quick
    type(fc_corr3_accum_t), intent(inout) :: acc

    integer(i64), allocatable :: newc2(:)
    integer(i64) :: nnew
    integer(i32) :: k, mink_zeta
    real(dp) :: maxr
    logical :: anysplit1
    type(fc_mp_scratch_t) :: mp_copy_s

    mink_zeta = mink_zeta_in
    anysplit1 = .false.
    call mp_split_c2_or_gn(cfg, f1, u1, f2, c2list, n2, ctx, newc2, nnew, anysplit1, mp, maxr_in, maxr)

    if (nnew > 0_i64) then
      if (maxr < cfg%maxsep) then
        if (maxr < cfg%minsep) then
          k = 0_i32
        else
          k = fc_bin_calculate_k(FC_LOG, f1%cx(u1), f1%cy(u1), f1%cx(u1), f1%cy(u1), &
                                 maxr, fc_ln(maxr), cfg%binsize, cfg%minsep, cfg%maxsep, cfg%logminsep) + 1_i32
        end if
        if (k < mink_zeta) then
          call mp_calculate_zeta_1(cfg, f1, u1, mp, k, mink_zeta, quick, acc)
          mink_zeta = k
        end if
      end if

      if (anysplit1) then
        call mp_copy(mp_copy_s, mp)
        call mp_finish_1(cfg, f1, f1%cleft(u1), f2, newc2, nnew, ctx, mp, mink_zeta, maxr, quick, acc)
        call mp_finish_1(cfg, f1, f1%cright(u1), f2, newc2, nnew, ctx, mp_copy_s, mink_zeta, maxr, quick, acc)
        call mp_destroy(mp_copy_s)
      else
        call mp_finish_1(cfg, f1, u1, f2, newc2, nnew, ctx, mp, mink_zeta, maxr, quick, acc)
      end if
    else
      call mp_calculate_zeta_1(cfg, f1, u1, mp, 0_i32, mink_zeta, quick, acc)
    end if
  end subroutine mp_finish_1

  recursive subroutine mp_split1_1(cfg, f1, u1, f2, c2list, n2, ctx, quick, mp, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1, f2
    integer(i64), intent(in) :: u1, n2
    integer(i64), intent(in) :: c2list(n2)
    type(fc_metric_ctx_t), intent(in) :: ctx
    logical, intent(in) :: quick
    type(fc_mp_scratch_t), intent(inout) :: mp
    type(fc_corr3_accum_t), intent(inout) :: acc

    integer(i64), allocatable :: newc2(:)
    integer(i64) :: nnew
    real(dp) :: s1, maxbsq_eff

    s1 = real(f1%csize(u1), dp)
    call mp_split_c2_cells(cfg, f1, u1, f2, c2list, n2, ctx, newc2, nnew)
    maxbsq_eff = fc_bin_effective_bsq(FC_LOG, cfg%maxsepsq, cfg%bsq, cfg%asq)

    if (s1 * s1 > maxbsq_eff) then
      call mp_split1_1(cfg, f1, f1%cleft(u1), f2, newc2, nnew, ctx, quick, mp, acc)
      call mp_split1_1(cfg, f1, f1%cright(u1), f2, newc2, nnew, ctx, quick, mp, acc)
    else
      call mp_clear(mp)
      call mp_finish_1(cfg, f1, u1, f2, newc2, nnew, ctx, mp, cfg%nbins, 0.0_dp, quick, acc)
    end if
  end subroutine mp_split1_1

  recursive subroutine mp_finish_2(cfg, f1, u1, f2, c2list, n2, f3, c3list, n3, ctx, ordered, &
                                   mp2, mp3, mink_zeta_in, maxr2_in, maxr3_in, quick, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1, f2, f3
    integer(i64), intent(in) :: u1, n2, n3
    integer(i32), intent(in) :: ordered, mink_zeta_in
    integer(i64), intent(in) :: c2list(n2), c3list(n3)
    type(fc_metric_ctx_t), intent(in) :: ctx
    type(fc_mp_scratch_t), intent(inout) :: mp2, mp3
    real(dp), intent(in) :: maxr2_in, maxr3_in
    logical, intent(in) :: quick
    type(fc_corr3_accum_t), intent(inout) :: acc

    integer(i64), allocatable :: newc2(:), newc3(:)
    integer(i64) :: nnew2, nnew3
    integer(i32) :: k, mink_zeta
    real(dp) :: maxr2, maxr3, maxr
    logical :: anysplit1
    type(fc_mp_scratch_t) :: mp2_copy, mp3_copy

    mink_zeta = mink_zeta_in
    anysplit1 = .false.
    call mp_split_c2_or_gn(cfg, f1, u1, f2, c2list, n2, ctx, newc2, nnew2, anysplit1, mp2, maxr2_in, maxr2)
    call mp_split_c2_or_gn(cfg, f1, u1, f3, c3list, n3, ctx, newc3, nnew3, anysplit1, mp3, maxr3_in, maxr3)
    maxr = max(maxr2, maxr3)

    if (nnew2 > 0_i64 .or. nnew3 > 0_i64) then
      if (maxr < cfg%maxsep) then
        if (maxr < cfg%minsep) then
          k = 0_i32
        else
          k = fc_bin_calculate_k(FC_LOG, f1%cx(u1), f1%cy(u1), f1%cx(u1), f1%cy(u1), &
                                 maxr, fc_ln(maxr), cfg%binsize, cfg%minsep, cfg%maxsep, cfg%logminsep) + 1_i32
        end if
        if (k < mink_zeta) then
          call mp_calculate_zeta_2(cfg, f1, u1, ordered, mp2, mp3, k, mink_zeta, quick, acc)
          mink_zeta = k
        end if
      end if

      if (anysplit1) then
        call mp_copy(mp2_copy, mp2)
        call mp_copy(mp3_copy, mp3)
        call mp_finish_2(cfg, f1, f1%cleft(u1), f2, newc2, nnew2, f3, newc3, nnew3, ctx, ordered, &
                         mp2, mp3, mink_zeta, maxr2, maxr3, quick, acc)
        call mp_finish_2(cfg, f1, f1%cright(u1), f2, newc2, nnew2, f3, newc3, nnew3, ctx, ordered, &
                         mp2_copy, mp3_copy, mink_zeta, maxr2, maxr3, quick, acc)
        call mp_destroy(mp2_copy)
        call mp_destroy(mp3_copy)
      else
        call mp_finish_2(cfg, f1, u1, f2, newc2, nnew2, f3, newc3, nnew3, ctx, ordered, &
                         mp2, mp3, mink_zeta, maxr2, maxr3, quick, acc)
      end if
    else
      call mp_calculate_zeta_2(cfg, f1, u1, ordered, mp2, mp3, 0_i32, mink_zeta, quick, acc)
    end if
  end subroutine mp_finish_2

  recursive subroutine mp_split1_2(cfg, f1, u1, f2, c2list, n2, f3, c3list, n3, ctx, ordered, quick, &
                                   mp2, mp3, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(in) :: f1, f2, f3
    integer(i64), intent(in) :: u1, n2, n3
    integer(i32), intent(in) :: ordered
    integer(i64), intent(in) :: c2list(n2), c3list(n3)
    type(fc_metric_ctx_t), intent(in) :: ctx
    logical, intent(in) :: quick
    type(fc_mp_scratch_t), intent(inout) :: mp2, mp3
    type(fc_corr3_accum_t), intent(inout) :: acc

    integer(i64), allocatable :: newc2(:), newc3(:)
    integer(i64) :: nnew2, nnew3
    real(dp) :: s1, maxbsq_eff

    s1 = real(f1%csize(u1), dp)
    call mp_split_c2_cells(cfg, f1, u1, f2, c2list, n2, ctx, newc2, nnew2)
    call mp_split_c2_cells(cfg, f1, u1, f3, c3list, n3, ctx, newc3, nnew3)
    maxbsq_eff = fc_bin_effective_bsq(FC_LOG, cfg%maxsepsq, cfg%bsq, cfg%asq)

    if (s1 * s1 > maxbsq_eff) then
      call mp_split1_2(cfg, f1, f1%cleft(u1), f2, newc2, nnew2, f3, newc3, nnew3, ctx, ordered, quick, mp2, mp3, acc)
      call mp_split1_2(cfg, f1, f1%cright(u1), f2, newc2, nnew2, f3, newc3, nnew3, ctx, ordered, quick, mp2, mp3, acc)
    else
      call mp_clear(mp2)
      call mp_clear(mp3)
      call mp_finish_2(cfg, f1, u1, f2, newc2, nnew2, f3, newc3, nnew3, ctx, ordered, &
                       mp2, mp3, cfg%nbins, 0.0_dp, 0.0_dp, quick, acc)
    end if
  end subroutine mp_split1_2

  ! ------------------------------------------------------------------
  ! Top-level OpenMP multipole drivers
  ! ------------------------------------------------------------------

  subroutine mp_run_single(cfg, f1, f2, metric, coord, quick, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(inout) :: f1, f2
    integer(i32), intent(in) :: metric, coord
    logical, intent(in) :: quick
    type(fc_corr3_accum_t), intent(inout) :: acc

    type(fc_metric_ctx_t) :: ctx
    type(fc_corr3_accum_t), allocatable :: thread_accs(:)
    type(fc_mp_scratch_t), allocatable :: thread_mps(:)
    integer(i64) :: n1, n2, i
    integer(i32) :: buf
    integer :: max_t, tid

    if (f1%nobj <= 0_i64 .or. f2%nobj <= 0_i64) return
    call fc_field_build_cells(f1)
    call fc_field_build_cells(f2)
    call fc_field_build_sumsq(f2)

    n1 = f1%ntop
    n2 = f2%ntop
    if (n1 <= 0_i64 .or. n2 <= 0_i64) return

    ctx = fc_corr3_make_metric_ctx(cfg, coord, metric)
    buf = merge(0_i32, 1_i32, cfg%d1 <= FC_KDATA)

    max_t = 1
    !$ max_t = omp_get_max_threads()
    allocate(thread_accs(max_t), thread_mps(max_t))
    do tid = 1, max_t
      call fc_corr3_accum_alloc(thread_accs(tid), acc%ntot, acc%n_zeta, acc%has_weight_im)
      call mp_init(thread_mps(tid), cfg%d2, cfg%nbins, cfg%nubins, .true., buf)
    end do

    !$omp parallel default(none) &
    !$omp shared(cfg, f1, f2, ctx, quick, thread_accs, thread_mps, n1, n2) &
    !$omp private(tid, i)
    tid = 1
    !$ tid = omp_get_thread_num() + 1
    !$omp do schedule(dynamic)
    do i = 1_i64, n1
      call mp_split1_1(cfg, f1, f1%top_nodes(i), f2, f2%top_nodes, n2, ctx, quick, &
                       thread_mps(tid), thread_accs(tid))
    end do
    !$omp end do
    !$omp end parallel

    do tid = 1, max_t
      call fc_corr3_accum_add(acc, thread_accs(tid))
      call mp_destroy(thread_mps(tid))
      call fc_corr3_accum_destroy(thread_accs(tid))
    end do
    deallocate(thread_accs, thread_mps)
  end subroutine mp_run_single

  subroutine mp_run_dual(cfg, f1, f2, f3, ordered, metric, coord, quick, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(inout) :: f1, f2, f3
    integer(i32), intent(in) :: ordered, metric, coord
    logical, intent(in) :: quick
    type(fc_corr3_accum_t), intent(inout) :: acc

    type(fc_metric_ctx_t) :: ctx
    type(fc_corr3_accum_t), allocatable :: thread_accs(:)
    type(fc_mp_scratch_t), allocatable :: thread_mp2(:), thread_mp3(:)
    integer(i64) :: n1, n2, n3, i
    integer(i32) :: buf
    integer :: max_t, tid

    if (f1%nobj <= 0_i64 .or. f2%nobj <= 0_i64 .or. f3%nobj <= 0_i64) return
    call fc_field_build_cells(f1)
    call fc_field_build_cells(f2)
    call fc_field_build_cells(f3)

    n1 = f1%ntop; n2 = f2%ntop; n3 = f3%ntop
    if (n1 <= 0_i64 .or. n2 <= 0_i64 .or. n3 <= 0_i64) return

    ctx = fc_corr3_make_metric_ctx(cfg, coord, metric)
    buf = merge(0_i32, 1_i32, cfg%d1 <= FC_KDATA)

    max_t = 1
    !$ max_t = omp_get_max_threads()
    allocate(thread_accs(max_t), thread_mp2(max_t), thread_mp3(max_t))
    do tid = 1, max_t
      call fc_corr3_accum_alloc(thread_accs(tid), acc%ntot, acc%n_zeta, acc%has_weight_im)
      call mp_init(thread_mp2(tid), cfg%d2, cfg%nbins, cfg%nubins, .false., buf)
      call mp_init(thread_mp3(tid), cfg%d3, cfg%nbins, cfg%nubins, .false., buf)
    end do

    !$omp parallel default(none) &
    !$omp shared(cfg, f1, f2, f3, ctx, ordered, quick, thread_accs, thread_mp2, thread_mp3, n1, n2, n3) &
    !$omp private(tid, i)
    tid = 1
    !$ tid = omp_get_thread_num() + 1
    !$omp do schedule(dynamic)
    do i = 1_i64, n1
      call mp_split1_2(cfg, f1, f1%top_nodes(i), f2, f2%top_nodes, n2, &
                       f3, f3%top_nodes, n3, ctx, ordered, quick, &
                       thread_mp2(tid), thread_mp3(tid), thread_accs(tid))
    end do
    !$omp end do
    !$omp end parallel

    do tid = 1, max_t
      call fc_corr3_accum_add(acc, thread_accs(tid))
      call mp_destroy(thread_mp2(tid))
      call mp_destroy(thread_mp3(tid))
      call fc_corr3_accum_destroy(thread_accs(tid))
    end do
    deallocate(thread_accs, thread_mp2, thread_mp3)
  end subroutine mp_run_dual

  subroutine fc_multipole_auto(cfg, f1, metric, coord, quick, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(inout) :: f1
    integer(i32), intent(in) :: metric, coord
    logical, intent(in) :: quick
    type(fc_corr3_accum_t), intent(inout) :: acc
    call mp_run_single(cfg, f1, f1, metric, coord, quick, acc)
  end subroutine fc_multipole_auto

  subroutine fc_multipole_cross12(cfg, f1, f2, ordered, metric, coord, quick, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(inout) :: f1, f2
    integer(i32), intent(in) :: ordered, metric, coord
    logical, intent(in) :: quick
    type(fc_corr3_accum_t), intent(inout) :: acc

    if (ordered == 0_i32) then
      call mp_run_dual(cfg, f2, f1, f2, 1_i32, metric, coord, quick, acc)
      call mp_run_single(cfg, f1, f2, metric, coord, quick, acc)
    else
      call mp_run_single(cfg, f1, f2, metric, coord, quick, acc)
    end if
  end subroutine fc_multipole_cross12

  subroutine fc_multipole_cross21(cfg, f1, f2, ordered, metric, coord, quick, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(inout) :: f1, f2
    integer(i32), intent(in) :: ordered, metric, coord
    logical, intent(in) :: quick
    type(fc_corr3_accum_t), intent(inout) :: acc

    if (ordered == 0_i32) then
      call mp_run_dual(cfg, f2, f1, f1, 1_i32, metric, coord, quick, acc)
      call mp_run_dual(cfg, f1, f2, f1, 1_i32, metric, coord, quick, acc)
      call mp_run_dual(cfg, f1, f1, f2, 1_i32, metric, coord, quick, acc)
    else
      call mp_run_dual(cfg, f1, f1, f2, 4_i32, metric, coord, quick, acc)
    end if
  end subroutine fc_multipole_cross21

  subroutine fc_multipole_cross(cfg, f1, f2, f3, ordered, metric, coord, quick, acc)
    type(fc_corr3_cfg_t), intent(in) :: cfg
    type(fc_field_t), intent(inout) :: f1, f2, f3
    integer(i32), intent(in) :: ordered, metric, coord
    logical, intent(in) :: quick
    type(fc_corr3_accum_t), intent(inout) :: acc

    select case (ordered)
    case (0_i32)
      call mp_run_dual(cfg, f2, f1, f3, 1_i32, metric, coord, quick, acc)
      call mp_run_dual(cfg, f3, f1, f2, 1_i32, metric, coord, quick, acc)
      call mp_run_dual(cfg, f1, f2, f3, 1_i32, metric, coord, quick, acc)
    case (1_i32)
      call mp_run_dual(cfg, f1, f2, f3, 1_i32, metric, coord, quick, acc)
    case (2_i32)
      call mp_run_dual(cfg, f1, f2, f3, 4_i32, metric, coord, quick, acc)
      call mp_run_dual(cfg, f3, f2, f1, 4_i32, metric, coord, quick, acc)
    case (3_i32)
      call mp_run_dual(cfg, f1, f2, f3, 4_i32, metric, coord, quick, acc)
      call mp_run_dual(cfg, f2, f1, f3, 4_i32, metric, coord, quick, acc)
    case (4_i32)
      call mp_run_dual(cfg, f1, f2, f3, 4_i32, metric, coord, quick, acc)
    end select
  end subroutine fc_multipole_cross

end module fc_multipole
