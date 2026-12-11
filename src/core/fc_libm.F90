! Host-side glibc libm & libc PRNG bindings via iso_c_binding for exact parity.
module fc_libm
  use iso_c_binding, only: c_double, c_int
  use fc_kinds, only: dp, i64
  implicit none

  ! glibc RAND_MAX on Linux x86_64 is 2147483647 (2^31 - 1)
  integer(c_int), parameter :: FC_RAND_MAX = 2147483647_c_int

  interface
    pure function c_sqrt(x) bind(C, name='sqrt')
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: c_sqrt
    end function c_sqrt

    pure function c_log(x) bind(C, name='log')
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: c_log
    end function c_log

    pure function c_asin(x) bind(C, name='asin')
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: c_asin
    end function c_asin

    pure function c_atan2(y, x) bind(C, name='atan2')
      import :: c_double
      real(c_double), value :: y, x
      real(c_double) :: c_atan2
    end function c_atan2

    pure function c_cos(x) bind(C, name='cos')
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: c_cos
    end function c_cos

#if !(defined(FC_HAVE_SINCOS) || defined(__GLIBC__) || defined(__linux__))
    pure function c_sin(x) bind(C, name='sin')
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: c_sin
    end function c_sin
#endif

    pure function c_acos(x) bind(C, name='acos')
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: c_acos
    end function c_acos

    pure function c_tan(x) bind(C, name='tan')
      import :: c_double
      real(c_double), value :: x
      real(c_double) :: c_tan
    end function c_tan

#if defined(FC_HAVE_SINCOS) || defined(__GLIBC__) || defined(__linux__)
    ! sincos is a GNU extension; only bind it directly where glibc provides it.
    pure subroutine c_sincos(x, s, c) bind(C, name='sincos')
      import :: c_double
      real(c_double), value :: x
      real(c_double), intent(out) :: s, c
    end subroutine c_sincos
#endif

    subroutine c_srand(seed) bind(C, name='srand')
      import :: c_int
      integer(c_int), value :: seed
    end subroutine c_srand

    function c_rand() bind(C, name='rand')
      import :: c_int
      integer(c_int) :: c_rand
    end function c_rand
  end interface

contains

#if !(defined(FC_HAVE_SINCOS) || defined(__GLIBC__) || defined(__linux__))
  ! Portable fallback for platforms without GNU sincos (macOS/BSD/Windows).
  pure subroutine c_sincos(x, s, c)
    real(c_double), intent(in) :: x
    real(c_double), intent(out) :: s, c
    s = c_sin(x)
    c = c_cos(x)
  end subroutine c_sincos
#endif

  ! Replicates TreeCorr src/Cell.cpp:59-82 urand(long long seed)
  ! The critical section protects the saved 'first' flag and libc rand()/srand() state.
  function fc_urand(seed) result(r)
    integer(i64), intent(in) :: seed
    real(dp) :: r
    logical, save :: first = .true.
    integer(c_int) :: rv
    integer :: clock_count

    !$omp critical (fc_urand_lock)
    if (seed /= 0_i64) then
      call c_srand(int(seed, c_int))
      first = .false.
    else if (first) then
      call system_clock(clock_count)
      call c_srand(int(clock_count, c_int))
      first = .false.
    end if
    rv = c_rand()
    !$omp end critical (fc_urand_lock)
    r = real(rv, dp) / real(FC_RAND_MAX, dp)
  end function fc_urand

end module fc_libm
