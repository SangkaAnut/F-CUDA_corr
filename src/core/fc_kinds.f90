! Fortran kinds, TreeCorr 5.1.4 exact enum constants, and global parity switches.
! Enum values verified against reference/TreeCorr-5.1.4/include/{Position,Cell,Metric,BinType}.h
module fc_kinds
  use iso_fortran_env, only: dp => real64, sp => real32, i32 => int32, i64 => int64
  implicit none

  real(dp), parameter :: FC_PI = 3.141592653589793_dp
  real(dp), parameter :: FC_TWOPI = 2.0_dp * FC_PI
  real(dp), parameter :: FC_IOTA = 1.0e-10_dp

  ! DataType enum (include/Cell.h:37)
  integer(i32), parameter :: FC_NDATA = 0_i32
  integer(i32), parameter :: FC_KDATA = 1_i32
  integer(i32), parameter :: FC_ZDATA = 2_i32
  integer(i32), parameter :: FC_VDATA = 3_i32
  integer(i32), parameter :: FC_GDATA = 4_i32
  integer(i32), parameter :: FC_TDATA = 5_i32
  integer(i32), parameter :: FC_QDATA = 6_i32

  ! Coord enum (include/Position.h:25)
  integer(i32), parameter :: FC_FLAT   = 1_i32
  integer(i32), parameter :: FC_THREED = 2_i32
  integer(i32), parameter :: FC_SPHERE = 3_i32

  ! Metric enum (include/Metric.h:29)
  integer(i32), parameter :: FC_EUCLIDEAN = 1_i32
  integer(i32), parameter :: FC_RPERP     = 2_i32
  integer(i32), parameter :: FC_RLENS     = 3_i32
  integer(i32), parameter :: FC_ARC       = 4_i32
  integer(i32), parameter :: FC_OLDRPERP  = 5_i32
  integer(i32), parameter :: FC_PERIODIC  = 6_i32

  ! BinType enum (include/BinType.h:35)
  integer(i32), parameter :: FC_LOG          = 0_i32
  integer(i32), parameter :: FC_LINEAR       = 1_i32
  integer(i32), parameter :: FC_TWOD         = 2_i32
  integer(i32), parameter :: FC_LOGRUV       = 3_i32
  integer(i32), parameter :: FC_LOGSAS       = 4_i32
  integer(i32), parameter :: FC_LOGMULTIPOLE = 5_i32

  ! SplitMethod enum (include/Cell.h:26)
  integer(i32), parameter :: FC_MIDDLE = 0_i32
  integer(i32), parameter :: FC_MEDIAN = 1_i32
  integer(i32), parameter :: FC_MEAN   = 2_i32
  integer(i32), parameter :: FC_RANDOM = 3_i32

  ! Parity vs quirk-fix switches (default: strict TreeCorr 5.1.4 parity)
  logical :: fc_fix_upstream_quirks = .false.
  logical :: fc_treecorr_f32 = .true.

  ! GPU execution controls (precision: 0 = fp64 default, 1 = fp32 fast; deterministic: 0 = default, 1 = bitwise)
  integer(i32), parameter :: FC_GPU_FP64 = 0_i32
  integer(i32), parameter :: FC_GPU_FP32 = 1_i32
  integer(i32), save :: fc_gpu_precision = FC_GPU_FP64
  integer(i32), save :: fc_gpu_deterministic = 0_i32

contains

  pure function fc_datatype_spin(dtype) result(s)
    integer(i32), intent(in) :: dtype
    integer(i32) :: s
    select case (dtype)
    case (FC_ZDATA)
      s = 0_i32
    case (FC_VDATA)
      s = 1_i32
    case (FC_GDATA)
      s = 2_i32
    case (FC_TDATA)
      s = 3_i32
    case (FC_QDATA)
      s = 4_i32
    case default
      s = 0_i32
    end select
  end function fc_datatype_spin

end module fc_kinds
