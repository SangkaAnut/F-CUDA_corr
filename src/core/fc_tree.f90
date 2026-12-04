! Flattened SoA tree and field data structures for fcorr.
! Compact float32 (sp) cell storage for w, wk, wz1, wz2, size; double (dp) positions.
module fc_tree
  use fc_kinds, only: dp, sp, i32, i64
  implicit none
  private

  public :: fc_field_t, fc_node_t

  type :: fc_node_t
    real(dp) :: x = 0.0_dp, y = 0.0_dp, z = 0.0_dp   ! 24 B (offsets 0..23)
    real(sp) :: w = 0.0_sp, size = 0.0_sp            !  8 B (offsets 24..31)
    real(sp) :: v1 = 0.0_sp, v2 = 0.0_sp             !  8 B (offsets 32..39)
    integer(i64) :: n = 0_i64                        !  8 B (offsets 40..47)
    integer(i64) :: left = 0_i64, right = 0_i64      ! 16 B (offsets 48..63)
  end type fc_node_t

  type :: fc_field_t
    logical :: active = .false.
    integer(i32) :: dtype = 0_i32
    integer(i32) :: coord = 1_i32
    integer(i64) :: nobj = 0_i64
    real(dp) :: minsize = 0.0_dp
    real(dp) :: maxsize = 0.0_dp
    integer(i32) :: sm = 2_i32
    logical :: brute = .false.
    integer(i32) :: mintop = 3_i32
    integer(i32) :: maxtop = 10_i32

    real(dp) :: center_x = 0.0_dp, center_y = 0.0_dp, center_z = 0.0_dp
    real(dp) :: sizesq = 0.0_dp
    real(dp) :: field_size = 0.0_dp

    ! Point SoA arrays (length nobj, or 1 when unused for coord/dtype)
    real(dp), allocatable :: px(:), py(:), pz(:)
    real(sp), allocatable :: pw(:), pwk(:), pwz1(:), pwz2(:)
    real(dp), allocatable :: pwpos(:)
    integer(i64), allocatable :: perm(:)

    ! Tree SoA arrays (length nnodes)
    logical :: cells_built = .false.
    integer(i64) :: ntop = 0_i64
    integer(i64) :: nnodes = 0_i64
    integer(i64), allocatable :: top_nodes(:)
    real(dp), allocatable :: cx(:), cy(:), cz(:)
    real(sp), allocatable :: cw(:), csize(:), cwk(:), cwz1(:), cwz2(:)
    integer(i64), allocatable :: cn(:), cleft(:), cright(:), cpstart(:), cpend(:)
    type(fc_node_t), allocatable :: nodes(:)

    ! Lazy O(1) leaf-sum-of-squares arrays for 3-pt multipole diagonal subtraction
    logical :: sumsq_built = .false.
    real(dp), allocatable :: csumwsq(:)
    real(dp), allocatable :: csumwksq(:)
    real(dp), allocatable :: csumwzsq_r(:), csumwzsq_i(:), csumabswzsq(:)
  end type fc_field_t

end module fc_tree
