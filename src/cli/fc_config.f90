! Configuration and command-line parser for standalone fcorr2 CLI.
! Supports YAML, JSON, params/config (+include files), [a, b] per-catalog specs, and CLI overrides.
module fc_config
  use iso_fortran_env, only: error_unit
  use fc_kinds, only: dp, i32, i64, FC_LOG, FC_LINEAR, FC_TWOD, &
                      FC_LOGRUV, FC_LOGSAS, FC_LOGMULTIPOLE, &
                      FC_EUCLIDEAN, FC_RPERP, FC_RLENS, FC_ARC, FC_OLDRPERP, FC_PERIODIC, &
                      FC_MIDDLE, FC_MEDIAN, FC_MEAN, FC_RANDOM, FC_GPU_FP64, FC_GPU_FP32
  implicit none

  integer, parameter :: MAX_FILES = 256
  integer, parameter :: MAX_STR = 512

  type :: fc_col_spec_t
    character(len=128) :: v1 = ''
    character(len=128) :: v2 = ''
    character(len=128) :: v3 = ''
    logical :: is_pair = .false.
    logical :: is_triple = .false.
  end type fc_col_spec_t

  type :: fc_cli_cfg_t
    character(len=MAX_STR) :: config_file = ''
    character(len=32) :: file_type_arg = 'auto'
    integer(i32) :: cli_verbose = -1_i32
    character(len=MAX_STR) :: cli_log_file = ''
    logical :: cli_has_log_file = .false.

    ! Input file specs
    character(len=MAX_STR) :: files1(MAX_FILES) = ''
    integer :: nfiles1 = 0
    character(len=MAX_STR) :: files2(MAX_FILES) = ''
    integer :: nfiles2 = 0
    character(len=MAX_STR) :: files3(MAX_FILES) = ''
    integer :: nfiles3 = 0
    character(len=MAX_STR) :: rfiles1(MAX_FILES) = ''
    integer :: nrfiles1 = 0
    character(len=MAX_STR) :: rfiles2(MAX_FILES) = ''
    integer :: nrfiles2 = 0
    character(len=MAX_STR) :: file_list1 = ''
    character(len=MAX_STR) :: file_list2 = ''
    character(len=MAX_STR) :: file_list3 = ''
    character(len=MAX_STR) :: rand_file_list1 = ''
    character(len=MAX_STR) :: rand_file_list2 = ''

    ! Column & unit specs
    type(fc_col_spec_t) :: x_col, y_col, z_col
    type(fc_col_spec_t) :: ra_col, dec_col, r_col
    type(fc_col_spec_t) :: w_col, wpos_col, k_col
    type(fc_col_spec_t) :: g1_col, g2_col, z1_col, z2_col
    type(fc_col_spec_t) :: v1_col, v2_col, t1_col, t2_col, q1_col, q2_col
    character(len=32) :: x_units = '', y_units = ''
    character(len=32) :: ra_units = '', dec_units = ''
    character(len=32) :: sep_units = ''

    integer(i64) :: first_row = 1_i64
    integer(i64) :: last_row = -1_i64

    ! Binning / correlation parameters
    real(dp) :: min_sep = -1.0_dp
    real(dp) :: max_sep = -1.0_dp
    real(dp) :: bin_size = -1.0_dp
    integer(i32) :: nbins = -1_i32
    logical :: has_min_sep = .false., has_max_sep = .false.
    logical :: has_bin_size = .false., has_nbins = .false.

    real(dp) :: bin_slop = -1.0_dp
    real(dp) :: angle_slop = -1.0_dp
    logical :: has_bin_slop = .false., has_angle_slop = .false.
    logical :: brute = .false.
    integer(i32) :: bin_type = FC_LOG
    logical :: has_bin_type = .false.
    character(len=16) :: bin_type_str = 'Log'

    ! 3-point binning parameters
    real(dp) :: min_u = -huge(0.0_dp), max_u = huge(0.0_dp), ubin_size = -1.0_dp
    integer(i32) :: nubins = -1_i32
    logical :: has_min_u = .false., has_max_u = .false., has_ubin_size = .false., has_nubins = .false.
    real(dp) :: min_v = -huge(0.0_dp), max_v = huge(0.0_dp), vbin_size = -1.0_dp
    integer(i32) :: nvbins = -1_i32
    logical :: has_min_v = .false., has_max_v = .false., has_vbin_size = .false., has_nvbins = .false.
    real(dp) :: min_phi = -huge(0.0_dp), max_phi = huge(0.0_dp), phi_bin_size = -1.0_dp
    integer(i32) :: nphi_bins = -1_i32
    logical :: has_min_phi = .false., has_max_phi = .false., has_phi_bin_size = .false., has_nphi_bins = .false.
    character(len=32) :: phi_units = ''
    integer(i32) :: max_n = -1_i32
    logical :: has_max_n = .false.
    logical :: ordered = .true.
    integer(i32) :: metric = FC_EUCLIDEAN
    character(len=32) :: metric_str = 'Euclidean'
    integer(i32) :: split_method = FC_MEAN
    integer(i32) :: min_top = -1_i32
    integer(i32) :: max_top = 10_i32

    real(dp) :: min_rpar = -huge(0.0_dp)
    real(dp) :: max_rpar = huge(0.0_dp)
    logical :: has_min_rpar = .false., has_max_rpar = .false.

    real(dp) :: xperiod = 0.0_dp, yperiod = 0.0_dp, zperiod = 0.0_dp
    integer(i32) :: precision = 4_i32
    integer(i32) :: verbose = 1_i32
    integer(i32) :: num_threads = 0_i32
    ! Raw (lower-cased) gpu_precision / gpu_deterministic values from config or key=value
    ! overrides; validated by resolve_gpu_controls (last assignment wins, '' = not given).
    character(len=64) :: gpu_precision = ''
    character(len=64) :: gpu_deterministic_raw = ''
    integer(i32) :: gpu_deterministic = -1_i32
    character(len=32) :: m2_uform = 'Crittenden'
    character(len=32) :: nn_statistic = 'compensated'
    character(len=32) :: nk_statistic = '', ng_statistic = ''
    character(len=32) :: nz_statistic = '', nv_statistic = ''
    character(len=32) :: nt_statistic = '', nq_statistic = ''

    ! Output filenames (empty = disabled)
    character(len=MAX_STR) :: nn_file_name = '', nk_file_name = '', kk_file_name = ''
    character(len=MAX_STR) :: ng_file_name = '', kg_file_name = '', gg_file_name = ''
    character(len=MAX_STR) :: nz_file_name = '', kz_file_name = '', zz_file_name = ''
    character(len=MAX_STR) :: nv_file_name = '', kv_file_name = '', vv_file_name = ''
    character(len=MAX_STR) :: nt_file_name = '', kt_file_name = '', tt_file_name = ''
    character(len=MAX_STR) :: nq_file_name = '', kq_file_name = '', qq_file_name = ''
    character(len=MAX_STR) :: m2_file_name = '', nm_file_name = '', norm_file_name = ''

    ! 3-point statistics & outputs
    character(len=32) :: nnn_statistic = 'compensated', m3_uform = 'Crittenden'
    character(len=MAX_STR) :: nnn_file_name = '', kkk_file_name = '', ggg_file_name = ''
    character(len=MAX_STR) :: nnk_file_name = '', nkn_file_name = '', knn_file_name = ''
    character(len=MAX_STR) :: nkk_file_name = '', knk_file_name = '', kkn_file_name = ''
    character(len=MAX_STR) :: nng_file_name = '', ngn_file_name = '', gnn_file_name = ''
    character(len=MAX_STR) :: ngg_file_name = '', gng_file_name = '', ggn_file_name = ''
    character(len=MAX_STR) :: kkg_file_name = '', kgk_file_name = '', gkk_file_name = ''
    character(len=MAX_STR) :: kgg_file_name = '', gkg_file_name = '', ggk_file_name = ''
    character(len=MAX_STR) :: m3_file_name = ''
  end type fc_cli_cfg_t

contains

  pure function to_lower(s) result(res)
    character(len=*), intent(in) :: s
    character(len=len(s)) :: res
    integer :: i, ic
    res = s
    do i = 1, len(s)
      ic = iachar(s(i:i))
      if (ic >= iachar('A') .and. ic <= iachar('Z')) then
        res(i:i) = achar(ic + 32)
      end if
    end do
  end function to_lower

  pure function strip_quotes(s) result(res)
    character(len=*), intent(in) :: s
    character(len=len(s)) :: res
    character(len=len(s)) :: t
    integer :: n
    t = adjustl(s)
    n = len_trim(t)
    if (n >= 2) then
      if ((t(1:1) == '"' .and. t(n:n) == '"') .or. &
          (t(1:1) == "'" .and. t(n:n) == "'")) then
        if (n == 2) then
          t = ''
        else
          t = t(2:n-1)
        end if
      end if
    end if
    res = trim(adjustl(t))
  end function strip_quotes

  subroutine strip_comment(line, is_json, out_line)
    character(len=*), intent(in) :: line
    logical, intent(in) :: is_json
    character(len=*), intent(out) :: out_line
    integer :: i, n
    logical :: in_sq, in_dq

    out_line = line
    if (is_json) return
    in_sq = .false.
    in_dq = .false.
    n = len_trim(line)
    do i = 1, n
      if (line(i:i) == "'" .and. .not. in_dq) then
        in_sq = .not. in_sq
      else if (line(i:i) == '"' .and. .not. in_sq) then
        in_dq = .not. in_dq
      else if (line(i:i) == '#' .and. .not. in_sq .and. .not. in_dq) then
        if (i == 1) then
          out_line = ''
        else
          out_line = line(1:i-1)
        end if
        return
      end if
    end do
  end subroutine strip_comment

  subroutine parse_list_tokens(val, items, nitems)
    character(len=*), intent(in) :: val
    character(len=*), intent(out) :: items(:)
    integer, intent(out) :: nitems

    character(len=MAX_STR*4) :: buf
    integer :: i, n, tok_start
    logical :: in_tok, has_bracket

    nitems = 0
    buf = adjustl(val)
    n = len_trim(buf)
    if (n == 0) return

    has_bracket = .false.
    if (buf(1:1) == '[' .and. buf(n:n) == ']') then
      buf = buf(2:n-1)
      has_bracket = .true.
    end if

    n = len_trim(buf)
    in_tok = .false.
    tok_start = 1
    do i = 1, n + 1
      if (i <= n) then
        if (buf(i:i) /= ',' .and. buf(i:i) /= ' ' .and. buf(i:i) /= achar(9)) then
          if (.not. in_tok) then
            in_tok = .true.
            tok_start = i
          end if
        else if (in_tok) then
          if (nitems < size(items)) then
            nitems = nitems + 1
            items(nitems) = strip_quotes(buf(tok_start:i-1))
          end if
          in_tok = .false.
        end if
      else if (in_tok) then
        if (nitems < size(items)) then
          nitems = nitems + 1
          items(nitems) = strip_quotes(buf(tok_start:n))
        end if
      end if
    end do
    if (.not. has_bracket .and. nitems == 0) then
      items(1) = strip_quotes(buf)
      if (len_trim(items(1)) > 0) nitems = 1
    end if
  end subroutine parse_list_tokens

  subroutine set_col_spec(spec, raw_val)
    type(fc_col_spec_t), intent(inout) :: spec
    character(len=*), intent(in) :: raw_val
    character(len=128) :: toks(8)
    integer :: nt

    call parse_list_tokens(raw_val, toks, nt)
    if (nt <= 0) then
      spec%v1 = ''; spec%v2 = ''; spec%v3 = ''
      spec%is_pair = .false.; spec%is_triple = .false.
    else if (nt == 1) then
      spec%v1 = toks(1)
      spec%v2 = toks(1)
      spec%v3 = toks(1)
      spec%is_pair = .false.; spec%is_triple = .false.
    else if (nt == 2) then
      spec%v1 = toks(1)
      spec%v2 = toks(2)
      spec%v3 = toks(2)
      spec%is_pair = .true.; spec%is_triple = .false.
    else
      spec%v1 = toks(1)
      spec%v2 = toks(2)
      spec%v3 = toks(3)
      spec%is_pair = .true.; spec%is_triple = .true.
    end if
  end subroutine set_col_spec

  pure function parse_bool_val(s) result(b)
    character(len=*), intent(in) :: s
    logical :: b
    character(len=64) :: lo
    lo = to_lower(strip_quotes(s))
    b = (trim(lo) == 'true' .or. trim(lo) == '1' .or. trim(lo) == 'yes' .or. trim(lo) == 't')
  end function parse_bool_val

  ! Strict boolean parser shared with the Python backend: 1/true/yes/on/t -> .true.,
  ! 0/false/no/off/f -> .false. (case-insensitive, trimmed, quotes stripped); else ok = .false.
  pure subroutine parse_bool_strict(raw, val, ok)
    character(len=*), intent(in) :: raw
    logical, intent(out) :: val, ok
    character(len=64) :: lo
    lo = to_lower(strip_quotes(raw))
    val = .false.
    ok = .true.
    select case (trim(lo))
    case ('1', 'true', 'yes', 'on', 't')
      val = .true.
    case ('0', 'false', 'no', 'off', 'f')
      val = .false.
    case default
      ok = .false.
    end select
  end subroutine parse_bool_strict

  ! Strict GPU precision parser: fp64 -> FC_GPU_FP64, fp32 -> FC_GPU_FP32; else ok = .false.
  pure subroutine parse_gpu_precision_strict(raw, mode, ok)
    character(len=*), intent(in) :: raw
    integer(i32), intent(out) :: mode
    logical, intent(out) :: ok
    character(len=64) :: lo
    lo = to_lower(strip_quotes(raw))
    mode = FC_GPU_FP64
    ok = .true.
    select case (trim(lo))
    case ('fp64')
      mode = FC_GPU_FP64
    case ('fp32')
      mode = FC_GPU_FP32
    case default
      ok = .false.
    end select
  end subroutine parse_gpu_precision_strict

  ! Resolve GPU precision/determinism exactly like fcorr.install() in Python:
  ! explicit config/CLI keys win and an invalid explicit value is fatal (stderr + stop 1);
  ! otherwise FCORR_GPU_PRECISION / FCORR_GPU_DETERMINISTIC are read, and an invalid
  ! environment value prints a warning to stderr and falls back to fp64 / 0.
  subroutine resolve_gpu_controls(cfg, prec_mode, det_flag)
    type(fc_cli_cfg_t), intent(in) :: cfg
    integer(i32), intent(out) :: prec_mode, det_flag
    character(len=256) :: env_val
    integer :: env_stat
    logical :: ok, bval

    prec_mode = FC_GPU_FP64
    det_flag = 0_i32

    if (len_trim(cfg%gpu_precision) > 0) then
      call parse_gpu_precision_strict(cfg%gpu_precision, prec_mode, ok)
      if (.not. ok) then
        write(error_unit, '(a,a,a)') "ERROR: invalid gpu_precision value '", trim(cfg%gpu_precision), &
            "'; expected fp64 or fp32."
        stop 1
      end if
    else
      env_val = ''
      call get_environment_variable('FCORR_GPU_PRECISION', env_val, status=env_stat)
      if (env_stat /= 1 .and. len_trim(env_val) > 0) then
        call parse_gpu_precision_strict(env_val, prec_mode, ok)
        if (env_stat /= 0) ok = .false.
        if (.not. ok) then
          write(error_unit, '(a,a,a)') "WARNING: ignoring invalid FCORR_GPU_PRECISION='", &
              trim(adjustl(env_val)), "'; expected fp64 or fp32. Falling back to fp64."
          prec_mode = FC_GPU_FP64
        end if
      end if
    end if

    if (len_trim(cfg%gpu_deterministic_raw) > 0) then
      call parse_bool_strict(cfg%gpu_deterministic_raw, bval, ok)
      if (.not. ok) then
        write(error_unit, '(a,a,a)') "ERROR: invalid gpu_deterministic value '", &
            trim(cfg%gpu_deterministic_raw), "'; expected 1/true/yes/on/t or 0/false/no/off/f."
        stop 1
      end if
      det_flag = merge(1_i32, 0_i32, bval)
    else
      env_val = ''
      call get_environment_variable('FCORR_GPU_DETERMINISTIC', env_val, status=env_stat)
      if (env_stat /= 1 .and. len_trim(env_val) > 0) then
        call parse_bool_strict(env_val, bval, ok)
        if (env_stat /= 0) ok = .false.
        if (ok) then
          det_flag = merge(1_i32, 0_i32, bval)
        else
          write(error_unit, '(a,a,a)') "WARNING: ignoring invalid FCORR_GPU_DETERMINISTIC='", &
              trim(adjustl(env_val)), "'; expected 1/true/yes/on/t or 0/false/no/off/f. Falling back to 0."
          det_flag = 0_i32
        end if
      end if
    end if
  end subroutine resolve_gpu_controls

  subroutine set_file_array(arr, cnt, raw_val, append)
    character(len=*), intent(inout) :: arr(:)
    integer, intent(inout) :: cnt
    character(len=*), intent(in) :: raw_val
    logical, intent(in) :: append
    character(len=MAX_STR) :: toks(MAX_FILES)
    integer :: nt, i

    if (.not. append) cnt = 0
    call parse_list_tokens(raw_val, toks, nt)
    do i = 1, nt
      if (cnt < size(arr) .and. len_trim(toks(i)) > 0) then
        cnt = cnt + 1
        arr(cnt) = toks(i)
      end if
    end do
  end subroutine set_file_array

  subroutine apply_kv(cfg, raw_key, raw_val, append_files)
    type(fc_cli_cfg_t), intent(inout) :: cfg
    character(len=*), intent(in) :: raw_key, raw_val
    logical, intent(in) :: append_files

    character(len=128) :: k, lv
    character(len=MAX_STR) :: v
    integer :: ios
    real(dp) :: rv
    integer(i32) :: iv
    integer(i64) :: iv64
    logical :: bool_v, ok_v

    k = to_lower(strip_quotes(raw_key))
    v = strip_quotes(raw_val)
    ! Strip trailing JSON comma if present
    if (len_trim(v) > 0) then
      if (v(len_trim(v):len_trim(v)) == ',') then
        v = strip_quotes(v(1:len_trim(v)-1))
      end if
    end if
    lv = to_lower(trim(v))
    if (trim(lv) == 'none' .or. trim(lv) == 'null') v = ''

    select case (trim(k))
    case ('file_name'); call set_file_array(cfg%files1, cfg%nfiles1, v, append_files)
    case ('file_name2'); call set_file_array(cfg%files2, cfg%nfiles2, v, append_files)
    case ('file_name3'); call set_file_array(cfg%files3, cfg%nfiles3, v, append_files)
    case ('rand_file_name'); call set_file_array(cfg%rfiles1, cfg%nrfiles1, v, append_files)
    case ('rand_file_name2'); call set_file_array(cfg%rfiles2, cfg%nrfiles2, v, append_files)
    case ('file_list'); cfg%file_list1 = trim(v)
    case ('file_list2'); cfg%file_list2 = trim(v)
    case ('file_list3'); cfg%file_list3 = trim(v)
    case ('rand_file_list'); cfg%rand_file_list1 = trim(v)
    case ('rand_file_list2'); cfg%rand_file_list2 = trim(v)

    case ('x_col'); call set_col_spec(cfg%x_col, v)
    case ('y_col'); call set_col_spec(cfg%y_col, v)
    case ('z_col'); call set_col_spec(cfg%z_col, v)
    case ('ra_col'); call set_col_spec(cfg%ra_col, v)
    case ('dec_col'); call set_col_spec(cfg%dec_col, v)
    case ('r_col'); call set_col_spec(cfg%r_col, v)
    case ('w_col'); call set_col_spec(cfg%w_col, v)
    case ('wpos_col'); call set_col_spec(cfg%wpos_col, v)
    case ('k_col'); call set_col_spec(cfg%k_col, v)
    case ('g1_col'); call set_col_spec(cfg%g1_col, v)
    case ('g2_col'); call set_col_spec(cfg%g2_col, v)
    case ('z1_col'); call set_col_spec(cfg%z1_col, v)
    case ('z2_col'); call set_col_spec(cfg%z2_col, v)
    case ('v1_col'); call set_col_spec(cfg%v1_col, v)
    case ('v2_col'); call set_col_spec(cfg%v2_col, v)
    case ('t1_col'); call set_col_spec(cfg%t1_col, v)
    case ('t2_col'); call set_col_spec(cfg%t2_col, v)
    case ('q1_col'); call set_col_spec(cfg%q1_col, v)
    case ('q2_col'); call set_col_spec(cfg%q2_col, v)

    case ('x_units'); cfg%x_units = trim(v)
    case ('y_units'); cfg%y_units = trim(v)
    case ('ra_units'); cfg%ra_units = trim(v)
    case ('dec_units'); cfg%dec_units = trim(v)
    case ('sep_units'); cfg%sep_units = trim(v)

    case ('first_row')
      read(v, *, iostat=ios) iv64
      if (ios == 0) cfg%first_row = iv64
    case ('last_row')
      read(v, *, iostat=ios) iv64
      if (ios == 0) cfg%last_row = iv64

    case ('min_sep')
      read(v, *, iostat=ios) rv
      if (ios == 0) then; cfg%min_sep = rv; cfg%has_min_sep = .true.; end if
    case ('max_sep')
      read(v, *, iostat=ios) rv
      if (ios == 0) then; cfg%max_sep = rv; cfg%has_max_sep = .true.; end if
    case ('bin_size')
      read(v, *, iostat=ios) rv
      if (ios == 0) then; cfg%bin_size = rv; cfg%has_bin_size = .true.; end if
    case ('nbins')
      if (len_trim(v) == 0) then
        cfg%has_nbins = .false.
      else
        read(v, *, iostat=ios) iv
        if (ios == 0) then; cfg%nbins = iv; cfg%has_nbins = .true.; end if
      end if
    case ('min_u')
      read(v, *, iostat=ios) rv
      if (ios == 0) then; cfg%min_u = rv; cfg%has_min_u = .true.; end if
    case ('max_u')
      read(v, *, iostat=ios) rv
      if (ios == 0) then; cfg%max_u = rv; cfg%has_max_u = .true.; end if
    case ('ubin_size')
      read(v, *, iostat=ios) rv
      if (ios == 0) then; cfg%ubin_size = rv; cfg%has_ubin_size = .true.; end if
    case ('nubins')
      read(v, *, iostat=ios) iv
      if (ios == 0) then; cfg%nubins = iv; cfg%has_nubins = .true.; end if
    case ('min_v')
      read(v, *, iostat=ios) rv
      if (ios == 0) then; cfg%min_v = rv; cfg%has_min_v = .true.; end if
    case ('max_v')
      read(v, *, iostat=ios) rv
      if (ios == 0) then; cfg%max_v = rv; cfg%has_max_v = .true.; end if
    case ('vbin_size')
      read(v, *, iostat=ios) rv
      if (ios == 0) then; cfg%vbin_size = rv; cfg%has_vbin_size = .true.; end if
    case ('nvbins')
      read(v, *, iostat=ios) iv
      if (ios == 0) then; cfg%nvbins = iv; cfg%has_nvbins = .true.; end if
    case ('min_phi')
      read(v, *, iostat=ios) rv
      if (ios == 0) then; cfg%min_phi = rv; cfg%has_min_phi = .true.; end if
    case ('max_phi')
      read(v, *, iostat=ios) rv
      if (ios == 0) then; cfg%max_phi = rv; cfg%has_max_phi = .true.; end if
    case ('phi_bin_size')
      read(v, *, iostat=ios) rv
      if (ios == 0) then; cfg%phi_bin_size = rv; cfg%has_phi_bin_size = .true.; end if
    case ('nphi_bins')
      read(v, *, iostat=ios) iv
      if (ios == 0) then; cfg%nphi_bins = iv; cfg%has_nphi_bins = .true.; end if
    case ('phi_units'); cfg%phi_units = trim(v)
    case ('max_n')
      read(v, *, iostat=ios) iv
      if (ios == 0) then; cfg%max_n = iv; cfg%has_max_n = .true.; end if
    case ('ordered')
      cfg%ordered = parse_bool_val(v)
    case ('bin_slop')
      read(v, *, iostat=ios) rv
      if (ios == 0) then; cfg%bin_slop = rv; cfg%has_bin_slop = .true.; end if
    case ('angle_slop')
      read(v, *, iostat=ios) rv
      if (ios == 0) then; cfg%angle_slop = rv; cfg%has_angle_slop = .true.; end if
    case ('brute')
      cfg%brute = parse_bool_val(v)
    case ('bin_type')
      if (trim(lv) == 'log') then
        cfg%bin_type = FC_LOG; cfg%bin_type_str = 'Log'; cfg%has_bin_type = .true.
      else if (trim(lv) == 'linear') then
        cfg%bin_type = FC_LINEAR; cfg%bin_type_str = 'Linear'; cfg%has_bin_type = .true.
      else if (trim(lv) == 'twod') then
        cfg%bin_type = FC_TWOD; cfg%bin_type_str = 'TwoD'; cfg%has_bin_type = .true.
      else if (trim(lv) == 'logruv') then
        cfg%bin_type = FC_LOGRUV; cfg%bin_type_str = 'LogRUV'; cfg%has_bin_type = .true.
      else if (trim(lv) == 'logsas') then
        cfg%bin_type = FC_LOGSAS; cfg%bin_type_str = 'LogSAS'; cfg%has_bin_type = .true.
      else if (trim(lv) == 'logmultipole') then
        cfg%bin_type = FC_LOGMULTIPOLE; cfg%bin_type_str = 'LogMultipole'; cfg%has_bin_type = .true.
      end if
    case ('metric')
      if (trim(lv) == 'euclidean') then
        cfg%metric = FC_EUCLIDEAN; cfg%metric_str = 'Euclidean'
      else if (trim(lv) == 'rperp' .or. trim(lv) == 'fisherrperp') then
        cfg%metric = FC_RPERP; cfg%metric_str = trim(v)
      else if (trim(lv) == 'oldrperp') then
        cfg%metric = FC_OLDRPERP; cfg%metric_str = 'OldRperp'
      else if (trim(lv) == 'rlens') then
        cfg%metric = FC_RLENS; cfg%metric_str = 'Rlens'
      else if (trim(lv) == 'arc') then
        cfg%metric = FC_ARC; cfg%metric_str = 'Arc'
      else if (trim(lv) == 'periodic') then
        cfg%metric = FC_PERIODIC; cfg%metric_str = 'Periodic'
      end if
    case ('split_method')
      if (trim(lv) == 'middle') then
        cfg%split_method = FC_MIDDLE
      else if (trim(lv) == 'median') then
        cfg%split_method = FC_MEDIAN
      else if (trim(lv) == 'mean') then
        cfg%split_method = FC_MEAN
      else if (trim(lv) == 'random') then
        cfg%split_method = FC_RANDOM
      end if
    case ('min_top')
      read(v, *, iostat=ios) iv
      if (ios == 0) cfg%min_top = iv
    case ('max_top')
      read(v, *, iostat=ios) iv
      if (ios == 0) cfg%max_top = iv
    case ('min_rpar')
      read(v, *, iostat=ios) rv
      if (ios == 0) then; cfg%min_rpar = rv; cfg%has_min_rpar = .true.; end if
    case ('max_rpar')
      read(v, *, iostat=ios) rv
      if (ios == 0) then; cfg%max_rpar = rv; cfg%has_max_rpar = .true.; end if
    case ('period')
      read(v, *, iostat=ios) rv
      if (ios == 0) then
        cfg%xperiod = rv; cfg%yperiod = rv; cfg%zperiod = rv
      end if
    case ('xperiod')
      read(v, *, iostat=ios) rv
      if (ios == 0) cfg%xperiod = rv
    case ('yperiod')
      read(v, *, iostat=ios) rv
      if (ios == 0) cfg%yperiod = rv
    case ('zperiod')
      read(v, *, iostat=ios) rv
      if (ios == 0) cfg%zperiod = rv
    case ('precision')
      read(v, *, iostat=ios) iv
      if (ios == 0) cfg%precision = iv
    case ('verbose')
      read(v, *, iostat=ios) iv
      if (ios == 0) cfg%verbose = iv
    case ('num_threads')
      read(v, *, iostat=ios) iv
      if (ios == 0) cfg%num_threads = iv
    case ('gpu_precision')
      cfg%gpu_precision = to_lower(trim(adjustl(v)))
    case ('gpu_deterministic')
      ! Stored raw and validated strictly in resolve_gpu_controls (invalid explicit value = fatal).
      cfg%gpu_deterministic_raw = to_lower(trim(adjustl(v)))
      cfg%gpu_deterministic = -1_i32
      if (len_trim(cfg%gpu_deterministic_raw) > 0) then
        call parse_bool_strict(cfg%gpu_deterministic_raw, bool_v, ok_v)
        if (ok_v) cfg%gpu_deterministic = merge(1_i32, 0_i32, bool_v)
      end if
    case ('m2_uform'); cfg%m2_uform = trim(v)
    case ('m3_uform'); cfg%m3_uform = trim(v)
    case ('nnn_statistic'); cfg%nnn_statistic = to_lower(trim(v))
    case ('nn_statistic'); cfg%nn_statistic = to_lower(trim(v))
    case ('nk_statistic'); cfg%nk_statistic = to_lower(trim(v))
    case ('ng_statistic'); cfg%ng_statistic = to_lower(trim(v))
    case ('nz_statistic'); cfg%nz_statistic = to_lower(trim(v))
    case ('nv_statistic'); cfg%nv_statistic = to_lower(trim(v))
    case ('nt_statistic'); cfg%nt_statistic = to_lower(trim(v))
    case ('nq_statistic'); cfg%nq_statistic = to_lower(trim(v))

    case ('nn_file_name'); cfg%nn_file_name = trim(v)
    case ('nk_file_name'); cfg%nk_file_name = trim(v)
    case ('kk_file_name'); cfg%kk_file_name = trim(v)
    case ('ng_file_name'); cfg%ng_file_name = trim(v)
    case ('kg_file_name'); cfg%kg_file_name = trim(v)
    case ('gg_file_name'); cfg%gg_file_name = trim(v)
    case ('nz_file_name'); cfg%nz_file_name = trim(v)
    case ('kz_file_name'); cfg%kz_file_name = trim(v)
    case ('zz_file_name'); cfg%zz_file_name = trim(v)
    case ('nv_file_name'); cfg%nv_file_name = trim(v)
    case ('kv_file_name'); cfg%kv_file_name = trim(v)
    case ('vv_file_name'); cfg%vv_file_name = trim(v)
    case ('nt_file_name'); cfg%nt_file_name = trim(v)
    case ('kt_file_name'); cfg%kt_file_name = trim(v)
    case ('tt_file_name'); cfg%tt_file_name = trim(v)
    case ('nq_file_name'); cfg%nq_file_name = trim(v)
    case ('kq_file_name'); cfg%kq_file_name = trim(v)
    case ('qq_file_name'); cfg%qq_file_name = trim(v)
    case ('m2_file_name'); cfg%m2_file_name = trim(v)
    case ('nm_file_name'); cfg%nm_file_name = trim(v)
    case ('norm_file_name'); cfg%norm_file_name = trim(v)
    case ('nnn_file_name'); cfg%nnn_file_name = trim(v)
    case ('kkk_file_name'); cfg%kkk_file_name = trim(v)
    case ('ggg_file_name'); cfg%ggg_file_name = trim(v)
    case ('nnk_file_name'); cfg%nnk_file_name = trim(v)
    case ('nkn_file_name'); cfg%nkn_file_name = trim(v)
    case ('knn_file_name'); cfg%knn_file_name = trim(v)
    case ('nkk_file_name'); cfg%nkk_file_name = trim(v)
    case ('knk_file_name'); cfg%knk_file_name = trim(v)
    case ('kkn_file_name'); cfg%kkn_file_name = trim(v)
    case ('nng_file_name'); cfg%nng_file_name = trim(v)
    case ('ngn_file_name'); cfg%ngn_file_name = trim(v)
    case ('gnn_file_name'); cfg%gnn_file_name = trim(v)
    case ('ngg_file_name'); cfg%ngg_file_name = trim(v)
    case ('gng_file_name'); cfg%gng_file_name = trim(v)
    case ('ggn_file_name'); cfg%ggn_file_name = trim(v)
    case ('kkg_file_name'); cfg%kkg_file_name = trim(v)
    case ('kgk_file_name'); cfg%kgk_file_name = trim(v)
    case ('gkk_file_name'); cfg%gkk_file_name = trim(v)
    case ('kgg_file_name'); cfg%kgg_file_name = trim(v)
    case ('gkg_file_name'); cfg%gkg_file_name = trim(v)
    case ('ggk_file_name'); cfg%ggk_file_name = trim(v)
    case ('m3_file_name'); cfg%m3_file_name = trim(v)
    case default
      continue
    end select
  end subroutine apply_kv

  recursive subroutine read_config_file(cfg, path, ftype)
    type(fc_cli_cfg_t), intent(inout) :: cfg
    character(len=*), intent(in) :: path, ftype

    integer :: u, ios, idx_c, idx_e, sep_pos, ln
    character(len=MAX_STR*2) :: raw, line, val_accum
    character(len=128) :: cur_key, ext
    logical :: is_json, is_yaml, in_block_list, first_item

    ext = to_lower(trim(ftype))
    if (trim(ext) == 'auto') then
      ln = len_trim(path)
      if (ln >= 5 .and. to_lower(path(ln-4:ln)) == '.yaml') then
        ext = 'yaml'
      else if (ln >= 4 .and. to_lower(path(ln-3:ln)) == '.yml') then
        ext = 'yaml'
      else if (ln >= 5 .and. to_lower(path(ln-4:ln)) == '.json') then
        ext = 'json'
      else
        ext = 'params'
      end if
    end if
    is_json = (trim(ext) == 'json')
    is_yaml = (trim(ext) == 'yaml')

    open(newunit=u, file=trim(path), status='old', action='read', iostat=ios)
    if (ios /= 0) then
      write(0, '(a,a)') 'ERROR: Cannot open config file: ', trim(path)
      stop 1
    end if

    in_block_list = .false.
    cur_key = ''
    val_accum = ''
    first_item = .true.

    do
      read(u, '(a)', iostat=ios) raw
      if (ios /= 0) exit
      call strip_comment(raw, is_json, line)
      line = adjustl(line)
      ln = len_trim(line)
      if (ln == 0) cycle
      if (is_json .and. (line(1:1) == '{' .or. line(1:1) == '}')) cycle

      ! Handle +include directive (.config/.params)
      if (line(1:1) == '+') then
        if (in_block_list) then
          call apply_kv(cfg, cur_key, val_accum, .false.)
          in_block_list = .false.
        end if
        call read_config_file(cfg, strip_quotes(line(2:ln)), 'auto')
        cycle
      end if

      ! Handle YAML block list continuation "- item"
      if (is_yaml .and. ln >= 2 .and. line(1:2) == '- ') then
        if (.not. in_block_list) then
          in_block_list = .true.
          first_item = .true.
          val_accum = ''
        end if
        if (first_item) then
          val_accum = strip_quotes(line(3:ln))
          first_item = .false.
        else
          val_accum = trim(val_accum) // ' ' // trim(strip_quotes(line(3:ln)))
        end if
        cycle
      else if (in_block_list) then
        call apply_kv(cfg, cur_key, val_accum, .false.)
        in_block_list = .false.
      end if

      idx_c = index(line, ':')
      idx_e = index(line, '=')
      if (is_yaml .or. is_json) then
        sep_pos = idx_c
      else
        if (idx_e > 0 .and. (idx_c == 0 .or. idx_e < idx_c)) then
          sep_pos = idx_e
        else
          sep_pos = idx_c
        end if
      end if

      if (sep_pos > 1) then
        cur_key = strip_quotes(line(1:sep_pos-1))
        val_accum = adjustl(line(sep_pos+1:ln))
        if (len_trim(val_accum) == 0 .and. is_yaml) then
          in_block_list = .true.
          first_item = .true.
          val_accum = ''
        else
          call apply_kv(cfg, cur_key, val_accum, .false.)
        end if
      end if
    end do

    if (in_block_list) then
      call apply_kv(cfg, cur_key, val_accum, .false.)
    end if
    close(u)
  end subroutine read_config_file

  subroutine expand_file_list(list_path, arr, cnt)
    character(len=*), intent(in) :: list_path
    character(len=*), intent(inout) :: arr(:)
    integer, intent(inout) :: cnt
    integer :: u, ios
    character(len=MAX_STR) :: line

    if (len_trim(list_path) == 0) return
    open(newunit=u, file=trim(list_path), status='old', action='read', iostat=ios)
    if (ios /= 0) then
      write(0, '(a,a)') 'ERROR: Cannot open file_list: ', trim(list_path)
      stop 1
    end if
    cnt = 0
    do
      read(u, '(a)', iostat=ios) line
      if (ios /= 0) exit
      line = adjustl(line)
      if (len_trim(line) == 0 .or. line(1:1) == '#') cycle
      if (cnt < size(arr)) then
        cnt = cnt + 1
        arr(cnt) = trim(line)
      end if
    end do
    close(u)
  end subroutine expand_file_list

  subroutine parse_cli_args(cfg, prog_name)
    type(fc_cli_cfg_t), intent(out) :: cfg
    character(len=*), intent(in), optional :: prog_name
    integer :: nargs, i, eq_pos
    character(len=MAX_STR) :: arg, ov_keys(64), ov_vals(64)
    character(len=32) :: pname
    integer :: n_ov, ios

    pname = 'fcorr2'
    if (present(prog_name)) pname = prog_name
    if (trim(pname) == 'fcorr3') then
      cfg%bin_type = FC_LOGSAS
      cfg%bin_type_str = 'LogSAS'
    end if

    nargs = command_argument_count()
    n_ov = 0
    i = 1
    do while (i <= nargs)
      call get_command_argument(i, arg)
      if (trim(arg) == '-h' .or. trim(arg) == '--help') then
        write(*, '(a,a,a)') 'Usage: ', trim(pname), &
            ' config_file [key=value ...] [-v 0..3] [-l log_file] [-f auto|yaml|json|params] [--version]'
        stop 0
      else if (trim(arg) == '--version') then
        write(*, '(a,a)') trim(pname), ' (fcorr compatible with TreeCorr 5.1.4)'
        if (len_trim(cfg%config_file) == 0 .and. i == nargs) stop 0
      else if (trim(arg) == '-v' .or. trim(arg) == '--verbosity') then
        if (i + 1 <= nargs) then
          i = i + 1
          call get_command_argument(i, arg)
          read(arg, *, iostat=ios) cfg%cli_verbose
        end if
      else if (trim(arg) == '-l' .or. trim(arg) == '--log_file') then
        if (i + 1 <= nargs) then
          i = i + 1
          call get_command_argument(i, cfg%cli_log_file)
          cfg%cli_has_log_file = .true.
        end if
      else if (trim(arg) == '-f' .or. trim(arg) == '--file_type') then
        if (i + 1 <= nargs) then
          i = i + 1
          call get_command_argument(i, cfg%file_type_arg)
        end if
      else
        eq_pos = index(arg, '=')
        if (len_trim(cfg%config_file) == 0 .and. eq_pos == 0) then
          cfg%config_file = trim(arg)
        else if (eq_pos > 1) then
          if (n_ov < size(ov_keys)) then
            n_ov = n_ov + 1
            ov_keys(n_ov) = trim(arg(1:eq_pos-1))
            ov_vals(n_ov) = trim(arg(eq_pos+1:))
          end if
        end if
      end if
      i = i + 1
    end do

    if (len_trim(cfg%config_file) == 0) then
      write(0, '(a,a,a)') 'Usage: ', trim(pname), ' config_file [key=value ...]'
      stop 1
    end if

    call read_config_file(cfg, cfg%config_file, cfg%file_type_arg)
    do i = 1, n_ov
      call apply_kv(cfg, ov_keys(i), ov_vals(i), .false.)
    end do

    if (cfg%cli_verbose >= 0) cfg%verbose = cfg%cli_verbose
    if (len_trim(cfg%file_list1) > 0) call expand_file_list(cfg%file_list1, cfg%files1, cfg%nfiles1)
    if (len_trim(cfg%file_list2) > 0) call expand_file_list(cfg%file_list2, cfg%files2, cfg%nfiles2)
    if (len_trim(cfg%file_list3) > 0) call expand_file_list(cfg%file_list3, cfg%files3, cfg%nfiles3)
    if (len_trim(cfg%rand_file_list1) > 0) call expand_file_list(cfg%rand_file_list1, cfg%rfiles1, cfg%nrfiles1)
    if (len_trim(cfg%rand_file_list2) > 0) call expand_file_list(cfg%rand_file_list2, cfg%rfiles2, cfg%nrfiles2)
  end subroutine parse_cli_args

end module fc_config
