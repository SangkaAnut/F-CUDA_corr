! Pure-Fortran ASCII and FITS BINTABLE readers and writers for fcorr2.
module fc_io
  use iso_fortran_env, only: int8, int16, int32, int64, real32, real64
  use fc_kinds, only: dp, i32, i64
  use fc_config, only: fc_cli_cfg_t, fc_col_spec_t, to_lower
  implicit none

  type :: fc_cat_data_t
    integer(i64) :: n = 0_i64
    logical :: has_ra = .false., has_dec = .false., has_r = .false.
    logical :: has_x = .false., has_y = .false., has_z = .false.
    logical :: has_w = .false., has_wpos = .false., has_k = .false.
    logical :: has_g = .false., has_zspin = .false., has_v = .false.
    logical :: has_t = .false., has_q = .false.
    real(dp), allocatable :: x(:), y(:), z(:), w(:), wpos(:), k(:)
    real(dp), allocatable :: d1(:), d2(:)
  end type fc_cat_data_t

contains

  pure function bswap16(val) result(res)
    integer(int16), intent(in) :: val
    integer(int16) :: res
    integer(int8) :: b(2), r(2)
    b = transfer(val, b)
    r(1) = b(2); r(2) = b(1)
    res = transfer(r, res)
  end function bswap16

  pure function bswap32(val) result(res)
    integer(int32), intent(in) :: val
    integer(int32) :: res
    integer(int8) :: b(4), r(4)
    b = transfer(val, b)
    r(1) = b(4); r(2) = b(3); r(3) = b(2); r(4) = b(1)
    res = transfer(r, res)
  end function bswap32

  pure function bswap64(val) result(res)
    integer(int64), intent(in) :: val
    integer(int64) :: res
    integer(int8) :: b(8), r(8)
    b = transfer(val, b)
    r(1) = b(8); r(2) = b(7); r(3) = b(6); r(4) = b(5)
    r(5) = b(4); r(6) = b(3); r(7) = b(2); r(8) = b(1)
    res = transfer(r, res)
  end function bswap64

  subroutine ensure_parent_dir(path)
    character(len=*), intent(in) :: path
    integer :: pos, rc
    character(len=512) :: d
    pos = index(path, '/', back=.true.)
    if (pos > 1) then
      d = path(1:pos-1)
      call execute_command_line('mkdir -p "' // trim(d) // '"', exitstat=rc)
    end if
  end subroutine ensure_parent_dir

  subroutine free_cat_data(cat)
    type(fc_cat_data_t), intent(inout) :: cat
    if (allocated(cat%x)) deallocate(cat%x)
    if (allocated(cat%y)) deallocate(cat%y)
    if (allocated(cat%z)) deallocate(cat%z)
    if (allocated(cat%w)) deallocate(cat%w)
    if (allocated(cat%wpos)) deallocate(cat%wpos)
    if (allocated(cat%k)) deallocate(cat%k)
    if (allocated(cat%d1)) deallocate(cat%d1)
    if (allocated(cat%d2)) deallocate(cat%d2)
    cat%n = 0_i64
  end subroutine free_cat_data

  subroutine resolve_spec_name(spec, cat_num, out_name, active)
    type(fc_col_spec_t), intent(in) :: spec
    integer, intent(in) :: cat_num
    character(len=*), intent(out) :: out_name
    logical, intent(out) :: active
    character(len=128) :: raw

    if (cat_num == 3 .and. (spec%is_triple .or. spec%is_pair)) then
      raw = spec%v3
    else if (cat_num == 2 .and. spec%is_pair) then
      raw = spec%v2
    else
      raw = spec%v1
    end if
    raw = trim(adjustl(raw))
    if (len_trim(raw) == 0 .or. trim(raw) == '0') then
      out_name = ''
      active = .false.
    else
      out_name = raw
      active = .true.
    end if
  end subroutine resolve_spec_name

  subroutine split_ws_tokens(line, toks, ntoks)
    character(len=*), intent(in) :: line
    character(len=*), intent(out) :: toks(:)
    integer, intent(out) :: ntoks
    integer :: i, n, st
    logical :: in_t

    ntoks = 0
    n = len_trim(line)
    in_t = .false.
    st = 1
    do i = 1, n + 1
      if (i <= n) then
        if (line(i:i) /= ' ' .and. line(i:i) /= achar(9)) then
          if (.not. in_t) then; in_t = .true.; st = i; end if
        else if (in_t) then
          if (ntoks < size(toks)) then
            ntoks = ntoks + 1
            toks(ntoks) = line(st:i-1)
          end if
          in_t = .false.
        end if
      else if (in_t) then
        if (ntoks < size(toks)) then
          ntoks = ntoks + 1
          toks(ntoks) = line(st:n)
        end if
      end if
    end do
  end subroutine split_ws_tokens

  subroutine resolve_col_index(name, hdr_toks, nhdr, col_idx)
    character(len=*), intent(in) :: name
    character(len=*), intent(in) :: hdr_toks(:)
    integer, intent(in) :: nhdr
    integer, intent(out) :: col_idx
    integer :: ios, i
    character(len=128) :: lo

    col_idx = 0
    if (len_trim(name) == 0) return
    read(name, *, iostat=ios) col_idx
    if (ios == 0 .and. col_idx >= 1) return

    lo = to_lower(trim(adjustl(name)))
    do i = 1, nhdr
      if (to_lower(trim(hdr_toks(i))) == trim(lo)) then
        col_idx = i
        return
      end if
    end do
    col_idx = 0
  end subroutine resolve_col_index

  subroutine read_ascii_catalog(filename, cfg, cat_num, is_rand, cat)
    character(len=*), intent(in) :: filename
    type(fc_cli_cfg_t), intent(in) :: cfg
    integer, intent(in) :: cat_num
    logical, intent(in) :: is_rand
    type(fc_cat_data_t), intent(out) :: cat

    integer :: u, ios, ntok, nhdr, ix, iy, iz, iw, iwpos, ik, id1, id2, need_cols, k
    integer(i64) :: row_num, cap, cnt, new_cap
    character(len=4096) :: line, last_hash
    character(len=128) :: toks(64), hdr(64)
    character(len=128) :: sx, sy, sz, sra, sdec, sr, sw, swpos, sk
    character(len=128) :: sd1_g, sd2_g, sd1_z, sd2_z, sd1_v, sd2_v, sd1_t, sd2_t, sd1_q, sd2_q
    logical :: ax, ay, az, ara, adec, ar, aw, awpos, ak
    logical :: ag1, ag2, az1, az2, av1, av2, at1, at2, aq1, aq2, hdr_parsed
    real(dp) :: vals(64)
    real(dp), allocatable :: tmp(:)

    call resolve_spec_name(cfg%x_col, cat_num, sx, ax)
    call resolve_spec_name(cfg%y_col, cat_num, sy, ay)
    call resolve_spec_name(cfg%z_col, cat_num, sz, az)
    call resolve_spec_name(cfg%ra_col, cat_num, sra, ara)
    call resolve_spec_name(cfg%dec_col, cat_num, sdec, adec)
    call resolve_spec_name(cfg%r_col, cat_num, sr, ar)
    call resolve_spec_name(cfg%w_col, cat_num, sw, aw)
    call resolve_spec_name(cfg%wpos_col, cat_num, swpos, awpos)

    if (.not. is_rand) then
      call resolve_spec_name(cfg%k_col, cat_num, sk, ak)
      call resolve_spec_name(cfg%g1_col, cat_num, sd1_g, ag1)
      call resolve_spec_name(cfg%g2_col, cat_num, sd2_g, ag2)
      call resolve_spec_name(cfg%z1_col, cat_num, sd1_z, az1)
      call resolve_spec_name(cfg%z2_col, cat_num, sd2_z, az2)
      call resolve_spec_name(cfg%v1_col, cat_num, sd1_v, av1)
      call resolve_spec_name(cfg%v2_col, cat_num, sd2_v, av2)
      call resolve_spec_name(cfg%t1_col, cat_num, sd1_t, at1)
      call resolve_spec_name(cfg%t2_col, cat_num, sd2_t, at2)
      call resolve_spec_name(cfg%q1_col, cat_num, sd1_q, aq1)
      call resolve_spec_name(cfg%q2_col, cat_num, sd2_q, aq2)
    else
      ak = .false.; ag1 = .false.; ag2 = .false.; az1 = .false.; az2 = .false.
      av1 = .false.; av2 = .false.; at1 = .false.; at2 = .false.; aq1 = .false.; aq2 = .false.
    end if

    cat%has_ra = ara; cat%has_dec = adec; cat%has_r = ar
    cat%has_x = ax; cat%has_y = ay; cat%has_z = az
    cat%has_w = aw; cat%has_wpos = awpos; cat%has_k = ak
    cat%has_g = (ag1 .and. ag2)
    cat%has_zspin = (az1 .and. az2)
    cat%has_v = (av1 .and. av2)
    cat%has_t = (at1 .and. at2)
    cat%has_q = (aq1 .and. aq2)

    open(newunit=u, file=trim(filename), status='old', action='read', iostat=ios)
    if (ios /= 0) then
      write(0, '(a,a)') 'ERROR: Cannot open ASCII catalog: ', trim(filename)
      stop 1
    end if

    nhdr = 0
    hdr_parsed = .false.
    last_hash = ''
    ix = 0; iy = 0; iz = 0; iw = 0; iwpos = 0; ik = 0; id1 = 0; id2 = 0
    need_cols = 0

    cap = 4096_i64
    if (cfg%last_row > 0_i64) cap = max(64_i64, cfg%last_row - max(1_i64, cfg%first_row) + 1_i64)
    allocate(cat%x(cap), cat%y(cap), cat%w(cap))
    if (az .or. ar .or. ara) allocate(cat%z(cap))
    if (awpos) allocate(cat%wpos(cap))
    if (ak) allocate(cat%k(cap))
    if (cat%has_g .or. cat%has_zspin .or. cat%has_v .or. cat%has_t .or. cat%has_q) then
      allocate(cat%d1(cap), cat%d2(cap))
    end if

    row_num = 0_i64
    cnt = 0_i64
    do
      read(u, '(a)', iostat=ios) line
      if (ios /= 0) exit
      line = adjustl(line)
      if (len_trim(line) == 0) cycle
      if (line(1:1) == '#') then
        last_hash = adjustl(line(2:))
        cycle
      end if

      call split_ws_tokens(line, toks, ntok)

      if (.not. hdr_parsed) then
        if (len_trim(last_hash) > 0) call split_ws_tokens(last_hash, hdr, nhdr)
        if (ara) then
          call resolve_col_index(sra, hdr, nhdr, ix)
          call resolve_col_index(sdec, hdr, nhdr, iy)
          if (ar) call resolve_col_index(sr, hdr, nhdr, iz)
        else
          call resolve_col_index(sx, hdr, nhdr, ix)
          call resolve_col_index(sy, hdr, nhdr, iy)
          if (az) call resolve_col_index(sz, hdr, nhdr, iz)
        end if
        if (aw) call resolve_col_index(sw, hdr, nhdr, iw)
        if (awpos) call resolve_col_index(swpos, hdr, nhdr, iwpos)
        if (ak) call resolve_col_index(sk, hdr, nhdr, ik)
        if (cat%has_g) then
          call resolve_col_index(sd1_g, hdr, nhdr, id1); call resolve_col_index(sd2_g, hdr, nhdr, id2)
        else if (cat%has_zspin) then
          call resolve_col_index(sd1_z, hdr, nhdr, id1); call resolve_col_index(sd2_z, hdr, nhdr, id2)
        else if (cat%has_v) then
          call resolve_col_index(sd1_v, hdr, nhdr, id1); call resolve_col_index(sd2_v, hdr, nhdr, id2)
        else if (cat%has_t) then
          call resolve_col_index(sd1_t, hdr, nhdr, id1); call resolve_col_index(sd2_t, hdr, nhdr, id2)
        else if (cat%has_q) then
          call resolve_col_index(sd1_q, hdr, nhdr, id1); call resolve_col_index(sd2_q, hdr, nhdr, id2)
        end if
        ! Gracefully ignore optional scalar/spin columns absent from this catalog file (e.g. N* lens files)
        if (ik <= 0 .or. ik > ntok) then
          ik = 0
          cat%has_k = .false.
          if (allocated(cat%k)) deallocate(cat%k)
        end if
        if (id1 <= 0 .or. id2 <= 0 .or. id1 > ntok .or. id2 > ntok) then
          id1 = 0; id2 = 0
          cat%has_g = .false.; cat%has_zspin = .false.; cat%has_v = .false.
          cat%has_t = .false.; cat%has_q = .false.
          if (allocated(cat%d1)) deallocate(cat%d1)
          if (allocated(cat%d2)) deallocate(cat%d2)
        end if
        need_cols = max(ix, iy, iz, iw, iwpos, ik, id1, id2)
        hdr_parsed = .true.
      end if

      row_num = row_num + 1_i64
      if (row_num < cfg%first_row) cycle
      if (cfg%last_row > 0_i64 .and. row_num > cfg%last_row) exit

      if (ntok < need_cols) cycle
      do k = 1, need_cols
        read(toks(k), *, iostat=ios) vals(k)
        if (ios /= 0) vals(k) = 0.0_dp
      end do

      cnt = cnt + 1_i64
      if (cnt > cap) then
        new_cap = cap * 2_i64
        allocate(tmp(new_cap))
        tmp(1:cap) = cat%x(1:cap); call move_alloc(tmp, cat%x)
        allocate(tmp(new_cap))
        tmp(1:cap) = cat%y(1:cap); call move_alloc(tmp, cat%y)
        allocate(tmp(new_cap))
        tmp(1:cap) = cat%w(1:cap); call move_alloc(tmp, cat%w)
        if (allocated(cat%z)) then
          allocate(tmp(new_cap)); tmp(1:cap) = cat%z(1:cap); call move_alloc(tmp, cat%z)
        end if
        if (allocated(cat%wpos)) then
          allocate(tmp(new_cap)); tmp(1:cap) = cat%wpos(1:cap); call move_alloc(tmp, cat%wpos)
        end if
        if (allocated(cat%k)) then
          allocate(tmp(new_cap)); tmp(1:cap) = cat%k(1:cap); call move_alloc(tmp, cat%k)
        end if
        if (allocated(cat%d1)) then
          allocate(tmp(new_cap)); tmp(1:cap) = cat%d1(1:cap); call move_alloc(tmp, cat%d1)
          allocate(tmp(new_cap)); tmp(1:cap) = cat%d2(1:cap); call move_alloc(tmp, cat%d2)
        end if
        cap = new_cap
      end if

      cat%x(cnt) = vals(ix)
      cat%y(cnt) = vals(iy)
      if (iz > 0 .and. allocated(cat%z)) cat%z(cnt) = vals(iz)
      if (iw > 0) then
        cat%w(cnt) = vals(iw)
      else
        cat%w(cnt) = 1.0_dp
      end if
      if (iwpos > 0 .and. allocated(cat%wpos)) cat%wpos(cnt) = vals(iwpos)
      if (ik > 0 .and. allocated(cat%k)) cat%k(cnt) = vals(ik)
      if (id1 > 0 .and. id2 > 0 .and. allocated(cat%d1)) then
        cat%d1(cnt) = vals(id1)
        cat%d2(cnt) = vals(id2)
      end if
    end do
    close(u)
    cat%n = cnt
  end subroutine read_ascii_catalog

  subroutine read_fits_catalog(filename, cfg, cat_num, is_rand, cat)
    character(len=*), intent(in) :: filename
    type(fc_cli_cfg_t), intent(in) :: cfg
    integer, intent(in) :: cat_num
    logical, intent(in) :: is_rand
    type(fc_cat_data_t), intent(out) :: cat

    integer :: u, ios, nfields, row_bytes, hdu_idx, i, c, off
    integer(i64) :: naxis1, naxis2, pos, data_bytes, pad_bytes, r0, r1, nkeep, r
    character(len=80) :: card
    character(len=8) :: kw
    character(len=32) :: ttype(128), tform(128)
    integer :: f_off(128), f_len(128)
    character(len=1) :: f_code(128)
    character(len=128) :: sx, sy, sz, sra, sdec, sr, sw, swpos, sk
    character(len=128) :: sd1_g, sd2_g, sd1_z, sd2_z, sd1_v, sd2_v, sd1_t, sd2_t, sd1_q, sd2_q
    logical :: ax, ay, az, ara, adec, ar, aw, awpos, ak
    logical :: ag1, ag2, az1, az2, av1, av2, at1, at2, aq1, aq2
    logical :: seen_end, is_bintable
    integer :: ix, iy, iz, iw, iwpos, ik, id1, id2, k, fidx
    integer(int8), allocatable :: raw_buf(:)

    call resolve_spec_name(cfg%x_col, cat_num, sx, ax)
    call resolve_spec_name(cfg%y_col, cat_num, sy, ay)
    call resolve_spec_name(cfg%z_col, cat_num, sz, az)
    call resolve_spec_name(cfg%ra_col, cat_num, sra, ara)
    call resolve_spec_name(cfg%dec_col, cat_num, sdec, adec)
    call resolve_spec_name(cfg%r_col, cat_num, sr, ar)
    call resolve_spec_name(cfg%w_col, cat_num, sw, aw)
    call resolve_spec_name(cfg%wpos_col, cat_num, swpos, awpos)

    if (.not. is_rand) then
      call resolve_spec_name(cfg%k_col, cat_num, sk, ak)
      call resolve_spec_name(cfg%g1_col, cat_num, sd1_g, ag1)
      call resolve_spec_name(cfg%g2_col, cat_num, sd2_g, ag2)
      call resolve_spec_name(cfg%z1_col, cat_num, sd1_z, az1)
      call resolve_spec_name(cfg%z2_col, cat_num, sd2_z, az2)
      call resolve_spec_name(cfg%v1_col, cat_num, sd1_v, av1)
      call resolve_spec_name(cfg%v2_col, cat_num, sd2_v, av2)
      call resolve_spec_name(cfg%t1_col, cat_num, sd1_t, at1)
      call resolve_spec_name(cfg%t2_col, cat_num, sd2_t, at2)
      call resolve_spec_name(cfg%q1_col, cat_num, sd1_q, aq1)
      call resolve_spec_name(cfg%q2_col, cat_num, sd2_q, aq2)
    else
      ak = .false.; ag1 = .false.; ag2 = .false.; az1 = .false.; az2 = .false.
      av1 = .false.; av2 = .false.; at1 = .false.; at2 = .false.; aq1 = .false.; aq2 = .false.
    end if

    cat%has_ra = ara; cat%has_dec = adec; cat%has_r = ar
    cat%has_x = ax; cat%has_y = ay; cat%has_z = az
    cat%has_w = aw; cat%has_wpos = awpos; cat%has_k = ak
    cat%has_g = (ag1 .and. ag2)
    cat%has_zspin = (az1 .and. az2)
    cat%has_v = (av1 .and. av2)
    cat%has_t = (at1 .and. at2)
    cat%has_q = (aq1 .and. aq2)

    open(newunit=u, file=trim(filename), access='stream', form='unformatted', &
         status='old', action='read', iostat=ios)
    if (ios /= 0) then
      write(0, '(a,a)') 'ERROR: Cannot open FITS file: ', trim(filename)
      stop 1
    end if

    pos = 1_i64
    hdu_idx = 0
    is_bintable = .false.
    do
      hdu_idx = hdu_idx + 1
      naxis1 = 0_i64; naxis2 = 0_i64; nfields = 0
      ttype = ''; tform = ''
      seen_end = .false.
      is_bintable = .false.

      do
        do i = 1, 36
          read(u, pos=pos, iostat=ios) card
          if (ios /= 0) then
            write(0, '(a,a)') 'ERROR: Unexpected EOF in FITS header: ', trim(filename)
            stop 1
          end if
          pos = pos + 80_i64
          kw = card(1:8)
          if (kw == 'END     ') then
            seen_end = .true.
          else if (kw == 'XTENSION' .and. index(card, 'BINTABLE') > 0) then
            is_bintable = .true.
          else if (kw == 'NAXIS1  ') then
            read(card(10:30), *, iostat=ios) naxis1
          else if (kw == 'NAXIS2  ') then
            read(card(10:30), *, iostat=ios) naxis2
          else if (kw == 'TFIELDS ') then
            read(card(10:30), *, iostat=ios) nfields
          else if (kw(1:5) == 'TTYPE') then
            read(kw(6:8), *, iostat=ios) fidx
            if (ios == 0 .and. fidx >= 1 .and. fidx <= 128) then
              call extract_fits_str(card(10:80), ttype(fidx))
            end if
          else if (kw(1:5) == 'TFORM') then
            read(kw(6:8), *, iostat=ios) fidx
            if (ios == 0 .and. fidx >= 1 .and. fidx <= 128) then
              call extract_fits_str(card(10:80), tform(fidx))
            end if
          end if
        end do
        if (seen_end) exit
      end do

      if (is_bintable .and. nfields > 0) exit
      if (naxis1 > 0_i64 .and. naxis2 > 0_i64) then
        data_bytes = naxis1 * naxis2
        pad_bytes = mod(2880_i64 - mod(data_bytes, 2880_i64), 2880_i64)
        pos = pos + data_bytes + pad_bytes
      end if
      if (hdu_idx > 16) then
        write(0, '(a,a)') 'ERROR: No BINTABLE HDU in FITS: ', trim(filename)
        stop 1
      end if
    end do

    off = 1
    do c = 1, nfields
      call parse_tform(tform(c), f_code(c), f_len(c))
      f_off(c) = off
      off = off + f_len(c)
    end do
    row_bytes = int(naxis1)

    ix = 0; iy = 0; iz = 0; iw = 0; iwpos = 0; ik = 0; id1 = 0; id2 = 0
    if (ara) then
      call find_fits_col(sra, ttype, nfields, ix)
      call find_fits_col(sdec, ttype, nfields, iy)
      if (ar) call find_fits_col(sr, ttype, nfields, iz)
    else
      call find_fits_col(sx, ttype, nfields, ix)
      call find_fits_col(sy, ttype, nfields, iy)
      if (az) call find_fits_col(sz, ttype, nfields, iz)
    end if
    if (aw) call find_fits_col(sw, ttype, nfields, iw)
    if (awpos) call find_fits_col(swpos, ttype, nfields, iwpos)
    if (ak) call find_fits_col(sk, ttype, nfields, ik)
    if (cat%has_g) then
      call find_fits_col(sd1_g, ttype, nfields, id1); call find_fits_col(sd2_g, ttype, nfields, id2)
    else if (cat%has_zspin) then
      call find_fits_col(sd1_z, ttype, nfields, id1); call find_fits_col(sd2_z, ttype, nfields, id2)
    else if (cat%has_v) then
      call find_fits_col(sd1_v, ttype, nfields, id1); call find_fits_col(sd2_v, ttype, nfields, id2)
    else if (cat%has_t) then
      call find_fits_col(sd1_t, ttype, nfields, id1); call find_fits_col(sd2_t, ttype, nfields, id2)
    else if (cat%has_q) then
      call find_fits_col(sd1_q, ttype, nfields, id1); call find_fits_col(sd2_q, ttype, nfields, id2)
    end if

    if (ik <= 0) then
      ak = .false.
      cat%has_k = .false.
    end if
    if (id1 <= 0 .or. id2 <= 0) then
      id1 = 0; id2 = 0
      cat%has_g = .false.; cat%has_zspin = .false.; cat%has_v = .false.
      cat%has_t = .false.; cat%has_q = .false.
    end if

    r0 = max(1_i64, cfg%first_row)
    r1 = naxis2
    if (cfg%last_row > 0_i64) r1 = min(naxis2, cfg%last_row)
    nkeep = max(0_i64, r1 - r0 + 1_i64)
    cat%n = nkeep

    allocate(cat%x(max(1_i64, nkeep)), cat%y(max(1_i64, nkeep)), cat%w(max(1_i64, nkeep)))
    if (az .or. ar .or. ara) allocate(cat%z(max(1_i64, nkeep)))
    if (awpos) allocate(cat%wpos(max(1_i64, nkeep)))
    if (ak) allocate(cat%k(max(1_i64, nkeep)))
    if (cat%has_g .or. cat%has_zspin .or. cat%has_v .or. cat%has_t .or. cat%has_q) then
      allocate(cat%d1(max(1_i64, nkeep)), cat%d2(max(1_i64, nkeep)))
    end if

    if (nkeep > 0_i64) then
      allocate(raw_buf(nkeep * int(row_bytes, i64)))
      read(u, pos=pos + (r0 - 1_i64) * int(row_bytes, i64), iostat=ios) raw_buf
      if (ios /= 0) then
        write(0, '(a,a)') 'ERROR: Failed reading FITS table rows: ', trim(filename)
        stop 1
      end if
      do r = 1_i64, nkeep
        k = int((r - 1_i64) * int(row_bytes, i64))
        cat%x(r) = decode_fits_val(raw_buf(k + f_off(ix) : k + f_off(ix) + f_len(ix) - 1), f_code(ix))
        cat%y(r) = decode_fits_val(raw_buf(k + f_off(iy) : k + f_off(iy) + f_len(iy) - 1), f_code(iy))
        if (iz > 0 .and. allocated(cat%z)) then
          cat%z(r) = decode_fits_val(raw_buf(k + f_off(iz) : k + f_off(iz) + f_len(iz) - 1), f_code(iz))
        end if
        if (iw > 0) then
          cat%w(r) = decode_fits_val(raw_buf(k + f_off(iw) : k + f_off(iw) + f_len(iw) - 1), f_code(iw))
        else
          cat%w(r) = 1.0_dp
        end if
        if (iwpos > 0 .and. allocated(cat%wpos)) then
          cat%wpos(r) = decode_fits_val(raw_buf(k + f_off(iwpos) : k + f_off(iwpos) + f_len(iwpos) - 1), f_code(iwpos))
        end if
        if (ik > 0 .and. allocated(cat%k)) then
          cat%k(r) = decode_fits_val(raw_buf(k + f_off(ik) : k + f_off(ik) + f_len(ik) - 1), f_code(ik))
        end if
        if (id1 > 0 .and. id2 > 0 .and. allocated(cat%d1)) then
          cat%d1(r) = decode_fits_val(raw_buf(k + f_off(id1) : k + f_off(id1) + f_len(id1) - 1), f_code(id1))
          cat%d2(r) = decode_fits_val(raw_buf(k + f_off(id2) : k + f_off(id2) + f_len(id2) - 1), f_code(id2))
        end if
      end do
      deallocate(raw_buf)
    end if
    close(u)
  end subroutine read_fits_catalog

  subroutine extract_fits_str(rhs, val)
    character(len=*), intent(in) :: rhs
    character(len=*), intent(out) :: val
    integer :: p1, p2
    val = ''
    p1 = index(rhs, "'")
    if (p1 <= 0) return
    p2 = index(rhs(p1+1:), "'")
    if (p2 <= 0) return
    val = trim(adjustl(rhs(p1+1:p1+p2-1)))
  end subroutine extract_fits_str

  subroutine parse_tform(tf, code, blen)
    character(len=*), intent(in) :: tf
    character(len=1), intent(out) :: code
    integer, intent(out) :: blen
    character(len=32) :: t
    integer :: n
    t = trim(adjustl(tf))
    n = len_trim(t)
    code = t(n:n)
    select case (code)
    case ('D', 'K'); blen = 8
    case ('E', 'J'); blen = 4
    case ('I'); blen = 2
    case default; blen = 8
    end select
  end subroutine parse_tform

  subroutine find_fits_col(spec_name, ttype, nf, idx)
    character(len=*), intent(in) :: spec_name, ttype(:)
    integer, intent(in) :: nf
    integer, intent(out) :: idx
    character(len=128) :: lo
    integer :: i
    lo = to_lower(trim(adjustl(spec_name)))
    do i = 1, nf
      if (to_lower(trim(ttype(i))) == trim(lo)) then
        idx = i
        return
      end if
    end do
    idx = 0
  end subroutine find_fits_col

  function decode_fits_val(bytes, code) result(val)
    integer(int8), intent(in) :: bytes(:)
    character(len=1), intent(in) :: code
    real(dp) :: val
    integer(int64) :: i64v
    integer(int32) :: i32v
    integer(int16) :: i16v
    real(real32) :: spv
    real(real64) :: dpv

    select case (code)
    case ('D')
      i64v = bswap64(transfer(bytes(1:8), i64v))
      dpv = transfer(i64v, dpv)
      val = real(dpv, dp)
    case ('E')
      i32v = bswap32(transfer(bytes(1:4), i32v))
      spv = transfer(i32v, spv)
      val = real(spv, dp)
    case ('K')
      i64v = bswap64(transfer(bytes(1:8), i64v))
      val = real(i64v, dp)
    case ('J')
      i32v = bswap32(transfer(bytes(1:4), i32v))
      val = real(i32v, dp)
    case ('I')
      i16v = bswap16(transfer(bytes(1:2), i16v))
      val = real(i16v, dp)
    case default
      val = 0.0_dp
    end select
  end function decode_fits_val

  subroutine read_catalog_auto(filename, cfg, cat_num, is_rand, cat)
    character(len=*), intent(in) :: filename
    type(fc_cli_cfg_t), intent(in) :: cfg
    integer, intent(in) :: cat_num
    logical, intent(in) :: is_rand
    type(fc_cat_data_t), intent(out) :: cat
    character(len=16) :: lo
    integer :: ln

    ln = len_trim(filename)
    lo = ''
    if (ln >= 5) lo = to_lower(filename(ln-4:ln))
    if (index(lo, '.fit') > 0) then
      call read_fits_catalog(filename, cfg, cat_num, is_rand, cat)
    else
      call read_ascii_catalog(filename, cfg, cat_num, is_rand, cat)
    end if
  end subroutine read_catalog_auto

  pure function center_str(s, w) result(res)
    character(len=*), intent(in) :: s
    integer, intent(in) :: w
    character(len=w) :: res
    integer :: slen, pad_l
    res = ''
    slen = len_trim(s)
    if (slen >= w) then
      res = s(1:w)
    else
      pad_l = (w - slen) / 2
      res(pad_l + 1 : pad_l + slen) = s(1:slen)
    end if
  end function center_str

  subroutine format_sci(val, width, prec, str)
    real(dp), intent(in) :: val
    integer, intent(in) :: width, prec
    character(len=*), intent(out) :: str
    character(len=64) :: tmp, fspec
    integer :: ep

    write(fspec, '(a,i0,a,i0,a)') '(es', width, '.', prec, ')'
    write(tmp, fspec) val
    ep = index(tmp, 'E')
    if (ep > 0) tmp(ep:ep) = 'e'
    str = tmp(1:width)
  end subroutine format_sci

  subroutine write_corr_ascii(filename, col_names, cols, nrows, ncols, precision, &
                              corr_code, coords_str, metric_str, min_sep, max_sep, nbins)
    character(len=*), intent(in) :: filename, col_names(:), corr_code, coords_str, metric_str
    real(dp), intent(in) :: cols(:,:), min_sep, max_sep
    integer, intent(in) :: nrows, ncols, precision, nbins

    integer :: u, ios, i, j, w
    character(len=4096) :: hdr
    character(len=64) :: smin, smax
    character(len=64) :: fcell

    call ensure_parent_dir(filename)
    w = precision + 8
    write(smin, '(g0.12)') min_sep
    write(smax, '(g0.12)') max_sep

    open(newunit=u, file=trim(filename), status='replace', action='write', iostat=ios)
    if (ios /= 0) then
      write(0, '(a,a)') 'ERROR: Cannot write output file: ', trim(filename)
      stop 1
    end if

    write(u, '(a,a,a,a,a,i0,a,a,a,a,a,a,a)') &
      "## {'min_sep': ", trim(smin), ", 'max_sep': ", trim(smax), ", 'nbins': ", nbins, &
      ", 'coords': '", trim(coords_str), "', 'metric': '", trim(metric_str), &
      "', 'corr': '", trim(corr_code), "'}"

    hdr = '#' // center_str(col_names(1), w - 1)
    do j = 2, ncols
      hdr = trim(hdr) // ' ' // center_str(col_names(j), w)
    end do
    write(u, '(a)') trim(hdr)

    do i = 1, nrows
      hdr = ''
      do j = 1, ncols
        call format_sci(cols(i, j), w, precision, fcell)
        if (j == 1) then
          hdr = fcell(1:w)
        else
          hdr = hdr(1:(j-1)*(w+1)-1) // ' ' // fcell(1:w)
        end if
      end do
      write(u, '(a)') hdr(1:ncols*w + ncols - 1)
    end do
    close(u)
  end subroutine write_corr_ascii

  subroutine pad_fits_card(card, out80)
    character(len=*), intent(in) :: card
    character(len=80), intent(out) :: out80
    out80 = ' '
    out80(1:min(80, len(card))) = card(1:min(80, len(card)))
  end subroutine pad_fits_card

  subroutine write_corr_fits(filename, col_names, cols, nrows, ncols, &
                             corr_code, coords_str, metric_str, min_sep, max_sep, nbins)
    character(len=*), intent(in) :: filename, col_names(:), corr_code, coords_str, metric_str
    real(dp), intent(in) :: cols(:,:), min_sep, max_sep
    integer, intent(in) :: nrows, ncols, nbins

    integer :: u, ios, i, j, ncards, pad_cards
    integer(i64) :: data_bytes, pad_bytes
    character(len=80) :: card
    character(len=1), allocatable :: zeros(:)
    integer(int64) :: i64v, be64
    real(real64) :: dpv

    call ensure_parent_dir(filename)
    open(newunit=u, file=trim(filename), access='stream', form='unformatted', &
         status='replace', action='write', iostat=ios)
    if (ios /= 0) then
      write(0, '(a,a)') 'ERROR: Cannot write FITS file: ', trim(filename)
      stop 1
    end if

    ! Primary HDU (empty image, EXTEND=T)
    ncards = 0
    call emit_card("SIMPLE  =                    T / primary header")
    call emit_card("BITPIX  =                    8 / byte data")
    call emit_card("NAXIS   =                    0 / no data array")
    call emit_card("EXTEND  =                    T / extensions present")
    call emit_card("END")
    pad_cards = 36 - mod(ncards, 36)
    if (pad_cards == 36) pad_cards = 0
    do i = 1, pad_cards
      call emit_card(" ")
    end do

    ! BINTABLE Extension HDU
    ncards = 0
    call emit_card("XTENSION= 'BINTABLE'           / binary table extension")
    call emit_card("BITPIX  =                    8 / 8-bit bytes")
    call emit_card("NAXIS   =                    2 / 2-dimensional binary table")
    write(card, '(a,i20)') 'NAXIS1  = ', ncols * 8
    call emit_card(card)
    write(card, '(a,i20)') 'NAXIS2  = ', nrows
    call emit_card(card)
    call emit_card("PCOUNT  =                    0 / size of special data area")
    call emit_card("GCOUNT  =                    1 / one data group")
    write(card, '(a,i20)') 'TFIELDS = ', ncols
    call emit_card(card)
    do j = 1, ncols
      write(card, '(a,i0,a,a,a)') 'TTYPE', j, "  = '", trim(col_names(j)), "'"
      if (j >= 10) write(card, '(a,i0,a,a,a)') 'TTYPE', j, " = '", trim(col_names(j)), "'"
      call emit_card(card)
      write(card, '(a,i0,a)') 'TFORM', j, "  = '1D'"
      if (j >= 10) write(card, '(a,i0,a)') 'TFORM', j, " = '1D'"
      call emit_card(card)
    end do
    write(card, '(a,es20.12)') 'MIN_SEP = ', min_sep
    call emit_card(card)
    write(card, '(a,es20.12)') 'MAX_SEP = ', max_sep
    call emit_card(card)
    write(card, '(a,i20)') 'NBINS   = ', nbins
    call emit_card(card)
    call emit_card("CORR    = '" // trim(corr_code) // "'")
    call emit_card("COORDS  = '" // trim(coords_str) // "'")
    call emit_card("METRIC  = '" // trim(metric_str) // "'")
    call emit_card("END")
    pad_cards = 36 - mod(ncards, 36)
    if (pad_cards == 36) pad_cards = 0
    do i = 1, pad_cards
      call emit_card(" ")
    end do

    ! Binary rows (big-endian float64)
    do i = 1, nrows
      do j = 1, ncols
        dpv = real(cols(i, j), real64)
        i64v = transfer(dpv, i64v)
        be64 = bswap64(i64v)
        write(u) be64
      end do
    end do

    data_bytes = int(nrows, i64) * int(ncols, i64) * 8_i64
    pad_bytes = mod(2880_i64 - mod(data_bytes, 2880_i64), 2880_i64)
    if (pad_bytes > 0_i64) then
      allocate(zeros(int(pad_bytes)))
      zeros = achar(0)
      write(u) zeros
      deallocate(zeros)
    end if
    close(u)
  contains
    subroutine emit_card(text)
      character(len=*), intent(in) :: text
      character(len=80) :: c80
      call pad_fits_card(text, c80)
      write(u) c80
      ncards = ncards + 1
    end subroutine emit_card
  end subroutine write_corr_fits

  subroutine write_corr_file(filename, col_names, cols, nrows, ncols, precision, &
                             corr_code, coords_str, metric_str, min_sep, max_sep, nbins)
    character(len=*), intent(in) :: filename, col_names(:), corr_code, coords_str, metric_str
    real(dp), intent(in) :: cols(:,:), min_sep, max_sep
    integer, intent(in) :: nrows, ncols, precision, nbins
    character(len=16) :: lo
    integer :: ln

    ln = len_trim(filename)
    lo = ''
    if (ln >= 5) lo = to_lower(filename(ln-4:ln))
    if (index(lo, '.fit') > 0) then
      call write_corr_fits(filename, col_names, cols, nrows, ncols, &
                           corr_code, coords_str, metric_str, min_sep, max_sep, nbins)
    else
      call write_corr_ascii(filename, col_names, cols, nrows, ncols, precision, &
                            corr_code, coords_str, metric_str, min_sep, max_sep, nbins)
    end if
  end subroutine write_corr_file

end module fc_io
