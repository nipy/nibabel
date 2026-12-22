""" Tests for netcdf """

import os
import struct
from contextlib import contextmanager
from glob import glob
from io import BytesIO
from os.path import dirname
from os.path import join as pjoin

import numpy as np
import pytest

from .. import netcdf as netcdf_mod
from ..netcdf import netcdf_file

TEST_DATA_PATH = pjoin(dirname(__file__), 'data')

N_EG_ELS = 11  # number of elements for example variable
VARTYPE_EG = 'b'  # var type for example variable


@contextmanager
def make_simple(*args, **kwargs):
    f = netcdf_file(*args, **kwargs)
    f.history = 'Created for a test'
    f.createDimension('time', N_EG_ELS)
    time = f.createVariable('time', VARTYPE_EG, ('time',))
    time[:] = np.arange(N_EG_ELS)
    time.units = 'days since 2008-01-01'
    f.flush()
    yield f
    f.close()


def assert_simple_truths(ncfileobj):
    assert ncfileobj.history == b'Created for a test'
    time = ncfileobj.variables['time']
    assert time.units == b'days since 2008-01-01'
    assert time.shape == (N_EG_ELS,)
    assert time[-1] == N_EG_ELS - 1


def test_read_write_files(tmp_path):
    fname = str(tmp_path / 'simple.nc')

    with make_simple(fname, 'w') as f:
        pass
    # To read the NetCDF file we just created::
    with netcdf_file(fname) as f:
        # Using mmap is the default
        assert f.use_mmap
        assert_simple_truths(f)

    # Now without mmap
    with netcdf_file(fname, mmap=False) as f:
        # Using mmap is the default
        assert not f.use_mmap
        assert_simple_truths(f)

    # To read the NetCDF file we just created, as file object, no
    # mmap.  When n * n_bytes(var_type) is not divisible by 4, this
    # raised an error in pupynere 1.0.12 and scipy rev 5893, because
    # calculated vsize was rounding up in units of 4 - see
    # https://www.unidata.ucar.edu/software/netcdf/docs/netcdf.html
    fobj = open(fname, 'rb')
    with netcdf_file(fobj) as f:
        # by default, don't use mmap for file-like
        assert not f.use_mmap
        assert_simple_truths(f)


def test_read_write_sio():
    eg_sio1 = BytesIO()
    with make_simple(eg_sio1, 'w'):
        str_val = eg_sio1.getvalue()

    eg_sio2 = BytesIO(str_val)
    with netcdf_file(eg_sio2) as f2:
        assert_simple_truths(f2)

    # Test that error is raised if attempting mmap for sio
    eg_sio3 = BytesIO(str_val)
    with pytest.raises(ValueError):
        netcdf_file(eg_sio3, 'r', True)
    # Test 64-bit offset write / read
    eg_sio_64 = BytesIO()
    with make_simple(eg_sio_64, 'w', version=2) as f_64:
        str_val = eg_sio_64.getvalue()

    eg_sio_64 = BytesIO(str_val)
    with netcdf_file(eg_sio_64) as f_64:
        assert_simple_truths(f_64)
        assert f_64.version_byte == 2
    # also when version 2 explicitly specified
    eg_sio_64 = BytesIO(str_val)
    with netcdf_file(eg_sio_64, version=2) as f_64:
        assert_simple_truths(f_64)
        assert f_64.version_byte == 2


def test_read_example_data():
    # read any example data files
    for fname in glob(pjoin(TEST_DATA_PATH, '*.nc')):
        with netcdf_file(fname, 'r'):
            pass
        with netcdf_file(fname, 'r', mmap=False):
            pass


def test_itemset_no_segfault_on_readonly():
    # Regression test for ticket #1202.
    # Open the test file in read-only mode.
    filename = pjoin(TEST_DATA_PATH, 'example_1.nc')
    with netcdf_file(filename, 'r') as f:
        time_var = f.variables['time']

    # time_var.assignValue(42) should raise a RuntimeError--not seg. fault!
    with pytest.raises(RuntimeError):
        time_var.assignValue(42)


def test_write_invalid_dtype():
    dtypes = ['int64', 'uint64']
    if np.dtype('int').itemsize == 8:   # 64-bit machines
        dtypes.append('int')
    if np.dtype('uint').itemsize == 8:   # 64-bit machines
        dtypes.append('uint')

    with netcdf_file(BytesIO(), 'w') as f:
        f.createDimension('time', N_EG_ELS)
        for dt in dtypes:
            with pytest.raises(ValueError):
                f.createVariable('time', dt, ('time',))


def test_flush_rewind():
    stream = BytesIO()
    with make_simple(stream, mode='w') as f:
        _x = f.createDimension('x', 4)
        v = f.createVariable('v', 'i2', ['x'])
        v[:] = 1
        f.flush()
        len_single = len(stream.getvalue())
        f.flush()
        len_double = len(stream.getvalue())

    assert len_single == len_double


def test_dtype_specifiers():
    # Numpy 1.7.0-dev had a bug where 'i2' wouldn't work.
    # Specifying np.int16 or similar only works from the same commit as this
    # comment was made.
    with make_simple(BytesIO(), mode='w') as f:
        f.createDimension('x',4)
        f.createVariable('v1', 'i2', ['x'])
        f.createVariable('v2', np.int16, ['x'])
        f.createVariable('v3', np.dtype(np.int16), ['x'])


def test_ticket_1720():
    io = BytesIO()

    items = [0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]

    with netcdf_file(io, 'w') as f:
        f.history = 'Created for a test'
        f.createDimension('float_var', 10)
        float_var = f.createVariable('float_var', 'f', ('float_var',))
        float_var[:] = items
        float_var.units = 'metres'
        f.flush()
        contents = io.getvalue()

    io = BytesIO(contents)
    with netcdf_file(io, 'r') as f:
        assert f.history == b'Created for a test'
        float_var = f.variables['float_var']
        assert float_var.units == b'metres'
        assert float_var.shape == (10,)
        assert np.allclose(float_var[:], items)


def test_unsupported_version_byte():
    # CDF-5 and other unknown version bytes must raise ValueError cleanly
    for version_byte in (0, 3, 5, 255):
        stream = BytesIO(b'CDF' + bytes([version_byte]) + b'\x00' * 32)
        with pytest.raises(ValueError, match='Unsupported NetCDF version byte'):
            netcdf_file(stream, 'r')

    # Truncated before version byte
    with pytest.raises(ValueError, match='truncated'):
        netcdf_file(BytesIO(b'CDF'), 'r')


@pytest.mark.parametrize('version', [1, 2])
def test_nonzero_stream_offset(tmp_path, version):
    # Build a NetCDF stream containing both fixed and record variables
    buf = BytesIO()
    fixed_vals = np.arange(1, 7, dtype=np.int32)
    rec_vals = np.array([10.5, 20.5, 30.5], dtype=np.float32)
    with netcdf_file(buf, 'w', version=version) as f:
        f.history = 'offset test'
        f.createDimension('rec', None)
        f.createDimension('x', len(fixed_vals))
        v_fixed = f.createVariable('fixed', 'i', ('x',))
        v_fixed[:] = fixed_vals
        v_rec = f.createVariable('recvar', 'f', ('rec',))
        v_rec[:] = rec_vals
        f.flush()
        raw_bytes = buf.getvalue()

    prefix = b'PREFIX16BYTES!!!'
    assert len(prefix) == 16

    # Non-mmap file-like object positioned at pos > 0
    sio = BytesIO(prefix + raw_bytes)
    sio.seek(len(prefix))
    with netcdf_file(sio, 'r', mmap=False) as f:
        assert f._base_pos == len(prefix)
        assert '_base_pos' not in f._attributes
        assert f.history == b'offset test'
        assert np.array_equal(f.variables['fixed'][:], fixed_vals)
        assert np.allclose(f.variables['recvar'][:], rec_vals)

    # Real file positioned at pos > 0 (both seek and buffered read), mmap=False and mmap=True
    fname = tmp_path / f'offset_v{version}.nc'
    fname.write_bytes(prefix + raw_bytes)
    for use_mmap in (False, True):
        for advance in ('seek', 'read'):
            with open(fname, 'rb') as fobj:
                if advance == 'seek':
                    fobj.seek(len(prefix))
                else:
                    assert fobj.read(len(prefix)) == prefix
                with netcdf_file(fobj, 'r', mmap=use_mmap) as f:
                    assert f._base_pos == len(prefix)
                    assert np.array_equal(f.variables['fixed'][:], fixed_vals)
                    assert np.allclose(f.variables['recvar'][:], rec_vals)


@pytest.mark.parametrize('version', [1, 2])
@pytest.mark.parametrize('advance', ['seek', 'read'])
def test_nonzero_stream_offset_mmap_rewinds_fd(tmp_path, monkeypatch, version, advance):
    """Simulate CPython <= 3.15 Windows mmap.mmap lseek(fd, 0, SEEK_SET) (gh-68048)."""
    buf = BytesIO()
    fixed_vals = np.arange(1, 7, dtype=np.int32)
    rec_vals = np.array([10.5, 20.5, 30.5], dtype=np.float32)
    with netcdf_file(buf, 'w', version=version) as f:
        # Exceed default 8 KiB BufferedReader buffer so stale readahead after
        # os.lseek(fd, 0, SEEK_SET) would corrupt header parsing if not resynced.
        f.history = 'win mmap rewind test ' + ('x' * 9000)
        f.createDimension('rec', None)
        f.createDimension('x', len(fixed_vals))
        v_fixed = f.createVariable('fixed', 'i', ('x',))
        v_fixed[:] = fixed_vals
        v_rec = f.createVariable('recvar', 'f', ('rec',))
        v_rec[:] = rec_vals
        f.flush()
        raw_bytes = buf.getvalue()

    prefix = b'PREFIX16BYTES!!!'
    fname = tmp_path / f'win_rewind_v{version}_{advance}.nc'
    fname.write_bytes(prefix + raw_bytes)

    real_mmap = netcdf_mod.mm.mmap
    calls = []

    def _rewinding_mmap(fileno, length, *args, **kwargs):
        calls.append(fileno)
        os.lseek(fileno, 0, os.SEEK_SET)
        return real_mmap(fileno, length, *args, **kwargs)

    monkeypatch.setattr(netcdf_mod.mm, 'mmap', _rewinding_mmap)

    with open(fname, 'rb') as fobj:
        if advance == 'seek':
            fobj.seek(len(prefix))
        else:
            assert fobj.read(len(prefix)) == prefix
        with netcdf_file(fobj, 'r', mmap=True) as f:
            assert calls == [fobj.fileno()]
            assert f._base_pos == len(prefix)
            assert f.history == b'win mmap rewind test ' + (b'x' * 9000)
            assert np.array_equal(f.variables['fixed'][:], fixed_vals)
            assert np.allclose(f.variables['recvar'][:], rec_vals)


class _SparseOffsetStream:
    """Minimal seekable stream serving segments at arbitrary >= 2 GiB offsets."""

    def __init__(self, segments):
        self._segments = segments
        self._pos = 0
        self.seeks = []
        self.closed = False

    def tell(self):
        return self._pos

    def seek(self, offset, whence=0):
        if whence != 0:
            raise ValueError('Only absolute seek supported')
        if offset < 0:
            raise ValueError(f'Negative seek position: {offset}')
        self._pos = offset
        self.seeks.append(offset)
        return self._pos

    def read(self, n=-1):
        if n == 0:
            return b''
        for start, data in self._segments:
            end = start + len(data)
            if start <= self._pos < end:
                rel = self._pos - start
                chunk = data[rel:] if n < 0 else data[rel : rel + n]
                self._pos += len(chunk)
                return chunk
        return b''

    def close(self):
        self.closed = True


@pytest.mark.parametrize(
    ('vsize', 'begin', 'base_pos'),
    [
        (0x80000004, 0x80000400, 0),
        (0xFFFFFFFF, 0xFFFFFF00, 0),
        (0x80000004, 0x80000400, 32),
    ],
)
def test_cdf1_unsigned_32bit_offsets(vsize, begin, base_pos):
    # Craft a valid CDF-1 header whose single int32 variable has >2 GiB vsize/begin
    payload = struct.pack('>2i', 123456, -789012)
    header = b''.join(
        [
            b'CDF\x01',
            struct.pack('>I', 0),  # numrecs = 0
            struct.pack('>II', 10, 1),  # NC_DIMENSION, count = 1
            struct.pack('>I', 1) + b'x\x00\x00\x00' + struct.pack('>I', 2),  # dim 'x' = 2
            b'\x00' * 8,  # ABSENT gatt_list
            struct.pack('>II', 11, 1),  # NC_VARIABLE, count = 1
            struct.pack('>I', 1) + b'v\x00\x00\x00',  # var name 'v'
            struct.pack('>II', 1, 0),  # ndims = 1, dimid = 0
            b'\x00' * 8,  # ABSENT vatt_list
            struct.pack('>I', 4),  # NC_INT
            struct.pack('>II', vsize, begin),  # unsigned 32-bit vsize and begin
        ]
    )
    stream = _SparseOffsetStream([(base_pos, header), (base_pos + begin, payload)])
    stream.seek(base_pos)

    with netcdf_file(stream, 'r', mmap=False) as f:
        assert f.version_byte == 1
        assert base_pos + begin in stream.seeks
        assert np.array_equal(f.variables['v'][:], np.array([123456, -789012], dtype='>i4'))

    # Also verify _read_var decodes both vsize and begin as unsigned Python ints
    stream2 = _SparseOffsetStream([(base_pos, header), (base_pos + begin, payload)])
    stream2.seek(base_pos)
    with netcdf_file(stream2, 'r', mmap=False) as f:
        # Seek to start of variable entry (after CDF\x01 + numrecs + dim_list + gatt_list + NC_VARIABLE + count)
        var_offset = 4 + 4 + (8 + 12) + 8 + 8
        stream2.seek(base_pos + var_offset)
        _, _, _, _, _, _, _, decoded_begin, decoded_vsize = f._read_var()
        assert decoded_vsize == vsize
        assert decoded_begin == begin


def test_scalar_assign_value():
    """FIO-17: assignValue works on 0-D scalar variables as well as 1-D length-1 vars."""
    buf = BytesIO()
    with netcdf_file(buf, 'w') as f:
        f.createDimension('one', 1)
        v_int = f.createVariable('scalar_i', 'i', ())
        v_int.assignValue(42)
        v_dbl = f.createVariable('scalar_d', 'd', ())
        v_dbl.assignValue(3.141592653589793)
        v_1d = f.createVariable('len1_f', 'f', ('one',))
        v_1d.assignValue(1.5)
        f.flush()
        raw = buf.getvalue()

    with netcdf_file(BytesIO(raw), 'r') as f:
        assert f.variables['scalar_i'].shape == ()
        assert f.variables['scalar_i'].getValue() == 42
        assert f.variables['scalar_d'].shape == ()
        assert f.variables['scalar_d'].getValue() == pytest.approx(3.141592653589793, rel=1e-15)
        assert f.variables['len1_f'].shape == (1,)
        assert f.variables['len1_f'].getValue() == pytest.approx(1.5)


def test_variable_definition_order_preserved():
    """FIO-17: _write_var_array preserves creation order (e.g., large image last)."""
    buf = BytesIO()
    with netcdf_file(buf, 'w') as f:
        f.createDimension('z', 2)
        f.createDimension('y', 3)
        f.createDimension('x', 4)
        root = f.createVariable('rootvariable', 'i', ())
        root.assignValue(0)
        z = f.createVariable('zspace', 'i', ())
        z.assignValue(0)
        imin = f.createVariable('image-min', 'd', ('z',))
        imin[:] = [0.0, 1.0]
        img = f.createVariable('image', 'h', ('z', 'y', 'x'))
        img[:] = np.arange(24, dtype='>i2').reshape((2, 3, 4))
        f.flush()
        raw = buf.getvalue()

    with netcdf_file(BytesIO(raw), 'r') as f:
        assert list(f.variables.keys()) == ['rootvariable', 'zspace', 'image-min', 'image']
        assert np.array_equal(f.variables['image'][:], np.arange(24, dtype='>i2').reshape((2, 3, 4)))

    # With mixed record and fixed variables, fixed vars remain before record vars,
    # preserving insertion order within each group.
    buf_rec = BytesIO()
    with netcdf_file(buf_rec, 'w') as f:
        f.createDimension('rec', None)
        f.createDimension('x', 3)
        r1 = f.createVariable('rec_first', 'i', ('rec',))
        r1[:] = [10, 20]
        f1 = f.createVariable('fixed_small', 'i', ())
        f1.assignValue(7)
        r2 = f.createVariable('rec_second', 'f', ('rec',))
        r2[:] = [1.5, 2.5]
        f2 = f.createVariable('fixed_big', 'i', ('x',))
        f2[:] = [1, 2, 3]
        f.flush()
        raw_rec = buf_rec.getvalue()

    with netcdf_file(BytesIO(raw_rec), 'r') as f:
        assert list(f.variables.keys()) == ['fixed_small', 'fixed_big', 'rec_first', 'rec_second']
        assert f.variables['fixed_small'].getValue() == 7
        assert np.array_equal(f.variables['fixed_big'][:], np.array([1, 2, 3], dtype='>i4'))
        assert np.array_equal(f.variables['rec_first'][:], np.array([10, 20], dtype='>i4'))
        assert np.allclose(f.variables['rec_second'][:], [1.5, 2.5])


def test_attribute_types_float_double_bytes_int64():
    """FIO-17: Python float -> NC_DOUBLE, explicit float32 -> NC_FLOAT, bytes/np.bytes_ -> NC_CHAR, int64 validated."""
    precise = 1.0 / 3.0  # distinguishes float64 from float32
    buf = BytesIO()
    with netcdf_file(buf, 'w') as f:
        f.py_float = precise
        f.py_float_list = [0.0, precise, -2.5]
        f.mixed_list = [0, 0.5, 1.0]
        f.np_f32 = np.float32(1.25)
        f.np_f32_arr = np.array([1.25, 2.5], dtype=np.float32)
        f.np_f64 = np.float64(precise)
        f.py_bytes = b'unsigned'
        f.np_bytes = np.bytes_(b'regular__')
        f.empty_bytes = b''
        f.empty_np_bytes = np.bytes_(b'')
        f.py_str = 'MINC standard variable'
        f.np_str = np.str_('centre')
        f.int64_ok = np.array([-10, 0, 2**31 - 1], dtype=np.int64)
        f.int64_scalar_ok = np.int64(-12345)
        f.flush()
        raw = buf.getvalue()

    with netcdf_file(BytesIO(raw), 'r') as f:
        assert isinstance(f.py_float, np.float64)
        assert f.py_float == precise
        assert f.py_float_list.dtype == np.dtype('>f8')
        assert np.array_equal(f.py_float_list, np.array([0.0, precise, -2.5], dtype='>f8'))
        assert f.mixed_list.dtype == np.dtype('>f8')
        assert np.array_equal(f.mixed_list, np.array([0.0, 0.5, 1.0], dtype='>f8'))
        assert isinstance(f.np_f32, np.float32)
        assert f.np_f32 == np.float32(1.25)
        assert f.np_f32_arr.dtype == np.dtype('>f4')
        assert isinstance(f.np_f64, np.float64)
        assert f.np_f64 == precise
        assert f.py_bytes == b'unsigned'
        assert f.np_bytes == b'regular__'
        assert f.empty_bytes == b''
        assert f.empty_np_bytes == b''
        assert f.py_str == b'MINC standard variable'
        assert f.np_str == b'centre'
        assert f.int64_ok.dtype == np.dtype('>i4')
        assert np.array_equal(f.int64_ok, np.array([-10, 0, 2**31 - 1], dtype='>i4'))
        assert isinstance(f.int64_scalar_ok, np.signedinteger)
        assert f.int64_scalar_ok.dtype == np.dtype(np.int32)
        assert int(f.int64_scalar_ok) == -12345

    # Out-of-range int64 / Python int attributes must raise ValueError
    for bad_val in (
        np.array([0, 1 << 31], dtype=np.int64),
        np.array([-(1 << 31) - 1], dtype=np.int64),
        np.int64(1 << 40),
        1 << 40,
    ):
        bad_buf = BytesIO()
        f_bad = netcdf_file(bad_buf, 'w')
        f_bad.bad = bad_val
        with pytest.raises(ValueError, match='32-bit'):
            f_bad.flush()
        f_bad.mode = 'r'
        f_bad.close()


@pytest.mark.parametrize(
    ('nbytes', 'expected_packed'),
    [
        ((1 << 31) + 4, (1 << 31) + 4),
        ((1 << 32) - 8, (1 << 32) - 8),
        ((1 << 32) - 4, 0xFFFFFFFF),
        (1 << 32, 0xFFFFFFFF),
        (1 << 33, 0xFFFFFFFF),
    ],
)
def test_vsize_unsigned_and_large_sentinel(nbytes, expected_packed):
    """FIO-17: _write_var_metadata packs vsize as unsigned >I with 0xFFFFFFFF sentinel >= 2**32 - 4."""

    class _FakeData:
        def __init__(self, size, itemsize):
            self.size = size
            self.itemsize = itemsize

    class _FakeVar:
        isrec = False
        dimensions = ('x',)
        _attributes = {}

        def __init__(self, size, itemsize):
            self.data = _FakeData(size, itemsize)

        def typecode(self):
            return 'i'

        def itemsize(self):
            return 4

    buf = BytesIO()
    f = netcdf_file(buf, 'w', version=2)
    f.createDimension('x', 4)
    f.variables['big'] = _FakeVar(nbytes // 4, 4)
    f._write_var_metadata('big')
    raw = buf.getvalue()
    # Clean close without rewriting fake variable data
    f.mode = 'r'
    f.close()

    # Layout: name('big'=8B) + ndims(4B) + dimid(4B) + ABSENT atts(8B) + NC_INT(4B) + vsize(4B) + begin(8B)
    vsize_offset = 8 + 4 + 4 + 8 + 4
    packed_vsize = struct.unpack('>I', raw[vsize_offset : vsize_offset + 4])[0]
    assert packed_vsize == expected_packed


def test_cdf2_write_and_read():
    """FIO-17: CDF-2 (version=2) writing emits CDF\\x02 magic with 64-bit offsets and scalar vars."""
    buf = BytesIO()
    with netcdf_file(buf, 'w', version=2) as f:
        f.ident = b'cdf2-test'
        f.createDimension('z', 2)
        f.createDimension('y', 3)
        zvar = f.createVariable('zspace', 'i', ())
        zvar.assignValue(0)
        zvar.step = 2.5
        img = f.createVariable('image', 'h', ('z', 'y'))
        img[:] = np.arange(6, dtype='>i2').reshape((2, 3))
        f.flush()
        raw = buf.getvalue()

    assert raw[:4] == b'CDF\x02'
    with netcdf_file(BytesIO(raw), 'r') as f:
        assert f.version_byte == 2
        assert f.ident == b'cdf2-test'
        assert list(f.variables.keys()) == ['zspace', 'image']
        assert f.variables['zspace'].getValue() == 0
        assert isinstance(f.variables['zspace'].step, np.float64)
        assert f.variables['zspace'].step == 2.5
        assert np.array_equal(f.variables['image'][:], np.arange(6, dtype='>i2').reshape((2, 3)))
