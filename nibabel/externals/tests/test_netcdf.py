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
