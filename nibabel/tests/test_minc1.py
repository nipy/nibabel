# emacs: -*- mode: python-mode; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
#
#   See COPYING file distributed along with the NiBabel package for the
#   copyright and license terms.
#
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##

import bz2
import gc
import gzip
import subprocess
import sys
import warnings
from io import BytesIO
from os.path import join as pjoin
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from .. import Nifti1Image, _mincbase, as_closest_canonical, load, minc1
from .._compression import HAVE_ZSTD, zstd
from ..arrayproxy import reshape_dataobj
from ..casting import sctypes_aliases
from ..externals.netcdf import netcdf_file
from ..filebasedimages import ImageFileError
from ..fileholders import FileHolder, FileHolderError
from ..filename_parser import _stringify_path
from ..minc1 import (
    Minc1File,
    Minc1Header,
    Minc1Image,
    MincError,
    MincHeader,
    MincImageArrayProxy,
)
from ..spatialimages import HeaderDataError, SpatialHeader, supported_np_types
from ..testing import assert_data_similar, data_path
from . import test_spatialimages as tsi
from .test_fileslice import slicer_samples

_OMIT = object()

# Example images in format expected for ``test_image_api``, adding ``zooms``
# item.
EXAMPLE_IMAGES = [
    dict(
        fname=pjoin(data_path, 'tiny.mnc'),
        shape=(10, 20, 20),
        dtype=np.uint8,
        affine=np.array(
            [
                [0, 0, 2.0, -20],
                [0, 2.0, 0, -20],
                [2.0, 0, 0, -10],
                [0, 0, 0, 1],
            ]
        ),
        zooms=(2.0, 2.0, 2.0),
        # These values from SPM2
        data_summary=dict(min=0.20784314, max=0.74901961, mean=0.60602819),
        is_proxy=True,
    ),
    dict(
        fname=pjoin(data_path, 'minc1_1_scale.mnc'),
        shape=(10, 20, 20),
        dtype=np.uint8,
        affine=np.array(
            [
                [0, 0, 2.0, -20],
                [0, 2.0, 0, -20],
                [2.0, 0, 0, -10],
                [0, 0, 0, 1],
            ]
        ),
        zooms=(2.0, 2.0, 2.0),
        # These values from mincstats
        data_summary=dict(min=0.2082842439, max=0.2094327615, mean=0.2091292083),
        is_proxy=True,
    ),
    dict(
        fname=pjoin(data_path, 'minc1_4d.mnc'),
        shape=(2, 10, 20, 20),
        dtype=np.uint8,
        affine=np.array(
            [
                [0, 0, 2.0, -20],
                [0, 2.0, 0, -20],
                [2.0, 0, 0, -10],
                [0, 0, 0, 1],
            ]
        ),
        zooms=(1.0, 2.0, 2.0, 2.0),
        # These values from mincstats
        data_summary=dict(min=0.2078431373, max=1.498039216, mean=0.9090422837),
        is_proxy=True,
    ),
    dict(
        fname=pjoin(data_path, 'minc1-no-att.mnc'),
        shape=(10, 20, 20),
        dtype=np.uint8,
        affine=np.array(
            [
                [0, 0, 1.0, 0],
                [0, 1.0, 0, 0],
                [1.0, 0, 0, 0],
                [0, 0, 0, 1],
            ]
        ),
        zooms=(1.0, 1.0, 1.0),
        # These values from SPM2/mincstats
        data_summary=dict(min=0.20784314, max=0.74901961, mean=0.6061103),
        is_proxy=True,
    ),
]


def _encode_nc_values(arr, typecode, signtype=None):
    """Encode array/scalar into NetCDF-3 signed big-endian representation."""
    arr = np.asarray(arr)
    if typecode == 'c':
        return arr.astype('S1')
    if typecode in ('f', 'd'):
        return arr.astype(f'>{typecode}')
    itemsize = {'b': 1, 'h': 2, 'i': 4}[typecode]
    if signtype == b'unsigned' or np.issubdtype(arr.dtype, np.unsignedinteger):
        return arr.astype(f'>u{itemsize}').view(f'>i{itemsize}')
    return arr.astype(f'>i{itemsize}')


def _make_minc1(
    path,
    data,
    *,
    dims=('zspace', 'yspace', 'xspace'),
    dim_attrs=None,
    dim_offsets=None,
    dim_widths=None,
    omit_dim_vars=(),
    global_attrs=None,
    info_vars=None,
    signtype=_OMIT,
    nc_typecode=None,
    valid_range=_OMIT,
    valid_min=_OMIT,
    valid_max=_OMIT,
    image_min=0.0,
    image_max=1.0,
    imin_dims=(),
    imax_dims=(),
    imin_typecode='d',
    imax_typecode='d',
    imin_signtype=_OMIT,
    imax_signtype=_OMIT,
    complete=b'true_',
    version=1,
):
    """Programmatically create a synthetic MINC1 file using nibabel's netcdf_file."""
    arr = np.asarray(data)
    assert len(dims) == arr.ndim
    dim_attrs = dim_attrs or {}
    dim_offsets = dim_offsets or {}
    dim_widths = dim_widths or {}
    global_attrs = global_attrs or {}
    info_vars = info_vars or {}

    if nc_typecode is None:
        dt = arr.dtype
        nc_typecode = {
            np.dtype('u1'): 'b',
            np.dtype('i1'): 'b',
            np.dtype('u2'): 'h',
            np.dtype('i2'): 'h',
            np.dtype('u4'): 'i',
            np.dtype('i4'): 'i',
            np.dtype('f4'): 'f',
            np.dtype('f8'): 'd',
        }[dt.newbyteorder('=')]
        if signtype is _OMIT and nc_typecode in ('b', 'h', 'i'):
            signtype = b'unsigned' if np.issubdtype(dt, np.unsignedinteger) else b'signed__'

    with netcdf_file(str(path), 'w', version=version) as nc:
        for gk, gv in global_attrs.items():
            setattr(nc, gk, gv)

        for name, length in zip(dims, arr.shape):
            nc.createDimension(name, int(length))
            if name in omit_dim_vars:
                continue
            if name in dim_offsets:
                dvar = nc.createVariable(name, 'd', (name,))
                dvar[:] = np.asarray(dim_offsets[name], dtype='>f8')
            else:
                dvar = nc.createVariable(name, 'i', ())
                dvar.data[()] = 0
            attrs = dict(spacing=b'regular__', step=np.float64(1.0), start=np.float64(0.0))
            attrs.update(dim_attrs.get(name, {}))
            for k, v in attrs.items():
                if v is not _OMIT:
                    setattr(dvar, k, v)
            if name in dim_widths:
                wvar = nc.createVariable(f'{name}-width', 'd', (name,))
                wvar.vartype = b'dim-width____'
                wvar[:] = np.asarray(dim_widths[name], dtype='>f8')

        for vname, vattrs in info_vars.items():
            ivar = nc.createVariable(vname, 'i', ())
            ivar.data[()] = 0
            for k, v in vattrs.items():
                setattr(ivar, k, v)

        img_var = nc.createVariable('image', nc_typecode, dims)
        if signtype not in (_OMIT, None):
            img_var.signtype = signtype
        if valid_range is not _OMIT:
            img_var.valid_range = valid_range
        if valid_min is not _OMIT:
            img_var.valid_min = valid_min
        if valid_max is not _OMIT:
            img_var.valid_max = valid_max
        if complete is not _OMIT:
            img_var.complete = complete
        img_var[:] = _encode_nc_values(
            arr, nc_typecode, signtype if isinstance(signtype, bytes) else None
        )

        for var_name, val, vdims, vtype, vsign in (
            ('image-min', image_min, imin_dims, imin_typecode, imin_signtype),
            ('image-max', image_max, imax_dims, imax_typecode, imax_signtype),
        ):
            if val is None:
                continue
            var = nc.createVariable(var_name, vtype, vdims)
            if vsign not in (_OMIT, None):
                var.signtype = vsign
            encoded = _encode_nc_values(val, vtype, vsign if isinstance(vsign, bytes) else None)
            if len(vdims) == 0:
                var.data[()] = encoded
            else:
                var[:] = encoded

    return path


class _TestMincFile:
    module = minc1
    file_class = Minc1File
    image_class = Minc1Image
    opener = staticmethod(netcdf_file)
    test_files = EXAMPLE_IMAGES

    def test_mincfile(self):
        for tp in self.test_files:
            with self.opener(tp['fname'], 'r') as mnc_obj:
                mnc = self.file_class(mnc_obj)
                assert mnc.get_data_dtype().type == tp['dtype']
                assert mnc.get_data_shape() == tp['shape']
                assert mnc.get_zooms() == tp['zooms']
                assert_array_equal(mnc.get_affine(), tp['affine'])
                data = mnc.get_scaled_data()
                assert data.shape == tp['shape']
                # Release references to mmapped NetCDF arrays before closing
                del mnc, data

    def test_mincfile_slicing(self):
        # Test slicing and scaling of mincfile data
        for tp in self.test_files:
            with self.opener(tp['fname'], 'r') as mnc_obj:
                mnc = self.file_class(mnc_obj)
                data = mnc.get_scaled_data()
                for slicedef in (
                    (slice(None),),
                    (1,),
                    (slice(None), 1),
                    (1, slice(None)),
                    (slice(None), 1, 1),
                    (1, slice(None), 1),
                    (1, 1, slice(None)),
                ):
                    sliced_data = mnc.get_scaled_data(slicedef)
                    assert_array_equal(sliced_data, data[slicedef])
                # Release references to mmapped NetCDF arrays before closing
                del mnc, data

    def test_load(self):
        # Check highest level load of minc works
        for tp in self.test_files:
            img = load(tp['fname'])
            assert isinstance(img, self.image_class)
            assert img.get_data_dtype().type == tp['dtype']
            assert img.header.get_zooms() == tp['zooms']
            assert_array_equal(img.affine, tp['affine'])
            assert_array_equal(img.header.get_best_affine(), tp['affine'])
            data = img.get_fdata()
            assert data.shape == tp['shape']
            # min, max, mean values from read in SPM2 / minctools
            assert_data_similar(data, tp)
            # check if mnc can be converted to nifti
            ni_img = Nifti1Image.from_image(img)
            assert_array_equal(ni_img.affine, tp['affine'])
            assert_array_equal(ni_img.get_fdata(), data)

    def test_array_proxy_slicing(self):
        # Test slicing of array proxy
        for tp in self.test_files:
            samples = list(slicer_samples(tp['shape']))
            # Use keep_file_open=True for the exhaustive slicer_samples loop to
            # avoid tens of thousands of repeated HDF5 open/close cycles under
            # parallel threading.
            img = load(tp['fname'], keep_file_open=True)
            try:
                arr = img.get_fdata()
                prox = img.dataobj
                assert prox.is_proxy
                for sliceobj in samples:
                    assert_array_equal(arr[sliceobj], prox[sliceobj])
            finally:
                img.dataobj.minc_file.close()
            # Also verify default keep_file_open=False on a representative subset
            img_closed = load(tp['fname'], keep_file_open=False)
            prox_closed = img_closed.dataobj
            for sliceobj in samples[::200]:
                assert_array_equal(arr[sliceobj], prox_closed[sliceobj])

    def test_compressed(self, tmp_path):
        # Both MINC1 and MINC2 support whole-file compression (.gz, .bz2, .zst)
        openers_exts = [(gzip.open, '.gz'), (bz2.BZ2File, '.bz2')]
        if HAVE_ZSTD:
            openers_exts.append((zstd.ZstdFile, '.zst'))
        for idx, tp in enumerate(self.test_files):
            content = Path(tp['fname']).read_bytes()
            for opener, ext in openers_exts:
                fname = tmp_path / f'test_{idx}.mnc{ext}'
                with opener(fname, 'wb') as fobj:
                    fobj.write(content)
                for loader in (self.module.load, load):
                    img = loader(fname)
                    assert isinstance(img, self.image_class)
                    assert img.header.get_zooms() == tp['zooms']
                    assert_array_equal(img.affine, tp['affine'])
                    data = img.get_fdata()
                    assert_data_similar(data, tp)
                    del img


class TestMinc1File(_TestMincFile):
    pass


# Test the Minc header
def test_header_data_io():
    bio = BytesIO()
    hdr = MincHeader()
    arr = np.arange(24).reshape((2, 3, 4))
    with pytest.raises(NotImplementedError):
        hdr.data_to_fileobj(arr, bio)
    with pytest.raises(NotImplementedError):
        hdr.data_from_fileobj(bio)


class TestMinc1Image(tsi.TestSpatialImage):
    image_class = Minc1Image
    eg_images = (pjoin(data_path, 'tiny.mnc'),)
    module = minc1

    def test_data_to_from_fileobj(self):
        # Check data_from_fileobj of header raises an error
        for fpath in self.eg_images:
            img = self.module.load(fpath)
            bio = BytesIO()
            arr = np.arange(24).reshape((2, 3, 4))
            with pytest.raises(NotImplementedError):
                img.header.data_to_fileobj(arr, bio)
            with pytest.raises(NotImplementedError):
                img.header.data_from_fileobj(bio)


# ---------------------------------------------------------------------------
# Synthetic PR 1 regression tests: Data scaling (DS-01..DS-19)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('dtype', 'vals'),
    [
        (np.int16, np.array([[[100, -250], [1000, 30000]], [[-1, 513], [2048, -12345]]])),
        (np.uint16, np.array([[[100, 500], [1000, 40000]], [[0, 65535], [32768, 12345]]])),
        (np.int32, np.array([[[100, -100000], [70000, 1234567]], [[-1, 256], [65536, -50000]]])),
        (np.uint32, np.array([[[100, 50000], [70000, 3000000000]], [[0, 256], [65536, 40000]]])),
        (np.float32, np.array([[[1.0, -2.25], [3.5, 100.125]], [[0.0, 0.5], [-42.75, 12.375]]])),
        (np.float64, np.array([[[1.0, -2.25], [3.5, 1e10]], [[0.0, 1e-7], [-42.75, 12.375]]])),
    ],
)
def test_minc1_scalar_indexing_multibyte(tmp_path, dtype, vals):
    """DS-01 & DS-05: scalar indexing must not byte-swap; floats return native endian."""
    arr = vals.astype(dtype)
    path = _make_minc1(
        tmp_path / f'scalar_{np.dtype(dtype).name}.mnc',
        arr,
        valid_range=(
            _OMIT
            if np.issubdtype(dtype, np.floating)
            else np.array([np.iinfo(dtype).min, np.iinfo(dtype).max], dtype='>f8')
        ),
        image_min=0.0,
        image_max=1000.0,
    )
    img = Minc1Image.from_filename(path)
    full = np.asarray(img.dataobj)
    if np.issubdtype(dtype, np.floating):
        assert full.dtype.isnative
        assert_array_equal(full, arr)
    for idx in np.ndindex(arr.shape):
        assert_allclose(img.dataobj[idx], full[idx], rtol=1e-12, atol=1e-12)
    assert_allclose(img.dataobj[1], full[1])
    assert_allclose(img.dataobj[1, 0], full[1, 0])


@pytest.mark.parametrize(
    ('dtype', 'vr_dtype', 'vrange_vals', 'raw_vals'),
    [
        (np.uint8, '>i1', [0, 255], [0, 128, 255, 64]),
        (np.uint16, '>i2', [0, 65535], [0, 1000, 40000, 65535]),
        (np.uint16, '>i2', [32768, 65535], [32768, 40000, 50000, 65535]),
        (np.uint32, '>i4', [0, 4294967295], [0, 100000, 2147483648, 4294967295]),
        # Different-width signed NetCDF attr (NC_BYTE) on uint16 image
        (np.uint16, '>i1', [0, 255], [0, 64, 128, 255]),
    ],
)
def test_minc1_unsigned_valid_range(tmp_path, dtype, vr_dtype, vrange_vals, raw_vals):
    """DS-02: signed NetCDF valid_range attrs on unsigned images reinterpret as unsigned."""
    arr = np.array(raw_vals, dtype=dtype).reshape(1, 2, 2)
    vr_u = np.dtype(vr_dtype).str.replace('i', 'u')
    vr_signed_attr = np.array(vrange_vals, dtype=vr_u).view(vr_dtype)
    path = _make_minc1(
        tmp_path / f'unsigned_vr_{np.dtype(dtype).name}_{vr_dtype[1:]}.mnc',
        arr,
        valid_range=vr_signed_attr,
        image_min=0.0,
        image_max=100.0,
    )
    img = Minc1Image.from_filename(path)
    data = img.get_fdata()
    dmin, dmax = float(vrange_vals[0]), float(vrange_vals[1])
    expected = (arr.astype(np.float64) - dmin) / (dmax - dmin) * 100.0
    assert_allclose(data, expected, rtol=1e-10, atol=1e-10)
    # Also verify unsigned valid_min/valid_max stored as signed NC_SHORT attrs
    if dtype == np.uint16 and vr_dtype == '>i2' and vrange_vals == [0, 65535]:
        p_mm = _make_minc1(
            tmp_path / 'unsigned_vmin_vmax_u16.mnc',
            arr,
            valid_min=np.int16(0),
            valid_max=np.int16(-1),
            image_min=0.0,
            image_max=100.0,
        )
        assert_allclose(
            Minc1Image.from_filename(p_mm).get_fdata(), expected, rtol=1e-10, atol=1e-10
        )


def test_minc1_missing_signtype_and_char_rejection(tmp_path):
    """DS-04: missing/unknown signtype follows libminc defaults; NC_CHAR raises MincError."""
    for tc, expected_dt in (('b', np.uint8), ('h', np.int16), ('i', np.int32)):
        arr = np.arange(8, dtype=expected_dt).reshape(2, 2, 2)
        p_missing = _make_minc1(tmp_path / f'nosign_{tc}.mnc', arr, nc_typecode=tc, signtype=None)
        img = Minc1Image.from_filename(p_missing)
        assert img.get_data_dtype().type == expected_dt
        assert np.isfinite(img.get_fdata()).all()

        p_unk = _make_minc1(
            tmp_path / f'unksign_{tc}.mnc', arr, nc_typecode=tc, signtype=b'invalid_'
        )
        img_unk = Minc1Image.from_filename(p_unk)
        assert img_unk.get_data_dtype().type == expected_dt

    char_arr = np.full((2, 2, 2), b'a', dtype='S1')
    p_char = _make_minc1(tmp_path / 'char.mnc', char_arr, nc_typecode='c', signtype=b'unsigned')
    with pytest.raises(MincError):
        Minc1Image.from_filename(p_char)


def test_minc1_inverted_valid_range(tmp_path):
    """DS-06: inverted valid_range [255, 0] is swapped to [0, 255]."""
    arr = np.array([[[0, 85], [170, 255]]], dtype=np.uint8)
    path = _make_minc1(
        tmp_path / 'inverted_vr.mnc',
        arr,
        valid_range=np.array([255.0, 0.0], dtype='>f8'),
        image_min=0.0,
        image_max=3.0,
    )
    img = Minc1Image.from_filename(path)
    assert_allclose(img.get_fdata(), np.array([[[0.0, 1.0], [2.0, 3.0]]]))


def test_minc1_valid_min_max_and_malformed_range(tmp_path):
    """DS-07: independent valid_min / valid_max and malformed valid_range fallback."""
    arr = np.array([[[0, 50], [100, 200]]], dtype=np.uint8)

    # Only valid_max=100 -> valid range [0, 100]
    p_vmax = _make_minc1(
        tmp_path / 'vmax_only.mnc',
        arr,
        valid_max=np.float64(100.0),
        image_min=0.0,
        image_max=10.0,
    )
    assert_allclose(Minc1Image.from_filename(p_vmax).get_fdata(), [[[0.0, 5.0], [10.0, 10.0]]])

    # Only valid_min=50 -> valid range [50, 255]
    p_vmin = _make_minc1(
        tmp_path / 'vmin_only.mnc',
        arr,
        valid_min=np.float64(50.0),
        image_min=0.0,
        image_max=205.0,
    )
    assert_allclose(Minc1Image.from_filename(p_vmin).get_fdata(), [[[0.0, 0.0], [50.0, 150.0]]])

    # Both valid_min and valid_max without valid_range
    p_both = _make_minc1(
        tmp_path / 'vmin_vmax.mnc',
        arr,
        valid_min=np.float64(50.0),
        valid_max=np.float64(150.0),
        image_min=0.0,
        image_max=10.0,
    )
    assert_allclose(Minc1Image.from_filename(p_both).get_fdata(), [[[0.0, 0.0], [5.0, 10.0]]])

    # Malformed valid_range (scalar or len != 2) falls back to valid_min/valid_max/dtype
    for name, bad_vr in (('scalar', np.float64(42.0)), ('len3', np.array([0.0, 10.0, 20.0]))):
        p_bad = _make_minc1(
            tmp_path / f'bad_vr_{name}.mnc',
            arr,
            valid_range=bad_vr,
            valid_max=np.float64(200.0),
            image_min=0.0,
            image_max=20.0,
        )
        assert_allclose(Minc1Image.from_filename(p_bad).get_fdata(), [[[0.0, 5.0], [10.0, 20.0]]])


def test_minc1_out_of_dtype_valid_range_warns(tmp_path):
    """DS-08: out-of-dtype valid_range warns rather than raising ValueError."""
    arr = np.array([[[0, 125], [250, 255]]], dtype=np.uint8)
    path = _make_minc1(
        tmp_path / 'oob_vr.mnc',
        arr,
        valid_range=np.array([-10.0, 260.0], dtype='>f8'),
        image_min=0.0,
        image_max=270.0,
    )
    img = Minc1Image.from_filename(path)
    with pytest.warns(UserWarning):
        data = img.get_fdata()
    assert_allclose(data, arr.astype(np.float64) + 10.0)


def test_minc1_degenerate_valid_range_constant(tmp_path):
    """DS-10: dmax == dmin returns constant imin without 0/0 NaN."""
    arr = np.zeros((2, 3, 4), dtype=np.uint8)
    path = _make_minc1(
        tmp_path / 'const_vr.mnc',
        arr,
        valid_range=np.array([5.0, 5.0], dtype='>f8'),
        image_min=7.5,
        image_max=7.5,
    )
    img = Minc1Image.from_filename(path)
    data = img.get_fdata()
    assert np.isfinite(data).all()
    assert_array_equal(data, np.full((2, 3, 4), 7.5))
    assert_array_equal(img.dataobj[0, 1, :], np.full((4,), 7.5))


def test_minc1_missing_image_min_max(tmp_path):
    """DS-11: missing image-min/image-max defaults [0.0, 1.0] for int, unscaled for float."""
    u8 = np.array([[[0, 255], [127, 255]]], dtype=np.uint8)
    p_int = _make_minc1(tmp_path / 'no_minmax_int.mnc', u8, image_min=None, image_max=None)
    img_int = Minc1Image.from_filename(p_int)
    assert_allclose(img_int.get_fdata(), u8.astype(np.float64) / 255.0)

    f32 = np.array([[[1.5, -2.5], [3.25, 0.0]]], dtype=np.float32)
    p_flt = _make_minc1(tmp_path / 'no_minmax_flt.mnc', f32, image_min=None, image_max=None)
    img_flt = Minc1Image.from_filename(p_flt)
    assert_array_equal(img_flt.get_fdata(), f32.astype(np.float64))


def test_minc1_generalized_scale_dims(tmp_path):
    """DS-13: 5D 3-dim scaling, non-prefix dims, reordered dims, nscales==ndim, mismatched dims."""
    # 1. 5D volume with 3 scaling dims
    arr5 = np.arange(2 * 2 * 3 * 2 * 2, dtype=np.uint8).reshape(2, 2, 3, 2, 2)
    imin5 = np.arange(12, dtype=np.float64).reshape(2, 2, 3)
    imax5 = imin5 + 255.0
    p5 = _make_minc1(
        tmp_path / 'scale_5d.mnc',
        arr5,
        dims=('time', 'vector_dimension', 'zspace', 'yspace', 'xspace'),
        image_min=imin5,
        image_max=imax5,
        imin_dims=('time', 'vector_dimension', 'zspace'),
        imax_dims=('time', 'vector_dimension', 'zspace'),
    )
    img5 = Minc1Image.from_filename(p5)
    exp5 = arr5.astype(np.float64) + imin5[..., None, None]
    assert_allclose(img5.get_fdata(), exp5)
    assert_allclose(img5.dataobj[1, 0, :, 1, :], exp5[1, 0, :, 1, :])

    # 2. Non-prefix scaling dim ('zspace',) on 4D ('time', 'zspace', 'yspace', 'xspace')
    arr4 = np.arange(2 * 3 * 2 * 2, dtype=np.uint8).reshape(2, 3, 2, 2)
    imin_z = np.array([10.0, 20.0, 30.0])
    imax_z = imin_z + 255.0
    p4 = _make_minc1(
        tmp_path / 'scale_nonprefix.mnc',
        arr4,
        dims=('time', 'zspace', 'yspace', 'xspace'),
        image_min=imin_z,
        image_max=imax_z,
        imin_dims=('zspace',),
        imax_dims=('zspace',),
    )
    img4 = Minc1Image.from_filename(p4)
    exp4 = arr4.astype(np.float64) + imin_z[None, :, None, None]
    assert_allclose(img4.get_fdata(), exp4)
    assert_allclose(img4.dataobj[:, 2, 0, :], exp4[:, 2, 0, :])
    assert_allclose(img4.dataobj[1, 1, 1, 0], exp4[1, 1, 1, 0])

    # 3. Reordered scale dims ('yspace', 'zspace') on ('zspace', 'yspace', 'xspace')
    arr3 = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    imin_yz = np.arange(6, dtype=np.float64).reshape(3, 2) * 10.0
    imax_yz = imin_yz + 255.0
    p_reord = _make_minc1(
        tmp_path / 'scale_reordered.mnc',
        arr3,
        image_min=imin_yz,
        image_max=imax_yz,
        imin_dims=('yspace', 'zspace'),
        imax_dims=('yspace', 'zspace'),
    )
    img_reord = Minc1Image.from_filename(p_reord)
    exp_reord = arr3.astype(np.float64) + imin_yz.T[:, :, None]
    assert_allclose(img_reord.get_fdata(), exp_reord)
    assert_allclose(img_reord.dataobj[1, :, 2], exp_reord[1, :, 2])

    # 4. nscales == ndim (3D scale on 3D image)
    imin_full = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    imax_full = imin_full + 255.0
    p_full = _make_minc1(
        tmp_path / 'scale_full.mnc',
        arr3,
        image_min=imin_full,
        image_max=imax_full,
        imin_dims=('zspace', 'yspace', 'xspace'),
        imax_dims=('zspace', 'yspace', 'xspace'),
    )
    img_full = Minc1Image.from_filename(p_full)
    exp_full = arr3.astype(np.float64) + imin_full
    assert_allclose(img_full.get_fdata(), exp_full)
    assert_allclose(img_full.dataobj[1, 2, 3], exp_full[1, 2, 3])

    # 5. Mismatched image-min (scalar) and image-max (1D zspace)
    imax_1d = np.array([255.0, 510.0])
    p_mis = _make_minc1(
        tmp_path / 'scale_mismatch.mnc',
        arr3,
        image_min=0.0,
        image_max=imax_1d,
        imin_dims=(),
        imax_dims=('zspace',),
    )
    img_mis = Minc1Image.from_filename(p_mis)
    exp_mis = arr3.astype(np.float64) * (imax_1d[:, None, None] / 255.0)
    assert_allclose(img_mis.get_fdata(), exp_mis)
    assert_allclose(img_mis.dataobj[1, :, :], exp_mis[1, :, :])


def test_minc1_integer_scale_overflow_underflow(tmp_path):
    """DS-14: uint16 imax < imin underflow & int16 imax - imin overflow avoided via float64."""
    arr = np.array([[[0, 128], [255, 51]]], dtype=np.uint8)
    # uint16 imin=20, imax=10 -> without float64 cast, (10 - 20) underflows to 65526
    p_u16 = _make_minc1(
        tmp_path / 'u16_underflow.mnc',
        arr,
        image_min=20,
        image_max=10,
        imin_typecode='h',
        imax_typecode='h',
        imin_signtype=b'unsigned',
        imax_signtype=b'unsigned',
    )
    exp_u16 = 20.0 + (arr.astype(np.float64) / 255.0) * (10.0 - 20.0)
    assert_allclose(Minc1Image.from_filename(p_u16).get_fdata(), exp_u16)

    # int16 imin=-30000, imax=30000 -> without float64 cast, overflows int16
    p_i16 = _make_minc1(
        tmp_path / 'i16_overflow.mnc',
        arr,
        image_min=-30000,
        image_max=30000,
        imin_typecode='h',
        imax_typecode='h',
        imin_signtype=b'signed__',
        imax_signtype=b'signed__',
    )
    exp_i16 = -30000.0 + (arr.astype(np.float64) / 255.0) * 60000.0
    assert_allclose(Minc1Image.from_filename(p_i16).get_fdata(), exp_i16)


def test_minc1_bool_and_ndarray_indexing():
    """DS-15: scalar bool indexing raises ValueError; bare ndarray does not crash on == ()."""
    # Slice-scaled image
    img = Minc1Image.from_filename(pjoin(data_path, 'tiny.mnc'))
    arr = img.get_fdata()
    for bidx in (True, False, np.bool_(True), np.bool_(False), np.array(True)):
        with pytest.raises(ValueError, match='fancy'):
            _ = img.dataobj[bidx]
    # 0-D integer ndarray is basic indexing
    assert_array_equal(img.dataobj[np.array(1)], arr[1])
    # 1-D ndarray on slice-scaled image raises fancy indexing ValueError (not ambiguous truth)
    with pytest.raises(ValueError, match='fancy'):
        _ = img.dataobj[np.array([0, 2])]

    # Global-scaled image supports bare ndarray indexing without crashing on sliceobj == ()
    img_glob = Minc1Image.from_filename(pjoin(data_path, 'minc1_1_scale.mnc'))
    arr_glob = img_glob.get_fdata()
    assert_array_equal(img_glob.dataobj[np.array([0, 2])], arr_glob[[0, 2]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_minc1_float_proxy_isolation(tmp_path, dtype):
    """DS-16 & DS-05: mutating np.asarray(dataobj) on MINC1 float must not mutate proxy."""
    orig = np.arange(24, dtype=dtype).reshape(2, 3, 4) + 0.5
    path = _make_minc1(tmp_path / f'iso_{np.dtype(dtype).name}.mnc', orig)
    img = Minc1Image.from_filename(path)
    arr = np.asarray(img.dataobj)
    assert arr.dtype.isnative
    assert_array_equal(arr, orig)
    arr[:] = -999.0
    img.uncache()
    assert_array_equal(np.asarray(img.dataobj), orig)
    assert_array_equal(img.get_fdata(), orig.astype(np.float64))


def test_minc1_incomplete_warns_and_endpoint_precision(tmp_path):
    """DS-19: complete=false emits UserWarning; scaling preserves exact endpoints."""
    arr = np.array([[[100, 200], [250, 300]]], dtype=np.int16)
    imin, imax = 1e6, 1e6 + 1e-3
    path = _make_minc1(
        tmp_path / 'incomplete.mnc',
        arr,
        valid_range=np.array([100.0, 300.0], dtype='>f8'),
        image_min=imin,
        image_max=imax,
        complete=b'false',
    )
    with pytest.warns(UserWarning, match='incomplete'):
        img = Minc1Image.from_filename(path)
    data = img.get_fdata()
    assert data[0, 0, 0] == imin
    assert data[0, 1, 1] == imax


# ---------------------------------------------------------------------------
# Synthetic PR 1 regression tests: Geometry (GEO-01..GEO-08, META-01..META-03)
# ---------------------------------------------------------------------------


def test_minc1_4d_geometry_and_reorient_guard(tmp_path):
    """GEO-01, GEO-03, META-01, META-03: 4D zooms/affine preserved; reorient raises ValueError."""
    arr = np.arange(2 * 3 * 4 * 5, dtype=np.uint8).reshape(2, 3, 4, 5)
    p1 = _make_minc1(
        tmp_path / 'minc1_4d_tzyx.mnc',
        arr,
        dims=('time', 'zspace', 'yspace', 'xspace'),
        dim_attrs={
            'time': {'step': np.float64(5.0), 'start': np.float64(0.0)},
            'zspace': {'step': np.float64(3.0), 'start': np.float64(-6.0)},
            'yspace': {'step': np.float64(2.0), 'start': np.float64(-4.0)},
            'xspace': {'step': np.float64(1.5), 'start': np.float64(-3.0)},
        },
    )
    img1 = Minc1Image.from_filename(p1)
    expected_aff1 = np.array(
        [
            [0.0, 0.0, 1.5, -3.0],
            [0.0, 2.0, 0.0, -4.0],
            [3.0, 0.0, 0.0, -6.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    assert img1.header.get_zooms() == (5.0, 3.0, 2.0, 1.5)
    assert_array_equal(img1.affine, expected_aff1)
    assert_array_equal(img1.header.get_best_affine(), expected_aff1)
    assert_array_equal(img1.header.get_base_affine(), expected_aff1)
    assert_array_equal(img1.header.copy().get_best_affine(), expected_aff1)
    with pytest.raises(ValueError, match='non-spatial-first'):
        img1.as_reoriented(np.array([[0, 1], [1, 1], [2, 1]]))
    with pytest.raises(ValueError, match='non-spatial-first'):
        as_closest_canonical(img1)

    # Interleaved non-spatial dim: (xspace, time, zspace, yspace)
    p2 = _make_minc1(
        tmp_path / 'minc1_4d_xtzy.mnc',
        arr,
        dims=('xspace', 'time', 'zspace', 'yspace'),
        dim_attrs={
            'xspace': {'step': np.float64(1.5), 'start': np.float64(-3.0)},
            'time': {'step': np.float64(5.0), 'start': np.float64(0.0)},
            'zspace': {'step': np.float64(3.0), 'start': np.float64(-6.0)},
            'yspace': {'step': np.float64(2.0), 'start': np.float64(-4.0)},
        },
    )
    img2 = Minc1Image.from_filename(p2)
    expected_aff2 = np.array(
        [
            [1.5, 0.0, 0.0, -3.0],
            [0.0, 0.0, 2.0, -4.0],
            [0.0, 3.0, 0.0, -6.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    assert img2.header.get_zooms() == (1.5, 5.0, 3.0, 2.0)
    assert_array_equal(img2.affine, expected_aff2)
    assert_array_equal(img2.header.get_best_affine(), expected_aff2)
    with pytest.raises(ValueError, match='non-spatial-first'):
        as_closest_canonical(img2)


def test_minc1_vector_dimension(tmp_path):
    """GEO-02: vector_dimension omitted, without spacing/step, or at axis 0 with step=0."""
    arr = np.arange(2 * 3 * 4 * 3, dtype=np.uint8).reshape(2, 3, 4, 3)
    spatial_attrs = {
        'zspace': {'step': np.float64(2.0)},
        'yspace': {'step': np.float64(2.0)},
        'xspace': {'step': np.float64(2.0)},
    }

    # Case 1: vector_dimension variable completely omitted (mincmakevector)
    p_omit = _make_minc1(
        tmp_path / 'vec_omit.mnc',
        arr,
        dims=('zspace', 'yspace', 'xspace', 'vector_dimension'),
        dim_attrs=spatial_attrs,
        omit_dim_vars=('vector_dimension',),
    )
    img_omit = Minc1Image.from_filename(p_omit)
    assert img_omit.shape == (2, 3, 4, 3)
    assert img_omit.header.get_zooms() == (2.0, 2.0, 2.0, 0.0)

    # Case 2: vector_dimension present without spacing or step (mincconvert)
    p_nospacing = _make_minc1(
        tmp_path / 'vec_nospacing.mnc',
        arr,
        dims=('zspace', 'yspace', 'xspace', 'vector_dimension'),
        dim_attrs={
            **spatial_attrs,
            'vector_dimension': {'spacing': _OMIT, 'step': _OMIT, 'start': _OMIT},
        },
    )
    img_ns = Minc1Image.from_filename(p_nospacing)
    assert img_ns.header.get_zooms() == (2.0, 2.0, 2.0, 0.0)

    # Case 3: vector_dimension in axis 0 with step=0.0
    arr_first = np.moveaxis(arr, -1, 0)
    p_first = _make_minc1(
        tmp_path / 'vec_first.mnc',
        arr_first,
        dims=('vector_dimension', 'zspace', 'yspace', 'xspace'),
        dim_attrs={**spatial_attrs, 'vector_dimension': {'step': np.float64(0.0)}},
    )
    img_first = Minc1Image.from_filename(p_first)
    assert img_first.header.get_zooms() == (0.0, 2.0, 2.0, 2.0)


def test_minc1_non_unit_direction_cosines(tmp_path):
    """GEO-04: non-unit direction_cosines are normalized in rotation and origin."""
    arr = np.zeros((2, 3, 4), dtype=np.uint8)
    path = _make_minc1(
        tmp_path / 'nonunit_cos.mnc',
        arr,
        dim_attrs={
            'zspace': {
                'direction_cosines': np.array([0.0, 0.0, 3.0], dtype='>f8'),
                'step': np.float64(2.0),
                'start': np.float64(6.0),
            },
            'yspace': {
                'direction_cosines': np.array([-1.0, 1.0, 0.0], dtype='>f8'),
                'step': np.float64(2.0),
                'start': np.float64(0.0),
            },
            'xspace': {
                'direction_cosines': np.array([1.0, 1.0, 0.0], dtype='>f8'),
                'step': np.float64(2.0),
                'start': np.float64(10.0),
            },
        },
    )
    img = Minc1Image.from_filename(path)
    s = 1.0 / np.sqrt(2.0)
    expected_aff = np.array(
        [
            [0.0, -2.0 * s, 2.0 * s, 10.0 * s],
            [0.0, 2.0 * s, 2.0 * s, 10.0 * s],
            [2.0, 0.0, 0.0, 6.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    assert_allclose(img.affine, expected_aff, rtol=1e-12, atol=1e-12)
    assert_allclose(img.header.get_zooms(), (2.0, 2.0, 2.0), rtol=1e-12)


def test_minc1_custom_kspace_and_frequency_dims(tmp_path):
    """GEO-05: custom 'kspace' is non-spatial; {x,y,z}frequency are spatial."""
    arr4 = np.zeros((2, 3, 4, 5), dtype=np.uint8)
    p_kspace = _make_minc1(
        tmp_path / 'kspace.mnc',
        arr4,
        dims=('kspace', 'zspace', 'yspace', 'xspace'),
        dim_attrs={
            'kspace': {'step': np.float64(4.0)},
            'zspace': {'step': np.float64(3.0)},
            'yspace': {'step': np.float64(2.0)},
            'xspace': {'step': np.float64(1.0)},
        },
    )
    img_k = Minc1Image.from_filename(p_kspace)
    assert img_k.shape == (2, 3, 4, 5)
    assert img_k.header.get_zooms() == (4.0, 3.0, 2.0, 1.0)

    arr3 = np.zeros((3, 4, 5), dtype=np.uint8)
    p_freq = _make_minc1(
        tmp_path / 'freq.mnc',
        arr3,
        dims=('zfrequency', 'yfrequency', 'xfrequency'),
        dim_attrs={
            'zfrequency': {'step': np.float64(3.0), 'start': np.float64(-3.0)},
            'yfrequency': {'step': np.float64(2.0), 'start': np.float64(-2.0)},
            'xfrequency': {'step': np.float64(1.0), 'start': np.float64(-1.0)},
        },
    )
    img_f = Minc1Image.from_filename(p_freq)
    expected_aff = np.array(
        [
            [0.0, 0.0, 1.0, -1.0],
            [0.0, 2.0, 0.0, -2.0],
            [3.0, 0.0, 0.0, -3.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    assert_array_equal(img_f.affine, expected_aff)
    assert img_f.header.get_zooms() == (3.0, 2.0, 1.0)


def test_minc1_spacing_handling(tmp_path):
    """GEO-06: irregular time allowed, irregular spatial rejected, omitted spacing defaults."""
    arr4 = np.zeros((2, 2, 2, 2), dtype=np.uint8)
    p_irreg_time = _make_minc1(
        tmp_path / 'irreg_time.mnc',
        arr4,
        dims=('time', 'zspace', 'yspace', 'xspace'),
        dim_attrs={'time': {'spacing': b'irregular'}},
    )
    img_t = Minc1Image.from_filename(p_irreg_time)
    assert img_t.shape == (2, 2, 2, 2)

    arr3 = np.zeros((2, 2, 2), dtype=np.uint8)
    p_irreg_sp = _make_minc1(
        tmp_path / 'irreg_spatial.mnc',
        arr3,
        dim_attrs={'zspace': {'spacing': b'irregular'}},
    )
    with pytest.raises(ValueError, match='Irregular spacing'):
        Minc1Image.from_filename(p_irreg_sp)

    p_omit = _make_minc1(
        tmp_path / 'omit_spacing.mnc',
        arr3,
        dim_attrs={'zspace': {'spacing': _OMIT}},
    )
    img_omit = Minc1Image.from_filename(p_omit)
    assert img_omit.shape == (2, 2, 2)

    p_bad = _make_minc1(
        tmp_path / 'bad_spacing.mnc',
        arr3,
        dim_attrs={'zspace': {'spacing': b'bogus'}},
    )
    with pytest.warns(UserWarning, match='Invalid spacing declaration'):
        img_bad = Minc1Image.from_filename(p_bad)
    assert img_bad.shape == (2, 2, 2)


def test_minc1_2d_spatial_raises_minc_error(tmp_path):
    """GEO-07: 2D spatial MINC1 raises clean MincError (not broadcast ValueError)."""
    arr2 = np.zeros((4, 5), dtype=np.uint8)
    path = _make_minc1(tmp_path / 'spatial_2d.mnc', arr2, dims=('yspace', 'xspace'))
    with pytest.raises(MincError):
        Minc1Image.from_filename(path)


def test_minc1_degenerate_geometry_rejected(tmp_path):
    """GEO-08: zero direction_cosines and NaN step rejected with MincError."""
    arr = np.zeros((2, 2, 2), dtype=np.uint8)
    p_zero = _make_minc1(
        tmp_path / 'zero_cos.mnc',
        arr,
        dim_attrs={'xspace': {'direction_cosines': np.array([0.0, 0.0, 0.0], dtype='>f8')}},
    )
    with pytest.raises(MincError):
        Minc1Image.from_filename(p_zero)

    p_nan = _make_minc1(
        tmp_path / 'nan_step.mnc',
        arr,
        dim_attrs={'xspace': {'step': np.float64(np.nan)}},
    )
    with pytest.raises(MincError):
        Minc1Image.from_filename(p_nan)

    p_nancos = _make_minc1(
        tmp_path / 'nan_cos.mnc',
        arr,
        dim_attrs={'xspace': {'direction_cosines': np.array([1.0, np.nan, 0.0], dtype='>f8')}},
    )
    with pytest.raises(MincError):
        Minc1Image.from_filename(p_nancos)


# ---------------------------------------------------------------------------
# Synthetic PR 1 regression tests: Container & lifecycle (FIO-01..04, 09, 15)
# ---------------------------------------------------------------------------


def test_minc1_cdf2_load(tmp_path):
    """FIO-01: CDF-2 (b'CDF\\x02') files are detected and loaded by nib.load()."""
    assert Minc1Header.may_contain_header(b'CDF\x01')
    assert Minc1Header.may_contain_header(b'CDF\x02')
    assert not Minc1Header.may_contain_header(b'CDF\x05')
    arr = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
    path = _make_minc1(tmp_path / 'cdf2.mnc', arr, version=2, image_min=0.0, image_max=255.0)
    assert Path(path).read_bytes()[:4] == b'CDF\x02'
    img = load(path)
    assert isinstance(img, Minc1Image)
    assert_allclose(img.get_fdata(), arr.astype(np.float64))


def test_minc1_mmap_and_stream_ownership(tmp_path):
    """FIO-02 & FIO-03: mmap=True vs False honored; caller-owned BytesIO not closed on GC."""
    arr = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
    path = _make_minc1(tmp_path / 'mmap_test.mnc', arr, image_min=0.0, image_max=255.0)

    img_mm = Minc1Image.from_filename(path, mmap=True)
    assert img_mm.dataobj.minc_file._mincfile.use_mmap is True
    assert_allclose(img_mm.get_fdata(), arr.astype(np.float64))
    del img_mm

    img_nomm = Minc1Image.from_filename(path, mmap=False)
    assert img_nomm.dataobj.minc_file._mincfile.use_mmap is False
    assert_allclose(img_nomm.get_fdata(), arr.astype(np.float64))
    del img_nomm

    bio = BytesIO(Path(path).read_bytes())
    img_bio = Minc1Image.from_file_map({'image': FileHolder(fileobj=bio)})
    assert_allclose(img_bio.get_fdata(), arr.astype(np.float64))
    del img_bio
    gc.collect()
    assert not bio.closed


def test_minc1_cdf5_and_nonzero_pos(tmp_path):
    """FIO-04: CDF-5 rejected cleanly; FileHolder(pos != 0) reads accurate data."""
    cdf5_path = tmp_path / 'cdf5.mnc'
    cdf5_path.write_bytes(b'CDF\x05' + b'\x00' * 64)
    with pytest.raises(ImageFileError):
        load(cdf5_path)
    with pytest.raises((ValueError, MincError)):
        Minc1Image.from_filename(cdf5_path)

    arr = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
    path = _make_minc1(tmp_path / 'pos_test.mnc', arr, image_min=0.0, image_max=255.0)
    raw = Path(path).read_bytes()
    bio = BytesIO(b'JUNKDATA' + raw)
    img = Minc1Image.from_file_map({'image': FileHolder(fileobj=bio, pos=8)})
    assert_allclose(img.get_fdata(), arr.astype(np.float64))


def test_minc1_from_bytes_and_from_stream(tmp_path):
    """FIO-09: Minc1Image supports from_bytes and from_stream."""
    arr = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
    path = _make_minc1(tmp_path / 'ser.mnc', arr, image_min=0.0, image_max=255.0)
    raw = Path(path).read_bytes()
    img_b = Minc1Image.from_bytes(raw)
    assert_allclose(img_b.get_fdata(), arr.astype(np.float64))
    bio = BytesIO(raw)
    img_s = Minc1Image.from_stream(bio)
    assert_allclose(img_s.get_fdata(), arr.astype(np.float64))
    del img_s
    gc.collect()
    assert not bio.closed


def test_minc1_to_filename_no_mutation_and_kwarg_validation(tmp_path):
    """FIO-15: to_filename leaves file_map unchanged; invalid mmap/keep_file_open rejected."""
    fname = pjoin(data_path, 'tiny.mnc')
    img = Minc1Image.from_filename(fname)
    orig_fname = img.get_filename()
    with pytest.raises(NotImplementedError):
        img.to_filename(tmp_path / 'should_not_mutate.mnc')
    assert img.get_filename() == orig_fname
    assert img.file_map['image'].filename == orig_fname

    fmap = Minc1Image.filespec_to_file_map(fname)
    for bad_mmap in ('r+', 'invalid', 'rw'):
        with pytest.raises(ValueError):
            Minc1Image.from_file_map(fmap, mmap=bad_mmap)
    with pytest.raises(ValueError):
        Minc1Image.from_file_map(fmap, keep_file_open='invalid')


def test_minc1_helper_edge_cases():
    """Cover edge cases in attribute decoding, numeric parsing, valid_range, and stream proxy."""
    assert minc1._decode_attr(np.array([b'abc\x00def'])) == 'abc'
    assert minc1._decode_attr(np.array([b'ab', b'cd'])) == 'abcd'
    assert minc1._decode_attr(np.array([1, 2])) == '[1 2]'
    assert minc1._decode_attr(np.str_('hello\x00world')) == 'hello'
    assert minc1._decode_attr(42) == '42'

    with pytest.raises(MincError, match='Expected scalar numeric attribute'):
        _mincbase._as_scalar_float([1.0, 2.0])

    class _BadTypeVar:
        def typecode(self):
            return 'q'

    with pytest.raises(MincError, match='Unsupported MINC data typecode'):
        minc1._get_nc_var_dtype(_BadTypeVar())

    finfo32 = np.finfo(np.float32)
    assert_array_equal(
        minc1._extract_valid_range(None, None, None, np.float32),
        np.array([-float(finfo32.max), float(finfo32.max)], dtype=np.float64),
    )
    assert_array_equal(
        minc1._extract_valid_range(None, None, None, np.complex64),
        np.array([0.0, 1.0], dtype=np.float64),
    )
    # Non-scalar valid_min / valid_max are ignored and fall back to dtype bounds
    assert_array_equal(
        minc1._extract_valid_range(None, [1, 2], [3, 4], np.uint8),
        np.array([0.0, 255.0], dtype=np.float64),
    )

    bio = BytesIO(b'abcdef')
    wrapper = minc1._NoCloseWrapper(bio)
    assert wrapper.readable() is True
    assert wrapper.seekable() is True
    wrapper.flush()
    assert wrapper.closed is False
    wrapper.close()
    assert bio.closed is False


def test_minc1_file_lifecycle_and_validation_errors(tmp_path):
    """Cover Minc1File context manager, closed state, geometry/scaling validation, and helpers."""
    # Missing 'image' variable raises MincError and closes owned netcdf_file
    no_img = tmp_path / 'no_image.mnc'
    with netcdf_file(str(no_img), 'w') as nc:
        nc.createDimension('xspace', 2)
    with netcdf_file(str(no_img), 'r', mmap=False) as nc:
        with pytest.raises(MincError, match='does not contain an "image" variable'):
            Minc1File(nc)

    # Context manager, _get_scalar, non-owning close(), post-close read error, __del__ error guard
    arr = np.arange(8, dtype=np.uint8).reshape(2, 2, 2)
    p = _make_minc1(tmp_path / 'lifecycle.mnc', arr, image_min=1.5, image_max=3.5)
    with netcdf_file(str(p), 'r', mmap=False) as nc:
        with Minc1File(nc, _owns_file=False) as mf:
            assert mf._get_scalar(nc.variables['image-min']) == 1.5
            # _slice_scale_array scalar / 1-element / error branches
            assert mf._slice_scale_array(np.array(2.5), (), (), arr.shape) == 2.5
            assert mf._slice_scale_array(np.array([3.5]), (), (), arr.shape) == 3.5
            with pytest.raises(MincError, match='more dimensions than image'):
                mf._slice_scale_array(np.zeros((2, 2, 2, 2)), (), (), arr.shape)
            with pytest.raises(MincError, match='do not match array ndim'):
                mf._slice_scale_array(np.zeros((2, 2)), ('zspace',), (), arr.shape)
            with pytest.raises(MincError, match='Duplicate dimensions'):
                mf._slice_scale_array(np.zeros((2, 2)), ('zspace', 'zspace'), (), arr.shape)
            with pytest.raises(MincError, match='not in image dimensions'):
                mf._slice_scale_array(np.zeros((2,)), ('bogus',), (), arr.shape)
            with pytest.raises(MincError, match='has length'):
                mf._slice_scale_array(np.zeros((5,)), ('zspace',), (), arr.shape)
            # Structured non-complex 0D scalar normalization returns a copy
            rec_dt = np.dtype([('a', '<i2'), ('b', '<i2')])
            rec_val = np.array((7, 9), dtype=rec_dt)
            norm_rec = mf._normalize(rec_val)
            assert norm_rec == rec_val
        # Closed on context exit; further reads raise MincError and close() is idempotent
        with pytest.raises(MincError, match='closed'):
            mf.get_scaled_data()
        mf.close()

    # __del__ swallows close() exceptions from an owned handle
    class _BrokenCloser:
        def close(self):
            raise OSError('simulated close failure')

    nc_owned = netcdf_file(str(p), 'r', mmap=False)
    mf_del = Minc1File(nc_owned, _owns_file=True)
    mf_del._mincfile = _BrokenCloser()
    mf_del.__del__()
    nc_owned.close()

    # get_zooms() invalid spatial step (0.0) and non-spatial step (NaN)
    p_zero_step = _make_minc1(
        tmp_path / 'zero_step.mnc', arr, dim_attrs={'xspace': {'step': np.float64(0.0)}}
    )
    with netcdf_file(str(p_zero_step), 'r', mmap=False) as nc:
        with Minc1File(nc) as mf:
            with pytest.raises(MincError, match='Invalid step'):
                mf.get_zooms()

    arr4 = np.zeros((2, 2, 2, 2), dtype=np.uint8)
    p_nan_time = _make_minc1(
        tmp_path / 'nan_time.mnc',
        arr4,
        dims=('time', 'zspace', 'yspace', 'xspace'),
        dim_attrs={'time': {'step': np.float64(np.nan)}},
    )
    with netcdf_file(str(p_nan_time), 'r', mmap=False) as nc:
        with Minc1File(nc) as mf:
            with pytest.raises(MincError, match='Invalid non-finite step'):
                mf.get_zooms()

    # get_affine() missing direction_cosines on custom spatial dim and non-finite start
    p_custom_sp = _make_minc1(
        tmp_path / 'custom_sp.mnc',
        arr,
        dims=('zspace', 'yspace', 'myaxis'),
        dim_attrs={'myaxis': {'class': b'spatial'}},
    )
    with pytest.raises(MincError, match='missing direction_cosines'):
        Minc1Image.from_filename(p_custom_sp)

    p_nan_start = _make_minc1(
        tmp_path / 'nan_start.mnc', arr, dim_attrs={'xspace': {'start': np.float64(np.nan)}}
    )
    with pytest.raises(MincError, match='Invalid start'):
        Minc1Image.from_filename(p_nan_start)


def test_minc1_header_and_image_edge_cases(tmp_path, monkeypatch):
    """Cover MincHeader validation/fallback and Minc1Image from_file_map/to_filename edges."""
    hdr = MincHeader(
        np.uint8,
        (2, 3, 4, 5),
        (0.0, 1.0, 2.0, 3.0),
        dim_names=('time', 'zspace', 'yspace', 'xspace'),
    )
    assert hdr.get_base_affine().shape == (4, 4)
    with pytest.raises(HeaderDataError, match='Expecting 4 zoom values'):
        hdr.set_zooms((1.0, 2.0, 3.0))
    with pytest.raises(HeaderDataError, match='zooms must be positive'):
        hdr.set_zooms((0.0, 0.0, 2.0, 3.0))
    with pytest.raises(HeaderDataError, match='zooms must be positive'):
        hdr.set_zooms((-1.0, 1.0, 2.0, 3.0))
    # Changing ndim resets dim_names and spatial_axes
    hdr.set_data_shape((2, 3, 4))
    assert hdr._dim_names is None
    assert hdr._spatial_axes == (0, 1, 2)

    # Empty FileHolder raises FileHolderError
    with pytest.raises(FileHolderError):
        Minc1Image.from_file_map({'image': FileHolder()})

    # Filename-backed FileHolder with non-zero pos reads accurately
    arr = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
    p = _make_minc1(tmp_path / 'pos_file.mnc', arr, image_min=0.0, image_max=255.0)
    prefixed = tmp_path / 'prefixed_file.mnc'
    prefixed.write_bytes(b'JUNKDATA' + Path(p).read_bytes())
    img_pos = Minc1Image.from_file_map({'image': FileHolder(filename=str(prefixed), pos=8)})
    assert_allclose(img_pos.get_fdata(), arr.astype(np.float64))
    img_pos.dataobj.minc_file.close()

    # Non-4x4 affine from Minc1File raises MincError and closes minc_file cleanly
    monkeypatch.setattr(Minc1File, 'get_affine', lambda self: np.eye(3))
    with pytest.raises(MincError, match='3 spatial dimensions'):
        Minc1Image.from_filename(p, mmap=False)

    # Subclass with rw=True delegates to_filename() to to_file_map()
    called = []

    class _WritableMinc1(Minc1Image):
        rw = True

        def to_file_map(self, file_map=None, **kwargs):
            fmap = self.file_map if file_map is None else file_map
            called.append((fmap['image'].filename, kwargs))

    wimg = _WritableMinc1(arr, np.eye(4))
    out_path = tmp_path / 'out.mnc'
    wimg.to_filename(out_path, dtype=np.float32)
    assert called == [(_stringify_path(out_path), {'dtype': np.float32})]


# ---------------------------------------------------------------------------
# PR 2 tests: Rich MincHeader metadata, proxy parity, out_of_range, typing
# ---------------------------------------------------------------------------


def _expected_dtype_aliases(base_types):
    """Return full alias set matching ``supported_np_types`` on this platform."""
    base_dtypes = {np.dtype(t) for t in base_types}
    return {t for t in sctypes_aliases if np.dtype(t) in base_dtypes}


def test_minc1_header_rich_metadata(tmp_path):
    """META-06, GEO-06, GEO-10, GEO-11: full MINC1 header metadata extraction."""
    arr = np.arange(3 * 2 * 4 * 5, dtype=np.uint8).reshape(3, 2, 4, 5)
    offsets = np.array([0.0, 1.5, 4.0], dtype=np.float64)
    widths = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    path = _make_minc1(
        tmp_path / 'rich_meta_minc1.mnc',
        arr,
        dims=('time', 'zspace', 'yspace', 'xspace'),
        dim_attrs={
            'time': {
                'spacing': b'irregular',
                'step': np.float64(1.5),
                'start': np.float64(0.0),
                'units': b's',
                'alignment': b'start_',
                'comments': b'dynamic frames',
            },
            'zspace': {
                'step': np.float64(3.0),
                'start': np.float64(-6.0),
                'units': b'mm',
                'spacetype': b'talairach_',
                'alignment': b'centre',
                'direction_cosines': np.array([0.0, 0.0, 1.0], dtype='>f8'),
            },
            'yspace': {
                'step': np.float64(2.0),
                'start': np.float64(-4.0),
                'units': b'mm',
                'spacetype': b'talairach_',
                'alignment': b'centre',
                'direction_cosines': np.array([0.0, 1.0, 0.0], dtype='>f8'),
            },
            'xspace': {
                'step': np.float64(1.0),
                'start': np.float64(-2.0),
                'units': b'mm',
                'spacetype': b'talairach_',
                'alignment': b'centre',
                'direction_cosines': np.array([1.0, 0.0, 0.0], dtype='>f8'),
            },
        },
        dim_offsets={'time': offsets},
        dim_widths={'time': widths},
        global_attrs={
            'history': b'2026-01-01: created by test\n2026-01-02: filtered\n',
            'ident': b'test-ident-001',
            'minc_version': b'1.5.1',
            'title': b'Synthetic MINC1',
            'custom_global': np.int32(42),
        },
        info_vars={
            'rootvariable': {'vartype': b'group________', 'children': b'image'},
            'patient': {'full_name': b'Jane Doe', 'sex': b'female', 'age': np.float64(32.5)},
            'study': {'modality': b'MRI__', 'institution': b'MNI'},
            'acquisition': {'repetition_time': np.float64(2.0), 'echo_time': np.float64(0.03)},
            'processing': {'tool': b'nibabel-test', 'iterations': np.int32(5)},
            'aux_dim': {'vartype': b'dimension____', 'units': b'mm'},
            'aux_width': {'vartype': b'dim-width____', 'units': b'mm'},
        },
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        img = Minc1Image.from_filename(path)
    assert len(rec) == 0

    hdr = img.header
    assert isinstance(hdr, Minc1Header)
    assert hdr.dim_names == ('time', 'zspace', 'yspace', 'xspace')
    assert hdr.history == '2026-01-01: created by test\n2026-01-02: filtered\n'
    assert hdr.ident == 'test-ident-001'
    assert hdr.minc_version == '1.5.1'
    assert hdr.volume_class == 'real___'
    assert hdr.labels is None
    assert hdr.get_dim_units() == ('s', 'mm', 'mm', 'mm')
    assert hdr.get_spacetype() == 'talairach_'

    assert hdr.global_attrs['title'] == 'Synthetic MINC1'
    assert hdr.global_attrs['custom_global'] == 42

    # Dimensions dict normalized cleanly
    t_dim = hdr.dimensions['time']
    assert t_dim['length'] == 3
    assert t_dim['spacing'] == 'irregular'
    assert t_dim['units'] == 's'
    assert t_dim['alignment'] == 'start_'
    assert t_dim['comments'] == 'dynamic frames'
    assert_array_equal(t_dim['offsets'], offsets)
    assert t_dim['offsets'].dtype == np.dtype(np.float64)
    assert_array_equal(t_dim['widths'], widths)
    assert t_dim['widths'].dtype == np.dtype(np.float64)

    z_dim = hdr.dimensions['zspace']
    assert z_dim['length'] == 2
    assert z_dim['step'] == 3.0
    assert z_dim['start'] == -6.0
    assert z_dim['spacetype'] == 'talairach_'
    assert z_dim['alignment'] == 'centre'
    assert_array_equal(z_dim['direction_cosines'], np.array([0.0, 0.0, 1.0]))
    assert z_dim['direction_cosines'].dtype.isnative

    # Info groups include patient/study/acquisition/processing and exclude reserved/dim vars
    assert set(hdr.info.keys()) == {'patient', 'study', 'acquisition', 'processing'}
    assert hdr.info['patient'] == {'full_name': 'Jane Doe', 'sex': 'female', 'age': 32.5}
    assert hdr.info['study'] == {'modality': 'MRI__', 'institution': 'MNI'}
    assert hdr.info['acquisition'] == {'repetition_time': 2.0, 'echo_time': 0.03}
    assert hdr.info['processing'] == {'tool': 'nibabel-test', 'iterations': 5}

    # Bundled real MINC1 fixtures expose expected metadata
    tiny = Minc1Image.from_filename(pjoin(data_path, 'tiny.mnc'))
    assert tiny.header.dim_names == ('zspace', 'yspace', 'xspace')
    assert tiny.header.get_dim_units() == ('mm', 'mm', 'mm')
    assert tiny.header.get_spacetype() == 'native____'
    assert 'study' in tiny.header.info
    assert tiny.header.history
    assert tiny.header.ident

    m4d = Minc1Image.from_filename(pjoin(data_path, 'minc1_4d.mnc'))
    assert m4d.header.dim_names == ('time', 'zspace', 'yspace', 'xspace')
    assert m4d.header.get_dim_units() == (None, 'mm', 'mm', 'mm')
    assert m4d.header.minc_version == '2.1.20'
    assert 'study' in m4d.header.info


def test_minc1_header_spacetype_fallback_and_alignment_warning(tmp_path):
    """GEO-11: spacetype fallback rules & warning on non-centre spatial alignment."""
    arr = np.zeros((2, 2, 2), dtype=np.uint8)

    # Conflicting spatial spacetypes fall back to 'native____'
    p_conflict = _make_minc1(
        tmp_path / 'conflict_space.mnc',
        arr,
        dim_attrs={
            'zspace': {'spacetype': b'talairach_'},
            'yspace': {'spacetype': b'native____'},
            'xspace': {'spacetype': b'talairach_'},
        },
    )
    img_c = Minc1Image.from_filename(p_conflict)
    assert img_c.header.get_spacetype() == 'native____'
    assert img_c.header.get_dim_units() == (None, None, None)

    # Non-centre spatial alignment emits UserWarning
    for align in (b'start_', b'end___'):
        p_align = _make_minc1(
            tmp_path / f'align_{align.decode()}.mnc',
            arr,
            dim_attrs={'xspace': {'alignment': align}},
        )
        with pytest.warns(UserWarning, match='non-centre alignment'):
            img_a = Minc1Image.from_filename(p_align)
        assert img_a.header.dimensions['xspace']['alignment'] == align.decode()


def test_minc1_header_from_fileobj(tmp_path):
    """META-05: Minc1Header.from_fileobj reads full header without closing caller stream."""
    arr = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
    path = _make_minc1(
        tmp_path / 'hdr_from_fobj.mnc',
        arr,
        dim_attrs={'zspace': {'units': b'mm', 'spacetype': b'talairach_'}},
        global_attrs={'history': b'created', 'ident': b'id-1'},
        info_vars={'patient': {'full_name': b'Alice'}},
    )
    img = Minc1Image.from_filename(path)
    raw = Path(path).read_bytes()

    bio = BytesIO(raw)
    hdr_bio = Minc1Header.from_fileobj(bio)
    gc.collect()
    assert not bio.closed
    assert hdr_bio == img.header

    with open(path, 'rb') as fobj:
        hdr_file = Minc1Header.from_fileobj(fobj)
        assert not fobj.closed
    assert hdr_file == img.header

    # Non-zero stream offset
    bio_pos = BytesIO(b'PREFIX00' + raw)
    bio_pos.seek(8)
    hdr_pos = Minc1Header.from_fileobj(bio_pos)
    assert not bio_pos.closed
    assert hdr_pos == img.header


def test_minc1_header_str_repr_eq_copy(tmp_path):
    """META-05: __str__, __repr__, strict __eq__, and deep copy() isolation."""
    long_hist = ('step ' * 30).encode('ascii')
    arr4 = np.arange(2 * 2 * 3 * 2, dtype=np.uint8).reshape(2, 2, 3, 2)
    path = _make_minc1(
        tmp_path / 'str_eq_copy_4d.mnc',
        arr4,
        dims=('time', 'zspace', 'yspace', 'xspace'),
        dim_attrs={
            'time': {'spacing': b'irregular', 'units': b's'},
            'zspace': {
                'units': b'mm',
                'spacetype': b'talairach_',
                'direction_cosines': np.array([0.0, 0.0, 1.0], dtype='>f8'),
            },
            'yspace': {'units': b'mm', 'spacetype': b'talairach_'},
            'xspace': {'units': b'mm', 'spacetype': b'talairach_'},
        },
        dim_offsets={'time': np.array([0.0, 2.0])},
        global_attrs={'history': long_hist, 'minc_version': b'1.5.1'},
        info_vars={'patient': {'full_name': b'Bob', 'weights': np.array([1.0, 2.0])}},
    )
    img = Minc1Image.from_filename(path)
    hdr = img.header

    s = str(hdr)
    assert 'MINC1 (1.5.1)' in s
    assert 'data_shape' in s
    assert "('time', 'zspace', 'yspace', 'xspace')" in s
    assert 'talairach_' in s
    assert "['patient']" in s
    assert '...' in s  # truncated long history

    r = repr(hdr)
    assert r.startswith('Minc1Header(')
    assert 'data_dtype=' in r
    assert 'dim_names=' in r

    # Class & value equality
    assert Minc1Header() == Minc1Header()
    assert Minc1Header() != MincHeader()
    assert Minc1Header() != SpatialHeader()
    assert Minc1Header() != object()

    cpy = hdr.copy()
    assert cpy == hdr
    assert cpy is not hdr

    # Deep copy isolation & __eq__ sensitivity to each field
    cpy_dim = hdr.copy()
    cpy_dim.dimensions['zspace']['direction_cosines'][0] = 99.0
    assert hdr.dimensions['zspace']['direction_cosines'][0] == 0.0
    assert cpy_dim != hdr

    cpy_off = hdr.copy()
    cpy_off.dimensions['time']['offsets'][0] = -5.0
    assert hdr.dimensions['time']['offsets'][0] == 0.0
    assert cpy_off != hdr

    cpy_glob = hdr.copy()
    cpy_glob.global_attrs['history'] = 'changed'
    assert hdr.global_attrs['history'] != 'changed'
    assert cpy_glob != hdr

    cpy_info = hdr.copy()
    cpy_info.info['patient']['full_name'] = 'Mallory'
    assert hdr.info['patient']['full_name'] == 'Bob'
    assert cpy_info != hdr

    cpy_info_arr = hdr.copy()
    cpy_info_arr.info['patient']['weights'][0] = 999.0
    assert hdr.info['patient']['weights'][0] == 1.0
    assert cpy_info_arr != hdr

    cpy_aff = hdr.copy()
    cpy_aff._affine[0, 3] += 10.0
    assert cpy_aff != hdr

    # NaN values in metadata compare equal
    h_nan1 = Minc1Header(
        global_attrs={'nan_scalar': float('nan'), 'nan_arr': np.array([1.0, np.nan])}
    )
    h_nan2 = h_nan1.copy()
    assert h_nan1 == h_nan2

    # copy() preserves explicit spatial_axes when dim_names is None (incl. zero non-spatial zoom)
    for zooms in ((0.0, 2.0, 2.0, 2.0), (1.0, 2.0, 2.0, 2.0)):
        h_sa = Minc1Header(
            np.float32,
            shape=(3, 4, 5, 6),
            zooms=zooms,
            spatial_axes=(1, 2, 3),
        )
        h_sa_copy = h_sa.copy()
        assert h_sa_copy == h_sa
        assert h_sa_copy._spatial_axes == (1, 2, 3)
        assert h_sa_copy.get_zooms() == zooms


def test_minc1_header_set_data_dtype_and_supported_types():
    """META-04: Minc1Header validates data dtypes & reports exact supported_np_types."""
    expected_base = (
        np.uint8,
        np.int8,
        np.uint16,
        np.int16,
        np.uint32,
        np.int32,
        np.float32,
        np.float64,
    )
    hdr = Minc1Header()
    assert supported_np_types(hdr) == _expected_dtype_aliases(expected_base)

    for dt in expected_base + ('>i2', '<u2', '>f4', '<f8'):
        hdr.set_data_dtype(dt)
        assert hdr.get_data_dtype() == np.dtype(dt)

    for bad_dt in (
        np.bool_,
        np.str_,
        np.object_,
        np.float16,
        np.int64,
        np.uint64,
        np.void,
        np.complex64,
        np.complex128,
        np.dtype([('a', 'f4'), ('b', 'f4')]),
        'not_a_dtype',
    ):
        with pytest.raises(HeaderDataError):
            hdr.set_data_dtype(bad_dt)


def test_minc1_proxy_parity_dtype_unscaled_copy_reshape(tmp_path):
    """DS-18: MincImageArrayProxy.dtype, get_unscaled(), copy(), reshape(), reshape_dataobj."""
    raw = np.arange(2 * 3 * 4, dtype=np.int16).reshape(2, 3, 4) * 100
    path = _make_minc1(
        tmp_path / 'proxy_parity.mnc',
        raw,
        valid_range=np.array([0.0, 2300.0], dtype='>f8'),
        image_min=10.0,
        image_max=240.0,
    )
    img = Minc1Image.from_filename(path)
    prox = img.dataobj
    assert isinstance(prox, MincImageArrayProxy)

    # Read-only storage dtype
    assert prox.dtype == np.dtype('>i2')
    with pytest.raises(AttributeError):
        prox.dtype = np.dtype('f4')

    # get_unscaled() returns exact raw values as isolated copy
    unscaled = prox.get_unscaled()
    assert unscaled.dtype == prox.dtype
    assert_array_equal(unscaled, raw)
    unscaled[:] = -999
    assert_array_equal(prox.get_unscaled(), raw)

    # copy() returns independent proxy with same parameters & values
    prox_copy = prox.copy()
    assert prox_copy is not prox
    assert prox_copy.shape == prox.shape
    assert prox_copy.dtype == prox.dtype
    assert prox_copy.out_of_range == prox.out_of_range
    assert_array_equal(np.asarray(prox_copy), np.asarray(prox))

    # reshape() and reshape_dataobj()
    full_scaled = np.asarray(prox)
    r1 = prox.reshape((6, 4))
    assert r1.is_proxy
    assert r1.shape == (6, 4)
    assert r1.ndim == 2
    assert r1.dtype == prox.dtype
    assert_array_equal(np.asarray(r1), full_scaled.reshape(6, 4))
    assert_array_equal(r1.get_unscaled(), raw.reshape(6, 4))
    assert_array_equal(r1[2, 1:3], full_scaled.reshape(6, 4)[2, 1:3])
    assert_array_equal(r1[3, 2], full_scaled.reshape(6, 4)[3, 2])
    assert_array_equal(np.asarray(r1.copy()), full_scaled.reshape(6, 4))

    r_infer = reshape_dataobj(prox, (2, -1))
    assert isinstance(r_infer, MincImageArrayProxy)
    assert r_infer.shape == (2, 12)
    assert_array_equal(np.asarray(r_infer), full_scaled.reshape(2, 12))

    # Reshaped proxy rejects fancy/bool indexing
    with pytest.raises(ValueError, match='fancy'):
        _ = r1[True]
    with pytest.raises(ValueError, match='fancy'):
        _ = r1[[0, 2]]

    # Invalid reshapes
    for bad_shape in ((5, 5), (-1, -1), (2, -2), (7, -1)):
        with pytest.raises(ValueError):
            prox.reshape(bad_shape)


def test_minc1_out_of_range_modes(tmp_path):
    """DS-09: out_of_range='clip' | 'extrapolate' | 'nan' & invalid mode validation."""
    raw = np.array([[[0, 10, 50, 100, 200]]], dtype=np.uint8)
    path = _make_minc1(
        tmp_path / 'oor_minc1.mnc',
        raw,
        valid_range=np.array([10.0, 100.0], dtype='>f8'),
        image_min=0.0,
        image_max=90.0,
    )

    exp_clip = np.array([[[0.0, 0.0, 40.0, 90.0, 90.0]]])
    exp_extrap = np.array([[[-10.0, 0.0, 40.0, 90.0, 190.0]]])
    exp_nan = np.array([[[np.nan, 0.0, 40.0, 90.0, np.nan]]])

    # Default ('clip')
    img_clip = load(path)
    assert img_clip.dataobj.out_of_range == 'clip'
    with pytest.raises(AttributeError):
        img_clip.dataobj.out_of_range = 'nan'
    assert_allclose(img_clip.get_fdata(), exp_clip)
    assert_allclose(img_clip.dataobj[0, 0, :], exp_clip[0, 0, :])
    assert_allclose(img_clip.dataobj[0, 0, 0], 0.0)
    assert_allclose(img_clip.dataobj[0, 0, 4], 90.0)

    # 'extrapolate' via nib.load and from_filename
    for img_ext in (
        load(path, out_of_range='extrapolate'),
        Minc1Image.from_filename(path, out_of_range='extrapolate'),
    ):
        assert img_ext.dataobj.out_of_range == 'extrapolate'
        assert_allclose(img_ext.get_fdata(), exp_extrap)
        assert_allclose(img_ext.dataobj[0, 0, :], exp_extrap[0, 0, :])
        assert_allclose(img_ext.dataobj[0, 0, 0], -10.0)
        assert_allclose(img_ext.dataobj[0, 0, 4], 190.0)

    # 'nan' via from_file_map
    fmap = Minc1Image.filespec_to_file_map(path)
    img_nan = Minc1Image.from_file_map(fmap, out_of_range='nan')
    assert img_nan.dataobj.out_of_range == 'nan'
    arr_nan = img_nan.get_fdata()
    assert np.isnan(arr_nan[0, 0, 0])
    assert np.isnan(arr_nan[0, 0, 4])
    assert_allclose(arr_nan[0, 0, 1:4], exp_nan[0, 0, 1:4])
    assert np.isnan(img_nan.dataobj[0, 0, 0])
    assert np.isnan(img_nan.dataobj[0, 0, 4])
    assert_allclose(img_nan.dataobj[0, 0, 2], 40.0)

    # Degenerate valid_range [50, 50] with out_of_range='nan'
    p_deg = _make_minc1(
        tmp_path / 'oor_deg.mnc',
        raw,
        valid_range=np.array([50.0, 50.0], dtype='>f8'),
        image_min=7.5,
        image_max=7.5,
    )
    img_deg_nan = Minc1Image.from_filename(p_deg, out_of_range='nan')
    deg_data = img_deg_nan.get_fdata()
    assert deg_data[0, 0, 2] == 7.5
    assert np.isnan(deg_data[0, 0, [0, 1, 3, 4]]).all()

    # Invalid out_of_range raises ValueError across all entry points
    for bad_mode in ('invalid', 'mask', ''):
        with pytest.raises(ValueError, match='out_of_range'):
            Minc1Image.from_filename(path, out_of_range=bad_mode)
        with pytest.raises(ValueError, match='out_of_range'):
            Minc1Image.from_file_map(fmap, out_of_range=bad_mode)
        with pytest.raises(ValueError, match='out_of_range'):
            MincImageArrayProxy(img_clip.dataobj.minc_file, out_of_range=bad_mode)
        with pytest.raises(ValueError, match='out_of_range'):
            img_clip.dataobj.minc_file.get_scaled_data(out_of_range=bad_mode)


def test_minc1_proxy_asarray_float32(tmp_path):
    """DS-17: np.asarray(img.dataobj, dtype=np.float32) matches scaled values accurately."""
    for fname in ('tiny.mnc', 'minc1_1_scale.mnc', 'minc1_4d.mnc'):
        img = Minc1Image.from_filename(pjoin(data_path, fname))
        f64 = np.asarray(img.dataobj, dtype=np.float64)
        f32 = np.asarray(img.dataobj, dtype=np.float32)
        assert f32.dtype == np.float32
        assert_allclose(f32, f64.astype(np.float32), rtol=1e-6, atol=1e-6)
        gf32 = img.get_fdata(dtype=np.float32)
        assert gf32.dtype == np.float32
        assert_allclose(gf32, f64.astype(np.float32), rtol=1e-6, atol=1e-6)

    # Large-offset int32 valid_range falls back from float32 work dtype to avoid
    # catastrophic cancellation (e.g. [2e9, 2.005e9] -> [0, 100])
    arr32 = np.array(
        [[[2_000_000_000, 2_000_000_100], [2_002_500_000, 2_005_000_000]]],
        dtype=np.int32,
    )
    p32 = _make_minc1(
        tmp_path / 'i32_large_offset_vr.mnc',
        arr32,
        valid_range=np.array([2_000_000_000.0, 2_005_000_000.0], dtype='>f8'),
        image_min=0.0,
        image_max=100.0,
    )
    img32 = Minc1Image.from_filename(p32)
    f32 = np.asarray(img32.dataobj, dtype=np.float32)
    assert f32.dtype == np.float32
    assert_allclose(
        f32,
        np.array([[[0.0, 0.002], [50.0, 100.0]]], dtype=np.float32),
        rtol=1e-6,
        atol=1e-7,
    )


def test_minc1_isinstance_no_warning_and_lazy_minc2():
    """META-08: isinstance(minc1_img, Minc1Image) emits zero warnings & keeps minc2/h5py lazy."""
    img = Minc1Image.from_filename(pjoin(data_path, 'tiny.mnc'))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        assert isinstance(img, Minc1Image)
        assert issubclass(Minc1Image, Minc1Image)
    assert len(rec) == 0
    assert Minc1Image.header_class is Minc1Header

    res = subprocess.run(
        [
            sys.executable,
            '-c',
            (
                'import sys, warnings, numpy as np\n'
                'import nibabel\n'
                "sys.modules.pop('nibabel.minc2', None)\n"
                'from nibabel.minc1 import Minc1Image\n'
                'img = Minc1Image(np.zeros((2, 2, 2), dtype=np.uint8), np.eye(4))\n'
                'with warnings.catch_warnings(record=True) as rec:\n'
                "    warnings.simplefilter('always')\n"
                '    assert isinstance(img, Minc1Image)\n'
                '    assert issubclass(Minc1Image, Minc1Image)\n'
                'assert len(rec) == 0, rec\n'
                "assert 'nibabel.minc2' not in sys.modules\n"
                "assert 'h5py' not in sys.modules\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_mincbase_helpers_and_minc1_unscaled_edges(tmp_path, monkeypatch):
    """Cover _mincbase helper edge cases, Minc1File.get_unscaled_data, and metaclass checks."""
    # _normalize_attr_value branches
    assert _mincbase._normalize_attr_value(True) is True
    assert _mincbase._normalize_attr_value(np.bool_(False)) is False
    assert _mincbase._normalize_attr_value(1 + 2j) == (1 + 2j)
    assert _mincbase._normalize_attr_value(np.array(b'solo\x00x')) == 'solo'
    assert _mincbase._normalize_attr_value(np.array([b'a', b'b'], dtype='S1')) == 'ab'
    assert _mincbase._normalize_attr_value(np.array(['foo', 'bar'])) == ['foo', 'bar']
    assert _mincbase._normalize_attr_value(np.array(7, dtype=np.int32)) == 7
    assert _mincbase._normalize_attr_value(None) is None

    # _normalize_dim_attrs scalar int dim attr and _get_dim_attr non-mapping object
    norm = _mincbase._normalize_dim_attrs({'length': np.array([12], dtype=np.int32)}, length=12)
    assert norm['length'] == 12

    class _AttrObj:
        spacing = b'regular__'

    assert _mincbase._get_dim_attr(_AttrObj(), 'spacing') == b'regular__'

    # _positive_h5_slicer error and empty-dimension branches
    with pytest.raises(IndexError, match='out of bounds'):
        _mincbase._positive_h5_slicer((-10, slice(None)), (3, 4))
    with pytest.raises(ValueError, match='slice step cannot be zero'):
        _mincbase._positive_h5_slicer((slice(0, 2, 0), slice(None)), (3, 4))
    _, _, empty_shape = _mincbase._positive_h5_slicer((slice(None), slice(None)), (0, 4))
    assert empty_shape == (0, 4)

    # _meta_values_equal and _deep_copy_meta branches
    assert not _mincbase._meta_values_equal(np.array([1, 2]), [1, 2])
    assert not _mincbase._meta_values_equal(np.array([1, 2]), np.array([1, 2, 3]))
    assert _mincbase._meta_values_equal(np.array([1, 2]), np.array([1, 2]))
    assert not _mincbase._meta_values_equal({'a': 1}, [('a', 1)])
    assert not _mincbase._meta_values_equal({'a': 1}, {'b': 1})
    assert not _mincbase._meta_values_equal([1, 2], (1, 2))
    assert not _mincbase._meta_values_equal([1, 2], [1, 2, 3])
    assert not _mincbase._meta_values_equal(float('nan'), 1.0)
    assert not _mincbase._meta_values_equal(True, 1)
    copied = _mincbase._deep_copy_meta({'list': [1, (2, np.array([3]))]})
    assert _mincbase._meta_values_equal(copied, {'list': [1, (2, np.array([3]))]})

    # Minc1File.get_unscaled_data scalar and fancy-bool checks + reshaped proxy fancy-bool
    arr = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
    p = _make_minc1(tmp_path / 'unscaled.mnc', arr, image_min=0.0, image_max=255.0)
    img = Minc1Image.from_filename(p, mmap=False)
    try:
        assert int(img.dataobj.minc_file.get_unscaled_data((1, 2, 3))) == int(arr[1, 2, 3])
        with pytest.raises(ValueError, match='fancy indexing'):
            img.dataobj.minc_file.get_unscaled_data((True, slice(None), slice(None)))
        reshaped = reshape_dataobj(img.dataobj, (6, 4))
        with pytest.raises(ValueError, match='fancy indexing'):
            _ = reshaped[True, :]
    finally:
        img.dataobj.minc_file.close()

    # _Minc1ImageMeta negative checks and no-minc2-loaded branch
    assert not isinstance(object(), Minc1Image)
    assert not issubclass(int, Minc1Image)
    monkeypatch.delitem(sys.modules, 'nibabel.minc2', raising=False)
    assert minc1._is_minc2_image_subclass(int) is False
