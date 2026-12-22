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
import os
import pickle
import subprocess
import sys
from io import BytesIO
from os.path import join as pjoin
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from .. import as_closest_canonical, load, minc2
from .._compression import HAVE_ZSTD, zstd
from ..fileholders import FileHolder, FileHolderError
from ..filename_parser import _stringify_path
from ..minc1 import MincError
from ..minc2 import Hdf5Bunch, Minc2File, Minc2Header, Minc2Image
from ..optpkg import optional_package
from ..testing import data_path
from . import test_minc1 as tm1

h5py, have_h5py, _ = optional_package('h5py', min_version='3.11')
needs_h5py = pytest.mark.skipif(not have_h5py, reason='h5py >= 3.11 is not installed')

_OMIT = object()

# Example images in format expected for ``test_image_api``, adding ``zooms``
# item.
EXAMPLE_IMAGES = [
    dict(
        fname=pjoin(data_path, 'small.mnc'),
        shape=(18, 28, 29),
        dtype=np.int16,
        affine=np.array(
            [
                [0, 0, 7.0, -98],
                [0, 8.0, 0, -134],
                [9.0, 0, 0, -72],
                [0, 0, 0, 1],
            ]
        ),
        zooms=(9.0, 8.0, 7.0),
        # These values from mincstats
        data_summary=dict(min=0.1185331417, max=92.87690699, mean=31.2127952),
        is_proxy=True,
    ),
    dict(
        fname=pjoin(data_path, 'minc2_1_scale.mnc'),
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
        fname=pjoin(data_path, 'minc2_4d.mnc'),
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
        fname=pjoin(data_path, 'minc2-no-att.mnc'),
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
    dict(
        fname=pjoin(data_path, 'minc2-4d-d.mnc'),
        shape=(5, 16, 16, 16),
        dtype=np.float64,
        affine=np.array(
            [
                [1.0, 0.0, 0.0, -6.96],
                [0.0, 1.0, 0.0, -12.453],
                [0.0, 0.0, 1.0, -9.48],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
        zooms=(1.0, 1.0, 1.0, 1.0),
        # These values from mincstats
        data_summary=dict(min=0.0, max=5.0, mean=2.00078125),
        is_proxy=True,
    ),
]


def _make_minc2(
    path,
    data,
    *,
    dims=('zspace', 'yspace', 'xspace'),
    dimorder=_OMIT,
    dim_attrs=None,
    omit_dim_vars=(),
    omit_dimensions_group=False,
    volume_class=np.bytes_(b'real___'),
    dataset_dtype=None,
    valid_range=_OMIT,
    valid_min=_OMIT,
    valid_max=_OMIT,
    image_min=0.0,
    image_max=1.0,
    imin_dimorder=_OMIT,
    imax_dimorder=_OMIT,
    complete=np.bytes_(b'true_'),
):
    """Programmatically create a synthetic MINC2 HDF5 file."""
    arr = np.asarray(data)
    assert len(dims) == arr.ndim
    dim_attrs = dim_attrs or {}

    with h5py.File(path, 'w') as h5:
        root = h5.create_group('minc-2.0')
        if volume_class is not _OMIT:
            root.attrs['class'] = volume_class
        root.create_group('info')

        if not omit_dimensions_group:
            dims_grp = root.create_group('dimensions')
            for name, length in zip(dims, arr.shape):
                if name in omit_dim_vars:
                    continue
                dset = dims_grp.create_dataset(name, data=np.float64(0.0))
                attrs = dict(
                    length=np.uint32(length),
                    spacing=np.bytes_(b'regular__'),
                    step=np.float64(1.0),
                    start=np.float64(0.0),
                )
                attrs.update(dim_attrs.get(name, {}))
                for k, v in attrs.items():
                    if v is not _OMIT:
                        dset.attrs[k] = v

        img_grp = root.create_group('image').create_group('0')
        if dataset_dtype is not None:
            img_dset = img_grp.create_dataset('image', data=arr, dtype=dataset_dtype)
        else:
            img_dset = img_grp.create_dataset('image', data=arr)
        if dimorder is _OMIT:
            img_dset.attrs['dimorder'] = np.bytes_(','.join(dims).encode('ascii'))
        elif dimorder is not None:
            img_dset.attrs['dimorder'] = dimorder
        if valid_range is not _OMIT:
            img_dset.attrs['valid_range'] = valid_range
        if valid_min is not _OMIT:
            img_dset.attrs['valid_min'] = valid_min
        if valid_max is not _OMIT:
            img_dset.attrs['valid_max'] = valid_max
        if complete is not _OMIT:
            img_dset.attrs['complete'] = complete

        for var_name, val, dord in (
            ('image-min', image_min, imin_dimorder),
            ('image-max', image_max, imax_dimorder),
        ):
            if val is None:
                continue
            ds = img_grp.create_dataset(var_name, data=val)
            if dord not in (_OMIT, None):
                ds.attrs['dimorder'] = dord

    return path


@needs_h5py
class TestMinc2File(tm1._TestMincFile):
    module = minc2
    file_class = Minc2File
    image_class = Minc2Image
    test_files = EXAMPLE_IMAGES

    @staticmethod
    def opener(fname, mode='r'):
        return h5py.File(fname, mode)


@needs_h5py
class TestMinc2Image(tm1.TestMinc1Image):
    image_class = Minc2Image
    eg_images = (pjoin(data_path, 'small.mnc'),)
    module = minc2


@needs_h5py
def test_bad_diminfo():
    fname = pjoin(data_path, 'minc2_baddim.mnc')
    # File has a bad spacing field 'xspace' when it should be
    # `irregular`, `regular__` or absent (default to regular__).
    # We interpret an invalid spacing as absent, but warn.
    with pytest.warns(UserWarning, match='Invalid spacing declaration'):
        img = Minc2Image.from_filename(fname)
    assert img.shape == (10, 10, 10)
    assert img.get_data_dtype().type == np.int16
    assert img.header.get_zooms() == (0.035, 0.035, 0.035)
    expected_affine = np.array(
        [
            [0.0, 0.0, 0.035, -2.625],
            [0.0, 0.035, 0.0, -2.415],
            [0.035, 0.0, 0.0, -4.06],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    assert_allclose(img.affine, expected_affine)
    data = img.get_fdata()
    assert data.shape == (10, 10, 10)
    assert_allclose(
        [data.min(), data.max(), data.mean()],
        [495.42250784398846, 629.4494739590186, 571.7098180546883],
        rtol=1e-5,
    )


# ---------------------------------------------------------------------------
# Non-h5py / lazy-import / magic tests (run even when h5py is absent)
# ---------------------------------------------------------------------------


def test_minc2_header_magic():
    """FIO-08: Minc2Header requires full 8-byte HDF5 signature."""
    assert Minc2Header.may_contain_header(b'\x89HDF\r\n\x1a\n')
    assert not Minc2Header.may_contain_header(b'\x89HDFxxxx')
    assert not Minc2Header.may_contain_header(b'\x89HDF')
    assert not Minc2Header.may_contain_header(b'CDF\x01\x00\x00\x00\x00')


def test_lazy_h5py_import():
    """META-09: importing nibabel must not eagerly import h5py."""
    res = subprocess.run(
        [sys.executable, '-c', "import sys, nibabel; assert 'h5py' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


@pytest.mark.thread_unsafe
def test_missing_h5py_error(monkeypatch):
    """META-09: missing h5py raises helpful error mentioning nibabel[minc2]."""
    monkeypatch.setitem(sys.modules, 'h5py', None)
    fname = pjoin(data_path, 'small.mnc')
    with pytest.raises(ImportError, match=r'nibabel\[minc2\]'):
        Minc2Image.from_filename(fname)


# ---------------------------------------------------------------------------
# Synthetic PR 1 regression tests: Data scaling & MI_CLASS_* (DS-03..DS-19)
# ---------------------------------------------------------------------------


@needs_h5py
def test_minc2_mi_class_int(tmp_path):
    """DS-03: MI_CLASS_INT (class=b'integer') without image-min/max returns unscaled ints."""
    arr = np.array([[[-10, 0], [5, 42]], [[100, -50], [7, 1234]]], dtype=np.int16)
    path = _make_minc2(
        tmp_path / 'class_int.mnc',
        arr,
        volume_class=np.bytes_(b'integer'),
        image_min=None,
        image_max=None,
    )
    img = Minc2Image.from_filename(path)
    assert_array_equal(np.asarray(img.dataobj), arr)
    assert_array_equal(img.dataobj[1, :, 0], arr[1, :, 0])
    assert_array_equal(img.get_fdata(), arr.astype(np.float64))


@needs_h5py
def test_minc2_mi_class_label(tmp_path):
    """DS-03: MI_CLASS_LABEL (H5T_ENUM) without image-min/max returns exact label ints."""
    arr = np.array([[[0, 1], [2, 1]], [[2, 0], [1, 2]]], dtype=np.uint8)
    enum_dt = h5py.enum_dtype({'bg': 0, 'gm': 1, 'wm': 2}, basetype=np.uint8)
    path = _make_minc2(
        tmp_path / 'class_label.mnc',
        arr,
        volume_class=np.bytes_(b'label__'),
        dataset_dtype=enum_dt,
        image_min=None,
        image_max=None,
    )
    img = Minc2Image.from_filename(path)
    assert_array_equal(np.asarray(img.dataobj), arr)
    assert_array_equal(img.dataobj[0, 1, :], arr[0, 1, :])
    assert_array_equal(img.get_fdata(), arr.astype(np.float64))


@needs_h5py
@pytest.mark.parametrize(
    ('comp_dt', 'expected_dt'),
    [
        (np.dtype([('real', '<f4'), ('imag', '<f4')]), np.complex64),
        (np.dtype([('real', '<f8'), ('imag', '<f8')]), np.complex128),
    ],
)
def test_minc2_mi_class_complex(tmp_path, comp_dt, expected_dt):
    """DS-03: MI_CLASS_COMPLEX compound ('real', 'imag') maps to native complex64/128."""
    raw = np.empty((2, 2, 2), dtype=comp_dt)
    raw['real'] = np.arange(8).reshape(2, 2, 2)
    raw['imag'] = -np.arange(8).reshape(2, 2, 2) * 0.5
    expected = (raw['real'] + 1j * raw['imag']).astype(expected_dt)

    path = _make_minc2(
        tmp_path / f'class_complex_{np.dtype(expected_dt).name}.mnc',
        raw,
        volume_class=np.bytes_(b'complex'),
        image_min=None,
        image_max=None,
    )
    img = Minc2Image.from_filename(path)
    out = np.asarray(img.dataobj)
    assert out.dtype == np.dtype(expected_dt)
    assert_array_equal(out, expected)
    assert_array_equal(img.dataobj[1, 0, 1], expected[1, 0, 1])
    fdata = img.get_fdata()
    assert fdata.dtype == np.complex128
    assert_array_equal(fdata, expected.astype(np.complex128))


@needs_h5py
def test_minc2_mi_class_uniform_record(tmp_path):
    """DS-03: MI_CLASS_UNIFORM_RECORD (class=b'array__') returns unscaled structured array."""
    rec_dt = np.dtype([('a', '<f4'), ('b', '<f4')])
    raw = np.empty((2, 2, 2), dtype=rec_dt)
    raw['a'] = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    raw['b'] = np.arange(8, dtype=np.float32).reshape(2, 2, 2) * 2.0

    path = _make_minc2(
        tmp_path / 'class_record.mnc',
        raw,
        volume_class=np.bytes_(b'array__'),
        image_min=None,
        image_max=None,
    )
    img = Minc2Image.from_filename(path)
    out = np.asarray(img.dataobj)
    assert out.dtype == rec_dt
    assert_array_equal(out['a'], raw['a'])
    assert_array_equal(out['b'], raw['b'])
    assert_array_equal(img.dataobj[1, 0], raw[1, 0])


@needs_h5py
def test_minc2_inverted_valid_range(tmp_path):
    """DS-06: inverted valid_range [255, 0] is swapped to [0, 255]."""
    arr = np.array([[[0, 85], [170, 255]]], dtype=np.uint8)
    path = _make_minc2(
        tmp_path / 'inv_vr.mnc',
        arr,
        valid_range=np.array([255.0, 0.0], dtype=np.float64),
        image_min=0.0,
        image_max=3.0,
    )
    assert_allclose(Minc2Image.from_filename(path).get_fdata(), [[[0.0, 1.0], [2.0, 3.0]]])


@needs_h5py
def test_minc2_valid_min_max_and_malformed_range(tmp_path):
    """DS-07: independent valid_min / valid_max and malformed valid_range fallback in MINC2."""
    arr = np.array([[[0, 50], [100, 200]]], dtype=np.uint8)

    p_vmax = _make_minc2(
        tmp_path / 'vmax.mnc', arr, valid_max=np.float64(100.0), image_min=0.0, image_max=10.0
    )
    assert_allclose(Minc2Image.from_filename(p_vmax).get_fdata(), [[[0.0, 5.0], [10.0, 10.0]]])

    p_vmin = _make_minc2(
        tmp_path / 'vmin.mnc', arr, valid_min=np.float64(50.0), image_min=0.0, image_max=205.0
    )
    assert_allclose(Minc2Image.from_filename(p_vmin).get_fdata(), [[[0.0, 0.0], [50.0, 150.0]]])

    p_both = _make_minc2(
        tmp_path / 'both.mnc',
        arr,
        valid_min=np.float64(50.0),
        valid_max=np.float64(150.0),
        image_min=0.0,
        image_max=10.0,
    )
    assert_allclose(Minc2Image.from_filename(p_both).get_fdata(), [[[0.0, 0.0], [5.0, 10.0]]])

    for name, bad_vr in (('scalar', np.float64(42.0)), ('len3', np.array([0.0, 10.0, 20.0]))):
        p_bad = _make_minc2(
            tmp_path / f'bad_vr_{name}.mnc',
            arr,
            valid_range=bad_vr,
            valid_max=np.float64(200.0),
            image_min=0.0,
            image_max=20.0,
        )
        assert_allclose(Minc2Image.from_filename(p_bad).get_fdata(), [[[0.0, 5.0], [10.0, 20.0]]])


@needs_h5py
def test_minc2_out_of_dtype_valid_range_warns(tmp_path):
    """DS-08: out-of-dtype valid_range warns rather than raising ValueError."""
    arr = np.array([[[0, 125], [250, 255]]], dtype=np.uint8)
    path = _make_minc2(
        tmp_path / 'oob_vr.mnc',
        arr,
        valid_range=np.array([-10.0, 260.0], dtype=np.float64),
        image_min=0.0,
        image_max=270.0,
    )
    with pytest.warns(UserWarning):
        img = Minc2Image.from_filename(path)
        data = img.get_fdata()
    assert_allclose(data, arr.astype(np.float64) + 10.0)


@needs_h5py
def test_minc2_degenerate_valid_range_constant(tmp_path):
    """DS-10: dmax == dmin returns constant imin without 0/0 NaN."""
    arr = np.zeros((2, 3, 4), dtype=np.uint8)
    path = _make_minc2(
        tmp_path / 'const_vr.mnc',
        arr,
        valid_range=np.array([5.0, 5.0], dtype=np.float64),
        image_min=7.5,
        image_max=7.5,
    )
    img = Minc2Image.from_filename(path)
    data = img.get_fdata()
    assert np.isfinite(data).all()
    assert_array_equal(data, np.full((2, 3, 4), 7.5))
    assert_array_equal(img.dataobj[0, 1, :], np.full((4,), 7.5))


@needs_h5py
def test_minc2_missing_image_min_max(tmp_path):
    """DS-11: missing image-min/image-max defaults [0.0, 1.0] for int, unscaled for float."""
    u8 = np.array([[[0, 255], [127, 255]]], dtype=np.uint8)
    p_int = _make_minc2(tmp_path / 'no_mm_int.mnc', u8, image_min=None, image_max=None)
    assert_allclose(Minc2Image.from_filename(p_int).get_fdata(), u8.astype(np.float64) / 255.0)

    f32 = np.array([[[1.5, -2.5], [3.25, 0.0]]], dtype=np.float32)
    p_flt = _make_minc2(tmp_path / 'no_mm_flt.mnc', f32, image_min=None, image_max=None)
    assert_array_equal(Minc2Image.from_filename(p_flt).get_fdata(), f32.astype(np.float64))


@needs_h5py
def test_minc2_1d_scale_without_dimorder(tmp_path):
    """DS-12: 1D image-min/max without dimorder on (10, 20, 10) scales axis 0 (not axis 2)."""
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 256, size=(10, 20, 10), dtype=np.uint8)
    imin = np.arange(10, dtype=np.float64) * 10.0
    imax = imin + 255.0
    path = _make_minc2(
        tmp_path / 'nodimorder_scale.mnc',
        arr,
        image_min=imin,
        image_max=imax,
        imin_dimorder=_OMIT,
        imax_dimorder=_OMIT,
    )
    img = Minc2Image.from_filename(path)
    expected = arr.astype(np.float64) + imin[:, None, None]
    assert_allclose(img.get_fdata(), expected)
    assert_allclose(img.dataobj[3, :, 7], expected[3, :, 7])
    assert_allclose(img.dataobj[:, 5, 2], expected[:, 5, 2])


@needs_h5py
def test_minc2_generalized_scale_dims(tmp_path):
    """DS-13: 5D 3-dim scaling, non-prefix, reordered, nscales==ndim, mismatched dims."""
    # 1. 5D with 3 scaling dims
    arr5 = np.arange(2 * 2 * 3 * 2 * 2, dtype=np.uint8).reshape(2, 2, 3, 2, 2)
    imin5 = np.arange(12, dtype=np.float64).reshape(2, 2, 3)
    imax5 = imin5 + 255.0
    p5 = _make_minc2(
        tmp_path / 'scale_5d.mnc',
        arr5,
        dims=('time', 'vector_dimension', 'zspace', 'yspace', 'xspace'),
        image_min=imin5,
        image_max=imax5,
        imin_dimorder=np.bytes_(b'time,vector_dimension,zspace'),
        imax_dimorder=np.bytes_(b'time,vector_dimension,zspace'),
    )
    img5 = Minc2Image.from_filename(p5)
    exp5 = arr5.astype(np.float64) + imin5[..., None, None]
    assert_allclose(img5.get_fdata(), exp5)
    assert_allclose(img5.dataobj[1, 0, :, 1, :], exp5[1, 0, :, 1, :])

    # 2. Non-prefix 'zspace' on 4D ('time', 'zspace', 'yspace', 'xspace')
    arr4 = np.arange(2 * 3 * 2 * 2, dtype=np.uint8).reshape(2, 3, 2, 2)
    imin_z = np.array([10.0, 20.0, 30.0])
    imax_z = imin_z + 255.0
    p4 = _make_minc2(
        tmp_path / 'scale_nonprefix.mnc',
        arr4,
        dims=('time', 'zspace', 'yspace', 'xspace'),
        image_min=imin_z,
        image_max=imax_z,
        imin_dimorder=np.bytes_(b'zspace'),
        imax_dimorder=np.bytes_(b'zspace'),
    )
    img4 = Minc2Image.from_filename(p4)
    exp4 = arr4.astype(np.float64) + imin_z[None, :, None, None]
    assert_allclose(img4.get_fdata(), exp4)
    assert_allclose(img4.dataobj[:, 2, 0, :], exp4[:, 2, 0, :])

    # 3. Reordered ('yspace', 'zspace') on ('zspace', 'yspace', 'xspace')
    arr3 = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    imin_yz = np.arange(6, dtype=np.float64).reshape(3, 2) * 10.0
    imax_yz = imin_yz + 255.0
    p_reord = _make_minc2(
        tmp_path / 'scale_reord.mnc',
        arr3,
        image_min=imin_yz,
        image_max=imax_yz,
        imin_dimorder=np.bytes_(b'yspace,zspace'),
        imax_dimorder=np.bytes_(b'yspace,zspace'),
    )
    img_reord = Minc2Image.from_filename(p_reord)
    exp_reord = arr3.astype(np.float64) + imin_yz.T[:, :, None]
    assert_allclose(img_reord.get_fdata(), exp_reord)
    assert_allclose(img_reord.dataobj[1, :, 2], exp_reord[1, :, 2])

    # 4. nscales == ndim
    imin_full = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    imax_full = imin_full + 255.0
    p_full = _make_minc2(
        tmp_path / 'scale_full.mnc',
        arr3,
        image_min=imin_full,
        image_max=imax_full,
        imin_dimorder=np.bytes_(b'zspace,yspace,xspace'),
        imax_dimorder=np.bytes_(b'zspace,yspace,xspace'),
    )
    img_full = Minc2Image.from_filename(p_full)
    exp_full = arr3.astype(np.float64) + imin_full
    assert_allclose(img_full.get_fdata(), exp_full)
    assert_allclose(img_full.dataobj[1, 2, 3], exp_full[1, 2, 3])

    # 5. Mismatched image-min (scalar) & image-max (1D)
    imax_1d = np.array([255.0, 510.0])
    p_mis = _make_minc2(
        tmp_path / 'scale_mis.mnc',
        arr3,
        image_min=np.float64(0.0),
        image_max=imax_1d,
        imax_dimorder=np.bytes_(b'zspace'),
    )
    img_mis = Minc2Image.from_filename(p_mis)
    exp_mis = arr3.astype(np.float64) * (imax_1d[:, None, None] / 255.0)
    assert_allclose(img_mis.get_fdata(), exp_mis)


@needs_h5py
def test_minc2_integer_scale_overflow_underflow(tmp_path):
    """DS-14: uint16 imax < imin underflow & int16 imax - imin overflow avoided via float64."""
    arr = np.array([[[0, 128], [255, 51]]], dtype=np.uint8)
    p_u16 = _make_minc2(
        tmp_path / 'u16_underflow.mnc',
        arr,
        image_min=np.uint16(20),
        image_max=np.uint16(10),
    )
    exp_u16 = 20.0 + (arr.astype(np.float64) / 255.0) * (10.0 - 20.0)
    assert_allclose(Minc2Image.from_filename(p_u16).get_fdata(), exp_u16)

    p_i16 = _make_minc2(
        tmp_path / 'i16_overflow.mnc',
        arr,
        image_min=np.int16(-30000),
        image_max=np.int16(30000),
    )
    exp_i16 = -30000.0 + (arr.astype(np.float64) / 255.0) * 60000.0
    assert_allclose(Minc2Image.from_filename(p_i16).get_fdata(), exp_i16)


@needs_h5py
def test_minc2_bool_and_ndarray_indexing():
    """DS-15: scalar bool indexing raises ValueError; bare ndarray works cleanly."""
    img = Minc2Image.from_filename(pjoin(data_path, 'small.mnc'))
    arr = img.get_fdata()
    for bidx in (True, False, np.bool_(True), np.bool_(False), np.array(True)):
        with pytest.raises(ValueError, match='fancy'):
            _ = img.dataobj[bidx]
    assert_array_equal(img.dataobj[np.array(1)], arr[1])
    with pytest.raises(ValueError, match='fancy'):
        _ = img.dataobj[np.array([0, 2])]

    img_glob = Minc2Image.from_filename(pjoin(data_path, 'minc2_1_scale.mnc'))
    arr_glob = img_glob.get_fdata()
    assert_array_equal(img_glob.dataobj[np.array([0, 2])], arr_glob[[0, 2]])


@needs_h5py
def test_minc2_incomplete_warns(tmp_path):
    """DS-19: complete == b'false' emits UserWarning."""
    arr = np.zeros((2, 2, 2), dtype=np.uint8)
    path = _make_minc2(tmp_path / 'incomplete.mnc', arr, complete=np.bytes_(b'false'))
    with pytest.warns(UserWarning, match='incomplete'):
        img = Minc2Image.from_filename(path)
    assert img.shape == (2, 2, 2)


# ---------------------------------------------------------------------------
# Synthetic PR 1 regression tests: Geometry & HDF5 attrs (GEO-01..09, FIO-11)
# ---------------------------------------------------------------------------


@needs_h5py
def test_minc2_4d_geometry_and_reorient_guard(tmp_path):
    """GEO-01, GEO-03, META-01, META-03: 4D zooms/affine preserved; reorient raises ValueError."""
    arr = np.arange(2 * 3 * 4 * 5, dtype=np.uint8).reshape(2, 3, 4, 5)
    p1 = _make_minc2(
        tmp_path / 'minc2_4d_tzyx.mnc',
        arr,
        dims=('time', 'zspace', 'yspace', 'xspace'),
        dim_attrs={
            'time': {'step': np.float64(5.0), 'start': np.float64(0.0)},
            'zspace': {'step': np.float64(3.0), 'start': np.float64(-6.0)},
            'yspace': {'step': np.float64(2.0), 'start': np.float64(-4.0)},
            'xspace': {'step': np.float64(1.5), 'start': np.float64(-3.0)},
        },
    )
    img1 = Minc2Image.from_filename(p1)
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
    with pytest.raises(ValueError, match='non-spatial-first'):
        img1.as_reoriented(np.array([[0, 1], [1, 1], [2, 1]]))
    with pytest.raises(ValueError, match='non-spatial-first'):
        as_closest_canonical(img1)

    # Interleaved (xspace, time, zspace, yspace)
    p2 = _make_minc2(
        tmp_path / 'minc2_4d_xtzy.mnc',
        arr,
        dims=('xspace', 'time', 'zspace', 'yspace'),
        dim_attrs={
            'xspace': {'step': np.float64(1.5), 'start': np.float64(-3.0)},
            'time': {'step': np.float64(5.0), 'start': np.float64(0.0)},
            'zspace': {'step': np.float64(3.0), 'start': np.float64(-6.0)},
            'yspace': {'step': np.float64(2.0), 'start': np.float64(-4.0)},
        },
    )
    img2 = Minc2Image.from_filename(p2)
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


@needs_h5py
def test_minc2_vector_dimension_step_zero(tmp_path):
    """GEO-02: vector_dimension with step=0 (including axis 0) or omitted dim dataset."""
    arr = np.zeros((3, 2, 4, 5), dtype=np.uint8)
    spatial_attrs = {
        'zspace': {'step': np.float64(2.0)},
        'yspace': {'step': np.float64(2.0)},
        'xspace': {'step': np.float64(2.0)},
    }
    p_first = _make_minc2(
        tmp_path / 'vec_first.mnc',
        arr,
        dims=('vector_dimension', 'zspace', 'yspace', 'xspace'),
        dim_attrs={**spatial_attrs, 'vector_dimension': {'step': np.float64(0.0)}},
    )
    img_first = Minc2Image.from_filename(p_first)
    assert img_first.header.get_zooms() == (0.0, 2.0, 2.0, 2.0)

    p_omit = _make_minc2(
        tmp_path / 'vec_omit.mnc',
        np.moveaxis(arr, 0, -1),
        dims=('zspace', 'yspace', 'xspace', 'vector_dimension'),
        dim_attrs=spatial_attrs,
        omit_dim_vars=('vector_dimension',),
    )
    img_omit = Minc2Image.from_filename(p_omit)
    assert img_omit.header.get_zooms() == (2.0, 2.0, 2.0, 0.0)


@needs_h5py
def test_minc2_non_unit_direction_cosines(tmp_path):
    """GEO-04: non-unit direction_cosines are normalized in rotation and origin."""
    arr = np.zeros((2, 3, 4), dtype=np.uint8)
    path = _make_minc2(
        tmp_path / 'nonunit.mnc',
        arr,
        dim_attrs={
            'zspace': {
                'direction_cosines': np.array([0.0, 0.0, 3.0]),
                'step': np.float64(2.0),
                'start': np.float64(6.0),
            },
            'yspace': {
                'direction_cosines': np.array([-1.0, 1.0, 0.0]),
                'step': np.float64(2.0),
                'start': np.float64(0.0),
            },
            'xspace': {
                'direction_cosines': np.array([1.0, 1.0, 0.0]),
                'step': np.float64(2.0),
                'start': np.float64(10.0),
            },
        },
    )
    img = Minc2Image.from_filename(path)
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


@needs_h5py
def test_minc2_custom_kspace_and_frequency_dims(tmp_path):
    """GEO-05: custom 'kspace' is non-spatial; {x,y,z}frequency are spatial."""
    p_k = _make_minc2(
        tmp_path / 'kspace.mnc',
        np.zeros((2, 3, 4, 5), dtype=np.uint8),
        dims=('kspace', 'zspace', 'yspace', 'xspace'),
        dim_attrs={
            'kspace': {'step': np.float64(4.0)},
            'zspace': {'step': np.float64(3.0)},
            'yspace': {'step': np.float64(2.0)},
            'xspace': {'step': np.float64(1.0)},
        },
    )
    img_k = Minc2Image.from_filename(p_k)
    assert img_k.header.get_zooms() == (4.0, 3.0, 2.0, 1.0)

    p_f = _make_minc2(
        tmp_path / 'freq.mnc',
        np.zeros((3, 4, 5), dtype=np.uint8),
        dims=('zfrequency', 'yfrequency', 'xfrequency'),
        dim_attrs={
            'zfrequency': {'step': np.float64(3.0), 'start': np.float64(-3.0)},
            'yfrequency': {'step': np.float64(2.0), 'start': np.float64(-2.0)},
            'xfrequency': {'step': np.float64(1.0), 'start': np.float64(-1.0)},
        },
    )
    img_f = Minc2Image.from_filename(p_f)
    expected_aff = np.array(
        [
            [0.0, 0.0, 1.0, -1.0],
            [0.0, 2.0, 0.0, -2.0],
            [3.0, 0.0, 0.0, -3.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    assert_array_equal(img_f.affine, expected_aff)


@needs_h5py
def test_minc2_spacing_handling(tmp_path):
    """GEO-06: irregular time allowed, irregular spatial rejected, omitted defaults regular."""
    p_t = _make_minc2(
        tmp_path / 'irreg_time.mnc',
        np.zeros((2, 2, 2, 2), dtype=np.uint8),
        dims=('time', 'zspace', 'yspace', 'xspace'),
        dim_attrs={'time': {'spacing': np.bytes_(b'irregular')}},
    )
    assert Minc2Image.from_filename(p_t).shape == (2, 2, 2, 2)

    p_sp = _make_minc2(
        tmp_path / 'irreg_sp.mnc',
        np.zeros((2, 2, 2), dtype=np.uint8),
        dim_attrs={'zspace': {'spacing': np.bytes_(b'irregular')}},
    )
    with pytest.raises(ValueError, match='Irregular spacing'):
        Minc2Image.from_filename(p_sp)


@needs_h5py
def test_minc2_2d_spatial_and_degenerate_geometry(tmp_path):
    """GEO-07 & GEO-08: 2D spatial, zero cosine, and NaN step raise clean MincError."""
    p_2d = _make_minc2(
        tmp_path / 'spatial_2d.mnc', np.zeros((4, 5), dtype=np.uint8), dims=('yspace', 'xspace')
    )
    with pytest.raises(MincError):
        Minc2Image.from_filename(p_2d)

    p_zero = _make_minc2(
        tmp_path / 'zero_cos.mnc',
        np.zeros((2, 2, 2), dtype=np.uint8),
        dim_attrs={'xspace': {'direction_cosines': np.array([0.0, 0.0, 0.0])}},
    )
    with pytest.raises(MincError):
        Minc2Image.from_filename(p_zero)

    p_nan = _make_minc2(
        tmp_path / 'nan_step.mnc',
        np.zeros((2, 2, 2), dtype=np.uint8),
        dim_attrs={'xspace': {'step': np.float64(np.nan)}},
    )
    with pytest.raises(MincError):
        Minc2Image.from_filename(p_nan)


@needs_h5py
def test_minc2_1elem_array_attrs_and_vlen_strings(tmp_path):
    """GEO-09 & FIO-11: (1,) step/start arrays, VLEN str dimorder/spacing, missing dimorder."""
    arr = np.arange(8, dtype=np.uint8).reshape(2, 2, 2)
    p_vlen = _make_minc2(
        tmp_path / 'vlen_and_1elem.mnc',
        arr,
        dimorder='zspace,yspace,xspace',  # Python str -> HDF5 VLEN UTF-8
        dim_attrs={
            'zspace': {
                'spacing': 'regular__',
                'step': np.array([2.5]),
                'start': np.array([-5.0]),
            },
            'yspace': {
                'spacing': np.bytes_(b'regular__\x00'),
                'step': np.array([1.5]),
                'start': np.array([-3.0]),
            },
            'xspace': {
                'spacing': 'regular__',
                'step': np.array([0.5]),
                'start': np.array([-1.0]),
            },
        },
        image_min=0.0,
        image_max=255.0,
    )
    img = Minc2Image.from_filename(p_vlen)
    assert img.header.get_zooms() == (2.5, 1.5, 0.5)
    expected_aff = np.array(
        [
            [0.0, 0.0, 0.5, -1.0],
            [0.0, 1.5, 0.0, -3.0],
            [2.5, 0.0, 0.0, -5.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    assert_allclose(img.affine, expected_aff)
    assert_allclose(img.get_fdata(), arr.astype(np.float64))

    # VLEN str 'irregular' on spatial dim MUST still raise ValueError (not bypass!)
    p_vlen_irreg = _make_minc2(
        tmp_path / 'vlen_irreg.mnc',
        arr,
        dimorder='zspace,yspace,xspace',
        dim_attrs={'zspace': {'spacing': 'irregular'}},
    )
    with pytest.raises(ValueError, match='Irregular spacing'):
        Minc2Image.from_filename(p_vlen_irreg)

    # Missing dimorder on image dataset raises clean MincError
    p_nodim = _make_minc2(tmp_path / 'missing_dimorder.mnc', arr, dimorder=None)
    with pytest.raises(MincError):
        Minc2Image.from_filename(p_nodim)


# ---------------------------------------------------------------------------
# Synthetic PR 1 regression tests: Container & lifecycle (FIO-06..09, 14, 15)
# ---------------------------------------------------------------------------


@needs_h5py
@pytest.mark.thread_unsafe
def test_minc2_fd_lifecycle(tmp_path):
    """FIO-06: keep_file_open=False leaks 0 FDs; keep_file_open=True closes cleanly;
    caller-supplied h5py.File is never closed by Minc2File."""
    arr = np.arange(8, dtype=np.uint8).reshape(2, 2, 2)
    paths = [
        _make_minc2(tmp_path / f'fd_{i}.mnc', arr + i, image_min=0.0, image_max=255.0)
        for i in range(10)
    ]

    check_fds = os.path.isdir('/proc/self/fd')
    gc.collect()
    fds_before = len(os.listdir('/proc/self/fd')) if check_fds else None

    # 10 distinct images with keep_file_open=False (and default None) held alive simultaneously
    imgs = [Minc2Image.from_filename(p, keep_file_open=False) for p in paths]
    for i, img in enumerate(imgs):
        assert_allclose(img.dataobj[0, :, :], (arr + i)[0, :, :].astype(np.float64))
    if check_fds:
        assert len(os.listdir('/proc/self/fd')) == fds_before
    del imgs

    # Default keep_file_open=None also leaks 0 FDs
    imgs_def = [Minc2Image.from_filename(p) for p in paths]
    for i, img in enumerate(imgs_def):
        assert_allclose(img.get_fdata(), (arr + i).astype(np.float64))
    if check_fds:
        assert len(os.listdir('/proc/self/fd')) == fds_before
    del imgs_def

    # keep_file_open=True + explicit .close() releases FD cleanly and blocks later reads
    img_open = Minc2Image.from_filename(paths[0], keep_file_open=True)
    assert_allclose(img_open.dataobj[1, :, :], arr[1, :, :].astype(np.float64))
    img_open.dataobj.minc_file.close()
    # Calling close() a second time is safe
    img_open.dataobj.minc_file.close()
    with pytest.raises(MincError, match='closed'):
        _ = img_open.dataobj[0, 0, 0]
    del img_open
    gc.collect()
    if check_fds:
        assert len(os.listdir('/proc/self/fd')) == fds_before

    # Explicit .close() on keep_file_open=False also blocks subsequent reads
    img_lazy = Minc2Image.from_filename(paths[0], keep_file_open=False)
    assert_allclose(img_lazy.dataobj[0, 0, 0], float(arr[0, 0, 0]))
    img_lazy.dataobj.minc_file.close()
    with pytest.raises(MincError, match='closed'):
        _ = img_lazy.dataobj[0, 0, 0]
    del img_lazy

    # Caller-supplied h5py.File passed directly to Minc2File must NOT be closed
    with h5py.File(paths[0], 'r') as h5f:
        mf = Minc2File(h5f)
        assert_allclose(mf.get_scaled_data(), arr.astype(np.float64))
        del mf
        gc.collect()
        assert bool(h5f.id.valid)


@needs_h5py
def test_minc2_compressed_top_load(tmp_path):
    """FIO-07: nib.load() and Minc2Image.from_filename() load .mnc.gz/.bz2/.zst."""
    src = pjoin(data_path, 'small.mnc')
    ref = Minc2Image.from_filename(src)
    ref_data = ref.get_fdata()
    raw = Path(src).read_bytes()

    openers = [(gzip.open, '.gz'), (bz2.BZ2File, '.bz2')]
    if HAVE_ZSTD:
        openers.append((zstd.ZstdFile, '.zst'))
    for opener, ext in openers:
        cpath = tmp_path / f'small.mnc{ext}'
        with opener(cpath, 'wb') as fobj:
            fobj.write(raw)
        for loader in (load, Minc2Image.from_filename):
            img = loader(cpath)
            assert isinstance(img, Minc2Image)
            assert_array_equal(img.affine, ref.affine)
            assert_array_equal(img.get_fdata(), ref_data)
            img.dataobj.minc_file.close()
            with pytest.raises(MincError, match='closed'):
                _ = img.dataobj[0, 0, 0]


@needs_h5py
@pytest.mark.thread_unsafe
def test_minc2_non_minc_hdf5_error_and_no_fd_leak(tmp_path):
    """FIO-08: non-MINC2 HDF5 .mnc raises clean MincError and leaks 0 FDs."""
    bad_path = tmp_path / 'not_minc2.mnc'
    with h5py.File(bad_path, 'w') as h5:
        h5.create_dataset('plain_data', data=np.arange(10))

    check_fds = os.path.isdir('/proc/self/fd')
    gc.collect()
    fds_before = len(os.listdir('/proc/self/fd')) if check_fds else None

    with pytest.raises(MincError):
        Minc2Image.from_filename(bad_path)
    with pytest.raises(MincError):
        load(bad_path)

    gc.collect()
    if check_fds:
        assert len(os.listdir('/proc/self/fd')) == fds_before


@needs_h5py
def test_minc2_from_bytes_and_from_stream(tmp_path):
    """FIO-09: Minc2Image supports from_bytes, from_stream, and FileHolder(fileobj=BytesIO)."""
    arr = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
    path = _make_minc2(tmp_path / 'ser.mnc', arr, image_min=0.0, image_max=255.0)
    raw = Path(path).read_bytes()

    img_b = Minc2Image.from_bytes(raw)
    assert_allclose(img_b.get_fdata(), arr.astype(np.float64))

    bio = BytesIO(raw)
    img_s = Minc2Image.from_stream(bio)
    assert_allclose(img_s.get_fdata(), arr.astype(np.float64))
    del img_s
    gc.collect()
    assert not bio.closed

    bio2 = BytesIO(raw)
    img_fh = Minc2Image.from_file_map({'image': FileHolder(fileobj=bio2)})
    assert_allclose(img_fh.get_fdata(), arr.astype(np.float64))
    del img_fh
    gc.collect()
    assert not bio2.closed

    # Non-zero FileHolder.pos on stream
    bio_pos = BytesIO(b'JUNKDATA' + raw)
    img_pos = Minc2Image.from_file_map({'image': FileHolder(fileobj=bio_pos, pos=8)})
    assert_allclose(img_pos.get_fdata(), arr.astype(np.float64))
    del img_pos
    gc.collect()
    assert not bio_pos.closed

    # Pickling filename-backed proxy (keep_file_open=False)
    img_disk = Minc2Image.from_filename(path, keep_file_open=False)
    rt_prox = pickle.loads(pickle.dumps(img_disk.dataobj))
    assert_allclose(np.asarray(rt_prox), arr.astype(np.float64))


@needs_h5py
def test_minc2_mnc2_extension(tmp_path):
    """FIO-14: .mnc2 extension loads via both nib.load() and Minc2Image.from_filename()."""
    arr = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
    path = _make_minc2(tmp_path / 'vol.mnc2', arr, image_min=0.0, image_max=255.0)
    for loader in (load, Minc2Image.from_filename):
        img = loader(path)
        assert isinstance(img, Minc2Image)
        assert_allclose(img.get_fdata(), arr.astype(np.float64))


@needs_h5py
def test_minc2_to_filename_no_mutation_and_kwarg_validation(tmp_path):
    """FIO-15: to_filename leaves file_map unchanged; invalid mmap/keep_file_open rejected."""
    fname = pjoin(data_path, 'small.mnc')
    img = Minc2Image.from_filename(fname)
    orig_fname = img.get_filename()
    with pytest.raises(NotImplementedError):
        img.to_filename(tmp_path / 'should_not_mutate.mnc')
    assert img.get_filename() == orig_fname
    assert img.file_map['image'].filename == orig_fname

    fmap = Minc2Image.filespec_to_file_map(fname)
    for bad_mmap in ('r+', 'invalid', 'rw'):
        with pytest.raises(ValueError):
            Minc2Image.from_file_map(fmap, mmap=bad_mmap)
    with pytest.raises(ValueError):
        Minc2Image.from_file_map(fmap, keep_file_open='invalid')


@needs_h5py
def test_minc2_validation_and_helpers(tmp_path):
    """Cover Hdf5Bunch, missing image group, compound dtype fallback, and closed-file paths."""
    # Missing /minc-2.0/image/0/image dataset raises MincError
    no_img = tmp_path / 'no_image.mnc'
    with h5py.File(no_img, 'w') as h5:
        h5.create_group('minc-2.0')
    with pytest.raises(MincError, match=r'/minc-2\.0/image/0/image'):
        Minc2Image.from_filename(no_img)

    # _resolve_data_dtype fallback for non-float / non-32-64-bit ('real', 'imag') compounds
    int_cplx = np.dtype([('real', '<i2'), ('imag', '<i2')])
    f16_cplx = np.dtype([('real', '<f2'), ('imag', '<f2')])
    assert Minc2File._resolve_data_dtype(int_cplx) == int_cplx
    assert Minc2File._resolve_data_dtype(f16_cplx) == f16_cplx

    # Hdf5Bunch skips dunder attrs; empty dimorder -> (); _get_scalar and _get_array
    arr = np.arange(8, dtype=np.uint8).reshape(2, 2, 2)
    p = _make_minc2(
        tmp_path / 'helpers.mnc',
        arr,
        dim_attrs={'xspace': {'__internal__': b'ignored'}},
        image_min=np.float64(1.25),
        image_max=np.array([2.5, 3.5], dtype=np.float64),
        imin_dimorder=np.bytes_(b''),
        imax_dimorder=np.bytes_(b'zspace'),
    )
    with h5py.File(p, 'r') as h5:
        bunch = Hdf5Bunch(h5['minc-2.0']['dimensions']['xspace'])
        assert not hasattr(bunch, '__internal__')
        with Minc2File(h5) as mf:
            assert mf._imin_dims == ()
            assert mf._get_scalar(mf._image_min) == 1.25
            assert_array_equal(mf._get_array(mf._image_max), np.array([2.5, 3.5]))

    # Externally closed h5py.File triggers closed-file check and clean close()/__del__()
    h5_ext = h5py.File(p, 'r')
    mf_ext = Minc2File(h5_ext, _owns_file=True, _keep_file_open=True)
    h5_ext.close()
    with pytest.raises(MincError, match='closed'):
        mf_ext.get_scaled_data()
    mf_ext.__del__()
    mf_ext.close()

    # Stream-backed Minc2File whose handle was cleared raises MincError on read
    mf_orphan = Minc2File(h5py.File(p, 'r'), _owns_file=True, _keep_file_open=True)
    mf_orphan._mincfile.close()
    mf_orphan._mincfile = None
    with pytest.raises(MincError, match='closed'):
        mf_orphan.get_scaled_data()
    mf_orphan.close()


@needs_h5py
def test_minc2_pickle_and_from_file_map_edge_cases(tmp_path, monkeypatch):
    """Cover Minc2File persistent pickling, sniff errors, unseekable/pos streams, and errors."""
    arr = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
    p = _make_minc2(tmp_path / 'pick.mnc', arr, image_min=0.0, image_max=255.0)
    raw = Path(p).read_bytes()

    # 1. Pickle with keep_file_open=True on plain file (_reopen_persistent direct path)
    img_open = Minc2Image.from_filename(p, keep_file_open=True)
    rt_open = pickle.loads(pickle.dumps(img_open.dataobj))
    try:
        assert_allclose(np.asarray(rt_open), arr.astype(np.float64))
    finally:
        rt_open.minc_file.close()
        img_open.dataobj.minc_file.close()

    # 2. Pickle with keep_file_open=True on .mnc.gz (_reopen_persistent compressed path)
    gz_path = tmp_path / 'pick.mnc.gz'
    with gzip.open(gz_path, 'wb') as gz:
        gz.write(raw)
    img_gz = Minc2Image.from_filename(gz_path, keep_file_open=True)
    rt_gz = pickle.loads(pickle.dumps(img_gz.dataobj))
    try:
        assert_allclose(np.asarray(rt_gz), arr.astype(np.float64))
    finally:
        rt_gz.minc_file.close()
        img_gz.dataobj.minc_file.close()

    # 3. Filename-backed FileHolder with non-zero pos + persistent pickle reopen
    prefixed = tmp_path / 'prefixed.mnc'
    prefixed.write_bytes(b'JUNKDATA' + raw)
    img_pos = Minc2Image.from_file_map(
        {'image': FileHolder(filename=str(prefixed), pos=8)}, keep_file_open=True
    )
    rt_pos = pickle.loads(pickle.dumps(img_pos.dataobj))
    try:
        assert_allclose(np.asarray(img_pos.dataobj), arr.astype(np.float64))
        assert_allclose(np.asarray(rt_pos), arr.astype(np.float64))
    finally:
        rt_pos.minc_file.close()
        img_pos.dataobj.minc_file.close()

    # 4. Pickling stream-backed Minc2File without filename raises TypeError
    img_bytes = Minc2Image.from_bytes(raw)
    try:
        with pytest.raises(TypeError, match='without an associated filename'):
            pickle.dumps(img_bytes.dataobj)
    finally:
        img_bytes.dataobj.minc_file.close()

    # 5. _sniff_meta_for cached sniff hit and OSError/corrupt compression returns None
    mnc2_path = tmp_path / 'cached.mnc2'
    mnc2_path.write_bytes(raw)
    cached = (raw[:8], _stringify_path(mnc2_path))
    assert Minc2Image._sniff_meta_for(mnc2_path, 8, sniff=cached) is cached
    assert Minc2Image._sniff_meta_for(tmp_path / 'missing.mnc2', 8) is None
    bad_gz = tmp_path / 'corrupt.mnc2.gz'
    bad_gz.write_bytes(b'\x1f\x8bnot-valid-gzip')
    assert Minc2Image._sniff_meta_for(bad_gz, 8) is None

    # 6. Unseekable fileobj with pos=0 reads via BytesIO fallback
    class _UnseekableStream:
        def __init__(self, payload):
            self._bio = BytesIO(payload)

        def read(self, n=-1):
            return self._bio.read(n)

        def seekable(self):
            return False

    img_unseek = Minc2Image.from_file_map({'image': FileHolder(fileobj=_UnseekableStream(raw))})
    try:
        assert_allclose(img_unseek.get_fdata(), arr.astype(np.float64))
    finally:
        img_unseek.dataobj.minc_file.close()

    # 7. Empty FileHolder raises FileHolderError
    with pytest.raises(FileHolderError):
        Minc2Image.from_file_map({'image': FileHolder()})

    # 8. Valid gzip containing non-HDF5 bytes triggers cleanup of buf on error
    bad_h5_gz = tmp_path / 'bad_h5.mnc.gz'
    with gzip.open(bad_h5_gz, 'wb') as gz:
        gz.write(b'not an hdf5 file')
    with pytest.raises(OSError):
        Minc2Image.from_filename(bad_h5_gz)

    # 9. Non-4x4 affine from Minc2File raises MincError and closes minc_file cleanly
    monkeypatch.setattr(Minc2File, 'get_affine', lambda self: np.eye(3))
    with pytest.raises(MincError, match='3 spatial dimensions'):
        Minc2Image.from_filename(p)
