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
import warnings
from io import BytesIO
from os.path import join as pjoin
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from .. import as_closest_canonical, load, minc2
from .._compression import HAVE_ZSTD, zstd
from ..arrayproxy import reshape_dataobj
from ..casting import sctypes_aliases
from ..fileholders import FileHolder, FileHolderError
from ..filename_parser import _stringify_path
from ..minc1 import Minc1File, Minc1Header, Minc1Image, MincError
from ..minc2 import (
    Hdf5Bunch,
    Minc2Error,
    Minc2File,
    Minc2Header,
    Minc2Image,
    MincImageArrayProxy,
)
from ..optpkg import optional_package
from ..spatialimages import HeaderDataError, SpatialHeader, supported_np_types
from ..testing import data_path, deprecated_to, expires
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


def _populate_h5_info(group, spec):
    """Populate a MINC2 ``/minc-2.0/info`` group with datasets and nested subgroups."""
    for key, val in spec.items():
        if isinstance(val, dict):
            if any(isinstance(v, dict) for v in val.values()):
                sub = group.create_group(key)
                _populate_h5_info(sub, val)
            else:
                ds = group.create_dataset(key, data=np.int32(0))
                for ak, av in val.items():
                    ds.attrs[ak] = av
        else:
            group.attrs[key] = val


def _make_minc2(
    path,
    data,
    *,
    dims=('zspace', 'yspace', 'xspace'),
    dimorder=_OMIT,
    dim_attrs=None,
    dim_offsets=None,
    dim_widths=None,
    omit_dim_vars=(),
    omit_dimensions_group=False,
    volume_class=np.bytes_(b'real___'),
    global_attrs=None,
    root_attrs=None,
    info_groups=None,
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
    dim_offsets = dim_offsets or {}
    dim_widths = dim_widths or {}
    global_attrs = global_attrs or {}
    root_attrs = root_attrs or {}
    info_groups = info_groups or {}

    with h5py.File(path, 'w') as h5:
        for rk, rv in root_attrs.items():
            h5.attrs[rk] = rv
        root = h5.create_group('minc-2.0')
        if volume_class is not _OMIT:
            root.attrs['class'] = volume_class
        for gk, gv in global_attrs.items():
            root.attrs[gk] = gv
        info_grp = root.create_group('info')
        _populate_h5_info(info_grp, info_groups)

        if not omit_dimensions_group:
            dims_grp = root.create_group('dimensions')
            for name, length in zip(dims, arr.shape):
                if name in omit_dim_vars:
                    continue
                if name in dim_offsets:
                    dset = dims_grp.create_dataset(
                        name, data=np.asarray(dim_offsets[name], dtype=np.float64)
                    )
                else:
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
                if name in dim_widths:
                    dims_grp.create_dataset(
                        f'{name}-width', data=np.asarray(dim_widths[name], dtype=np.float64)
                    )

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
        with pytest.warns(DeprecationWarning, match='Hdf5Bunch'):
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


# ---------------------------------------------------------------------------
# PR 2 tests: Rich MincHeader metadata, labels, parity, proxy, deprecations
# ---------------------------------------------------------------------------


def test_minc2_no_eager_h5py_or_netcdf_import():
    """META-08 & META-09: importing nibabel.minc2 must not import h5py, netcdf, or minc1."""
    res = subprocess.run(
        [
            sys.executable,
            '-c',
            (
                'import importlib, sys\n'
                'import nibabel\n'
                "assert 'h5py' not in sys.modules\n"
                'for mod in (\n'
                "    'nibabel.minc2',\n"
                "    'nibabel.minc1',\n"
                "    'nibabel._mincbase',\n"
                "    'nibabel.externals.netcdf',\n"
                "    'h5py',\n"
                '):\n'
                '    sys.modules.pop(mod, None)\n'
                "importlib.import_module('nibabel.minc2')\n"
                "assert 'h5py' not in sys.modules\n"
                "assert 'nibabel.externals.netcdf' not in sys.modules\n"
                "assert 'nibabel.minc1' not in sys.modules\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


@expires('8.0.0')
def test_hdf5bunch_deprecated():
    """META-07: Hdf5Bunch emits DeprecationWarning and does not clobber dunder attrs."""

    class _FakeVar:
        attrs = {'spacing': b'regular__', 'step': 2.0, '__class__': 'bogus'}

    with deprecated_to('8.0.0'):
        bunch = Hdf5Bunch(_FakeVar())
    assert bunch.spacing == b'regular__'
    assert bunch.step == 2.0
    assert bunch.__class__ is Hdf5Bunch


@expires('8.0.0')
def test_minc2_minc1_inheritance_deprecation():
    """META-08: Minc2Image is a sibling of Minc1Image with temporary deprecated compat check."""
    assert Minc1Image not in Minc2Image.__mro__
    assert Minc1File not in Minc2File.__mro__
    assert Minc2Image.header_class is Minc2Header
    assert Minc2Error is MincError

    minc2_img = Minc2Image(np.zeros((2, 2, 2), dtype=np.uint8), np.eye(4))
    minc1_img = Minc1Image(np.zeros((2, 2, 2), dtype=np.uint8), np.eye(4))

    with deprecated_to('8.0.0'):
        assert isinstance(minc2_img, Minc1Image)
    with deprecated_to('8.0.0'):
        assert issubclass(Minc2Image, Minc1Image)

    # Minc1Image checks emit ZERO warnings
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        assert isinstance(minc1_img, Minc1Image)
        assert issubclass(Minc1Image, Minc1Image)
        assert not isinstance(minc1_img, Minc2Image)
        assert not issubclass(Minc1Image, Minc2Image)
    assert len(rec) == 0


def test_minc2_header_set_data_dtype_and_supported_types():
    """META-04: Minc2Header validates data dtypes & reports exact supported_np_types."""
    expected_base = (
        np.uint8,
        np.int8,
        np.uint16,
        np.int16,
        np.uint32,
        np.int32,
        np.float32,
        np.float64,
        np.complex64,
        np.complex128,
    )
    base_dtypes = {np.dtype(t) for t in expected_base}
    expected_aliases = {t for t in sctypes_aliases if np.dtype(t) in base_dtypes}

    hdr = Minc2Header()
    assert supported_np_types(hdr) == expected_aliases

    for dt in expected_base + ('>i2', '<f4', '>c8'):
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
        np.dtype([('a', 'f4'), ('b', 'f4')]),
        'not_a_dtype',
    ):
        with pytest.raises(HeaderDataError):
            hdr.set_data_dtype(bad_dt)


@needs_h5py
def test_minc2_header_rich_metadata_and_minc1_parity(tmp_path):
    """META-06, GEO-06, GEO-10, GEO-11: rich MINC2 metadata & exact MINC1/MINC2 parity."""
    arr = np.arange(3 * 2 * 4 * 5, dtype=np.uint8).reshape(3, 2, 4, 5)
    offsets = np.array([0.0, 1.5, 4.0], dtype=np.float64)
    widths = np.array([1.0, 2.0, 3.0], dtype=np.float64)

    p1 = tm1._make_minc1(
        tmp_path / 'parity_minc1.mnc',
        arr,
        dims=('time', 'zspace', 'yspace', 'xspace'),
        dim_attrs={
            'time': {
                'spacing': b'irregular',
                'step': np.float64(1.5),
                'start': np.float64(0.0),
                'units': b's',
                'alignment': b'start_',
                'comments': b'frame times',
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
            'history': b'2026-01-01: created',
            'ident': b'shared-ident',
            'minc_version': b'2.4.06',
            'title': b'Parity Test',
        },
        info_vars={
            'patient': {'full_name': b'Jane Doe', 'age': np.float64(32.5)},
            'study': {'modality': b'MRI__'},
            'acquisition': {'repetition_time': np.float64(2.0)},
        },
    )
    p2 = _make_minc2(
        tmp_path / 'parity_minc2.mnc',
        arr,
        dims=('time', 'zspace', 'yspace', 'xspace'),
        dim_attrs={
            'time': {
                'spacing': np.bytes_(b'irregular'),
                'step': np.float64(1.5),
                'start': np.float64(0.0),
                'units': np.bytes_(b's'),
                'alignment': np.bytes_(b'start_'),
                'comments': np.bytes_(b'frame times'),
                'class': np.bytes_(b'time___'),
            },
            'zspace': {
                'step': np.float64(3.0),
                'start': np.float64(-6.0),
                'units': np.bytes_(b'mm'),
                'spacetype': np.bytes_(b'talairach_'),
                'alignment': np.bytes_(b'centre'),
                'class': np.bytes_(b'spatial'),
                'direction_cosines': np.array([0.0, 0.0, 1.0], dtype=np.float64),
            },
            'yspace': {
                'step': np.float64(2.0),
                'start': np.float64(-4.0),
                'units': np.bytes_(b'mm'),
                'spacetype': np.bytes_(b'talairach_'),
                'alignment': np.bytes_(b'centre'),
                'class': np.bytes_(b'spatial'),
                'direction_cosines': np.array([0.0, 1.0, 0.0], dtype=np.float64),
            },
            'xspace': {
                'step': np.float64(1.0),
                'start': np.float64(-2.0),
                'units': np.bytes_(b'mm'),
                'spacetype': np.bytes_(b'talairach_'),
                'alignment': np.bytes_(b'centre'),
                'class': np.bytes_(b'spatial'),
                'direction_cosines': np.array([1.0, 0.0, 0.0], dtype=np.float64),
            },
        },
        dim_offsets={'time': offsets},
        dim_widths={'time': widths},
        root_attrs={'root_only': np.bytes_(b'from_root'), 'title': np.bytes_(b'overridden')},
        global_attrs={
            'history': np.bytes_(b'2026-01-01: created'),
            'ident': np.bytes_(b'shared-ident'),
            'minc_version': np.bytes_(b'2.4.06'),
            'title': np.bytes_(b'Parity Test'),
        },
        info_groups={
            'patient': {'full_name': np.bytes_(b'Jane Doe'), 'age': np.float64(32.5)},
            'study': {'modality': np.bytes_(b'MRI__')},
            'acquisition': {'repetition_time': np.float64(2.0)},
            'custom_pipeline': {
                'version': np.bytes_(b'1.2'),
                'nested': {
                    'stage1': {'sigma': np.float64(0.5), 'enabled': np.int32(1)},
                },
            },
        },
    )

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        img1 = Minc1Image.from_filename(p1)
        img2 = Minc2Image.from_filename(p2)
    assert len(rec) == 0

    h1, h2 = img1.header, img2.header
    assert h1.dim_names == h2.dim_names == ('time', 'zspace', 'yspace', 'xspace')
    assert h1.history == h2.history == '2026-01-01: created'
    assert h1.ident == h2.ident == 'shared-ident'
    assert h1.minc_version == h2.minc_version == '2.4.06'
    assert h1.volume_class == h2.volume_class == 'real___'
    assert h1.get_dim_units() == h2.get_dim_units() == ('s', 'mm', 'mm', 'mm')
    assert h1.get_spacetype() == h2.get_spacetype() == 'talairach_'
    assert h1.labels is None
    assert h2.labels is None

    # Shared dimension attributes match identically
    for dname in h1.dim_names:
        for attr in ('length', 'step', 'start', 'spacing', 'units', 'alignment'):
            assert h1.dimensions[dname][attr] == h2.dimensions[dname][attr]
    assert h2.dimensions['zspace']['class'] == 'spatial'
    assert h2.dimensions['time']['class'] == 'time___'
    assert_array_equal(h1.dimensions['time']['offsets'], h2.dimensions['time']['offsets'])
    assert_array_equal(h1.dimensions['time']['widths'], h2.dimensions['time']['widths'])
    assert_array_equal(
        h1.dimensions['zspace']['direction_cosines'],
        h2.dimensions['zspace']['direction_cosines'],
    )

    # Shared info groups match identically
    for grp in ('patient', 'study', 'acquisition'):
        assert h1.info[grp] == h2.info[grp]

    # MINC2-specific nested /minc-2.0/info subgroup & root/minc-2.0 global_attrs precedence
    assert h2.info['custom_pipeline'] == {
        'version': '1.2',
        'nested': {'stage1': {'sigma': 0.5, 'enabled': 1}},
    }
    assert h2.global_attrs['root_only'] == 'from_root'
    assert h2.global_attrs['title'] == 'Parity Test'

    # MINC2 /minc-2.0/info@spacetype overrides spatial dim spacetype
    p_info_space = _make_minc2(
        tmp_path / 'info_spacetype.mnc',
        np.zeros((2, 2, 2), dtype=np.uint8),
        dim_attrs={'zspace': {'spacetype': np.bytes_(b'native____')}},
        info_groups={'spacetype': np.bytes_(b'talairach_')},
    )
    assert Minc2Image.from_filename(p_info_space).header.get_spacetype() == 'talairach_'

    # Bundled real MINC2 fixtures expose expected metadata & match MINC1 4D parity
    m1_4d = Minc1Image.from_filename(pjoin(data_path, 'minc1_4d.mnc'))
    m2_4d = Minc2Image.from_filename(pjoin(data_path, 'minc2_4d.mnc'))
    assert m2_4d.header.dim_names == m1_4d.header.dim_names
    assert m2_4d.header.get_dim_units() == m1_4d.header.get_dim_units()
    assert m2_4d.header.get_spacetype() == m1_4d.header.get_spacetype()
    assert m2_4d.header.minc_version == m1_4d.header.minc_version == '2.1.20'
    assert 'study' in m2_4d.header.info

    with pytest.warns(UserWarning, match='Invalid spacing declaration'):
        baddim = Minc2Image.from_filename(pjoin(data_path, 'minc2_baddim.mnc'))
    assert 'processing' in baddim.header.info
    assert baddim.header.minc_version == '2.4.03'


@needs_h5py
def test_minc2_header_labels_and_warnings(tmp_path):
    """DS-03, DS-05, GEO-11: H5T_ENUM labels, None for non-label, int64/alignment warnings."""
    arr = np.array([[[0, 1], [2, 1]], [[2, 0], [1, 2]]], dtype=np.uint8)
    enum_dt = h5py.enum_dtype({'bg': 0, 'gm': 1, 'wm': 2}, basetype=np.uint8)
    p_lbl = _make_minc2(
        tmp_path / 'hdr_labels.mnc',
        arr,
        volume_class=np.bytes_(b'label__'),
        dataset_dtype=enum_dt,
        image_min=None,
        image_max=None,
    )
    img_lbl = Minc2Image.from_filename(p_lbl)
    assert img_lbl.header.volume_class == 'label__'
    assert img_lbl.header.labels == {0: 'bg', 1: 'gm', 2: 'wm'}
    assert '3 entries' in str(img_lbl.header)

    # Non-label images have labels is None
    p_int = _make_minc2(
        tmp_path / 'hdr_int.mnc',
        arr,
        volume_class=np.bytes_(b'integer'),
        image_min=None,
        image_max=None,
    )
    assert Minc2Image.from_filename(p_int).header.labels is None

    # GEO-11: non-centre spatial alignment emits UserWarning
    for align in (b'start_', b'end___'):
        p_al = _make_minc2(
            tmp_path / f'align_{align.decode()}.mnc',
            arr,
            dim_attrs={'zspace': {'alignment': np.bytes_(align)}},
        )
        with pytest.warns(UserWarning, match='non-centre alignment'):
            img_al = Minc2Image.from_filename(p_al)
        assert img_al.header.dimensions['zspace']['alignment'] == align.decode()

    # DS-05: MINC2 int64 and uint64 emit UserWarning on load
    for dt in (np.int64, np.uint64):
        arr64 = np.arange(8, dtype=dt).reshape(2, 2, 2)
        p64 = _make_minc2(
            tmp_path / f'ds05_{np.dtype(dt).name}.mnc',
            arr64,
            valid_range=np.array([0.0, 7.0], dtype=np.float64),
            image_min=0.0,
            image_max=7.0,
        )
        with pytest.warns(UserWarning, match='64-bit integer'):
            img64 = Minc2Image.from_filename(p64)
        assert img64.get_data_dtype() == np.dtype(dt)
        assert_allclose(img64.get_fdata(), arr64.astype(np.float64))


@needs_h5py
def test_minc2_header_from_fileobj_str_repr_eq_copy(tmp_path):
    """META-05: Minc2Header.from_fileobj, __str__, __repr__, __eq__, and deep copy()."""
    arr = np.array([[[0, 1], [2, 1]], [[2, 0], [1, 2]]], dtype=np.uint8)
    enum_dt = h5py.enum_dtype({'bg': 0, 'gm': 1, 'wm': 2}, basetype=np.uint8)
    long_hist = np.bytes_(('h' * 120).encode('ascii'))
    path = _make_minc2(
        tmp_path / 'hdr_full_minc2.mnc',
        arr,
        volume_class=np.bytes_(b'label__'),
        dataset_dtype=enum_dt,
        dim_attrs={
            'zspace': {
                'units': np.bytes_(b'mm'),
                'spacetype': np.bytes_(b'talairach_'),
                'direction_cosines': np.array([0.0, 0.0, 1.0]),
            },
            'yspace': {'units': np.bytes_(b'mm'), 'spacetype': np.bytes_(b'talairach_')},
            'xspace': {'units': np.bytes_(b'mm'), 'spacetype': np.bytes_(b'talairach_')},
        },
        global_attrs={'history': long_hist, 'minc_version': np.bytes_(b'2.4.06')},
        info_groups={'nested': {'sub': {'val': np.array([1.0, 2.0])}}},
        image_min=None,
        image_max=None,
    )
    img = Minc2Image.from_filename(path)
    hdr = img.header
    raw = Path(path).read_bytes()

    # from_fileobj on BytesIO, open file handle, and non-zero offset (never closes stream)
    bio = BytesIO(raw)
    hdr_bio = Minc2Header.from_fileobj(bio)
    gc.collect()
    assert not bio.closed
    assert hdr_bio == hdr

    with open(path, 'rb') as fobj:
        hdr_file = Minc2Header.from_fileobj(fobj)
        assert not fobj.closed
    assert hdr_file == hdr

    bio_pos = BytesIO(b'JUNKDATA' + raw)
    bio_pos.seek(8)
    hdr_pos = Minc2Header.from_fileobj(bio_pos)
    assert not bio_pos.closed
    assert hdr_pos == hdr

    # __str__ and __repr__
    s = str(hdr)
    assert 'MINC2 (2.4.06)' in s
    assert 'label__' in s
    assert '3 entries' in s
    assert 'talairach_' in s
    assert '...' in s
    r = repr(hdr)
    assert r.startswith('Minc2Header(')
    assert 'dim_names=' in r

    # __eq__ across classes & fields
    assert Minc2Header() == Minc2Header()
    assert Minc2Header() != Minc1Header()
    assert Minc2Header() != SpatialHeader()
    assert Minc2Header() != object()

    # Deep copy isolation including labels & nested info
    cpy = hdr.copy()
    assert cpy == hdr
    cpy.labels[99] = 'extra'
    assert 99 not in hdr.labels
    assert cpy != hdr

    cpy_nested = hdr.copy()
    cpy_nested.info['nested']['sub']['val'][0] = -999.0
    assert hdr.info['nested']['sub']['val'][0] == 1.0
    assert cpy_nested != hdr

    # copy() preserves explicit spatial_axes when dim_names is None (incl. zero non-spatial zoom)
    for zooms in ((0.0, 2.0, 2.0, 2.0), (1.0, 2.0, 2.0, 2.0)):
        h_sa = Minc2Header(
            np.float32,
            shape=(3, 4, 5, 6),
            zooms=zooms,
            spatial_axes=(1, 2, 3),
        )
        h_sa_copy = h_sa.copy()
        assert h_sa_copy == h_sa
        assert h_sa_copy._spatial_axes == (1, 2, 3)
        assert h_sa_copy.get_zooms() == zooms


@needs_h5py
def test_minc2_proxy_parity_dtype_unscaled_copy_reshape(tmp_path):
    """DS-18: Minc2 proxy dtype, get_unscaled(), copy(), reshape(), reshape_dataobj."""
    raw = np.arange(2 * 3 * 4, dtype=np.int16).reshape(2, 3, 4) * 100
    path = _make_minc2(
        tmp_path / 'proxy_parity_mnc2.mnc',
        raw,
        valid_range=np.array([0.0, 2300.0], dtype=np.float64),
        image_min=10.0,
        image_max=240.0,
    )
    img = Minc2Image.from_filename(path)
    prox = img.dataobj
    assert isinstance(prox, MincImageArrayProxy)

    assert prox.dtype == np.dtype(np.int16)
    with pytest.raises(AttributeError):
        prox.dtype = np.dtype('f4')

    unscaled = prox.get_unscaled()
    assert unscaled.dtype == prox.dtype
    assert_array_equal(unscaled, raw)
    unscaled[:] = -999
    assert_array_equal(prox.get_unscaled(), raw)

    prox_copy = prox.copy()
    assert prox_copy is not prox
    assert_array_equal(np.asarray(prox_copy), np.asarray(prox))

    full_scaled = np.asarray(prox)
    r1 = prox.reshape((4, -1))
    assert r1.shape == (4, 6)
    assert_array_equal(np.asarray(r1), full_scaled.reshape(4, 6))
    assert_array_equal(r1.get_unscaled(), raw.reshape(4, 6))
    assert_array_equal(r1[1, 2:5], full_scaled.reshape(4, 6)[1, 2:5])

    r2 = reshape_dataobj(prox, (-1,))
    assert isinstance(r2, MincImageArrayProxy)
    assert r2.shape == (24,)
    assert_array_equal(np.asarray(r2), full_scaled.reshape(-1))


@needs_h5py
def test_minc2_out_of_range_modes(tmp_path):
    """DS-09: MINC2 out_of_range='clip' | 'extrapolate' | 'nan' & invalid mode validation."""
    raw = np.array([[[0, 10, 50, 100, 200]]], dtype=np.uint8)
    path = _make_minc2(
        tmp_path / 'oor_minc2.mnc',
        raw,
        valid_range=np.array([10.0, 100.0], dtype=np.float64),
        image_min=0.0,
        image_max=90.0,
    )

    exp_clip = np.array([[[0.0, 0.0, 40.0, 90.0, 90.0]]])
    exp_extrap = np.array([[[-10.0, 0.0, 40.0, 90.0, 190.0]]])
    exp_nan = np.array([[[np.nan, 0.0, 40.0, 90.0, np.nan]]])

    img_clip = load(path)
    assert img_clip.dataobj.out_of_range == 'clip'
    assert_allclose(img_clip.get_fdata(), exp_clip)
    assert_allclose(img_clip.dataobj[0, 0, :], exp_clip[0, 0, :])
    assert_allclose(img_clip.dataobj[0, 0, 0], 0.0)
    assert_allclose(img_clip.dataobj[0, 0, 4], 90.0)

    for img_ext in (
        load(path, out_of_range='extrapolate'),
        Minc2Image.from_filename(path, out_of_range='extrapolate'),
    ):
        assert img_ext.dataobj.out_of_range == 'extrapolate'
        assert_allclose(img_ext.get_fdata(), exp_extrap)
        assert_allclose(img_ext.dataobj[0, 0, :], exp_extrap[0, 0, :])
        assert_allclose(img_ext.dataobj[0, 0, 0], -10.0)
        assert_allclose(img_ext.dataobj[0, 0, 4], 190.0)

    fmap = Minc2Image.filespec_to_file_map(path)
    img_nan = Minc2Image.from_file_map(fmap, out_of_range='nan')
    assert img_nan.dataobj.out_of_range == 'nan'
    arr_nan = img_nan.get_fdata()
    assert np.isnan(arr_nan[0, 0, 0])
    assert np.isnan(arr_nan[0, 0, 4])
    assert_allclose(arr_nan[0, 0, 1:4], exp_nan[0, 0, 1:4])
    assert np.isnan(img_nan.dataobj[0, 0, 0])
    assert np.isnan(img_nan.dataobj[0, 0, 4])
    assert_allclose(img_nan.dataobj[0, 0, 2], 40.0)

    for bad_mode in ('invalid', 'mask', ''):
        with pytest.raises(ValueError, match='out_of_range'):
            Minc2Image.from_filename(path, out_of_range=bad_mode)
        with pytest.raises(ValueError, match='out_of_range'):
            Minc2Image.from_file_map(fmap, out_of_range=bad_mode)
        with pytest.raises(ValueError, match='out_of_range'):
            MincImageArrayProxy(img_clip.dataobj.minc_file, out_of_range=bad_mode)
        with pytest.raises(ValueError, match='out_of_range'):
            img_clip.dataobj.minc_file.get_scaled_data(out_of_range=bad_mode)


@needs_h5py
def test_minc2_proxy_asarray_float32(tmp_path):
    """DS-17: np.asarray(img.dataobj, dtype=np.float32) matches scaled values accurately."""
    for fname in ('small.mnc', 'minc2_1_scale.mnc', 'minc2_4d.mnc', 'minc2-4d-d.mnc'):
        img = Minc2Image.from_filename(pjoin(data_path, fname))
        f64 = np.asarray(img.dataobj, dtype=np.float64)
        f32 = np.asarray(img.dataobj, dtype=np.float32)
        assert f32.dtype == np.float32
        assert_allclose(f32, f64.astype(np.float32), rtol=1e-6, atol=1e-6)
        gf32 = img.get_fdata(dtype=np.float32)
        assert gf32.dtype == np.float32
        assert_allclose(gf32, f64.astype(np.float32), rtol=1e-6, atol=1e-6)

    # Large-offset int32 valid_range avoids float32 catastrophic cancellation
    arr32 = np.array(
        [[[2_000_000_000, 2_000_000_100], [2_002_500_000, 2_005_000_000]]],
        dtype=np.int32,
    )
    p32 = _make_minc2(
        tmp_path / 'i32_large_offset_vr_m2.mnc',
        arr32,
        valid_range=np.array([2_000_000_000.0, 2_005_000_000.0], dtype=np.float64),
        image_min=0.0,
        image_max=100.0,
    )
    img32 = Minc2Image.from_filename(p32)
    f32 = np.asarray(img32.dataobj, dtype=np.float32)
    assert f32.dtype == np.float32
    assert_allclose(
        f32,
        np.array([[[0.0, 0.002], [50.0, 100.0]]], dtype=np.float32),
        rtol=1e-6,
        atol=1e-7,
    )


@needs_h5py
def test_minc2_negative_step_slicing_no_full_read(tmp_path):
    """DS-17: MINC2 negative-step slicing matches full array AND avoids full HDF5 reads."""

    class _SpyDataset:
        """Instance-local wrapper recording HDF5 __getitem__ calls & forbidding full read."""

        def __init__(self, dset):
            self._dset = dset
            self.shape = dset.shape
            self.dtype = dset.dtype
            self.keys = []

        def __getitem__(self, key):
            self.keys.append(key)
            return self._dset[key]

        def __array__(self, dtype=None, copy=None):
            raise AssertionError('Full HDF5 dataset read triggered during negative-step slice')

    # 3D slice-scaled dataset
    arr3 = np.arange(10 * 12 * 14, dtype=np.int16).reshape(10, 12, 14)
    imin3 = np.arange(10, dtype=np.float64) * 5.0
    imax3 = imin3 + 100.0
    p3 = _make_minc2(
        tmp_path / 'neg_step_3d.mnc',
        arr3,
        valid_range=np.array([0.0, float(arr3.max())], dtype=np.float64),
        image_min=imin3,
        image_max=imax3,
        imin_dimorder=np.bytes_(b'zspace'),
        imax_dimorder=np.bytes_(b'zspace'),
    )
    with h5py.File(p3, 'r') as h5f:
        mf = Minc2File(h5f)
        full3 = mf.get_scaled_data()
        spy = _SpyDataset(mf._image)
        mf._image = spy
        prox3 = MincImageArrayProxy(mf)

        slicers_3d = [
            slice(None, None, -1),
            slice(8, 2, -2),
            (slice(8, 2, -2), slice(None, None, -1), slice(1, 10, 2)),
            (None, slice(8, 2, -2), 5, slice(11, 1, -3)),
            (slice(None, None, -1), slice(None, None, -2), slice(None, None, -3)),
            (slice(9, None, -4), 0, slice(13, 5, -2)),
        ]
        for sl in slicers_3d:
            spy.keys.clear()
            got = prox3[sl]
            assert_array_equal(got, full3[sl])
            assert len(spy.keys) == 1
            for item in spy.keys[0]:
                if isinstance(item, slice):
                    assert item.step is None or item.step > 0

        # Targeted bounds check: [8:2:-2, 3, 11:3:-2] only reads [4:9:2, 3, 5:12:2]
        spy.keys.clear()
        got_targeted = prox3[8:2:-2, 3, 11:3:-2]
        assert_array_equal(got_targeted, full3[8:2:-2, 3, 11:3:-2])
        assert spy.keys == [(slice(4, 9, 2), 3, slice(5, 12, 2))]

        # Empty negative-step slice skips HDF5 I/O completely
        spy.keys.clear()
        got_empty = prox3[2:8:-1, :, :]
        assert_array_equal(got_empty, full3[2:8:-1, :, :])
        assert spy.keys == []

    # 4D slice-scaled dataset with negative steps on all axes
    arr4 = np.arange(4 * 8 * 9 * 10, dtype=np.uint8).reshape(4, 8, 9, 10)
    imin4 = np.arange(4 * 8, dtype=np.float64).reshape(4, 8)
    imax4 = imin4 + 255.0
    p4 = _make_minc2(
        tmp_path / 'neg_step_4d.mnc',
        arr4,
        dims=('time', 'zspace', 'yspace', 'xspace'),
        image_min=imin4,
        image_max=imax4,
        imin_dimorder=np.bytes_(b'time,zspace'),
        imax_dimorder=np.bytes_(b'time,zspace'),
    )
    with h5py.File(p4, 'r') as h5f:
        mf4 = Minc2File(h5f)
        full4 = mf4.get_scaled_data()
        spy4 = _SpyDataset(mf4._image)
        mf4._image = spy4
        prox4 = MincImageArrayProxy(mf4)

        for sl4 in (
            (slice(None, None, -1), slice(6, 1, -2), slice(None, None, -1), slice(8, 1, -3)),
            (2, slice(7, 0, -2), slice(2, 8, 2), slice(None, None, -2)),
            (slice(None, None, -2), None, slice(5, 1, -1), 4, slice(9, 2, -2)),
        ):
            spy4.keys.clear()
            assert_array_equal(prox4[sl4], full4[sl4])
            assert len(spy4.keys) == 1
            for item in spy4.keys[0]:
                if isinstance(item, slice):
                    assert item.step is None or item.step > 0


@needs_h5py
def test_minc2_unscaled_and_from_fileobj_edge_cases(tmp_path):
    """Cover Minc2File.get_unscaled_data (scalar, complex, fancy) and Minc2Header.from_fileobj."""
    arr = np.arange(8, dtype=np.uint8).reshape(2, 2, 2)
    p = _make_minc2(tmp_path / 'unsc_u8.mnc', arr, image_min=0.0, image_max=255.0)
    img = Minc2Image.from_filename(p)
    assert int(img.dataobj.minc_file.get_unscaled_data((1, 0, 1))) == int(arr[1, 0, 1])
    with pytest.raises(ValueError, match='fancy indexing'):
        img.dataobj.minc_file.get_unscaled_data((True, slice(None), slice(None)))

    # Complex compound ('real', 'imag') dataset: full array + scalar 0D unscaled read
    cplx_dt = np.dtype([('real', '<f4'), ('imag', '<f4')])
    cplx_raw = np.zeros((2, 2, 2), dtype=cplx_dt)
    cplx_raw['real'] = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    cplx_raw['imag'] = -np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    p_cplx = _make_minc2(
        tmp_path / 'unsc_cplx.mnc',
        cplx_raw,
        volume_class=np.bytes_(b'complex'),
        image_min=None,
        image_max=None,
    )
    img_c = Minc2Image.from_filename(p_cplx)
    full_c = img_c.dataobj.minc_file.get_unscaled_data()
    assert full_c.dtype == np.complex64
    assert_array_equal(full_c.real, cplx_raw['real'])
    assert_array_equal(full_c.imag, cplx_raw['imag'])
    sc_c = img_c.dataobj.minc_file.get_unscaled_data((1, 1, 0))
    assert sc_c == np.complex64(
        complex(float(cplx_raw['real'][1, 1, 0]), float(cplx_raw['imag'][1, 1, 0]))
    )

    # Minc2Header.from_fileobj with non-zero offset stream and invalid bytes cleanup
    raw = Path(p).read_bytes()
    bio_off = BytesIO(b'PREFIX' + raw)
    bio_off.seek(6)
    hdr_off = Minc2Header.from_fileobj(bio_off)
    assert hdr_off.get_data_shape() == (2, 2, 2)
    assert not bio_off.closed

    bad_off = BytesIO(b'PREFIXnot-an-hdf5')
    bad_off.seek(6)
    with pytest.raises(OSError):
        Minc2Header.from_fileobj(bad_off)
    assert not bad_off.closed
