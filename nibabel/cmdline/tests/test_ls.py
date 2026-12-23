# emacs: -*- mode: python-mode; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
#
#   See COPYING file distributed along with the NiBabel package for the
#   copyright and license terms.
#
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
"""Tests for nib-ls (nibabel.cmdline.ls)."""

from os.path import join as pjoin

import numpy as np
import pytest

import nibabel as nib
from nibabel.cmdline.ls import get_opt_parser, main, proc_file
from nibabel.cmdline.utils import table2string
from nibabel.optpkg import optional_package
from nibabel.spatialimages import SpatialHeader, SpatialImage
from nibabel.testing import data_path

_, have_h5py, _ = optional_package('h5py', min_version='3.11')
needs_h5py = pytest.mark.skipif(not have_h5py, reason='h5py >= 3.11 is not installed')


def test_ls_minc1_header_fields_all(capsys):
    for fname, shape_str, zooms_str, dims_str in (
        ('tiny.mnc', '[ 10,  20,  20]', '2.00x2.00x2.00', "('zspace', 'yspace', 'xspace')"),
        (
            'minc1_4d.mnc',
            '[  2,  10,  20,  20]',
            '1.00x2.00x2.00x2.00',
            "('time', 'zspace', 'yspace', 'xspace')",
        ),
    ):
        fpath = pjoin(data_path, fname)
        main(['-H', 'all', fpath])
        out = capsys.readouterr().out
        assert out.count('\n') == 1
        assert fpath in out
        assert 'uint8' in out
        assert shape_str in out
        assert zooms_str in out
        assert dims_str in out
        assert 'native____' in out
        assert '!error' not in out


def test_ls_minc1_header_fields_specific(capsys):
    fpath = pjoin(data_path, 'tiny.mnc')
    main(['-H', 'data_dtype,data_shape,zooms,dim_names,dim_units,spacetype,volume_class', fpath])
    out = capsys.readouterr().out
    assert out.count('\n') == 1
    assert '(10, 20, 20)' in out
    assert '(2.0, 2.0, 2.0)' in out
    assert "('zspace', 'yspace', 'xspace')" in out
    assert "('mm', 'mm', 'mm')" in out
    assert 'native____' in out
    assert 'real___' in out
    assert '!error' not in out

    main(['-H', 'nonexistent_field', fpath])
    out_missing = capsys.readouterr().out
    assert out_missing.count('\n') == 1
    assert '!error' in out_missing


@needs_h5py
def test_ls_minc2_header_fields_all(capsys):
    for fname, dtype_str, shape_str, zooms_str in (
        ('small.mnc', 'int16', '[ 18,  28,  29]', '9.00x8.00x7.00'),
        ('minc2_4d.mnc', 'uint8', '[  2,  10,  20,  20]', '1.00x2.00x2.00x2.00'),
    ):
        fpath = pjoin(data_path, fname)
        main(['-H', 'all', fpath])
        out = capsys.readouterr().out
        assert out.count('\n') == 1
        assert fpath in out
        assert dtype_str in out
        assert shape_str in out
        assert zooms_str in out
        assert '!error' not in out


@needs_h5py
def test_ls_minc2_header_fields_specific(capsys):
    fpath = pjoin(data_path, 'small.mnc')
    main(['-H', 'data_shape,zooms,dim_names,minc_version,spacetype', fpath])
    out = capsys.readouterr().out
    assert out.count('\n') == 1
    assert '(18, 28, 29)' in out
    assert '(9.0, 8.0, 7.0)' in out
    assert "('zspace', 'yspace', 'xspace')" in out
    assert '2.1.10' in out
    assert 'native____' in out
    assert '!error' not in out

    main(['-H', 'nonexistent_field', fpath])
    out_missing = capsys.readouterr().out
    assert '!error' in out_missing


def test_ls_afni_header_fields(capsys):
    fpath = pjoin(data_path, 'example4d+orig.HEAD')
    main(['-H', 'all', fpath])
    out = capsys.readouterr().out
    assert out.count('\n') == 1
    assert fpath in out
    assert '!error' not in out

    main(['-H', 'DATASET_RANK,DELTA', fpath])
    out_sel = capsys.readouterr().out
    assert out_sel.count('\n') == 1
    assert '[3.0, 3.0, 3.0]' in out_sel


def test_ls_mixed_mapping_and_non_mapping(capsys):
    fnames = [
        pjoin(data_path, 'standard.nii.gz'),
        pjoin(data_path, 'tiny.mnc'),
        pjoin(data_path, 'example4d+orig.HEAD'),
    ]
    main(['-H', 'all', *fnames])
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert len(lines) == 3
    for fname, line in zip(fnames, lines):
        assert fname in line


def test_ls_non_mapping_multiline_and_at_prefix(monkeypatch):
    class _CustomHeader(SpatialHeader):
        def __init__(self, data_dtype=np.float32, shape=(2, 3, 4), zooms=(1.0, 2.0, 3.0)):
            super().__init__(data_dtype=data_dtype, shape=shape, zooms=zooms)
            self.info = {'multiline': 'line1\nline2', 'at_value': '@user_tag'}

        def copy(self):
            return _CustomHeader(self._dtype, self._shape, self._zooms)

    class _CustomImage(SpatialImage):
        header_class = _CustomHeader

    img = _CustomImage(np.zeros((2, 3, 4), dtype=np.float32), np.eye(4), header=_CustomHeader())
    monkeypatch.setattr(nib, 'load', lambda _f: img)

    opts, _ = get_opt_parser().parse_args(['-H', 'all'])
    row = proc_file('dummy.img', opts)
    rendered = table2string([row])
    assert rendered.count('\n') == 1
    assert 'line1 line2' in rendered
    assert '@user_tag' in rendered
