# emacs: -*- mode: python-mode; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
#
#   See COPYING file distributed along with the NiBabel package for the
#   copyright and license terms.
#
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
"""Tests for nib-diff (nibabel.cmdline.diff) on mapping and non-mapping headers."""

from io import StringIO
from os.path import join as pjoin

import numpy as np
import pytest

import nibabel as nib
from nibabel.cmdline.diff import (
    _header_as_mapping,
    are_values_different,
    diff,
    display_diff,
    get_headers_diff,
    main,
)
from nibabel.filebasedimages import FileBasedHeader
from nibabel.minc1 import Minc1Header
from nibabel.minc2 import Minc2Header
from nibabel.optpkg import optional_package
from nibabel.parrec import PARRECHeader
from nibabel.spatialimages import SpatialHeader
from nibabel.testing import data_path

_, have_h5py, _ = optional_package('h5py', min_version='3.11')
needs_h5py = pytest.mark.skipif(not have_h5py, reason='h5py >= 3.11 is not installed')


def test_header_as_mapping_types():
    # Mapping headers and plain dicts are returned unchanged
    nii_hdr = nib.load(pjoin(data_path, 'standard.nii.gz')).header
    assert _header_as_mapping(nii_hdr) is nii_hdr
    plain = {'a': 1}
    assert _header_as_mapping(plain) is plain

    # Minc1Header -> ordered dict with spatial & MINC metadata fields
    m1_hdr = nib.load(pjoin(data_path, 'tiny.mnc')).header
    m1_map = _header_as_mapping(m1_hdr)
    assert isinstance(m1_map, dict)
    assert m1_map['data_dtype'] == np.dtype('uint8')
    assert m1_map['data_shape'] == (10, 20, 20)
    assert m1_map['zooms'] == (2.0, 2.0, 2.0)
    assert m1_map['dim_names'] == ('zspace', 'yspace', 'xspace')
    assert m1_map['dim_units'] == ('mm', 'mm', 'mm')
    assert m1_map['spacetype'] == 'native____'
    assert m1_map['volume_class'] == 'real___'
    assert m1_map['affine'].shape == (4, 4)
    assert 'xspace' in m1_map['dimensions']
    assert 'history' in m1_map['global_attrs']
    assert 'study' in m1_map['info']
    assert m1_map['labels'] is None

    # AFNIHeader -> includes AFNI info keys
    afni_hdr = nib.load(pjoin(data_path, 'example4d+orig.HEAD')).header
    afni_map = _header_as_mapping(afni_hdr)
    assert 'DELTA' in afni_map
    assert afni_map['data_shape'] == afni_hdr.get_data_shape()

    # PARRECHeader -> includes general_info keys
    with open(pjoin(data_path, 'T1.PAR')) as fobj:
        par_hdr = PARRECHeader.from_fileobj(fobj)
    par_map = _header_as_mapping(par_hdr)
    assert 'patient_name' in par_map
    assert par_map['data_shape'] == par_hdr.get_data_shape()

    # Generic SpatialHeader
    sh = SpatialHeader(data_dtype=np.int16, shape=(3, 4, 5), zooms=(1.0, 2.0, 3.0))
    sh_map = _header_as_mapping(sh)
    assert sh_map['data_dtype'] == np.dtype('int16')
    assert sh_map['data_shape'] == (3, 4, 5)
    assert sh_map['zooms'] == (1.0, 2.0, 3.0)

    # Minimal FileBasedHeader without spatial methods
    assert _header_as_mapping(FileBasedHeader()) == {}


def test_are_values_different_nested_containers():
    d1 = {'xspace': {'step': 2.0, 'direction_cosines': np.array([1.0, 0.0, 0.0])}}
    d2 = {'xspace': {'step': 2.0, 'direction_cosines': np.array([1.0, 0.0, 0.0])}}
    d3 = {'xspace': {'step': 2.0, 'direction_cosines': np.array([0.0, 1.0, 0.0])}}
    d4 = {'yspace': {'step': 2.0, 'direction_cosines': np.array([1.0, 0.0, 0.0])}}

    assert not are_values_different(d1, d2)
    assert are_values_different(d1, d3)
    assert are_values_different(d1, d4)

    assert not are_values_different((1.0, 2.0), (1.0, 2.0))
    assert are_values_different((1.0, 2.0), (1, 2))
    assert are_values_different((1.0, 2.0), (1.0, 2.0, 3.0))
    assert not are_values_different([np.array([1, 2])], [np.array([1, 2])])
    assert are_values_different([np.array([1, 2])], [np.array([1, 3])])
    assert not are_values_different(float('nan'), float('nan'))
    assert are_values_different(float('nan'), 0.0)


def test_diff_minc1_identical():
    fname = pjoin(data_path, 'tiny.mnc')
    assert diff([fname, fname]) == {}

    out = StringIO()
    with pytest.raises(SystemExit) as excinfo:
        main([fname, fname], out=out)
    assert excinfo.value.code == 0
    assert out.getvalue() == 'These files are identical.\n'


def test_diff_minc1_different():
    f1 = pjoin(data_path, 'tiny.mnc')
    f2 = pjoin(data_path, 'minc1_4d.mnc')
    res = diff([f1, f2])
    assert 'data_shape' in res
    assert res['data_shape'] == [(10, 20, 20), (2, 10, 20, 20)]
    assert 'zooms' in res
    assert 'dim_names' in res
    assert res['dim_names'] == [
        ('zspace', 'yspace', 'xspace'),
        ('time', 'zspace', 'yspace', 'xspace'),
    ]
    assert 'dim_units' in res
    assert 'minc_version' in res
    assert 'dimensions' in res
    assert 'DATA(md5)' in res
    assert 'DATA(diff 1:)' in res

    out = StringIO()
    with pytest.raises(SystemExit) as excinfo:
        main([f1, f2], out=out)
    assert excinfo.value.code == 1
    rendered = out.getvalue()
    assert rendered.startswith('These files are different.\n')
    assert 'data_shape' in rendered
    assert 'DATA(md5)' in rendered

    # Specific -H fields
    sel = diff([f1, f2], header_fields='data_shape,zooms')
    assert 'data_shape' in sel
    assert 'zooms' in sel
    assert 'affine' not in sel


@needs_h5py
def test_diff_minc2_identical_and_different():
    f_small = pjoin(data_path, 'small.mnc')
    f_4d = pjoin(data_path, 'minc2_4d.mnc')

    assert diff([f_small, f_small]) == {}
    out_same = StringIO()
    with pytest.raises(SystemExit) as excinfo:
        main([f_small, f_small], out=out_same)
    assert excinfo.value.code == 0
    assert out_same.getvalue() == 'These files are identical.\n'

    res = diff([f_small, f_4d])
    assert 'data_dtype' in res
    assert 'data_shape' in res
    assert 'zooms' in res
    assert 'DATA(md5)' in res

    out_diff = StringIO()
    with pytest.raises(SystemExit) as excinfo:
        main([f_small, f_4d], out=out_diff)
    assert excinfo.value.code == 1
    assert 'These files are different.' in out_diff.getvalue()

    # Cross-format MINC1 vs MINC2 comparison
    f_m1_4d = pjoin(data_path, 'minc1_4d.mnc')
    cross = diff([f_m1_4d, f_4d], header_fields='data_dtype,data_shape,zooms,dim_names,spacetype')
    assert 'data_dtype' not in cross
    assert 'data_shape' not in cross
    assert 'zooms' not in cross
    assert 'dim_names' not in cross
    assert 'spacetype' not in cross

    cross_all = diff([f_m1_4d, f_4d])
    assert 'ident' in cross_all
    assert 'dim_names' not in cross_all


def test_diff_minc_metadata_only_differences():
    h1 = Minc1Header(
        data_dtype=np.uint8,
        shape=(4, 5, 6),
        zooms=(1.0, 1.0, 1.0),
        dim_names=('zspace', 'yspace', 'xspace'),
        global_attrs={'history': 'run 1'},
        info={'patient': {'full_name': 'Alice'}},
    )
    h2 = Minc1Header(
        data_dtype=np.uint8,
        shape=(4, 5, 6),
        zooms=(1.0, 1.0, 1.0),
        dim_names=('zspace', 'yspace', 'xspace'),
        global_attrs={'history': 'run 2'},
        info={'patient': {'full_name': 'Bob'}},
    )
    assert get_headers_diff([h1, h1]) == {}
    md_diff = get_headers_diff([h1, h2])
    assert 'history' in md_diff
    assert 'global_attrs' in md_diff
    assert 'info' in md_diff
    assert 'data_shape' not in md_diff

    l1 = Minc2Header(
        data_dtype=np.uint8,
        shape=(4, 5, 6),
        zooms=(1.0, 1.0, 1.0),
        global_attrs={'class': 'label__'},
        labels={0: 'bg', 1: 'gm'},
    )
    l2 = Minc2Header(
        data_dtype=np.uint8,
        shape=(4, 5, 6),
        zooms=(1.0, 1.0, 1.0),
        global_attrs={'class': 'label__'},
        labels={0: 'bg', 1: 'wm'},
    )
    assert get_headers_diff([l1, l1]) == {}
    lbl_diff = get_headers_diff([l1, l2])
    assert lbl_diff['labels'] == [{0: 'bg', 1: 'gm'}, {0: 'bg', 1: 'wm'}]


def test_diff_afni_and_parrec_headers():
    afni_1 = pjoin(data_path, 'example4d+orig.HEAD')
    afni_2 = pjoin(data_path, 'scaled+tlrc.HEAD')
    h1 = nib.load(afni_1).header
    h2 = nib.load(afni_2).header
    assert get_headers_diff([h1, h1]) == {}
    afni_diff = get_headers_diff([h1, h2])
    assert 'data_shape' in afni_diff
    assert 'DELTA' in afni_diff
    assert display_diff([afni_1, afni_2], afni_diff).startswith('These files are different.\n')

    with open(pjoin(data_path, 'T1.PAR')) as f1, open(pjoin(data_path, 'DTI.PAR')) as f2:
        p1 = PARRECHeader.from_fileobj(f1)
        p2 = PARRECHeader.from_fileobj(f2)
    assert get_headers_diff([p1, p1]) == {}
    par_diff = get_headers_diff([p1, p2])
    assert 'data_shape' in par_diff or 'protocol_name' in par_diff


def test_diff_spatial_headers_and_mixed_formats():
    s1 = SpatialHeader(data_dtype=np.float32, shape=(2, 3, 4), zooms=(1.0, 1.0, 1.0))
    s2 = SpatialHeader(data_dtype=np.float32, shape=(2, 3, 5), zooms=(1.0, 1.0, 2.0))
    assert get_headers_diff([s1, s1]) == {}
    s_diff = get_headers_diff([s1, s2])
    assert s_diff['data_shape'] == [(2, 3, 4), (2, 3, 5)]
    assert s_diff['zooms'] == [(1.0, 1.0, 1.0), (1.0, 1.0, 2.0)]

    # Mixed mapping (NIfTI) + non-mapping (MINC1) headers
    nii_hdr = nib.load(pjoin(data_path, 'standard.nii.gz')).header
    m1_hdr = nib.load(pjoin(data_path, 'tiny.mnc')).header
    mixed = get_headers_diff([nii_hdr, m1_hdr])
    assert 'dim' in mixed
    assert 'data_shape' in mixed

    # List/tuple length & element differences, NaN vs float, and mapping without .get()
    assert are_values_different([1, 2], [1, 2, 3])
    assert are_values_different([1, 2], [1, 3])
    assert not are_values_different([1, 2], [1, 2])
    assert are_values_different(float('nan'), 1.0)
    assert not are_values_different(float('nan'), float('nan'))

    class _IndexOnlyHeader:
        def __init__(self, data):
            self._data = data

        def keys(self):
            return self._data.keys()

        def __getitem__(self, key):
            return self._data[key]

    h_a = _IndexOnlyHeader({'a': 1, 'b': 2})
    h_b = _IndexOnlyHeader({'a': 1})
    assert get_headers_diff([h_a, h_b], names=['a', 'b']) == {'b': [2, None]}
