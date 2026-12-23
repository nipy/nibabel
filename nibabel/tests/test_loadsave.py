"""Testing loadsave module"""

import pathlib
import shutil
import sys
from os.path import dirname
from os.path import join as pjoin
from tempfile import TemporaryDirectory

import numpy as np

from .. import (
    Minc1Image,
    Minc2Image,
    Nifti1Image,
    Nifti1Pair,
    Nifti2Image,
    Nifti2Pair,
    Spm2AnalyzeImage,
    Spm99AnalyzeImage,
)
from .._compression import HAVE_ZSTD
from ..filebasedimages import ImageFileError
from ..loadsave import _signature_matches_extension, load, read_img_data, save
from ..openers import Opener
from ..optpkg import optional_package
from ..testing import deprecated_to, expires
from ..tmpdirs import InTemporaryDirectory

_, have_scipy, _ = optional_package('scipy')
_, have_h5py, _ = optional_package('h5py', min_version='3.11')

import pytest
from numpy.testing import assert_allclose, assert_almost_equal, assert_array_equal

needs_h5py = pytest.mark.skipif(not have_h5py, reason='h5py >= 3.11 is not installed')

data_path = pjoin(dirname(__file__), 'data')


@expires('5.0.0')
def test_read_img_data():
    fnames_test = [
        'example4d.nii.gz',
        'example_nifti2.nii.gz',
        'minc1_1_scale.mnc',
        'minc1_4d.mnc',
        'test.mgz',
        'tiny.mnc',
    ]
    fnames_test += [pathlib.Path(p) for p in fnames_test]
    for fname in fnames_test:
        fpath = pjoin(data_path, fname)
        if isinstance(fname, pathlib.Path):
            fpath = pathlib.Path(fpath)
        img = load(fpath)
        data = img.get_fdata()
        with deprecated_to('5.0.0'):
            data2 = read_img_data(img)
        assert_array_equal(data, data2)
        # These examples have null scaling - assert prefer=unscaled is the same
        dao = img.dataobj
        if hasattr(dao, 'slope') and hasattr(img.header, 'raw_data_from_fileobj'):
            assert (dao.slope, dao.inter) == (1, 0)
            with deprecated_to('5.0.0'):
                assert_array_equal(read_img_data(img, prefer='unscaled'), data)
        # Assert all caps filename works as well
        with TemporaryDirectory() as tmpdir:
            up_fpath = pjoin(tmpdir, str(fname).upper())
            if isinstance(fname, pathlib.Path):
                up_fpath = pathlib.Path(up_fpath)
            shutil.copyfile(fpath, up_fpath)
            img = load(up_fpath)
            assert_array_equal(img.dataobj, data)
            del img


def test_file_not_found():
    with pytest.raises(FileNotFoundError):
        load('does_not_exist.nii.gz')


@pytest.mark.thread_unsafe
def test_load_empty_image():
    with InTemporaryDirectory():
        open('empty.nii', 'w').close()
        with pytest.raises(ImageFileError) as err:
            load('empty.nii')
    assert str(err.value).startswith('Empty file: ')


@pytest.mark.parametrize('extension', ['.gz', '.bz2', '.zst'])
def test_load_bad_compressed_extension(tmp_path, extension):
    if extension == '.zst' and not HAVE_ZSTD:
        pytest.skip()
    file_path = tmp_path / f'img.nii{extension}'
    file_path.write_bytes(b'bad')
    with pytest.raises(ImageFileError, match=r'.*is not a .* file'):
        load(file_path)


@pytest.mark.parametrize('extension', ['.gz', '.bz2', '.zst'])
def test_load_good_extension_with_bad_data(tmp_path, extension):
    if extension == '.zst' and not HAVE_ZSTD:
        pytest.skip()
    file_path = tmp_path / f'img.nii{extension}'
    with Opener(file_path, 'wb') as fobj:
        fobj.write(b'bad')
    with pytest.raises(ImageFileError, match=r'Cannot work out file type of .*'):
        load(file_path)


def test_signature_matches_extension(tmp_path):
    gz_signature = b'\x1f\x8b'
    good_file = tmp_path / 'good.gz'
    good_file.write_bytes(gz_signature)
    bad_file = tmp_path / 'bad.gz'
    bad_file.write_bytes(b'bad')
    matches, msg = _signature_matches_extension(tmp_path / 'uncompressed.nii')
    assert matches
    assert msg == ''
    matches, msg = _signature_matches_extension(tmp_path / 'missing.gz')
    assert not matches
    assert msg.startswith('Could not read')
    matches, msg = _signature_matches_extension(bad_file)
    assert not matches
    assert 'is not a' in msg
    matches, msg = _signature_matches_extension(good_file)
    assert matches
    assert msg == ''
    matches, msg = _signature_matches_extension(tmp_path / 'missing.nii')
    assert matches
    assert msg == ''


@expires('5.0.0')
@pytest.mark.thread_unsafe
def test_read_img_data_nifti():
    shape = (2, 3, 4)
    data = np.random.normal(size=shape)
    out_dtype = np.dtype(np.int16)
    classes = (Nifti1Pair, Nifti1Image, Nifti2Pair, Nifti2Image)
    if have_scipy:
        classes += (Spm99AnalyzeImage, Spm2AnalyzeImage)
    with InTemporaryDirectory():
        for i, img_class in enumerate(classes):
            img = img_class(data, np.eye(4))
            img.set_data_dtype(out_dtype)
            # No filemap => error
            with deprecated_to('5.0.0'), pytest.raises(ImageFileError):
                read_img_data(img)
            # Make a filemap
            froot = f'an_image_{i}'
            img.file_map = img.filespec_to_file_map(froot)
            # Trying to read from this filemap will generate an error because
            # we are going to read from files that do not exist
            with deprecated_to('5.0.0'), pytest.raises(OSError):
                read_img_data(img)
            img.to_file_map()
            # Load - now the scaling and offset correctly applied
            img_fname = img.file_map['image'].filename
            img_back = load(img_fname)
            data_back = img_back.get_fdata()
            with deprecated_to('5.0.0'):
                assert_array_equal(data_back, read_img_data(img_back))
            # This is the same as if we loaded the image and header separately
            hdr_fname = img.file_map['header'].filename if 'header' in img.file_map else img_fname
            with open(hdr_fname, 'rb') as fobj:
                hdr_back = img_back.header_class.from_fileobj(fobj)
            with open(img_fname, 'rb') as fobj:
                scaled_back = hdr_back.data_from_fileobj(fobj)
            assert_array_equal(data_back, scaled_back)
            # Unscaled is the same as returned from raw_data_from_fileobj
            with open(img_fname, 'rb') as fobj:
                unscaled_back = hdr_back.raw_data_from_fileobj(fobj)
            with deprecated_to('5.0.0'):
                assert_array_equal(unscaled_back, read_img_data(img_back, prefer='unscaled'))
            # If we futz with the scaling in the header, the result changes
            with deprecated_to('5.0.0'):
                assert_array_equal(data_back, read_img_data(img_back))
            has_inter = hdr_back.has_data_intercept
            old_slope = hdr_back['scl_slope']
            old_inter = hdr_back['scl_inter'] if has_inter else 0
            est_unscaled = (data_back - old_inter) / old_slope
            with deprecated_to('5.0.0'):
                actual_unscaled = read_img_data(img_back, prefer='unscaled')
            assert_almost_equal(est_unscaled, actual_unscaled)
            img_back.header['scl_slope'] = 2.1
            if has_inter:
                new_inter = 3.14
                img_back.header['scl_inter'] = 3.14
            else:
                new_inter = 0
            # scaled scaling comes from new parameters in header
            with deprecated_to('5.0.0'):
                assert np.allclose(actual_unscaled * 2.1 + new_inter, read_img_data(img_back))
            # Unscaled array didn't change
            with deprecated_to('5.0.0'):
                assert_array_equal(actual_unscaled, read_img_data(img_back, prefer='unscaled'))
            # Check the offset too
            img.header.set_data_offset(1024)
            # Delete arrays still pointing to file, so Windows can reuse
            del actual_unscaled, unscaled_back
            img.to_file_map()
            # Write an integer of zeros after
            with open(img_fname, 'ab') as fobj:
                fobj.write(b'\x00\x00')
            img_back = load(img_fname)
            data_back = img_back.get_fdata()
            with deprecated_to('5.0.0'):
                assert_array_equal(data_back, read_img_data(img_back))
            img_back.header.set_data_offset(1026)
            # Check we pick up new offset
            exp_offset = np.zeros((data.size,), data.dtype) + old_inter
            exp_offset[:-1] = np.ravel(data_back, order='F')[1:]
            exp_offset = np.reshape(exp_offset, shape, order='F')
            with deprecated_to('5.0.0'):
                assert_array_equal(exp_offset, read_img_data(img_back))
            # Delete stuff that might hold onto file references
            del img, img_back, data_back


@pytest.mark.parametrize('ext', ['.mnc', '.mnc.gz', '.mnc.bz2', '.mnc.zst'])
def test_save_minc1_dispatch(tmp_path, ext):
    """nib.save writes Minc1Image directly to .mnc and compressed .mnc.* with or without h5py."""
    if ext == '.mnc.zst' and not HAVE_ZSTD:
        pytest.skip('zstandard is not installed')

    aff = np.array(
        [
            [1.5, 0.0, 0.0, -6.0],
            [0.0, 2.0, 0.0, -8.0],
            [0.0, 0.0, 2.5, -10.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    arr3d = np.arange(2 * 3 * 4, dtype=np.float32).reshape((2, 3, 4)) * 0.5
    sources = [
        ('minc1_mem', Minc1Image(arr3d, aff)),
        ('minc1_3d', Minc1Image.from_filename(pjoin(data_path, 'tiny.mnc'))),
        ('minc1_4d', Minc1Image.from_filename(pjoin(data_path, 'minc1_4d.mnc'))),
    ]

    for label, src_img in sources:
        out_path = tmp_path / f'{label}{ext}'
        save(src_img, out_path)
        assert out_path.exists()
        rt = load(out_path)
        assert type(rt) is Minc1Image
        assert rt.shape == src_img.shape
        assert_allclose(rt.affine, src_img.affine, rtol=1e-12, atol=1e-12)
        assert_allclose(rt.get_fdata(), src_img.get_fdata(), rtol=1e-6, atol=1e-6)
        if src_img.header.dim_names is not None:
            assert rt.header.dim_names == src_img.header.dim_names
            assert_allclose(rt.header.get_zooms(), src_img.header.get_zooms(), rtol=1e-12)
            assert set(src_img.header.info.keys()).issubset(set(rt.header.info.keys()))

    # Verify string paths and dtype kwarg forwarding work cleanly
    str_out = str(tmp_path / f'str_dtype{ext}')
    save(Minc1Image(arr3d, aff), str_out, dtype=np.float64)
    rt_f64 = load(str_out)
    assert type(rt_f64) is Minc1Image
    assert rt_f64.get_data_dtype() == np.dtype(np.float64)
    assert_array_equal(rt_f64.get_fdata(), arr3d.astype(np.float64))


@needs_h5py
@pytest.mark.parametrize('ext', ['.mnc', '.mnc2', '.mnc.gz', '.mnc.bz2', '.mnc.zst'])
def test_save_minc2_dispatch(tmp_path, ext):
    """nib.save dispatches .mnc/.mnc2/compressed outputs preserving Minc1 vs Minc2 preference."""
    if ext == '.mnc.zst' and not HAVE_ZSTD:
        pytest.skip('zstandard is not installed')

    aff = np.array(
        [
            [1.5, 0.0, 0.0, -6.0],
            [0.0, 2.0, 0.0, -8.0],
            [0.0, 0.0, 2.5, -10.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    arr3d = np.arange(2 * 3 * 4, dtype=np.float32).reshape((2, 3, 4)) * 0.5
    arr4d = np.arange(2 * 3 * 4 * 5, dtype=np.int16).reshape((2, 3, 4, 5))

    sources = [
        ('minc2_mem', Minc2Image(arr3d, aff), Minc2Image),
        ('minc2_disk', Minc2Image.from_filename(pjoin(data_path, 'small.mnc')), Minc2Image),
        ('nifti_3d', Nifti1Image(arr3d, aff), Minc2Image),
        ('nifti_4d', Nifti1Image(arr4d, aff), Minc2Image),
        (
            'minc1_3d',
            Minc1Image.from_filename(pjoin(data_path, 'tiny.mnc')),
            Minc2Image if ext == '.mnc2' else Minc1Image,
        ),
        (
            'minc1_4d',
            Minc1Image.from_filename(pjoin(data_path, 'minc1_4d.mnc')),
            Minc2Image if ext == '.mnc2' else Minc1Image,
        ),
    ]

    for label, src_img, expected_cls in sources:
        out_path = tmp_path / f'{label}{ext}'
        save(src_img, out_path)
        assert out_path.exists()
        rt = load(out_path)
        assert type(rt) is expected_cls
        assert rt.shape == src_img.shape
        assert_allclose(rt.affine, src_img.affine, rtol=1e-12, atol=1e-12)
        assert_allclose(rt.get_fdata(), src_img.get_fdata(), rtol=1e-6, atol=1e-6)
        if type(src_img) is Minc1Image:
            assert rt.header.dim_names == src_img.header.dim_names
            assert_allclose(rt.header.get_zooms(), src_img.header.get_zooms(), rtol=1e-12)
            if expected_cls is Minc2Image:
                assert rt.header.info == src_img.header.info

    # Verify string paths and dtype kwarg forwarding work cleanly
    str_out = str(tmp_path / f'str_dtype{ext}')
    save(Nifti1Image(arr3d, aff), str_out, dtype=np.float64)
    rt_f64 = load(str_out)
    assert type(rt_f64) is Minc2Image
    assert rt_f64.get_data_dtype() == np.dtype(np.float64)
    assert_array_equal(rt_f64.get_fdata(), arr3d.astype(np.float64))


@pytest.mark.thread_unsafe
def test_save_minc_graceful_error_without_h5py(tmp_path, monkeypatch):
    """When Minc2Image.rw is False / h5py is absent, .mnc falls back to Minc1Image & .mnc2 errors."""
    monkeypatch.setattr(Minc2Image, 'rw', False)
    monkeypatch.setitem(sys.modules, 'h5py', None)

    arr = np.arange(24, dtype=np.float32).reshape((2, 3, 4))
    aff = np.diag([1.5, 2.0, 2.5, 1.0])
    nifti_img = Nifti1Image(arr, aff)
    minc1_img = Minc1Image.from_filename(pjoin(data_path, 'tiny.mnc'))
    minc2_img = Minc2Image(arr, aff)

    # .mnc and .mnc.gz write valid Minc1Image for Minc1, Nifti1 (auto fallback), and Minc2
    for ext in ('.mnc', '.mnc.gz'):
        for name, img in (('nifti', nifti_img), ('minc1', minc1_img), ('minc2', minc2_img)):
            out_mnc = tmp_path / f'{name}{ext}'
            save(img, out_mnc)
            assert out_mnc.exists()
            rt = load(out_mnc)
            assert type(rt) is Minc1Image
            assert rt.shape == img.shape
            assert_allclose(rt.affine, img.affine, rtol=1e-12, atol=1e-12)
            assert_allclose(rt.get_fdata(), img.get_fdata(), rtol=1e-6, atol=1e-6)

    # .mnc2 matches only Minc2Image -> helpful ImportError mentioning nibabel[minc2]
    for name, img in (('nifti', nifti_img), ('minc1', minc1_img), ('minc2', minc2_img)):
        out_mnc2 = tmp_path / f'{name}.mnc2'
        with pytest.raises(ImportError, match=r'nibabel\[minc2\]'):
            save(img, out_mnc2)
        assert not out_mnc2.exists()


def test_save_minc_real_no_h5py_env(tmp_path):
    """Verify real-env .mnc/.mnc.gz/.mnc2 save dispatch with and without h5py."""
    assert Minc1Image.rw is True
    assert Minc2Image.rw is have_h5py

    arr = np.arange(24, dtype=np.float32).reshape((2, 3, 4))
    aff = np.eye(4)
    nifti_img = Nifti1Image(arr, aff)
    minc1_img = Minc1Image.from_filename(pjoin(data_path, 'tiny.mnc'))

    # Minc1Image -> .mnc and .mnc.gz ALWAYS write Minc1Image (with or without h5py)
    for ext in ('.mnc', '.mnc.gz'):
        out_m1 = tmp_path / f'minc1_direct{ext}'
        save(minc1_img, out_m1)
        rt_m1 = load(out_m1)
        assert type(rt_m1) is Minc1Image
        assert_allclose(rt_m1.get_fdata(), minc1_img.get_fdata(), rtol=1e-6, atol=1e-6)

    # Nifti1Image -> .mnc prefers Minc2Image with h5py, falls back to Minc1Image without h5py
    out_mnc = tmp_path / 'nifti_dispatch.mnc'
    save(nifti_img, out_mnc)
    rt_nii = load(out_mnc)
    expected_cls = Minc2Image if have_h5py else Minc1Image
    assert type(rt_nii) is expected_cls
    assert_allclose(rt_nii.affine, aff, rtol=1e-12, atol=1e-12)
    assert_allclose(rt_nii.get_fdata(), arr.astype(np.float64), rtol=1e-12, atol=1e-12)

    if not have_h5py:
        out_mnc_gz = tmp_path / 'nifti_dispatch.mnc.gz'
        save(nifti_img, out_mnc_gz)
        rt_gz = load(out_mnc_gz)
        assert type(rt_gz) is Minc1Image
        assert_allclose(rt_gz.get_fdata(), arr.astype(np.float64), rtol=1e-12, atol=1e-12)

        out_mnc2 = tmp_path / 'no_h5py.mnc2'
        with pytest.raises(ImportError, match=r'nibabel\[minc2\]'):
            save(nifti_img, out_mnc2)
        assert not out_mnc2.exists()
