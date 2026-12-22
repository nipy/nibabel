# emacs: -*- mode: python-mode; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
#
#   See COPYING file distributed along with the NiBabel package for the
#   copyright and license terms.
#
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
"""Read MINC2 format images"""

from __future__ import annotations

import io
import os
import warnings
from threading import RLock

import numpy as np

from ._compression import COMPRESSION_ERRORS
from .fileholders import FileHolder, FileHolderError
from .filename_parser import _stringify_path, splitext_addext
from .fileslice import canonical_slicers
from .minc1 import (
    Minc1File,
    Minc1Image,
    MincError,
    MincHeader,
    _decode_attr,
    _extract_valid_range,
    _has_scalar_bool,
    _is_empty_sliceobj,
    _is_spatial_dim,
    _validate_open_params,
    _validate_spacing,
)
from .openers import ImageOpener
from .optpkg import optional_package

# Match libminc default 10 MiB HDF5 raw data chunk cache
_HDF5_RDCC_NBYTES = 10 * 1024 * 1024


def _import_h5py():
    """Lazily import ``h5py`` (>= 3.11) on demand."""
    h5py, have_h5py, _ = optional_package(
        'h5py',
        trip_msg=(
            'MINC2 support requires h5py >= 3.11 (install with `pip install nibabel[minc2]`)'
        ),
        min_version='3.11',
    )
    if not have_h5py:
        raise ImportError(h5py._msg)
    return h5py


class Hdf5Bunch:
    """Make object for accessing attributes of variable"""

    def __init__(self, var):
        for name, value in var.attrs.items():
            if not (name.startswith('__') and name.endswith('__')):
                setattr(self, name, value)


class Minc2File(Minc1File):
    """Class to wrap MINC2 format file

    Although it has some of the same methods as a ``Header``, we use
    this only when reading a MINC2 file, to pull out useful header
    information, and for the method of reading the data out
    """

    def __init__(
        self,
        mincfile,
        *,
        _filename=None,
        _owns_file=False,
        _keep_file_open=True,
        _buf=None,
        _is_compressed=False,
        _pos=0,
    ):
        self._lock = RLock()
        self._mincfile = mincfile
        self._filename = _filename
        self._owns_file = _owns_file
        self._keep_file_open = _keep_file_open
        self._buf = _buf
        self._is_compressed = _is_compressed
        self._pos = _pos
        self._closed = False
        self._image = None
        self._image_max = None
        self._image_min = None
        try:
            if not hasattr(mincfile, '__contains__') or 'minc-2.0' not in mincfile:
                raise MincError("HDF5 file does not contain a 'minc-2.0' group")
            minc_part = mincfile['minc-2.0']
            try:
                image_grp = minc_part['image']['0']
                self._image = image_grp['image']
            except (KeyError, TypeError, AttributeError) as err:
                raise MincError(
                    "MINC2 file does not contain '/minc-2.0/image/0/image' dataset"
                ) from err

            raw_class = minc_part.attrs.get('class')
            self._volume_class = _decode_attr(raw_class) if raw_class is not None else 'real___'

            raw_complete = self._image.attrs.get('complete')
            if raw_complete is not None and _decode_attr(raw_complete) == 'false':
                warnings.warn('MINC image marked incomplete (complete=false)')

            self._shape = tuple(self._image.shape)
            self._raw_dtype = self._image.dtype
            self._dtype = self._resolve_data_dtype(self._raw_dtype)

            self._dim_names = self._get_dimensions(self._image)
            if len(self._dim_names) != len(self._shape):
                raise MincError(
                    f'Missing or invalid dimorder attribute on MINC2 image: '
                    f'got {len(self._dim_names)} dimensions for shape {self._shape}'
                )

            dimensions = minc_part.get('dimensions')
            self._dims = [
                Hdf5Bunch(dimensions[s]) if (dimensions is not None and s in dimensions) else None
                for s in self._dim_names
            ]
            self._spatial_dims = [
                name
                for name, dim in zip(self._dim_names, self._dims)
                if _is_spatial_dim(name, dim)
            ]
            spatial_set = set(self._spatial_dims)
            for name, dim in zip(self._dim_names, self._dims):
                _validate_spacing(dim, is_spatial=(name in spatial_set))

            # Cache valid_range / valid_min / valid_max attributes
            self._raw_valid_range = self._image.attrs.get('valid_range')
            self._raw_valid_min = self._image.attrs.get('valid_min')
            self._raw_valid_max = self._image.attrs.get('valid_max')

            # Cache optional image-min / image-max datasets
            imax_ds = image_grp.get('image-max')
            imin_ds = image_grp.get('image-min')
            self._image_max = imax_ds
            self._image_min = imin_ds
            if imax_ds is not None:
                self._imax_dims = self._get_dimensions(imax_ds)
                self._image_max_arr = np.asarray(imax_ds[()], dtype=np.float64)
            else:
                self._imax_dims = ()
                self._image_max_arr = None
            if imin_ds is not None:
                self._imin_dims = self._get_dimensions(imin_ds)
                self._image_min_arr = np.asarray(imin_ds[()], dtype=np.float64)
            else:
                self._imin_dims = ()
                self._image_min_arr = None
        except Exception:
            self.close()
            raise

        if self._owns_file and not self._keep_file_open and self._filename is not None:
            self._mincfile.close()
            self._mincfile = None
            self._image = None
            self._image_max = None
            self._image_min = None

    @staticmethod
    def _resolve_data_dtype(raw_dtype):
        if raw_dtype.names == ('real', 'imag'):
            r_dt = raw_dtype.fields['real'][0]
            i_dt = raw_dtype.fields['imag'][0]
            if r_dt.kind == 'f' and i_dt.kind == 'f' and r_dt.itemsize == i_dt.itemsize:
                if r_dt.itemsize == 4:
                    return np.dtype(np.complex64)
                if r_dt.itemsize == 8:
                    return np.dtype(np.complex128)
        return raw_dtype

    def close(self):
        """Close the underlying HDF5 file if owned by this instance."""
        with self._lock:
            self._closed = True
            if self._owns_file and self._mincfile is not None:
                try:
                    if self._mincfile.id.valid:
                        self._mincfile.close()
                except Exception:
                    pass
            self._mincfile = None
            self._image = None
            self._image_max = None
            self._image_min = None
            if self._buf is not None:
                try:
                    self._buf.close()
                except Exception:
                    pass
                self._buf = None

    def __del__(self):
        mincfile = getattr(self, '_mincfile', None)
        if getattr(self, '_owns_file', False) and mincfile is not None:
            try:
                if mincfile.id.valid:
                    mincfile.close()
            except Exception:
                pass
        self._mincfile = None
        self._image = None
        self._image_max = None
        self._image_min = None
        buf = getattr(self, '_buf', None)
        if buf is not None:
            try:
                buf.close()
            except Exception:
                pass
            self._buf = None

    def _reopen_persistent(self):
        h5py = _import_h5py()
        if self._is_compressed or self._pos != 0:
            with ImageOpener(self._filename, 'rb') as fobj:
                if self._pos != 0:
                    fobj.seek(self._pos)
                buf = io.BytesIO(fobj.read())
            self._buf = buf
            self._mincfile = h5py.File(buf, 'r', rdcc_nbytes=_HDF5_RDCC_NBYTES)
        else:
            self._mincfile = h5py.File(self._filename, 'r', rdcc_nbytes=_HDF5_RDCC_NBYTES)
        image_grp = self._mincfile['minc-2.0']['image']['0']
        self._image = image_grp['image']
        self._image_max = image_grp.get('image-max')
        self._image_min = image_grp.get('image-min')

    def __getstate__(self):
        if self._filename is None:
            raise TypeError(
                f'Cannot pickle {self.__class__.__name__} without an associated filename'
            )
        state = self.__dict__.copy()
        state.pop('_lock', None)
        state['_mincfile'] = None
        state['_image'] = None
        state['_image_max'] = None
        state['_image_min'] = None
        state['_buf'] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = RLock()
        self._owns_file = True
        if self._keep_file_open and not getattr(self, '_closed', False):
            self._reopen_persistent()

    def _get_dimensions(self, var):
        # Dimensions for a particular variable
        # Differs for MINC1 and MINC2 - see:
        # https://en.wikibooks.org/wiki/MINC/Reference/MINC2.0_File_Format_Reference#Associating_HDF5_dataspaces_with_MINC_dimensions
        try:
            raw_dimorder = var.attrs['dimorder']
        except KeyError:  # No specified dimensions
            return ()
        dimorder = _decode_attr(raw_dimorder)
        if not dimorder:
            return ()
        # The dimension name list must contain only as many entries
        # as the variable has dimensions. This reduces errors when an
        # unnecessary dimorder attribute is left behind.
        dims = tuple(d.strip() for d in dimorder.split(',') if d.strip())
        return dims[: len(var.shape)]

    def get_data_dtype(self):
        return self._dtype

    def get_data_shape(self):
        return self._shape

    def _get_valid_range(self):
        """Return valid range for image data

        The valid range can come from the image 'valid_range' or
        'valid_min'/'valid_max', or failing that, from the data type range
        """
        return _extract_valid_range(
            self._raw_valid_range,
            self._raw_valid_min,
            self._raw_valid_max,
            self._raw_dtype,
            is_netcdf=False,
        )

    def _get_scalar(self, var):
        """Get scalar value from HDF5 scalar"""
        return float(np.asarray(var[()], dtype=np.float64).item())

    def _get_array(self, var):
        """Get array from HDF5 array"""
        return np.asarray(var[()], dtype=np.float64)

    def _get_scale_info(self):
        if self._image_min_arr is None or self._image_max_arr is None:
            return None
        return (
            self._image_min_arr,
            self._imin_dims,
            self._image_max_arr,
            self._imax_dims,
        )

    def _needs_array_scaling(self):
        if self._volume_class in ('integer', 'label__', 'complex', 'array__'):
            return False
        if self._raw_dtype.names is not None or np.issubdtype(self._raw_dtype, np.inexact):
            return False
        if self._image_min_arr is None or self._image_max_arr is None:
            return False

        def _is_array_scale(arr, dims):
            if len(dims) > 0:
                return True
            if arr.ndim == 0:
                return False
            return not (
                arr.ndim == 1
                and arr.shape == (1,)
                and (len(self._shape) == 0 or self._shape[0] != 1)
            )

        return _is_array_scale(self._image_min_arr, self._imin_dims) or _is_array_scale(
            self._image_max_arr, self._imax_dims
        )

    @staticmethod
    def _slice_h5_dataset(dset, sliceobj, is_empty):
        if is_empty:
            return np.asanyarray(dset)
        try:
            return dset[sliceobj]
        except (ValueError, TypeError):
            return np.asanyarray(dset)[sliceobj]

    def _read_raw_slice(self, sliceobj, is_empty):
        with self._lock:
            if self._closed:
                raise MincError('MINC2 file has been closed')
            if self._mincfile is not None:
                if not self._mincfile.id.valid:
                    raise MincError('MINC2 file has been closed')
                return self._slice_h5_dataset(self._image, sliceobj, is_empty)
            if self._filename is None:
                raise MincError('MINC2 file has been closed')
            h5py = _import_h5py()
            with h5py.File(self._filename, 'r', rdcc_nbytes=_HDF5_RDCC_NBYTES) as h5f:
                dset = h5f['minc-2.0']['image']['0']['image']
                return self._slice_h5_dataset(dset, sliceobj, is_empty)

    def get_scaled_data(self, sliceobj=()):
        """Return scaled data for slice definition `sliceobj`

        Parameters
        ----------
        sliceobj : tuple, optional
            slice definition. If not specified, return whole array

        Returns
        -------
        scaled_arr : array
            array from minc file with scaling applied
        """
        is_empty = _is_empty_sliceobj(sliceobj)
        if not is_empty:
            if _has_scalar_bool(sliceobj):
                raise ValueError('Cannot handle fancy indexing')
            if self._needs_array_scaling():
                # Reject fancy indexing before any HDF5 read / full-volume fallback (DS-17)
                canonical_slicers(sliceobj, self._shape)
        raw_data = self._read_raw_slice(sliceobj, is_empty)
        return self._normalize(raw_data, sliceobj)


class Minc2Header(MincHeader):
    @classmethod
    def may_contain_header(klass, binaryblock):
        return binaryblock[:8] == b'\x89HDF\r\n\x1a\n'


class Minc2Image(Minc1Image):
    """Class for MINC2 images

    The MINC2 image class uses the default header type, rather than a
    specific MINC header type - and reads the relevant information from
    the MINC file on load.
    """

    header_class = Minc2Header
    header: Minc2Header
    _meta_sniff_len: int = 8
    valid_exts: tuple[str, ...] = ('.mnc', '.mnc2')
    files_types: tuple[tuple[str, str], ...] = (('image', '.mnc'),)
    _compressed_suffixes: tuple[str, ...] = ('.gz', '.bz2', '.zst')

    @classmethod
    def filespec_to_file_map(klass, filespec):
        _, ext, _ = splitext_addext(filespec, klass._compressed_suffixes)
        if ext.lower() == '.mnc2':
            return {'image': FileHolder(filename=_stringify_path(filespec))}
        return super().filespec_to_file_map(filespec)

    @classmethod
    def _sniff_meta_for(klass, filename, sniff_nbytes, sniff=None):
        _, ext, _ = splitext_addext(filename, klass._compressed_suffixes)
        if ext.lower() == '.mnc2':
            meta_fname = _stringify_path(filename)
            if sniff is not None and sniff[1] == meta_fname:
                return sniff
            try:
                with ImageOpener(meta_fname, 'rb') as fobj:
                    binaryblock = fobj.read(sniff_nbytes)
            except COMPRESSION_ERRORS + (OSError, EOFError):
                return None
            return (binaryblock, meta_fname)
        return super()._sniff_meta_for(filename, sniff_nbytes, sniff)

    @classmethod
    def from_file_map(klass, file_map, *, mmap=True, keep_file_open=None):
        _, keep_file_open = _validate_open_params(mmap, keep_file_open)
        h5py = _import_h5py()

        holder = file_map['image']
        h5f = None
        buf = None
        minc_file = None
        try:
            if holder.fileobj is not None:
                fobj = holder.fileobj
                if (
                    holder.pos != 0
                    or isinstance(fobj, ImageOpener)
                    or not getattr(fobj, 'seekable', lambda: False)()
                ):
                    if holder.pos != 0:
                        fobj.seek(holder.pos)
                    buf = io.BytesIO(fobj.read())
                    h5f = h5py.File(buf, 'r', rdcc_nbytes=_HDF5_RDCC_NBYTES)
                else:
                    fobj.seek(0)
                    h5f = h5py.File(fobj, 'r', rdcc_nbytes=_HDF5_RDCC_NBYTES)
                minc_file = Minc2File(
                    h5f,
                    _owns_file=True,
                    _keep_file_open=True,
                    _buf=buf,
                )
            elif holder.filename is not None:
                fname = os.fspath(holder.filename)
                _, _, trailing = splitext_addext(fname, klass._compressed_suffixes)
                is_compressed = bool(trailing)
                if is_compressed or holder.pos != 0:
                    # Decompress/slice to seekable BytesIO before h5py.File to avoid
                    # indexed_gzip SystemError and keep zero OS FDs open.
                    with ImageOpener(fname, 'rb') as fobj:
                        if holder.pos != 0:
                            fobj.seek(holder.pos)
                        buf = io.BytesIO(fobj.read())
                    h5f = h5py.File(buf, 'r', rdcc_nbytes=_HDF5_RDCC_NBYTES)
                    minc_file = Minc2File(
                        h5f,
                        _filename=fname,
                        _owns_file=True,
                        _keep_file_open=True,
                        _buf=buf,
                        _is_compressed=is_compressed,
                        _pos=holder.pos,
                    )
                else:
                    h5f = h5py.File(fname, 'r', rdcc_nbytes=_HDF5_RDCC_NBYTES)
                    minc_file = Minc2File(
                        h5f,
                        _filename=fname,
                        _owns_file=True,
                        _keep_file_open=keep_file_open,
                    )
            else:
                raise FileHolderError('No filename or fileobj present')

            affine = minc_file.get_affine()
            if affine.shape != (4, 4):
                raise MincError('Image does not have 3 spatial dimensions')
            data_dtype = minc_file.get_data_dtype()
            shape = minc_file.get_data_shape()
            zooms = minc_file.get_zooms()
            header = klass.header_class(
                data_dtype,
                shape,
                zooms,
                affine=affine,
                dim_names=minc_file._dim_names,
                spatial_axes=minc_file._get_spatial_axes(),
            )
            data = klass.ImageArrayProxy(minc_file)
            return klass(data, affine, header, extra=None, file_map=file_map)
        except Exception:
            if minc_file is not None:
                minc_file.close()
            else:
                if h5f is not None:
                    try:
                        if h5f.id.valid:
                            h5f.close()
                    except Exception:
                        pass
                if buf is not None:
                    try:
                        buf.close()
                    except Exception:
                        pass
            raise


load = Minc2Image.from_filename
