# emacs: -*- mode: python-mode; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
#
#   See COPYING file distributed along with the NiBabel package for the
#   copyright and license terms.
#
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
"""Read MINC2 (HDF5) format images.

MINC2 images store voxel data, spatial geometry, and hierarchical metadata
under the ``/minc-2.0`` HDF5 group.  Reading MINC2 files requires the optional
``h5py >= 3.11`` dependency (``pip install nibabel[minc2]``), which is imported
lazily on first use.
"""

from __future__ import annotations

import io
import os
import typing as ty
import warnings
from threading import RLock

import numpy as np

from ._compression import COMPRESSION_ERRORS
from ._mincbase import (
    _MINC2_SUPPORTED_DTYPES,
    MincError,
    MincHeader,
    MincImageArrayProxy,
    OutOfRangeMode,
    _check_spatial_alignment,
    _decode_attr,
    _extract_valid_range,
    _has_scalar_bool,
    _is_empty_sliceobj,
    _is_spatial_dim,
    _MincBaseFile,
    _MincBaseImage,
    _NoCloseWrapper,
    _normalize_attr_value,
    _normalize_dim_attrs,
    _positive_h5_slicer,
    _validate_open_params,
    _validate_out_of_range,
    _validate_spacing,
)
from .deprecated import deprecate_with_version
from .fileholders import FileHolder, FileHolderError
from .filename_parser import _stringify_path, splitext_addext
from .fileslice import canonical_slicers, is_fancy
from .openers import ImageOpener
from .optpkg import optional_package

if ty.TYPE_CHECKING:
    import numpy.typing as npt

    from ._typing import Self
    from .filebasedimages import FileSniff
    from .fileholders import FileMap
    from .filename_parser import FileSpec

__all__ = [
    'Hdf5Bunch',
    'Minc2Error',
    'Minc2File',
    'Minc2Header',
    'Minc2Image',
    'MincError',
    'MincHeader',
    'MincImageArrayProxy',
    'load',
]

Minc2Error = MincError

# Match libminc default 10 MiB HDF5 raw data chunk cache
_HDF5_RDCC_NBYTES: int = 10 * 1024 * 1024


def _import_h5py() -> ty.Any:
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


def _extract_h5_group_info(group: ty.Any) -> dict[str, ty.Any]:
    """Recursively convert an HDF5 ``/minc-2.0/info`` group into nested dicts."""
    result: dict[str, ty.Any] = {}
    for k, v in group.attrs.items():
        result[str(k)] = _normalize_attr_value(v)
    for name, item in group.items():
        if hasattr(item, 'items'):
            result[str(name)] = _extract_h5_group_info(item)
        else:
            result[str(name)] = {str(k): _normalize_attr_value(v) for k, v in item.attrs.items()}
    return result


class Hdf5Bunch:
    """Make object for accessing attributes of an HDF5 variable."""

    @deprecate_with_version(
        'Hdf5Bunch is deprecated; use plain dicts (e.g. header.dimensions) instead.',
        since='5.6',
        until='8.0',
    )
    def __init__(self, var: ty.Any) -> None:
        for name, value in var.attrs.items():
            if not (name.startswith('__') and name.endswith('__')):
                setattr(self, name, value)


class Minc2File(_MincBaseFile):
    """Wrapper for an opened MINC2 HDF5 file object.

    Extracts normalized header metadata, spatial geometry, label tables, and
    scaled or unscaled voxel slices from ``/minc-2.0``.  When created with
    ``_keep_file_open=False`` on a filesystem path, the HDF5 handle is closed
    immediately after caching metadata and reopened on demand under a lock.

    Parameters
    ----------
    mincfile : h5py.File
        Opened HDF5 file object containing a ``/minc-2.0`` group.
    """

    def __init__(
        self,
        mincfile: ty.Any,
        *,
        _filename: str | None = None,
        _owns_file: bool = False,
        _keep_file_open: bool = True,
        _buf: io.BytesIO | None = None,
        _is_compressed: bool = False,
        _pos: int = 0,
    ) -> None:
        self._lock: RLock = RLock()
        self._mincfile: ty.Any = mincfile
        self._filename: str | None = _filename
        self._owns_file: bool = _owns_file
        self._keep_file_open: bool = _keep_file_open
        self._buf: io.BytesIO | None = _buf
        self._is_compressed: bool = _is_compressed
        self._pos: int = _pos
        self._closed: bool = False
        self._image: ty.Any = None
        self._image_max: ty.Any = None
        self._image_min: ty.Any = None
        self._dimensions = {}
        self._global_attrs = {}
        self._info = {}
        self._labels = None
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

            # Global attributes: root '/' attrs overridden by '/minc-2.0' attrs
            root_attrs = {str(k): _normalize_attr_value(v) for k, v in mincfile.attrs.items()}
            minc_attrs = {str(k): _normalize_attr_value(v) for k, v in minc_part.attrs.items()}
            self._global_attrs = {**root_attrs, **minc_attrs}

            raw_class = minc_part.attrs.get('class')
            self._volume_class = _decode_attr(raw_class) if raw_class is not None else 'real___'

            raw_complete = self._image.attrs.get('complete')
            if raw_complete is not None and _decode_attr(raw_complete) == 'false':
                warnings.warn('MINC image marked incomplete (complete=false)')

            self._shape: tuple[int, ...] = tuple(int(s) for s in self._image.shape)
            self._raw_dtype: np.dtype[ty.Any] = np.dtype(self._image.dtype)
            self._dtype: np.dtype[ty.Any] = self._resolve_data_dtype(self._raw_dtype)

            if (
                self._raw_dtype.names is None
                and self._raw_dtype.kind in ('i', 'u')
                and self._raw_dtype.itemsize == 8
            ):
                warnings.warn(
                    f'MINC2 does not officially support 64-bit integer dtype {self._raw_dtype}; '
                    'precision loss may occur during scaling'
                )

            # Extract H5T_ENUM label table when volume_class == 'label__'
            if self._volume_class == 'label__':
                h5py = _import_h5py()
                enum_dict = h5py.check_enum_dtype(self._image.dtype)
                if enum_dict is not None:
                    self._labels = {int(v): _decode_attr(k) for k, v in enum_dict.items()}

            self._dim_names = self._get_dimensions(self._image)
            if len(self._dim_names) != len(self._shape):
                raise MincError(
                    f'Missing or invalid dimorder attribute on MINC2 image: '
                    f'got {len(self._dim_names)} dimensions for shape {self._shape}'
                )

            dimensions = minc_part.get('dimensions')
            for idx, name in enumerate(self._dim_names):
                dset = (
                    dimensions[name] if (dimensions is not None and name in dimensions) else None
                )
                raw_attrs = dset.attrs if dset is not None else None
                dim_dict = _normalize_dim_attrs(raw_attrs, length=self._shape[idx])
                if dim_dict.get('spacing') == 'irregular' and dset is not None:
                    if dset.ndim >= 1 and dset.size > 0:
                        dim_dict['offsets'] = np.asarray(dset[()], dtype=np.float64).copy()
                    w_name = f'{name}-width'
                    if dimensions is not None and w_name in dimensions:
                        w_dset = dimensions[w_name]
                        if w_dset.ndim >= 1 and w_dset.size > 0:
                            dim_dict['widths'] = np.asarray(w_dset[()], dtype=np.float64).copy()
                self._dimensions[name] = dim_dict

            self._spatial_dims = [
                name
                for name in self._dim_names
                if _is_spatial_dim(name, self._dimensions.get(name))
            ]
            spatial_set = set(self._spatial_dims)
            for name in self._dim_names:
                dim_dict = self._dimensions[name]
                is_spatial = name in spatial_set
                _validate_spacing(dim_dict, is_spatial=is_spatial)
                if is_spatial:
                    _check_spatial_alignment(name, dim_dict)

            # Extract /minc-2.0/info group hierarchy into nested dicts
            info_grp = minc_part.get('info')
            if info_grp is not None and hasattr(info_grp, 'items'):
                self._info = _extract_h5_group_info(info_grp)

            # Cache valid_range / valid_min / valid_max attributes
            self._raw_valid_range = self._image.attrs.get('valid_range')
            self._raw_valid_min = self._image.attrs.get('valid_min')
            self._raw_valid_max = self._image.attrs.get('valid_max')

            # Cache optional image-min / image-max datasets
            imax_ds = image_grp.get('image-max')
            imin_ds = image_grp.get('image-min')
            self._image_max = imax_ds
            self._image_min = imin_ds
            self._imax_dims: tuple[str, ...]
            self._image_max_arr: np.ndarray | None
            self._imin_dims: tuple[str, ...]
            self._image_min_arr: np.ndarray | None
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
    def _resolve_data_dtype(raw_dtype: np.dtype[ty.Any]) -> np.dtype[ty.Any]:
        if raw_dtype.names == ('real', 'imag'):
            assert raw_dtype.fields is not None
            r_dt = raw_dtype.fields['real'][0]
            i_dt = raw_dtype.fields['imag'][0]
            if r_dt.kind == 'f' and i_dt.kind == 'f' and r_dt.itemsize == i_dt.itemsize:
                if r_dt.itemsize == 4:
                    return np.dtype(np.complex64)
                if r_dt.itemsize == 8:
                    return np.dtype(np.complex128)
        return raw_dtype

    def close(self) -> None:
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

    def __del__(self) -> None:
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

    def _reopen_persistent(self) -> None:
        assert self._filename is not None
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

    def __getstate__(self) -> dict[str, ty.Any]:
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

    def __setstate__(self, state: dict[str, ty.Any]) -> None:
        self.__dict__.update(state)
        self._lock = RLock()
        self._owns_file = True
        if self._keep_file_open and not getattr(self, '_closed', False):
            self._reopen_persistent()

    def _get_dimensions(self, var: ty.Any) -> tuple[str, ...]:
        """Return tuple of dimension names from a MINC2 HDF5 ``dimorder`` attribute."""
        try:
            raw_dimorder = var.attrs['dimorder']
        except KeyError:  # No specified dimensions
            return ()
        dimorder = _decode_attr(raw_dimorder)
        if not dimorder:
            return ()
        # Truncate to actual dataset rank to guard against stale dimorder entries
        dims = tuple(d.strip() for d in dimorder.split(',') if d.strip())
        return dims[: len(var.shape)]

    def get_data_dtype(self) -> np.dtype[ty.Any]:
        """Return storage NumPy dtype (resolving ``('real', 'imag')`` to complex)."""
        return self._dtype

    def get_data_shape(self) -> tuple[int, ...]:
        """Return shape tuple of the MINC2 image dataset."""
        return self._shape

    def _get_valid_range(self) -> np.ndarray:
        """Return validated ``[dmin, dmax]`` float64 range for image voxels."""
        return _extract_valid_range(
            self._raw_valid_range,
            self._raw_valid_min,
            self._raw_valid_max,
            self._raw_dtype,
            is_netcdf=False,
        )

    def _get_scalar(self, var: ty.Any) -> float:
        """Return scalar float value from an HDF5 dataset."""
        return float(np.asarray(var[()], dtype=np.float64).item())

    def _get_array(self, var: ty.Any) -> np.ndarray:
        """Return float64 array from an HDF5 dataset."""
        return np.asarray(var[()], dtype=np.float64)

    def _get_scale_info(
        self,
    ) -> tuple[np.ndarray, tuple[str, ...], np.ndarray, tuple[str, ...]] | None:
        """Return cached ``(imin_arr, imin_dims, imax_arr, imax_dims)`` or ``None``."""
        if self._image_min_arr is None or self._image_max_arr is None:
            return None
        return (
            self._image_min_arr,
            self._imin_dims,
            self._image_max_arr,
            self._imax_dims,
        )

    def _needs_array_scaling(self) -> bool:
        if self._volume_class in ('integer', 'label__', 'complex', 'array__'):
            return False
        if self._raw_dtype.names is not None or np.issubdtype(self._raw_dtype, np.inexact):
            return False
        if self._image_min_arr is None or self._image_max_arr is None:
            return False

        def _is_array_scale(arr: np.ndarray, dims: tuple[str, ...]) -> bool:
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
    def _slice_h5_dataset(
        dset: ty.Any,
        sliceobj: ty.Any,
        is_empty: bool,
    ) -> np.ndarray | np.generic:
        """Slice an HDF5 dataset without full-volume fallback for negative steps."""
        if is_empty:
            return np.asanyarray(dset)
        if not is_fancy(sliceobj):
            h5_slicer, post_slicer, empty_shape = _positive_h5_slicer(
                sliceobj,
                tuple(int(s) for s in dset.shape),
            )
            if empty_shape is not None:
                return np.empty(empty_shape, dtype=dset.dtype)
            raw = dset[h5_slicer]
            if not post_slicer or all(s == slice(None) for s in post_slicer):
                return raw
            return np.asarray(raw)[post_slicer]
        try:
            return dset[sliceobj]
        except (ValueError, TypeError):
            return np.asanyarray(dset)[sliceobj]

    def _read_raw_slice(self, sliceobj: ty.Any, is_empty: bool) -> np.ndarray | np.generic:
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

    def get_unscaled_data(self, sliceobj: ty.Any = ()) -> np.ndarray | np.generic:
        """Return raw unscaled voxel data for ``sliceobj`` as an isolated copy.

        Parameters
        ----------
        sliceobj : tuple or slice specifier, optional
            Slice specification.  Default ``()`` returns the full volume.

        Returns
        -------
        raw_arr : ndarray or numpy scalar
            Copy of raw stored voxel values in :meth:`get_data_dtype`.
        """
        is_empty = _is_empty_sliceobj(sliceobj)
        if not is_empty and _has_scalar_bool(sliceobj):
            raise ValueError('Cannot handle fancy indexing')
        raw_data = self._read_raw_slice(sliceobj, is_empty)
        if self._raw_dtype.names == ('real', 'imag') and np.issubdtype(
            self._dtype, np.complexfloating
        ):
            raw_arr = np.asarray(raw_data)
            if raw_arr.ndim == 0:
                return self._dtype.type(
                    complex(float(raw_arr['real'].item()), float(raw_arr['imag'].item()))
                )
            out = np.empty(raw_arr.shape, dtype=self._dtype)
            out.real = raw_arr['real']
            out.imag = raw_arr['imag']
            return out
        if np.ndim(raw_data) == 0:
            return raw_data.copy()
        return np.array(raw_data, copy=True)

    def get_scaled_data(
        self,
        sliceobj: ty.Any = (),
        *,
        out_of_range: OutOfRangeMode = 'clip',
        dtype: npt.DTypeLike | None = None,
    ) -> np.ndarray | np.generic:
        """Return scaled voxel data for slice definition ``sliceobj``.

        Parameters
        ----------
        sliceobj : tuple or slice specifier, optional
            Slice specification.  Default ``()`` returns the full volume.
        out_of_range : {'clip', 'extrapolate', 'nan'}, optional
            Handling for integer voxels outside ``valid_range``.
        dtype : numpy dtype specifier, optional
            Target output dtype hint for memory-efficient float32 scaling.

        Returns
        -------
        scaled_arr : ndarray or numpy scalar
            Scaled image data.
        """
        _validate_out_of_range(out_of_range)
        is_empty = _is_empty_sliceobj(sliceobj)
        if not is_empty:
            if _has_scalar_bool(sliceobj):
                raise ValueError('Cannot handle fancy indexing')
            if self._needs_array_scaling():
                # Reject fancy indexing before any HDF5 read (DS-17)
                canonical_slicers(sliceobj, self._shape)
        raw_data = self._read_raw_slice(sliceobj, is_empty)
        return self._normalize(raw_data, sliceobj, out_of_range=out_of_range, dtype=dtype)


class Minc2Header(MincHeader):
    """Header class for MINC2 (HDF5) images."""

    _format_name: ty.ClassVar[str] = 'MINC2'
    _supported_dtypes: ty.ClassVar[frozenset[np.dtype[ty.Any]]] = _MINC2_SUPPORTED_DTYPES

    @classmethod
    def may_contain_header(klass, binaryblock: bytes) -> bool:
        """Return True if ``binaryblock`` starts with the 8-byte HDF5 signature."""
        return binaryblock[:8] == b'\x89HDF\r\n\x1a\n'

    @classmethod
    def from_fileobj(klass, fileobj: io.IOBase) -> Self:
        """Read a :class:`Minc2Header` from a binary file-like object.

        The caller's ``fileobj`` is never closed.

        Parameters
        ----------
        fileobj : io.IOBase
            Binary file-like object positioned at the start of a MINC2 stream.

        Returns
        -------
        header : Minc2Header
            Populated in-memory header instance.
        """
        h5py = _import_h5py()
        buf: io.BytesIO | None = None
        h5f: ty.Any = None
        minc_file: Minc2File | None = None
        try:
            is_seekable = bool(getattr(fileobj, 'seekable', lambda: False)())
            pos = fileobj.tell() if is_seekable else 0
            if pos != 0 or isinstance(fileobj, ImageOpener) or not is_seekable:
                buf = io.BytesIO(fileobj.read())
                h5f = h5py.File(buf, 'r', rdcc_nbytes=_HDF5_RDCC_NBYTES)
            else:
                h5f = h5py.File(_NoCloseWrapper(fileobj), 'r', rdcc_nbytes=_HDF5_RDCC_NBYTES)
            minc_file = Minc2File(h5f, _owns_file=True, _keep_file_open=True, _buf=buf)
            return klass._from_minc_file(minc_file)
        finally:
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


class Minc2Image(_MincBaseImage):
    """Class for MINC2 (HDF5) format images.

    Reads MINC2 volumes (``.mnc``, ``.mnc2``, and compressed ``.gz`` /
    ``.bz2`` / ``.zst`` variants) into a :class:`Minc2Header` carrying full
    normalized MINC2 metadata (including ``/minc-2.0/info`` subgroups and
    ``H5T_ENUM`` label tables) and a lazy :class:`MincImageArrayProxy`.
    """

    header_class: type[Minc2Header] = Minc2Header
    header: Minc2Header
    _meta_sniff_len: int = 8
    valid_exts: tuple[str, ...] = ('.mnc', '.mnc2')
    files_types: tuple[tuple[str, str], ...] = (('image', '.mnc'),)

    @classmethod
    def filespec_to_file_map(klass, filespec: FileSpec) -> FileMap:
        _, ext, _ = splitext_addext(filespec, klass._compressed_suffixes)
        if ext.lower() == '.mnc2':
            return {'image': FileHolder(filename=_stringify_path(filespec))}
        return super().filespec_to_file_map(filespec)

    @classmethod
    def _sniff_meta_for(
        klass,
        filename: FileSpec,
        sniff_nbytes: int,
        sniff: FileSniff | None = None,
    ) -> FileSniff | None:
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
    def from_file_map(
        klass,
        file_map: FileMap,
        *,
        mmap: bool | ty.Literal['c', 'r'] = True,
        keep_file_open: bool | None = None,
        out_of_range: OutOfRangeMode = 'clip',
    ) -> Self:
        """Create a :class:`Minc2Image` from a ``file_map`` mapping.

        Parameters
        ----------
        file_map : dict
            Mapping containing ``'image'`` :class:`~nibabel.fileholders.FileHolder`.
        mmap : {True, False, 'c', 'r'}, optional
            Validated for interface consistency with other image classes.
        keep_file_open : {None, True, False}, optional
            If ``False`` (default via ``KEEP_FILE_OPEN_DEFAULT``), the HDF5
            file handle is closed after header inspection and reopened on
            demand when reading voxel slices.
        out_of_range : {'clip', 'extrapolate', 'nan'}, optional
            Handling for integer voxels outside ``valid_range`` during scaling.

        Returns
        -------
        img : Minc2Image
            Loaded MINC2 image.
        """
        _, keep_file_open = _validate_open_params(mmap, keep_file_open)
        out_of_range = _validate_out_of_range(out_of_range)
        h5py = _import_h5py()

        holder = file_map['image']
        h5f: ty.Any = None
        buf: io.BytesIO | None = None
        minc_file: Minc2File | None = None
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
                    h5f = h5py.File(_NoCloseWrapper(fobj), 'r', rdcc_nbytes=_HDF5_RDCC_NBYTES)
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
                    with ImageOpener(fname, 'rb') as opener:
                        if holder.pos != 0:
                            opener.seek(holder.pos)
                        buf = io.BytesIO(opener.read())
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

            return klass._build_from_minc_file(
                minc_file,
                file_map,
                out_of_range=out_of_range,
            )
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
