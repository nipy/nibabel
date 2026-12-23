# emacs: -*- mode: python-mode; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
#
#   See COPYING file distributed along with the NiBabel package for the
#   copyright and license terms.
#
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
"""Read and write MINC2 (HDF5) format images.

MINC2 images store voxel data, spatial geometry, and hierarchical metadata
under the ``/minc-2.0`` HDF5 group.  MINC2 support requires the optional
``h5py >= 3.11`` dependency (``pip install nibabel[minc2]``), which is imported
lazily on first use.
"""

from __future__ import annotations

import importlib.util
import io
import os
import sys
import tempfile
import typing as ty
import warnings
from collections.abc import Mapping, Sequence
from threading import RLock

import numpy as np

from ._compression import COMPRESSION_ERRORS
from ._mincbase import (
    _MINC2_SUPPORTED_DTYPES,
    MincError,
    MincHeader,
    MincImageArrayProxy,
    OutOfRangeMode,
    _as_scalar_float,
    _check_spatial_alignment,
    _decode_attr,
    _decompose_minc_affine,
    _deep_copy_meta,
    _encode_minc_bytes,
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
    _quantize_minc_data,
    _validate_open_params,
    _validate_out_of_range,
    _validate_proxy_raw_scale,
    _validate_spacing,
)
from .deprecated import deprecate_with_version
from .fileholders import FileHolder, FileHolderError
from .filename_parser import _stringify_path, splitext_addext
from .fileslice import canonical_slicers, is_fancy
from .openers import ImageOpener
from .optpkg import optional_package
from .pkg_info import __version__
from .spatialimages import HeaderDataError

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
    'save',
]

Minc2Error = MincError

# Match libminc default 10 MiB HDF5 raw data chunk cache
_HDF5_RDCC_NBYTES: int = 10 * 1024 * 1024
_MINC_STD_VARID: np.bytes_ = np.bytes_(b'MINC standard variable')
_MINC_STD_VERSION: np.bytes_ = np.bytes_(b'MINC Version    1.0')
_HDF5_CHUNK_TARGET_BYTES: int = 1024 * 1024


def _has_h5py() -> bool:
    """Return True if ``h5py`` is importable without eagerly importing it."""
    if 'h5py' in sys.modules:
        return sys.modules['h5py'] is not None
    try:
        return importlib.util.find_spec('h5py') is not None
    except (ImportError, ValueError):
        return False


class _LazyH5pyRw:
    """Non-data descriptor reporting ``h5py`` availability without importing it."""

    def __get__(self, obj: object, objtype: type | None = None) -> bool:
        return _has_h5py()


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


def _encode_h5_attr(val: ty.Any) -> ty.Any:
    """Encode a Python/NumPy attribute value for libminc-compatible HDF5 storage.

    All string values are written as fixed-length byte scalars (``np.bytes_``)
    or fixed-length byte arrays (``'S...'``) — never variable-length UTF-8
    strings (``H5T_VARIABLE``), which corrupt ``libminc`` readers.
    """
    if isinstance(val, (str, np.str_, bytes, bytearray, np.bytes_)):
        return _encode_minc_bytes(str(val) if isinstance(val, np.str_) else val)
    if isinstance(val, (bool, np.bool_)):
        return np.bool_(val)
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        if -(1 << 31) <= iv < (1 << 31):
            return np.int32(iv)
        if 0 <= iv < (1 << 32):
            return np.uint32(iv)
        return np.int64(iv) if iv < (1 << 63) else np.uint64(iv)
    if isinstance(val, (float, np.floating)):
        return np.float64(val)
    if isinstance(val, np.ndarray):
        if val.dtype.kind in ('U', 'S'):
            if val.ndim == 0 or val.size == 1:
                item = val.item()
                return _encode_minc_bytes(str(item) if isinstance(item, np.str_) else item)
            encoded = [
                bytes(_encode_minc_bytes(str(x) if isinstance(x, np.str_) else x))
                for x in val.flat
            ]
            width = max(2, max((len(b) for b in encoded), default=1))
            return np.array(encoded, dtype=f'S{width}').reshape(val.shape)
        if val.dtype.kind == 'O':
            items = list(val.flat)
            if not items:
                return np.bytes_(b'')
            if all(isinstance(x, (str, np.str_, bytes, bytearray, np.bytes_)) for x in items):
                encoded = [
                    bytes(_encode_minc_bytes(str(x) if isinstance(x, np.str_) else x))
                    for x in items
                ]
                width = max(2, max((len(b) for b in encoded), default=1))
                return np.array(encoded, dtype=f'S{width}').reshape(val.shape)
            return np.asarray(val, dtype='<f8')
        if val.ndim == 0:
            return _encode_h5_attr(val.item())
        dt = val.dtype.newbyteorder('<') if val.dtype.names is None else val.dtype
        return np.asarray(val, dtype=dt)
    if isinstance(val, (list, tuple)):
        if len(val) == 0:
            return np.bytes_(b'')
        if all(isinstance(x, (str, np.str_, bytes, bytearray, np.bytes_)) for x in val):
            encoded = [
                bytes(_encode_minc_bytes(str(x) if isinstance(x, np.str_) else x)) for x in val
            ]
            if len(encoded) == 1:
                return np.bytes_(encoded[0])
            width = max(2, max((len(b) for b in encoded), default=1))
            return np.array(encoded, dtype=f'S{width}')
        return _encode_h5_attr(np.asarray(val))
    return _encode_minc_bytes(str(val))


def _compute_h5_chunks(
    shape: tuple[int, ...],
    itemsize: int,
    target_bytes: int = _HDF5_CHUNK_TARGET_BYTES,
) -> tuple[int, ...] | None:
    """Compute HDF5 chunk edges safe for any shape (``None`` for empty arrays)."""
    if not shape or any(s <= 0 for s in shape):
        return None
    chunks = [1] * len(shape)
    elem_budget = max(1, target_bytes // max(1, itemsize))
    prod = 1
    for i in range(len(shape) - 1, -1, -1):
        dim = int(shape[i])
        avail = max(1, elem_budget // prod)
        chunks[i] = min(dim, avail)
        prod *= chunks[i]
    return tuple(chunks)


def _write_h5_group_info(group: ty.Any, info: Mapping[str, ty.Any]) -> None:
    """Recursively populate ``/minc-2.0/info`` matching :func:`_extract_h5_group_info`."""
    for key, val in sorted(info.items()):
        name = str(key)
        if isinstance(val, Mapping):
            if any(isinstance(v, Mapping) for v in val.values()):
                sub = group.create_group(name)
                _write_h5_group_info(sub, val)
            else:
                ds = group.create_dataset(name, data=np.int32(0), track_times=False)
                for ak, av in sorted(val.items()):
                    ds.attrs[str(ak)] = _encode_h5_attr(av)
        else:
            group.attrs[name] = _encode_h5_attr(val)


def _resolve_minc2_class_and_labels(
    header: Minc2Header,
    out_dtype: np.dtype[ty.Any],
) -> tuple[str, dict[int, str] | None]:
    """Determine effective MINC2 volume class and label table for writing."""
    vclass = header.volume_class
    labels = header.labels
    if np.issubdtype(out_dtype, np.complexfloating):
        return 'complex', None
    if vclass == 'complex':
        vclass = 'real___'
    if np.issubdtype(out_dtype, np.floating):
        return 'real___', None
    # Integer storage dtype
    if vclass == 'label__' or (labels is not None and vclass == 'real___'):
        return 'label__', labels
    if vclass == 'integer':
        return 'integer', None
    return 'real___', None


def _build_h5_image_dtype(
    h5py: ty.Any,
    stored_dtype: np.dtype[ty.Any],
    volume_class: str,
    labels: dict[int, str] | None,
) -> ty.Any:
    """Build HDF5 dataset dtype (including ``H5T_ENUM`` for labeled volumes)."""
    if volume_class == 'label__' and labels:
        info = np.iinfo(stored_dtype)
        inv: dict[str, int] = {}
        for raw_val, raw_name in sorted(labels.items()):
            iv = int(raw_val)
            name = str(raw_name)
            if iv < info.min or iv > info.max:
                raise HeaderDataError(
                    f'Label value {iv} outside range [{info.min}, {info.max}] for {stored_dtype}'
                )
            if not name or name in inv:
                raise HeaderDataError(f'Invalid or duplicate label name: {name!r}')
            inv[name] = iv
        return h5py.enum_dtype(inv, basetype=stored_dtype)
    return stored_dtype


def _prepare_minc2_global_attrs(
    header: Minc2Header,
    volume_class: str,
) -> dict[str, ty.Any]:
    """Build normalized ``/minc-2.0`` global attributes for deterministic writes."""
    gattrs: dict[str, ty.Any] = _deep_copy_meta(header._global_attrs)
    gattrs['class'] = volume_class
    if not gattrs.get('ident'):
        gattrs['ident'] = 'nibabel-minc2'
    if not gattrs.get('minc_version'):
        gattrs['minc_version'] = '2.0.0'
    if 'history' not in gattrs:
        gattrs['history'] = f'Created by NiBabel {__version__}\n'
    return gattrs


def _reconstruct_minc2_affine(
    dim_names: tuple[str, ...],
    spatial_axes: tuple[int, int, int],
    dimensions: Mapping[str, Mapping[str, ty.Any]],
) -> np.ndarray:
    """Compute exact 4x4 affine matching :meth:`Minc2File.get_affine`."""
    rot_mat = np.eye(3, dtype=np.float64)
    steps = np.zeros((3,), dtype=np.float64)
    starts = np.zeros((3,), dtype=np.float64)
    for i, ax in enumerate(spatial_axes):
        dim = dimensions[dim_names[ax]]
        cos = np.asarray(dim['direction_cosines'], dtype=np.float64)
        rot_mat[:, i] = cos / float(np.linalg.norm(cos))
        steps[i] = float(dim['step'])
        starts[i] = float(dim['start'])
    aff = np.eye(4, dtype=np.float64)
    aff[:3, :3] = rot_mat * steps
    aff[:3, 3] = np.dot(rot_mat, starts)
    return aff


def _write_minc2_header_groups(
    target: ty.Any,
    dim_names: tuple[str, ...],
    dimensions: Mapping[str, Mapping[str, ty.Any]],
    global_attrs: Mapping[str, ty.Any],
    info: Mapping[str, ty.Any],
) -> ty.Any:
    """Write ``/minc-2.0`` attrs, ``info``, ``dimensions``, and ``image/0`` group."""
    root = (
        target
        if getattr(target, 'name', None) == '/minc-2.0'
        else target.require_group('minc-2.0')
    )
    for key, val in sorted(global_attrs.items()):
        root.attrs[str(key)] = _encode_h5_attr(val)

    # Mandatory /minc-2.0/info group (required even when empty by libminc hdf_open)
    info_grp = root.require_group('info')
    _write_h5_group_info(info_grp, info)

    # /minc-2.0/dimensions group
    dims_grp = root.require_group('dimensions')
    for name in dim_names:
        dim_dict = dimensions[name]
        length = int(dim_dict['length'])
        if dim_dict.get('spacing') == 'irregular' and 'offsets' in dim_dict:
            offsets = np.asarray(dim_dict['offsets'], dtype='<f8')
            dset = dims_grp.create_dataset(name, data=offsets, track_times=False)
            if 'widths' in dim_dict:
                widths = np.asarray(dim_dict['widths'], dtype='<f8')
                w_dset = dims_grp.create_dataset(f'{name}-width', data=widths, track_times=False)
                w_dset.attrs['dimorder'] = _encode_minc_bytes(name)
                w_dset.attrs['length'] = np.uint32(length)
        else:
            dset = dims_grp.create_dataset(name, data=np.float64(0.0), track_times=False)

        for ak, av in sorted(dim_dict.items()):
            if ak in ('offsets', 'widths'):
                continue
            if ak == 'length':
                dset.attrs['length'] = np.uint32(int(av))
            elif ak in ('step', 'start', 'width'):
                dset.attrs[ak] = np.float64(av)
            elif ak == 'direction_cosines':
                dset.attrs[ak] = np.asarray(av, dtype='<f8')
            else:
                dset.attrs[str(ak)] = _encode_h5_attr(av)

    img_root = root.require_group('image')
    return img_root.require_group('0')


def _write_minc2_h5(
    h5py: ty.Any,
    h5f: ty.Any,
    stored_arr: np.ndarray,
    dim_names: tuple[str, ...],
    dimensions: Mapping[str, Mapping[str, ty.Any]],
    global_attrs: Mapping[str, ty.Any],
    info: Mapping[str, ty.Any],
    volume_class: str,
    valid_range: np.ndarray,
    scale_info: tuple[np.ndarray, tuple[str, ...], np.ndarray, tuple[str, ...]] | None,
    labels: dict[int, str] | None,
) -> None:
    """Write a complete libminc-compatible MINC2 HDF5 hierarchy into ``h5f``."""
    img_grp = _write_minc2_header_groups(h5f, dim_names, dimensions, global_attrs, info)

    h5_dtype = _build_h5_image_dtype(h5py, stored_arr.dtype, volume_class, labels)
    chunks = _compute_h5_chunks(stored_arr.shape, stored_arr.dtype.itemsize)
    if chunks is not None:
        img_dset = img_grp.create_dataset(
            'image',
            data=stored_arr,
            dtype=h5_dtype,
            chunks=chunks,
            compression='gzip',
            compression_opts=4,
            fletcher32=True,
            track_times=False,
        )
    else:
        img_dset = img_grp.create_dataset(
            'image',
            data=stored_arr,
            dtype=h5_dtype,
            track_times=False,
        )

    img_dset.attrs['complete'] = np.bytes_(b'true_')
    img_dset.attrs['dimorder'] = _encode_minc_bytes(','.join(dim_names))
    img_dset.attrs['valid_range'] = np.asarray(valid_range, dtype='<f8')
    img_dset.attrs['varid'] = _MINC_STD_VARID
    img_dset.attrs['vartype'] = np.bytes_(b'group________')
    img_dset.attrs['version'] = _MINC_STD_VERSION

    if scale_info is not None:
        imin_arr, imin_dims, imax_arr, imax_dims = scale_info
        for ds_name, arr_val, s_dims in (
            ('image-min', imin_arr, imin_dims),
            ('image-max', imax_arr, imax_dims),
        ):
            if len(s_dims) == 0:
                ds_val: np.ndarray | np.float64 = np.float64(np.asarray(arr_val).item())
            else:
                ds_val = np.asarray(arr_val, dtype='<f8')
            s_dset = img_grp.create_dataset(ds_name, data=ds_val, track_times=False)
            if len(s_dims) > 0:
                s_dset.attrs['dimorder'] = _encode_minc_bytes(','.join(s_dims))
            s_dset.attrs['varid'] = _MINC_STD_VARID
            s_dset.attrs['vartype'] = np.bytes_(b'var_attribute')
            s_dset.attrs['version'] = _MINC_STD_VERSION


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


def _validate_resolution(resolution: ty.Any) -> int:
    """Validate that ``resolution`` is a non-negative ``int`` (not ``bool``)."""
    if isinstance(resolution, bool) or not isinstance(resolution, int) or resolution < 0:
        raise MincError(f'Resolution level must be a non-negative integer, got {resolution!r}')
    return resolution


def _normalize_available_resolutions(resolutions: Sequence[int]) -> tuple[int, ...]:
    """Validate and sort a non-empty sequence of resolution levels."""
    if isinstance(resolutions, (str, bytes)):
        raise MincError(
            f'available_resolutions must be a sequence of non-negative integers, '
            f'got {resolutions!r}'
        )
    levels = tuple(sorted({_validate_resolution(r) for r in resolutions}))
    if not levels:
        raise MincError('available_resolutions must not be empty')
    return levels


def _discover_available_resolutions(img_root: ty.Any) -> tuple[int, ...]:
    """Return sorted integer keys ``<k>`` under ``/minc-2.0/image`` with an ``image`` dataset.

    Empty resolution groups (e.g. placeholders created by ``libminc``'s
    ``minc_create_thumbnail`` before thumbnails are populated) are skipped.
    """
    levels: list[int] = []
    for key in img_root:
        if not isinstance(key, str) or not key.isascii() or not key.isdigit():
            continue
        if str(int(key)) != key:
            continue
        grp = img_root[key]
        if not hasattr(grp, 'items') or 'image' not in grp:
            continue
        ds = grp['image']
        if hasattr(ds, 'items') or not hasattr(ds, 'shape'):
            continue
        levels.append(int(key))
    return tuple(sorted(levels))


def _compute_thumbnail_scale_factor(
    full_len: int | None,
    thumb_len: int,
    resolution: int,
) -> float:
    """Compute per-axis downsampling factor for a MINC2 pyramid level.

    Matches ``libminc`` ``minc_update_thumbnail`` (``osize[i] = isize[i] // 2**r``)
    by returning ``2**resolution`` whenever integer floor division matches
    ``thumb_len`` (keeping exact voxel center spacing even on odd dimensions),
    ``1.0`` for un-downsampled axes, and ``full_len / thumb_len`` for custom
    non-power-of-two downsampling ratios.
    """
    pow2 = (1 << resolution) if resolution < 62 else None
    if full_len is None:
        return float(pow2) if pow2 is not None else 1.0
    if thumb_len <= 0 or full_len <= 0 or thumb_len == full_len:
        return 1.0
    if pow2 is not None and full_len // pow2 == thumb_len:
        return float(pow2)
    return float(full_len) / float(thumb_len)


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
    resolution : int, optional
        Multi-resolution pyramid level under ``/minc-2.0/image/<resolution>``.
        Default ``0`` loads full resolution.
    """

    def __init__(
        self,
        mincfile: ty.Any,
        *,
        resolution: int = 0,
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
        self._resolution: int = 0
        self._available_resolutions: tuple[int, ...] = (0,)
        self._image: ty.Any = None
        self._image_max: ty.Any = None
        self._image_min: ty.Any = None
        self._dimensions = {}
        self._global_attrs = {}
        self._info = {}
        self._labels = None
        try:
            self._resolution = _validate_resolution(resolution)
            if not hasattr(mincfile, '__contains__') or 'minc-2.0' not in mincfile:
                raise MincError("HDF5 file does not contain a 'minc-2.0' group")
            minc_part = mincfile['minc-2.0']
            img_root = minc_part.get('image') if hasattr(minc_part, 'get') else None
            if img_root is None or not hasattr(img_root, 'items'):
                raise MincError("MINC2 file does not contain '/minc-2.0/image' group")

            available = _discover_available_resolutions(img_root)
            self._available_resolutions = available
            if self._resolution not in available:
                raise MincError(
                    f'Resolution level {self._resolution} not available (available: {available})'
                )

            image_grp = img_root[str(self._resolution)]
            self._image = image_grp['image']
            base_image = (
                img_root['0']['image'] if (self._resolution != 0 and 0 in available) else None
            )

            # Global attributes: root '/' attrs overridden by '/minc-2.0' attrs
            root_attrs = {str(k): _normalize_attr_value(v) for k, v in mincfile.attrs.items()}
            minc_attrs = {str(k): _normalize_attr_value(v) for k, v in minc_part.attrs.items()}
            self._global_attrs = {**root_attrs, **minc_attrs}

            raw_class = minc_part.attrs.get('class')
            self._volume_class = _decode_attr(raw_class) if raw_class is not None else 'real___'

            raw_complete = self._image.attrs.get('complete')
            if raw_complete is None and base_image is not None:
                raw_complete = base_image.attrs.get('complete')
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
                if enum_dict is None and base_image is not None:
                    enum_dict = h5py.check_enum_dtype(base_image.dtype)
                if enum_dict is not None:
                    self._labels = {int(v): _decode_attr(k) for k, v in enum_dict.items()}

            self._dim_names = self._get_dimensions(self._image)
            if not self._dim_names and base_image is not None:
                base_dims = self._get_dimensions(base_image)
                if len(base_dims) == len(self._shape):
                    self._dim_names = base_dims
            if len(self._dim_names) != len(self._shape):
                raise MincError(
                    f'Missing or invalid dimorder attribute on MINC2 image: '
                    f'got {len(self._dim_names)} dimensions for shape {self._shape}'
                )

            dimensions = minc_part.get('dimensions')
            raw_dim_lengths: list[int | None] = []
            for idx, name in enumerate(self._dim_names):
                dset = (
                    dimensions[name] if (dimensions is not None and name in dimensions) else None
                )
                raw_attrs = dset.attrs if dset is not None else None
                dim_dict = _normalize_dim_attrs(raw_attrs, length=self._shape[idx])
                raw_dim_lengths.append(
                    int(dim_dict['length'])
                    if (raw_attrs is not None and 'length' in raw_attrs)
                    else None
                )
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

            # Update per-axis length, step, start, and width for downsampled pyramids
            if self._resolution > 0:
                base_shape: tuple[int, ...] | None = (
                    tuple(int(s) for s in base_image.shape) if base_image is not None else None
                )
                for idx, name in enumerate(self._dim_names):
                    dim_dict = self._dimensions[name]
                    thumb_len = self._shape[idx]
                    full_len = (
                        base_shape[idx]
                        if (base_shape is not None and len(base_shape) == len(self._shape))
                        else raw_dim_lengths[idx]
                    )
                    is_spatial = name in spatial_set
                    dim_dict['length'] = int(thumb_len)
                    if full_len is None and not is_spatial:
                        continue
                    factor = _compute_thumbnail_scale_factor(full_len, thumb_len, self._resolution)
                    if factor == 1.0:
                        continue
                    if name == 'vector_dimension' and 'step' not in dim_dict:
                        continue
                    if dim_dict.get('spacing') == 'irregular':
                        pow2 = (1 << self._resolution) if self._resolution < 62 else None
                        raw_off = dim_dict.get('offsets')
                        if (
                            pow2 is not None
                            and full_len is not None
                            and full_len // pow2 == thumb_len
                            and isinstance(raw_off, np.ndarray)
                            and raw_off.ndim == 1
                            and raw_off.shape[0] >= thumb_len * pow2
                        ):
                            dim_dict['offsets'] = (
                                raw_off[: thumb_len * pow2].reshape(thumb_len, pow2).mean(axis=1)
                            )
                            raw_w = dim_dict.get('widths')
                            if (
                                isinstance(raw_w, np.ndarray)
                                and raw_w.ndim == 1
                                and raw_w.shape[0] >= thumb_len * pow2
                            ):
                                dim_dict['widths'] = (
                                    raw_w[: thumb_len * pow2].reshape(thumb_len, pow2).sum(axis=1)
                                )
                            else:
                                dim_dict.pop('widths', None)
                        else:
                            dim_dict.pop('offsets', None)
                            dim_dict.pop('widths', None)
                    step_0 = _as_scalar_float(dim_dict['step']) if 'step' in dim_dict else 1.0
                    start_0 = _as_scalar_float(dim_dict['start']) if 'start' in dim_dict else 0.0
                    dim_dict['step'] = step_0 * factor
                    dim_dict['start'] = start_0 + 0.5 * (factor - 1.0) * step_0
                    if 'width' in dim_dict:
                        dim_dict['width'] = _as_scalar_float(dim_dict['width']) * factor

            # Extract /minc-2.0/info group hierarchy into nested dicts
            info_grp = minc_part.get('info')
            if info_grp is not None and hasattr(info_grp, 'items'):
                self._info = _extract_h5_group_info(info_grp)

            # Cache valid_range / valid_min / valid_max attributes (fallback to level 0)
            raw_vr = self._image.attrs.get('valid_range')
            raw_vmin = self._image.attrs.get('valid_min')
            raw_vmax = self._image.attrs.get('valid_max')
            if raw_vr is None and raw_vmin is None and raw_vmax is None and base_image is not None:
                raw_vr = base_image.attrs.get('valid_range')
                raw_vmin = base_image.attrs.get('valid_min')
                raw_vmax = base_image.attrs.get('valid_max')
            self._raw_valid_range = raw_vr
            self._raw_valid_min = raw_vmin
            self._raw_valid_max = raw_vmax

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

    @property
    def available_resolutions(self) -> tuple[int, ...]:
        """Sorted tuple of available pyramid resolution levels in the file."""
        return self._available_resolutions

    @property
    def resolution(self) -> int:
        """Selected pyramid resolution level (``0`` is full resolution)."""
        return self._resolution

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
        image_grp = self._mincfile['minc-2.0']['image'][str(self._resolution)]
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
        self.__dict__.setdefault('_resolution', 0)
        self.__dict__.setdefault('_available_resolutions', (0,))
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
                dset = h5f['minc-2.0']['image'][str(self._resolution)]['image']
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

    _available_resolutions: tuple[int, ...]
    _resolution: int

    def __init__(
        self,
        data_dtype: npt.DTypeLike = np.float32,
        shape: Sequence[int] = (0,),
        zooms: Sequence[float] | None = None,
        *,
        affine: npt.ArrayLike | None = None,
        dim_names: Sequence[str] | None = None,
        spatial_axes: Sequence[int] | None = None,
        dimensions: Mapping[str, Mapping[str, ty.Any]] | None = None,
        global_attrs: Mapping[str, ty.Any] | None = None,
        info: Mapping[str, ty.Any] | None = None,
        labels: Mapping[int, str] | None = None,
        available_resolutions: Sequence[int] = (0,),
        resolution: int = 0,
    ) -> None:
        super().__init__(
            data_dtype,
            shape,
            zooms,
            affine=affine,
            dim_names=dim_names,
            spatial_axes=spatial_axes,
            dimensions=dimensions,
            global_attrs=global_attrs,
            info=info,
            labels=labels,
        )
        self._available_resolutions = _normalize_available_resolutions(available_resolutions)
        self._resolution = _validate_resolution(resolution)

    def _init_metadata(
        self,
        *,
        affine: npt.ArrayLike | None = None,
        dim_names: Sequence[str] | None = None,
        spatial_axes: Sequence[int] | None = None,
        dimensions: Mapping[str, Mapping[str, ty.Any]] | None = None,
        global_attrs: Mapping[str, ty.Any] | None = None,
        info: Mapping[str, ty.Any] | None = None,
        labels: Mapping[int, str] | None = None,
        available_resolutions: Sequence[int] = (0,),
        resolution: int = 0,
    ) -> None:
        super()._init_metadata(
            affine=affine,
            dim_names=dim_names,
            spatial_axes=spatial_axes,
            dimensions=dimensions,
            global_attrs=global_attrs,
            info=info,
            labels=labels,
        )
        self._available_resolutions = _normalize_available_resolutions(available_resolutions)
        self._resolution = _validate_resolution(resolution)

    @classmethod
    def _from_raw_fields(
        klass,
        *,
        data_dtype: npt.DTypeLike,
        shape: Sequence[int],
        zooms: Sequence[float] | None,
        affine: npt.ArrayLike | None,
        dim_names: Sequence[str] | None,
        spatial_axes: Sequence[int] | None,
        dimensions: Mapping[str, Mapping[str, ty.Any]] | None,
        global_attrs: Mapping[str, ty.Any] | None,
        info: Mapping[str, ty.Any] | None,
        labels: Mapping[int, str] | None,
        available_resolutions: Sequence[int] = (0,),
        resolution: int = 0,
    ) -> Self:
        hdr = super()._from_raw_fields(
            data_dtype=data_dtype,
            shape=shape,
            zooms=zooms,
            affine=affine,
            dim_names=dim_names,
            spatial_axes=spatial_axes,
            dimensions=dimensions,
            global_attrs=global_attrs,
            info=info,
            labels=labels,
        )
        hdr._available_resolutions = _normalize_available_resolutions(available_resolutions)
        hdr._resolution = _validate_resolution(resolution)
        return hdr

    @classmethod
    def _from_minc_file(klass, minc_file: _MincBaseFile) -> Self:
        hdr = super()._from_minc_file(minc_file)
        if isinstance(minc_file, Minc2File):
            hdr._available_resolutions = minc_file.available_resolutions
            hdr._resolution = minc_file.resolution
        return hdr

    @property
    def available_resolutions(self) -> tuple[int, ...]:
        """Sorted tuple of available pyramid resolution levels (e.g. ``(0,)`` or ``(0, 1, 2)``)."""
        return self._available_resolutions

    @property
    def resolution(self) -> int:
        """Loaded pyramid resolution level (``0`` is full resolution)."""
        return self._resolution

    def copy(self) -> Self:
        """Return an independent deep copy of this header."""
        hdr = super().copy()
        hdr._available_resolutions = self._available_resolutions
        hdr._resolution = self._resolution
        return hdr

    def __eq__(self, other: object) -> bool:
        if not super().__eq__(other):
            return False
        assert isinstance(other, Minc2Header)
        return (
            self._available_resolutions == other._available_resolutions
            and self._resolution == other._resolution
        )

    def __repr__(self) -> str:
        base = super().__repr__()
        if len(self._available_resolutions) > 1 or self._resolution != 0:
            extra = (
                f', available_resolutions={self._available_resolutions!r}, '
                f'resolution={self._resolution!r}'
            )
            return base[:-1] + extra + ')'
        return base

    def __str__(self) -> str:
        base = super().__str__()
        if len(self._available_resolutions) > 1 or self._resolution != 0:
            lines = base.splitlines()
            res_line = (
                f'resolution      : {self._resolution} (available: {self._available_resolutions})'
            )
            lines.insert(-1, res_line)
            return '\n'.join(lines)
        return base

    @classmethod
    def may_contain_header(klass, binaryblock: bytes) -> bool:
        """Return True if ``binaryblock`` starts with the 8-byte HDF5 signature."""
        return binaryblock[:8] == b'\x89HDF\r\n\x1a\n'

    @classmethod
    def from_fileobj(klass, fileobj: io.IOBase, *, resolution: int = 0) -> Self:
        """Read a :class:`Minc2Header` from a binary file-like object.

        The caller's ``fileobj`` is never closed.

        Parameters
        ----------
        fileobj : io.IOBase
            Binary file-like object positioned at the start of a MINC2 stream.
        resolution : int, optional
            Multi-resolution pyramid level under ``/minc-2.0/image/<resolution>``.
            Default ``0`` loads full resolution.

        Returns
        -------
        header : Minc2Header
            Populated in-memory header instance.
        """
        resolution = _validate_resolution(resolution)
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
            minc_file = Minc2File(
                h5f,
                resolution=resolution,
                _owns_file=True,
                _keep_file_open=True,
                _buf=buf,
            )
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

    def write_to(self, fileobj: ty.Any) -> None:
        """Write this MINC2 header to an HDF5 group/file or binary stream.

        Parameters
        ----------
        fileobj : h5py.File, h5py.Group, or io.IOBase
            When given an open ``h5py.File`` or ``h5py.Group``, populates
            ``/minc-2.0`` global attributes, ``info``, ``dimensions``, and
            ``image/0`` directly.  When given a writable binary file-like
            object, serializes a complete valid MINC2 HDF5 container with a
            zero-filled placeholder image dataset matching this header's shape
            and dtype (without closing ``fileobj``), so
            :meth:`from_fileobj` can read it back cleanly.
        """
        h5py = _import_h5py()
        raw_dt = self.get_data_dtype()
        if raw_dt.names is not None or raw_dt.newbyteorder('=') not in self._supported_dtypes:
            raise HeaderDataError(
                f'Data dtype {raw_dt} is not supported by {self.__class__.__name__}'
            )
        out_dtype = raw_dt.newbyteorder('<')
        shape = self.get_data_shape()
        affine = self.get_best_affine()
        dim_names, spatial_axes, dimensions = _decompose_minc_affine(affine, shape, self)
        volume_class, labels = _resolve_minc2_class_and_labels(self, out_dtype)
        global_attrs = _prepare_minc2_global_attrs(self, volume_class)

        if isinstance(fileobj, (h5py.File, h5py.Group)):
            _write_minc2_header_groups(fileobj, dim_names, dimensions, global_attrs, self._info)
        else:
            zeros = np.zeros(shape, dtype=out_dtype)
            stored, valid_range, scale_info = _quantize_minc_data(
                zeros,
                out_dtype,
                dim_names,
                volume_class,
                supported_dtypes=self._supported_dtypes,
            )
            buf = io.BytesIO()
            try:
                with h5py.File(buf, 'w', libver=('earliest', 'v108')) as h5f:
                    _write_minc2_h5(
                        h5py,
                        h5f,
                        stored,
                        dim_names,
                        dimensions,
                        global_attrs,
                        self._info,
                        volume_class,
                        valid_range,
                        scale_info,
                        labels,
                    )
                fileobj.write(buf.getvalue())
            finally:
                buf.close()

        # Sync in-memory header metadata with written MINC2 representation
        self._dim_names = dim_names
        self._spatial_axes = spatial_axes
        self._dimensions = _deep_copy_meta(dimensions)
        self._global_attrs = _deep_copy_meta(global_attrs)
        self._labels = None if labels is None else {int(k): str(v) for k, v in labels.items()}
        self._affine = _reconstruct_minc2_affine(dim_names, spatial_axes, dimensions)
        self._dtype = out_dtype.newbyteorder('=')
        zooms = tuple(
            abs(float(dimensions[n]['step']))
            if 'step' in dimensions[n]
            else (0.0 if n == 'vector_dimension' else 1.0)
            for n in dim_names
        )
        self._zooms = zooms
        self._available_resolutions = (0,)
        self._resolution = 0


class Minc2Image(_MincBaseImage):
    """Class for MINC2 (HDF5) format images.

    Reads and writes MINC2 volumes (``.mnc``, ``.mnc2``, and compressed
    ``.gz`` / ``.bz2`` / ``.zst`` variants) into a :class:`Minc2Header`
    carrying full normalized MINC2 metadata (including ``/minc-2.0/info``
    subgroups and ``H5T_ENUM`` label tables) and a lazy
    :class:`MincImageArrayProxy`.
    """

    header_class: type[Minc2Header] = Minc2Header
    header: Minc2Header
    _meta_sniff_len: int = 8
    valid_exts: tuple[str, ...] = ('.mnc', '.mnc2')
    files_types: tuple[tuple[str, str], ...] = (('image', '.mnc'),)
    if ty.TYPE_CHECKING:
        rw: bool
    else:
        rw = _LazyH5pyRw()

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
        resolution: int = 0,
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
        resolution : int, optional
            Multi-resolution pyramid level under ``/minc-2.0/image/<resolution>``.
            Default ``0`` loads full resolution.

        Returns
        -------
        img : Minc2Image
            Loaded MINC2 image.
        """
        _, keep_file_open = _validate_open_params(mmap, keep_file_open)
        out_of_range = _validate_out_of_range(out_of_range)
        resolution = _validate_resolution(resolution)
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
                    resolution=resolution,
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
                        resolution=resolution,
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
                        resolution=resolution,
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

    @classmethod
    def from_filename(
        klass,
        filename: FileSpec,
        *,
        mmap: bool | ty.Literal['c', 'r'] = True,
        keep_file_open: bool | None = None,
        out_of_range: OutOfRangeMode = 'clip',
        resolution: int = 0,
    ) -> Self:
        """Create a :class:`Minc2Image` from a filesystem path.

        Parameters
        ----------
        filename : str or os.PathLike
            Path to MINC2 file (``.mnc``, ``.mnc2``, or compressed variants).
        mmap : {True, False, 'c', 'r'}, optional
            Validated for interface consistency with other image classes.
        keep_file_open : {None, True, False}, optional
            Whether to keep the HDF5 file handle open for the lifetime of the
            array proxy.  ``None`` uses
            ``nibabel.arrayproxy.KEEP_FILE_OPEN_DEFAULT``.
        out_of_range : {'clip', 'extrapolate', 'nan'}, optional
            Policy for integer voxels outside ``valid_range`` during scaling.
            Default is ``'clip'``.
        resolution : int, optional
            Multi-resolution pyramid level under ``/minc-2.0/image/<resolution>``.
            Default ``0`` loads full resolution.

        Returns
        -------
        img : Minc2Image
            Loaded MINC2 image instance.
        """
        _validate_open_params(mmap, keep_file_open)
        _validate_out_of_range(out_of_range)
        resolution = _validate_resolution(resolution)
        file_map = klass.filespec_to_file_map(filename)
        return klass.from_file_map(
            file_map,
            mmap=mmap,
            keep_file_open=keep_file_open,
            out_of_range=out_of_range,
            resolution=resolution,
        )

    @classmethod
    def from_stream(
        klass,
        io_obj: io.IOBase,
        *,
        out_of_range: OutOfRangeMode = 'clip',
        resolution: int = 0,
    ) -> Self:
        """Load a :class:`Minc2Image` from a readable binary stream.

        Parameters
        ----------
        io_obj : io.IOBase
            Readable binary stream.
        out_of_range : {'clip', 'extrapolate', 'nan'}, optional
            Policy for integer voxels outside ``valid_range`` during scaling.
        resolution : int, optional
            Multi-resolution pyramid level under ``/minc-2.0/image/<resolution>``.
            Default ``0`` loads full resolution.

        Returns
        -------
        img : Minc2Image
            Loaded MINC2 image instance.
        """
        out_of_range = _validate_out_of_range(out_of_range)
        resolution = _validate_resolution(resolution)
        if not io_obj.seekable():
            io_obj = io.BytesIO(io_obj.read())
        return klass.from_file_map(
            klass._filemap_from_iobase(io_obj),
            out_of_range=out_of_range,
            resolution=resolution,
        )

    @classmethod
    def from_bytes(
        klass,
        bytestring: bytes,
        *,
        out_of_range: OutOfRangeMode = 'clip',
        resolution: int = 0,
    ) -> Self:
        """Construct a :class:`Minc2Image` from an in-memory byte string.

        Parameters
        ----------
        bytestring : bytes
            Byte string containing a MINC2 HDF5 image.
        out_of_range : {'clip', 'extrapolate', 'nan'}, optional
            Policy for integer voxels outside ``valid_range`` during scaling.
        resolution : int, optional
            Multi-resolution pyramid level under ``/minc-2.0/image/<resolution>``.
            Default ``0`` loads full resolution.

        Returns
        -------
        img : Minc2Image
            Loaded MINC2 image instance.
        """
        return klass.from_stream(
            io.BytesIO(bytestring),
            out_of_range=out_of_range,
            resolution=resolution,
        )

    def to_filename(self, filename: FileSpec, **kwargs: ty.Any) -> None:
        """Write image to MINC2 file implied by ``filename``.

        Leaves ``self.file_map`` unchanged if writing fails.
        """
        file_map = self.filespec_to_file_map(filename)
        self.to_file_map(file_map=file_map, **kwargs)
        self.file_map = file_map

    def _holds_open_path(self, fname: str) -> bool:
        """Return True if our dataobj proxy currently keeps ``fname`` open."""
        dataobj: object = self._dataobj
        if not isinstance(dataobj, MincImageArrayProxy):
            return False
        mfile = dataobj.minc_file
        open_fname = getattr(mfile, '_filename', None)
        if open_fname is None or getattr(mfile, '_mincfile', None) is None:
            return False
        try:
            return os.path.exists(fname) and os.path.samefile(fname, open_fname)
        except OSError:
            return False

    def to_file_map(  # type: ignore[override]
        self,
        file_map: FileMap | None = None,
        dtype: npt.DTypeLike | None = None,
    ) -> None:
        """Write image to ``file_map`` or contained ``self.file_map``.

        Writes a ``libminc``-compatible MINC2 HDF5 file (``libver=('earliest',
        'v108')``, fixed-length byte string attributes, mandatory
        ``/minc-2.0/info`` group, gzip level 4 + fletcher32 chunked storage)
        to a filesystem path (including ``.gz``/``.bz2``/``.zst`` compressed
        outputs) or binary file-like object.

        Parameters
        ----------
        file_map : None or mapping, optional
            Files mapping containing an ``'image'``
            :class:`~nibabel.fileholders.FileHolder`.  If ``None`` (default),
            uses ``self.file_map``.
        dtype : numpy dtype specifier or None, optional
            Optional on-disk storage dtype override.  Does not permanently
            modify ``self.header``'s dtype.
        """
        h5py = _import_h5py()
        if file_map is None:
            file_map = self.file_map
        holder = file_map['image']
        if holder.fileobj is None and holder.filename is None:
            raise FileHolderError('No filename or fileobj present')

        self.update_header()
        hdr = self._header
        assert isinstance(hdr, Minc2Header)

        # Resolve and validate target storage dtype without mutating header
        raw_dt = hdr.get_data_dtype() if dtype is None else np.dtype(dtype)
        if raw_dt.names is not None or raw_dt.newbyteorder('=') not in hdr._supported_dtypes:
            raise HeaderDataError(
                f'Data dtype {raw_dt} is not supported by {hdr.__class__.__name__}'
            )
        out_dtype = raw_dt.newbyteorder('<')

        affine = self._affine if self._affine is not None else hdr.get_best_affine()
        dim_names, spatial_axes, dimensions = _decompose_minc_affine(affine, self.shape, hdr)
        volume_class, labels = _resolve_minc2_class_and_labels(hdr, out_dtype)

        # Read source voxel data BEFORE modifying/truncating any output target.
        # Preserve raw integer voxels & slice scaling losslessly when writing
        # from a MincImageArrayProxy with matching integer MI_CLASS_REAL dtype.
        proxy_raw: (
            tuple[
                np.ndarray,
                np.ndarray,
                tuple[np.ndarray, tuple[str, ...], np.ndarray, tuple[str, ...]] | None,
            ]
            | None
        ) = None
        data_for_write: ty.Any = None
        dataobj: object = self._dataobj
        if (
            volume_class == 'real___'
            and np.issubdtype(out_dtype, np.integer)
            and isinstance(dataobj, MincImageArrayProxy)
            and dataobj._shape == dataobj._orig_shape
            and dataobj.dtype.names is None
            and dataobj.dtype.newbyteorder('=') == out_dtype.newbyteorder('=')
            and getattr(dataobj.minc_file, '_volume_class', 'real___') == 'real___'
            and tuple(getattr(dataobj.minc_file, '_dim_names', ())) == dim_names
        ):
            mfile = dataobj.minc_file
            validated_proxy = _validate_proxy_raw_scale(
                mfile._get_valid_range(),
                mfile._get_scale_info(),
                self.shape,
                dim_names,
                out_dtype,
            )
            if validated_proxy is not None:
                valid_vr, valid_scale = validated_proxy
                raw_unscaled = dataobj.get_unscaled()
                proxy_raw = (raw_unscaled, valid_vr, valid_scale)
                data_for_write = raw_unscaled
        if proxy_raw is None:
            data_for_write = np.asanyarray(self._dataobj)

        stored, valid_range, scale_info = _quantize_minc_data(
            data_for_write,
            out_dtype,
            dim_names,
            volume_class,
            supported_dtypes=hdr._supported_dtypes,
            proxy_raw=proxy_raw,
        )
        global_attrs = _prepare_minc2_global_attrs(hdr, volume_class)

        def _dump_to_h5(h5f: ty.Any) -> None:
            _write_minc2_h5(
                h5py,
                h5f,
                stored,
                dim_names,
                dimensions,
                global_attrs,
                hdr._info,
                volume_class,
                valid_range,
                scale_info,
                labels,
            )

        if holder.fileobj is not None:
            fobj = holder.fileobj
            buf = io.BytesIO()
            try:
                with h5py.File(buf, 'w', libver=('earliest', 'v108')) as h5f:
                    _dump_to_h5(h5f)
                payload = buf.getvalue()
            finally:
                buf.close()
            if getattr(fobj, 'seekable', lambda: False)():
                fobj.seek(holder.pos)
            fobj.write(payload)
            if holder.pos == 0 and hasattr(fobj, 'truncate'):
                try:
                    fobj.truncate()
                except (OSError, io.UnsupportedOperation):
                    pass
        else:
            assert holder.filename is not None
            fname = os.fspath(holder.filename)
            _, _, trailing = splitext_addext(fname, self._compressed_suffixes)
            is_compressed = bool(trailing)
            if is_compressed or holder.pos != 0:
                buf = io.BytesIO()
                try:
                    with h5py.File(buf, 'w', libver=('earliest', 'v108')) as h5f:
                        _dump_to_h5(h5f)
                    payload = buf.getvalue()
                finally:
                    buf.close()
                with ImageOpener(fname, 'wb') as out_f:
                    if holder.pos != 0:
                        out_f.seek(holder.pos)
                    out_f.write(payload)
            elif self._holds_open_path(fname):
                # Avoid HDF5 error when overwriting an open read-only file handle
                parent_dir = os.path.dirname(os.path.abspath(fname)) or '.'
                fd, tmp_name = tempfile.mkstemp(dir=parent_dir, suffix='.mnc.tmp')
                try:
                    with (
                        os.fdopen(fd, 'w+b') as tmp_f,
                        h5py.File(tmp_f, 'w', libver=('earliest', 'v108')) as h5f,
                    ):
                        _dump_to_h5(h5f)
                    # Close the open HDF5 handle before replacing the target path
                    # (Windows MoveFileExW rejects replacing open files).
                    ty.cast('MincImageArrayProxy', self._dataobj).minc_file.close()
                    os.replace(tmp_name, fname)
                except Exception:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
                    raise
            else:
                # Stream through a Python binary file object so on-disk output is
                # byte-for-byte identical to ``to_bytes()`` / ``to_stream()``.
                with (
                    open(fname, 'w+b') as bin_f,
                    h5py.File(bin_f, 'w', libver=('earliest', 'v108')) as h5f,
                ):
                    _dump_to_h5(h5f)

        # Sync in-memory header with written metadata when no temporary dtype override
        if dtype is None:
            synced_zooms = tuple(
                abs(float(dimensions[n]['step']))
                if 'step' in dimensions[n]
                else (0.0 if n == 'vector_dimension' else 1.0)
                for n in dim_names
            )
            synced_affine = _reconstruct_minc2_affine(dim_names, spatial_axes, dimensions)
            self._header = self.header_class._from_raw_fields(
                data_dtype=out_dtype.newbyteorder('='),
                shape=self.shape,
                zooms=synced_zooms,
                affine=synced_affine,
                dim_names=dim_names,
                spatial_axes=spatial_axes,
                dimensions=dimensions,
                global_attrs=global_attrs,
                info=hdr._info,
                labels=labels,
            )
        self.file_map = file_map


load = Minc2Image.from_filename
save = Minc2Image.instance_to_filename
