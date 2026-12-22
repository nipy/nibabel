# emacs: -*- mode: python-mode; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
#
#   See COPYING file distributed along with the NiBabel package for the
#   copyright and license terms.
#
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
"""Shared base classes and helpers for MINC1 and MINC2 image formats.

This module provides the format-independent MINC infrastructure without
importing either ``nibabel.externals.netcdf`` or ``h5py``, allowing
:mod:`nibabel.minc1` and :mod:`nibabel.minc2` to remain cleanly decoupled
siblings.
"""

from __future__ import annotations

import itertools
import math
import typing as ty
import warnings
from collections.abc import Mapping, Sequence
from numbers import Integral
from threading import RLock

import numpy as np

from . import arrayproxy
from .arraywriters import WriterError
from .filebasedimages import FileBasedHeader, SerializableImage
from .fileslice import canonical_slicers
from .spatialimages import HeaderDataError, SpatialHeader, SpatialImage

if ty.TYPE_CHECKING:
    import io
    from types import TracebackType

    import numpy.typing as npt

    from ._typing import Self, TypeVar
    from .arrayproxy import ArrayLike
    from .fileholders import FileMap
    from .filename_parser import FileSpec

    _DType = TypeVar('_DType', bound=np.dtype[ty.Any])

OutOfRangeMode = ty.Literal['clip', 'extrapolate', 'nan']
_VALID_OUT_OF_RANGE_MODES: tuple[OutOfRangeMode, ...] = ('clip', 'extrapolate', 'nan')

# See
# https://en.wikibooks.org/wiki/MINC/Reference/MINC1-programmers-guide#MINC_specific_convenience_functions
_SPATIAL_DEFAULT_COS: dict[str, tuple[float, float, float]] = {
    'xspace': (1.0, 0.0, 0.0),
    'yspace': (0.0, 1.0, 0.0),
    'zspace': (0.0, 0.0, 1.0),
    'xfrequency': (1.0, 0.0, 0.0),
    'yfrequency': (0.0, 1.0, 0.0),
    'zfrequency': (0.0, 0.0, 1.0),
}
_default_dir_cos = _SPATIAL_DEFAULT_COS

_MINC1_SUPPORTED_DTYPES: frozenset[np.dtype[ty.Any]] = frozenset(
    np.dtype(dt)
    for dt in (
        np.uint8,
        np.int8,
        np.uint16,
        np.int16,
        np.uint32,
        np.int32,
        np.float32,
        np.float64,
    )
)
_MINC2_SUPPORTED_DTYPES: frozenset[np.dtype[ty.Any]] = _MINC1_SUPPORTED_DTYPES | frozenset(
    (np.dtype(np.complex64), np.dtype(np.complex128))
)

_SCALAR_FLOAT_DIM_ATTRS: frozenset[str] = frozenset({'step', 'start', 'width'})
_SCALAR_INT_DIM_ATTRS: frozenset[str] = frozenset({'length'})
_CANONICAL_SPATIAL_NAMES: tuple[str, str, str] = ('xspace', 'yspace', 'zspace')
_SPATIAL_PERMS: tuple[tuple[int, int, int], ...] = tuple(
    ty.cast('tuple[int, int, int]', p) for p in itertools.permutations((0, 1, 2))
)
_SLICE_SCALE_DYNAMIC_RATIO: float = 16.0


class MincError(Exception):
    """Error when reading or parsing MINC files."""


def _encode_minc_bytes(val: str | bytes | bytearray | np.bytes_) -> np.bytes_:
    """Encode string/bytes as a fixed-length ``np.bytes_`` scalar for MINC."""
    if isinstance(val, (bytes, bytearray, np.bytes_)):
        return np.bytes_(bytes(val))
    try:
        return np.bytes_(val.encode('latin-1'))
    except UnicodeEncodeError:
        return np.bytes_(val.encode('utf-8'))


def _decode_attr(val: ty.Any, encoding: str = 'latin-1') -> str:
    """Decode a MINC string attribute to ``str``, stripping NUL padding."""
    if isinstance(val, np.ndarray):
        if val.size == 1:
            val = val.item()
        elif val.dtype.kind == 'S':
            val = val.tobytes()
    if isinstance(val, (bytes, bytearray, np.bytes_)):
        val = bytes(val).decode(encoding)
    elif isinstance(val, np.str_) or not isinstance(val, str):
        val = str(val)
    return val.split('\x00', 1)[0]


def _normalize_attr_value(val: ty.Any, encoding: str = 'latin-1') -> ty.Any:
    """Normalize a raw MINC1/MINC2 attribute value to pure Python or native NumPy."""
    if isinstance(val, (bytes, bytearray, np.bytes_, str, np.str_)):
        return _decode_attr(val, encoding=encoding)
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        return float(val)
    if isinstance(val, (complex, np.complexfloating)):
        return complex(val)
    if isinstance(val, np.ndarray):
        if val.dtype.kind in ('S', 'U'):
            if val.ndim == 0 or val.size == 1:
                return _decode_attr(val, encoding=encoding)
            if val.dtype.kind == 'S' and val.ndim == 1 and val.dtype.itemsize == 1:
                return _decode_attr(val, encoding=encoding)
            return [_decode_attr(item, encoding=encoding) for item in val.flat]
        if val.ndim == 0:
            return _normalize_attr_value(val.item(), encoding=encoding)
        native_dt = val.dtype.newbyteorder('=') if val.dtype.names is None else val.dtype
        return np.array(val, dtype=native_dt, copy=True)
    return val


def _normalize_dim_attrs(
    raw_attrs: Mapping[str, ty.Any] | None,
    length: int,
) -> dict[str, ty.Any]:
    """Normalize raw dimension variable/dataset attributes into a uniform dict."""
    norm: dict[str, ty.Any] = {}
    if raw_attrs is not None:
        for key, raw_val in raw_attrs.items():
            k = str(key)
            val = _normalize_attr_value(raw_val)
            if k in _SCALAR_FLOAT_DIM_ATTRS and isinstance(val, np.ndarray) and val.size == 1:
                val = float(val.item())
            elif k in _SCALAR_INT_DIM_ATTRS and isinstance(val, np.ndarray) and val.size == 1:
                val = int(val.item())
            elif k == 'direction_cosines' and isinstance(val, np.ndarray):
                val = np.array(val, dtype=np.float64, copy=True)
            norm[k] = val
    norm.setdefault('length', int(length))
    return norm


def _as_scalar_float(val: ty.Any) -> float:
    """Extract a Python float from a scalar or 1-element array attribute."""
    arr = np.asarray(val)
    if arr.size != 1:
        raise MincError(f'Expected scalar numeric attribute, got shape {arr.shape}')
    return float(arr.item())


def _get_dim_attr(dim: ty.Any, attr: str, default: ty.Any = None) -> ty.Any:
    """Read an attribute from either a dimension dict or attribute-bearing object."""
    if dim is None:
        return default
    if isinstance(dim, Mapping):
        return dim.get(attr, default)
    return getattr(dim, attr, default)


def _is_spatial_dim(name: str, dim: ty.Any) -> bool:
    """Return True if a MINC dimension represents a spatial (or sfreq) axis."""
    dim_class = _get_dim_attr(dim, 'class')
    if dim_class is not None:
        return _decode_attr(dim_class) in ('spatial', 'sfreq__')
    return name in _SPATIAL_DEFAULT_COS


def _validate_spacing(dim: ty.Any, is_spatial: bool) -> None:
    """Validate MINC dimension ``spacing`` attribute."""
    raw_spacing = _get_dim_attr(dim, 'spacing')
    if raw_spacing is None:
        return
    spacing = _decode_attr(raw_spacing)
    if spacing == 'irregular':
        if is_spatial:
            raise ValueError('Irregular spacing not supported')
    elif spacing != 'regular__':
        warnings.warn(f'Invalid spacing declaration: {spacing}; assuming regular')


def _check_spatial_alignment(name: str, dim: ty.Any) -> None:
    """Warn if a spatial dimension explicitly declares a non-centre alignment."""
    raw_alignment = _get_dim_attr(dim, 'alignment')
    if raw_alignment is None:
        return
    alignment = _decode_attr(raw_alignment)
    if alignment and alignment != 'centre':
        warnings.warn(
            f'Spatial dimension {name!r} has non-centre alignment {alignment!r}; '
            'voxel-center affine convention is used'
        )


def _interpret_nc_numeric(val: ty.Any, ddt: np.dtype[ty.Any]) -> np.ndarray:
    """Reinterpret signed NetCDF integer values as unsigned when ``ddt`` is unsigned."""
    arr = np.asarray(val)
    if np.issubdtype(ddt, np.unsignedinteger) and np.issubdtype(arr.dtype, np.signedinteger):
        u_dtype = np.dtype(f'{arr.dtype.byteorder}u{arr.dtype.itemsize}')
        arr = arr.view(u_dtype)
    return arr


def _extract_valid_range(
    raw_vr: ty.Any,
    raw_vmin: ty.Any,
    raw_vmax: ty.Any,
    ddt: npt.DTypeLike,
    *,
    is_netcdf: bool = False,
) -> np.ndarray:
    """Compute validated ``[dmin, dmax]`` float64 range for a MINC image."""
    dtype = np.dtype(ddt)
    if np.issubdtype(dtype, np.floating):
        finfo = np.finfo(dtype)
        default_min, default_max = float(-finfo.max), float(finfo.max)
        type_min, type_max = default_min, default_max
    elif np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        default_min, default_max = float(info.min), float(info.max)
        type_min, type_max = default_min, default_max
    else:
        return np.array([0.0, 1.0], dtype=np.float64)

    def _conv(val: ty.Any) -> np.ndarray:
        return _interpret_nc_numeric(val, dtype) if is_netcdf else np.asarray(val)

    vr_arr: np.ndarray | None = None
    if raw_vr is not None:
        cand = _conv(raw_vr)
        if cand.ndim == 1 and cand.size == 2:
            vr_arr = cand.astype(np.float64)

    if vr_arr is not None:
        dmin, dmax = float(vr_arr[0]), float(vr_arr[1])
    else:
        dmin = default_min
        if raw_vmin is not None:
            cand_min = _conv(raw_vmin)
            if cand_min.size == 1:
                dmin = float(cand_min.astype(np.float64).item())
        dmax = default_max
        if raw_vmax is not None:
            cand_max = _conv(raw_vmax)
            if cand_max.size == 1:
                dmax = float(cand_max.astype(np.float64).item())

    if dmin > dmax:
        dmin, dmax = dmax, dmin
    if np.issubdtype(dtype, np.integer) and (dmin < type_min or dmax > type_max):
        warnings.warn(
            f'Valid range ({dmin}, {dmax}) outside input data type range ({type_min}, {type_max})'
        )
    return np.array([dmin, dmax], dtype=np.float64)


def _is_empty_sliceobj(sliceobj: ty.Any) -> bool:
    """Return True if ``sliceobj`` is an empty tuple (full-array slice)."""
    return isinstance(sliceobj, tuple) and len(sliceobj) == 0


def _has_scalar_bool(sliceobj: ty.Any) -> bool:
    """Return True if ``sliceobj`` contains a scalar boolean index."""
    items = sliceobj if isinstance(sliceobj, tuple) else (sliceobj,)
    return any(
        isinstance(s, (bool, np.bool_))
        or (isinstance(s, np.ndarray) and s.ndim == 0 and s.dtype.kind == 'b')
        for s in items
    )


def _validate_open_params(
    mmap: bool | ty.Literal['c', 'r'],
    keep_file_open: bool | None,
) -> tuple[bool | ty.Literal['c', 'r'], bool]:
    """Validate ``mmap`` and ``keep_file_open`` loader parameters."""
    if mmap not in (True, False, 'c', 'r'):
        raise ValueError("mmap should be one of {True, False, 'c', 'r'}")
    if keep_file_open is None:
        keep_file_open = arrayproxy.KEEP_FILE_OPEN_DEFAULT
    if keep_file_open not in (True, False):
        raise ValueError('keep_file_open should be one of {None, True, False}')
    return mmap, keep_file_open


def _validate_out_of_range(out_of_range: str) -> OutOfRangeMode:
    """Validate ``out_of_range`` voxel-scaling mode."""
    if out_of_range not in _VALID_OUT_OF_RANGE_MODES:
        raise ValueError(
            f'out_of_range must be one of {_VALID_OUT_OF_RANGE_MODES!r}, got {out_of_range!r}'
        )
    return ty.cast('OutOfRangeMode', out_of_range)


def _positive_h5_slicer(
    sliceobj: ty.Any,
    shape: tuple[int, ...],
) -> tuple[tuple[ty.Any, ...], tuple[ty.Any, ...], tuple[int, ...] | None]:
    """Translate basic slice ``sliceobj`` into a positive-step HDF5 slicer.

    HDF5 hyperslab reads require strictly positive step sizes and do not
    support ``np.newaxis`` (``None``).  This helper decomposes any basic slice
    into a minimal positive-step HDF5 slicer ``h5_slicer`` and a lightweight
    NumPy ``post_slicer`` that reverses negative-step axes and inserts
    ``None`` axes.

    Parameters
    ----------
    sliceobj : object
        Basic (non-fancy) NumPy slice specification.
    shape : tuple of int
        Shape of the target HDF5 dataset.

    Returns
    -------
    h5_slicer : tuple
        Slicer with only non-negative ints and positive-step slices.
    post_slicer : tuple
        Post-read NumPy slicer applying axis reversals and newaxis insertions.
    empty_shape : tuple of int or None
        Exact output shape if any sliced dimension has length 0 (allowing the
        caller to skip HDF5 I/O altogether); otherwise ``None``.
    """
    can_slicers = canonical_slicers(sliceobj, shape)
    h5_slicer: list[ty.Any] = []
    post_slicer: list[ty.Any] = []
    out_shape: list[int] = []
    is_empty = False
    real_ax = 0

    for s in can_slicers:
        if s is None:
            post_slicer.append(None)
            out_shape.append(1)
            continue
        dim_len = shape[real_ax]
        real_ax += 1
        if isinstance(s, Integral):
            idx = int(s)
            if idx < 0 or idx >= dim_len:
                raise IndexError(
                    f'index {idx} is out of bounds for axis {real_ax - 1} with size {dim_len}'
                )
            h5_slicer.append(idx)
            continue
        assert isinstance(s, slice)
        if s.step == 0:
            raise ValueError('slice step cannot be zero')
        if s == slice(None):
            h5_slicer.append(slice(None))
            post_slicer.append(slice(None))
            out_shape.append(dim_len)
            if dim_len == 0:
                is_empty = True
            continue
        start, stop, step = s.indices(dim_len)
        if step > 0:
            count = max(0, (stop - start + step - 1) // step)
            out_shape.append(count)
            if count == 0:
                is_empty = True
                h5_slicer.append(slice(0, 0, 1))
                post_slicer.append(slice(None))
            else:
                h5_slicer.append(slice(start, stop, step))
                post_slicer.append(slice(None))
        else:
            count = max(0, (start - stop - step - 1) // (-step))
            out_shape.append(count)
            if count == 0:
                is_empty = True
                h5_slicer.append(slice(0, 0, 1))
                post_slicer.append(slice(None))
            else:
                first = start + (count - 1) * step
                h5_slicer.append(slice(first, start + 1, -step))
                post_slicer.append(slice(None, None, -1))

    return tuple(h5_slicer), tuple(post_slicer), (tuple(out_shape) if is_empty else None)


def _meta_values_equal(a: ty.Any, b: ty.Any) -> bool:
    """Deeply compare metadata structures containing NumPy arrays and nested dicts."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)):
            return False
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        if a.dtype.kind in ('f', 'c') and a.dtype.names is None:
            return bool(np.array_equal(a, b, equal_nan=True))
        return bool(np.array_equal(a, b))
    if isinstance(a, Mapping) or isinstance(b, Mapping):
        if not (isinstance(a, Mapping) and isinstance(b, Mapping)):
            return False
        if a.keys() != b.keys():
            return False
        return all(_meta_values_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            return False
        return all(_meta_values_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        if np.isnan(a) and np.isnan(b):
            return True
        return bool(a == b)
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    return bool(a == b)


def _deep_copy_meta(obj: ty.Any) -> ty.Any:
    """Deeply copy nested metadata dicts, lists, tuples, and NumPy arrays."""
    if isinstance(obj, np.ndarray):
        return obj.copy()
    if isinstance(obj, Mapping):
        return {k: _deep_copy_meta(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_deep_copy_meta(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_deep_copy_meta(v) for v in obj)
    return obj


def _decompose_minc_affine(
    affine: npt.ArrayLike,
    shape: Sequence[int],
    header: MincHeader,
) -> tuple[tuple[str, ...], tuple[int, int, int], dict[str, dict[str, ty.Any]]]:
    """Decompose a 4x4 affine and image shape into MINC dimension geometry.

    Parameters
    ----------
    affine : (4, 4) array-like
        Voxel-to-world RAS+ affine matrix.
    shape : sequence of int
        Image array shape (must have ``len(shape) >= 3``).
    header : MincHeader
        Source MINC header providing existing ``dim_names``, ``dimensions``,
        and non-spatial ``zooms`` when available.

    Returns
    -------
    dim_names : tuple of str
        Unique MINC dimension names in file axis order.
    spatial_axes : tuple of 3 ints
        Axis indices corresponding to the three spatial dimensions.
    dimensions : dict of {str: dict}
        Per-dimension normalized attribute dicts ready for MINC writing.

    Raises
    ------
    MincError
        If ``len(shape) < 3``, ``affine`` is not a finite 4x4 matrix, or its
        spatial 3x3 submatrix is singular.
    ValueError
        If a spatial dimension explicitly declares ``spacing == 'irregular'``.
    """
    shape_t = tuple(int(s) for s in shape)
    ndim = len(shape_t)
    if ndim < 3:
        raise MincError(f'MINC requires at least 3 dimensions, got shape {shape_t}')

    aff = np.asarray(affine, dtype=np.float64)
    if aff.shape != (4, 4) or not np.all(np.isfinite(aff)):
        raise MincError(f'Affine must be a finite (4, 4) matrix, got shape {aff.shape}')

    mat = aff[:3, :3]
    origin = aff[:3, 3]
    col_norms = np.linalg.norm(mat, axis=0)
    if np.any(col_norms == 0.0) or not np.all(np.isfinite(col_norms)):
        raise MincError('Spatial affine matrix is singular')
    r_pos = mat / col_norms
    if abs(float(np.linalg.det(r_pos))) < 1e-12:
        raise MincError('Spatial affine matrix is singular')

    # Preserve header.dim_names if length == ndim, unique, and has 3 spatial dims
    hdr_dims = header._dimensions
    dim_names: tuple[str, ...]
    spatial_axes: tuple[int, int, int]
    preserved = False
    if (
        header._dim_names is not None
        and len(header._dim_names) == ndim
        and len(set(header._dim_names)) == ndim
    ):
        cand_spatial = tuple(
            i
            for i, name in enumerate(header._dim_names)
            if _is_spatial_dim(name, hdr_dims.get(name))
        )
        if len(cand_spatial) == 3:
            dim_names = header._dim_names
            spatial_axes = (cand_spatial[0], cand_spatial[1], cand_spatial[2])
            preserved = True

    if not preserved:
        # Pick unique ('xspace', 'yspace', 'zspace') by max anatomical alignment
        abs_r = np.abs(r_pos)
        best_perm = max(
            _SPATIAL_PERMS,
            key=lambda p: float(abs_r[p[0], 0] + abs_r[p[1], 1] + abs_r[p[2], 2]),
        )
        synth_names: list[str] = [_CANONICAL_SPATIAL_NAMES[w] for w in best_perm]
        if ndim >= 4:
            synth_names.append('time')
        synth_names.extend(f'dim{k}' for k in range(4, ndim))
        dim_names = tuple(synth_names)
        spatial_axes = (0, 1, 2)

    # Compute unit direction_cosines, signed steps, and starts for the 3 spatial dims
    r_unit = np.empty((3, 3), dtype=np.float64)
    spatial_steps = np.empty((3,), dtype=np.float64)
    for i, ax in enumerate(spatial_axes):
        name = dim_names[ax]
        existing = hdr_dims.get(name, {})
        ref_cos: np.ndarray | None = None
        if 'direction_cosines' in existing:
            cand_cos = np.asarray(existing['direction_cosines'], dtype=np.float64)
            if cand_cos.shape == (3,) and np.all(np.isfinite(cand_cos)):
                cnorm = float(np.linalg.norm(cand_cos))
                if cnorm > 0.0:
                    ref_cos = cand_cos / cnorm
        if ref_cos is None:
            if name in _SPATIAL_DEFAULT_COS:
                ref_cos = np.asarray(_SPATIAL_DEFAULT_COS[name], dtype=np.float64)
            else:
                ref_cos = np.zeros((3,), dtype=np.float64)
                ref_cos[i] = 1.0
        col = mat[:, i]
        dot = float(np.dot(col, ref_cos))
        sign = -1.0 if dot < 0.0 else 1.0
        step_i = sign * float(col_norms[i])
        cos_i = col / step_i
        # Canonicalize -0.0 to 0.0 for clean round-trip equality
        cos_i = np.where(cos_i == 0.0, 0.0, cos_i)
        spatial_steps[i] = 0.0 if step_i == 0.0 else step_i
        r_unit[:, i] = cos_i

    try:
        spatial_starts = np.linalg.solve(r_unit, origin)
    except np.linalg.LinAlgError as err:
        raise MincError('Spatial affine matrix is singular') from err
    spatial_starts = np.where(spatial_starts == 0.0, 0.0, spatial_starts)

    # Build per-dimension attribute dicts
    spatial_pos = {ax: idx for idx, ax in enumerate(spatial_axes)}
    hdr_zooms = header.get_zooms()
    dimensions: dict[str, dict[str, ty.Any]] = {}
    for ax, name in enumerate(dim_names):
        length = shape_t[ax]
        dim_dict: dict[str, ty.Any] = _deep_copy_meta(hdr_dims.get(name, {}))
        dim_dict['length'] = length

        if ax in spatial_pos:
            sp_i = spatial_pos[ax]
            if dim_dict.get('spacing') == 'irregular':
                raise ValueError('Irregular spacing not supported')
            dim_dict['spacing'] = 'regular__'
            dim_dict.pop('offsets', None)
            dim_dict.pop('widths', None)
            dim_dict['step'] = float(spatial_steps[sp_i])
            dim_dict['start'] = float(spatial_starts[sp_i])
            dim_dict['direction_cosines'] = r_unit[:, sp_i].copy()
            dim_dict.setdefault('class', 'sfreq__' if name.endswith('frequency') else 'spatial')
            dim_dict.setdefault('alignment', 'centre')
            dim_dict.setdefault('units', 'mm')
            dim_dict.setdefault('varid', 'MINC standard variable')
            dim_dict.setdefault('vartype', 'dimension____')
            dim_dict.setdefault('version', 'MINC Version    1.0')
        elif name == 'vector_dimension':
            # libminc stores only length on vector_dimension (record dim)
            dim_dict.pop('offsets', None)
            dim_dict.pop('widths', None)
        else:
            # Handle irregular non-spatial dims if valid offsets match length
            is_irreg = dim_dict.get('spacing') == 'irregular'
            if is_irreg:
                raw_off = dim_dict.get('offsets')
                if raw_off is not None:
                    off_arr = np.asarray(raw_off, dtype=np.float64)
                    if off_arr.ndim == 1 and off_arr.shape[0] == length:
                        dim_dict['offsets'] = off_arr.copy()
                        dim_dict['dimorder'] = name
                    else:
                        is_irreg = False
                        dim_dict.pop('offsets', None)
                        dim_dict.pop('widths', None)
                else:
                    is_irreg = False
                    dim_dict.pop('widths', None)
                if is_irreg and 'widths' in dim_dict:
                    w_arr = np.asarray(dim_dict['widths'], dtype=np.float64)
                    if w_arr.ndim == 1 and w_arr.shape[0] == length:
                        dim_dict['widths'] = w_arr.copy()
                    else:
                        dim_dict.pop('widths', None)
            if not is_irreg:
                dim_dict['spacing'] = 'regular__'
                dim_dict.pop('offsets', None)
                dim_dict.pop('widths', None)

            zoom_val = float(hdr_zooms[ax]) if ax < len(hdr_zooms) else 1.0
            if 'step' in dim_dict:
                prev_step = _as_scalar_float(dim_dict['step'])
                if abs(prev_step) != zoom_val and ax < len(hdr_zooms):
                    step_ns = math.copysign(zoom_val, prev_step) if prev_step != 0.0 else zoom_val
                else:
                    step_ns = prev_step
            else:
                step_ns = zoom_val
            dim_dict['step'] = 0.0 if step_ns == 0.0 else float(step_ns)
            if 'start' in dim_dict:
                st_ns = _as_scalar_float(dim_dict['start'])
                dim_dict['start'] = 0.0 if st_ns == 0.0 else st_ns
            else:
                dim_dict['start'] = 0.0
            dim_dict.setdefault('class', 'time___' if name == 'time' else 'user___')
            dim_dict.setdefault('alignment', 'centre')
            dim_dict.setdefault('units', 's' if name == 'time' else '')
            dim_dict.setdefault('varid', 'MINC standard variable')
            dim_dict.setdefault('vartype', 'dimension____')
            dim_dict.setdefault('version', 'MINC Version    1.0')

        dimensions[name] = dim_dict

    return dim_names, spatial_axes, dimensions


def _quantize_float_block(
    arr_f: np.ndarray,
    imin: float,
    imax: float,
    out_dtype: np.dtype[ty.Any],
) -> np.ndarray:
    """Linearly quantize a float64 block into integer ``out_dtype`` range."""
    info = np.iinfo(out_dtype)
    dmin = float(info.min)
    dmax = float(info.max)
    if imin == imax or arr_f.size == 0:
        return np.full(arr_f.shape, info.min, dtype=out_dtype)
    span = imax - imin
    if np.isfinite(span) and span != 0.0:
        t = (arr_f - imin) / span
    else:
        half_span = 0.5 * imax - 0.5 * imin
        t = (0.5 * arr_f - 0.5 * imin) / half_span
    q = dmin + t * (dmax - dmin)
    # Map non-finite inputs deterministically before rounding/casting
    q = np.where(np.isnan(arr_f), dmin, q)
    q = np.where(np.isposinf(arr_f), dmax, q)
    q = np.where(np.isneginf(arr_f), dmin, q)
    np.rint(q, out=q)
    np.clip(q, dmin, dmax, out=q)
    return q.astype(out_dtype)


def _validate_proxy_raw_scale(
    raw_vr: npt.ArrayLike,
    raw_scale: tuple[np.ndarray, tuple[str, ...], np.ndarray, tuple[str, ...]] | None,
    shape: tuple[int, ...],
    dim_names: tuple[str, ...],
    out_dtype: np.dtype[ty.Any],
) -> (
    tuple[
        np.ndarray,
        tuple[np.ndarray, tuple[str, ...], np.ndarray, tuple[str, ...]],
    ]
    | None
):
    """Validate whether raw proxy integer voxels and scaling can be copied losslessly.

    Returns normalized ``(valid_range, scale_info)`` ready for writing, or
    ``None`` when the caller must fall back to quantizing scaled real values
    (e.g. degenerate ``dmin == dmax``, out-of-dtype ``valid_range``, non-finite
    bounds, or mismatched scaling array dimensions/shapes).
    """
    info = np.iinfo(out_dtype)
    dmin = float(info.min)
    dmax = float(info.max)

    vr_arr = np.asarray(raw_vr, dtype=np.float64)
    if vr_arr.shape != (2,) or not bool(np.all(np.isfinite(vr_arr))):
        return None
    raw_dmin, raw_dmax = float(vr_arr[0]), float(vr_arr[1])
    if not (raw_dmin < raw_dmax and raw_dmin >= dmin and raw_dmax <= dmax):
        return None
    norm_vr = np.array([raw_dmin, raw_dmax], dtype=np.float64)

    if raw_scale is None:
        return (
            norm_vr,
            (
                np.array(0.0, dtype=np.float64),
                (),
                np.array(1.0, dtype=np.float64),
                (),
            ),
        )

    def _norm_one_scale(
        arr_in: npt.ArrayLike,
        dims_in: Sequence[str],
    ) -> tuple[np.ndarray, tuple[str, ...]] | None:
        arr = np.asarray(arr_in, dtype=np.float64)
        dims = tuple(str(d) for d in dims_in)
        if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
            return None
        if arr.ndim == 0:
            if len(dims) != 0:
                return None
            return np.array(float(arr.item()), dtype=np.float64), ()
        if arr.size == 1:
            if len(dims) == 0:
                return np.array(float(arr.item()), dtype=np.float64), ()
            if (
                len(dims) != arr.ndim
                or len(set(dims)) != len(dims)
                or any(d not in dim_names for d in dims)
                or tuple(shape[dim_names.index(d)] for d in dims) != arr.shape
            ):
                return None
            return np.array(float(arr.item()), dtype=np.float64), ()
        if len(dims) == 0:
            if arr.ndim > len(dim_names):
                return None
            dims = dim_names[: arr.ndim]
        if (
            len(dims) != arr.ndim
            or len(set(dims)) != len(dims)
            or any(d not in dim_names for d in dims)
            or tuple(shape[dim_names.index(d)] for d in dims) != arr.shape
        ):
            return None
        return arr, dims

    imin_a, imin_d, imax_a, imax_d = raw_scale
    imin_norm = _norm_one_scale(imin_a, imin_d)
    imax_norm = _norm_one_scale(imax_a, imax_d)
    if imin_norm is None or imax_norm is None:
        return None
    return norm_vr, (imin_norm[0], imin_norm[1], imax_norm[0], imax_norm[1])


def _quantize_minc_data(
    data: npt.ArrayLike,
    out_dtype: npt.DTypeLike,
    dim_names: tuple[str, ...],
    volume_class: str,
    *,
    supported_dtypes: frozenset[np.dtype[ty.Any]] = _MINC2_SUPPORTED_DTYPES,
    proxy_raw: tuple[
        np.ndarray,
        np.ndarray,
        tuple[np.ndarray, tuple[str, ...], np.ndarray, tuple[str, ...]] | None,
    ]
    | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    tuple[np.ndarray, tuple[str, ...], np.ndarray, tuple[str, ...]] | None,
]:
    """Prepare voxel payload, ``valid_range``, and scaling arrays for MINC writing.

    Parameters
    ----------
    data : array-like
        Scaled voxel array (unused when ``proxy_raw`` provides lossless raw
        integer voxels).
    out_dtype : numpy dtype specifier
        Requested storage dtype (must belong to ``supported_dtypes``).
    dim_names : tuple of str
        File-order dimension names matching the data shape.
    volume_class : str
        Effective MINC volume class (``'real___'``, ``'integer'``, ``'label__'``,
        or ``'complex'``).
    supported_dtypes : frozenset of np.dtype, optional
        Allowed native storage dtypes.
    proxy_raw : tuple or None, optional
        Optional ``(raw_unscaled, valid_range, scale_info)`` fast-path tuple
        from an existing :class:`MincImageArrayProxy` with matching integer
        storage dtype to preserve raw voxels and per-slice scaling losslessly.

    Returns
    -------
    stored : ndarray
        Little-endian array ready to write to the HDF5 dataset (structured
        ``('real', 'imag')`` compound for ``complex``).
    valid_range : (2,) float64 ndarray
        Validated ``[vmin, vmax]`` range attribute for the image dataset.
    scale_info : tuple or None
        ``(imin_arr, imin_dims, imax_arr, imax_dims)`` for ``MI_CLASS_REAL``,
        or ``None`` for non-real classes (``integer``, ``label__``, ``complex``).
    """
    try:
        dt_in = np.dtype(out_dtype)
    except TypeError as err:
        raise HeaderDataError(f'Invalid data dtype {out_dtype!r}') from err
    if dt_in.names is not None or dt_in.newbyteorder('=') not in supported_dtypes:
        raise HeaderDataError(f'Data dtype {dt_in} is not supported for MINC writing')
    dt = dt_in.newbyteorder('<')

    # Complex storage: HDF5 compound [('real', '<f4'|'<f8'), ('imag', '<f4'|'<f8')]
    if volume_class == 'complex' or np.issubdtype(dt, np.complexfloating):
        if not np.issubdtype(dt, np.complexfloating):
            raise HeaderDataError(f'Complex volume class requires complex dtype, got {dt}')
        arr_c = np.asarray(data, dtype=dt)
        base_f = np.dtype('<f4') if dt.itemsize == 8 else np.dtype('<f8')
        comp_dt = np.dtype([('real', base_f), ('imag', base_f)])
        stored = np.empty(arr_c.shape, dtype=comp_dt)
        stored['real'] = arr_c.real
        stored['imag'] = arr_c.imag
        finfo = np.finfo(base_f)
        vr = np.array([float(-finfo.max), float(finfo.max)], dtype=np.float64)
        return stored, vr, None

    # Floating-point storage: store unscaled, preserving NaNs/values
    if np.issubdtype(dt, np.floating):
        arr_raw = np.asarray(data)
        if np.issubdtype(arr_raw.dtype, np.complexfloating):
            raise WriterError(f'Cannot cast complex data to real floating dtype {dt}')
        arr_flt = arr_raw.astype(dt, copy=False)
        finite = arr_flt[np.isfinite(arr_flt)]
        if finite.size > 0:
            vmin = float(np.min(finite))
            vmax = float(np.max(finite))
            vr = np.array([vmin, vmax], dtype=np.float64)
        else:
            vr = np.array([0.0, 1.0], dtype=np.float64)
        if volume_class == 'real___':
            scale_info = (
                np.array(vr[0], dtype=np.float64),
                (),
                np.array(vr[1], dtype=np.float64),
                (),
            )
            return arr_flt, vr, scale_info
        return arr_flt, vr, None

    # Integer storage
    info = np.iinfo(dt)
    dmin = float(info.min)
    dmax = float(info.max)
    vr = np.array([dmin, dmax], dtype=np.float64)

    # Unscaled integer / label classes (no image-min / image-max)
    if volume_class in ('integer', 'label__'):
        arr = np.asarray(data)
        if arr.size == 0:
            return np.empty(arr.shape, dtype=dt), vr, None
        if np.issubdtype(arr.dtype, np.complexfloating):
            raise WriterError(f'Cannot cast complex data to integer dtype {dt}')
        if np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_:
            if int(np.min(arr)) < info.min or int(np.max(arr)) > info.max:
                raise WriterError(
                    f'Data values outside range [{info.min}, {info.max}] for dtype {dt}'
                )
            return arr.astype(dt, copy=False), vr, None
        arr_f = np.asarray(arr, dtype=np.float64)
        if not np.all(np.isfinite(arr_f)):
            raise WriterError(f'Cannot store non-finite values in integer dtype {dt}')
        rounded = np.rint(arr_f)
        if float(np.min(rounded)) < dmin or float(np.max(rounded)) > dmax:
            raise WriterError(f'Data values outside range [{info.min}, {info.max}] for dtype {dt}')
        return rounded.astype(dt), vr, None

    # MI_CLASS_REAL with integer storage
    # Lossless fast path from existing MincImageArrayProxy with matching integer dtype
    if proxy_raw is not None:
        raw_arr, raw_vr, raw_scale = proxy_raw
        raw_arr_dt = np.asarray(raw_arr, dtype=dt)
        validated = _validate_proxy_raw_scale(raw_vr, raw_scale, raw_arr_dt.shape, dim_names, dt)
        if validated is not None:
            norm_vr, norm_scale = validated
            return raw_arr_dt, norm_vr, norm_scale

    arr = np.asarray(data)
    if arr.size == 0:
        return (
            np.empty(arr.shape, dtype=dt),
            vr,
            (
                np.array(0.0, dtype=np.float64),
                (),
                np.array(1.0, dtype=np.float64),
                (),
            ),
        )
    if np.issubdtype(arr.dtype, np.complexfloating):
        raise WriterError(f'Cannot cast complex data to integer dtype {dt}')

    # Exact integer identity preservation when integer/bool data fits in target dtype
    if (
        (np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_)
        and int(np.min(arr)) >= info.min
        and int(np.max(arr)) <= info.max
    ):
        return (
            arr.astype(dt, copy=False),
            vr,
            (
                np.array(dmin, dtype=np.float64),
                (),
                np.array(dmax, dtype=np.float64),
                (),
            ),
        )

    arr_f = np.asarray(arr, dtype=np.float64)
    finite_mask = np.isfinite(arr_f)
    if not np.any(finite_mask):
        return (
            np.full(arr_f.shape, info.min, dtype=dt),
            vr,
            (
                np.array(0.0, dtype=np.float64),
                (),
                np.array(1.0, dtype=np.float64),
                (),
            ),
        )

    finite_vals = arr_f[finite_mask]
    gmin = float(np.min(finite_vals))
    gmax = float(np.max(finite_vals))

    # Exact integer identity preservation for finite integer-valued float arrays fitting in dtype
    if (
        bool(np.all(finite_mask))
        and gmin >= dmin
        and gmax <= dmax
        and bool(np.array_equal(arr_f, np.trunc(arr_f)))
    ):
        return (
            arr_f.astype(dt),
            vr,
            (
                np.array(dmin, dtype=np.float64),
                (),
                np.array(dmax, dtype=np.float64),
                (),
            ),
        )

    if gmin == gmax:
        return (
            np.full(arr_f.shape, info.min, dtype=dt),
            vr,
            (
                np.array(gmin, dtype=np.float64),
                (),
                np.array(gmax, dtype=np.float64),
                (),
            ),
        )

    # Use per-slice scaling along axis 0 when slice dynamic range varies sharply
    use_slice_scaling = False
    grange = gmax - gmin
    smins: np.ndarray | None = None
    smaxs: np.ndarray | None = None
    if arr_f.ndim >= 3 and arr_f.shape[0] > 1 and np.isfinite(grange) and grange > 0.0:
        n_slices = arr_f.shape[0]
        smins = np.empty(n_slices, dtype=np.float64)
        smaxs = np.empty(n_slices, dtype=np.float64)
        for idx in range(n_slices):
            sl = arr_f[idx]
            sl_fin = sl[np.isfinite(sl)]
            if sl_fin.size > 0:
                smins[idx] = float(np.min(sl_fin))
                smaxs[idx] = float(np.max(sl_fin))
            else:
                smins[idx] = 0.0
                smaxs[idx] = 0.0
        spans = smaxs - smins
        pos_spans = spans[spans > 0.0]
        if pos_spans.size > 0 and (grange / float(np.min(pos_spans))) > _SLICE_SCALE_DYNAMIC_RATIO:
            use_slice_scaling = True

    if use_slice_scaling:
        assert smins is not None and smaxs is not None
        stored = np.empty(arr_f.shape, dtype=dt)
        for idx in range(arr_f.shape[0]):
            stored[idx] = _quantize_float_block(
                arr_f[idx], float(smins[idx]), float(smaxs[idx]), dt
            )
        scale_dims = (dim_names[0],)
        return stored, vr, (smins, scale_dims, smaxs, scale_dims)

    stored = _quantize_float_block(arr_f, gmin, gmax, dt)
    return (
        stored,
        vr,
        (
            np.array(gmin, dtype=np.float64),
            (),
            np.array(gmax, dtype=np.float64),
            (),
        ),
    )


class _NoCloseWrapper:
    """File-like proxy delegating I/O while suppressing ``close()``."""

    def __init__(self, fobj: ty.Any) -> None:
        self._fobj = fobj

    def read(self, *args: ty.Any, **kwargs: ty.Any) -> bytes:
        return self._fobj.read(*args, **kwargs)

    def seek(self, *args: ty.Any, **kwargs: ty.Any) -> int:
        return self._fobj.seek(*args, **kwargs)

    def tell(self) -> int:
        return self._fobj.tell()

    def readable(self) -> bool:
        return bool(getattr(self._fobj, 'readable', lambda: True)())

    def seekable(self) -> bool:
        return bool(getattr(self._fobj, 'seekable', lambda: True)())

    def flush(self) -> None:
        pass

    @property
    def closed(self) -> bool:
        return bool(self._fobj.closed)

    def close(self) -> None:
        pass


class _MincBaseFile:
    """Shared base class for MINC1 and MINC2 file wrappers.

    Provides format-independent spatial affine calculation, zoom extraction,
    real-value intensity scaling (including slice-wise ``image-min`` /
    ``image-max`` normalization and ``out_of_range`` policies), and normalized
    metadata accessors.
    """

    _dim_names: tuple[str, ...]
    _spatial_dims: list[str]
    _dimensions: dict[str, dict[str, ty.Any]]
    _global_attrs: dict[str, ty.Any]
    _info: dict[str, ty.Any]
    _labels: dict[int, str] | None
    _volume_class: str

    def close(self) -> None:
        """Release resources and close the underlying file if owned."""
        raise NotImplementedError

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def _get_spatial_axes(self) -> tuple[int, ...]:
        """Return tuple of axis indices corresponding to spatial dimensions."""
        spatial_set = set(self._spatial_dims)
        return tuple(i for i, name in enumerate(self._dim_names) if name in spatial_set)

    def get_data_dtype(self) -> np.dtype[ty.Any]:
        """Return storage NumPy dtype of the image voxel dataset."""
        raise NotImplementedError

    def get_data_shape(self) -> tuple[int, ...]:
        """Return shape tuple of the image voxel dataset."""
        raise NotImplementedError

    def _get_valid_range(self) -> np.ndarray:
        """Return ``[dmin, dmax]`` float64 valid voxel range."""
        raise NotImplementedError

    def _get_scale_info(
        self,
    ) -> tuple[np.ndarray, tuple[str, ...], np.ndarray, tuple[str, ...]] | None:
        """Return ``(imin_arr, imin_dims, imax_arr, imax_dims)`` or ``None``."""
        raise NotImplementedError

    def get_unscaled_data(self, sliceobj: ty.Any = ()) -> np.ndarray | np.generic:
        """Return raw unscaled voxel data for ``sliceobj`` as an isolated copy."""
        raise NotImplementedError

    def get_header_metadata(self) -> dict[str, ty.Any]:
        """Return normalized metadata dictionary for :class:`MincHeader` construction."""
        return {
            'dimensions': self._dimensions,
            'global_attrs': self._global_attrs,
            'info': self._info,
            'labels': self._labels,
        }

    def get_zooms(self) -> tuple[float, ...]:
        """Return absolute voxel sizes along each file-order dimension."""
        zooms: list[float] = []
        spatial_set = set(self._spatial_dims)
        for name in self._dim_names:
            dim = self._dimensions.get(name, {})
            if 'step' in dim:
                step = _as_scalar_float(dim['step'])
            elif name == 'vector_dimension':
                step = 0.0
            else:
                step = 1.0
            if name in spatial_set:
                if not np.isfinite(step) or step == 0.0:
                    raise MincError(f'Invalid step {step!r} for spatial dimension {name!r}')
            elif not np.isfinite(step):
                raise MincError(f'Invalid non-finite step {step!r} for dimension {name!r}')
            zooms.append(abs(step))
        return tuple(zooms)

    def get_affine(self) -> np.ndarray:
        """Return 4x4 RAS+ voxel-to-world affine matrix."""
        nspatial = len(self._spatial_dims)
        if nspatial != 3:
            raise MincError(f'Image does not have 3 spatial dimensions (got {nspatial})')
        rot_mat = np.eye(3, dtype=np.float64)
        steps = np.zeros((3,), dtype=np.float64)
        starts = np.zeros((3,), dtype=np.float64)
        for i, name in enumerate(self._spatial_dims):
            dim = self._dimensions.get(name, {})
            if 'direction_cosines' in dim:
                cos = np.asarray(dim['direction_cosines'], dtype=np.float64)
            elif name in _SPATIAL_DEFAULT_COS:
                cos = np.asarray(_SPATIAL_DEFAULT_COS[name], dtype=np.float64)
            else:
                raise MincError(f'Spatial dimension {name!r} is missing direction_cosines')
            if cos.shape != (3,) or not np.all(np.isfinite(cos)):
                raise MincError(f'Invalid direction_cosines {cos!r} for dimension {name!r}')
            norm = float(np.linalg.norm(cos))
            if norm == 0.0:
                raise MincError(f'Zero direction_cosines vector for dimension {name!r}')
            rot_mat[:, i] = cos / norm
            step = _as_scalar_float(dim['step']) if 'step' in dim else 1.0
            start = _as_scalar_float(dim['start']) if 'start' in dim else 0.0
            if not np.isfinite(step) or step == 0.0:
                raise MincError(f'Invalid step {step!r} for spatial dimension {name!r}')
            if not np.isfinite(start):
                raise MincError(f'Invalid start {start!r} for spatial dimension {name!r}')
            steps[i] = step
            starts[i] = start
        origin = np.dot(rot_mat, starts)
        aff = np.eye(4, dtype=np.float64)
        aff[:3, :3] = rot_mat * steps
        aff[:3, 3] = origin
        return aff

    def _slice_scale_array(
        self,
        arr: npt.ArrayLike,
        var_dims: Sequence[str],
        sliceobj: ty.Any,
        shape: tuple[int, ...],
    ) -> float | np.ndarray:
        """Slice and broadcast-align a scale array (`image-min` or `image-max`)."""
        arr_f = np.asarray(arr, dtype=np.float64)
        dims = tuple(var_dims)
        if len(dims) == 0:
            if arr_f.ndim == 0:
                return float(arr_f.item())
            if arr_f.ndim == 1 and arr_f.shape == (1,) and (len(shape) == 0 or shape[0] != 1):
                return float(arr_f.item())
            if arr_f.ndim > len(self._dim_names):
                raise MincError('Scaling variable has more dimensions than image')
            # HDF5-rank prefix fallback when dimorder is omitted (DS-12)
            dims = tuple(self._dim_names[: arr_f.ndim])

        if len(dims) != arr_f.ndim:
            raise MincError(
                f'Scaling variable dimensions {dims} do not match array ndim {arr_f.ndim}'
            )
        if len(set(dims)) != len(dims):
            raise MincError(f'Duplicate dimensions in scaling variable: {dims}')

        var_axes: list[int] = []
        for k, dname in enumerate(dims):
            if dname not in self._dim_names:
                raise MincError(
                    f'Scaling dimension {dname!r} not in image dimensions {self._dim_names}'
                )
            ax = self._dim_names.index(dname)
            if arr_f.shape[k] != shape[ax]:
                raise MincError(
                    f'Scaling variable axis {k} ({dname!r}) has length {arr_f.shape[k]}, '
                    f'expected {shape[ax]}'
                )
            var_axes.append(ax)

        can_slicers = canonical_slicers(sliceobj, shape)
        img_slicers = [s for s in can_slicers if s is not None]
        assert len(img_slicers) == len(shape)

        arr_slicer = tuple(img_slicers[ax] for ax in var_axes)
        sliced = np.asarray(arr_f[arr_slicer], dtype=np.float64)

        kept_img_axes = [ax for ax in var_axes if not isinstance(img_slicers[ax], Integral)]
        if len(kept_img_axes) > 1:
            order = [int(i) for i in np.argsort(kept_img_axes)]
            if order != list(range(len(order))):
                sliced = np.transpose(sliced, order)
                kept_img_axes = [kept_img_axes[i] for i in order]

        kept_set = set(kept_img_axes)
        expand_slicer: list[slice | None] = []
        img_ax = 0
        for s in can_slicers:
            if s is None:
                expand_slicer.append(None)
            else:
                if not isinstance(s, Integral):
                    expand_slicer.append(slice(None) if img_ax in kept_set else None)
                img_ax += 1
        return sliced[tuple(expand_slicer)] if expand_slicer else sliced[()]

    def _normalize(
        self,
        data: np.ndarray | np.generic,
        sliceobj: ty.Any = (),
        *,
        out_of_range: OutOfRangeMode = 'clip',
        dtype: npt.DTypeLike | None = None,
    ) -> np.ndarray | np.generic:
        """Apply MINC real-value scaling to sliced raw voxel data.

        MINC normalization maps integer voxels from ``valid_range`` onto the
        real range given by ``image-min`` and ``image-max``.  Floating-point
        and non-real MINC2 volume classes (``integer``, ``label__``,
        ``complex``, ``array__``) are returned unscaled.

        Parameters
        ----------
        data : ndarray or numpy scalar
            Raw voxel data after applying ``sliceobj`` to the full dataset.
        sliceobj : tuple or slice specifier, optional
            Slice specification that produced ``data``.  An empty tuple means
            the full volume.
        out_of_range : {'clip', 'extrapolate', 'nan'}, optional
            Policy for integer voxels outside ``[valid_min, valid_max]``:

            * ``'clip'`` (default): clamp voxels to ``[valid_min, valid_max]``
              before scaling.
            * ``'extrapolate'``: apply linear scaling without clamping
              (matching ``libminc2`` ``miget_real_value_hyperslab``).
            * ``'nan'``: mask voxels strictly outside ``[valid_min, valid_max]``
              to ``np.nan`` (matching ``mincstats`` / ICV behavior).
        dtype : numpy dtype specifier, optional
            Hint for target output dtype.  When a 32-bit floating-point target
            is requested and representable without overflow, scaling is
            performed directly in ``float32`` to avoid allocating a full-volume
            ``float64`` intermediate.

        Returns
        -------
        scaled : ndarray or numpy scalar
            Normalized voxel data.
        """
        out_of_range = _validate_out_of_range(out_of_range)
        vclass = getattr(self, '_volume_class', 'real___')
        raw_dt = np.dtype(data.dtype)
        target_dt = None if dtype is None else np.dtype(dtype)

        # Structured compound dtypes (MINC2 complex or uniform record)
        if raw_dt.names is not None:
            data_arr = np.asarray(data)
            if raw_dt.names == ('real', 'imag'):
                assert raw_dt.fields is not None
                r_dt = raw_dt.fields['real'][0]
                i_dt = raw_dt.fields['imag'][0]
                if r_dt.kind == 'f' and i_dt.kind == 'f' and r_dt.itemsize == 4:
                    out_dt: type[np.complexfloating[ty.Any, ty.Any]] = np.complex64
                else:
                    out_dt = np.complex128
                if data_arr.ndim == 0:
                    return out_dt(
                        complex(float(data_arr['real'].item()), float(data_arr['imag'].item()))
                    )
                out = np.empty(data_arr.shape, dtype=out_dt)
                out.real = data_arr['real']
                out.imag = data_arr['imag']
                return out
            # MI_CLASS_UNIFORM_RECORD ('array__') or other structured dtype
            if np.ndim(data) == 0:
                return data.copy()
            return np.array(data, copy=True)

        # Floating-point and native complex data are returned unscaled as native-endian copy
        if np.issubdtype(raw_dt, np.inexact):
            native_dt = raw_dt.newbyteorder('=')
            if np.ndim(data) == 0:
                return native_dt.type(data)
            if target_dt is not None and target_dt.kind == 'f' and raw_dt.kind == 'f':
                return np.array(data, dtype=target_dt, copy=True)
            return np.array(data, dtype=native_dt, copy=True)

        # Unscaled non-real MINC2 volume classes (integer, label__, complex, array__)
        if vclass in ('integer', 'label__', 'complex', 'array__'):
            native_dt = raw_dt.newbyteorder('=')
            if np.ndim(data) == 0:
                return native_dt.type(data)
            return np.array(data, dtype=native_dt, copy=True)

        vr = self._get_valid_range()
        dmin, dmax = float(vr[0]), float(vr[1])
        scale_info = self._get_scale_info()
        if scale_info is None:
            imin: float | np.ndarray = 0.0
            imax: float | np.ndarray = 1.0
        else:
            imin_arr, imin_dims, imax_arr, imax_dims = scale_info
            shape = self.get_data_shape()
            imin = self._slice_scale_array(imin_arr, imin_dims, sliceobj, shape)
            imax = self._slice_scale_array(imax_arr, imax_dims, sliceobj, shape)

        imin_f = np.asarray(imin, dtype=np.float64)
        imax_f = np.asarray(imax, dtype=np.float64)
        slope_f64 = (imax_f - imin_f) / (dmax - dmin) if dmax != dmin else np.zeros_like(imin_f)

        # Select working float dtype: use float32 directly when target is float32
        # (or float16, avoiding float16 overflow) and parameters fit safely.
        work_dt: np.dtype[np.floating[ty.Any]] = np.dtype(np.float64)
        if target_dt is not None and target_dt.kind == 'f' and target_dt.itemsize <= 4:
            max_abs_vr = max(abs(dmin), abs(dmax))
            precision_safe = (
                (raw_dt.itemsize <= 2 and max_abs_vr <= 16777216.0)
                or dmin == 0.0
                or (max_abs_vr <= 16777216.0 and out_of_range in ('clip', 'nan'))
            )
            if (
                precision_safe
                and raw_dt.itemsize <= 4
                and np.isfinite(np.float32(dmin))
                and np.isfinite(np.float32(dmax))
                and bool(np.all(np.isfinite(imin_f.astype(np.float32))))
                and bool(np.all(np.isfinite(imax_f.astype(np.float32))))
                and bool(np.all(np.isfinite(slope_f64.astype(np.float32))))
            ):
                work_dt = np.dtype(np.float32)

        if np.ndim(data) == 0:
            val_f = float(data)  # type: ignore[arg-type]
            if out_of_range == 'nan' and (val_f < dmin or val_f > dmax):
                return work_dt.type(np.nan)
            if out_of_range == 'clip':
                val_f = min(max(val_f, dmin), dmax)
            if dmax == dmin:
                return work_dt.type(imin_f.item())
            return work_dt.type(
                np.asarray((val_f - dmin) * slope_f64 + imin_f, dtype=np.float64).item()
            )

        data_arr = np.asarray(data)
        invalid: np.ndarray | None = None
        if out_of_range == 'nan':
            invalid = np.asarray((data_arr < dmin) | (data_arr > dmax), dtype=np.bool_)

        if dmax == dmin:
            out_data = np.broadcast_to(np.asarray(imin_f, dtype=work_dt), data_arr.shape).copy()
            if invalid is not None:
                out_data[invalid] = np.nan
            return out_data

        out_data = np.array(data_arr, dtype=work_dt, copy=True)
        if out_of_range == 'clip':
            np.clip(out_data, work_dt.type(dmin), work_dt.type(dmax), out=out_data)
        out_data -= work_dt.type(dmin)
        out_data *= np.asarray(slope_f64, dtype=work_dt)
        out_data += np.asarray(imin_f, dtype=work_dt)
        if invalid is not None:
            out_data[invalid] = np.nan
        return out_data

    def get_scaled_data(
        self,
        sliceobj: ty.Any = (),
        *,
        out_of_range: OutOfRangeMode = 'clip',
        dtype: npt.DTypeLike | None = None,
    ) -> np.ndarray | np.generic:
        """Return scaled voxel data for ``sliceobj``."""
        raise NotImplementedError


class MincImageArrayProxy:
    """MINC implementation of the NiBabel array proxy protocol.

    The array proxy freezes a :class:`_MincBaseFile` handle and scaling policy
    so that array reads and slices are performed lazily and repeatably.

    Parameters
    ----------
    minc_file : _MincBaseFile
        Opened MINC1 or MINC2 file wrapper.
    out_of_range : {'clip', 'extrapolate', 'nan'}, optional
        Policy applied to voxels outside ``valid_range`` during real-value
        scaling.  Default is ``'clip'``.
    """

    def __init__(
        self,
        minc_file: _MincBaseFile,
        *,
        out_of_range: OutOfRangeMode = 'clip',
        _shape: tuple[int, ...] | None = None,
    ) -> None:
        self.minc_file = minc_file
        self._out_of_range: OutOfRangeMode = _validate_out_of_range(out_of_range)
        self._orig_shape: tuple[int, ...] = minc_file.get_data_shape()
        self._shape: tuple[int, ...] = self._orig_shape if _shape is None else tuple(_shape)
        self._dtype: np.dtype[ty.Any] = minc_file.get_data_dtype()
        self._lock: RLock = RLock()

    def __getstate__(self) -> dict[str, ty.Any]:
        state = self.__dict__.copy()
        state.pop('_lock', None)
        return state

    def __setstate__(self, state: dict[str, ty.Any]) -> None:
        self.__dict__.update(state)
        self._lock = RLock()

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape tuple of the proxied array."""
        return self._shape

    @property
    def ndim(self) -> int:
        """Number of dimensions of the proxied array."""
        return len(self._shape)

    @property
    def dtype(self) -> np.dtype[ty.Any]:
        """Storage data type of the proxied voxel dataset."""
        return self._dtype

    @property
    def is_proxy(self) -> bool:
        """Always ``True`` for array proxy objects."""
        return True

    @property
    def out_of_range(self) -> OutOfRangeMode:
        """Out-of-range voxel scaling policy."""
        return self._out_of_range

    def get_unscaled(self) -> np.ndarray:
        """Read raw voxel data from file without applying intensity scaling.

        Returns
        -------
        arr : ndarray
            Isolated copy of the raw stored voxel array with shape
            :attr:`shape` and dtype :attr:`dtype`.
        """
        with self._lock:
            arr = np.asarray(self.minc_file.get_unscaled_data(sliceobj=()))
        if self._shape != self._orig_shape:
            arr = arr.reshape(self._shape)
        return arr

    def copy(self) -> Self:
        """Return a new proxy referencing the same underlying MINC file."""
        new = self.__class__(
            self.minc_file,
            out_of_range=self._out_of_range,
            _shape=self._shape,
        )
        new._lock = self._lock
        return new

    def reshape(self, shape: Sequence[int]) -> Self:
        """Return a new proxy with a reshaped view, without modifying data.

        Parameters
        ----------
        shape : sequence of int
            New array shape with the same total number of elements.  At most
            one dimension may be ``-1``, in which case its size is inferred.

        Returns
        -------
        proxy : MincImageArrayProxy
            New proxy presenting the requested shape.
        """
        size = int(np.prod(self._shape))
        shape_list = [int(e) for e in shape]
        n_unknowns = shape_list.count(-1)
        if n_unknowns > 1:
            raise ValueError('can only specify one unknown dimension')
        if any(e < -1 for e in shape_list):
            raise ValueError(
                f'cannot reshape array of size {size:d} into shape {tuple(shape_list)!s}'
            )
        if n_unknowns == 1:
            known = 1
            for e in shape_list:
                if e != -1:
                    known *= e
            if known == 0 or size % known != 0:
                raise ValueError(
                    f'cannot reshape array of size {size:d} into shape {tuple(shape_list)!s}'
                )
            unknown_size = size // known
            new_shape = tuple(unknown_size if e == -1 else e for e in shape_list)
        else:
            new_shape = tuple(shape_list)
        if int(np.prod(new_shape)) != size:
            raise ValueError(f'cannot reshape array of size {size:d} into shape {new_shape!s}')
        new = self.__class__(
            self.minc_file,
            out_of_range=self._out_of_range,
            _shape=new_shape,
        )
        new._lock = self._lock
        return new

    @ty.overload
    def __array__(
        self,
        dtype: None = None,
        copy: bool | None = None,
    ) -> np.ndarray[ty.Any, np.dtype[ty.Any]]: ...

    @ty.overload
    def __array__(
        self,
        dtype: _DType,
        copy: bool | None = None,
    ) -> np.ndarray[ty.Any, _DType]: ...

    @ty.overload
    def __array__(
        self,
        dtype: npt.DTypeLike,
        copy: bool | None = None,
    ) -> np.ndarray[ty.Any, np.dtype[ty.Any]]: ...

    def __array__(
        self,
        dtype: npt.DTypeLike | None = None,
        copy: bool | None = None,
    ) -> np.ndarray[ty.Any, ty.Any]:
        """Read data from file and apply scaling, casting to ``dtype``.

        If ``dtype`` is unspecified, the dtype is automatically determined.
        When ``dtype`` is a 32-bit float type, scaling is performed directly
        in ``float32`` whenever safe to avoid allocating a full-volume
        ``float64`` intermediate.

        Parameters
        ----------
        dtype : numpy dtype specifier, optional
            Target NumPy dtype for the returned array.
        copy : bool or None, optional
            Accepted for NumPy 2.0 ``__array__`` protocol compatibility.

        Returns
        -------
        arr : ndarray
            Scaled image data with dtype ``dtype`` (if specified).
        """
        with self._lock:
            arr = np.asarray(
                self.minc_file.get_scaled_data(
                    sliceobj=(),
                    out_of_range=self._out_of_range,
                    dtype=dtype,
                )
            )
        if self._shape != self._orig_shape:
            arr = arr.reshape(self._shape)
        if dtype is not None:
            arr = arr.astype(dtype, copy=False)
        return arr

    def __getitem__(self, sliceobj: ty.Any) -> ty.Any:
        """Read and scale slice ``sliceobj`` of data from file."""
        if self._shape == self._orig_shape:
            with self._lock:
                return self.minc_file.get_scaled_data(
                    sliceobj,
                    out_of_range=self._out_of_range,
                )
        if not _is_empty_sliceobj(sliceobj):
            if _has_scalar_bool(sliceobj):
                raise ValueError('Cannot handle fancy indexing')
            canonical_slicers(sliceobj, self._shape)
        with self._lock:
            full = np.asarray(
                self.minc_file.get_scaled_data(
                    sliceobj=(),
                    out_of_range=self._out_of_range,
                )
            )
        reshaped = full.reshape(self._shape)
        return reshaped if _is_empty_sliceobj(sliceobj) else reshaped[sliceobj]


class MincHeader(SpatialHeader):
    """In-memory header for MINC1 and MINC2 images.

    Stores normalized, pure-Python/NumPy MINC metadata completely decoupled
    from open file handles, exposing identical attribute schemas across MINC1
    and MINC2 files.

    Parameters
    ----------
    data_dtype : numpy dtype specifier, optional
        Storage voxel data type.  Must be supported by the MINC format.
    shape : sequence of int, optional
        Image array shape.
    zooms : sequence of float or None, optional
        Voxel sizes along each axis.
    affine : (4, 4) array-like or None, optional
        Voxel-to-world RAS+ affine matrix.
    dim_names : sequence of str or None, optional
        File-order MINC dimension names (e.g. ``('zspace', 'yspace', 'xspace')``).
    spatial_axes : sequence of int or None, optional
        Axis indices corresponding to spatial dimensions.  Inferred from
        ``dim_names`` if omitted.
    dimensions : mapping or None, optional
        Per-dimension metadata mapping ``{dim_name: {attr: value, ...}}``.
    global_attrs : mapping or None, optional
        File-level attributes (``history``, ``ident``, ``minc_version``,
        ``title``, ``class``, etc.).
    info : mapping or None, optional
        Metadata groups (``patient``, ``study``, ``acquisition``, custom or
        nested ``/minc-2.0/info`` subgroups).
    labels : mapping of int to str or None, optional
        Integer-to-name label table for ``MI_CLASS_LABEL`` (``label__``)
        volumes, or ``None`` for non-label volumes.
    """

    data_layout: ty.Literal['F', 'C'] = 'C'
    _format_name: ty.ClassVar[str] = 'MINC'
    _supported_dtypes: ty.ClassVar[frozenset[np.dtype[ty.Any]]] = _MINC2_SUPPORTED_DTYPES

    _affine: np.ndarray | None
    _dim_names: tuple[str, ...] | None
    _spatial_axes: tuple[int, ...]
    _dimensions: dict[str, dict[str, ty.Any]]
    _global_attrs: dict[str, ty.Any]
    _info: dict[str, ty.Any]
    _labels: dict[int, str] | None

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
    ) -> None:
        self._init_metadata(
            affine=affine,
            dim_names=dim_names,
            spatial_axes=spatial_axes,
            dimensions=dimensions,
            global_attrs=global_attrs,
            info=info,
            labels=labels,
        )
        super().__init__(data_dtype, shape, zooms)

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
    ) -> None:
        self._affine = None if affine is None else np.array(affine, dtype=np.float64, copy=True)
        self._dim_names = None if dim_names is None else tuple(str(d) for d in dim_names)
        self._dimensions = (
            {}
            if dimensions is None
            else {str(k): _deep_copy_meta(dict(v)) for k, v in dimensions.items()}
        )
        if spatial_axes is not None:
            self._spatial_axes = tuple(int(ax) for ax in spatial_axes)
        elif self._dim_names is not None:
            self._spatial_axes = tuple(
                i
                for i, name in enumerate(self._dim_names)
                if _is_spatial_dim(name, self._dimensions.get(name))
            )
        else:
            self._spatial_axes = (0, 1, 2)
        self._global_attrs = {} if global_attrs is None else _deep_copy_meta(dict(global_attrs))
        self._info = {} if info is None else _deep_copy_meta(dict(info))
        self._labels = None if labels is None else {int(k): str(v) for k, v in labels.items()}

    @classmethod
    def from_header(
        klass,
        header: ty.Any = None,
    ) -> Self:
        """Create a header of this class from another header.

        When converting between :class:`~nibabel.minc1.Minc1Header` and
        :class:`~nibabel.minc2.Minc2Header`, all normalized MINC metadata
        (``dim_names``, ``dimensions``, ``global_attrs``, ``info``, ``labels``,
        ``affine``, ``zooms``) is preserved.
        """
        if header is None:
            return klass()
        if type(header) is klass:
            return header.copy()
        if isinstance(header, MincHeader):
            raw_dt = header.get_data_dtype()
            native_dt = raw_dt.newbyteorder('=') if raw_dt.names is None else raw_dt
            if native_dt.names is not None or native_dt not in klass._supported_dtypes:
                raise HeaderDataError(f'Data dtype {raw_dt} is not supported by {klass.__name__}')
            return klass._from_raw_fields(
                data_dtype=native_dt,
                shape=header.get_data_shape(),
                zooms=header.get_zooms(),
                affine=header._affine,
                dim_names=header._dim_names,
                spatial_axes=header._spatial_axes,
                dimensions=header._dimensions,
                global_attrs=header._global_attrs,
                info=header._info,
                labels=header._labels,
            )
        return super().from_header(header)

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
    ) -> Self:
        """Internal constructor preserving on-disk dtypes (e.g. int64, record)."""
        hdr = klass.__new__(klass)
        hdr._init_metadata(
            affine=affine,
            dim_names=dim_names,
            spatial_axes=spatial_axes,
            dimensions=dimensions,
            global_attrs=global_attrs,
            info=info,
            labels=labels,
        )
        hdr._dtype = np.dtype(data_dtype)
        hdr._zooms = ()
        hdr.set_data_shape(shape)
        if zooms is not None:
            hdr.set_zooms(zooms)
        return hdr

    @classmethod
    def _from_minc_file(klass, minc_file: _MincBaseFile) -> Self:
        """Build a populated header instance from an opened :class:`_MincBaseFile`."""
        affine = minc_file.get_affine()
        if affine.shape != (4, 4):
            raise MincError('Image does not have 3 spatial dimensions')
        meta = minc_file.get_header_metadata()
        return klass._from_raw_fields(
            data_dtype=minc_file.get_data_dtype(),
            shape=minc_file.get_data_shape(),
            zooms=minc_file.get_zooms(),
            affine=affine,
            dim_names=minc_file._dim_names,
            spatial_axes=minc_file._get_spatial_axes(),
            dimensions=meta['dimensions'],
            global_attrs=meta['global_attrs'],
            info=meta['info'],
            labels=meta['labels'],
        )

    @property
    def dim_names(self) -> tuple[str, ...]:
        """File-order MINC dimension names (empty tuple if unset)."""
        return () if self._dim_names is None else self._dim_names

    @property
    def dimensions(self) -> dict[str, dict[str, ty.Any]]:
        """Per-dimension normalized attribute dictionaries."""
        return self._dimensions

    @property
    def global_attrs(self) -> dict[str, ty.Any]:
        """File-level MINC attributes."""
        return self._global_attrs

    @property
    def info(self) -> dict[str, ty.Any]:
        """Metadata groups (``patient``, ``study``, ``acquisition``, custom subgroups)."""
        return self._info

    @property
    def labels(self) -> dict[int, str] | None:
        """Label lookup table ``{value: name}`` for ``label__`` volumes, else ``None``."""
        return self._labels

    @property
    def history(self) -> str:
        """Processing history string, or ``''`` if absent."""
        val = self._global_attrs.get('history')
        return '' if val is None else str(val)

    @property
    def ident(self) -> str:
        """MINC file identifier string, or ``''`` if absent."""
        val = self._global_attrs.get('ident')
        return '' if val is None else str(val)

    @property
    def minc_version(self) -> str:
        """MINC library version string recorded in the file, or ``''`` if absent."""
        val = self._global_attrs.get('minc_version')
        return '' if val is None else str(val)

    @property
    def volume_class(self) -> str:
        """MINC volume class (e.g. ``'real___'``, ``'integer'``, ``'label__'``)."""
        val = self._global_attrs.get('class')
        return 'real___' if val is None else str(val)

    def get_dim_units(self) -> tuple[str | None, ...]:
        """Return physical units for each image dimension (``None`` if unspecified)."""
        if self._dim_names is None:
            return (None,) * len(self._shape)
        units: list[str | None] = []
        for name in self._dim_names:
            raw_u = self._dimensions.get(name, {}).get('units')
            units.append(str(raw_u) if raw_u is not None else None)
        return tuple(units)

    def get_spacetype(self) -> str:
        """Return coordinate space type (e.g. ``'native____'``, ``'talairach_'``).

        Checks MINC2 ``/minc-2.0/info@spacetype`` first, then falls back to the
        consensus ``spacetype`` across spatial dimensions, defaulting to
        ``'native____'``.
        """
        info_space = self._info.get('spacetype')
        if isinstance(info_space, str) and info_space:
            return info_space
        spatial_names: list[str]
        if self._dim_names is not None:
            spatial_names = [
                self._dim_names[ax] for ax in self._spatial_axes if 0 <= ax < len(self._dim_names)
            ]
        else:
            spatial_names = [
                name for name, attrs in self._dimensions.items() if _is_spatial_dim(name, attrs)
            ]
        spacetypes = [
            st
            for name in spatial_names
            if isinstance((st := self._dimensions.get(name, {}).get('spacetype')), str) and st
        ]
        if spacetypes and len(set(spacetypes)) == 1:
            return spacetypes[0]
        return 'native____'

    def copy(self) -> Self:
        """Return an independent deep copy of this header."""
        return self._from_raw_fields(
            data_dtype=self._dtype,
            shape=self._shape,
            zooms=self._zooms,
            affine=self._affine,
            dim_names=self._dim_names,
            spatial_axes=self._spatial_axes,
            dimensions=self._dimensions,
            global_attrs=self._global_attrs,
            info=self._info,
            labels=self._labels,
        )

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return False
        assert isinstance(other, MincHeader)
        if (
            self._dtype != other._dtype
            or self._shape != other._shape
            or self._zooms != other._zooms
            or self._dim_names != other._dim_names
            or self._spatial_axes != other._spatial_axes
        ):
            return False
        if not _meta_values_equal(self._affine, other._affine):
            return False
        return (
            _meta_values_equal(self._global_attrs, other._global_attrs)
            and _meta_values_equal(self._dimensions, other._dimensions)
            and _meta_values_equal(self._info, other._info)
            and self._labels == other._labels
        )

    def __repr__(self) -> str:
        parts = [
            f'data_dtype={self._dtype!r}',
            f'shape={self._shape!r}',
            f'zooms={self._zooms!r}',
        ]
        if self._dim_names is not None:
            parts.append(f'dim_names={self._dim_names!r}')
        return f'{self.__class__.__name__}({", ".join(parts)})'

    def __str__(self) -> str:
        fmt = (
            f'{self._format_name} ({self.minc_version})'
            if self.minc_version
            else self._format_name
        )
        hist_single = ' | '.join(
            line.strip() for line in self.history.splitlines() if line.strip()
        )
        if len(hist_single) > 100:
            hist_display = hist_single[:97] + '...'
        else:
            hist_display = hist_single
        lines = [
            f"{self.__class__} object, endian='{self._dtype.byteorder}'",
            f'format          : {fmt}',
            f'data_shape      : {self._shape}',
            f'data_dtype      : {self._dtype}',
            f'dim_names       : {self.dim_names}',
            f'zooms           : {self._zooms}',
            f'units           : {self.get_dim_units()}',
            f'spacetype       : {self.get_spacetype()}',
            f'volume_class    : {self.volume_class}',
            f'info_groups     : {sorted(self._info.keys())}',
        ]
        if self._labels is not None:
            lines.append(f'labels          : {len(self._labels)} entries')
        lines.append(f'history         : {hist_display}')
        return '\n'.join(lines)

    def set_data_dtype(self, dtype: npt.DTypeLike) -> None:
        """Set voxel storage dtype, validating against format-supported types.

        Parameters
        ----------
        dtype : numpy dtype specifier
            Target NumPy data type.

        Raises
        ------
        HeaderDataError
            If ``dtype`` is not supported by this MINC format version.
        """
        try:
            dt = np.dtype(dtype)
        except TypeError as err:
            raise HeaderDataError(f'Invalid data dtype {dtype!r}') from err
        if dt.names is not None or dt.newbyteorder('=') not in self._supported_dtypes:
            raise HeaderDataError(f'Data dtype {dt} is not supported by {self.__class__.__name__}')
        self._dtype = dt

    def set_data_shape(self, shape: Sequence[int]) -> None:
        super().set_data_shape(shape)
        if self._dim_names is not None and len(self._shape) != len(self._dim_names):
            self._dim_names = None
            self._spatial_axes = (0, 1, 2)

    def set_zooms(self, zooms: Sequence[float]) -> None:
        zooms_t = tuple(float(z) for z in zooms)
        shape = self.get_data_shape()
        ndim = len(shape)
        if len(zooms_t) != ndim:
            raise HeaderDataError(f'Expecting {ndim} zoom values for ndim {ndim}')
        spatial_set = set(self._spatial_axes)
        for i, z in enumerate(zooms_t):
            if i in spatial_set:
                if not (np.isfinite(z) and z > 0):
                    raise HeaderDataError('zooms must be positive')
            else:
                if not (np.isfinite(z) and z >= 0):
                    raise HeaderDataError('zooms must be positive')
        self._zooms = zooms_t

    def get_base_affine(self) -> np.ndarray:
        """Return 4x4 affine matrix stored in the header, or default spatial affine."""
        if self._affine is not None:
            return self._affine.copy()
        return super().get_base_affine()

    get_best_affine = get_base_affine

    def data_to_fileobj(
        self,
        data: npt.ArrayLike,
        fileobj: io.IOBase,
        rescale: bool = True,
    ) -> None:
        """Not implemented for MINC headers."""
        raise NotImplementedError

    def data_from_fileobj(self, fileobj: io.IOBase) -> np.ndarray:
        """Not implemented for MINC headers."""
        raise NotImplementedError


class _MincBaseImage(SpatialImage, SerializableImage):
    """Shared base class for :class:`~nibabel.minc1.Minc1Image` and
    :class:`~nibabel.minc2.Minc2Image`.
    """

    header_class: type[MincHeader] = MincHeader
    header: MincHeader
    _compressed_suffixes: tuple[str, ...] = ('.gz', '.bz2', '.zst')

    makeable: bool = True
    rw: bool = False

    ImageArrayProxy: type[MincImageArrayProxy] = MincImageArrayProxy

    def __init__(
        self,
        dataobj: ArrayLike,
        affine: np.ndarray | None,
        header: FileBasedHeader | ty.Mapping | None = None,
        extra: ty.Mapping | None = None,
        file_map: FileMap | None = None,
        dtype: npt.DTypeLike | None = None,
    ) -> None:
        super().__init__(dataobj, affine, header=header, extra=extra, file_map=file_map)
        if dtype is not None:
            self.set_data_dtype(dtype)

    def _affine2header(self) -> None:
        """Update header affine and spatial-axis zooms from ``self._affine``."""
        assert self._affine is not None
        RZS = self._affine[:3, :3]
        vox = np.sqrt(np.sum(RZS * RZS, axis=0))
        hdr = self._header
        assert isinstance(hdr, MincHeader)
        zooms = list(hdr.get_zooms())
        for i, ax in enumerate(hdr._spatial_axes):
            if i < len(vox) and ax < len(zooms):
                zooms[ax] = float(vox[i])
        hdr.set_zooms(zooms)
        hdr._affine = self._affine.copy()

    def to_filename(self, filename: FileSpec, **kwargs: ty.Any) -> None:
        file_map = self.filespec_to_file_map(filename)
        if not self.rw:
            raise NotImplementedError(f'Writing {self.__class__.__name__} is not supported')
        self.to_file_map(file_map=file_map, **kwargs)
        self.file_map = file_map

    @classmethod
    def _build_from_minc_file(
        klass,
        minc_file: _MincBaseFile,
        file_map: FileMap,
        *,
        out_of_range: OutOfRangeMode = 'clip',
    ) -> Self:
        """Construct an image instance from a validated :class:`_MincBaseFile`."""
        header = klass.header_class._from_minc_file(minc_file)
        affine = header.get_base_affine()
        data = klass.ImageArrayProxy(minc_file, out_of_range=out_of_range)
        return klass(ty.cast('ArrayLike', data), affine, header, extra=None, file_map=file_map)

    @classmethod
    def from_file_map(
        klass,
        file_map: FileMap,
        *,
        mmap: bool | ty.Literal['c', 'r'] = True,
        keep_file_open: bool | None = None,
        out_of_range: OutOfRangeMode = 'clip',
    ) -> Self:
        raise NotImplementedError

    @classmethod
    def from_filename(
        klass,
        filename: FileSpec,
        *,
        mmap: bool | ty.Literal['c', 'r'] = True,
        keep_file_open: bool | None = None,
        out_of_range: OutOfRangeMode = 'clip',
    ) -> Self:
        """Create a MINC image instance from a filesystem path.

        Parameters
        ----------
        filename : str or os.PathLike
            Path to MINC file (uncompressed or ``.gz``/``.bz2``/``.zst``).
        mmap : {True, False, 'c', 'r'}, optional
            Controls memory mapping of uncompressed MINC1 files.
        keep_file_open : {None, True, False}, optional
            Whether to keep the underlying file handle open for the lifetime
            of the array proxy.  ``None`` uses
            ``nibabel.arrayproxy.KEEP_FILE_OPEN_DEFAULT``.
        out_of_range : {'clip', 'extrapolate', 'nan'}, optional
            Policy for integer voxels outside ``valid_range`` during scaling.
            Default is ``'clip'``.

        Returns
        -------
        img : _MincBaseImage
            Loaded MINC image instance.
        """
        _validate_open_params(mmap, keep_file_open)
        _validate_out_of_range(out_of_range)
        file_map = klass.filespec_to_file_map(filename)
        return klass.from_file_map(
            file_map,
            mmap=mmap,
            keep_file_open=keep_file_open,
            out_of_range=out_of_range,
        )
