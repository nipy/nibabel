# emacs: -*- mode: python-mode; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
#
#   See COPYING file distributed along with the NiBabel package for the
#   copyright and license terms.
#
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
"""Read and write MINC1 (NetCDF-3) format images.

MINC1 images use the NetCDF-3 classic or 64-bit offset binary container
(``CDF\\x01`` / ``CDF\\x02``) and are read and written using NiBabel's built-in
pure-Python NetCDF implementation with zero optional dependencies.
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
import typing as ty
import warnings
from collections.abc import Mapping

import numpy as np

from ._mincbase import (
    _MINC1_SUPPORTED_DTYPES,
    _SPATIAL_DEFAULT_COS,
    MincError,
    MincHeader,
    MincImageArrayProxy,
    OutOfRangeMode,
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
    _quantize_minc_data,
    _validate_open_params,
    _validate_out_of_range,
    _validate_proxy_raw_scale,
    _validate_spacing,
)
from .deprecated import deprecate_with_version
from .externals.netcdf import netcdf_file
from .fileholders import FileHolderError
from .filename_parser import splitext_addext
from .openers import ImageOpener
from .pkg_info import __version__
from .spatialimages import HeaderDataError

if ty.TYPE_CHECKING:
    import numpy.typing as npt

    from ._typing import Self
    from .fileholders import FileMap
    from .filename_parser import FileSpec

__all__ = [
    'Minc1File',
    'Minc1Header',
    'Minc1Image',
    'MincError',
    'MincHeader',
    'MincImageArrayProxy',
    'load',
    'save',
]

_dt_dict: dict[tuple[str, str], type[np.integer[ty.Any]]] = {
    ('b', 'unsigned'): np.uint8,
    ('b', 'signed__'): np.int8,
    ('h', 'unsigned'): np.uint16,
    ('h', 'signed__'): np.int16,
    ('i', 'unsigned'): np.uint32,
    ('i', 'signed__'): np.int32,
}

# libminc defaults (miget_datatype): NC_BYTE -> unsigned, NC_SHORT/NC_INT -> signed
_default_nc_dt: dict[str, type[np.integer[ty.Any]]] = {
    'b': np.uint8,
    'h': np.int16,
    'i': np.int32,
}

_MINC1_RESERVED_VARS: frozenset[str] = frozenset(
    {'rootvariable', 'image', 'image-min', 'image-max'}
)

_MINC_STD_VARID_STR: str = 'MINC standard variable'
_MINC_STD_VERSION_STR: str = 'MINC Version    1.0'
_MINC_STD_VARID: bytes = b'MINC standard variable'
_MINC_STD_VERSION: bytes = b'MINC Version    1.0'

# Automatically switch to CDF-2 (64-bit offsets) above 2 GiB - 1 MiB
_CDF2_THRESHOLD: int = (1 << 31) - (1 << 20)

_MINC1_NC_TYPE_MAP: dict[np.dtype[ty.Any], tuple[str, bytes | None]] = {
    np.dtype(np.uint8): ('b', b'unsigned'),
    np.dtype(np.int8): ('b', b'signed__'),
    np.dtype(np.uint16): ('h', b'unsigned'),
    np.dtype(np.int16): ('h', b'signed__'),
    np.dtype(np.uint32): ('i', b'unsigned'),
    np.dtype(np.int32): ('i', b'signed__'),
    np.dtype(np.float32): ('f', None),
    np.dtype(np.float64): ('d', None),
}


class _NoCloseWritableWrapper(_NoCloseWrapper):
    """Writable file-like proxy delegating I/O while suppressing ``close()``."""

    def write(self, data: bytes | bytearray | memoryview) -> int:
        return self._fobj.write(data)

    def writable(self) -> bool:
        return bool(getattr(self._fobj, 'writable', lambda: True)())


def _encode_nc_attr(val: ty.Any) -> ty.Any:
    """Encode a Python/NumPy attribute value for NetCDF-3 MINC1 storage."""
    if isinstance(val, (str, np.str_, bytes, bytearray, np.bytes_)):
        return bytes(_encode_minc_bytes(str(val) if isinstance(val, np.str_) else val))
    if isinstance(val, (bool, np.bool_)):
        return np.int32(int(val))
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        if -(1 << 31) <= iv < (1 << 31):
            return np.int32(iv)
        return np.float64(iv)
    if isinstance(val, (float, np.floating)):
        return np.float64(val)
    if isinstance(val, np.ndarray):
        if val.dtype.kind in ('U', 'S'):
            if val.ndim == 0 or val.size == 1:
                item = val.item()
                return bytes(_encode_minc_bytes(str(item) if isinstance(item, np.str_) else item))
            return b'\n'.join(
                bytes(_encode_minc_bytes(str(x) if isinstance(x, np.str_) else x))
                for x in val.flat
            )
        if val.dtype.kind == 'O':
            items = list(val.flat)
            if not items:
                return b''
            if all(isinstance(x, (str, np.str_, bytes, bytearray, np.bytes_)) for x in items):
                return b'\n'.join(
                    bytes(_encode_minc_bytes(str(x) if isinstance(x, np.str_) else x))
                    for x in items
                )
            return _encode_nc_attr(np.asarray(val, dtype='>f8'))
        if val.ndim == 0 or val.size == 1:
            return _encode_nc_attr(val.item())
        if val.size == 0:
            if val.dtype.kind == 'f':
                return np.empty((0,), dtype='>f8')
            return np.empty((0,), dtype='>i4')
        if val.dtype.kind == 'f':
            dt = '>f4' if val.dtype.itemsize == 4 else '>f8'
            return np.asarray(val, dtype=dt).ravel()
        if val.dtype.kind == 'b':
            return np.asarray(val, dtype='>i4').ravel()
        if val.dtype.kind in ('i', 'u'):
            if val.dtype.kind == 'i' and val.dtype.itemsize in (1, 2, 4):
                return np.asarray(val, dtype=f'>i{val.dtype.itemsize}').ravel()
            imin = int(np.min(val))
            imax = int(np.max(val))
            if imin >= -(1 << 31) and imax < (1 << 31):
                return np.asarray(val, dtype='>i4').ravel()
            return np.asarray(val, dtype='>f8').ravel()
        return bytes(_encode_minc_bytes(str(val)))
    if isinstance(val, (list, tuple)):
        if len(val) == 0:
            return b''
        if all(isinstance(x, (str, np.str_, bytes, bytearray, np.bytes_)) for x in val):
            encoded = [
                bytes(_encode_minc_bytes(str(x) if isinstance(x, np.str_) else x)) for x in val
            ]
            return encoded[0] if len(encoded) == 1 else b'\n'.join(encoded)
        return _encode_nc_attr(np.asarray(val))
    return bytes(_encode_minc_bytes(str(val)))


def _roundtrip_nc_attr(encoded: ty.Any) -> ty.Any:
    """Compute exact normalized Python/NumPy value produced on MINC1 read-back."""
    if isinstance(encoded, bytes):
        return _normalize_attr_value(encoded.rstrip(b'\x00'))
    return _normalize_attr_value(encoded)


def _flatten_info_attrs(mapping: Mapping[str, ty.Any], prefix: str = '') -> dict[str, ty.Any]:
    """Flatten nested info dicts into NetCDF-3 scalar/1D variable attributes."""
    flat: dict[str, ty.Any] = {}
    for key, val in sorted(mapping.items()):
        name = f'{prefix}:{key}' if prefix else str(key)
        if isinstance(val, Mapping):
            if val:
                flat.update(_flatten_info_attrs(val, prefix=name))
        else:
            flat[name] = val
    return flat


def _prepare_minc1_global_attrs(
    header: Minc1Header,
) -> tuple[dict[str, ty.Any], dict[str, ty.Any]]:
    """Build encoded and normalized global attributes for deterministic MINC1 writes."""
    gattrs: dict[str, ty.Any] = _deep_copy_meta(header._global_attrs)
    gattrs.pop('class', None)
    if not gattrs.get('ident'):
        gattrs['ident'] = 'nibabel-minc1'
    if not gattrs.get('minc_version'):
        gattrs['minc_version'] = '1.0.0'
    if 'history' not in gattrs:
        gattrs['history'] = f'Created by NiBabel {__version__}\n'
    encoded = {str(k): _encode_nc_attr(v) for k, v in sorted(gattrs.items())}
    synced = {k: _roundtrip_nc_attr(v) for k, v in encoded.items()}
    return encoded, synced


def _prepare_minc1_info(
    info: Mapping[str, ty.Any],
    dim_names: tuple[str, ...],
) -> tuple[dict[str, dict[str, ty.Any]], dict[str, dict[str, ty.Any]]]:
    """Normalize ``header.info`` groups for MINC1 NetCDF-3 group variables."""
    dim_set = set(dim_names)
    encoded_info: dict[str, dict[str, ty.Any]] = {}
    synced_info: dict[str, dict[str, ty.Any]] = {}
    for key, val in sorted(info.items()):
        gname = str(key)
        if not isinstance(val, Mapping):
            continue
        if gname in _MINC1_RESERVED_VARS or gname in dim_set:
            continue
        if gname.endswith('-width') and gname[:-6] in dim_set:
            continue
        flat = _flatten_info_attrs(val)
        flat.setdefault('parent', 'rootvariable')
        flat.setdefault('varid', _MINC_STD_VARID_STR)
        if flat.get('vartype') in (None, 'dimension____', 'dim-width____'):
            flat['vartype'] = 'group________'
        flat.setdefault('version', _MINC_STD_VERSION_STR)
        enc_attrs = {str(ak): _encode_nc_attr(av) for ak, av in sorted(flat.items())}
        encoded_info[gname] = enc_attrs
        synced_info[gname] = {ak: _roundtrip_nc_attr(av) for ak, av in enc_attrs.items()}
    return encoded_info, synced_info


def _prepare_minc1_dimensions(
    dim_names: tuple[str, ...],
    spatial_axes: tuple[int, int, int],
    dimensions: Mapping[str, Mapping[str, ty.Any]],
    header: Minc1Header,
) -> tuple[dict[str, dict[str, ty.Any]], dict[str, dict[str, ty.Any]]]:
    """Build encoded dimension variable attrs and synced header dimension dicts."""
    spatial_set = {dim_names[ax] for ax in spatial_axes}
    spacetype_default = header.get_spacetype()
    encoded_dims: dict[str, dict[str, ty.Any]] = {}
    synced_dims: dict[str, dict[str, ty.Any]] = {}
    for name in dim_names:
        dim_dict = dimensions[name]
        length = int(dim_dict['length'])
        if name == 'vector_dimension':
            # Per libminc, vector_dimension has NO NetCDF variable
            synced_dims[name] = {'length': length}
            continue
        enc_attrs: dict[str, ty.Any] = {}
        is_spatial = name in spatial_set
        for ak, av in sorted(dim_dict.items()):
            if ak in ('offsets', 'widths', 'length', 'dimorder'):
                continue
            if ak == 'class' and not (is_spatial and name not in _SPATIAL_DEFAULT_COS):
                continue
            if ak in ('step', 'start', 'width'):
                enc_attrs[ak] = np.float64(av)
            elif ak == 'direction_cosines':
                enc_attrs[ak] = np.asarray(av, dtype='>f8')
            else:
                enc_attrs[str(ak)] = _encode_nc_attr(av)
        if is_spatial and 'spacetype' not in enc_attrs:
            enc_attrs['spacetype'] = _encode_nc_attr(spacetype_default)
        enc_attrs = dict(sorted(enc_attrs.items()))
        encoded_dims[name] = enc_attrs
        synced_dim: dict[str, ty.Any] = {
            ak: _roundtrip_nc_attr(av) for ak, av in enc_attrs.items()
        }
        if 'direction_cosines' in synced_dim and isinstance(
            synced_dim['direction_cosines'], np.ndarray
        ):
            synced_dim['direction_cosines'] = np.array(
                synced_dim['direction_cosines'], dtype=np.float64, copy=True
            )
        synced_dim['length'] = length
        if dim_dict.get('spacing') == 'irregular' and 'offsets' in dim_dict:
            synced_dim['offsets'] = np.array(dim_dict['offsets'], dtype=np.float64, copy=True)
            if 'widths' in dim_dict:
                synced_dim['widths'] = np.array(dim_dict['widths'], dtype=np.float64, copy=True)
        synced_dims[name] = synced_dim
    return encoded_dims, synced_dims


def _reconstruct_minc1_affine(
    dim_names: tuple[str, ...],
    spatial_axes: tuple[int, int, int],
    dimensions: Mapping[str, Mapping[str, ty.Any]],
) -> np.ndarray:
    """Compute exact 4x4 affine matching :meth:`Minc1File.get_affine`."""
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


def _to_nc_image_data(stored_arr: np.ndarray) -> tuple[str, bytes | None, np.ndarray]:
    """Convert quantized native/little-endian array to big-endian NetCDF-3 representation."""
    native_dt = stored_arr.dtype.newbyteorder('=')
    if native_dt not in _MINC1_NC_TYPE_MAP:
        raise HeaderDataError(f'Data dtype {stored_arr.dtype} is not supported by Minc1Header')
    nc_typecode, signtype = _MINC1_NC_TYPE_MAP[native_dt]
    if native_dt == np.dtype(np.uint8):
        nc_arr = np.ascontiguousarray(stored_arr, dtype=np.uint8).view('>i1')
    elif native_dt == np.dtype(np.int8):
        nc_arr = np.asarray(stored_arr, dtype='>i1')
    elif native_dt == np.dtype(np.uint16):
        nc_arr = np.ascontiguousarray(stored_arr, dtype='>u2').view('>i2')
    elif native_dt == np.dtype(np.int16):
        nc_arr = np.asarray(stored_arr, dtype='>i2')
    elif native_dt == np.dtype(np.uint32):
        nc_arr = np.ascontiguousarray(stored_arr, dtype='>u4').view('>i4')
    elif native_dt == np.dtype(np.int32):
        nc_arr = np.asarray(stored_arr, dtype='>i4')
    elif native_dt == np.dtype(np.float32):
        nc_arr = np.asarray(stored_arr, dtype='>f4')
    else:
        nc_arr = np.asarray(stored_arr, dtype='>f8')
    return nc_typecode, signtype, nc_arr


def _choose_nc_version(
    stored_arr: np.ndarray,
    dimensions: Mapping[str, Mapping[str, ty.Any]],
    scale_info: tuple[np.ndarray, tuple[str, ...], np.ndarray, tuple[str, ...]] | None,
) -> int:
    """Return NetCDF-3 format version (1 for CDF-1, 2 for CDF-2 64-bit offsets)."""
    est_bytes = int(stored_arr.nbytes) + 65536
    if scale_info is not None:
        imin_arr, _, imax_arr, _ = scale_info
        est_bytes += int(np.asarray(imin_arr, dtype=np.float64).nbytes)
        est_bytes += int(np.asarray(imax_arr, dtype=np.float64).nbytes)
    for dim_dict in dimensions.values():
        if 'offsets' in dim_dict:
            est_bytes += int(np.asarray(dim_dict['offsets'], dtype=np.float64).nbytes)
        if 'widths' in dim_dict:
            est_bytes += int(np.asarray(dim_dict['widths'], dtype=np.float64).nbytes)
    return 2 if est_bytes > _CDF2_THRESHOLD else 1


def _write_minc1_header_vars(
    ncf: ty.Any,
    dim_names: tuple[str, ...],
    dimensions: Mapping[str, Mapping[str, ty.Any]],
    encoded_dim_attrs: Mapping[str, Mapping[str, ty.Any]],
    encoded_global_attrs: Mapping[str, ty.Any],
    encoded_info: Mapping[str, Mapping[str, ty.Any]],
) -> None:
    """Populate NetCDF-3 global attrs, dimensions, rootvariable, info groups, and dim vars."""
    for gk, gv in encoded_global_attrs.items():
        ncf._attributes[gk] = gv

    for name in dim_names:
        ncf.createDimension(name, int(dimensions[name]['length']))

    # Root variable listing child group variables and image
    root_children = list(encoded_info.keys()) + ['image']
    root_var = ncf.createVariable('rootvariable', 'i', ())
    root_var.assignValue(0)
    root_var._attributes['varid'] = _MINC_STD_VARID
    root_var._attributes['vartype'] = b'group________'
    root_var._attributes['version'] = _MINC_STD_VERSION
    root_var._attributes['parent'] = b''
    root_var._attributes['children'] = _encode_nc_attr('\n'.join(root_children))

    # Metadata group variables (patient, study, acquisition, custom)
    for gname, gattrs in encoded_info.items():
        gvar = ncf.createVariable(gname, 'i', ())
        gvar.assignValue(0)
        for ak, av in gattrs.items():
            gvar._attributes[ak] = av

    # Dimension variables (skipping vector_dimension per libminc)
    for name in dim_names:
        if name == 'vector_dimension':
            continue
        dim_dict = dimensions[name]
        if dim_dict.get('spacing') == 'irregular' and 'offsets' in dim_dict:
            dvar = ncf.createVariable(name, 'd', (name,))
            dvar[:] = np.asarray(dim_dict['offsets'], dtype='>f8')
        else:
            dvar = ncf.createVariable(name, 'i', ())
            dvar.assignValue(0)
        for ak, av in encoded_dim_attrs[name].items():
            dvar._attributes[ak] = av
        if dim_dict.get('spacing') == 'irregular' and 'widths' in dim_dict:
            wvar = ncf.createVariable(f'{name}-width', 'd', (name,))
            wvar[:] = np.asarray(dim_dict['widths'], dtype='>f8')
            wvar._attributes['varid'] = _MINC_STD_VARID
            wvar._attributes['vartype'] = b'dim-width____'
            wvar._attributes['version'] = _MINC_STD_VERSION
            wvar._attributes['spacing'] = b'irregular'
            wvar._attributes['filtertype'] = b'square____'


def _write_minc1_nc(
    ncf: ty.Any,
    stored_arr: np.ndarray,
    dim_names: tuple[str, ...],
    dimensions: Mapping[str, Mapping[str, ty.Any]],
    encoded_dim_attrs: Mapping[str, Mapping[str, ty.Any]],
    encoded_global_attrs: Mapping[str, ty.Any],
    encoded_info: Mapping[str, Mapping[str, ty.Any]],
    valid_range: np.ndarray,
    scale_info: tuple[np.ndarray, tuple[str, ...], np.ndarray, tuple[str, ...]] | None,
) -> None:
    """Write a complete libminc-compatible MINC1 NetCDF-3 file with ``image`` last."""
    _write_minc1_header_vars(
        ncf,
        dim_names,
        dimensions,
        encoded_dim_attrs,
        encoded_global_attrs,
        encoded_info,
    )

    if scale_info is not None:
        imin_arr, imin_dims, imax_arr, imax_dims = scale_info
        for var_name, arr_val, s_dims, fill_val in (
            ('image-min', imin_arr, imin_dims, 0.0),
            ('image-max', imax_arr, imax_dims, 1.0),
        ):
            if len(s_dims) == 0:
                svar = ncf.createVariable(var_name, 'd', ())
                svar.assignValue(float(np.asarray(arr_val).item()))
            else:
                svar = ncf.createVariable(var_name, 'd', s_dims)
                svar[:] = np.asarray(arr_val, dtype='>f8')
            svar._attributes['varid'] = _MINC_STD_VARID
            svar._attributes['vartype'] = b'var_attribute'
            svar._attributes['version'] = _MINC_STD_VERSION
            svar._attributes['_FillValue'] = np.float64(fill_val)
            svar._attributes['parent'] = b'image'

    # Create the image variable LAST per libminc / NetCDF-3 >2 GiB convention
    nc_typecode, signtype, nc_arr = _to_nc_image_data(stored_arr)
    img_var = ncf.createVariable('image', nc_typecode, dim_names)
    img_var[:] = nc_arr
    img_var._attributes['parent'] = b'rootvariable'
    img_var._attributes['varid'] = _MINC_STD_VARID
    img_var._attributes['vartype'] = b'group________'
    img_var._attributes['version'] = _MINC_STD_VERSION
    if scale_info is not None:
        img_var._attributes['image-min'] = b'--->image-min'
        img_var._attributes['image-max'] = b'--->image-max'
    img_var._attributes['complete'] = b'true_'
    if signtype is not None:
        img_var._attributes['signtype'] = signtype
    img_var._attributes['valid_range'] = np.asarray(valid_range, dtype='>f8')


def _resolve_nc_dtype(typecode: str, raw_sign: ty.Any) -> np.dtype[ty.Any]:
    """Determine big-endian NumPy dtype from NetCDF typecode and ``signtype``."""
    if typecode == 'f':
        return np.dtype('>f4')
    if typecode == 'd':
        return np.dtype('>f8')
    if typecode == 'c':
        raise MincError('Character image data is not supported')
    if typecode not in _default_nc_dt:
        raise MincError(f'Unsupported MINC data typecode: {typecode!r}')
    signtype = _decode_attr(raw_sign) if raw_sign is not None else ''
    dtt = _dt_dict.get((typecode, signtype), _default_nc_dt[typecode])
    return np.dtype(dtt).newbyteorder('>')


def _get_nc_var_dtype(var: ty.Any) -> np.dtype[ty.Any]:
    """Determine big-endian NumPy dtype for a MINC1 NetCDF variable."""
    typecode: str = var.typecode()
    raw_sign = getattr(var, 'signtype', None)
    del var
    return _resolve_nc_dtype(typecode, raw_sign)


class Minc1File(_MincBaseFile):
    """Wrapper for an opened MINC1 NetCDF-3 file object.

    Extracts normalized header metadata, spatial geometry, and scaled or
    unscaled voxel slices from a NetCDF-3 MINC1 container.

    Parameters
    ----------
    mincfile : netcdf_file
        Opened NetCDF-3 file object.
    _owns_file : bool, optional
        If ``True``, :meth:`close` will close ``mincfile``.
    """

    def __init__(
        self,
        mincfile: ty.Any,
        *,
        _owns_file: bool = False,
        _filename: str | None = None,
    ) -> None:
        self._mincfile: ty.Any = mincfile
        self._owns_file: bool = _owns_file
        self._filename: str | None = _filename
        self._volume_class: str = 'real___'
        self._dimensions = {}
        self._global_attrs = {}
        self._info = {}
        self._labels = None
        try:
            try:
                img_var = mincfile.variables['image']
            except KeyError as err:
                raise MincError('MINC1 file does not contain an "image" variable') from err
            self._dim_names = tuple(str(d) for d in img_var.dimensions)
            self._shape: tuple[int, ...] = tuple(int(s) for s in img_var.data.shape)
            img_typecode = img_var.typecode()
            img_signtype = getattr(img_var, 'signtype', None)
            self._raw_valid_range = getattr(img_var, 'valid_range', None)
            self._raw_valid_min = getattr(img_var, 'valid_min', None)
            self._raw_valid_max = getattr(img_var, 'valid_max', None)
            complete = getattr(img_var, 'complete', None)
            del img_var
            self._dtype: np.dtype[ty.Any] = _resolve_nc_dtype(img_typecode, img_signtype)

            # Global attributes
            raw_global = getattr(mincfile, '_attributes', {})
            self._global_attrs = {str(k): _normalize_attr_value(v) for k, v in raw_global.items()}
            raw_class = self._global_attrs.get('class')
            self._volume_class = str(raw_class) if raw_class is not None else 'real___'

            # Dimension metadata (normalized plain dicts; no retained var views)
            for idx, name in enumerate(self._dim_names):
                dvar = mincfile.variables.get(name)
                raw_attrs = getattr(dvar, '_attributes', None) if dvar is not None else None
                dim_dict = _normalize_dim_attrs(raw_attrs, length=self._shape[idx])
                if dim_dict.get('spacing') == 'irregular' and dvar is not None:
                    try:
                        if len(dvar.shape) >= 1 and dvar.data.size > 0:
                            dim_dict['offsets'] = self._get_array(dvar)
                    finally:
                        del dvar
                    wvar = mincfile.variables.get(f'{name}-width')
                    try:
                        if wvar is not None and len(wvar.shape) >= 1 and wvar.data.size > 0:
                            dim_dict['widths'] = self._get_array(wvar)
                    finally:
                        del wvar
                else:
                    del dvar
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

            # Info groups: all non-reserved, non-dimension, non-width variables
            all_dims = set(self._dim_names) | set(getattr(mincfile, 'dimensions', ()))
            for var_name in list(mincfile.variables):
                vname = str(var_name)
                if vname in _MINC1_RESERVED_VARS or vname in all_dims:
                    continue
                if vname.endswith('-width') and vname[:-6] in all_dims:
                    continue
                var = mincfile.variables[var_name]
                vartype_raw = getattr(var, 'vartype', None)
                var_attrs = getattr(var, '_attributes', {})
                del var
                if vartype_raw is not None and _decode_attr(vartype_raw) in (
                    'dimension____',
                    'dim-width____',
                ):
                    continue
                self._info[vname] = {
                    str(k): _normalize_attr_value(v) for k, v in var_attrs.items()
                }

            # Cache optional image-min / image-max as owned float64 arrays so no
            # netcdf_variable mmap views remain referenced outside mincfile.variables
            imax_var = mincfile.variables.get('image-max')
            self._imax_dims: tuple[str, ...] = ()
            self._image_max_arr: np.ndarray | None = None
            try:
                if imax_var is not None:
                    self._imax_dims = self._get_dimensions(imax_var)
                    self._image_max_arr = self._get_array(imax_var)
            finally:
                del imax_var

            imin_var = mincfile.variables.get('image-min')
            self._imin_dims: tuple[str, ...] = ()
            self._image_min_arr: np.ndarray | None = None
            try:
                if imin_var is not None:
                    self._imin_dims = self._get_dimensions(imin_var)
                    self._image_min_arr = self._get_array(imin_var)
            finally:
                del imin_var

            if complete is not None and _decode_attr(complete) == 'false':
                warnings.warn('MINC image marked incomplete (complete=false)')
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        """Close underlying file if owned."""
        if self._owns_file and self._mincfile is not None:
            self._mincfile.close()
        self._mincfile = None

    def __del__(self) -> None:
        if getattr(self, '_owns_file', False) and getattr(self, '_mincfile', None) is not None:
            try:
                self._mincfile.close()
            except Exception:
                pass
        self._mincfile = None

    def _get_dimensions(self, var: ty.Any) -> tuple[str, ...]:
        """Return tuple of dimension names for NetCDF variable ``var``."""
        return tuple(str(d) for d in var.dimensions)

    def get_data_dtype(self) -> np.dtype[ty.Any]:
        """Return big-endian NumPy storage dtype of the MINC1 image variable."""
        return self._dtype

    def get_data_shape(self) -> tuple[int, ...]:
        """Return shape tuple of the MINC1 image variable."""
        return self._shape

    def _get_valid_range(self) -> np.ndarray:
        """Return validated ``[dmin, dmax]`` float64 range for image voxels."""
        return _extract_valid_range(
            self._raw_valid_range,
            self._raw_valid_min,
            self._raw_valid_max,
            self._dtype,
            is_netcdf=True,
        )

    def _get_scalar(self, var: ty.Any) -> float:
        """Return scalar float value from a NetCDF variable."""
        dtype = _get_nc_var_dtype(var)
        return float(np.asarray(var.data).view(dtype).item())

    def _get_array(self, var: ty.Any) -> np.ndarray:
        """Return native-endian float64 array from a NetCDF variable."""
        dtype = _get_nc_var_dtype(var)
        return np.asarray(var.data).view(dtype).astype(np.float64)

    def _get_scale_info(
        self,
    ) -> tuple[np.ndarray, tuple[str, ...], np.ndarray, tuple[str, ...]] | None:
        """Return ``(imin_arr, imin_dims, imax_arr, imax_dims)`` or ``None``."""
        if self._image_min_arr is None or self._image_max_arr is None:
            return None
        return (
            self._image_min_arr,
            self._imin_dims,
            self._image_max_arr,
            self._imax_dims,
        )

    def _get_image_var(self) -> ty.Any:
        if self._mincfile is None or 'image' not in self._mincfile.variables:
            raise MincError('MINC1 file has been closed')
        return self._mincfile.variables['image']

    def get_unscaled_data(self, sliceobj: ty.Any = ()) -> np.ndarray | np.generic:
        """Return raw unscaled voxel data for ``sliceobj`` as an isolated copy.

        Parameters
        ----------
        sliceobj : tuple or slice specifier, optional
            Slice specification.  Default ``()`` returns the full volume.

        Returns
        -------
        raw_arr : ndarray or numpy scalar
            Copy of raw stored voxel values in storage dtype.
        """
        img_var = self._get_image_var()
        is_empty = _is_empty_sliceobj(sliceobj)
        if not is_empty and _has_scalar_bool(sliceobj):
            raise ValueError('Cannot handle fancy indexing')
        view_data = img_var.data.view(self._dtype)
        data = view_data if is_empty else view_data[sliceobj]
        if np.ndim(data) == 0:
            return data.copy()
        return np.array(data, copy=True)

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
        img_var = self._get_image_var()
        is_empty = _is_empty_sliceobj(sliceobj)
        if not is_empty and _has_scalar_bool(sliceobj):
            raise ValueError('Cannot handle fancy indexing')
        # View with big-endian signed/unsigned dtype BEFORE slicing so scalar
        # indexing unpacks cleanly into native endianness without byte-swapping.
        view_data = img_var.data.view(self._dtype)
        data = view_data if is_empty else view_data[sliceobj]
        return self._normalize(data, sliceobj, out_of_range=out_of_range, dtype=dtype)


class Minc1Header(MincHeader):
    """Header class for MINC1 (NetCDF-3) images."""

    _format_name: ty.ClassVar[str] = 'MINC1'
    _supported_dtypes: ty.ClassVar[frozenset[np.dtype[ty.Any]]] = _MINC1_SUPPORTED_DTYPES

    @classmethod
    def _from_minc_file(klass, minc_file: _MincBaseFile) -> Self:
        hdr = super()._from_minc_file(minc_file)
        if hdr._dtype.names is None:
            hdr._dtype = hdr._dtype.newbyteorder('=')
        return hdr

    @classmethod
    def may_contain_header(klass, binaryblock: bytes) -> bool:
        """Return True if ``binaryblock`` starts with a NetCDF-3 magic header."""
        return binaryblock[:4] in (b'CDF\x01', b'CDF\x02')

    @classmethod
    def from_fileobj(klass, fileobj: io.IOBase) -> Self:
        """Read a :class:`Minc1Header` from a seekable binary file-like object.

        The caller's ``fileobj`` is never closed.

        Parameters
        ----------
        fileobj : io.IOBase
            Binary file-like object positioned at the start of a MINC1 stream.

        Returns
        -------
        header : Minc1Header
            Populated in-memory header instance.
        """
        ncf = netcdf_file(_NoCloseWrapper(fileobj), mode='r', mmap=False)
        minc_file = Minc1File(ncf, _owns_file=True)
        try:
            return klass._from_minc_file(minc_file)
        finally:
            minc_file.close()

    def write_to(self, fileobj: ty.Any) -> None:
        """Write this MINC1 header to a ``netcdf_file`` or binary stream.

        Parameters
        ----------
        fileobj : netcdf_file or io.IOBase
            When given an open writable ``netcdf_file``, populates global
            attributes, dimensions, ``rootvariable``, metadata group variables,
            and dimension variables directly.  When given a writable binary
            file-like object, serializes a complete valid MINC1 NetCDF-3
            container with a zero-filled placeholder image dataset matching
            this header's shape and dtype (without closing ``fileobj``), so
            :meth:`from_fileobj` can read it back cleanly.
        """
        raw_dt = self.get_data_dtype()
        if raw_dt.names is not None or raw_dt.newbyteorder('=') not in self._supported_dtypes:
            raise HeaderDataError(
                f'Data dtype {raw_dt} is not supported by {self.__class__.__name__}'
            )
        out_dtype = raw_dt.newbyteorder('=')
        shape = self.get_data_shape()
        if any(s <= 0 for s in shape):
            raise MincError(f'MINC1 requires positive dimension lengths, got shape {shape}')
        affine = self.get_best_affine()
        dim_names, spatial_axes, dimensions = _decompose_minc_affine(affine, shape, self)
        encoded_global, synced_global = _prepare_minc1_global_attrs(self)
        encoded_info, synced_info = _prepare_minc1_info(self._info, dim_names)
        encoded_dims, synced_dims = _prepare_minc1_dimensions(
            dim_names, spatial_axes, dimensions, self
        )

        if isinstance(fileobj, netcdf_file):
            _write_minc1_header_vars(
                fileobj,
                dim_names,
                dimensions,
                encoded_dims,
                encoded_global,
                encoded_info,
            )
        else:
            zeros = np.zeros(shape, dtype=out_dtype)
            stored, valid_range, scale_info = _quantize_minc_data(
                zeros,
                out_dtype,
                dim_names,
                'real___',
                supported_dtypes=self._supported_dtypes,
            )
            nc_version = _choose_nc_version(stored, dimensions, scale_info)
            buf = io.BytesIO()
            try:
                with netcdf_file(
                    _NoCloseWritableWrapper(buf), mode='w', version=nc_version
                ) as ncf:
                    _write_minc1_nc(
                        ncf,
                        stored,
                        dim_names,
                        dimensions,
                        encoded_dims,
                        encoded_global,
                        encoded_info,
                        valid_range,
                        scale_info,
                    )
                fileobj.write(buf.getvalue())
            finally:
                buf.close()

        # Sync in-memory header metadata with written MINC1 representation
        self._dim_names = dim_names
        self._spatial_axes = spatial_axes
        self._dimensions = _deep_copy_meta(synced_dims)
        self._global_attrs = _deep_copy_meta(synced_global)
        self._info = _deep_copy_meta(synced_info)
        self._labels = None
        self._affine = _reconstruct_minc1_affine(dim_names, spatial_axes, dimensions)
        self._dtype = out_dtype
        self._zooms = tuple(
            abs(float(dimensions[n]['step']))
            if 'step' in dimensions[n]
            else (0.0 if n == 'vector_dimension' else 1.0)
            for n in dim_names
        )


@deprecate_with_version(
    'Minc2Image is no longer a subclass of Minc1Image; check Minc2Image explicitly '
    'or test isinstance(img.header, MincHeader) to match both MINC1 and MINC2 images.',
    since='5.6',
    until='8.0',
)
def _warn_minc2_not_minc1_subclass() -> None:
    pass


def _is_minc2_image_subclass(subclass: type) -> bool:
    """Return True if ``subclass`` is ``Minc2Image`` (without eagerly importing ``minc2``)."""
    minc2_mod = sys.modules.get('nibabel.minc2')
    if minc2_mod is None:
        return False
    minc2_cls = getattr(minc2_mod, 'Minc2Image', None)
    return isinstance(minc2_cls, type) and issubclass(subclass, minc2_cls)


class _Minc1ImageMeta(type):
    """Temporary deprecation metaclass preserving ``isinstance(minc2_img, Minc1Image)``.

    :class:`Minc1Image` and :class:`~nibabel.minc2.Minc2Image` are now siblings
    inheriting from :class:`~nibabel._mincbase._MincBaseImage`.  Until the
    deprecation expires, ``isinstance(minc2_img, Minc1Image)`` and
    ``issubclass(Minc2Image, Minc1Image)`` still return ``True`` while emitting
    a :class:`DeprecationWarning`.
    """

    def __instancecheck__(cls, instance: object) -> bool:
        if type.__instancecheck__(cls, instance):
            return True
        if cls is Minc1Image and _is_minc2_image_subclass(type(instance)):
            _warn_minc2_not_minc1_subclass()
            return True
        return False

    def __subclasscheck__(cls, subclass: type) -> bool:
        if type.__subclasscheck__(cls, subclass):
            return True
        if cls is Minc1Image and _is_minc2_image_subclass(subclass):
            _warn_minc2_not_minc1_subclass()
            return True
        return False


class Minc1Image(_MincBaseImage, metaclass=_Minc1ImageMeta):
    """Class for MINC1 (NetCDF-3) format images.

    Reads and writes MINC1 volumes (``.mnc`` and compressed ``.mnc.gz`` /
    ``.mnc.bz2`` / ``.mnc.zst``) with zero optional dependencies into a
    :class:`Minc1Header` carrying full normalized MINC metadata and a lazy
    :class:`MincImageArrayProxy` for voxel data.
    """

    header_class: type[Minc1Header] = Minc1Header
    header: Minc1Header
    _meta_sniff_len: int = 4
    valid_exts: tuple[str, ...] = ('.mnc',)
    files_types: tuple[tuple[str, str], ...] = (('image', '.mnc'),)
    rw: bool = True

    @classmethod
    def from_file_map(
        klass,
        file_map: FileMap,
        *,
        mmap: bool | ty.Literal['c', 'r'] = True,
        keep_file_open: bool | None = None,
        out_of_range: OutOfRangeMode = 'clip',
    ) -> Self:
        """Create a :class:`Minc1Image` from a ``file_map`` mapping.

        Parameters
        ----------
        file_map : dict
            Mapping containing ``'image'`` :class:`~nibabel.fileholders.FileHolder`.
        mmap : {True, False, 'c', 'r'}, optional
            Controls memory mapping for uncompressed filesystem paths.
        keep_file_open : {None, True, False}, optional
            Validated for interface consistency with other image classes.
        out_of_range : {'clip', 'extrapolate', 'nan'}, optional
            Handling for integer voxels outside ``valid_range`` during scaling.

        Returns
        -------
        img : Minc1Image
            Loaded MINC1 image.
        """
        mmap, _ = _validate_open_params(mmap, keep_file_open)
        out_of_range = _validate_out_of_range(out_of_range)
        holder = file_map['image']
        minc_file: Minc1File | None = None
        ncf: ty.Any = None
        try:
            if holder.fileobj is not None:
                holder.fileobj.seek(holder.pos)
                ncf = netcdf_file(_NoCloseWrapper(holder.fileobj), mode='r', mmap=False)
                minc_file = Minc1File(ncf, _owns_file=True)
            elif holder.filename is not None:
                fname = os.fspath(holder.filename)
                _, _, trailing = splitext_addext(fname, klass._compressed_suffixes)
                is_compressed = bool(trailing)
                if not is_compressed and holder.pos == 0 and bool(mmap):
                    ncf = netcdf_file(fname, mode='r', mmap=True)
                    minc_file = Minc1File(ncf, _owns_file=True, _filename=fname)
                else:
                    with holder.get_prepare_fileobj('rb') as fobj:
                        ncf = netcdf_file(_NoCloseWrapper(fobj), mode='r', mmap=False)
                        minc_file = Minc1File(ncf, _owns_file=True, _filename=fname)
            else:
                # Raise standard FileHolderError
                holder.get_prepare_fileobj('rb')

            assert minc_file is not None
            return klass._build_from_minc_file(
                minc_file,
                file_map,
                out_of_range=out_of_range,
            )
        except Exception:
            if minc_file is not None:
                minc_file.close()
            elif ncf is not None:
                ncf.close()
            raise

    def to_filename(self, filename: FileSpec, **kwargs: ty.Any) -> None:
        """Write image to MINC1 file implied by ``filename``.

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

        Writes a ``libminc``-compatible MINC1 NetCDF-3 file (automatically
        selecting CDF-1 or CDF-2 64-bit offsets, placing ``image`` last) to a
        filesystem path (including ``.gz``/``.bz2``/``.zst`` compressed
        outputs) or binary file-like object with zero optional dependencies.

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
        if file_map is None:
            file_map = self.file_map
        holder = file_map['image']
        if holder.fileobj is None and holder.filename is None:
            raise FileHolderError('No filename or fileobj present')

        self.update_header()
        hdr = self._header
        assert isinstance(hdr, Minc1Header)

        # Resolve and validate target storage dtype without mutating header
        raw_dt = hdr.get_data_dtype() if dtype is None else np.dtype(dtype)
        if raw_dt.names is not None or raw_dt.newbyteorder('=') not in hdr._supported_dtypes:
            raise HeaderDataError(
                f'Data dtype {raw_dt} is not supported by {hdr.__class__.__name__}'
            )
        out_dtype = raw_dt.newbyteorder('=')

        if any(s <= 0 for s in self.shape):
            raise MincError(f'MINC1 requires positive dimension lengths, got shape {self.shape}')

        affine = self._affine if self._affine is not None else hdr.get_best_affine()
        dim_names, spatial_axes, dimensions = _decompose_minc_affine(affine, self.shape, hdr)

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
            np.issubdtype(out_dtype, np.integer)
            and isinstance(dataobj, MincImageArrayProxy)
            and dataobj._shape == dataobj._orig_shape
            and dataobj.dtype.names is None
            and dataobj.dtype.newbyteorder('=') == out_dtype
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
            'real___',
            supported_dtypes=hdr._supported_dtypes,
            proxy_raw=proxy_raw,
        )
        encoded_global, synced_global = _prepare_minc1_global_attrs(hdr)
        encoded_info, synced_info = _prepare_minc1_info(hdr._info, dim_names)
        encoded_dims, synced_dims = _prepare_minc1_dimensions(
            dim_names, spatial_axes, dimensions, hdr
        )
        nc_version = _choose_nc_version(stored, dimensions, scale_info)

        def _dump_to_nc(ncf: ty.Any) -> None:
            _write_minc1_nc(
                ncf,
                stored,
                dim_names,
                dimensions,
                encoded_dims,
                encoded_global,
                encoded_info,
                valid_range,
                scale_info,
            )

        if holder.fileobj is not None:
            fobj = holder.fileobj
            buf = io.BytesIO()
            try:
                with netcdf_file(
                    _NoCloseWritableWrapper(buf), mode='w', version=nc_version
                ) as ncf:
                    _dump_to_nc(ncf)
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
                    with netcdf_file(
                        _NoCloseWritableWrapper(buf), mode='w', version=nc_version
                    ) as ncf:
                        _dump_to_nc(ncf)
                    payload = buf.getvalue()
                finally:
                    buf.close()
                with ImageOpener(fname, 'wb') as out_f:
                    if holder.pos != 0:
                        out_f.seek(holder.pos)
                    out_f.write(payload)
            elif self._holds_open_path(fname):
                # Write atomically to a sibling temp file when overwriting an open/mmapped path
                parent_dir = os.path.dirname(os.path.abspath(fname)) or '.'
                fd, tmp_name = tempfile.mkstemp(dir=parent_dir, suffix='.mnc.tmp')
                try:
                    with (
                        os.fdopen(fd, 'w+b') as tmp_f,
                        netcdf_file(
                            _NoCloseWritableWrapper(tmp_f), mode='w', version=nc_version
                        ) as ncf,
                    ):
                        _dump_to_nc(ncf)
                    # Close the open netcdf_file / mmap handle before replacing
                    # the target path (Windows MoveFileExW rejects replacing
                    # open or memory-mapped files).
                    ty.cast('MincImageArrayProxy', self._dataobj).minc_file.close()
                    os.replace(tmp_name, fname)
                except Exception:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
                    raise
            else:
                with (
                    open(fname, 'w+b') as bin_f,
                    netcdf_file(
                        _NoCloseWritableWrapper(bin_f), mode='w', version=nc_version
                    ) as ncf,
                ):
                    _dump_to_nc(ncf)

        # Sync in-memory header with written metadata when no temporary dtype override
        if dtype is None:
            synced_zooms = tuple(
                abs(float(dimensions[n]['step']))
                if 'step' in dimensions[n]
                else (0.0 if n == 'vector_dimension' else 1.0)
                for n in dim_names
            )
            synced_affine = _reconstruct_minc1_affine(dim_names, spatial_axes, dimensions)
            self._header = self.header_class._from_raw_fields(
                data_dtype=out_dtype,
                shape=self.shape,
                zooms=synced_zooms,
                affine=synced_affine,
                dim_names=dim_names,
                spatial_axes=spatial_axes,
                dimensions=synced_dims,
                global_attrs=synced_global,
                info=synced_info,
                labels=None,
            )
        self.file_map = file_map


load = Minc1Image.from_filename
save = Minc1Image.instance_to_filename
