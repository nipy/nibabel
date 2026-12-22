# emacs: -*- mode: python-mode; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
#
#   See COPYING file distributed along with the NiBabel package for the
#   copyright and license terms.
#
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
"""Read MINC1 (NetCDF-3) format images.

MINC1 images use the NetCDF-3 classic or 64-bit offset binary container
(``CDF\\x01`` / ``CDF\\x02``) and are read using NiBabel's built-in pure-Python
NetCDF reader with zero optional dependencies.
"""

from __future__ import annotations

import os
import sys
import typing as ty
import warnings

import numpy as np

from ._mincbase import (
    _MINC1_SUPPORTED_DTYPES,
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
    _validate_open_params,
    _validate_out_of_range,
    _validate_spacing,
)
from .deprecated import deprecate_with_version
from .externals.netcdf import netcdf_file
from .filename_parser import splitext_addext

if ty.TYPE_CHECKING:
    import io

    import numpy.typing as npt

    from ._typing import Self
    from .fileholders import FileMap

__all__ = [
    'Minc1File',
    'Minc1Header',
    'Minc1Image',
    'MincError',
    'MincHeader',
    'MincImageArrayProxy',
    'load',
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

    def __init__(self, mincfile: ty.Any, *, _owns_file: bool = False) -> None:
        self._mincfile: ty.Any = mincfile
        self._owns_file: bool = _owns_file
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

    Reads MINC1 volumes (``.mnc`` and compressed ``.mnc.gz`` / ``.mnc.bz2`` /
    ``.mnc.zst``) into a :class:`Minc1Header` carrying full normalized MINC
    metadata and a lazy :class:`MincImageArrayProxy` for voxel data.
    """

    header_class: type[Minc1Header] = Minc1Header
    header: Minc1Header
    _meta_sniff_len: int = 4
    valid_exts: tuple[str, ...] = ('.mnc',)
    files_types: tuple[tuple[str, str], ...] = (('image', '.mnc'),)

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
                _, _, trailing = splitext_addext(holder.filename, klass._compressed_suffixes)
                is_compressed = bool(trailing)
                if not is_compressed and holder.pos == 0 and bool(mmap):
                    ncf = netcdf_file(os.fspath(holder.filename), mode='r', mmap=True)
                    minc_file = Minc1File(ncf, _owns_file=True)
                else:
                    with holder.get_prepare_fileobj('rb') as fobj:
                        ncf = netcdf_file(_NoCloseWrapper(fobj), mode='r', mmap=False)
                        minc_file = Minc1File(ncf, _owns_file=True)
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


load = Minc1Image.from_filename
