# emacs: -*- mode: python-mode; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
#
#   See COPYING file distributed along with the NiBabel package for the
#   copyright and license terms.
#
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
"""Read MINC1 format images"""

from __future__ import annotations

import os
import warnings
from numbers import Integral
from threading import RLock

import numpy as np

from . import arrayproxy
from .externals.netcdf import netcdf_file
from .filebasedimages import SerializableImage
from .filename_parser import splitext_addext
from .fileslice import canonical_slicers
from .spatialimages import HeaderDataError, SpatialHeader, SpatialImage

_dt_dict = {
    ('b', 'unsigned'): np.uint8,
    ('b', 'signed__'): np.int8,
    ('h', 'unsigned'): np.uint16,
    ('h', 'signed__'): np.int16,
    ('i', 'unsigned'): np.uint32,
    ('i', 'signed__'): np.int32,
}

# libminc defaults (miget_datatype): NC_BYTE -> unsigned, NC_SHORT/NC_INT -> signed
_default_nc_dt = {
    'b': np.uint8,
    'h': np.int16,
    'i': np.int32,
}

# See
# https://en.wikibooks.org/wiki/MINC/Reference/MINC1-programmers-guide#MINC_specific_convenience_functions
_SPATIAL_DEFAULT_COS = {
    'xspace': (1.0, 0.0, 0.0),
    'yspace': (0.0, 1.0, 0.0),
    'zspace': (0.0, 0.0, 1.0),
    'xfrequency': (1.0, 0.0, 0.0),
    'yfrequency': (0.0, 1.0, 0.0),
    'zfrequency': (0.0, 0.0, 1.0),
}
_default_dir_cos = _SPATIAL_DEFAULT_COS


class MincError(Exception):
    """Error when reading MINC files"""


def _decode_attr(val, encoding='latin-1'):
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


def _as_scalar_float(val):
    """Extract a Python float from a scalar or 1-element array attribute."""
    arr = np.asarray(val)
    if arr.size != 1:
        raise MincError(f'Expected scalar numeric attribute, got shape {arr.shape}')
    return float(arr.item())


def _is_spatial_dim(name, dim):
    """Return True if a MINC dimension represents a spatial (or sfreq) axis."""
    if dim is not None:
        dim_class = getattr(dim, 'class', None)
        if dim_class is not None:
            return _decode_attr(dim_class) in ('spatial', 'sfreq__')
    return name in _SPATIAL_DEFAULT_COS


def _validate_spacing(dim, is_spatial):
    """Validate MINC dimension ``spacing`` attribute."""
    if dim is None:
        return
    raw_spacing = getattr(dim, 'spacing', None)
    del dim
    if raw_spacing is None:
        return
    spacing = _decode_attr(raw_spacing)
    if spacing == 'irregular':
        if is_spatial:
            raise ValueError('Irregular spacing not supported')
    elif spacing != 'regular__':
        warnings.warn(f'Invalid spacing declaration: {spacing}; assuming regular')


def _interpret_nc_numeric(val, ddt):
    """Reinterpret signed NetCDF integer values as unsigned when ``ddt`` is unsigned."""
    arr = np.asarray(val)
    if np.issubdtype(ddt, np.unsignedinteger) and np.issubdtype(arr.dtype, np.signedinteger):
        u_dtype = np.dtype(f'{arr.dtype.byteorder}u{arr.dtype.itemsize}')
        arr = arr.view(u_dtype)
    return arr


def _get_nc_var_dtype(var):
    """Determine big-endian numpy dtype for a MINC1 NetCDF variable."""
    typecode = var.typecode()
    raw_sign = getattr(var, 'signtype', None)
    del var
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


def _extract_valid_range(raw_vr, raw_vmin, raw_vmax, ddt, *, is_netcdf=False):
    """Compute validated ``[dmin, dmax]`` float64 range for a MINC image."""
    ddt = np.dtype(ddt)
    if np.issubdtype(ddt, np.floating):
        finfo = np.finfo(ddt)
        default_min, default_max = float(-finfo.max), float(finfo.max)
        type_min, type_max = default_min, default_max
    elif np.issubdtype(ddt, np.integer):
        info = np.iinfo(ddt)
        default_min, default_max = float(info.min), float(info.max)
        type_min, type_max = default_min, default_max
    else:
        return np.array([0.0, 1.0], dtype=np.float64)

    def _conv(val):
        return _interpret_nc_numeric(val, ddt) if is_netcdf else np.asarray(val)

    vr_arr = None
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
    if np.issubdtype(ddt, np.integer) and (dmin < type_min or dmax > type_max):
        warnings.warn(
            f'Valid range ({dmin}, {dmax}) outside input data type range ({type_min}, {type_max})'
        )
    return np.array([dmin, dmax], dtype=np.float64)


def _is_empty_sliceobj(sliceobj):
    return isinstance(sliceobj, tuple) and len(sliceobj) == 0


def _has_scalar_bool(sliceobj):
    items = sliceobj if isinstance(sliceobj, tuple) else (sliceobj,)
    return any(
        isinstance(s, (bool, np.bool_))
        or (isinstance(s, np.ndarray) and s.ndim == 0 and s.dtype.kind == 'b')
        for s in items
    )


def _validate_open_params(mmap, keep_file_open):
    if mmap not in (True, False, 'c', 'r'):
        raise ValueError("mmap should be one of {True, False, 'c', 'r'}")
    if keep_file_open is None:
        keep_file_open = arrayproxy.KEEP_FILE_OPEN_DEFAULT
    if keep_file_open not in (True, False):
        raise ValueError('keep_file_open should be one of {None, True, False}')
    return mmap, keep_file_open


class _NoCloseWrapper:
    """File-like proxy delegating I/O while suppressing ``close()``."""

    def __init__(self, fobj):
        self._fobj = fobj

    def read(self, *args, **kwargs):
        return self._fobj.read(*args, **kwargs)

    def seek(self, *args, **kwargs):
        return self._fobj.seek(*args, **kwargs)

    def tell(self):
        return self._fobj.tell()

    def readable(self):
        return getattr(self._fobj, 'readable', lambda: True)()

    def seekable(self):
        return getattr(self._fobj, 'seekable', lambda: True)()

    def flush(self):
        pass

    @property
    def closed(self):
        return self._fobj.closed

    def close(self):
        pass


class Minc1File:
    """Class to wrap MINC1 format opened netcdf object

    Although it has some of the same methods as a ``Header``, we use
    this only when reading a MINC file, to pull out useful header
    information, and for the method of reading the data out
    """

    def __init__(self, mincfile, *, _owns_file=False):
        self._mincfile = mincfile
        self._owns_file = _owns_file
        self._volume_class = 'real___'
        self._image = None
        self._dims = []
        self._image_max = None
        self._image_min = None
        try:
            try:
                self._image = mincfile.variables['image']
            except KeyError as err:
                raise MincError('MINC1 file does not contain an "image" variable') from err
            self._dim_names = tuple(self._image.dimensions)
            self._dims = [self._mincfile.variables.get(s) for s in self._dim_names]
            self._spatial_dims = [
                name
                for i, name in enumerate(self._dim_names)
                if _is_spatial_dim(name, self._dims[i])
            ]
            spatial_set = set(self._spatial_dims)
            for i, name in enumerate(self._dim_names):
                _validate_spacing(self._dims[i], is_spatial=(name in spatial_set))
            self._image_max = self._mincfile.variables.get('image-max')
            self._image_min = self._mincfile.variables.get('image-min')
            complete = getattr(self._image, 'complete', None)
            if complete is not None and _decode_attr(complete) == 'false':
                warnings.warn('MINC image marked incomplete (complete=false)')
        except Exception:
            self.close()
            raise

    def close(self):
        """Release variable views and close underlying file if owned."""
        self._image = None
        self._dims = []
        self._image_max = None
        self._image_min = None
        if self._owns_file and self._mincfile is not None:
            self._mincfile.close()
        self._mincfile = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __del__(self):
        # Release views into netcdf mmap buffer before _mincfile is finalized
        self._image = None
        self._dims = []
        self._image_max = None
        self._image_min = None
        if getattr(self, '_owns_file', False) and getattr(self, '_mincfile', None) is not None:
            try:
                self._mincfile.close()
            except Exception:
                pass
        self._mincfile = None

    def _get_spatial_axes(self):
        spatial_set = set(self._spatial_dims)
        return tuple(i for i, name in enumerate(self._dim_names) if name in spatial_set)

    def _get_dimensions(self, var):
        # Dimensions for a particular variable
        # Differs for MINC1 and MINC2 - see:
        # https://en.wikibooks.org/wiki/MINC/Reference/MINC2.0_File_Format_Reference#Associating_HDF5_dataspaces_with_MINC_dimensions
        return tuple(var.dimensions)

    def get_data_dtype(self):
        return _get_nc_var_dtype(self._image)

    def get_data_shape(self):
        return self._image.data.shape

    def get_zooms(self):
        """Get real-world sizes of voxels"""
        # zooms must be positive on spatial axes; steps in MINC can be negative
        zooms = []
        spatial_set = set(self._spatial_dims)
        for i, name in enumerate(self._dim_names):
            dim = self._dims[i]
            has_step = dim is not None and hasattr(dim, 'step')
            raw_step = dim.step if has_step else None
            del dim
            if has_step:
                step = _as_scalar_float(raw_step)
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

    def get_affine(self):
        nspatial = len(self._spatial_dims)
        if nspatial != 3:
            raise MincError(f'Image does not have 3 spatial dimensions (got {nspatial})')
        rot_mat = np.eye(3, dtype=np.float64)
        steps = np.zeros((3,), dtype=np.float64)
        starts = np.zeros((3,), dtype=np.float64)
        dim_names = list(self._dim_names)  # for indexing in loop
        for i, name in enumerate(self._spatial_dims):
            dim = self._dims[dim_names.index(name)]
            has_cos = dim is not None and hasattr(dim, 'direction_cosines')
            raw_cos = dim.direction_cosines if has_cos else None
            has_step = dim is not None and hasattr(dim, 'step')
            raw_step = dim.step if has_step else None
            has_start = dim is not None and hasattr(dim, 'start')
            raw_start = dim.start if has_start else None
            del dim
            if has_cos:
                cos = np.asarray(raw_cos, dtype=np.float64)
            elif name in _SPATIAL_DEFAULT_COS:
                cos = np.asarray(_SPATIAL_DEFAULT_COS[name], dtype=np.float64)
            else:
                raise MincError(f'Spatial dimension {name!r} is missing direction_cosines')
            if cos.shape != (3,) or not np.all(np.isfinite(cos)):
                raise MincError(f'Invalid direction_cosines {cos!r} for dimension {name!r}')
            norm = np.linalg.norm(cos)
            if norm == 0.0:
                raise MincError(f'Zero direction_cosines vector for dimension {name!r}')
            rot_mat[:, i] = cos / norm
            step = _as_scalar_float(raw_step) if has_step else 1.0
            start = _as_scalar_float(raw_start) if has_start else 0.0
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

    def _get_valid_range(self):
        """Return valid range for image data

        The valid range can come from the image 'valid_range' or
        image 'valid_min' and 'valid_max', or, failing that, from the
        data type range
        """
        return _extract_valid_range(
            getattr(self._image, 'valid_range', None),
            getattr(self._image, 'valid_min', None),
            getattr(self._image, 'valid_max', None),
            self.get_data_dtype(),
            is_netcdf=True,
        )

    def _get_scalar(self, var):
        """Get scalar value from NetCDF scalar"""
        dtype = _get_nc_var_dtype(var)
        return float(np.asarray(var.data).view(dtype).item())

    def _get_array(self, var):
        """Get float64 array from NetCDF array"""
        dtype = _get_nc_var_dtype(var)
        return np.asarray(var.data).view(dtype).astype(np.float64)

    def _get_scale_info(self):
        """Return ``(imin_arr, imin_dims, imax_arr, imax_dims)`` or ``None``."""
        if self._image_min is None or self._image_max is None:
            return None
        return (
            self._get_array(self._image_min),
            self._get_dimensions(self._image_min),
            self._get_array(self._image_max),
            self._get_dimensions(self._image_max),
        )

    def _slice_scale_array(self, arr, var_dims, sliceobj, shape):
        """Slice and align a scale array (`image-min` or `image-max`) to match sliced data."""
        arr = np.asarray(arr, dtype=np.float64)
        var_dims = tuple(var_dims)
        if len(var_dims) == 0:
            if arr.ndim == 0:
                return float(arr.item())
            if arr.ndim == 1 and arr.shape == (1,) and (len(shape) == 0 or shape[0] != 1):
                return float(arr.item())
            if arr.ndim > len(self._dim_names):
                raise MincError('Scaling variable has more dimensions than image')
            # HDF5-rank prefix fallback when dimorder is omitted (DS-12)
            var_dims = tuple(self._dim_names[: arr.ndim])

        if len(var_dims) != arr.ndim:
            raise MincError(
                f'Scaling variable dimensions {var_dims} do not match array ndim {arr.ndim}'
            )
        if len(set(var_dims)) != len(var_dims):
            raise MincError(f'Duplicate dimensions in scaling variable: {var_dims}')

        var_axes = []
        for k, dname in enumerate(var_dims):
            if dname not in self._dim_names:
                raise MincError(
                    f'Scaling dimension {dname!r} not in image dimensions {self._dim_names}'
                )
            ax = self._dim_names.index(dname)
            if arr.shape[k] != shape[ax]:
                raise MincError(
                    f'Scaling variable axis {k} ({dname!r}) has length {arr.shape[k]}, '
                    f'expected {shape[ax]}'
                )
            var_axes.append(ax)

        can_slicers = canonical_slicers(sliceobj, shape)
        img_slicers = [s for s in can_slicers if s is not None]
        assert len(img_slicers) == len(shape)

        arr_slicer = tuple(img_slicers[ax] for ax in var_axes)
        sliced = np.asarray(arr[arr_slicer], dtype=np.float64)

        kept_img_axes = [ax for ax in var_axes if not isinstance(img_slicers[ax], Integral)]
        if len(kept_img_axes) > 1:
            order = list(np.argsort(kept_img_axes))
            if order != list(range(len(order))):
                sliced = np.transpose(sliced, order)
                kept_img_axes = [kept_img_axes[i] for i in order]

        kept_set = set(kept_img_axes)
        expand_slicer = []
        img_ax = 0
        for s in can_slicers:
            if s is None:
                expand_slicer.append(None)
            else:
                if not isinstance(s, Integral):
                    expand_slicer.append(slice(None) if img_ax in kept_set else None)
                img_ax += 1
        return sliced[tuple(expand_slicer)] if expand_slicer else sliced[()]

    def _normalize(self, data, sliceobj=()):
        """Apply scaling to image data `data` already sliced with `sliceobj`

        https://en.wikibooks.org/wiki/MINC/Reference/MINC1-programmers-guide#Pixel_values_and_real_values

        MINC normalization uses "image-min" and "image-max" variables to
        map the data from the valid range of the image to the range
        specified by "image-min" and "image-max".

        Parameters
        ----------
        data : ndarray or scalar
            data after applying `sliceobj` slicing to full image
        sliceobj : tuple, optional
            slice definition. If not specified, assume no slicing has been
            applied to `data`
        """
        vclass = getattr(self, '_volume_class', 'real___')
        raw_dt = np.dtype(data.dtype)

        # Structured compound dtypes (MINC2 complex or uniform record)
        if raw_dt.names is not None:
            if raw_dt.names == ('real', 'imag'):
                r_dt = raw_dt.fields['real'][0]
                i_dt = raw_dt.fields['imag'][0]
                if r_dt.kind == 'f' and i_dt.kind == 'f' and r_dt.itemsize == 4:
                    out_dt = np.complex64
                else:
                    out_dt = np.complex128
                if np.ndim(data) == 0:
                    return out_dt(complex(float(data['real']), float(data['imag'])))
                out = np.empty(data.shape, dtype=out_dt)
                out.real = data['real']
                out.imag = data['imag']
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
            return np.array(data, dtype=native_dt, copy=True)

        # Unscaled non-real MINC2 volume classes (integer, label__, complex, array__)
        if vclass in ('integer', 'label__', 'complex', 'array__'):
            native_dt = raw_dt.newbyteorder('=')
            if np.ndim(data) == 0:
                return native_dt.type(data)
            return np.array(data, dtype=native_dt, copy=True)

        dmin, dmax = self._get_valid_range()
        scale_info = self._get_scale_info()
        if scale_info is None:
            imin = 0.0
            imax = 1.0
        else:
            imin_arr, imin_dims, imax_arr, imax_dims = scale_info
            shape = self.get_data_shape()
            imin = self._slice_scale_array(imin_arr, imin_dims, sliceobj, shape)
            imax = self._slice_scale_array(imax_arr, imax_dims, sliceobj, shape)

        out_data = np.clip(data, np.float64(dmin), np.float64(dmax))
        if dmax == dmin:
            if np.ndim(out_data) == 0:
                return np.float64(np.asarray(imin, dtype=np.float64).item())
            return np.broadcast_to(np.asarray(imin, dtype=np.float64), out_data.shape).copy()

        imax_f = np.asarray(imax, dtype=np.float64)
        imin_f = np.asarray(imin, dtype=np.float64)
        slope = (imax_f - imin_f) / (dmax - dmin)
        if np.ndim(out_data) == 0:
            return np.float64(
                np.asarray((out_data - dmin) * slope + imin_f, dtype=np.float64).item()
            )
        out_data -= dmin
        out_data *= slope
        out_data += imin_f
        return out_data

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
        if self._image is None:
            raise MincError('MINC1 file has been closed')
        is_empty = _is_empty_sliceobj(sliceobj)
        if not is_empty and _has_scalar_bool(sliceobj):
            raise ValueError('Cannot handle fancy indexing')
        dtype = self.get_data_dtype()
        # View with big-endian signed/unsigned dtype BEFORE slicing so scalar
        # indexing unpacks cleanly into native endianness without byte-swapping.
        view_data = self._image.data.view(dtype)
        data = view_data if is_empty else view_data[sliceobj]
        return self._normalize(data, sliceobj)


class MincImageArrayProxy:
    """MINC implementation of array proxy protocol

    The array proxy allows us to freeze the passed fileobj and
    header such that it returns the expected data array.
    """

    def __init__(self, minc_file):
        self.minc_file = minc_file
        self._shape = minc_file.get_data_shape()
        self._lock = RLock()

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop('_lock', None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = RLock()

    @property
    def shape(self):
        return self._shape

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def is_proxy(self):
        return True

    def __array__(self, dtype=None):
        """Read data from file and apply scaling, casting to ``dtype``

        If ``dtype`` is unspecified, the dtype is automatically determined.

        Parameters
        ----------
        dtype : numpy dtype specifier, optional
            A numpy dtype specifier specifying the type of the returned array.

        Returns
        -------
        array
            Scaled image data with type `dtype`.
        """
        with self._lock:
            arr = self.minc_file.get_scaled_data(sliceobj=())
        if dtype is not None:
            arr = arr.astype(dtype, copy=False)
        return arr

    def __getitem__(self, sliceobj):
        """Read slice `sliceobj` of data from file"""
        with self._lock:
            return self.minc_file.get_scaled_data(sliceobj)


class MincHeader(SpatialHeader):
    """Class to contain header for MINC formats"""

    # We don't use the data layout - this just in case we do later
    data_layout = 'C'

    def __init__(
        self,
        data_dtype=np.float32,
        shape=(0,),
        zooms=None,
        *,
        affine=None,
        dim_names=None,
        spatial_axes=None,
    ):
        self._affine = None if affine is None else np.array(affine, dtype=np.float64, copy=True)
        self._dim_names = None if dim_names is None else tuple(dim_names)
        if spatial_axes is not None:
            self._spatial_axes = tuple(spatial_axes)
        elif self._dim_names is not None:
            self._spatial_axes = tuple(
                i for i, name in enumerate(self._dim_names) if name in _SPATIAL_DEFAULT_COS
            )
        else:
            self._spatial_axes = (0, 1, 2)
        super().__init__(data_dtype, shape, zooms)

    def copy(self):
        return self.__class__(
            self._dtype,
            self._shape,
            self._zooms,
            affine=self._affine,
            dim_names=self._dim_names,
            spatial_axes=self._spatial_axes if self._dim_names is not None else None,
        )

    def set_data_shape(self, shape):
        super().set_data_shape(shape)
        if self._dim_names is not None and len(self._shape) != len(self._dim_names):
            self._dim_names = None
            self._spatial_axes = (0, 1, 2)

    def set_zooms(self, zooms):
        zooms = tuple(float(z) for z in zooms)
        shape = self.get_data_shape()
        ndim = len(shape)
        if len(zooms) != ndim:
            raise HeaderDataError(f'Expecting {ndim} zoom values for ndim {ndim}')
        spatial_set = set(self._spatial_axes)
        for i, z in enumerate(zooms):
            if i in spatial_set:
                if not (np.isfinite(z) and z > 0):
                    raise HeaderDataError('zooms must be positive')
            else:
                if not (np.isfinite(z) and z >= 0):
                    raise HeaderDataError('zooms must be positive')
        self._zooms = zooms

    def get_base_affine(self):
        if self._affine is not None:
            return self._affine.copy()
        return super().get_base_affine()

    get_best_affine = get_base_affine

    def data_to_fileobj(self, data, fileobj, rescale=True):
        """See Header class for an implementation we can't use"""
        raise NotImplementedError

    def data_from_fileobj(self, fileobj):
        """See Header class for an implementation we can't use"""
        raise NotImplementedError


class Minc1Header(MincHeader):
    @classmethod
    def may_contain_header(klass, binaryblock):
        return binaryblock[:4] in (b'CDF\x01', b'CDF\x02')


class Minc1Image(SpatialImage, SerializableImage):
    """Class for MINC1 format images

    The MINC1 image class uses the default header type, rather than a specific
    MINC header type - and reads the relevant information from the MINC file on
    load.
    """

    header_class: type[MincHeader] = Minc1Header
    header: MincHeader
    _meta_sniff_len: int = 4
    valid_exts: tuple[str, ...] = ('.mnc',)
    files_types: tuple[tuple[str, str], ...] = (('image', '.mnc'),)
    _compressed_suffixes: tuple[str, ...] = ('.gz', '.bz2', '.zst')

    makeable = True
    rw = False

    ImageArrayProxy = MincImageArrayProxy

    def _affine2header(self):
        """Unconditionally set affine and spatial zooms into the header"""
        assert self._affine is not None
        RZS = self._affine[:3, :3]
        vox = np.sqrt(np.sum(RZS * RZS, axis=0))
        hdr = self._header
        zooms = list(hdr.get_zooms())
        for i, ax in enumerate(hdr._spatial_axes):
            if i < len(vox) and ax < len(zooms):
                zooms[ax] = vox[i]
        hdr.set_zooms(zooms)
        hdr._affine = self._affine.copy()

    def to_filename(self, filename, **kwargs):
        file_map = self.filespec_to_file_map(filename)
        if not self.rw:
            raise NotImplementedError(f'Writing {self.__class__.__name__} is not supported')
        self.file_map = file_map
        self.to_file_map(**kwargs)

    @classmethod
    def from_file_map(klass, file_map, *, mmap=True, keep_file_open=None):
        mmap, _ = _validate_open_params(mmap, keep_file_open)
        holder = file_map['image']
        minc_file = None
        ncf = None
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
            elif ncf is not None:
                ncf.close()
            raise


load = Minc1Image.from_filename
