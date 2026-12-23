.. -*- mode: rst -*-
.. ex: set sts=4 ts=4 sw=4 et tw=79:
  ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ###
  #
  #   See COPYING file distributed along with the NiBabel package for the
  #   copyright and license terms.
  #
  ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ###

.. _minc-images:

########################
Working with MINC images
########################

This page describes the NiBabel implementation of the MINC_ (Medical Imaging
NetCDF) file format, covering both MINC1_ (NetCDF-3) and MINC2_ (HDF5)
images.

.. note::

   :class:`~nibabel.minc1.Minc1Image` is read-only.
   :class:`~nibabel.minc2.Minc2Image` supports both reading and writing
   ``libminc``-compatible MINC2 (HDF5) files when ``h5py >= 3.11`` is
   installed. Saving a MINC1 or NIfTI image to ``.mnc`` or ``.mnc2`` via
   :func:`nibabel.loadsave.save` automatically writes MINC2 format.

*************
Preliminaries
*************

We first set NumPy display parameters so printed arrays stay compact:

>>> import os
>>> import numpy as np
>>> np.set_printoptions(precision=2, suppress=True)
>>> import nibabel as nib
>>> from nibabel.testing import data_path

******************
MINC1 versus MINC2
******************

NiBabel supports both major versions of the MINC format through two sibling
image classes:

* :class:`~nibabel.minc1.Minc1Image` reads **MINC1** files stored in the
  classic NetCDF-3 container format (both CDF-1 32-bit and CDF-2 64-bit
  offsets). MINC1 support is built in using NiBabel's vendored pure-Python
  NetCDF-3 reader and requires **zero optional dependencies**.
* :class:`~nibabel.minc2.Minc2Image` reads and writes **MINC2** files stored
  in the HDF5 container format (under the ``/minc-2.0`` group). MINC2 support
  requires h5py_ ``>= 3.11``, which can be installed via pip_ using the
  ``minc2`` extra::

      pip install nibabel[minc2]

  The ``h5py`` package is imported lazily only when reading or writing a MINC2
  file (and :attr:`~nibabel.minc2.Minc2Image.rw` checks availability without
  importing ``h5py``), so importing ``nibabel`` incurs no HDF5 startup
  overhead.

Both formats commonly share the ``.mnc`` filename extension (MINC2 also
supports ``.mnc2``). :func:`nibabel.loadsave.load` automatically detects the
container format from the file's magic header bytes (``CDF\x01``/``CDF\x02``
for MINC1, 8-byte HDF5 signature for MINC2) and returns the appropriate image
class.

**************
Reading images
**************

Loading from disk
=================

Use :func:`nibabel.load` to load any MINC1 or MINC2 file (including
compressed ``.gz``, ``.bz2``, and ``.zst`` archives):

>>> minc1_fname = os.path.join(data_path, 'tiny.mnc')
>>> img = nib.load(minc1_fname)
>>> img
<nibabel.minc1.Minc1Image object at ...>
>>> img.shape
(10, 20, 20)
>>> img.get_data_dtype()
dtype('uint8')

For MINC2 files (when ``h5py`` is installed):

.. code-block:: python

   minc2_fname = os.path.join(data_path, 'small.mnc')
   m2_img = nib.load(minc2_fname)
   # Both .mnc and .mnc2 extensions (and .gz / .bz2 / .zst) are supported

Memory mapping and file handle lifecycle
========================================

Like other NiBabel proxy images (see :doc:`images_and_memory`), MINC images
load voxel data lazily through a :class:`~nibabel.minc1.MincImageArrayProxy`
accessible via ``img.dataobj``.

* **``mmap`` (MINC1):** For uncompressed MINC1 files on disk, passing
  ``mmap=True`` (the default) memory-maps the NetCDF-3 data array instead of
  copying the raw volume into RAM. Pass ``mmap=False`` to read eagerly into
  memory.
* **``keep_file_open`` (MINC2):** By default (``keep_file_open=False``),
  :class:`~nibabel.minc2.Minc2Image` reads header metadata and scaling
  parameters during :func:`~nibabel.load`, closes the underlying ``h5py.File``
  immediately, and reopens it briefly on demand when slicing ``img.dataobj``.
  Pass ``keep_file_open=True`` when performing many repeated slice reads on
  the same open MINC2 image to keep the HDF5 handle cached until the image is
  garbage-collected.

Loading from bytes or streams
=============================

Both :class:`~nibabel.minc1.Minc1Image` and
:class:`~nibabel.minc2.Minc2Image` implement the read methods of
:class:`~nibabel.filebasedimages.SerializableImage`, allowing you to load
MINC images directly from in-memory bytes or seekable file-like streams
without closing caller-owned streams:

>>> with open(minc1_fname, 'rb') as fobj:
...     raw_bytes = fobj.read()
>>> from_mem = nib.Minc1Image.from_bytes(raw_bytes)
>>> from_mem.shape
(10, 20, 20)

>>> import io
>>> with io.BytesIO(raw_bytes) as bio:
...     from_stream = nib.Minc1Image.from_stream(bio)
...     _ = from_stream.get_fdata()
...     bio.closed
False

******************
Coordinate systems
******************

World space and voxel origin
============================

MINC shares NiBabel's canonical **RAS+** world coordinate convention
(``xspace`` increases Left to Right, ``yspace`` Posterior to Anterior,
``zspace`` Inferior to Superior), and places voxel index ``(0, 0, 0)`` at the
center of the first voxel (see :doc:`coordinate_systems`):

>>> img.affine
array([[  0.,   0.,   2., -20.],
       [  0.,   2.,   0., -20.],
       [  2.,   0.,   0., -10.],
       [  0.,   0.,   0.,   1.]])

Notice that the columns of ``img.affine`` correspond to the **file-order**
spatial dimensions of the image. For ``tiny.mnc``, the array axes are ordered
``('zspace', 'yspace', 'xspace')``, so the first array axis maps to world Z,
the second to world Y, and the third to world X.

Direction cosines normalization
===============================

Each spatial dimension in a MINC file specifies a ``start``, ``step``, and
3-element ``direction_cosines`` vector (defaulting to the standard basis
vectors for ``xspace``/``yspace``/``zspace`` and
``xfrequency``/``yfrequency``/``zfrequency``). Matching ``libminc2``
(``miget_voxel_to_world``), NiBabel normalizes each spatial
``direction_cosines`` vector to unit length before forming the rotation and
translation columns of ``img.affine``, ensuring that the column norms match
``abs(step)``.

4D and non-spatial dimensions
=============================

Unlike NIfTI |--| where the first three axes are always spatial |--| MINC
files store dimensions in arbitrary file order. A 4D dynamic MINC image
commonly places ``time`` (or ``vector_dimension``) **first**, before the
spatial axes:

>>> img4d = nib.load(os.path.join(data_path, 'minc1_4d.mnc'))
>>> img4d.shape
(2, 10, 20, 20)
>>> img4d.header.dim_names
('time', 'zspace', 'yspace', 'xspace')
>>> img4d.header.get_zooms()
(1.0, 2.0, 2.0, 2.0)

Because NiBabel preserves the file's native array axis order rather than
transposing silently on load:

* Always inspect ``img.header.dim_names`` when indexing 4D or higher-D MINC
  volumes to see which array axes are spatial and which are non-spatial.
* ``img4d.affine`` maps the three **spatial** voxel axes (in their relative
  file order) to RAS+ world coordinates.
* Spatial-first helpers such as
  :meth:`~nibabel.spatialimages.SpatialImage.as_reoriented`,
  :func:`~nibabel.funcs.as_closest_canonical`, and ``img.slicer`` require
  spatial axes to be first (see :doc:`image_orientation`) and raise
  ``ValueError`` on 4D MINC images whose leading axis is non-spatial.

*************
Voxel scaling
*************

Valid range and slice-wise scaling
==================================

Integer MINC volumes store real-world intensities using a linear mapping
defined by the image's ``valid_range`` (or ``valid_min``/``valid_max``) and
global or slice-wise ``image-min`` and ``image-max`` arrays:

.. math::

   y = (x - d_{\min}) \cdot \frac{i_{\max} - i_{\min}}{d_{\max} - d_{\min}} + i_{\min}

When ``image-min`` and ``image-max`` vary along one or more outer dimensions
(for example, per slice along ``zspace`` or per frame along ``time``),
:class:`~nibabel.minc1.MincImageArrayProxy` automatically applies the
corresponding scale factors to any sliced subarray. Floating-point MINC
volumes (``float32``, ``float64``) bypass ``image-min``/``image-max`` scaling
and return their stored values directly.

MINC2 volume classes (``MI_CLASS_*``)
=====================================

MINC2 files record a volume class in ``/minc-2.0`` (exposed via
``header.volume_class``):

* ``'real___'`` (``MI_CLASS_REAL``, default): Applies ``valid_range`` and
  ``image-min``/``image-max`` scaling for integer storage (defaulting to
  ``[0.0, 1.0]`` when ``image-min``/``image-max`` are absent).
* ``'integer'`` (``MI_CLASS_INT``) and ``'label__'`` (``MI_CLASS_LABEL``):
  Returned as unscaled integer arrays. For label volumes stored with an HDF5
  enumeration dtype, label definitions are exposed via ``header.labels``.
* ``'complex'`` (``MI_CLASS_COMPLEX``): Complex compound datasets are
  returned as native NumPy complex arrays.
* ``'array__'`` (``MI_CLASS_UNIFORM_RECORD``): Uniform record datasets are
  returned unscaled.

Controlling out-of-range voxel handling
=======================================

Integer voxels outside ``[valid_min, valid_max]`` can be handled in three
modes via the ``out_of_range`` parameter on :func:`nibabel.load`,
:meth:`~nibabel.minc1.Minc1Image.from_filename`, or
:class:`~nibabel.minc1.MincImageArrayProxy`:

* ``'clip'`` *(default)*: Clips raw voxel values to ``[valid_min, valid_max]``
  before scaling, preserving backward compatibility and finite outputs.
* ``'extrapolate'``: Applies the linear scale equation without clipping,
  matching native ``libminc2`` (``miget_real_value_hyperslab``).
* ``'nan'``: Masks voxels outside ``[valid_min, valid_max]`` to ``np.nan``,
  matching ``mincstats`` / ICV valid-range masking.

.. code-block:: python

   # Exact libminc2 unclipped scaling:
   img_extrap = nib.load(minc1_fname, out_of_range='extrapolate')

   # Mask out-of-range voxels to NaN (matching mincstats):
   img_nan = nib.load(minc1_fname, out_of_range='nan')

Accessing unscaled voxel values
===============================

To inspect the raw stored voxel array without applying ``image-min`` /
``image-max`` scaling, use
:meth:`~nibabel.minc1.MincImageArrayProxy.get_unscaled` and the proxy's
``dtype`` property:

>>> img.dataobj.dtype
dtype('uint8')
>>> raw = img.dataobj.get_unscaled()
>>> raw.dtype
dtype('uint8')
>>> raw.shape
(10, 20, 20)

When calling ``np.asarray(img.dataobj, dtype=np.float32)`` or
``img.get_fdata(dtype=np.float32)``, scaling is performed directly into
``float32`` without allocating a full-volume ``float64`` intermediate.

******************************
Accessing MINC header metadata
******************************

:class:`~nibabel.minc1.Minc1Header` and :class:`~nibabel.minc2.Minc2Header`
(both subclasses of :class:`~nibabel.minc1.MincHeader`) parse MINC metadata
into normalized, in-memory Python and NumPy structures completely decoupled
from open file handles, using an identical schema for both MINC1 and MINC2.

Printing the header gives a concise human-readable summary:

>>> hdr = img.header
>>> print(hdr)  # doctest: +SKIP
<class 'nibabel.minc1.Minc1Header'> object, endian='|'
format          : MINC1
data_shape      : (10, 20, 20)
data_dtype      : uint8
dim_names       : ('zspace', 'yspace', 'xspace')
zooms           : (2.0, 2.0, 2.0)
units           : ('mm', 'mm', 'mm')
spacetype       : native____
volume_class    : real___
info_groups     : ['study']
history         : Tue Apr 16 19:15:53 2002>>> rawtominc ...

Key header attributes and methods
=================================

* ``header.dim_names``: Tuple of dimension names in file axis order, e.g.
  ``('zspace', 'yspace', 'xspace')`` or
  ``('time', 'zspace', 'yspace', 'xspace')``.
* ``header.dimensions``: Dictionary keyed by dimension name containing
  normalized per-dimension attributes (such as ``length``, ``step``,
  ``start``, ``direction_cosines``, ``spacing``, ``units``, ``spacetype``,
  ``alignment``, ``class``, ``comments``, ``width``, plus ``offsets`` and
  ``widths`` arrays for irregular non-spatial dimensions such as dynamic PET
  ``time``).
* ``header.global_attrs``: Dictionary of file-level attributes (including
  ``history``, ``ident``, ``minc_version``, ``title``, and ``class`` when
  present).
* ``header.info``: Dictionary of standard and custom metadata groups
  (``patient``, ``study``, ``acquisition``, and any nested custom
  ``/minc-2.0/info/...`` subgroups or MINC1 group variables).
* ``header.labels``: Dictionary mapping integer label values to label names
  (``dict[int, str]``) extracted from HDF5 ``H5T_ENUM`` datatypes on MINC2
  label volumes (``volume_class == 'label__'``), or ``None`` otherwise.
* ``header.history``, ``header.ident``, ``header.minc_version``,
  ``header.volume_class``: Convenience string properties for common global
  attributes.
* ``header.get_dim_units()``: Tuple of unit strings (or ``None`` when
  unspecified) in ``dim_names`` order.
* ``header.get_spacetype()``: Coordinate space string (for example
  ``'native____'`` or ``'talairach_'``).

>>> hdr.dim_names
('zspace', 'yspace', 'xspace')
>>> hdr.get_dim_units()
('mm', 'mm', 'mm')
>>> hdr.get_spacetype()
'native____'
>>> hdr.volume_class
'real___'
>>> sorted(hdr.dimensions['xspace'].keys())[:6]
['alignment', 'comments', 'direction_cosines', 'length', 'spacetype', 'spacing']
>>> list(hdr.info.keys())
['study']
>>> hdr.history  # doctest: +SKIP
'Tue Apr 16 19:15:53 2002>>> rawtominc ...'

Reading a header directly from a file object
============================================

You can also parse only the header from an open binary file object using
:meth:`~nibabel.minc1.Minc1Header.from_fileobj` or
:meth:`~nibabel.minc2.Minc2Header.from_fileobj` (caller-owned streams are
never closed):

>>> from nibabel.minc1 import Minc1Header
>>> with open(minc1_fname, 'rb') as fobj:
...     hdr_only = Minc1Header.from_fileobj(fobj)
>>> hdr_only == hdr
True

********************
Writing MINC2 images
********************

When ``h5py >= 3.11`` is installed (``nib.Minc2Image.rw is True``), NiBabel
writes ``libminc``-compatible MINC2 (HDF5) files via :func:`nibabel.save`,
:meth:`~nibabel.minc2.Minc2Image.to_filename`,
:meth:`~nibabel.minc2.Minc2Image.to_file_map`,
:meth:`~nibabel.minc2.Minc2Image.to_bytes`, and
:meth:`~nibabel.minc2.Minc2Image.to_stream`.

Saving arrays and converting formats
====================================

Any 3D or higher-dimensional spatial image with an invertible 4x4 affine can
be saved directly to ``.mnc`` or ``.mnc2`` (uncompressed or compressed with
``.gz``, ``.bz2``, or ``.zst``):

.. doctest::
   :skipif: not __import__('nibabel').Minc2Image.rw

   >>> import tempfile
   >>> data = np.arange(24, dtype=np.float32).reshape((2, 3, 4))
   >>> affine = np.diag([2.0, 2.0, 3.0, 1.0])
   >>> affine[:3, 3] = [-10.0, -20.0, -30.0]
   >>> m2_img = nib.Minc2Image(data, affine)
   >>> with tempfile.TemporaryDirectory() as tmpdir:
   ...     out_path = os.path.join(tmpdir, 'example.mnc')
   ...     nib.save(m2_img, out_path)
   ...     loaded = nib.load(out_path)
   ...     loaded.shape, loaded.get_data_dtype().name, loaded.header.dim_names
   ((2, 3, 4), 'float32', ('xspace', 'yspace', 'zspace'))
   >>> np.allclose(loaded.affine, affine)
   True

:func:`nibabel.save` automatically converts :class:`~nibabel.nifti1.Nifti1Image`
and :class:`~nibabel.minc1.Minc1Image` instances to
:class:`~nibabel.minc2.Minc2Image` when saving to ``.mnc`` or ``.mnc2`` (and
preserves MINC1 metadata and slice scaling losslessly):

.. doctest::
   :skipif: not __import__('nibabel').Minc2Image.rw

   >>> with tempfile.TemporaryDirectory() as tmpdir:
   ...     gz_path = os.path.join(tmpdir, 'from_minc1.mnc.gz')
   ...     nib.save(img, gz_path)
   ...     rt = nib.load(gz_path)
   ...     isinstance(rt, nib.Minc2Image), rt.header.dim_names
   (True, ('zspace', 'yspace', 'xspace'))
   >>> np.array_equal(rt.get_fdata(), img.get_fdata())
   True

Supported data types and volume classes
=======================================

:class:`~nibabel.minc2.Minc2Image` supports writing ``uint8``, ``int8``,
``uint16``, ``int16``, ``uint32``, ``int32``, ``float32``, ``float64``,
``complex64``, and ``complex128`` (64-bit integers are rejected by
``libminc2`` and raise :class:`~nibabel.spatialimages.HeaderDataError`):

* **Floating-point** (``float32``, ``float64``): Stored unscaled, preserving
  exact floating-point values and ``NaN`` entries.
* **Scaled integer** (``volume_class='real___'``): Integer arrays fitting
  within the target dtype bounds are stored losslessly with identity scaling;
  floating-point arrays saved to integer storage dtypes are linearly quantized
  using scalar or per-slice ``image-min``/``image-max`` datasets.
* **Unscaled integer and label** (``volume_class='integer'`` or
  ``'label__'``): Stored directly without ``image-min``/``image-max`` scaling.
  When ``header.labels`` is set on a ``'label__'`` image, an HDF5 enumeration
  (``H5T_ENUM``) datatype is written.
* **Complex** (``complex64``, ``complex128``): Stored as an HDF5 compound
  ``('real', 'imag')`` dataset with ``volume_class='complex'``.

You can temporarily override the output storage dtype on save without mutating
the image header:

.. doctest::
   :skipif: not __import__('nibabel').Minc2Image.rw

   >>> m2_bytes = m2_img.to_bytes(dtype=np.int16)
   >>> rt_i16 = nib.Minc2Image.from_bytes(m2_bytes)
   >>> rt_i16.get_data_dtype().name, m2_img.get_data_dtype().name
   ('int16', 'float32')

``libminc`` compatibility
=========================

Written MINC2 files follow the ``libminc`` / ``minc-toolkit`` HDF5
conventions:

* HDF5 format compatibility bounded to v1.8 (``libver=('earliest', 'v108')``).
* All string attributes encoded as fixed-length byte strings rather than
  variable-length HDF5 strings (``H5T_VARIABLE``).
* Mandatory ``/minc-2.0/info`` group always created (even when empty), with
  all nested metadata groups preserved.
* Chunked ``gzip`` (level 4) compression with ``fletcher32`` checksums on
  non-empty image datasets.

.. include:: links_names.txt
