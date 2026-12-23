# emacs: -*- mode: python-mode; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
#
#   See COPYING file distributed along with the NiBabel package for the
#   copyright and license terms.
#
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
"""
Quick summary of the differences among a set of neuroimaging files

Notes:
    - difference in data types for header fields will be detected, but
      endianness difference will not be detected. It is done so to compare files
      with native endianness used in data files.
"""

import hashlib
import os
import re
import sys
from collections import OrderedDict
from collections.abc import Mapping
from optparse import Option, OptionParser

import numpy as np

import nibabel as nib
import nibabel.cmdline.utils
from nibabel.minc1 import MincHeader


def get_opt_parser():
    # use module docstring for help output
    p = OptionParser(
        usage=f'{sys.argv[0]} [OPTIONS] [FILE ...]\n\n{__doc__}',
        version=f'%prog {nib.__version__}',
    )

    p.add_options(
        [
            Option(
                '-v',
                '--verbose',
                action='count',
                dest='verbose',
                default=0,
                help='Make more noise.  Could be specified multiple times',
            ),
            Option(
                '-H',
                '--header-fields',
                dest='header_fields',
                default='all',
                help='Header fields (comma separated) to be printed as well (if present)',
            ),
            Option(
                '--ma',
                '--data-max-abs-diff',
                dest='data_max_abs_diff',
                type=float,
                default=0.0,
                help='Maximal absolute difference in data between files to tolerate.',
            ),
            Option(
                '--mr',
                '--data-max-rel-diff',
                dest='data_max_rel_diff',
                type=float,
                default=0.0,
                help='Maximal relative difference in data between files to'
                ' tolerate. If --data-max-abs-diff is also specified,'
                ' only the data points with absolute difference greater'
                ' than that value would be considered for relative'
                ' difference check.',
            ),
            Option(
                '--dt',
                '--datatype',
                dest='dtype',
                default=np.float64,
                help="Enter a numpy datatype such as 'float32'.",
            ),
        ]
    )

    return p


def _header_as_mapping(header):
    """Return a mapping view of header fields.

    Mapping headers (such as :class:`~nibabel.wrapstruct.WrapStruct`
    subclasses and plain dicts) are returned unchanged. Non-mapping
    :class:`~nibabel.spatialimages.SpatialHeader` subclasses (such as
    ``MincHeader``, ``AFNIHeader``, and ``PARRECHeader``) are converted to an
    ordered dictionary of readable header fields.
    """
    if hasattr(header, 'keys') and hasattr(header, '__getitem__'):
        return header

    fields = {}
    if hasattr(header, 'get_data_dtype'):
        fields['data_dtype'] = header.get_data_dtype()
    if hasattr(header, 'get_data_shape'):
        fields['data_shape'] = header.get_data_shape()
    if hasattr(header, 'get_zooms'):
        fields['zooms'] = header.get_zooms()

    if isinstance(header, MincHeader):
        fields['dim_names'] = header.dim_names
        fields['dim_units'] = header.get_dim_units()
        fields['spacetype'] = header.get_spacetype()
        fields['volume_class'] = header.volume_class
        fields['minc_version'] = header.minc_version
        fields['ident'] = header.ident
        fields['history'] = header.history
        try:
            fields['affine'] = header.get_best_affine()
        except Exception:
            pass
        fields['dimensions'] = header.dimensions
        fields['global_attrs'] = header.global_attrs
        fields['info'] = header.info
        fields['labels'] = header.labels
    else:
        if hasattr(header, 'get_best_affine'):
            try:
                fields['affine'] = header.get_best_affine()
            except Exception:
                pass
        if hasattr(header, 'info') and isinstance(header.info, Mapping):
            # e.g. AFNIHeader
            fields.update(header.info)
        elif hasattr(header, 'general_info') and isinstance(header.general_info, Mapping):
            # e.g. PARRECHeader
            fields.update(header.general_info)

    return fields


def are_values_different(*values):
    """Generically compare values, return True if different

    Note that comparison is targeting reporting of comparison of the headers
    so has following specifics:
    - even a difference in data types is considered a difference, i.e. 1 != 1.0
    - nans are considered to be the "same", although generally nan != nan
    """
    value0 = values[0]

    # to not recompute over again
    if isinstance(value0, np.ndarray):
        try:
            # np.asarray for elderly numpys, e.g. 1.7.1 where for
            # degenerate arrays (shape ()) it would return a pure scalar
            value0_nans = np.asanyarray(np.isnan(value0))
            value0_nonnans = np.asanyarray(np.logical_not(value0_nans))
            # if value0_nans.size == 1:
            #     import pdb; pdb.set_trace()
            if not np.any(value0_nans):
                value0_nans = None
        except TypeError as exc:
            str_exc = str(exc)
            # Not implemented in numpy 1.7.1
            if 'not supported' in str_exc or 'not implemented' in str_exc:
                value0_nans = None
            else:
                raise

    for value in values[1:]:
        if type(value0) != type(value):  # if types are different, then we consider them different
            return True
        elif isinstance(value0, np.ndarray):
            # use .dtype.type to provide endianness agnostic comparison
            if value0.dtype.type != value.dtype.type or value0.shape != value.shape:
                return True
            # there might be nans and they need special treatment
            if value0_nans is not None:
                value_nans = np.isnan(value)
                if np.any(value0_nans != value_nans):
                    return True
                if np.any(value0[value0_nonnans] != value[value0_nonnans]):
                    return True
            elif np.any(value0 != value):
                return True
        elif isinstance(value0, dict):
            if value0.keys() != value.keys():
                return True
            for k in value0:
                if are_values_different(value0[k], value[k]):
                    return True
        elif isinstance(value0, (list, tuple)):
            if len(value0) != len(value):
                return True
            for item0, item in zip(value0, value):
                if are_values_different(item0, item):
                    return True
        elif isinstance(value0, (float, np.floating)) and np.isnan(value0):
            if not np.isnan(value):
                return True
        elif value0 != value:
            return True

    return False


def _get_header_field(header_map, field):
    if hasattr(header_map, 'get'):
        return header_map.get(field)
    try:
        return header_map[field]
    except KeyError:
        return None


def get_headers_diff(file_headers, names=None):
    """Get difference between headers

    Parameters
    ----------
    file_headers: list of actual headers (dicts or header objects) from files
    names: list of header fields to test

    Returns
    -------
    dict
      str: list for each header field which differs, return list of
      values per each file
    """
    difference = OrderedDict()
    header_maps = [_header_as_mapping(header) for header in file_headers]
    fields = names

    if names is None:
        if all(
            hasattr(header, 'keys') and hasattr(header, '__getitem__') for header in file_headers
        ):
            fields = file_headers[0].keys()
        else:
            fields = list(dict.fromkeys(field for hm in header_maps for field in hm))

    # for each header field
    for field in fields:
        values = [_get_header_field(hm, field) for hm in header_maps]  # get corresponding value

        # if these values are different, store them in a dictionary
        if are_values_different(*values):
            difference[field] = values

    return difference


def get_data_hash_diff(files, dtype=np.float64):
    """Get difference between md5 values of data

    Parameters
    ----------
    files: list of actual files

    Returns
    -------
    list
      np.array: md5 values of respective files
    """

    md5sums = [
        hashlib.md5(np.ascontiguousarray(nib.load(f).get_fdata(dtype=dtype))).hexdigest()
        for f in files
    ]

    if len(set(md5sums)) == 1:
        return []

    return md5sums


def get_data_diff(files, max_abs=0, max_rel=0, dtype=np.float64):
    """Get difference between data

    Parameters
    ----------
    files: list of (str or ndarray)
      If list of strings is provided -- they must be existing file names
    max_abs: float, optional
      Maximal absolute difference to tolerate.
    max_rel: float, optional
      Maximal relative (`abs(diff)/mean(diff)`) difference to tolerate.
      If `max_abs` is specified, then those data points with lesser than that
      absolute difference, are not considered for relative difference testing
    dtype: np, optional
      Datatype to be used when extracting data from files

    Returns
    -------
    diffs: OrderedDict
        An ordered dict with a record per each file which has differences
        with other files subsequent detected. Each record is a list of
        difference records, one per each file pair.
        Each difference record is an Ordered Dict with possible keys
        'abs' or 'rel' showing maximal absolute or relative differences
        in the file or the record ('CMP': 'incompat') if file shapes
        are incompatible.
    """

    # we are doomed to keep them in RAM now
    data = [f if isinstance(f, np.ndarray) else nib.load(f).get_fdata(dtype=dtype) for f in files]
    diffs = OrderedDict()
    for i, d1 in enumerate(data[:-1]):
        # populate empty entries for non-compared
        diffs1 = [None] * (i + 1)

        for j, d2 in enumerate(data[i + 1 :], i + 1):
            if d1.shape == d2.shape:
                abs_diff = np.abs(d1 - d2)
                mean_abs = (np.abs(d1) + np.abs(d2)) * 0.5
                candidates = np.logical_or(mean_abs != 0, abs_diff != 0)

                if max_abs:
                    candidates[abs_diff <= max_abs] = False

                max_abs_diff = np.max(abs_diff)
                if np.any(candidates):
                    rel_diff = abs_diff[candidates] / mean_abs[candidates]
                    if max_rel:
                        sub_thr = rel_diff <= max_rel
                        # Since we operated on sub-selected values already, we need
                        # to plug them back in
                        candidates[tuple(indexes[sub_thr] for indexes in np.where(candidates))] = (
                            False
                        )
                    max_rel_diff = np.max(rel_diff)
                else:
                    max_rel_diff = 0

                if np.any(candidates):
                    diff_rec = OrderedDict()  # so that abs goes before relative

                    diff_rec['abs'] = max_abs_diff.astype(dtype)
                    diff_rec['rel'] = max_rel_diff.astype(dtype)
                    diffs1.append(diff_rec)
                else:
                    diffs1.append(None)

            else:
                diffs1.append({'CMP': 'incompat'})

        if any(diffs1):
            diffs[f'DATA(diff {i + 1}:)'] = diffs1

    return diffs


def display_diff(files, diff):
    """Format header differences into a nice string

    Parameters
    ----------
    files: list of files that were compared so we can print their names
    diff: dict of different valued header fields

    Returns
    -------
    str
      string-formatted table of differences
    """
    output = ''
    field_width = '{:<15}'
    filename_width = '{:<53}'
    value_width = '{:<55}'

    output += 'These files are different.\n'
    output += field_width.format('Field/File')

    for i, f in enumerate(files, 1):
        output += f'{i}:{filename_width.format(os.path.basename(f))}'

    output += '\n'

    for key, value in diff.items():
        output += field_width.format(key)

        for item in value:
            if isinstance(item, dict):
                item_str = ', '.join('{}: {}'.format(*i) for i in item.items())
            elif item is None:
                item_str = '-'
            else:
                item_str = str(item)
            # Value might start/end with some invisible spacing characters so we
            # would "condition" it on both ends a bit
            item_str = re.sub(r'^[ \t]+', '<', item_str)
            item_str = re.sub(r'[ \t]+$', '>', item_str)
            # and also replace some other invisible symbols with a question
            # mark
            item_str = re.sub(r'[\x00]', '?', item_str)
            output += value_width.format(item_str)

        output += '\n'

    return output


def diff(
    files, header_fields='all', data_max_abs_diff=None, data_max_rel_diff=None, dtype=np.float64
):
    assert len(files) >= 2, 'Please enter at least two files'

    file_headers = [nib.load(f).header for f in files]

    # signals "all fields"
    if header_fields == 'all':
        names = None
    else:
        names = header_fields.split(',')

    diff = get_headers_diff(file_headers, names)

    data_md5_diffs = get_data_hash_diff(files, dtype)
    if data_md5_diffs:
        # provide details, possibly triggering the ignore of the difference
        # in data
        data_diffs = get_data_diff(
            files, max_abs=data_max_abs_diff, max_rel=data_max_rel_diff, dtype=dtype
        )
        if data_diffs:
            diff['DATA(md5)'] = data_md5_diffs
            diff.update(data_diffs)

    return diff


def main(args=None, out=None):
    """Getting the show on the road"""

    out = out or sys.stdout
    parser = get_opt_parser()
    (opts, files) = parser.parse_args(args)

    nibabel.cmdline.utils.verbose_level = opts.verbose

    if nibabel.cmdline.utils.verbose_level < 3:
        # suppress nibabel format-compliance warnings
        nib.imageglobals.logger.level = 50

    files_diff = diff(
        files,
        header_fields=opts.header_fields,
        data_max_abs_diff=opts.data_max_abs_diff,
        data_max_rel_diff=opts.data_max_rel_diff,
        dtype=opts.dtype,
    )

    if files_diff:
        out.write(display_diff(files, files_diff))
        raise SystemExit(1)
    else:
        out.write('These files are identical.\n')
        raise SystemExit(0)
