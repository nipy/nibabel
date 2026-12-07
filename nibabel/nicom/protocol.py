"""Read the MR protocol of a Siemens DICOM dataset

Siemens scanners store the MR protocol as ASCCONV text, in a place that
depends on their software version and on how the file was exported. This
module finds and parses it with the optional csa_header_ package.

.. _csa_header: https://github.com/open-dicom/csa_header
"""

from __future__ import annotations

import typing as ty

from ..optpkg import optional_package
from .ascconv import AscconvParseError
from .csareader import CSAError, CSAReadError

if ty.TYPE_CHECKING:
    import pydicom

CSA_HEADER_MIN_VERSION = '2.6.0'

csa_header, have_csa_header, _ = optional_package('csa_header', min_version=CSA_HEADER_MIN_VERSION)


def read_protocol(dcm_data: pydicom.Dataset) -> dict[str, ty.Any] | None:
    """Return the MR protocol of a Siemens DICOM dataset

    These places are tried in order, and the first that holds a protocol is
    parsed:

    1. The ``MrPhoenixProtocol`` or ``MrProtocol`` tag of the CSA series header
       (syngo MR V-series).
    2. The shared functional groups of an XA Enhanced DICOM.
    3. The top level of a classic XA DICOM, usually (0021,1019).

    Parameters
    ----------
    dcm_data : pydicom.Dataset
        DICOM dataset from a Siemens MR scanner

    Returns
    -------
    protocol : dict or None
        The protocol as nested dicts and lists, or None if `dcm_data` holds no
        protocol in these places

    Raises
    ------
    nibabel.tripwire.TripWireError
        If csa_header >= 2.6.0 is not installed, or cannot be imported
    AscconvParseError
        If the protocol is not valid ASCCONV
    CSAReadError
        If the CSA series header, or the element that holds the protocol, is
        corrupted
    CSAError
        If csa_header raises any other of its errors
    """
    # Looked up outside the try block: without csa_header, this raises its
    # TripWireError, which the except clauses below would raise again.
    read_csa_header_protocol = csa_header.read_protocol
    try:
        return read_csa_header_protocol(dcm_data)
    # Most specific first: AscconvParseError subclasses CsaReadError, which
    # subclasses CsaError, the base of every error csa_header raises.
    except csa_header.AscconvParseError as err:
        raise AscconvParseError(str(err)) from err
    except csa_header.CsaReadError as err:
        raise CSAReadError(str(err)) from err
    except csa_header.CsaError as err:
        raise CSAError(str(err)) from err
