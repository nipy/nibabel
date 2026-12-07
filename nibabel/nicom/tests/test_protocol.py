"""Tests for reading Siemens MR protocols with csa_header"""

import gzip
import importlib
import sys
import types
from os.path import join as pjoin

import pytest

from ...tests.nibabel_data import get_nibabel_data, needs_nibabel_data
from ...tripwire import TripWireError
from .. import protocol
from ..ascconv import AscconvParseError
from ..csareader import CSAError, CSAReadError
from . import dicom_test, pydicom
from .test_dicomwrappers import DATA, DATA_FILE, DATA_FILE_SIEMENS_TRACE

# nibabel-data has no classic XA image. An XA raw data object is not exported as Enhanced
# DICOM either, so it keeps the protocol at the top level, as classic XA images do.
DATA_FILE_XA_RAW = pjoin(
    get_nibabel_data(),
    'dcm_qa_xa30',
    'In/15_DWI_dir80_PA/15001_1.3.12.2.1107.5.2.43.67093.2022071112123487825308836_Raw.dcm',
)

# Siemens XA "SDS" block: (0021,1019) holds the protocol text, (0021,10FE) the sequence
# that holds it in an XA Enhanced DICOM's shared functional groups.
SDS_GROUP = 0x0021
SDS_CREATOR = 'SIEMENS MR SDS 01'
SDS_PROTOCOL_OFFSET = 0x19
SDS_PROTOCOL_SEQUENCE_OFFSET = 0xFE
CSA_SERIES_HEADER_TAG = (0x0029, 0x1020)

PROTOCOL_TEXT = """\
### ASCCONV BEGIN ###
lSequenceID = 3
sSliceArray.lSize = 2
### ASCCONV END ###"""
PROTOCOL = {'lSequenceID': 3, 'sSliceArray': {'lSize': 2}}
MALFORMED_PROTOCOL_TEXT = """\
### ASCCONV BEGIN ###
lSize = = 2
### ASCCONV END ###"""

needs_csa_header = pytest.mark.skipif(
    not protocol.have_csa_header,
    reason=f'Needs csa_header >= {protocol.CSA_HEADER_MIN_VERSION}',
)


def make_classic_xa_dataset(protocol_text):
    """Return a dataset with `protocol_text` at the top level, as in classic XA DICOM"""
    dcm_data = pydicom.Dataset()
    sds_block = dcm_data.private_block(SDS_GROUP, SDS_CREATOR, create=True)
    sds_block.add_new(SDS_PROTOCOL_OFFSET, 'UT', protocol_text)
    return dcm_data


def make_xa_enhanced_dataset(protocol_text):
    """Return a dataset with `protocol_text` in its shared functional groups"""
    shared_groups = pydicom.Dataset()
    sds_block = shared_groups.private_block(SDS_GROUP, SDS_CREATOR, create=True)
    protocol_item = make_classic_xa_dataset(protocol_text)
    sds_block.add_new(SDS_PROTOCOL_SEQUENCE_OFFSET, 'SQ', pydicom.Sequence([protocol_item]))
    dcm_data = pydicom.Dataset()
    dcm_data.SharedFunctionalGroupsSequence = pydicom.Sequence([shared_groups])
    return dcm_data


def make_old_csa_header():
    """Return a stand-in csa_header module older than the version needed"""
    old_csa_header = types.ModuleType('csa_header')
    old_csa_header.__version__ = '2.5.0'
    return old_csa_header


@pytest.fixture
def reload_protocol(monkeypatch):
    """Reload the protocol module after changing what ``import csa_header`` finds

    Restores the module, with the real csa_header, after the test.
    """
    yield lambda csa_header_module: _reload_with(monkeypatch, csa_header_module)
    monkeypatch.undo()
    importlib.reload(protocol)


def _reload_with(monkeypatch, csa_header_module):
    # A None entry in sys.modules makes the import raise ImportError.
    monkeypatch.setitem(sys.modules, 'csa_header', csa_header_module)
    return importlib.reload(protocol)


@dicom_test
@needs_csa_header
def test_series_header_protocol():
    dcm_protocol = protocol.read_protocol(DATA)
    assert dcm_protocol['tSequenceFileName'] == '%SiemensSeq%\\ep2d_diff'
    assert dcm_protocol['sSliceArray']['lSize'] == 48


@dicom_test
@needs_csa_header
def test_classic_xa_protocol():
    assert protocol.read_protocol(make_classic_xa_dataset(PROTOCOL_TEXT)) == PROTOCOL


@dicom_test
@needs_csa_header
def test_xa_enhanced_protocol():
    assert protocol.read_protocol(make_xa_enhanced_dataset(PROTOCOL_TEXT)) == PROTOCOL


@dicom_test
@needs_csa_header
def test_no_protocol():
    assert protocol.read_protocol(pydicom.Dataset()) is None


@dicom_test
@needs_csa_header
def test_malformed_protocol():
    dcm_data = make_classic_xa_dataset(MALFORMED_PROTOCOL_TEXT)
    with pytest.raises(AscconvParseError) as excinfo:
        protocol.read_protocol(dcm_data)
    assert isinstance(excinfo.value.__cause__, protocol.csa_header.AscconvParseError)


@dicom_test
@needs_csa_header
def test_truncated_series_header():
    # Read again rather than deepcopy(DATA): pydicom's copy can keep private blocks
    # that still point at DATA's elements.
    with gzip.open(DATA_FILE) as fobj:
        dcm_data = pydicom.dcmread(fobj)
    series_header = dcm_data[CSA_SERIES_HEADER_TAG]
    series_header.value = series_header.value[:100]
    with pytest.raises(CSAReadError) as excinfo:
        protocol.read_protocol(dcm_data)
    assert isinstance(excinfo.value.__cause__, protocol.csa_header.CsaReadError)


@needs_csa_header
@pytest.mark.parametrize(
    ('csa_header_error_name', 'nibabel_error'),
    [
        ('AscconvParseError', AscconvParseError),
        ('CsaReadError', CSAReadError),
        ('CsaError', CSAError),
    ],
)
def test_csa_header_errors_become_nibabel_errors(
    monkeypatch, csa_header_error_name, nibabel_error
):
    csa_header_error_class = getattr(protocol.csa_header, csa_header_error_name)
    csa_header_error = csa_header_error_class('message from csa_header')

    def raise_csa_header_error(dcm_data):
        raise csa_header_error

    monkeypatch.setattr(protocol.csa_header, 'read_protocol', raise_csa_header_error)
    with pytest.raises(nibabel_error) as excinfo:
        protocol.read_protocol(None)
    # Exact type: CSAReadError is also a CSAError.
    assert type(excinfo.value) is nibabel_error
    assert excinfo.value.__cause__ is csa_header_error
    assert str(excinfo.value) == 'message from csa_header'


@pytest.mark.parametrize(
    ('csa_header_module', 'message'),
    [
        (None, 'import csa_header'),
        (make_old_csa_header(), f'csa_header version >= {protocol.CSA_HEADER_MIN_VERSION}'),
    ],
    ids=['missing', 'too-old'],
)
def test_needs_csa_header(reload_protocol, csa_header_module, message):
    reloaded_protocol = reload_protocol(csa_header_module)
    assert not reloaded_protocol.have_csa_header
    with pytest.raises(TripWireError, match=message):
        reloaded_protocol.read_protocol(None)


@dicom_test
@needs_csa_header
@needs_nibabel_data('dcm_qa_xa30')
def test_xa_enhanced_file():
    dcm_data = pydicom.dcmread(DATA_FILE_SIEMENS_TRACE, stop_before_pixels=True)
    dcm_protocol = protocol.read_protocol(dcm_data)
    assert dcm_protocol['tProtocolName'] == 'DWI_dir80_AP'
    assert dcm_protocol['sSliceArray']['lSize'] == 39


@dicom_test
@needs_csa_header
@needs_nibabel_data('dcm_qa_xa30')
def test_xa_raw_data_file():
    dcm_data = pydicom.dcmread(DATA_FILE_XA_RAW, stop_before_pixels=True)
    dcm_protocol = protocol.read_protocol(dcm_data)
    assert dcm_protocol['tProtocolName'] == 'DWI_dir80_PA'
    assert dcm_protocol['sSliceArray']['lSize'] == 39
