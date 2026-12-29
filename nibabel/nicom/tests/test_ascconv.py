"""Testing Siemens "ASCCONV" parser"""

import time
from collections import OrderedDict
from os.path import dirname
from os.path import join as pjoin

import pytest
from numpy.testing import assert_array_almost_equal, assert_array_equal

from .. import ascconv, csareader
from . import dicom_test
from .test_dicomwrappers import DATA

DATA_PATH = pjoin(dirname(__file__), 'data')
ASCCONV_INPUT = pjoin(DATA_PATH, 'ascconv_sample.txt')


def test_ascconv_parse():
    with open(ASCCONV_INPUT) as fobj:
        contents = fobj.read()
    ascconv_dict, attrs = ascconv.parse_ascconv(contents, str_delim='""')
    assert attrs == OrderedDict()
    assert len(ascconv_dict) == 72
    assert ascconv_dict['tProtocolName'] == 'CBU+AF8-DTI+AF8-64D+AF8-1A'
    assert ascconv_dict['ucScanRegionPosValid'] == 1
    assert_array_almost_equal(ascconv_dict['sProtConsistencyInfo']['flNominalB0'], 2.89362)
    assert ascconv_dict['sProtConsistencyInfo']['flGMax'] == 26
    assert list(ascconv_dict['sSliceArray'].keys()) == [
        'asSlice',
        'anAsc',
        'anPos',
        'lSize',
        'lConc',
        'ucMode',
        'sTSat',
    ]
    slice_arr = ascconv_dict['sSliceArray']
    as_slice = slice_arr['asSlice']
    assert_array_equal([e['dPhaseFOV'] for e in as_slice], 230)
    assert_array_equal([e['dReadoutFOV'] for e in as_slice], 230)
    assert_array_equal([e['dThickness'] for e in as_slice], 2.5)
    # Some lists defined starting at 1, so have None as first element
    assert slice_arr['anAsc'] == [None] + list(range(1, 48))
    assert slice_arr['anPos'] == [None] + list(range(1, 48))
    # A top level list
    assert len(ascconv_dict['asCoilSelectMeas']) == 1
    as_list = ascconv_dict['asCoilSelectMeas'][0]['asList']
    # This lower-level list does start indexing at 0
    assert len(as_list) == 12
    for i, el in enumerate(as_list):
        assert list(el.keys()) == ['sCoilElementID', 'lElementSelected', 'lRxChannelConnected']
        assert el['lElementSelected'] == 1
        assert el['lRxChannelConnected'] == i + 1
    # Test negative number
    assert_array_almost_equal(as_slice[0]['sPosition']['dCor'], -20.03015269)


def test_ascconv_w_attrs():
    in_str = (
        '### ASCCONV BEGIN object=MrProtDataImpl@MrProtocolData '
        'version=41340006 '
        'converter=%MEASCONST%/ConverterList/Prot_Converter.txt ###\n'
        'test = "hello"\n'
        '### ASCCONV END ###'
    )
    ascconv_dict, attrs = ascconv.parse_ascconv(in_str, '""')
    assert attrs['object'] == 'MrProtDataImpl@MrProtocolData'
    assert attrs['version'] == '41340006'
    assert attrs['converter'] == '%MEASCONST%/ConverterList/Prot_Converter.txt'
    assert ascconv_dict['test'] == 'hello'


def test_ascconv_integer_attributes():
    # Newer Siemens protocols index some lists with an integer attribute
    # (``sComment.0``) where older ones use a subscript (``sComment[0]``)
    in_str = (
        '### ASCCONV BEGIN ###\n'
        "sDiffusion.sFreeDiffusionData.sComment.0             = 0x55    # 'U'\n"
        "sDiffusion.sFreeDiffusionData.sComment.1             = 0x73    # 's'\n"
        'sDiffusion.dThickness                                = -8.109375\n'
        'sDiffusion.tName                                     = "a.1 = b"\n'
        '### ASCCONV END ###'
    )
    ascconv_dict, _ = ascconv.parse_ascconv(in_str, '"')
    diffusion = ascconv_dict['sDiffusion']
    assert diffusion['sFreeDiffusionData']['sComment'] == [0x55, 0x73]
    # Values to the right of the assignment are left alone
    assert diffusion['dThickness'] == -8.109375
    assert diffusion['tName'] == 'a.1 = b'


def test_ascconv_skips_attribute_lines():
    # Protocols from VD13 on describe some arrays with an ``__attribute__``
    # step, which would otherwise turn the array into a dict
    in_str = (
        '### ASCCONV BEGIN ###\n'
        'sWipMemBlock.alFree.__attribute__.size = 64\n'
        'sWipMemBlock.alFree[0] = 2\n'
        'sWipMemBlock.alFree[1] = 3\n'
        '### ASCCONV END ###'
    )
    ascconv_dict, _ = ascconv.parse_ascconv(in_str, '"')
    assert ascconv_dict['sWipMemBlock']['alFree'] == [2, 3]


def test_ascconv_malformed_begin_line_fails_fast():
    # A BEGIN line that is not closed must fail without catastrophic
    # backtracking; this took about 12 s with ``\s*`` in ASCCONV_RE
    in_str = '### ASCCONV BEGIN ' + 'a=bb' * 26 + ' x\n### ASCCONV END ###'
    start = time.perf_counter()
    with pytest.raises(ascconv.AscconvParseError):
        ascconv.parse_ascconv(in_str, '"')
    assert time.perf_counter() - start < 1


@dicom_test
def test_ascconv_from_csa_header():
    # The ``MrPhoenixProtocol`` element of the CSA series header holds an
    # XProtocol preamble before the ASCCONV section
    csa_header = csareader.get_csa_header(DATA, 'series')
    protocol = csa_header['tags']['MrPhoenixProtocol']['items'][0]
    assert not protocol.startswith('### ASCCONV BEGIN')
    with open(ASCCONV_INPUT) as fobj:
        expected = ascconv.parse_ascconv(fobj.read(), str_delim='""')
    assert ascconv.parse_ascconv(protocol, str_delim='""') == expected


def test_ascconv_no_section():
    # Input with no ASCCONV section used to fail with an AttributeError
    with pytest.raises(ascconv.AscconvParseError):
        ascconv.parse_ascconv('not an ascconv block', '"')
