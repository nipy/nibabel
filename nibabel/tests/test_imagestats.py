# emacs: -*- mode: python-mode; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
#
#   See COPYING file distributed along with the NiBabel package for the
#   copyright and license terms.
#
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
"""Tests for image statistics"""

import numpy as np
import pytest

from .. import AnalyzeImage, Nifti1Image, Nifti2Image, imagestats


def test_mask_volume():
    # Test mask volume computation

    mask_data = np.zeros((20, 20, 20), dtype='u1')
    mask_data[5:15, 5:15, 5:15] = 1
    img = Nifti1Image(mask_data, np.eye(4))

    vol_mm3 = imagestats.mask_volume(img)
    vol_vox = imagestats.count_nonzero_voxels(img)

    assert vol_mm3 == 1000.0
    assert vol_vox == 1000


@pytest.mark.parametrize('image_class', [Nifti1Image, Nifti2Image])
@pytest.mark.parametrize(
    ('unit', 'zooms'),
    [('mm', (0.5, 0.5, 2)), ('meter', (0.0005, 0.0005, 0.002)), ('micron', (500, 500, 2000))],
)
def test_mask_volume_spatial_units(image_class, unit, zooms):
    # 24 voxels of 0.5 x 0.5 x 2 mm, regardless of the header units.
    img = image_class(np.ones((2, 3, 4), dtype='u1'), np.diag([*zooms, 1]))
    img.header.set_xyzt_units(unit, 'sec')
    assert imagestats.mask_volume(img) == pytest.approx(12)


def test_mask_volume_without_units():
    img = AnalyzeImage(np.ones((2, 3, 4), dtype='u1'), np.diag([0.5, 0.5, 2, 1]))
    assert imagestats.mask_volume(img) == 12
