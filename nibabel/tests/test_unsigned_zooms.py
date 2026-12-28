import numpy as np

from nibabel.volumeutils import shape_zoom_affine


def test_unsigned_zooms():
    zooms = np.array([2, 3, 4], dtype=np.uint16)
    affine = shape_zoom_affine((5, 7, 9), zooms)
    np.testing.assert_array_equal(affine.diagonal(), [-2, 3, 4, 1])
    np.testing.assert_array_equal(affine @ [2, 3, 4, 1], [0, 0, 0, 1])
    np.testing.assert_array_equal(zooms, [2, 3, 4])
