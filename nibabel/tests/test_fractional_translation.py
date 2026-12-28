import numpy as np

from nibabel.affines import from_matvec


def test_fractional_translation():
    matrix = np.eye(2, dtype=int)
    affine = from_matvec(matrix, [0.5, -1.25])
    np.testing.assert_array_equal(affine[:, -1], [0.5, -1.25, 1])
    assert from_matvec(matrix).dtype == matrix.dtype
