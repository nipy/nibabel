from io import BytesIO

import numpy as np

from nibabel.arrayproxy import ArrayProxy


def test_proxy_reshape_dimensions():
    proxy = ArrayProxy(BytesIO(), ((0, 2), np.float32))
    with np.testing.assert_raises(ValueError):
        proxy.reshape((0, -1))
    with np.testing.assert_raises(ValueError):
        proxy.reshape((0, -2))
    assert proxy.reshape((-1, 2)).shape == (0, 2)
