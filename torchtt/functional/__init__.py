"""
Continuous functions with tensor-train coefficients.

Use one basis per coordinate and store the expansion coefficients in a
``torchtt.TT``. Basis evaluations and integration weights can then be contracted
with the TT cores to evaluate and integrate the function without constructing a
dense coefficient tensor. :class:`TTFunction` is such a function, optionally
composed with a chain of shears (:mod:`torchtt.functional.transforms`), and is
computed with cross interpolation by :meth:`TTFunction.interpolate`;
:class:`ShearSearch` finds the shears during the cross interpolation. The bases also support
``torchtt.nn.TTDensityLayer`` for density estimation.
"""
from .basis import BaseBasis, BSplineBasis, GaussianBasis
from .transforms import (Transform, AffineTransform, Rank1Shear, TriangularShear, TriangularPolyShear, PlaneShear,
                         SinhArcsinhWarp, ComposedTransform, plane_rotation)
from .function import TTFunction, Frame
from .search import ShearSearch

__all__ = ['BaseBasis', 'BSplineBasis', 'GaussianBasis', 'TTFunction', 'Frame', 'ShearSearch',
           'Transform', 'AffineTransform', 'Rank1Shear', 'TriangularShear', 'TriangularPolyShear', 'PlaneShear',
           'SinhArcsinhWarp', 'ComposedTransform', 'plane_rotation']
