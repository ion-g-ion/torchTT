.. _functional-label:

torchtt.functional: continuous functions
========================================

.. py:module:: torchtt.functional

The subpackage includes the abstract :class:`torchtt.functional.BaseBasis`
class and its :class:`torchtt.functional.BSplineBasis` and
:class:`torchtt.functional.GaussianBasis` implementations,
:class:`torchtt.functional.TTFunction`, a function of several variables whose
basis expansion has its coefficients in the TT format, the changes of
coordinates (:mod:`torchtt.functional.transforms`) and
:class:`torchtt.functional.ShearSearch`, which finds a frame of shears during
the cross interpolation.

Evaluation, interpolation, and integration
------------------------------------------

Both concrete bases follow these conventions:

* ``basis.n`` is the number of basis functions.
* ``basis(x)`` returns shape ``(basis.n, *x.shape)``. The first axis indexes
  basis functions; ``basis(x, derivative=True)`` evaluates their first
  derivatives with respect to ``x``. Evaluation also supports PyTorch autograd
  with respect to the input points.
* ``points, matrix = basis.interpolating_points()`` returns shapes ``(n,)``
  and ``(n, n)``. The matrix has sample points in rows and basis functions in
  columns: ``matrix = basis(points).T``. Thus interpolation coefficients solve
  ``matrix @ coefficients = function_values``. Gaussian interpolation can be
  ill-conditioned for closely spaced centers or wide basis functions.
* ``basis.integration_weights()`` returns one integral per basis function,
  shape ``(n,)``. Spline weights include any decaying tails, and Gaussian
  weights integrate over the entire real line.

The bases are PyTorch modules. Construct and move the basis, coefficients, and
input tensors to a common device and dtype, for example with
``basis.to(device=device, dtype=torch.float64)``.

Functions with TT coefficients
------------------------------

:class:`torchtt.functional.TTFunction` is a function of `d` variables
:math:`f(x) = g(T(x))`. The coefficients of the basis expansion :math:`g` are a
:class:`torchtt.TT`. :math:`T` is an optional chain of shears
(:class:`~torchtt.functional.TriangularShear`,
:class:`~torchtt.functional.TriangularPolyShear`,
:class:`~torchtt.functional.Rank1Shear`, :class:`~torchtt.functional.PlaneShear`
or a :class:`~torchtt.functional.ComposedTransform` of them) from the original
coordinates :math:`x` to the frame :math:`z` in which the coefficients are
stored. The shears hold their numbers, for example
``TriangularShear(3, params=[0.8, 0.0, -0.5])``, and have unit Jacobian, so
:math:`f` and :math:`g` have the same integral. A frame in which the function
separates lowers the TT ranks: a Gaussian with a correlated covariance has rank
1 in the frame of the triangular factor of its precision.

* ``TTFunction(basis, values, transform)`` takes the values of :math:`g` on the
  grid of interpolation points of the bases, and
  ``TTFunction.from_coeffs(basis, coeffs, transform)`` takes the coefficients.
* ``TTFunction.interpolate(function, basis, transform, ...)`` computes
  the values with the cross interpolation of :meth:`torchtt.TT.interpolate`,
  with the same settings, hooks and samplers. The function is called at the
  original points :math:`x = T^{-1}(z)` of the grid points :math:`z` of the
  frame. Hooks find the grid, the chain and the bases in ``state.frame``
  (:class:`torchtt.functional.Frame`).
* ``TTFunction.project(function, basis, transform, quadrature, ...)``
  computes the :math:`L^2` projection instead: the cross runs on the tensor
  grid of quadrature points of the bases (``deg + 1`` Gauss points per knot
  interval by default) and the coefficients are the weighted least-squares fit
  on that grid, one map per mode that keeps the ranks. For clamped B-splines the
  integral is kept exactly, and kinks are handled better than by interpolation,
  at the price of about ``deg + 1`` times more evaluations.
  ``return_error=True`` also returns the relative residual of the fit, an
  estimate of the :math:`L^2` error without further evaluations. A
  :class:`~torchtt.functional.TTFunction` with the same shears is projected
  onto other bases without any cross interpolation (refining, coarsening).
* ``f(x)``, ``f.grad(x)`` and ``f.frame_values(z)`` evaluate the function, its
  gradient and :math:`g`. ``f.to_frame(x)`` and ``f.from_frame(z)`` apply the
  chain and its inverse.
* ``f.integrate()`` integrates over all variables and
  ``f.integrate(dims=[...])`` over some of them, which returns a function of
  the others (the chain may not mix the two groups).
  ``f.integrate(weight=h)`` computes :math:`\int h(x) f(x) \, dx`, for example
  moments: `h` is interpolated on the tensor grid of quadrature points.
* ``f + g``, ``f - g``, ``a * f`` and ``f.round(eps)`` act on the coefficients
  of functions with the same bases and chain. ``f.compose(S)`` is
  :math:`y \mapsto f(S(y))` and only extends the chain.
  ``f.reexpress(basis, transform)`` computes the same function in
  other bases or another frame by cross interpolation of ``f``, or by
  projection with ``projection=True``.

Changes of coordinates
----------------------

The transformations :math:`z = T(x)` are in :mod:`torchtt.functional.transforms`
(also available from :mod:`torchtt.nn`). A transformation either stores its
parameters (``params`` of the constructor, used by ``TTFunction``) or receives
them with every call, ``transform(x, params)``, which is how
``TTDensityLayer`` uses them with parameters from a network. A passed vector
takes precedence over the stored one. ``transform(x)`` returns the points and
the Jacobian determinant, and the shears also have ``transform.inverse(z)``.

:class:`~torchtt.functional.PlaneShear` acts on two neighbouring coordinates
:math:`(u, v) = (x_k, x_{k+1})`, as a lower shear :math:`v \mapsto v + m(u)` or an
upper shear :math:`u \mapsto u + m(v)` with :math:`m` a combination of the
Hermite polynomials :math:`t, t^2 - 1, t^3 - 3t, \dots`.
:func:`~torchtt.functional.plane_rotation` returns a rotation of such a plane
as three linear plane shears.

Finding a frame during the cross interpolation
----------------------------------------------

:class:`torchtt.functional.ShearSearch` is a hook for the DMRG cross of
``TTFunction.interpolate`` (or ``project``) that changes the frame while the
function is sampled. At a two-site step on the modes :math:`(k, k+1)` it
expands the block in the bases of the two modes, evaluates the expansion at the
points moved by a candidate map of the plane :math:`(z_k, z_{k+1})` and picks
the map whose block has the most concentrated singular values. No evaluations
of the function are needed for this. If the predicted rank drops, the hook
appends the map to the chain (``state.push_shear``), evaluates the block again
in the new frame and keeps the map only if the rank really dropped. The
families are rotations (``'rot'``), linear lower shears (``'lin'``) and
nonlinear lower and upper shears (``'lshear'``, ``'ushear'``).

A search at rank 2 is enough to find the frame. The accurate approximation is
then computed in the found frame:

.. code-block:: python

    search = ShearSearch(families=('rot', 'lin'))
    f0 = TTFunction.interpolate(fun, basis, method='dmrg', eps=1e-3, rank_cap=2,
                                nswp=7, hooks=[search], start='peak')
    f = TTFunction.interpolate(fun, basis, transform=f0.transform,
                               method='amen', eps=1e-8)
    print(search.log)            # the maps: bond, family, parameters, ranks

For an AR(1) Gaussian in 4 variables the search finds a linear shear with the
correlation coefficient on every bond, and the ranks drop from 14 to 2. For a
curved "banana" density only nonlinear shears help, and the search recovers
their curvature. ``start='peak'`` starts the run at the largest of 400 random
grid points, which makes the decisions of the first half sweeps reliable for
functions that are small on most of the grid.

When a hook changes the frame, the other hooks and the sampler get
``on_change(state, 'frame')`` (so that stored values can be dropped), the sweep
does not count as converged, and the run warns if it ends right after a half
sweep with a change.

Density estimation with TTDensityLayer
--------------------------------------

:class:`torchtt.nn.TTDensityLayer` uses these bases to evaluate a normalized
probability density from TT parameters. A neural network can supply the flat
parameter vector, allowing the density to depend on conditioning data.
The layer uses squared TT coefficients with the basis values and normalizes
using their integration weights. Optional coordinate transformations include
the Jacobian factor in the density evaluation.

Examples
--------

The existing tutorials in ``examples/`` demonstrate these APIs:

* :doc:`Basis functions <../examples/basis>`: B-spline and Gaussian evaluation,
  interpolation, integration, derivatives, and spline boundary conditions.
* :doc:`Deep TT density estimation <../examples/deep_tt_density>`:
  ``TTDensityLayer`` with Gaussian bases and coordinate transformations.
* :doc:`Fokker-Planck PINN <../examples/fokker_planck_pinn>`: a neural network
  supplies the density layer's parameters as a function of time.

API reference
-------------

BaseBasis
~~~~~~~~~

.. autoclass:: torchtt.functional.BaseBasis
   :members:
   :special-members: __call__
   :show-inheritance:

BSplineBasis
~~~~~~~~~~~~

.. autoclass:: torchtt.functional.BSplineBasis
   :members:
   :special-members: __call__
   :class-doc-from: both
   :show-inheritance:

GaussianBasis
~~~~~~~~~~~~~

.. autoclass:: torchtt.functional.GaussianBasis
   :members:
   :special-members: __call__
   :class-doc-from: both
   :show-inheritance:

TTFunction
~~~~~~~~~~

.. autoclass:: torchtt.functional.TTFunction
   :members:
   :special-members: __call__

Frame
~~~~~

.. autoclass:: torchtt.functional.Frame
   :members: points, push, pop

ShearSearch
~~~~~~~~~~~

.. autoclass:: torchtt.functional.ShearSearch
   :show-inheritance:

Transformations
~~~~~~~~~~~~~~~

.. automodule:: torchtt.functional.transforms
   :members: Transform, PlaneShear, plane_rotation, TriangularShear, TriangularPolyShear, Rank1Shear, ComposedTransform, AffineTransform, SinhArcsinhWarp
   :show-inheritance:
