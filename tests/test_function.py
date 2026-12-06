"""
Tests for torchtt.functional.TTFunction: construction, evaluation, integration, algebra and cross interpolation
with and without a chain of shears.
"""
import math
import pytest
import torch as tn
import torchtt
from torchtt.functional import BSplineBasis, GaussianBasis, TTFunction, Frame
from torchtt.nn import (TriangularShear, TriangularPolyShear, Rank1Shear, ComposedTransform, SinhArcsinhWarp,
                        AffineTransform)


def _basis(d, n_knots=40, a=6.0):
    return [BSplineBasis(tn.linspace(-a, a, n_knots, dtype=tn.float64), deg=3) for _ in range(d)]


PARAMS = tn.tensor([0.8, 0.0, -0.5], dtype=tn.float64)
SHEAR = TriangularShear(3, params=PARAMS)


def _gauss(x, shear=SHEAR):
    """A Gaussian elongated along sheared directions: separable (rank 1) in the frame z = shear(x)."""
    return tn.exp(-0.5 * (shear(x)[0] ** 2).sum(-1))


def _covariance(params=PARAMS):
    U = tn.eye(3, dtype=tn.float64)
    U[tuple(tn.triu_indices(3, 3, 1))] = params
    Ui = tn.linalg.inv(U)
    return Ui @ Ui.t()


def _points(n, d=3, seed=0):
    return tn.randn(n, d, dtype=tn.float64, generator=tn.Generator().manual_seed(seed))


@pytest.fixture(scope='module')
def gauss_frame():
    return TTFunction.interpolate(_gauss, _basis(3), transform=SHEAR, eps=1e-10,
                                  generator=tn.Generator().manual_seed(1))


def test_constructor_takes_values():
    basis = _basis(3, n_knots=8)
    values = torchtt.randn([b.n for b in basis], [1, 2, 3, 1])
    cores = [c.clone() for c in values.cores]

    for transform in (None, SHEAR):
        f = TTFunction(basis, values, transform)
        # g interpolates the values at the grid of interpolation points, in the frame
        idx = tn.tensor([[0, 0, 0], [3, 1, 9], [9, 8, 2], [4, 4, 4]])
        z = tn.stack([f.nodes[k][idx[:, k]] for k in range(3)], dim=1)
        ref = values.full()[idx[:, 0], idx[:, 1], idx[:, 2]]
        assert tn.allclose(f.frame_values(z), ref, rtol=1e-10, atol=1e-10)
        assert tn.allclose(f(f.from_frame(z)), ref, rtol=1e-10, atol=1e-10)
        assert tn.allclose(f.to_frame(f.from_frame(z)), z, rtol=1e-12, atol=1e-12)
        assert tn.allclose(f.values.full(), values.full(), rtol=1e-10, atol=1e-10)
        assert f.d == 3 and f.N == [b.n for b in basis] and f.R == [1, 2, 3, 1]

        # the coefficients give the same function
        g = TTFunction.from_coeffs(basis, f.coeffs, transform)
        x = _points(20)
        assert tn.allclose(g(x), f(x), rtol=1e-12, atol=1e-12)
    assert all(tn.equal(a, b) for a, b in zip(values.cores, cores))

    # a full tensor, one point, batches of points
    f = TTFunction(basis, values.full())
    assert tn.allclose(f.values.full(), values.full(), rtol=1e-10, atol=1e-10)
    x = _points(6).reshape(2, 3, 3)
    assert f(x).shape == (2, 3)
    assert tn.allclose(f(x[1, 2]), f(x)[1, 2])

    with pytest.raises(ValueError):
        TTFunction(basis[:2], values)
    with pytest.raises(ValueError):
        TTFunction.from_coeffs(basis, torchtt.randn([3, 4, 5], [1, 2, 2, 1]))


def test_frame_checks():
    basis = _basis(3, n_knots=8)
    values = torchtt.randn([b.n for b in basis], [1, 2, 2, 1])
    with pytest.raises(ValueError):
        TTFunction(basis, values, SinhArcsinhWarp(3, params=0.3 * tn.ones(6, dtype=tn.float64)))
    with pytest.raises(ValueError):
        TriangularShear(3, params=tn.zeros(2, dtype=tn.float64))
    # the transform has to hold its numbers
    with pytest.raises(ValueError):
        TTFunction(basis, values, TriangularShear(3))
    with pytest.raises(ValueError):
        TTFunction(basis, values, TriangularShear(2, params=[0.5]))
    f = TTFunction(basis, values, SHEAR)
    assert tn.equal(f.transform.params, PARAMS)
    # numbers of another dtype: the function works on a converted copy, the given transform is not changed
    shear32 = TriangularShear(3, params=PARAMS.float())
    g = TTFunction(basis, values, shear32)
    assert g.transform.params.dtype == tn.float64 and shear32.params.dtype == tn.float32
    # a rotation has unit Jacobian but no inverse: it cannot be used to interpolate
    rotation = AffineTransform(3, params=tn.cat([tn.tensor([0.3, 0.0, 0.0]), tn.zeros(6)]).to(tn.float64))
    TTFunction(basis, values, rotation)
    with pytest.raises(NotImplementedError):
        TTFunction.interpolate(_gauss, basis, transform=rotation)


def test_interpolate_in_a_frame(gauss_frame):
    f = gauss_frame
    plain = TTFunction.interpolate(_gauss, _basis(3), eps=1e-10, generator=tn.Generator().manual_seed(1))

    # the frame makes the Gaussian separable
    assert f.R == [1, 1, 1, 1]
    assert min(plain.R[1:-1]) > 5
    x = _points(500)
    assert (f(x) - _gauss(x)).abs().max() < 1e-3
    assert (plain(x) - _gauss(x)).abs().max() < 1e-3

    # hooks see the grid of the frame
    check = torchtt.interpolate.Validate(n_points=200)
    g = TTFunction.interpolate(_gauss, _basis(3), transform=SHEAR, eps=1e-10, hooks=[check],
                               method='dmrg', generator=tn.Generator().manual_seed(2))
    assert check.error < 1e-8
    assert (g(x) - _gauss(x)).abs().max() < 1e-3

    # the frame maps grid indices to frame points and then to original points
    frame = Frame(f.nodes, SHEAR)
    idx = tn.tensor([[1, 2, 3], [40, 0, 7]])
    z, xs = frame.points(idx)
    assert tn.allclose(z, tn.stack([f.nodes[k][idx[:, k]] for k in range(3)], 1))
    assert tn.allclose(SHEAR(xs)[0], z, rtol=1e-12, atol=1e-12)

    # an initial function with the same chain, in the same or in other bases, and one with another chain
    for basis in (_basis(3), _basis(3, n_knots=20)):
        h = TTFunction.interpolate(_gauss, basis, transform=SHEAR, eps=1e-10, start=f)
        assert (h(x) - _gauss(x)).abs().max() < 2e-2
    with pytest.raises(ValueError):
        TTFunction.interpolate(_gauss, _basis(3), start=f)


def test_integrate(gauss_frame):
    f = gauss_frame
    mass = (2 * math.pi) ** 1.5
    cov = _covariance()
    assert abs(f.integrate().item() / mass - 1) < 1e-6
    assert abs(f.integrate(dims=[0, 1, 2]).item() / mass - 1) < 1e-6

    # moments: the weight is interpolated on the quadrature grid of the frame
    assert abs(f.integrate(weight=lambda x: x[:, 0]).item()) < 1e-8
    second = f.integrate(weight=lambda x: x[:, 0] * x[:, 1]) / f.integrate()
    assert abs(second.item() - cov[0, 1].item()) < 1e-5
    # a function as weight: with the same bases and chain the mass matrices are used
    by_mass = f.integrate(weight=f)
    by_cross = f.integrate(weight=lambda x: f(x))
    assert abs(by_mass.item() / by_cross.item() - 1) < 1e-10
    assert abs(by_mass.item() / (math.pi ** 1.5) - 1) < 1e-3

    with pytest.raises(ValueError):
        f.integrate(dims=[0], weight=lambda x: x[:, 0])
    with pytest.raises(ValueError):
        f.integrate(dims=[3])
    # the chain mixes all the variables: no partial integration
    with pytest.raises(ValueError):
        f.integrate(dims=[0])


def test_integrate_some_variables():
    # the chain mixes only x0 and x1
    shear = TriangularShear(3, params=[0.8, 0.0, 0.0])
    gauss = lambda x: _gauss(x, shear)
    f = TTFunction.interpolate(gauss, _basis(3), transform=shear, eps=1e-10)
    x = _points(50)

    m2 = f.integrate(dims=[0, 1])
    assert m2.d == 1
    ref = 2 * math.pi * tn.exp(-0.5 * x[:, 2] ** 2)
    assert (m2(x[:, 2:]) - ref).abs().max() < 1e-3 * ref.max()

    m01 = f.integrate(dims=[2])
    assert m01.d == 2
    ref = math.sqrt(2 * math.pi) * tn.exp(-0.5 * ((x[:, 0] + 0.8 * x[:, 1]) ** 2 + x[:, 1] ** 2))
    assert (m01(x[:, :2]) - ref).abs().max() < 1e-3 * ref.max()
    assert tn.allclose(m01.from_frame(m01.to_frame(x[:, :2])), x[:, :2], rtol=1e-12, atol=1e-12)
    assert abs(m01.integrate().item() / f.integrate().item() - 1) < 1e-12

    with pytest.raises(ValueError):
        f.integrate(dims=[1])

    # without a chain any variables can be integrated over, also in the middle
    g = f.reexpress(eps=1e-10)
    m1 = g.integrate(dims=[0, 2])
    ref = 2 * math.pi * tn.exp(-0.5 * x[:, 1] ** 2)
    assert (m1(x[:, 1:2]) - ref).abs().max() < 1e-3 * ref.max()


def test_algebra(gauss_frame):
    f = gauss_frame
    basis = f.basis
    g = TTFunction(basis, torchtt.randn(f.N, [1, 2, 2, 1]), SHEAR)
    f_cores = [c.clone() for c in f.coeffs.cores]
    x = _points(30)
    fx, gx = f(x), g(x)

    assert tn.allclose((f + g)(x), fx + gx)
    assert tn.allclose((f - g)(x), fx - gx)
    assert tn.allclose((2 * f)(x), 2 * fx)
    assert tn.allclose((f * 2)(x), 2 * fx)
    assert tn.allclose((f * tn.tensor(2.0, dtype=tn.float64))(x), 2 * fx)
    assert tn.allclose((f / 4)(x), fx / 4)
    assert tn.allclose((-f)(x), -fx)
    assert (f + g).R == [1, 3, 3, 1]
    assert (f + f).round(1e-12).R == f.R
    assert all(tn.equal(a, b) for a, b in zip(f.coeffs.cores, f_cores))

    # equal bases built separately count as the same
    assert tn.allclose((f + TTFunction.from_coeffs(_basis(3), g.coeffs, TriangularShear(3, params=PARAMS.clone())))(x), fx + gx)
    with pytest.raises(ValueError):
        f + TTFunction(_basis(3, n_knots=30), torchtt.randn([32] * 3, [1, 2, 2, 1]), SHEAR)
    with pytest.raises(ValueError):
        f + TTFunction(basis, torchtt.randn(f.N, [1, 2, 2, 1]))
    with pytest.raises(ValueError):
        f + TTFunction(basis, torchtt.randn(f.N, [1, 2, 2, 1]), TriangularShear(3, params=2 * PARAMS))
    with pytest.raises(TypeError):
        f * g
    with pytest.raises(TypeError):
        f + 1.0


def test_compose(gauss_frame):
    f = gauss_frame
    S = TriangularPolyShear(3, degree=2, params=0.2 * tn.arange(1, 7, dtype=tn.float64) / 6)
    h = f.compose(S)
    y = _points(40)
    assert tn.allclose(h(y), f(S(y)[0]), rtol=1e-12, atol=1e-12)
    assert tn.allclose(h.from_frame(h.to_frame(y)), y, rtol=1e-10, atol=1e-10)
    assert isinstance(h.transform, ComposedTransform) and len(h.transform.transforms) == 2
    assert h.coeffs is f.coeffs
    # composing again extends the chain without nesting
    k = h.compose(Rank1Shear(3, degree=2, params=0.1 * tn.ones(9, dtype=tn.float64)))
    assert len(k.transform.transforms) == 3
    assert abs(k.integrate().item() / f.integrate().item() - 1) < 1e-12
    # a function without a chain gets the shear as its chain
    plain = TTFunction.from_coeffs(f.basis, f.coeffs)
    assert tn.allclose(plain.compose(SHEAR)(y), f(y), rtol=1e-12, atol=1e-12)
    # compose puts the new shear first: its numbers come first
    assert tn.equal(k.transform.params, tn.cat([0.1 * tn.ones(9, dtype=tn.float64), S.params, PARAMS]))


def test_grad(gauss_frame):
    f = gauss_frame
    x = 0.7 * _points(10)
    g = f.grad(x)
    h = 1e-6
    for k in range(3):
        e = tn.zeros(3, dtype=tn.float64)
        e[k] = h
        assert tn.allclose(g[:, k], (f(x + e) - f(x - e)) / (2 * h), rtol=1e-5, atol=1e-7)
    assert not x.requires_grad

    # derivatives with respect to the parameters of the chain
    p = PARAMS.clone().requires_grad_(True)
    fp = TTFunction.from_coeffs(f.basis, f.coeffs, TriangularShear(3, params=p))
    fp(x).sum().backward()
    e = tn.zeros(3, dtype=tn.float64)
    e[0] = h
    fd = (TTFunction.from_coeffs(f.basis, f.coeffs, TriangularShear(3, params=PARAMS + e))(x).sum()
          - TTFunction.from_coeffs(f.basis, f.coeffs, TriangularShear(3, params=PARAMS - e))(x).sum()) / (2 * h)
    assert abs(p.grad[0].item() - fd.item()) < 1e-6 * max(1.0, abs(fd.item()))


def test_reexpress_and_to(gauss_frame):
    f = gauss_frame
    x = _points(200)
    g = f.reexpress(eps=1e-10)
    assert g.transform is None
    assert (g(x) - f(x)).abs().max() < 1e-3
    coarse = f.reexpress(basis=_basis(3, n_knots=25), transform=f.transform, eps=1e-10)
    assert coarse.N == [27] * 3 and coarse.R == [1, 1, 1, 1]
    assert (coarse(x) - f(x)).abs().max() < 1e-2

    with pytest.raises(ValueError):
        f.reexpress(quadrature=3)

    f32 = f.to(dtype=tn.float32)
    assert f32.dtype == tn.float32 and f.dtype == tn.float64
    assert f32.basis[0].knots.dtype == tn.float32 and f.basis[0].knots.dtype == tn.float64
    assert (f32(x.float()).double() - f(x)).abs().max() < 1e-5


def test_one_variable_and_gaussian_basis():
    basis = [BSplineBasis(tn.linspace(0, math.pi, 30, dtype=tn.float64), deg=3)]
    f = TTFunction.interpolate(lambda x: tn.sin(x[:, 0]), basis)
    x = tn.linspace(0, math.pi, 101, dtype=tn.float64)[:, None]
    assert (f(x) - tn.sin(x[:, 0])).abs().max() < 1e-5
    assert abs(f.integrate().item() - 2) < 1e-6

    gb = [GaussianBasis(tn.linspace(-4, 4, 25, dtype=tn.float64), 1) for _ in range(2)]
    values = torchtt.randn([25, 25], [1, 2, 1])
    g = TTFunction(gb, values)
    z = tn.stack([g.nodes[0][[3, 7]], g.nodes[1][[5, 20]]], dim=1)
    assert tn.allclose(g(z), values.full()[[3, 7], [5, 20]], rtol=1e-6, atol=1e-6)
    ref = tn.einsum('ij,i,j->', g.coeffs.full(), gb[0].integration_weights(), gb[1].integration_weights())
    assert tn.allclose(g.integrate(), ref)
    # no quadrature rule of its own: a weight needs one
    with pytest.raises(ValueError):
        g.integrate(weight=lambda x: x[:, 0])
    pts = tn.linspace(-12, 12, 400, dtype=tn.float64)
    rule = (pts, tn.full_like(pts, 24 / 399))
    approx = g.integrate(weight=lambda x: tn.ones(x.shape[0], dtype=tn.float64), quadrature=[rule, rule])
    assert abs(approx.item() / ref.item() - 1) < 1e-3


def test_project():
    # the coefficients are the weighted least-squares fit on the quadrature grid: compare with the dense formulas
    basis = [BSplineBasis(tn.linspace(-3, 3, 12, dtype=tn.float64), deg=3),
             BSplineBasis(tn.linspace(-2, 4, 9, dtype=tn.float64), deg=2, bc='decay')]
    fun = lambda x: tn.exp(-(x[:, 0] - 0.3).abs() - 0.25 * (x[:, 0] - x[:, 1] + 1) ** 2)
    f, error = TTFunction.project(fun, basis, eps=1e-14, return_error=True, generator=tn.Generator().manual_seed(0))

    (p0, w0), (p1, w1) = [b.quadrature(b.deg + 1) for b in basis]
    H = fun(tn.stack(tn.meshgrid(p0, p1, indexing='ij'), -1).reshape(-1, 2)).reshape(len(p0), len(p1))
    B0, B1 = basis[0](p0).t(), basis[1](p1).t()
    M0, M1 = B0.t() @ (w0[:, None] * B0), B1.t() @ (w1[:, None] * B1)
    # with the default rule the Gram matrices on the grid are the mass matrices
    assert tn.allclose(M0, basis[0].mass_matrix(), rtol=1e-12, atol=1e-14)
    assert tn.allclose(M1, basis[1].mass_matrix(), rtol=1e-12, atol=1e-14)
    C = tn.linalg.solve(M0, B0.t() @ (w0[:, None] * H * w1[None, :]) @ B1)
    C = tn.linalg.solve(M1, C.t()).t()
    assert tn.allclose(f.coeffs.full(), C, rtol=1e-9, atol=1e-11)
    R = H - B0 @ C @ B1.t()
    ref = tn.sqrt((w0[:, None] * R ** 2 * w1[None, :]).sum() / (w0[:, None] * H ** 2 * w1[None, :]).sum())
    assert abs(error.item() / ref.item() - 1) < 1e-6

    # clamped B-splines contain the constants: the integral is the quadrature of the values, also across a kink
    basis = _basis(3)
    h = lambda t: tn.exp(-(t - 0.3).abs() - t ** 2 / 8)
    cusp = lambda x: h(x[:, 0]) * h(x[:, 1]) * h(x[:, 2])
    p, w = basis[0].quadrature(4)
    t = tn.linspace(-6, 6, 200001, dtype=tn.float64)
    exact = tn.trapezoid(h(t), t).item() ** 3
    projected = TTFunction.project(cusp, basis, eps=1e-12)
    interpolated = TTFunction.interpolate(cusp, basis, eps=1e-12)
    assert projected.R == [1, 1, 1, 1]
    assert abs(projected.integrate().item() / ((w * h(p)).sum().item() ** 3) - 1) < 1e-12
    assert abs(projected.integrate().item() - exact) < abs(interpolated.integrate().item() - exact) / 4

    # in a frame
    g, error = TTFunction.project(_gauss, basis, transform=SHEAR, eps=1e-10, return_error=True)
    assert g.R == [1, 1, 1, 1]
    assert abs(g.integrate().item() / (2 * math.pi) ** 1.5 - 1) < 1e-8
    x = _points(500)
    assert (g(x) - _gauss(x)).abs().max() < 1e-3
    assert 1e-6 < error < 1e-3

    with pytest.raises(ValueError):
        TTFunction.project(_gauss, basis, quadrature=[(p[:10], w[:10])] * 3)
    with pytest.raises(ValueError):
        TTFunction.project(_gauss, basis, quadrature=[(p, -w)] * 3)


def test_project_functions(gauss_frame):
    f = gauss_frame
    x = _points(300)

    class Started(torchtt.interpolate.Hook):
        def __init__(self):
            self.started = False

        def on_start(self, state):
            self.started = True

    # same chain: no cross interpolation, the projection onto the same bases changes nothing
    hook = Started()
    same, error = TTFunction.project(f, f.basis, transform=f.transform, hooks=[hook], return_error=True)
    assert not hook.started
    assert (same.coeffs - f.coeffs).norm() < 1e-12 * f.coeffs.norm()
    assert error < 1e-12
    # a finer knot vector contains the old splines: the function stays the same
    fine = TTFunction.project(f, _basis(3, n_knots=79), transform=f.transform)
    assert fine.N == [81] * 3
    assert (fine(x) - f(x)).abs().max() < 1e-12
    coarse = f.reexpress(basis=_basis(3, n_knots=25), transform=f.transform, projection=True)
    assert coarse.R == [1, 1, 1, 1] and (coarse(x) - f(x)).abs().max() < 1e-2

    # another chain: cross interpolation of f on the quadrature grid. The box is wider, since along the axes the
    # Gaussian reaches further, and eps matches the accuracy of f (a smaller eps resolves the error of f itself,
    # a pattern along the sheared directions with high ranks along the axes)
    wide = _basis(3, n_knots=53, a=8.0)
    axes = TTFunction.project(f, wide, eps=1e-5, generator=tn.Generator().manual_seed(3))
    assert axes.transform is None
    assert abs(axes.integrate().item() / f.integrate().item() - 1) < 1e-5
    assert (axes(x) - f(x)).abs().max() < 1e-3

    # an initial function with the requested chain, and one with another chain
    started = TTFunction.project(_gauss, f.basis, transform=SHEAR, eps=1e-10, start=f)
    assert (started(x) - _gauss(x)).abs().max() < 1e-3
    with pytest.raises(ValueError):
        TTFunction.project(_gauss, f.basis, start=f)


def test_project_gaussian_basis():
    gb = [GaussianBasis(tn.linspace(-4, 4, 15, dtype=tn.float64), 1) for _ in range(2)]
    g = TTFunction(gb, torchtt.randn([15, 15], [1, 2, 1]))
    with pytest.raises(ValueError):
        TTFunction.project(lambda x: g(x), gb)
    pts = tn.linspace(-8, 8, 161, dtype=tn.float64)
    rule = (pts, tn.full_like(pts, 0.1))
    # a function in the span is reproduced
    h, error = TTFunction.project(lambda x: g(x), gb, quadrature=[rule, rule], eps=1e-13, return_error=True)
    assert (h.coeffs - g.coeffs).norm() < 1e-6 * g.coeffs.norm()
    assert error < 1e-8
