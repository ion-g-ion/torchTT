import math
import torch as tn
import pytest
import torchtt
from torchtt.nn import (
    TTDensityLayer, 
    AffineTransform, 
    Rank1Shear, 
    TriangularShear, 
    TriangularPolyShear, 
    SinhArcsinhWarp, 
    ComposedTransform
)
from torchtt.functional.basis import BSplineBasis
from torchtt.functional import PlaneShear, plane_rotation

def test_affine_transform():
    dim = 3
    transform = AffineTransform(dim)
    params = tn.randn(5, transform.input_requirement())
    x = tn.randn(5, dim)
    z, det_jac = transform(x, params)
    assert z.shape == x.shape
    assert det_jac.shape == (5,)

def test_rank1_shear():
    dim = 2
    transform = Rank1Shear(dim, degree=2, clip=5.0)
    params = tn.randn(4, transform.input_requirement())
    x = tn.randn(4, dim)
    z, det_jac = transform(x, params)
    assert z.shape == x.shape
    assert det_jac == 1.0

    # the inverse, with and without clipping, for a batch of parameters and for one parameter vector
    gen = tn.Generator().manual_seed(0)
    for clip in (5.0, None):
        shear = Rank1Shear(3, degree=3, clip=clip)
        for shape in ([50, shear.input_requirement()], [shear.input_requirement()]):
            p = tn.randn(shape, dtype=tn.float64, generator=gen)
            x = tn.randn(50, 3, dtype=tn.float64, generator=gen)
            x_copy = x.clone()
            assert tn.allclose(shear.inverse(shear(x, p)[0], p), x, rtol=1e-8, atol=1e-8)
            assert tn.equal(x, x_copy)

def test_triangular_shear():
    dim = 4
    transform = TriangularShear(dim)
    params = tn.randn(2, transform.input_requirement())
    x = tn.randn(2, dim)
    z, det_jac = transform(x, params)
    assert z.shape == x.shape
    assert det_jac == 1.0
    assert tn.allclose(transform.inverse(z, params), x, rtol=1e-5, atol=1e-5)

    # the inverse is the inverse matrix: x = U^{-1} z
    params = tn.randn(transform.input_requirement(), dtype=tn.float64)
    U = tn.eye(dim, dtype=tn.float64)
    U[tuple(tn.triu_indices(dim, dim, 1))] = params
    z = tn.randn(5, dim, dtype=tn.float64)
    assert tn.allclose(transform.inverse(z, params), tn.linalg.solve(U, z.t()).t(), rtol=1e-12, atol=1e-12)

    # stored parameters: used when none are passed, a passed vector takes precedence
    stored = TriangularShear(dim, params=params)
    assert tn.equal(stored(z)[0], transform(z, params)[0])
    assert tn.equal(stored.inverse(z), transform.inverse(z, params))
    assert tn.equal(stored(z, 2 * params)[0], transform(z, 2 * params)[0])
    assert tn.equal(TriangularShear.from_matrix(U).params, params)
    assert 'params=' in repr(stored) and stored.params is not None and transform.params is None
    with pytest.raises(ValueError):
        transform(z)
    with pytest.raises(ValueError):
        TriangularShear(dim, params=params[:-1])
    # the numbers move with the module
    assert stored.to(tn.float32).params.dtype == tn.float32

def test_composed_transform():
    dim = 2
    t1 = AffineTransform(dim)
    t2 = Rank1Shear(dim, degree=3)
    t3 = SinhArcsinhWarp(dim)
    transform = ComposedTransform([t1, t2, t3])
    
    params = tn.randn(3, transform.input_requirement())
    x = tn.randn(3, dim)
    z, det_jac = transform(x, params)
    
    assert z.shape == x.shape
    assert det_jac.shape == (3,)
    with pytest.raises(NotImplementedError):
        transform.inverse(z, params)

    # a chain of shears is inverted in reverse order
    chain = ComposedTransform([TriangularShear(3), Rank1Shear(3, degree=2), TriangularPolyShear(3, degree=3)])
    params = 0.5 * tn.randn(chain.input_requirement(), dtype=tn.float64)
    x = tn.randn(7, 3, dtype=tn.float64)
    z, det_jac = chain(x, params)
    assert det_jac == 1.0
    assert tn.allclose(chain.inverse(z, params), x, rtol=1e-10, atol=1e-10)
    assert chain.params is None

    # with stored parameters every part uses its own, and the chain's params is their concatenation
    pieces = [params[:3], params[3:3 + 9], params[12:]]
    stored = ComposedTransform([TriangularShear(3, params=pieces[0]), Rank1Shear(3, degree=2, params=pieces[1]),
                                TriangularPolyShear(3, degree=3, params=pieces[2])])
    assert tn.equal(stored.params, params)
    assert tn.allclose(stored(x)[0], z, rtol=1e-14, atol=1e-14)
    assert tn.allclose(stored.inverse(z), x, rtol=1e-10, atol=1e-10)

def test_tt_density_layer_bspline_decay():
    dim = 2
    knots = tn.linspace(-3, 3, 8, dtype=tn.float64)
    basis = [BSplineBasis(knots, deg=3, bc="decay") for _ in range(dim)]
    
    N = [b.n for b in basis]
    R = [1, 3, 1]
    
    transform = ComposedTransform([
        AffineTransform(dim), 
        Rank1Shear(dim, degree=2, clip=2.0)
    ])
    
    layer = TTDensityLayer(N, R, basis, transform=transform, dtype=tn.float64)
    
    batch_size = 5
    total_params = layer.input_requirement()
    
    tts = tn.randn(batch_size, total_params, dtype=tn.float64)
    x = tn.randn(batch_size, dim, dtype=tn.float64)
    
    # Forward pass
    pdf_eval = layer(tts, x)
    
    assert pdf_eval.shape == (batch_size,)
    assert not tn.isnan(pdf_eval).any()
    assert (pdf_eval >= 0).all() # Should be roughly positive or computable, though random cores might have negative regions

def test_tt_density_layer_no_transform():
    dim = 2
    knots = tn.linspace(-2, 2, 5, dtype=tn.float64)
    basis = [BSplineBasis(knots, deg=3, bc="clamped") for _ in range(dim)]
    
    N = [b.n for b in basis]
    R = [1, 2, 1]
    
    layer = TTDensityLayer(N, R, basis, transform=None, dtype=tn.float64)
    total_params = layer.input_requirement()
    
    tts = tn.randn(2, total_params, dtype=tn.float64)
    x = tn.randn(2, dim, dtype=tn.float64)
    
    pdf_eval = layer(tts, x)
    assert pdf_eval.shape == (2,)


@pytest.mark.parametrize("batch", [[], [4], [2, 3]])
def test_triangular_poly_shear(batch):
    transform = TriangularPolyShear(3, degree=2)
    params = tn.tensor([1., 2., 3., 4., 5., 6.], dtype=tn.float64)
    x = tn.randn(batch + [3], dtype=tn.float64)

    z, det_jac = transform(x, params)
    ref = tn.stack([x[..., 0] + x[..., 1] + 2*x[..., 1]**2 + 3*x[..., 2] + 4*x[..., 2]**2,
                    x[..., 1] + 5*x[..., 2] + 6*x[..., 2]**2, x[..., 2]], dim=-1)

    assert transform.input_requirement() == 6
    assert tn.allclose(z, ref, rtol=1e-12, atol=1e-12)
    point = x.reshape(-1, 3)[0]
    jac = tn.autograd.functional.jacobian(lambda v: transform(v, params)[0], point)
    assert tn.allclose(tn.linalg.det(jac), tn.tensor(det_jac, dtype=tn.float64))
    assert tn.allclose(transform.inverse(z, params), x, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("batch", [[], [3], [2, 3]])
def test_tt_density_layer_get_tt(batch):
    knots = tn.linspace(-2, 2, 5, dtype=tn.float64)
    basis = [BSplineBasis(knots, deg=2, bc='clamped') for _ in range(2)]
    N, R = [b.n for b in basis], [1, 2, 1]
    layer = TTDensityLayer(N, R, basis, transform=TriangularShear(2), dtype=tn.float64)
    count = tn.Size(batch).numel()
    tensors = [torchtt.randn(N, R) for _ in range(count)]
    params = tn.stack([tn.cat([c.flatten() for c in t.cores] + [tn.ones(1, dtype=tn.float64)]) for t in tensors])
    params = params.reshape(batch + [layer.input_requirement()])

    result = layer.get_tt(params)

    assert len(result) == count
    for t, ref in zip(result, tensors):
        assert t.N == N and t.R == R
        assert tn.equal(t.full(), ref.full())


@pytest.mark.parametrize("lower", [True, False])
def test_plane_shear(lower):
    shear = PlaneShear(4, 1, lower=lower, degree=3, params=[0.4, 0.5, -0.2])
    assert shear.input_requirement() == 3
    x = tn.randn(6, 4, dtype=tn.float64, generator=tn.Generator().manual_seed(0))
    z, det_jac = shear(x)
    u, v = x[:, 1], x[:, 2]
    m = lambda t: 0.4 * t + 0.5 * (t ** 2 - 1) - 0.2 * (t ** 3 - 3 * t)
    moved, fixed = (2, 1) if lower else (1, 2)
    assert tn.allclose(z[:, moved], x[:, moved] + m(x[:, fixed]), rtol=1e-14, atol=1e-14)
    assert tn.equal(z[:, [0, 3, fixed]], x[:, [0, 3, fixed]])
    assert det_jac == 1.0
    assert tn.allclose(shear.inverse(z), x, rtol=1e-13, atol=1e-13)
    jac = tn.autograd.functional.jacobian(lambda t: shear(t[None])[0][0], x[0])
    assert abs(tn.linalg.det(jac).item() - 1) < 1e-13
    # higher degrees follow the Hermite recurrence: He_4(t) = t^4 - 6 t^2 + 3
    quartic = PlaneShear(2, 0, lower=lower, degree=4, params=[0.0, 0.0, 0.0, 1.0])
    t = tn.linspace(-2, 2, 5, dtype=tn.float64)
    pts = tn.stack([t, t], 1)
    assert tn.allclose(quartic(pts)[0][:, 1 if lower else 0] - t, t ** 4 - 6 * t ** 2 + 3, rtol=1e-13, atol=1e-13)
    # parameters per sample, as the density layer passes them
    batch = tn.randn(6, 3, dtype=tn.float64)
    assert tn.allclose(PlaneShear(4, 1, lower=lower).inverse(PlaneShear(4, 1, lower=lower)(x, batch)[0], batch), x)
    with pytest.raises(ValueError):
        PlaneShear(4, 3)


def test_plane_rotation():
    theta = 0.7
    rotation = plane_rotation(3, 1, theta)
    assert len(rotation.transforms) == 3 and all(isinstance(t, PlaneShear) for t in rotation.transforms)
    R = tn.tensor([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=tn.float64)
    x = tn.randn(5, 3, dtype=tn.float64)
    z, det_jac = rotation(x)
    assert tn.allclose(z[:, 1:], x[:, 1:] @ R.t(), rtol=1e-13, atol=1e-13)
    assert tn.equal(z[:, 0], x[:, 0]) and det_jac == 1.0
    assert tn.allclose(rotation.inverse(z), x, rtol=1e-13, atol=1e-13)
    assert tn.allclose(plane_rotation(3, 1, -theta)(z)[0], x, rtol=1e-13, atol=1e-13)
