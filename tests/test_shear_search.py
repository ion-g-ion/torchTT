"""
Tests for frame changes during the cross interpolation (state.push_shear, on_change) and for the ShearSearch hook.
"""
import math
import pytest
import torch as tn
import torchtt
from torchtt.functional import BSplineBasis, TTFunction, ShearSearch, PlaneShear, ComposedTransform


def _gaussian(C):
    Ci = tn.linalg.inv(C)
    return lambda X: tn.exp(-0.5 * tn.einsum('bi,ij,bj->b', X, Ci, X))


def _ar1(d, rho):
    ii = tn.arange(d)
    return rho ** (ii[:, None] - ii[None, :]).abs().to(tn.float64)


def _banana(Y, b=0.5, s=0.5):
    out = -0.5 * Y[:, 0] ** 2
    for k in range(Y.shape[1] - 1):
        out = out - 0.5 * ((Y[:, k + 1] - b * (Y[:, k] ** 2 - 1)) / s) ** 2
    return tn.exp(out)


def _basis(boxes, n_knots):
    return [BSplineBasis(tn.linspace(lo, hi, n_knots, dtype=tn.float64), deg=3) for lo, hi in boxes]


def _counted(function):
    def wrapped(x):
        wrapped.n += x.shape[0]
        return function(x)
    wrapped.n = 0
    return wrapped


def _rel(a, b):
    return (tn.linalg.norm(a - b) / tn.linalg.norm(b)).item()


class _Recorder(torchtt.interpolate.Hook):
    def __init__(self):
        self.changes, self.converged = [], []

    def on_change(self, state, what):
        self.changes.append((state.sweep, state.direction, what))

    def after_sweep(self, state):
        self.converged.append(state.converged)


class _RecordingSampler(torchtt.interpolate.Sampler):
    def __init__(self):
        self.changes = 0

    def on_change(self, state, what):
        self.changes += 1


class _PushAt(torchtt.interpolate.Hook):
    """Pushes a linear plane shear at one step; optionally removes it again right away."""
    methods = ('dmrg',)

    def __init__(self, sweep, direction, bond, pop=False):
        self.at, self.pop = (sweep, direction, bond), pop

    def on_block(self, state, block, values):
        if (state.sweep, state.direction, block.sites[0]) != self.at:
            return None
        state.push_shear(PlaneShear(state.d, block.sites[0], degree=1, params=[-0.5]))
        new_values = block.evaluate()
        if self.pop:
            state.pop_shear()
            return None
        return new_values


def test_frame_changes():
    d = 3
    f = _gaussian(_ar1(d, 0.5))
    basis = _basis([(-6, 6)] * d, 16)
    gen = lambda: tn.Generator().manual_seed(0)

    # a change makes the sweep unconverged, reaches hooks, sampler and Validate, and ends up in the result
    recorder, sampler, check = _Recorder(), _RecordingSampler(), torchtt.interpolate.Validate(n_points=50)
    g = TTFunction.interpolate(f, basis, method='dmrg', eps=1e-6, generator=gen(), sampler=sampler,
                               hooks=[_PushAt(0, 'lr', 0), recorder, check])
    assert recorder.changes == [(0, 'lr', 'frame')] and sampler.changes == 1
    assert recorder.converged[0] is False
    assert check.n_evals == 100
    assert isinstance(g.transform, PlaneShear) and tn.equal(g.transform.params, tn.tensor([-0.5], dtype=tn.float64))
    x = tn.randn(200, d, dtype=tn.float64, generator=tn.Generator().manual_seed(1))
    plain = TTFunction.interpolate(f, basis, method='dmrg', eps=1e-6, generator=gen())
    assert _rel(g(x), f(x)) < 2 * _rel(plain(x), f(x))

    # a shear that is removed again leaves the frame and the convergence as they were
    recorder = _Recorder()
    h = TTFunction.interpolate(f, basis, method='dmrg', eps=1e-6, generator=gen(), hooks=[_PushAt(0, 'lr', 0, pop=True), recorder])
    assert h.transform is None and len(recorder.changes) == 2
    assert h.R == plain.R

    # a change in the last half sweep of the run: the result mixes frames
    with pytest.warns(RuntimeWarning, match='last half sweep'):
        TTFunction.interpolate(f, basis, method='dmrg', eps=1e-6, nswp=1, generator=gen(), hooks=[_PushAt(0, 'rl', 1)])

    # only the targets of TTFunction have a frame; the search needs the two-site steps of DMRG
    class Push(torchtt.interpolate.Hook):
        def on_start(self, state):
            state.push_shear(PlaneShear(state.d, 0, degree=1, params=[0.1]))
    xs = torchtt.meshgrid([tn.linspace(0, 1, 8, dtype=tn.float64)] * 3)
    with pytest.raises(ValueError, match='no frame'):
        torchtt.TT.interpolate(lambda v: v.sum(1), xs, hooks=[Push()])
    with pytest.raises(ValueError, match='ShearSearch'):
        torchtt.TT.interpolate(lambda v: v.sum(1), xs, method='dmrg', hooks=[ShearSearch()])
    with pytest.raises(ValueError):
        TTFunction.interpolate(f, basis, method='amen', hooks=[ShearSearch()])
    with pytest.raises(ValueError):
        ShearSearch(families=('twist',))


def test_search_finds_the_shears_of_a_chain():
    """
    An AR(1) Gaussian has TT rank 10+ in the original axes. Its precision matrix is tridiagonal, so lower shears
    with the coefficient rho on every bond make it separable. The search has to find them without being told.
    """
    d, rho = 4, 0.7
    f = _counted(_gaussian(_ar1(d, rho)))
    basis = _basis([(-6, 6)] * d, 30)
    plain = TTFunction.interpolate(f, basis, method='amen', eps=1e-5, generator=tn.Generator().manual_seed(0))
    n_plain, f.n = f.n, 0

    search = ShearSearch(families=('lin',))
    f0 = TTFunction.interpolate(f, basis, method='dmrg', eps=1e-3, rank_cap=2, nswp=7, hooks=[search],
                                generator=tn.Generator().manual_seed(0))
    fine = TTFunction.interpolate(f, basis, transform=f0.transform, method='amen', eps=1e-5,
                                  generator=tn.Generator().manual_seed(0))
    assert max(plain.R) >= 10 and max(fine.R) <= 2
    assert sorted(entry['bond'] for entry in search.log) == [0, 1, 2]
    assert all(entry['family'] == 'lin' and abs(entry['params'][0] - rho) < 1e-2 for entry in search.log)
    assert search.n_evals > 0 and f.n < n_plain
    # the frame: one lower plane shear per bond, holding the inverse coefficient
    assert isinstance(f0.transform, ComposedTransform) and len(f0.transform.transforms) == d - 1
    assert all(isinstance(t, PlaneShear) and t.lower for t in f0.transform.transforms)
    assert tn.allclose(f0.transform.params, -rho * tn.ones(d - 1, dtype=tn.float64), atol=1e-2)
    X = (tn.linalg.cholesky(_ar1(d, rho)) @ tn.randn(d, 2000, dtype=tn.float64, generator=tn.Generator().manual_seed(1))).T
    assert _rel(fine(X), f(X)) < 2 * _rel(plain(X), f(X))

    # one DMRG run that finds the frame in its first half sweeps and then converges in it
    direct = TTFunction.interpolate(f, basis, method='dmrg', eps=1e-5, hooks=[ShearSearch(families=('lin',), stop=False)],
                                    generator=tn.Generator().manual_seed(0))
    assert max(direct.round(1e-5).R) <= 3 and _rel(direct(X), f(X)) < 2 * _rel(plain(X), f(X))


def test_search_rotation_and_nonlinear_shear():
    # a strongly correlated 2d Gaussian: rank 1 after a rotation by 45 degrees
    f = _gaussian(tn.tensor([[1.0, 0.9], [0.9, 1.0]], dtype=tn.float64))
    basis = _basis([(-5, 5)] * 2, 62)
    search = ShearSearch(families=('rot',))
    f0 = TTFunction.interpolate(f, basis, method='dmrg', eps=1e-3, rank_cap=2, nswp=7, hooks=[search])
    fine = TTFunction.interpolate(f, basis, transform=f0.transform, method='amen', eps=1e-6)
    assert len(search.log) == 1 and abs(abs(search.log[0]['params'][0]) - math.pi / 4) < 1e-2
    assert fine.R == [1, 1, 1]
    X = tn.rand(500, 2, dtype=tn.float64, generator=tn.Generator().manual_seed(0)) * 4 - 2
    assert _rel(fine(X), f(X)) < 1e-2

    # the chain banana is curved: only the nonlinear shear m(u) = 0.5 (u^2 - 1) removes the rank. It is small on
    # most of the grid, so the search starts at the largest of some random entries (start='peak')
    boxes = [(-4.5, 4.5), (-3.0, 6.0), (-3.0, 6.0)]
    basis = _basis(boxes, 38)
    search = ShearSearch(families=('lshear',))
    f0 = TTFunction.interpolate(_banana, basis, method='dmrg', eps=1e-3, rank_cap=2, nswp=7, hooks=[search],
                                start='peak', generator=tn.Generator().manual_seed(0))
    assert len(search.log) == 2
    for entry in search.log:
        c1, c2, c3 = entry['params']
        assert entry['family'] == 'lshear' and abs(c1) < 0.02 and abs(c2 - 0.5) < 0.02 and abs(c3) < 0.02
    plain = TTFunction.interpolate(_banana, basis, method='amen', eps=1e-5, generator=tn.Generator().manual_seed(0))
    fine = TTFunction.interpolate(_banana, basis, transform=f0.transform, method='amen', eps=1e-5,
                                  generator=tn.Generator().manual_seed(0))
    assert max(fine.R) <= 3 < max(plain.R)
    # the frame maps the banana to a Gaussian: the integral is the one of N(0,1) x N(0, 0.25) x N(0, 0.25)
    assert abs(fine.integrate().item() / ((2 * math.pi) ** 1.5 * 0.25) - 1) < 1e-3
