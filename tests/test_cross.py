"""
Test the cross approximation method.
"""
import torchtt as tntt
import torch as tn
import numpy as np
import pytest

err_rel = lambda t, ref: tn.linalg.norm(t - ref).numpy() / tn.linalg.norm(ref).numpy() if ref.shape == t.shape else np.inf


def test_dmrg_cross_interpolation():
    """
    Test the DMRG cross interpolation method.
    """
    func1 = lambda I: 1 / (2 + tn.sum(I + 1, 1).to(dtype=tn.float64))
    N = [20] * 4
    x = tntt.interpolate.dmrg_cross(func1, N, eps=1e-7)
    Is = tntt.meshgrid([tn.arange(0, n, dtype=tn.float64) for n in N])
    x_ref = 1 / (2 + Is[0].full() + Is[1].full() + Is[2].full() + Is[3].full() + 4)

    assert err_rel(x.full(), x_ref) < 1e-6

def test_dmrg_cross_interpolation_nonvect():
    """
    Test the DMRG cross interpolation method for non vectorized function.
    """
    func1 = lambda I,J,K,L: 1 / (6 + I + J + K + L)
    N = [12] * 4
    x = tntt.interpolate.dmrg_cross(func1, N, eps=1e-7, eval_vect=False)
    Is = tntt.meshgrid([tn.arange(0, n, dtype=tn.float64) for n in N])
    x_ref = 1 / (2 + Is[0].full() + Is[1].full() + Is[2].full() + Is[3].full() + 4)

    assert err_rel(x.full(), x_ref) < 1e-6


def test_dmrg_cross_zero_function():
    """
    Test that DMRG cross handles exactly zero tensors without relative-error
    normalization by zero.
    """
    N = [5, 4, 3]
    func = lambda I: tn.zeros(I.shape[0], dtype=tn.float64)

    x = tntt.interpolate.dmrg_cross(func, N, eps=1e-8, nswp=5)

    assert x.N == N
    assert x.norm() < 1e-12


@pytest.mark.parametrize("N", [[10, 11, 12, 13], [4, 5, 6, 7], [2, 3, 4, 5], [20, 4, 4, 20], [7]])
def test_dmrg_cross_small_modes(N):
    """
    Regression test for small or asymmetric mode sizes.

    A single mode is evaluated in full (it used to raise a `TypeError`).

    The supercore split enriches the left factor with `kick` random columns and
    re-orthogonalizes it. When `rank[k] * N[k]` is smaller than the numerical
    rank plus `kick`, the QR is rank deficient and Q has fewer columns than R,
    so the right factor has to be padded to the column count of R and not of Q.
    Getting that wrong raised `mat1 and mat2 shapes cannot be multiplied`.
    """
    func = lambda I: 1 / (2 + tn.sum(I, 1).to(dtype=tn.float64))
    Is = tntt.meshgrid([tn.arange(0, n, dtype=tn.float64) for n in N])
    x_ref = 1 / (2 + sum(I.full() for I in Is))

    x = tntt.interpolate.dmrg_cross(func, N, eps=1e-9)

    assert x.N == N
    assert err_rel(x.full(), x_ref) < 1e-6

    # an initial approximation with ranks too large for the mode sizes is reduced (it used to raise)
    if len(N) > 1:
        start = tntt.randn(N, [1] + [3 * max(N)] * (len(N) - 1) + [1])
        start_cores = [c.clone() for c in start.cores]
        x = tntt.interpolate.dmrg_cross(func, N, eps=1e-9, x_start=start)
        assert err_rel(x.full(), x_ref) < 1e-6
        assert all(tn.equal(c, c0) for c, c0 in zip(start.cores, start_cores))


@pytest.mark.parametrize("kick", [0, 1, 2, 4])
def test_dmrg_cross_kick(kick):
    """
    The rank enrichment has to stay consistent for every enrichment size.
    With `kick == 0` the R factor of the re-orthogonalization used to be dropped
    instead of being applied to the other factor, which silently returned a
    completely wrong tensor rather than raising.
    """
    N = [12] * 4
    func = lambda I: 1 / (2 + tn.sum(I, 1).to(dtype=tn.float64))
    Is = tntt.meshgrid([tn.arange(0, n, dtype=tn.float64) for n in N])
    x_ref = 1 / (2 + sum(I.full() for I in Is))

    x = tntt.interpolate.dmrg_cross(func, N, eps=1e-9, kick=kick)

    assert err_rel(x.full(), x_ref) < 1e-6


@pytest.mark.parametrize("kick", [0, 1, 2, 4])
def test_function_interpolate_dmrg_kick(kick):
    """
    Same enrichment consistency check for the DMRG engine behind
    `function_interpolate`. `kick == 0` used to drop the R factor and silently
    return a wrong tensor. The AMEn engine is excluded: it needs a non-zero
    enrichment rank to build the residual and does not accept `kick == 0`.
    """
    N = [12] * 4
    Is = tntt.meshgrid([tn.arange(0, n, dtype=tn.float64) for n in N])
    x_ref = 1 / (2 + sum(I.full() for I in Is))

    y = tntt.interpolate.function_interpolate(
        lambda t: 1 / (2 + t), sum(Is).round(1e-14), eps=1e-9, kick=kick, method="dmrg")

    assert err_rel(y.full(), x_ref) < 1e-6


@pytest.mark.parametrize("method", ["dmrg", "amen"])
def test_function_interpolate_multivariable(method):
    """
    Test the cross interpolation method for function approximation.
    """
    func1 = lambda I: 1 / (2 + tn.sum(I + 1, 1).to(dtype=tn.float64))
    N = [20] * 4

    Is = tntt.meshgrid([tn.arange(0, n, dtype=tn.float64) for n in N])
    x_ref = 1 / (2 + Is[0].full() + Is[1].full() + Is[2].full() + Is[3].full() + 4)

    y = tntt.interpolate.function_interpolate(func1, Is, 1e-8, method=method)
    assert err_rel(y.full(), x_ref) < 1e-7

    # the values are cast to the dtype of the result (the AMEn version used to raise for another dtype)
    y = tntt.interpolate.function_interpolate(lambda I: func1(I).to(tn.float32), Is, 1e-4, method=method)
    assert y.cores[0].dtype == tn.float64
    assert err_rel(y.full(), x_ref) < 1e-3


@pytest.mark.skipif(not tn.cuda.is_available(), reason="CUDA device is not available.")
@pytest.mark.parametrize("method", ["dmrg", "amen"])
def test_function_interpolate_cuda_multivariable(method):
    """
    Interpolation should keep index state on CUDA when inputs are CUDA tensors.
    More than two modes are needed: for d == 2 every supercore touches both ends
    of the train, so the left/right index blocks are empty and never get stacked
    together with the mode indices.
    """
    N = [4, 5, 3, 4]
    Is = tntt.meshgrid([tn.linspace(0, 1, n, dtype=tn.float64, device="cuda") for n in N])
    start_tens = tntt.ones(N, dtype=tn.float64, device="cuda")

    func = lambda values: values[:, 0] + 2 * values[:, 1] + values[:, 2] * values[:, 3]
    y = tntt.interpolate.function_interpolate(
        func,
        Is,
        eps=1e-6,
        start_tens=start_tens,
        nswp=4,
        kick=1,
        method=method,
    )

    ref = Is[0].full() + 2 * Is[1].full() + Is[2].full() * Is[3].full()
    rel_err = tn.linalg.norm(y.full() - ref) / tn.linalg.norm(ref)
    assert y.is_cuda()
    assert rel_err.item() < 1e-5


@pytest.mark.skipif(not tn.cuda.is_available(), reason="CUDA device is not available.")
@pytest.mark.parametrize("method", ["dmrg", "amen"])
def test_function_interpolate_cuda_single_tensor(method):
    """
    Same as above for the single tensor input (the function is applied elementwise).
    """
    N = [6, 5, 4, 5]
    Is = tntt.meshgrid([tn.linspace(0, 1, n, dtype=tn.float64, device="cuda") for n in N])
    x = (Is[0] + Is[1] + Is[2] + Is[3]).round(1e-12)

    y = tntt.interpolate.function_interpolate(lambda t: tn.exp(-t**2), x, eps=1e-8, method=method)

    ref = tn.exp(-x.full()**2)
    rel_err = tn.linalg.norm(y.full() - ref) / tn.linalg.norm(ref)
    assert y.is_cuda()
    assert rel_err.item() < 1e-7


@pytest.mark.skipif(not tn.cuda.is_available(), reason="CUDA device is not available.")
def test_dmrg_cross_interpolation_cuda():
    """
    DMRG cross should build the index sets on the requested device.
    """
    func1 = lambda I: 1 / (2 + tn.sum(I + 1, 1).to(dtype=tn.float64))
    N = [12] * 4
    x = tntt.interpolate.dmrg_cross(func1, N, eps=1e-7, device="cuda")
    Is = tntt.meshgrid([tn.arange(0, n, dtype=tn.float64, device="cuda") for n in N])
    x_ref = 1 / (2 + Is[0].full() + Is[1].full() + Is[2].full() + Is[3].full() + 4)

    rel_err = tn.linalg.norm(x.full() - x_ref) / tn.linalg.norm(x_ref)
    assert x.is_cuda()
    assert rel_err.item() < 1e-6


@pytest.mark.parametrize("method", ["dmrg", "amen"])
def test_function_interpolate_qtt_modes(method):
    """
    Test cross interpolation with mode sizes [2]*d.
    """
    d = 8
    N = [2] * d

    xs = tntt.meshgrid([tn.linspace(0, 1, n, dtype=tn.float64) for n in N])
    func = lambda v: 1 / (1 + tn.sum(v, 1))
    x_ref = sum(x.full() for x in xs)
    x_ref = 1 / (1 + x_ref)

    y = tntt.interpolate.function_interpolate(
        func, xs, eps=1e-6, nswp=30, method=method
    )
    assert err_rel(y.full(), x_ref) < 1e-5


@pytest.mark.parametrize("method", ["dmrg", "amen"])
def test_function_interpolate_qtt_modes_fewer_args(method):
    """
    Test cross interpolation with mode sizes [2]*d where the number
    of function arguments is less than the number of tensor dimensions.
    """
    d = 10
    N = [2] * d

    xs = tntt.meshgrid([tn.linspace(0, 1, n, dtype=tn.float64) for n in N])
    func = lambda v: 1 / (1 + v[:, 0] + v[:, 1])
    x_ref = 1 / (1 + xs[0].full() + xs[1].full())

    y = tntt.interpolate.function_interpolate(
        func, [xs[0], xs[1]], eps=1e-6, nswp=30, method=method
    )
    assert err_rel(y.full(), x_ref) < 1e-5


@pytest.mark.parametrize("method", ["dmrg", "amen"])
def test_function_interpolate_multivariable_fewer_args(method):
    """
    Test multivariate function interpolation where the number of function
    arguments (3) is less than the number of tensor dimensions (4).
    This verifies that len(x) and d are handled independently.
    """
    N = [10] * 4

    Is = tntt.meshgrid([tn.arange(0, n, dtype=tn.float64) for n in N])
    # Use only 3 of the 4 meshgrid tensors as function arguments
    xs = [Is[0], Is[1], Is[2]]

    func = lambda v: 1 / (3 + v[:, 0] + v[:, 1] + v[:, 2])
    x_ref = 1 / (3 + Is[0].full() + Is[1].full() + Is[2].full())

    y = tntt.interpolate.function_interpolate(func, xs, 1e-8, method=method)
    assert err_rel(y.full(), x_ref) < 1e-7


@pytest.mark.parametrize("method", ["dmrg", "amen"])
def test_function_interpolate_multivariable_more_args(method):
    """
    Test multivariate function interpolation where the number of function
    arguments (5) is greater than the number of tensor dimensions (3).
    This verifies that len(x) and d are handled independently.
    """
    N = [10] * 3

    Is = tntt.meshgrid([tn.arange(0, n, dtype=tn.float64) for n in N])
    # Build 5 input tensors on a 3D grid: the originals plus two derived ones
    xs = [Is[0], Is[1], Is[2], Is[0] + Is[1], Is[1] + Is[2]]

    func = lambda v: 1 / (5 + v[:, 0] + v[:, 1] + v[:, 2] + v[:, 3] + v[:, 4])
    x_ref = 1 / (5 + Is[0].full() + Is[1].full() + Is[2].full()
                 + (Is[0] + Is[1]).full() + (Is[1] + Is[2]).full())

    y = tntt.interpolate.function_interpolate(func, xs, 1e-8, method=method)
    assert err_rel(y.full(), x_ref) < 1e-7

    # a single mode: the function still gets one column per argument (it used to get the first argument only)
    line = tntt.meshgrid([tn.linspace(0, 1, 7, dtype=tn.float64)])[0]
    y = tntt.interpolate.function_interpolate(lambda v: v[:, 0] + v[:, 1], [line, 2 * line], method=method)
    assert err_rel(y.full(), 3 * line.full()) < 1e-14


@pytest.mark.parametrize("method", ["dmrg", "amen"])
def test_function_interpolate_univariate(method):
    """
    Test the cross interpolation method for function approximation.
    """
    N = [20] * 4
    Is = tntt.meshgrid([tn.arange(0, n, dtype=tn.float64) for n in N])
    x_ref = 1 / (2 + Is[0].full() + Is[1].full() + Is[2].full() + Is[3].full() + 4)
    x = tntt.TT(x_ref)

    y = tntt.interpolate.function_interpolate(lambda x: tn.log(x), x, eps=1e-7, method=method)

    assert err_rel(y.full(), tn.log(x_ref)) < 1e-6


@pytest.mark.parametrize("method", ["dmrg", "amen"])
def test_function_interpolate_zero_multivariable(method):
    """
    Cross interpolation should handle exactly zero functions for both engines.
    """
    N = [5, 4, 3]
    Is = tntt.meshgrid([tn.arange(0, n, dtype=tn.float64) for n in N])
    func = lambda v: tn.zeros(v.shape[0], dtype=tn.float64)

    y = tntt.interpolate.function_interpolate(func, Is, eps=1e-8, nswp=5, method=method)

    assert y.N == N
    assert y.norm() < 1e-12


@pytest.mark.parametrize("method", ["dmrg", "amen"])
def test_function_interpolate_constant_multivariable(method):
    """
    Constant functions are rank-one edge cases for cross interpolation.
    """
    N = [5, 4, 3]
    Is = tntt.meshgrid([tn.arange(0, n, dtype=tn.float64) for n in N])
    func = lambda v: tn.full((v.shape[0],), 2.5, dtype=tn.float64)
    ref = 2.5 * tn.ones(N, dtype=tn.float64)

    y = tntt.interpolate.function_interpolate(func, Is, eps=1e-8, nswp=5, method=method)

    assert err_rel(y.full(), ref) < 1e-10


@pytest.mark.parametrize("method", ['dmrg', 'amen'])
@pytest.mark.parametrize("stop_after", [1, 2])
def test_function_interpolate_callback(method, stop_after, capsys):
    tn.manual_seed(4)
    xs = tntt.meshgrid([tn.linspace(0, 1, n, dtype=tn.float64) for n in [4, 5, 6]])
    calls = []

    def callback(x, sweep, error):
        calls.append((x.clone(), sweep, error))
        if len(calls) == stop_after:
            return False

    y = tntt.interpolate.function_interpolate(
        lambda v: 1 + v.sum(dim=1), xs, start_tens=tntt.ones([4, 5, 6]),
        nswp=5, method=method, verbose=True, callback=callback)

    assert [sweep for _, sweep, _ in calls] == list(range(stop_after))
    assert all(isinstance(error, float) and np.isfinite(error) for _, _, error in calls)
    assert err_rel(y.full(), 1 + sum(x.full() for x in xs)) < 1e-12
    assert err_rel(y.full(), calls[-1][0].full()) < 1e-12
    assert 'Callback requested an early stop.' in capsys.readouterr().out


@pytest.mark.parametrize("method", ['dmrg', 'amen'])
def test_function_interpolate_uses_the_start(method):
    """
    The initial approximation is used: starting from the answer, the first sweep already finds nothing to change.
    The DMRG version used to record its initial pivots with the mode index and the pivot number swapped, so its
    first sweep sampled at unrelated entries and moved the approximation by 15%.
    """
    N = [12, 10, 14, 11]
    xs = tntt.meshgrid([tn.linspace(0, 1, n, dtype=tn.float64) for n in N])
    ref = 1 / (2 + sum(x.full() for x in xs))
    start = tntt.TT(ref, eps=1e-13)
    start_cores = [c.clone() for c in start.cores]
    changes = []

    y = tntt.interpolate.function_interpolate(
        lambda v: 1 / (2 + v.sum(1)), xs, eps=1e-8, start_tens=start, method=method,
        callback=lambda tt, sweep, change: changes.append(change))

    assert changes[0] < 1e-8
    assert err_rel(y.full(), ref) < 1e-7
    assert all(tn.equal(c, c0) for c, c0 in zip(start.cores, start_cores))  # the start is left unchanged

    # start='peak': rank 1 at the largest of 400 random entries, which are counted and come from the generator
    calls = []
    bump = lambda v: (calls.append(v.shape[0]), tn.exp(-((v - 0.7) ** 2).sum(1) / 0.05))[1]
    z = tntt.TT.interpolate(bump, xs, method=method, eps=1e-8, start='peak', generator=tn.Generator().manual_seed(0))
    assert calls[0] == 400
    assert err_rel(z.full(), tn.exp(-sum((x.full() - 0.7) ** 2 for x in xs) / 0.05)) < 1e-6


# ---------------------------------------------------------------------------------------------------
# TT.interpolate: the general entry point, with hooks and samplers
# ---------------------------------------------------------------------------------------------------
METHODS = ['dmrg', 'amen']


def same_tt(a, b):
    return a.R == b.R and all(tn.equal(ca, cb) for ca, cb in zip(a.cores, b.cores))


def inverse_sum(shift):
    return lambda v: 1 / (shift + v.sum(1))


class Recorder(tntt.interpolate.Hook):
    """Records every event of a run."""

    def __init__(self):
        self.events = []

    def on_start(self, state):
        self.events.append(('start', state.method, state.n_evals))

    def before_step(self, state):
        self.events.append(('before', state.sweep, state.direction, state.sites, state.step_cost, state.closing))

    def on_block(self, state, block, values):
        assert tuple(values.shape) == block.shape and block.size == values.numel()
        self.events.append(('block', block.kind, block.sites, block.shape))

    def after_step(self, state):
        self.events.append(('after', state.sites, state.step_change, max(state.ranks)))

    def after_sweep(self, state):
        self.events.append(('sweep', state.sweep, state.change, state.converged, state.closing, list(state.ranks)))

    def on_finish(self, state):
        self.events.append(('finish', state.status, state.n_evals))
        self.result = state.tt()

    def of(self, kind):
        return [event for event in self.events if event[0] == kind]


class Counted:
    """Counts the evaluations of a function."""

    def __init__(self, function):
        self.function = function
        self.n = 0

    def __call__(self, values):
        self.n += values.shape[0]
        return self.function(values)


@pytest.mark.parametrize("method", METHODS)
def test_tt_interpolate_runs_the_older_functions(method):
    """
    Without rounding, `TT.interpolate` returns exactly what `function_interpolate` and `dmrg_cross` return:
    they are the same implementation.
    """
    N = [9, 8, 7, 6]
    xs = tntt.meshgrid([tn.linspace(0, 1, n, dtype=tn.float64) for n in N])
    x1 = (xs[0] + xs[1] + xs[2] + xs[3]).round(1e-14)
    index_function = lambda I: 1 / (2 + tn.sum(I, 1).to(dtype=tn.float64))

    for function, x in [(inverse_sum(2), xs), (lambda t: tn.exp(-t), x1)]:
        tn.manual_seed(3)
        old = tntt.interpolate.function_interpolate(function, x, eps=1e-8, method=method)
        tn.manual_seed(3)
        new = tntt.TT.interpolate(function, x, eps=1e-8, method=method, round=False)
        assert same_tt(old, new)

    if method == 'dmrg':
        tn.manual_seed(3)
        old = tntt.interpolate.dmrg_cross(index_function, N, eps=1e-8, nswp=20)
        tn.manual_seed(3)
        new = tntt.TT.interpolate(index_function, shape=N, eps=1e-8, round=False)
        assert same_tt(old, new)


@pytest.mark.parametrize("method", METHODS)
def test_tt_interpolate_rounds_the_result(method):
    """
    The result is rounded by default: a rank one function comes back with rank one (DMRG leaves its enrichment
    in the ranks otherwise), and `rmax` holds for the returned tensor.
    """
    N = [12] * 4
    xs = tntt.meshgrid([tn.linspace(-3, 3, n, dtype=tn.float64) for n in N])
    gauss = lambda v: tn.exp(-0.5 * (v**2).sum(1))
    ref = tn.exp(-0.5 * sum(x.full()**2 for x in xs))

    y = tntt.TT.interpolate(gauss, xs, eps=1e-8, method=method)
    assert y.R == [1, 1, 1, 1, 1]
    assert err_rel(y.full(), ref) < 1e-10
    if method == 'dmrg':
        assert max(tntt.TT.interpolate(gauss, xs, eps=1e-8, method=method, round=False).R) > 1

    # a function of higher rank: the rounding accuracy can be chosen and rmax is respected
    function = inverse_sum(13)
    ref = 1 / (13 + sum(x.full() for x in xs))
    fine = tntt.TT.interpolate(function, xs, eps=1e-9, method=method)
    coarse = tntt.TT.interpolate(function, xs, eps=1e-9, method=method, round=1e-3)
    capped = tntt.TT.interpolate(function, xs, eps=1e-9, method=method, rmax=3, nswp=4)
    raw = tntt.TT.interpolate(function, xs, eps=1e-9, method=method, rmax=3, nswp=4, round=False)
    assert err_rel(fine.full(), ref) < 1e-8
    assert max(coarse.R) < max(fine.R) and err_rel(coarse.full(), ref) < 1e-2
    assert max(capped.R) <= 3 < max(raw.R)


@pytest.mark.parametrize("method", METHODS)
def test_tt_interpolate_rank_cap(method):
    """
    `rmax` limits the truncation only, the enrichment is added on top of it. `rank_cap` is a hard limit: neither
    the ranks during the run nor the sampled blocks exceed it, also when the start has larger ranks.
    """
    N = [10] * 4
    xs = tntt.meshgrid([tn.linspace(0, 1, n, dtype=tn.float64) for n in N])
    ref = 1 / (1 + sum(x.full() for x in xs))
    cap = 3

    soft, hard, warm = Recorder(), Recorder(), Recorder()
    tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-10, method=method, rmax=cap, nswp=3, hooks=soft)
    y = tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-10, method=method, rank_cap=cap, nswp=3, hooks=hard)
    tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-10, method=method, rank_cap=cap, nswp=3, hooks=warm,
                        start=tntt.randn(N, [1, 6, 6, 6, 1]))

    assert max(event[3] for event in soft.of('after')) > cap
    for recorder in [hard, warm]:
        assert max(event[3] for event in recorder.of('after')) <= cap
        assert all(shape[0] <= cap and shape[-1] <= cap for _, _, _, shape in recorder.of('block'))
    assert max(y.R) <= cap
    assert err_rel(y.full(), ref) < 1e-2  # a rank 3 approximation of a function of higher rank

    # the cap may be the exact rank of the function
    y = tntt.TT.interpolate(lambda v: 1 + v.sum(1), xs, method=method, rank_cap=2)
    assert y.R == [1, 2, 2, 2, 1]
    assert err_rel(y.full(), 1 + sum(x.full() for x in xs)) < 1e-12

    # one limit per rank, for both limits (a list rmax used to raise in the DMRG version)
    limits = [1, 2, 3, 2, 1]

    class PerBond(tntt.interpolate.Hook):
        def after_step(self, state):
            assert all(r <= limit for r, limit in zip(state.ranks, limits))

    y = tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-10, method=method, rank_cap=limits, nswp=3, hooks=PerBond())
    assert all(r <= limit for r, limit in zip(y.R, limits))
    y = tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-10, method=method, rmax=limits, nswp=3)
    assert all(r <= limit for r, limit in zip(y.R, limits))
    with pytest.raises(ValueError, match='at least 1'):
        tntt.TT.interpolate(inverse_sum(1), xs, method=method, rank_cap=[1, 2, 0, 2, 1])


@pytest.mark.parametrize("method", METHODS)
def test_tt_interpolate_index_function(method):
    """
    With `shape` the function receives the multi-indices. A single mode is evaluated in full.
    """
    N = [9, 8, 7, 6]
    Is = tntt.meshgrid([tn.arange(0, n, dtype=tn.float64) for n in N])
    ref = 1 / (2 + sum(I.full() for I in Is))

    y = tntt.TT.interpolate(lambda I: 1 / (2 + tn.sum(I, 1).to(dtype=tn.float64)), shape=N, eps=1e-9, method=method)
    assert y.N == N
    assert err_rel(y.full(), ref) < 1e-8

    # called entry by entry with the indices as arguments
    y = tntt.TT.interpolate(lambda i, j, k: 1 / (2 + i + j + k).to(tn.float64), shape=[5, 4, 3], eps=1e-9,
                            method=method, vectorized=False)
    Is = tntt.meshgrid([tn.arange(0, n, dtype=tn.float64) for n in [5, 4, 3]])
    assert err_rel(y.full(), 1 / (2 + sum(I.full() for I in Is))) < 1e-8

    recorder = Recorder()
    y = tntt.TT.interpolate(lambda I: (I[:, 0] + 1.0)**2, shape=[7], method=method, hooks=recorder)
    assert y.N == [7] and tn.equal(y.full(), (tn.arange(7, dtype=tn.float64) + 1)**2)
    assert [event[0] for event in recorder.events] == ['start', 'block', 'finish']
    assert recorder.events[-1] == ('finish', 'converged', 7)

    xs = tntt.meshgrid([tn.linspace(0, 1, 7, dtype=tn.float64)])
    y = tntt.TT.interpolate(lambda v: 2 * v[:, 0], xs, method=method)
    assert tn.equal(y.full(), 2 * xs[0].full())


def test_tt_interpolate_checks_the_arguments():
    xs = tntt.meshgrid([tn.linspace(0, 1, n, dtype=tn.float64) for n in [4, 5, 6]])
    function = lambda v: v.sum(1)

    class OnlyTwoSites(tntt.interpolate.Hook):
        methods = ('dmrg',)

    with pytest.raises(ValueError, match='Exactly one'):
        tntt.TT.interpolate(function)
    with pytest.raises(ValueError, match='Exactly one'):
        tntt.TT.interpolate(function, xs, shape=[4, 5, 6])
    with pytest.raises(ValueError, match="'dmrg' or 'amen'"):
        tntt.TT.interpolate(function, xs, method='als')
    with pytest.raises(ValueError, match='at least 1'):
        tntt.TT.interpolate(function, xs, method='amen', kick=0)
    with pytest.raises(ValueError, match='same shape'):
        tntt.TT.interpolate(function, [xs[0], tntt.ones([4, 5, 7])])
    with pytest.raises(ValueError, match='non-empty list'):
        tntt.TT.interpolate(function, [])
    with pytest.raises(ValueError, match='shape'):
        tntt.TT.interpolate(function, xs, start=tntt.ones([4, 5, 7]))
    with pytest.raises(ValueError, match="'peak'"):
        tntt.TT.interpolate(function, xs, start='max')
    with pytest.raises(ValueError, match='round'):
        tntt.TT.interpolate(function, xs, round=-1.0)
    with pytest.raises(ValueError, match="OnlyTwoSites does not work with the method 'amen'"):
        tntt.TT.interpolate(function, xs, method='amen', hooks=OnlyTwoSites())
    with pytest.raises(ValueError, match='one value for every point'):
        tntt.TT.interpolate(lambda v: v.sum(), xs)
    tntt.TT.interpolate(function, xs, hooks=OnlyTwoSites())  # a single hook needs no list


@pytest.mark.parametrize("method", METHODS)
def test_hooks_event_sequence(method):
    """
    The contract of the events, the same for both methods: `on_start`, then for every step `before_step`, the
    blocks of the step and `after_step`, `after_sweep` after every sweep and `on_finish` at the end.
    """
    N = [3, 4, 5]
    xs = tntt.meshgrid([tn.linspace(0, 1, n, dtype=tn.float64) for n in N])
    counted = Counted(lambda v: 1 + v.sum(1))
    recorder = Recorder()

    y = tntt.TT.interpolate(counted, xs, method=method, hooks=[recorder])

    kinds = [event[0] for event in recorder.events]
    assert kinds[0] == 'start' and kinds[-1] == 'finish' and kinds.count('start') == kinds.count('finish') == 1
    assert recorder.events[0] == ('start', method, 0)

    # every step: before, its blocks, after. The cost announced before the step is the size of its blocks.
    position, sweep, n_sites = 1, 0, 2 if method == 'dmrg' else 1
    while kinds[position] != 'finish':
        if kinds[position] == 'sweep':
            assert recorder.events[position][1] == sweep
            sweep += 1
            position += 1
            continue
        _, step_sweep, direction, sites, cost, closing = recorder.events[position]
        assert kinds[position] == 'before' and step_sweep == sweep and direction in ('lr', 'rl')
        assert len(sites) == n_sites and all(b == a + 1 for a, b in zip(sites, sites[1:]))
        position += 1
        blocks = []
        while kinds[position] == 'block':
            blocks.append(recorder.events[position])
            position += 1
        assert kinds[position] == 'after' and recorder.events[position][1] == sites
        assert all(block_sites == sites for _, _, block_sites, _ in blocks)
        assert cost == sum(int(np.prod(shape)) for _, _, _, shape in blocks)
        block_kinds = [kind for _, kind, _, _ in blocks]
        if method == 'dmrg':
            assert block_kinds == ['solution'] and not closing and recorder.events[position][2] is not None
        elif direction == 'rl':
            assert block_kinds == ([] if step_sweep == 0 or closing else ['residual'])
            assert recorder.events[position][2] is None
        elif closing:
            assert block_kinds == ['solution']
        else:
            assert block_kinds == ['solution', 'residual'] + (['enrichment'] if sites[0] < len(N) - 1 else [])
        position += 1

    # the sweeps: the change falls below eps, AMEn then adds its closing sweep
    sweeps = recorder.of('sweep')
    assert [event[1] for event in sweeps] == list(range(len(sweeps)))
    assert [event[3] for event in sweeps].index(True) == (len(sweeps) - 1 if method == 'dmrg' else len(sweeps) - 2)
    assert [event[4] for event in sweeps] == [False] * (len(sweeps) - 1) + [method == 'amen']
    assert all(event[2] >= 1e-9 for event in sweeps[:(-1 if method == 'dmrg' else -2)])

    # all the evaluations go through the blocks, and the state at the end is the result
    assert recorder.events[-1] == ('finish', 'converged', counted.n)
    assert counted.n == sum(int(np.prod(shape)) for _, _, _, shape in recorder.of('block'))
    assert same_tt(recorder.result, y)
    assert err_rel(y.full(), 1 + sum(x.full() for x in xs)) < 1e-12


@pytest.mark.parametrize("method", METHODS)
def test_hooks_do_not_change_the_run(method):
    """
    Hooks that only observe leave the run as it is. `Validate` draws its entries from its own random generator,
    so it only adds its evaluations.
    """
    N = [8, 7, 6, 5]
    xs = tntt.meshgrid([tn.linspace(0, 1, n, dtype=tn.float64) for n in N])
    ref = 1 / (1 + sum(x.full() for x in xs))
    plain, observed = Counted(inverse_sum(1)), Counted(inverse_sum(1))
    recorder, check = Recorder(), tntt.interpolate.Validate(n_points=200)

    tn.manual_seed(5)
    y_plain = tntt.TT.interpolate(plain, xs, eps=1e-8, method=method)
    tn.manual_seed(5)
    y_observed = tntt.TT.interpolate(observed, xs, eps=1e-8, method=method,
                                     hooks=[tntt.interpolate.Hook(), recorder, check])

    assert same_tt(y_plain, y_observed)
    assert observed.n == plain.n + 200 and check.n_evals == 200

    # the measured error is the error on the entries of the hook, here close to the error over the whole tensor
    assert len(check.history) == len(recorder.of('sweep')) > 0
    assert check.indices.shape == (200, 4) and check.error < 1e-7
    assert abs(check.error - check.measure(y_plain)) == 0
    assert 0.1 < check.error / err_rel(y_plain.full(), ref) < 10


@pytest.mark.parametrize("method", METHODS)
def test_hook_on_block_replaces_values(method):
    """
    `on_block` can replace the values of a block or change them in place, the hooks are chained in the given
    order. The values are ordered like `block.indices()`, so a hook can evaluate another function at the entries
    of the block (what a hook that changes the coordinates does).
    """
    N = [6, 5, 4]
    grids = [tn.linspace(0, 1, n, dtype=tn.float64) for n in N]
    xs = tntt.meshgrid(grids)
    ref = 1 + sum(x.full() for x in xs)

    class Scale(tntt.interpolate.Hook):
        def on_block(self, state, block, values):
            return 2 * values

    class Shift(tntt.interpolate.Hook):
        def on_block(self, state, block, values):
            return values + 1

    class Wrong(tntt.interpolate.Hook):
        def on_block(self, state, block, values):
            return values.reshape(-1)

    class InPlace(tntt.interpolate.Hook):
        def on_block(self, state, block, values):
            values.mul_(2)

    class OtherFunction(tntt.interpolate.Hook):
        def on_block(self, state, block, values):
            I = block.indices()
            return tn.exp(-sum(grids[k][I[:, k]] for k in range(len(N)))).reshape(block.shape)

    class NoisyEnrichment(tntt.interpolate.Hook):
        """Changes only the blocks that guide the enrichment of AMEn (DMRG has none)."""

        def __init__(self):
            self.generator = tn.Generator().manual_seed(0)
            self.kinds = set()

        def on_block(self, state, block, values):
            self.kinds.add(block.kind)
            if block.kind != 'solution':
                return tn.randn(block.shape, dtype=values.dtype, generator=self.generator)

    function = lambda v: 1 + v.sum(1)
    y = tntt.TT.interpolate(function, xs, method=method, hooks=[Scale(), Shift()])
    assert err_rel(y.full(), 2 * ref + 1) < 1e-12
    y = tntt.TT.interpolate(function, xs, method=method, hooks=[Shift(), Scale()])
    assert err_rel(y.full(), 2 * (ref + 1)) < 1e-12
    y = tntt.TT.interpolate(function, xs, method=method, hooks=InPlace())
    assert err_rel(y.full(), 2 * ref) < 1e-12
    y = tntt.TT.interpolate(function, xs, eps=1e-10, method=method, hooks=OtherFunction())
    assert err_rel(y.full(), tn.exp(-sum(x.full() for x in xs))) < 1e-10

    # the residual and enrichment blocks only choose new directions: noise there still gives the function
    noise = NoisyEnrichment()
    y = tntt.TT.interpolate(function, xs, method=method, hooks=noise)
    assert noise.kinds == ({'solution'} if method == 'dmrg' else {'solution', 'residual', 'enrichment'})
    assert err_rel(y.full(), ref) < 1e-12
    with pytest.raises(ValueError, match='Wrong has to return a tensor of shape'):
        tntt.TT.interpolate(function, xs, method=method, hooks=Wrong())


@pytest.mark.parametrize("method", METHODS)
def test_hooks_stop_and_keep_going(method):
    """
    `state.stop()` ends the run: in `before_step` before the evaluations of the step are spent. `keep_going()`
    overrules the convergence test, the number of sweeps stays limited.
    """
    N = [10] * 4
    xs = tntt.meshgrid([tn.linspace(0, 1, n, dtype=tn.float64) for n in N])
    ref = 1 / (1 + sum(x.full() for x in xs))
    budget = 3000

    class Budget(tntt.interpolate.Hook):
        def before_step(self, state):
            if state.n_evals + state.step_cost > budget:
                state.stop('budget')

        def on_finish(self, state):
            self.status, self.reason = state.status, state.stop_reason

    class StopAfterFirstSweep(tntt.interpolate.Hook):
        def after_sweep(self, state):
            state.keep_going()  # stop() takes precedence
            state.stop()

    class KeepGoing(tntt.interpolate.Hook):
        def after_sweep(self, state):
            state.keep_going()

    class StopAtStart(tntt.interpolate.Hook):
        def on_start(self, state):
            state.stop('start')

    class StopInSecondBlock(tntt.interpolate.Hook):
        blocks = 0

        def on_block(self, state, block, values):
            self.blocks += 1
            if self.blocks == 2:
                state.stop('block')

    class StopInSecondSweep(tntt.interpolate.Hook):
        def after_step(self, state):
            if state.sweep == 1:
                state.stop('step')

    class KeepGoingInClosingSweep(tntt.interpolate.Hook):
        def after_sweep(self, state):
            if state.closing:
                state.keep_going()

    counted, limit = Counted(inverse_sum(1)), Budget()
    y = tntt.TT.interpolate(counted, xs, eps=1e-10, method=method, hooks=limit)
    assert 0 < counted.n <= budget
    assert (limit.status, limit.reason) == ('stopped', 'budget')
    assert y.N == N and tn.isfinite(y.full()).all()

    recorder = Recorder()
    tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-10, method=method, hooks=[StopAfterFirstSweep(), recorder])
    assert len(recorder.of('sweep')) == 1 and recorder.events[-1][1] == 'stopped'

    converged, forced = Recorder(), Recorder()
    y = tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-6, method=method, nswp=12, hooks=converged)
    assert converged.events[-1][1] == 'converged' and len(converged.of('sweep')) < 12
    y_forced = tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-6, method=method, nswp=12, hooks=[KeepGoing(), forced])
    assert forced.events[-1][1] == 'max_sweeps' and len(forced.of('sweep')) == 12
    assert not any(event[4] for event in forced.of('sweep'))  # AMEn never got to its closing sweep
    assert err_rel(y.full(), ref) < 1e-5 and err_rel(y_forced.full(), ref) < 1e-5

    # in the closing sweep of AMEn keep_going() changes nothing: the run has converged
    recorder = Recorder()
    tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-6, method=method, hooks=[KeepGoingInClosingSweep(), recorder])
    assert recorder.events[-1][1] == 'converged'
    assert [event[4] for event in recorder.of('sweep')][-1] == (method == 'amen')

    # stop() in on_start: no step and no evaluation, the start comes back
    start = tntt.randn(N, [1, 3, 3, 3, 1])
    counted, recorder = Counted(inverse_sum(1)), Recorder()
    y = tntt.TT.interpolate(counted, xs, method=method, start=start, round=False, hooks=[StopAtStart(), recorder])
    assert counted.n == 0 and [event[0] for event in recorder.events] == ['start', 'finish']
    assert recorder.events[-1][1] == 'stopped' and err_rel(y.full(), start.full()) < 1e-12

    # stop() in on_block or after_step: the step is finished, no further step starts
    recorder = Recorder()
    tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-12, method=method, hooks=[StopInSecondBlock(), recorder])
    second_block = [i for i, event in enumerate(recorder.events) if event[0] == 'block'][1]
    assert [event[0] for event in recorder.events[second_block:]][-2:] == ['after', 'finish']
    assert 'before' not in [event[0] for event in recorder.events[second_block:]]
    recorder = Recorder()
    tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-12, method=method, hooks=[StopInSecondSweep(), recorder])
    assert [event[1] for event in recorder.of('before')].count(1) == 1
    assert [event[0] for event in recorder.events][-2:] == ['after', 'finish']
    assert recorder.events[-1][1] == 'stopped'


@pytest.mark.parametrize("method", METHODS)
def test_hooks_change_the_settings(method):
    """A hook can change the settings in on_start and during the run, mistyped names are rejected."""
    N = [8, 7, 6, 5]
    xs = tntt.meshgrid([tn.linspace(0, 1, n, dtype=tn.float64) for n in N])

    class Coarse(tntt.interpolate.Hook):
        def on_start(self, state):
            state.settings.eps = 1e-3
            state.settings.kick = 3

    class OneSweep(tntt.interpolate.Hook):
        def after_sweep(self, state):
            state.settings.nswp = 1

    class Typo(tntt.interpolate.Hook):
        def on_start(self, state):
            state.settings.esp = 1e-3

    class AfterFirstSweep(tntt.interpolate.Hook):
        """Sets a setting after the first sweep."""

        def __init__(self, name, value):
            self.name, self.value = name, value

        def after_sweep(self, state):
            if state.sweep == 0:
                setattr(state.settings, self.name, self.value)

    class ResidualShapes(tntt.interpolate.Hook):
        def __init__(self):
            self.shapes = {}

        def on_block(self, state, block, values):
            if block.kind == 'residual':
                self.shapes.setdefault(state.sweep, []).append(block.shape)

    tn.manual_seed(1)
    direct = tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-3, kick=3, method=method, round=False)
    tn.manual_seed(1)
    hooked = tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-12, method=method, round=False, hooks=Coarse())
    assert same_tt(direct, hooked)

    recorder = Recorder()
    tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-12, method=method, hooks=[OneSweep(), recorder])
    assert len(recorder.of('sweep')) == 1 and recorder.events[-1][1] == 'max_sweeps'

    with pytest.raises(AttributeError):
        tntt.TT.interpolate(inverse_sum(1), xs, method=method, hooks=Typo())

    # rank limits set after the first sweep hold from the next sweep on (rmax with the enrichment on top)
    for name, bound in [('rank_cap', 3), ('rmax', 3 + 2)]:
        recorder = Recorder()
        y = tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-12, method=method, nswp=4, round=False,
                                hooks=[AfterFirstSweep(name, 3), recorder])
        ranks = [event[5] for event in recorder.of('sweep')]
        assert len(ranks) == 4 and max(ranks[0]) > 3
        assert all(max(r) <= bound for r in ranks[1:]) and max(y.R) <= bound

    # a looser eps after the first sweep: smaller ranks, and the final rounding uses it as well
    tight = tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-12, method=method)
    loose = tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-12, method=method, hooks=AfterFirstSweep('eps', 1e-3))
    ref = 1 / (1 + sum(x.full() for x in xs))
    assert max(loose.R) < max(tight.R) and err_rel(tight.full(), ref) < 1e-10 < err_rel(loose.full(), ref) < 1e-2

    # the enrichment size changed after the first sweep
    if method == 'dmrg':
        ranks = []
        for kick in [0, 4]:
            recorder = Recorder()
            tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-12, method=method, nswp=2, round=False,
                                hooks=[AfterFirstSweep('kick', kick), recorder])
            ranks.append(recorder.of('sweep')[1][5])
        # larger ranks except where the mode sizes already give the full rank
        assert all(r0 <= r4 for r0, r4 in zip(ranks[0], ranks[1])) and sum(ranks[0]) < sum(ranks[1])
    else:
        # the residual rank of AMEn can be lowered (not raised): from the third sweep on the residual has rank 1
        shapes = ResidualShapes()
        tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-12, method=method, nswp=4, kick=3,
                            hooks=[AfterFirstSweep('kick', 1), shapes])
        assert max(max(shape[0], shape[-1]) for shape in shapes.shapes[0]) == 3
        assert all(shape[0] == shape[-1] == 1 for sweep in [2, 3] for shape in shapes.shapes[sweep])

    # settings the method cannot run with are rejected, also when a hook sets them (kick2 is used by AMEn only;
    # the AMEn skeleton calls the enrichment rank kickrank)
    invalid = [('rank_cap', 0), ('rmax', 0), ('kick', 0 if method == 'amen' else -1)] + [('kick2', -1)] * (method == 'amen')
    for name, value in invalid:
        with pytest.raises(ValueError, match='`%s(rank)?` has to be at least' % name):
            tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-12, method=method, hooks=AfterFirstSweep(name, value))


@pytest.mark.parametrize("method", METHODS)
def test_sampler_fills_the_blocks(method):
    """
    A sampler decides how a block is filled. Evaluating the block in two parts gives the same run, and a sampler
    that knows the structure of the function needs fewer evaluations.
    """
    N = [8, 7, 6, 5]
    xs = tntt.meshgrid([tn.linspace(0, 1, n, dtype=tn.float64) for n in N])
    ref = 1 + sum(x.full() for x in xs)
    function = lambda v: 1 + v.sum(1)

    class InTwoParts(tntt.interpolate.Sampler):
        def sample(self, state, block):
            half = block.size // 2
            first = block.evaluate(tn.arange(half))
            second = block.evaluate(tn.arange(half, block.size))
            assert tn.equal(block.indices(tn.arange(half)), block.indices()[:half])
            return tn.cat((first, second)).reshape(block.shape)

    class Additive(tntt.interpolate.Sampler):
        """For f(i) = g(i_left) + h(i_free, i_right): one slice of the block and one column give all of it."""

        def sample(self, state, block):
            n_left, n_rest = block.shape[0], block.size // block.shape[0]
            first_slice = block.evaluate(tn.arange(n_rest))
            first_column = block.evaluate(tn.arange(n_left) * n_rest)
            values = first_slice[None, :] + (first_column - first_slice[0])[:, None]
            return values.reshape(block.shape)

        def cost(self, state, block):
            return block.size // block.shape[0] + block.shape[0]

    class Wrong(tntt.interpolate.Sampler):
        def sample(self, state, block):
            return block.evaluate().reshape(-1)

    full, parts, additive = Counted(function), Counted(function), Counted(function)
    recorder = Recorder()
    tn.manual_seed(2)
    y_full = tntt.TT.interpolate(full, xs, method=method)
    tn.manual_seed(2)
    y_parts = tntt.TT.interpolate(parts, xs, method=method, sampler=InTwoParts())
    tn.manual_seed(2)
    y_additive = tntt.TT.interpolate(additive, xs, method=method, sampler=Additive(), hooks=recorder)

    assert same_tt(y_full, y_parts) and parts.n == full.n
    assert err_rel(y_additive.full(), ref) < 1e-12
    assert additive.n < full.n / 2
    # the cost announced before every step comes from the sampler
    assert sum(event[4] for event in recorder.of('before')) == additive.n == recorder.events[-1][2]

    with pytest.raises(ValueError, match='Wrong has to return a tensor of shape'):
        tntt.TT.interpolate(function, xs, method=method, sampler=Wrong())


@pytest.mark.parametrize("method", METHODS)
def test_validate_hook_steers_the_run(method):
    """
    With a tolerance `Validate` ends the run as soon as the error on its entries is below it, and keeps it going
    while the error is above it although the method considers itself converged.
    """
    N = [10] * 4
    xs = tntt.meshgrid([tn.linspace(0, 1, n, dtype=tn.float64) for n in N])
    ref = 1 / (1 + sum(x.full() for x in xs))

    plain = Recorder()
    tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-10, method=method, hooks=plain)

    early, check = Recorder(), tntt.interpolate.Validate(n_points=300, tol=1e-3)
    y = tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-10, method=method, hooks=[check, early])
    assert early.events[-1][1] == 'stopped' and len(early.of('sweep')) < len(plain.of('sweep'))
    assert check.history[-1] <= 1e-3 and all(error > 1e-3 for error in check.history[:-1])
    assert len(check.history) == len(early.of('sweep'))
    assert check.error < 1e-2 and err_rel(y.full(), ref) < 1e-2

    # a tolerance that cannot be reached: the run goes on until the sweeps are used up
    late, check = Recorder(), tntt.interpolate.Validate(n_points=300, tol=1e-30)
    tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-6, method=method, nswp=9, hooks=[check, late])
    assert late.events[-1][1] == 'max_sweeps' and len(late.of('sweep')) == 9 == len(check.history)

    # chosen entries instead of random ones
    indices = tn.tensor([[0, 0, 0, 0], [9, 9, 9, 9], [1, 2, 3, 4]])
    check = tntt.interpolate.Validate(indices=indices)
    y = tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-10, method=method, hooks=check)
    assert check.n_evals == 3 and tn.equal(check.indices, indices)
    assert abs(check.error - err_rel(y.full()[tuple(indices.T)], ref[tuple(indices.T)])) < 1e-15


@pytest.mark.parametrize("method", METHODS)
def test_tt_interpolate_generator(method):
    """
    With a generator the run draws its random numbers from it: it is reproducible and leaves the global random
    stream alone.
    """
    N = [8, 7, 6, 5]
    xs = tntt.meshgrid([tn.linspace(0, 1, n, dtype=tn.float64) for n in N])
    ref = 1 / (1 + sum(x.full() for x in xs))
    run = lambda seed: tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-8, method=method, kick2=1, round=False,
                                           generator=tn.Generator().manual_seed(seed))

    tn.manual_seed(0)
    expected = tn.rand(3)
    tn.manual_seed(0)
    first = run(7)
    assert tn.equal(tn.rand(3), expected)
    second, other = run(7), run(8)

    assert same_tt(first, second)
    assert not same_tt(first, other)
    assert err_rel(first.full(), ref) < 1e-7 and err_rel(other.full(), ref) < 1e-7


@pytest.mark.skipif(not tn.cuda.is_available(), reason="CUDA device is not available.")
@pytest.mark.parametrize("method", METHODS)
def test_tt_interpolate_cuda(method):
    """The run, the hooks and a generator on the CPU work for tensors on the GPU."""
    N = [6, 5, 4, 5]
    xs = tntt.meshgrid([tn.linspace(0, 1, n, dtype=tn.float64, device="cuda") for n in N])
    ref = 1 / (1 + sum(x.full() for x in xs))
    recorder, check = Recorder(), tntt.interpolate.Validate(n_points=100, tol=1e-12)

    y = tntt.TT.interpolate(inverse_sum(1), xs, eps=1e-8, method=method, rank_cap=6, hooks=[recorder, check],
                            generator=tn.Generator().manual_seed(0))
    assert y.is_cuda() and check.indices.is_cuda and max(y.R) <= 6
    assert (tn.linalg.norm(y.full() - ref) / tn.linalg.norm(ref)).item() < 1e-6

    y = tntt.TT.interpolate(lambda I: 1 / (2 + tn.sum(I, 1).to(dtype=tn.float64)), shape=N, eps=1e-8, method=method,
                            device="cuda")
    Is = tntt.meshgrid([tn.arange(0, n, dtype=tn.float64, device="cuda") for n in N])
    ref = 1 / (2 + sum(I.full() for I in Is))
    assert y.is_cuda() and (tn.linalg.norm(y.full() - ref) / tn.linalg.norm(ref)).item() < 1e-7
    with pytest.raises(ValueError, match='only used together with `shape`'):
        tntt.TT.interpolate(inverse_sum(1), xs, device="cpu")
