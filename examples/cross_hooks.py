r"""
# Observing and steering the cross interpolation with hooks

`torchtt.TT.interpolate()` builds a TT approximation of a tensor from a part of its entries (cross interpolation, see the [cross interpolation notebook](cross_interpolation.ipynb)).
A run of it can be observed and steered with hooks.
A hook is an object derived from `torchtt.interpolate.Hook` that overrides some of the following events:

| Event | When it is called |
|---|---|
| `on_start(state)` | Once, before the first sweep. |
| `before_step(state)` | Before every step. `state.step_cost` is the number of evaluations the step will ask for. |
| `on_block(state, block, values)` | For every block of function values. It may return other values to use. |
| `after_step(state)` | After every step. |
| `after_sweep(state)` | After every sweep. `state.change` is the largest relative change of the approximation during the sweep. |
| `on_finish(state)` | Once at the end. |

The `state` (`torchtt.interpolate.State`) gives the position of the run, the current approximation, the number of function evaluations so far and the settings.
A hook can change the settings (`state.settings`), end the run (`state.stop()`) or continue it although it has converged (`state.keep_going()`).
How the values of a block are obtained is decided by a sampler (`torchtt.interpolate.Sampler`).
"""

#%% Imports
import math
import torch as tn
import torchtt as tntt
import matplotlib.pyplot as plt

#%% Test problem
# The tensor samples the function
# $$ f(\mathbf{x}) = \frac{1}{1+\|\mathbf{x}\|^2} + 2 \exp\left(-\frac{\|\mathbf{x}-\mathbf{c}\|^2}{2\sigma^2}\right), \qquad \mathbf{c} = (1.5, \dots, 1.5), \quad \sigma = 0.15, $$
# on a uniform grid of $[-2,2]^6$ with 32 points per variable, which has $32^6 \approx 10^9$ entries.
# Besides a smooth part, $f$ has a narrow peak away from the centre: in every variable it covers only a few grid points.
# A method that never evaluates an entry near the peak cannot know it exists.
#
# The function receives the multi-indices of the entries as the rows of an integer matrix.
# The cross methods use random numbers (initial approximation, enrichment); taking them from a seeded generator makes the runs reproducible.
d, n = 6, 32
N = [n] * d
grid = tn.linspace(-2, 2, n, dtype=tn.float64)

def f(I):
    x = grid[I]
    return 1 / (1 + (x**2).sum(1)) + 2 * tn.exp(-((x - 1.5)**2).sum(1) / (2 * 0.15**2))

rng = lambda seed=0: tn.Generator().manual_seed(seed)

#%% Watching a run
# The following hook prints the state of the run after every sweep: the TT rank, the largest relative change of the approximation during the sweep and the number of function evaluations so far.
# At the end it prints the rank of the returned tensor.
# This rank is lower than the ranks during the iterations: `TT.interpolate()` rounds the result to the accuracy `eps` (`round=True` is the default), which needs no further evaluations.
class Monitor(tntt.interpolate.Hook):
    def on_start(self, state):
        print('Method %s, tensor of shape %s' % (state.method, state.N))

    def after_sweep(self, state):
        print('Sweep %d: rank %s, change %.1e, %d evaluations' % (state.sweep, state.ranks, state.change, state.n_evals))

    def on_finish(self, state):
        print('Finished (%s), the result has the rank %s' % (state.status, state.tt().R))

y = tntt.TT.interpolate(f, shape=N, method='dmrg', eps=1e-6, hooks=Monitor(), generator=rng())

#%% The change is not the error
# Both methods stop when the change during a sweep falls below `eps`.
# This shows that the iteration has settled, which is not the same as a small error.
# The hook `torchtt.interpolate.Validate` computes the function at a fixed set of random entries once (these evaluations are counted) and measures the relative error of the approximation on them after every sweep.
# The hook `Report` prints the change and the measured error side by side.
# It is listed after the `Validate` hook, so it sees the error of the sweep that just ended.
#
# The two numbers can disagree in both directions, and both cases occur here:
# * DMRG reaches a small error while the change of the sweep is still above `eps`, so it runs one more sweep than the error requires.
# * AMEn stops with a small change but a large error: it has not evaluated entries near the peak, and its approximation stops changing without it.
class Report(tntt.interpolate.Hook):
    def __init__(self, check):
        self.check = check

    def after_sweep(self, state):
        print('Sweep %2d: change %.1e, error %.1e, %d evaluations' % (state.sweep, state.change, self.check.error, state.n_evals))

for method in ['dmrg', 'amen']:
    print('Method', method)
    check = tntt.interpolate.Validate(n_points=4000)
    y = tntt.TT.interpolate(f, shape=N, method=method, eps=1e-6, hooks=[check, Report(check)], generator=rng())

#%%
# With a tolerance, `Validate` takes over the stopping test: the run ends as soon as the measured error is below the tolerance, and it continues as long as the error is above it, even if the method has converged.
# DMRG therefore saves its last sweep, and AMEn keeps sweeping until it finds the peak (at most `nswp` sweeps).
#
# The error of the returned tensor is somewhat larger than the last measured one, because the result is rounded to the accuracy `eps` at the end.
# `Validate` can only see what its entries see: a feature that none of them touches is invisible to it as well.
for method in ['dmrg', 'amen']:
    print('Method', method)
    check = tntt.interpolate.Validate(n_points=4000, tol=1e-6)
    y = tntt.TT.interpolate(f, shape=N, method=method, eps=1e-6, nswp=30, hooks=[check, Report(check)], generator=rng())
    print('Error of the result: %.1e' % check.error)

#%% An evaluation budget
# When every evaluation is expensive, for example a simulation, the number of evaluations is limited.
# `before_step()` knows how many evaluations the next step will ask for (`state.step_cost`), so a hook can end the run before the budget is exceeded.
# The result is the approximation at that point.
#
# Each method runs with several budgets, together with `Validate(tol=1e-6)`, which keeps it going until the error is reached; the evaluations of `Validate` count towards the budget.
# With a small budget the run ends before the peak is found, and the error stays large.
# Once the budget suffices to find the peak, the error drops sharply; larger budgets do not help further, since the run then ends at the tolerance.
# The steps of AMEn are cheaper than those of DMRG (blocks with one free mode instead of two), so AMEn makes more steps with the same budget.
class Budget(tntt.interpolate.Hook):
    def __init__(self, limit):
        self.limit = limit

    def before_step(self, state):
        if state.n_evals + state.step_cost > self.limit:
            state.stop('budget')

    def on_finish(self, state):
        self.used = state.n_evals
        self.exhausted = state.stop_reason == 'budget'

budgets = [5e4, 1e5, 2e5, 5e5, 1e6, 2e6]
plt.figure(figsize=(7, 4))
for method in ['dmrg', 'amen']:
    used, errors = [], []
    for limit in budgets:
        check, budget = tntt.interpolate.Validate(n_points=4000, tol=1e-6), Budget(limit)
        y = tntt.TT.interpolate(f, shape=N, method=method, eps=1e-6, nswp=30, hooks=[check, budget], generator=rng())
        used.append(budget.used)
        errors.append(check.error)
        print('%s, budget %7d: %s after %7d evaluations, error %.1e' % (
            method, limit, 'budget exhausted' if budget.exhausted else 'tolerance reached', budget.used, check.error))
    plt.loglog(used, errors, 'o-', label=method)
plt.xlabel('function evaluations')
plt.ylabel('relative error')
plt.legend()
plt.show()

#%% Changing settings during the run
# A hook can change `state.settings`: `eps`, `nswp`, `rmax`, `rank_cap`, `kick` and `kick2`.
# The methods take the settings over before every step and at the end of every sweep, so a change acts from the next step on.
# This section uses that to help AMEn find the peak when more sweeps alone do not.
#
# **How AMEn looks for what it is missing.**
# Besides the approximation, AMEn keeps a TT of low rank (the rank is `kick`) that approximates the residual, the difference between the function and the current approximation.
# The residual has pivots of its own, chosen from its cores, and every step evaluates the function at them.
# The dominant directions of the residual are added to the core of the approximation (the enrichment), so the following steps can place pivots of the approximation where the residual is large.
# If no pivot of the residual is near the peak, the residual does not see the peak either: the pivots of the approximation do not move there, and the error stays the same from sweep to sweep.
# `kick2` (0 by default) appends that many random columns to the cores of the residual before its pivots are chosen.
# The random directions move some of the pivots of the residual to entries it would not choose otherwise, and these entries are evaluated in the next steps.
# When one of them lies near the peak, the residual is large there, and the enrichment carries the peak into the approximation.
#
# **What the hooks do.**
# All runs use `Validate(tol=1e-6)`, so they continue until the error is reached or 30 sweeps are done.
# * `Explore` looks at the errors that `Validate` has measured (`check.history`) after every sweep.
#   If the error of the last sweep is larger than half of the one before, the error has stalled, and the hook sets `state.settings.kick2 = 4`.
#   The value is kept for the rest of the run, so the random directions are added in every step from the next sweep on.
#   The hook is listed after `Validate`, so it sees the error of the sweep that just ended.
# * `Result` stores the number of sweeps and evaluations at the end of the run.
#
# Five runs with different random numbers are done without and with `Explore`.
# Without it, some runs reach the 30 sweeps without finding the peak.
# With it, the runs that stall find the peak a few sweeps after the random directions are switched on.
# The error may also stall for a while in runs that would find the peak anyway, so the hook switches on there as well; these runs then need more evaluations, since every residual block is larger.
class Explore(tntt.interpolate.Hook):
    def __init__(self, check, extra=4):
        self.check = check
        self.extra = extra

    def after_sweep(self, state):
        history = self.check.history
        if len(history) >= 2 and history[-1] > 0.5 * history[-2]:
            state.settings.kick2 = self.extra

class Result(tntt.interpolate.Hook):
    def on_finish(self, state):
        self.sweeps = state.sweep + 1
        self.n_evals = state.n_evals

for explore in [False, True]:
    print('With the hook' if explore else 'Without the hook')
    for seed in range(5):
        check, result = tntt.interpolate.Validate(n_points=4000, tol=1e-6), Result()
        hooks = [check, Explore(check)] if explore else [check]
        y = tntt.TT.interpolate(f, shape=N, method='amen', eps=1e-6, nswp=30, hooks=hooks + [result], generator=rng(seed))
        print('  run %d: %2d sweeps, %6d evaluations, error %.1e' % (seed, result.sweeps, result.n_evals, check.error))

#%% The evaluated entries of a small tensor
# For a tensor with $16^4 = 65536$ entries all evaluations can be shown at once.
# It samples a function of the same form as above in 4 variables, with 16 grid points per variable and a wider peak ($\sigma = 0.3$).
# The images show the tensor as a matrix (an unfolding) with the rows indexed by $(i_1, i_2)$ and the columns by $(i_3, i_4)$.
# The TT rank between the second and the third mode is the rank of this matrix.
#
# `on_block()` receives every block together with its values, and `block.indices()` gives the multi-indices of its entries in the same order.
# The hook `RecordBlocks` stores the entries of every block together with the sweep and the modes of the step.
# (If `on_block()` returned a tensor, the method would use it instead of `values`.)
#
# The first figure shows $f$ and, in black, the entries each method has evaluated.
# For a tensor this small both methods evaluate a sizable part of the entries, DMRG (blocks with two free modes) much more than AMEn, and some entries several times.
# Cross interpolation pays off for large tensors, where the evaluated entries are a tiny fraction of all of them.
n_small = 16
grid_small = tn.linspace(-2, 2, n_small, dtype=tn.float64)

def f_small(I):
    x = grid_small[I]
    return 1 / (1 + (x**2).sum(1)) + 2 * tn.exp(-((x - 1.5)**2).sum(1) / (2 * 0.3**2))

# the row and the column of the entries in the unfolding
def unfolding_position(I):
    return I[:, 0] * n_small + I[:, 1], I[:, 2] * n_small + I[:, 3]

class RecordBlocks(tntt.interpolate.Hook):
    def __init__(self):
        self.blocks = []

    def on_block(self, state, block, values):
        self.blocks.append((state.sweep, block.sites, block.indices()))

def evaluated(blocks):
    mask = tn.zeros(n_small**2, n_small**2)
    for sweep, sites, I in blocks:
        mask[unfolding_position(I)] = 1
    return mask

all_entries = tn.cartesian_prod(*[tn.arange(n_small)] * 4)
F = f_small(all_entries).reshape(n_small**2, n_small**2)

records = {}
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(F, interpolation='nearest')
axes[0].set_title('$f$')
for ax, method in zip(axes[1:], ['dmrg', 'amen']):
    records[method] = RecordBlocks()
    y = tntt.TT.interpolate(f_small, shape=[n_small] * 4, method=method, eps=1e-6, hooks=records[method], generator=rng())
    mask = evaluated(records[method].blocks)
    n_evals = sum(I.shape[0] for sweep, sites, I in records[method].blocks)
    ax.imshow(mask, cmap='Greys', interpolation='nearest')
    ax.set_title('%s: %d evaluations, %d%% of the entries' % (method, n_evals, round(100 * float(mask.mean()))))
for ax in axes:
    ax.set_xlabel('$(i_3, i_4)$')
    ax.set_ylabel('$(i_1, i_2)$')
plt.show()

#%%
# The structure becomes visible when the steps are shown separately.
# For a matrix, cross interpolation evaluates some whole rows and columns, which form a cross, and builds the matrix from them.
# The next figure shows the entries evaluated by each of the three steps of the second DMRG sweep:
# * The step on the first two modes evaluates whole columns of the unfolding: all values of $(i_1, i_2)$ for the pivots of $(i_3, i_4)$.
# * The step on the last two modes evaluates whole rows: all values of $(i_3, i_4)$ for the pivots of $(i_1, i_2)$.
#   Together with the columns they form the cross.
# * The step on the middle modes evaluates the entries where the rows with $i_1$ among the pivots of the first mode meet the columns with $i_4$ among the pivots of the last mode.
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, step in zip(axes, [(0, 1), (1, 2), (2, 3)]):
    mask = evaluated([block for block in records['dmrg'].blocks if block[0] == 1 and block[1] == step])
    ax.imshow(mask, cmap='Greys', interpolation='nearest')
    ax.set_title('modes %d and %d' % (step[0] + 1, step[1] + 1))
    ax.set_xlabel('$(i_3, i_4)$')
    ax.set_ylabel('$(i_1, i_2)$')
plt.show()

#%% A sampler with a cache
# Both methods evaluate some entries more than once: consecutive blocks overlap, and blocks whose pivots have not changed are visited again in the next sweep.
# A sampler decides how a block is filled.
# The default one evaluates every entry; the one below evaluates only the entries it has not seen before (`block.evaluate(entries)`) and takes the others from a cache.
# Its `cost()` counts only the new entries, so `state.step_cost` and a budget hook stay exact.
#
# Each method runs once without and once with the cache.
# The cache saves a noticeable part of the evaluations of both methods, and the results are identical, since the cached values are the same numbers.
class CachedSampler(tntt.interpolate.Sampler):
    def __init__(self, N):
        # the position of an entry in the flattened tensor is its key
        self.strides = tn.tensor([math.prod(N[k+1:]) for k in range(len(N))], dtype=tn.int64)
        self.cache = {}

    def keys(self, block):
        return (block.indices() * self.strides).sum(1).tolist()

    def cost(self, state, block):
        return sum(key not in self.cache for key in self.keys(block))

    def sample(self, state, block):
        keys = self.keys(block)
        new = [i for i, key in enumerate(keys) if key not in self.cache]
        if new:
            values = block.evaluate(tn.tensor(new))
            self.cache.update(zip([keys[i] for i in new], values.tolist()))
        return tn.tensor([self.cache[key] for key in keys], dtype=tn.float64).reshape(block.shape)

for method in ['dmrg', 'amen']:
    plain, cached = Result(), Result()
    y_plain = tntt.TT.interpolate(f, shape=N, method=method, eps=1e-6, hooks=plain, generator=rng())
    y_cached = tntt.TT.interpolate(f, shape=N, method=method, eps=1e-6, hooks=cached, sampler=CachedSampler(N), generator=rng())
    same = all(tn.equal(a, b) for a, b in zip(y_plain.cores, y_cached.cores))
    print('%s: %d evaluations without the cache, %d with it, same result: %s' % (method, plain.n_evals, cached.n_evals, same))
