r"""
# Interpolation of densities in a frame of shears

`torchtt.functional.TTFunction` represents a function of $d$ variables as $f(x) = g(T(x))$.
$g$ is a basis expansion whose coefficients are a TT, and $T$ is a chain of shears that maps the original coordinates $x$ to the frame $z$ in which the coefficients are stored.
`TTFunction.interpolate()` computes $g$ with the cross interpolation of `torchtt.TT.interpolate()`, and the hook `torchtt.functional.ShearSearch` changes the frame during the run (see the documentation of `torchtt.functional`).
A frame in which the function separates has low TT ranks, so the cross interpolation needs fewer evaluations of the function.

This notebook tests the search on five manufactured probability densities in 6 variables:

| Density | What a frame of shears can do |
|---|---|
| a chain of bananas | everything: the bananas are shears of a normal with polynomials the search uses |
| an S-shaped chain | little: the S is a shear, but not with a polynomial |
| a C with a point in the middle | part of it: the two components need different frames |
| a spherical shell | nothing: no frame separates it |
| Neal's funnel | nothing: the width, not the position, of some variables depends on another one |

Every density is the image of a standard normal under an explicit map, so exact samples and the exact normalization are available.
For every density, the search followed by an interpolation in the found frame is compared with a direct interpolation in the original coordinates.
The whole notebook runs for several minutes on a CPU, most of it in the searches.
"""

#%% Imports
import math
import time
import torch as tn
import torchtt as tntt
from torchtt.functional import BSplineBasis, TTFunction, ShearSearch
import matplotlib.pyplot as plt

#%% The comparison
# The bases are cubic B-splines with 60 knots on a box per variable.
# The boxes hold all but a negligible part of the mass (the part of the samples outside the box is printed).
#
# `compare()` computes three approximations with the same bases:
# * **direct AMEn**: `TTFunction.interpolate(density, basis, method='amen', eps=1e-4)` in the original coordinates.
# * **search**: a DMRG run at rank 2 (`rank_cap=2`) with the hook `ShearSearch`.
#   At every pair of neighbouring variables the hook looks for a map that lowers the rank of the block: rotations, linear shears and nonlinear lower and upper shears $(u, v) \mapsto (u, v + m(u))$ and $(u, v) \mapsto (u + m(v), v)$ with $m(t) = c_1 t + c_2 (t^2 - 1) + c_3 (t^3 - 3t)$.
#   The same four families are allowed for all densities.
#   The run starts at the largest of some random grid points (`start='peak'`), since the densities are small on most of the grid.
# * **AMEn in the frame**: `TTFunction.interpolate()` with `eps=1e-4` and the chain found by the search (`transform=search_run.transform`).
#
# The evaluations of the density are counted in all runs.
# For the search they include the blocks the hook evaluates again to confirm a map.
# The hook chooses a map from the basis expansion of the block, without evaluations; this optimization takes most of the time of the search, and it does not depend on the cost of the density.
#
# The error is the relative $L^2$ error at $10^4$ exact samples, so it is weighted with the density itself (at uniform points of the box almost all values would be tails).
# The integral of the approximation should be 1, up to the mass outside the box.
# The accuracy `eps` is matched to the accuracy of the bases: a smaller `eps` does not lower the error, which the bases limit, but makes the interpolation in the found frame resolve the small errors of the found maps as rank.
d = 6
rng = lambda seed=0: tn.Generator().manual_seed(seed)

def log_normal(t):
    return -0.5 * t**2 - 0.5 * math.log(2 * math.pi)

class Counted:
    """The density, counting the points it is evaluated at."""
    def __init__(self, density):
        self.density = density
        self.n = 0

    def __call__(self, x):
        self.n += x.shape[0]
        return self.density(x)

def compare(density, sample, boxes, knots=60, eps=1e-4):
    basis = [BSplineBasis(tn.linspace(lo, hi, knots, dtype=tn.float64), deg=3) for lo, hi in boxes]
    counted = Counted(density)
    result = {}

    tme = time.time()
    result['direct'] = TTFunction.interpolate(counted, basis, method='amen', eps=eps, generator=rng())
    result['time direct'], result['evals direct'], counted.n = time.time() - tme, counted.n, 0

    tme = time.time()
    search = ShearSearch(families=('rot', 'lin', 'lshear', 'ushear'))
    search_run = TTFunction.interpolate(counted, basis, method='dmrg', eps=1e-3, rank_cap=2, nswp=8, hooks=search,
                                        start='peak', generator=rng())
    result['time search'], result['evals search'], counted.n = time.time() - tme, counted.n, 0

    tme = time.time()
    result['frame'] = TTFunction.interpolate(counted, basis, transform=search_run.transform, method='amen', eps=eps,
                                             generator=rng())
    result['time frame'], result['evals frame'] = time.time() - tme, counted.n
    result['search'] = search

    x = sample(10000, rng(1))
    exact = density(x)
    outside = tn.zeros(x.shape[0], dtype=tn.bool)
    for k, (lo, hi) in enumerate(boxes):
        outside |= (x[:, k] < lo) | (x[:, k] > hi)
    print('Part of the samples outside the box: %.1e' % outside.double().mean())
    print('%-24s %18s %9s %9s %9s   %s' % ('', 'evaluations', 'time [s]', 'error', 'integral', 'ranks'))
    runs = [('direct', 'direct AMEn', '%d' % result['evals direct'], result['time direct']),
            ('frame', 'search + AMEn in frame', '%d + %d' % (result['evals search'], result['evals frame']),
             result['time search'] + result['time frame'])]
    for name, label, evals, tme in runs:
        f = result[name]
        result['error ' + name] = float(tn.linalg.norm(f(x).detach() - exact) / tn.linalg.norm(exact))
        print('%-24s %18s %9.1f %9.1e %9.5f   %s' % (label, evals, tme, result['error ' + name], f.integrate(), f.R))
    print('Maps found by the search (sweep, direction, pair, family, parameters, ranks before and after):')
    for entry in search.log:
        print('    %d %s (x%d, x%d) %-6s (%s) %s' % (entry['sweep'], entry['direction'], entry['bond'] + 1, entry['bond'] + 2,
                                             entry['family'], ', '.join('%.4f' % c for c in entry['params']), entry['ranks']))
    if not search.log:
        print('    none, %d proposed maps rejected' % search.rejected)
    return result

#%% Slices
# `plot_slices()` shows the density and the approximations on surfaces on which two variables $(x_k, x_l)$ change.
# The other variables are given by a function `points(u, v)` of the two: fixed values, or, for the chains, the most likely value of every variable given the previous one, so that the surface follows the ridge of the density and shows the shape of the pair.
# The panels are, from left to right:
# 1. The density, with the lines of the found frame: the curves on which $z_k$ or $z_l$ is constant.
#    Without a frame they are the straight lines of the grid; a shear bends them along the density.
# 2. The approximation computed in the frame.
# 3. The density in the frame, $g(z) = f(T^{-1}(z))$, on the plane of $(z_k, z_l)$ through the frame point of the maximum of the first panel.
#    If the frame separates the density, its level lines are aligned with the axes.
# 4. and 5. The errors of the direct approximation and of the one in the frame, with the same colour scale.
#
# Where the surface leaves the box of some variable, the panels of the approximations are left blank (the direct approximation is zero outside the box).
def plot_slices(density, result, slices, boxes, n=150):
    direct, frame = result['direct'], result['frame']
    fig, axes = plt.subplots(len(slices), 5, figsize=(22, 4.2 * len(slices)), squeeze=False)
    for row, (k, l, points) in zip(axes, slices):
        U, V = tn.meshgrid(tn.linspace(*boxes[k], n, dtype=tn.float64), tn.linspace(*boxes[l], n, dtype=tn.float64), indexing='ij')
        x = points(U.reshape(-1), V.reshape(-1))
        exact = density(x)
        z = frame.to_frame(x[exact.argmax()][None]).detach().repeat(n * n, 1)
        z[:, k], z[:, l] = U.reshape(-1), V.reshape(-1)
        outside = tn.zeros(n * n, dtype=tn.bool)
        for j, (lo, hi) in enumerate(boxes):
            outside |= (x[:, j] < lo) | (x[:, j] > hi)
        approximation = frame(x).detach()
        error_direct = (direct(x).detach() - exact).abs()
        error_frame = (approximation - exact).abs()
        top = max(float(error_direct[~outside].max()), float(error_frame[~outside].max()))
        for image in (approximation, error_direct, error_frame):
            image[outside] = float('nan')
        images = [(exact, 'density and lines of the frame', 'viridis', None),
                  (approximation, 'approximation in the frame', 'viridis', None),
                  (density(frame.from_frame(z).detach()), 'density in the frame', 'viridis', None),
                  (error_direct, 'error of direct AMEn', 'magma', top),
                  (error_frame, 'error in the frame', 'magma', top)]
        for i, (ax, (image, title, cmap, vmax)) in enumerate(zip(row, images)):
            ax.imshow(image.reshape(n, n).T, origin='lower', extent=[*boxes[k], *boxes[l]], aspect='auto', cmap=cmap, vmin=0, vmax=vmax)
            ax.set_title(title)
            letter = 'z' if i == 2 else 'x'
            ax.set_xlabel('$%s_%d$' % (letter, k + 1))
            ax.set_ylabel('$%s_%d$' % (letter, l + 1))
        lines = frame.to_frame(x).detach()
        for j in (k, l):
            row[0].contour(U, V, lines[:, j].reshape(n, n), levels=14, colors='w', linewidths=0.5, linestyles='solid')
    plt.tight_layout()
    plt.show()

def chain_points(h):
    """Points with x1 = u, x2 = v and the others on the ridge x_{k+1} = h(x_k)."""
    def points(u, v):
        x = tn.zeros(u.shape[0], d, dtype=tn.float64)
        x[:, 0], x[:, 1] = u, v
        for k in range(1, d - 1):
            x[:, k + 1] = h(x[:, k])
        return x
    return points

results = {}

#%% A chain of bananas
# The first variable is normal, and every further one is a normal pulled along a parabola of the previous one:
# $$ x_1 = y_1, \qquad x_{k+1} = b\,(x_k^2 - 1) + s\, y_{k+1}, \qquad b = 0.3, \quad s = 0.4, $$
# with $y$ standard normal.
# Every pair of neighbours $(x_k, x_{k+1})$ is a banana.
# The density is
# $$ f(x) = \varphi(x_1) \prod_{k=1}^{5} \frac{1}{s} \varphi\left(\frac{x_{k+1} - b(x_k^2 - 1)}{s}\right), $$
# with $\varphi$ the standard normal density.
# The tails of the chain grow quickly (a large $x_k$ gives a much larger $x_{k+1}$), which limits $b$ for a box of moderate size.
#
# The lower shears $z_{k+1} = x_{k+1} - b(x_k^2 - 1)$ map the density to a product of normal densities, which has TT rank 1.
# Each of them is a nonlinear lower shear with $m(t) = b(t^2 - 1)$, so the search should find $c = (0, b, 0)$ on every pair.
# The search accepts lower shears in the right-to-left half sweeps, from the last pair to the first.
# Appended in this order, each shear uses the variable $x_k$ before the next one changes it, and the chain is exactly the map above.
#
# Direct AMEn needs ranks above 10.
# In the found frame the ranks should be 1, and the search together with the interpolation in the frame should need fewer evaluations than direct AMEn.
b, s = 0.3, 0.4

def banana(x):
    out = log_normal(x[:, 0])
    for k in range(d - 1):
        out = out + log_normal((x[:, k + 1] - b * (x[:, k]**2 - 1)) / s) - math.log(s)
    return tn.exp(out)

def sample_banana(n, generator):
    y = tn.randn(n, d, dtype=tn.float64, generator=generator)
    x = y.clone()
    for k in range(d - 1):
        x[:, k + 1] = b * (x[:, k]**2 - 1) + s * y[:, k + 1]
    return x

boxes = [(-4, 4)] + [(-2, 5)] * (d - 1)
results['banana chain'] = compare(banana, sample_banana, boxes)

#%%
# The parameters of the maps the search found, against the ones of the shears that make the density a product.
# (The search reports the map $\Phi$ applied to the block; the chain stores its inverse, with the opposite parameters.)
for entry in results['banana chain']['search'].log:
    print('pair (x%d, x%d): %-6s c = (%8.5f, %8.5f, %8.5f), expected (0, %.1f, 0)' % (
        entry['bond'] + 1, entry['bond'] + 2, entry['family'], *entry['params'], b))

#%%
# On the plane of $(x_1, x_2)$, with the other variables on the ridge, the slice is the banana of the first pair.
# The lines of the frame follow the parabolas, and in the frame the density is a product of normal densities.
plot_slices(banana, results['banana chain'], [(0, 1, chain_points(lambda t: b * (t**2 - 1)))], boxes)

#%% An S-shaped chain
# Every variable after the first is a normal pulled along an S of the previous one:
# $$ x_1 = y_1, \qquad x_{k+1} = a \tanh(c\, x_k) + s\, y_{k+1}, \qquad a = 1.2, \quad c = 1, \quad s = 0.4. $$
# The lower shears $z_{k+1} = x_{k+1} - a \tanh(c x_k)$ would map the density to a product, but $\tanh$ is not a polynomial.
# The search can only approximate it with a cubic $m$, which follows the middle of the S but goes on growing where the S is flat.
#
# The search decides on the blocks of its rank-2 run, which see only a part of the density.
# It accepts maps that lower the rank of these blocks but distort the rest of the density, and the accurate interpolation in the frame has to resolve the distortions with rank.
# Its ranks are higher than the direct ones on some bonds, and it needs several times the evaluations of direct AMEn.
a, c, s_s = 1.2, 1.0, 0.4

def s_chain(x):
    out = log_normal(x[:, 0])
    for k in range(d - 1):
        out = out + log_normal((x[:, k + 1] - a * tn.tanh(c * x[:, k])) / s_s) - math.log(s_s)
    return tn.exp(out)

def sample_s_chain(n, generator):
    y = tn.randn(n, d, dtype=tn.float64, generator=generator)
    x = y.clone()
    for k in range(d - 1):
        x[:, k + 1] = a * tn.tanh(c * x[:, k]) + s_s * y[:, k + 1]
    return x

boxes = [(-3.5, 3.5)] + [(-3, 3)] * (d - 1)
results['S chain'] = compare(s_chain, sample_s_chain, boxes)

#%%
# On the plane of $(x_1, x_2)$, with the other variables on the ridge, the slice is the S of the first pair.
plot_slices(s_chain, results['S chain'], [(0, 1, chain_points(lambda t: a * tn.tanh(c * t)))], boxes)

#%% A C with a point in the middle
# On the plane of $(x_1, x_2)$ the density is a mixture: with weight $0.75$ a banana bent into a C that opens to the right, and with weight $0.25$ a round normal density inside the C,
# $$ \text{C:} \quad x_2 = \sigma y_2, \quad x_1 = \kappa x_2^2 - c_0 + s\, y_1, \qquad \text{point:} \quad (x_1, x_2) = (p, 0) + \sigma_p (y_1, y_2), $$
# with $\sigma = 0.9$, $\kappa = 0.6$, $c_0 = 1$, $s = 0.25$, $p = 0.3$, $\sigma_p = 0.3$.
# The other variables are a correlated normal chain that starts at $x_2$, the same for both components:
# $$ x_{k+1} = \rho\, x_k + \sqrt{1 - \rho^2}\, y_{k+1}, \qquad k = 2, \dots, 5, \qquad \rho = 0.5. $$
#
# The linear lower shears $z_{k+1} = x_{k+1} - \rho x_k$ make the chain a product, so the search should find $c_1 = \rho$ on the pairs from $(x_2, x_3)$ on.
# The C alone would become a product with the upper shear $z_1 = x_1 - \kappa (x_2^2 - 1)$ (a constant shift does not change the ranks), i.e. $c = (0, \kappa, 0)$.
# The same shear bends the point into an arc, so no frame separates both components: in the found frame the rank of the first pair stays above 1, the others drop to 1.
w, kappa, c0, s_c, sigma, p, sigma_p, rho = 0.75, 0.6, 1.0, 0.25, 0.9, 0.3, 0.3, 0.5
q = math.sqrt(1 - rho**2)

def c_point(x):
    c = log_normal(x[:, 1] / sigma) - math.log(sigma) + log_normal((x[:, 0] - kappa * x[:, 1]**2 + c0) / s_c) - math.log(s_c)
    point = log_normal((x[:, 0] - p) / sigma_p) + log_normal(x[:, 1] / sigma_p) - 2 * math.log(sigma_p)
    out = tn.log(w * tn.exp(c) + (1 - w) * tn.exp(point))
    for k in range(1, d - 1):
        out = out + log_normal((x[:, k + 1] - rho * x[:, k]) / q) - math.log(q)
    return tn.exp(out)

def sample_c_point(n, generator):
    y = tn.randn(n, d, dtype=tn.float64, generator=generator)
    in_c = tn.rand(n, dtype=tn.float64, generator=generator) < w
    x = tn.empty_like(y)
    x[:, 1] = tn.where(in_c, sigma * y[:, 1], sigma_p * y[:, 1])
    x[:, 0] = tn.where(in_c, kappa * x[:, 1]**2 - c0 + s_c * y[:, 0], p + sigma_p * y[:, 0])
    for k in range(1, d - 1):
        x[:, k + 1] = rho * x[:, k] + q * y[:, k + 1]
    return x

boxes = [(-2, 4), (-3, 3)] + [(-3.5, 3.5)] * (d - 2)
results['C with a point'] = compare(c_point, sample_c_point, boxes)

#%%
# The slices of the first two pairs, with the following variables on the ridge of the chain ($x_{k+1} = \rho x_k$); on the second one $x_1$ is on the ridge of the C.
# On the plane of $(x_1, x_2)$ the lines of the frame follow the C, and in the frame the C is straight while the point becomes slightly curved.
# On the plane of $(x_2, x_3)$ the density is a tilted ellipse, and the lines of the frame are tilted with it.
def c_points_23(u, v):
    x = tn.zeros(u.shape[0], d, dtype=tn.float64)
    x[:, 0], x[:, 1], x[:, 2] = kappa * u**2 - c0, u, v
    for k in range(2, d - 1):
        x[:, k + 1] = rho * x[:, k]
    return x

plot_slices(c_point, results['C with a point'], [(0, 1, chain_points(lambda t: rho * t)), (1, 2, c_points_23)], boxes)

#%% A spherical shell
# The density depends only on the distance from the origin:
# $$ f(x) = \frac{1}{Z} \exp\left(-\frac{(\|x\| - R)^2}{2\sigma^2}\right), \qquad R = 3, \quad \sigma = 0.4. $$
# The normalization $Z$ is an integral over the radius, and a sample is a uniform direction times a radius drawn from its density $\propto r^5 \exp(-(r-R)^2 / (2\sigma^2))$, both computed on a fine grid of radii.
#
# A rotation does not change the density, and on every plane through the origin it is a ring, a closed curve that no shear straightens.
# The search should therefore find no map, and the interpolation in the frame is the direct one: the evaluations of the search are spent for nothing.
R, sigma_r = 3.0, 0.4
radii = tn.linspace(0, R + 10 * sigma_r, 20001, dtype=tn.float64)
radial = radii**(d - 1) * tn.exp(-0.5 * ((radii - R) / sigma_r)**2)
cdf = tn.cat([tn.zeros(1, dtype=tn.float64), tn.cumsum((radial[1:] + radial[:-1]) / 2 * (radii[1] - radii[0]), 0)])
Z = 2 * math.pi**(d / 2) / math.gamma(d / 2) * cdf[-1]

def shell(x):
    return tn.exp(-0.5 * ((tn.linalg.norm(x, dim=1) - R) / sigma_r)**2) / Z

def sample_shell(n, generator):
    y = tn.randn(n, d, dtype=tn.float64, generator=generator)
    u = tn.rand(n, dtype=tn.float64, generator=generator) * cdf[-1]
    i = tn.searchsorted(cdf, u).clamp(1, len(radii) - 1)
    r = radii[i - 1] + (u - cdf[i - 1]) / (cdf[i] - cdf[i - 1]) * (radii[i] - radii[i - 1])
    return y / tn.linalg.norm(y, dim=1, keepdim=True) * r[:, None]

def plane_points(u, v):
    """Points with x1 = u, x2 = v and the other variables 0."""
    x = tn.zeros(u.shape[0], d, dtype=tn.float64)
    x[:, 0], x[:, 1] = u, v
    return x

boxes = [(-4, 4)] * d
results['spherical shell'] = compare(shell, sample_shell, boxes)

#%%
# The slice is the plane of $(x_1, x_2)$ through the origin.
plot_slices(shell, results['spherical shell'], [(0, 1, plane_points)], boxes)

#%% Neal's funnel
# The first variable $v$ is normal, and the width of the others depends on it:
# $$ x_1 = v = y_1, \qquad x_k = e^{\alpha v}\, y_k, \quad k = 2, \dots, 6, \qquad \alpha = 0.3. $$
# The density is
# $$ f(x) = \varphi(v) \prod_{k=2}^{6} e^{-\alpha v} \varphi\left(e^{-\alpha v} x_k\right). $$
# A shear only moves points, $x_k \mapsto x_k + m(v)$, and cannot change a width, which needs a map that changes volumes.
# Besides, $v$ is coupled to every other variable, not only to its neighbour.
# The search should find no map that lowers the ranks.
alpha = 0.3

def funnel(x):
    scale = alpha * x[:, 0]
    return tn.exp(log_normal(x[:, 0]) + (log_normal(x[:, 1:] * tn.exp(-scale)[:, None]) - scale[:, None]).sum(1))

def sample_funnel(n, generator):
    y = tn.randn(n, d, dtype=tn.float64, generator=generator)
    return tn.cat([y[:, :1], tn.exp(alpha * y[:, :1]) * y[:, 1:]], 1)

boxes = [(-4, 4)] + [(-5, 5)] * (d - 1)
results['funnel'] = compare(funnel, sample_funnel, boxes)

#%%
# The slice is the plane of $(x_1, x_2)$ through the origin; the fixed variables make the neck of the funnel brighter.
plot_slices(funnel, results['funnel'], [(0, 1, plane_points)], boxes)

#%% Summary
# The first figure shows the TT ranks of every bond, the second one the evaluations of the density.
# * Where the density is a shear of a separable one with the polynomials of the search (the bananas, the chain of the C), the frame lowers the ranks and the evaluations.
#   Where only a part of the density is (the C and the point), the rank of that pair stays higher.
# * Where the density is a shear, but not with such a polynomial (the S chain), the found maps raise the ranks, and the search does more harm than good.
# * Where no shear helps (the shell, the funnel), the search spends its own evaluations and leaves the ranks as they are.
names = list(results)
fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 3.5), sharey=True)
bonds = tn.arange(1, d).numpy()
for ax, name in zip(axes, names):
    ax.bar(bonds - 0.2, results[name]['direct'].R[1:-1], width=0.4, label='direct AMEn')
    ax.bar(bonds + 0.2, results[name]['frame'].R[1:-1], width=0.4, label='in the frame')
    ax.set_title(name)
    ax.set_xlabel('bond')
axes[0].set_ylabel('TT rank')
axes[0].legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 3.5))
positions = tn.arange(len(names)).numpy()
plt.bar(positions - 0.2, [results[name]['evals direct'] for name in names], width=0.4, label='direct AMEn')
plt.bar(positions + 0.2, [results[name]['evals search'] for name in names], width=0.4, label='search')
plt.bar(positions + 0.2, [results[name]['evals frame'] for name in names], width=0.4,
        bottom=[results[name]['evals search'] for name in names], label='AMEn in the frame')
plt.xticks(positions, names)
plt.ylabel('evaluations of the density')
plt.legend()
plt.show()
