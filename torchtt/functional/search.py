"""
A hook that finds a frame of shears while the cross interpolation samples the function.

"""
import math
import numpy as np
import torch as tn
from scipy.optimize import minimize, minimize_scalar
from torchtt._cross import Hook
from .transforms import PlaneShear, plane_rotation

__all__ = ['ShearSearch']

# the half sweeps in which a family may change the frame. The shears are appended at the end of the chain, so the
# lower shears of a chain have to be found right to left and the upper ones left to right.
_FAMILIES = {'rot': ('lr', 'rl'), 'lin': ('rl',), 'lshear': ('rl',), 'ushear': ('lr',)}


def _eps_rank(s, eps):
    """Smallest rank r with ``norm(s[r:]) <= eps * norm(s)`` (singular values over the last dimension)."""
    tail = tn.sqrt(tn.flip(tn.cumsum(tn.flip(s * s, [-1]), -1), [-1]))
    tail = tn.cat((tail, tail.new_zeros(1)))
    return max(1, int(tn.argmax((tail <= eps * tail[0]).to(tn.int64)).item()))


def _entropy(s):
    """Entropy of the normalized squared singular values (over the last dimension)."""
    s2 = s * s
    p = s2 / s2.sum(-1, keepdim=True).clamp_min(1e-300)
    return -(p * tn.log(p.clamp_min(1e-300))).sum(-1)


def _m(c, t):
    """``m(t) = c1 t + c2 (t^2 - 1) + c3 (t^3 - 3t)`` for coefficients ``c`` of shape (T, 1..3) and points (P,)."""
    out = c[:, 0:1] * t
    if c.shape[1] > 1:
        out = out + c[:, 1:2] * (t * t - 1)
    if c.shape[1] > 2:
        out = out + c[:, 2:3] * (t * t * t - 3 * t)
    return out


def _map_points(family, params, u, v):
    """The map Phi of a family applied to the points (u, v): the new frame is z_new with z_old = Phi(z_new)."""
    if family == 'rot':
        c, s = tn.cos(params[:, 0:1]), tn.sin(params[:, 0:1])
        return c * u - s * v, s * u + c * v
    if family in ('lin', 'lshear'):
        return u.expand(params.shape[0], -1), v + _m(params, u)
    return u + _m(params, v), v.expand(params.shape[0], -1)


class ShearSearch(Hook):
    r"""
    Hook that changes the frame of :meth:`TTFunction.interpolate` (or :meth:`TTFunction.project`) during a DMRG run
    to lower the ranks.

    At a two-site step on the modes :math:`(k, k+1)` the hook looks for a map :math:`\Phi` of the plane
    :math:`(z_k, z_{k+1})` such that the block in the new frame, :math:`g \circ \Phi`, has a lower rank:

    * ``'rot'``: a rotation :math:`(u, v) \mapsto (u\cos\theta - v\sin\theta, u\sin\theta + v\cos\theta)`,
    * ``'lin'``: a linear lower shear :math:`(u, v) \mapsto (u, v + c_1 u)`,
    * ``'lshear'``: a lower shear :math:`(u, v) \mapsto (u, v + m(u))`,
    * ``'ushear'``: an upper shear :math:`(u, v) \mapsto (u + m(v), v)`,

    with :math:`m(t) = c_1 t + c_2 (t^2 - 1) + c_3 (t^3 - 3t)`. All of them have unit Jacobian and change only the rank
    of the bond between the two modes: the pivots of the other modes stay valid.

    The map is chosen without evaluations of the function: the block is expanded in the bases of the two modes
    (``state.frame.fit``), the expansion is evaluated at the mapped points, and the parameters minimize the entropy of
    the singular values (plus a penalty if the map pushes mass out of the box). The block is first multiplied by the
    factors the DMRG step applies before its truncation. If the predicted entropy falls below ``entropy_ratio``
    times the current one, or the predicted rank at ``tol_dec`` drops, the hook appends the inverse map to the chain
    (``state.push_shear()``, as :class:`PlaneShear` objects; a rotation as three of them) and evaluates the block
    again in the new frame (counted in ``n_evals``). The map is kept if the rank of this block at the accuracy of
    the DMRG truncation dropped, and removed again (``state.pop_shear()``) otherwise.

    Rules (from the experiments with the prototype): lower shears are only accepted in right-to-left half sweeps and
    upper ones only in left-to-right half sweeps, rotations in both; the search starts at the half sweep ``start``
    (half sweeps are counted from 0, the first right-to-left one is 1) and lasts at most ``halves`` half sweeps;
    nothing is changed in the last sweep of the run. With ``stop=True`` the hook ends the run once every family had
    a half sweep in one of its directions without a new map: the frame is found, and the last half sweep rebuilt all
    cores in it.

    The intended use is a cheap search at a low rank followed by the accurate interpolation in the found frame:

    .. code-block:: python

        search = ShearSearch(families=('rot', 'lin'))
        f0 = TTFunction.interpolate(fun, basis, method='dmrg', eps=1e-3, rank_cap=2, nswp=7, hooks=[search],
                                    start='peak')
        f = TTFunction.interpolate(fun, basis, transform=f0.transform, method='amen', eps=1e-8)
        print(search.log, f.R)

    The decisions of the first half sweeps rest on the pivots the run starts with. From the random start the pivots
    of a function that is small on most of the grid can miss it, and the maps found then are less accurate
    (the chain banana of the tests: the right frame in 3 of 8 random starts). ``start='peak'`` starts the run at
    the largest of 400 random entries (8 of 8).

    The coordinates should have comparable scales (for example standardized): rotations mix them, and the shear
    coefficients are searched in ``[-max_shear, max_shear]``. The grids have to resolve the function in the new
    frame too.

    Args:
        families (tuple[str], optional): the maps to look for, from ``'rot'``, ``'lin'``, ``'lshear'`` and
            ``'ushear'``. Defaults to ('rot', 'lin').
        start (int, optional): the first half sweep with a search. Defaults to 1.
        halves (int, optional): the number of half sweeps with a search. Defaults to 12.
        max_shear (float, optional): the range of the linear shear coefficient. Defaults to 3.0.
        entropy_ratio (float, optional): propose a map if it lowers the entropy below this fraction. Defaults to 0.7.
        tol_dec (float, optional): propose a map if it lowers the rank at this accuracy. Defaults to 1e-3.
        stop (bool, optional): end the run after the search (see above). Defaults to True.

    Attributes:
        log (list[dict]): the accepted maps: ``sweep``, ``direction``, ``bond`` (k), ``family``, ``params`` (of
            :math:`\Phi`), ``ranks`` (before, after).
        maps (list[torchtt.functional.Transform]): the transformations appended to the chain.
        rejected (int): the number of proposed maps that did not lower the rank.
        n_evals (int): the evaluations spent on the confirmation of proposed maps.
    """

    methods = ('dmrg',)

    def __init__(self, families=('rot', 'lin'), start=1, halves=12, max_shear=3.0, entropy_ratio=0.7, tol_dec=1e-3,
                 stop=True):
        families = tuple(families)
        for family in families:
            if family not in _FAMILIES:
                raise ValueError("Unknown family '%s': use one of %s." % (family, tuple(_FAMILIES)))
        if not families:
            raise ValueError('At least one family is needed.')
        self.families = families
        self.start = start
        self.halves = halves
        self.max_shear = max_shear
        self.entropy_ratio = entropy_ratio
        self.tol_dec = tol_dec
        self.stop = stop
        self.log, self.maps, self.rejected, self.n_evals = [], [], 0, 0

    # ------------------------------------------------------------------ events

    def on_start(self, state):
        frame = state.frame
        if frame is None or frame.basis is None or frame.fit is None:
            raise ValueError('ShearSearch needs the frame of TTFunction.interpolate or TTFunction.project.')
        if state.d < 2:
            raise ValueError('ShearSearch needs at least two variables.')
        self.log, self.maps, self.rejected, self.n_evals = [], [], 0, 0
        self._clean = set()
        self._accepted = False

    def on_block(self, state, block, values):
        half = 2 * state.sweep + (state.direction == 'rl')
        if (block.kind != 'solution' or len(block.sites) != 2 or state.sweep >= state.settings.nswp - 1
                or not self.start <= half < self.start + self.halves):
            return None
        families = [f for f in self.families if state.direction in _FAMILIES[f]]
        if not families:
            return None
        k = block.sites[0]
        eps = state.settings.eps / math.sqrt(state.d - 1)
        ra, nk, nk1, rb = values.shape
        s0 = tn.linalg.svdvals(self._gauge(block, values).reshape(ra * nk, nk1 * rb))
        r_old = _eps_rank(s0, eps)
        norm = float(tn.linalg.norm(values))
        if r_old <= 1 or norm == 0.0:
            return None

        # the coefficients of the block in the bases of the modes k and k+1
        fit = state.frame.fit
        coeffs = tn.einsum('pi,aijb,qj->apqb', fit[k].to(values.dtype), values, fit[k + 1].to(values.dtype))
        family, params, s_pred = self._best_map(state.frame, block, k, coeffs, norm, families)
        if not (float(_entropy(s_pred)) < self.entropy_ratio * float(_entropy(s0))
                or _eps_rank(s_pred, self.tol_dec) < _eps_rank(s0, self.tol_dec)):
            return None

        # the frame becomes the inverse of Phi applied to the old one
        if family == 'rot':
            shear = plane_rotation(state.d, k, -params[0])
        else:
            shear = PlaneShear(state.d, k, lower=family in ('lin', 'lshear'), degree=len(params), params=[-p for p in params])
        state.push_shear(shear)
        new_values = block.evaluate()
        self.n_evals += block.size
        s_new = tn.linalg.svdvals(self._gauge(block, new_values).reshape(ra * nk, nk1 * rb))
        r_new = _eps_rank(s_new, eps)
        if r_new < r_old:
            self.log.append({'sweep': state.sweep, 'direction': state.direction, 'bond': k, 'family': family,
                             'params': tuple(params), 'ranks': (r_old, r_new)})
            self.maps.append(shear)
            self._accepted = True
            if state.verbose:
                print('\tShearSearch: %s on (%d, %d) with %s, rank %d -> %d' % (
                    family, k, k + 1, ', '.join('%.4g' % p for p in params), r_old, r_new))
            return new_values
        state.pop_shear()
        self.rejected += 1
        return None

    def after_step(self, state):
        k = state.sites[0]
        if not ((state.direction == 'lr' and k == state.d - 2) or (state.direction == 'rl' and k == 0)):
            return
        accepted, self._accepted = self._accepted, False
        if 2 * state.sweep + (state.direction == 'rl') < self.start:
            return
        if accepted:
            self._clean = set()
            return
        self._clean.add(state.direction)
        if self.stop and all(any(dr in self._clean for dr in _FAMILIES[f]) for f in self.families):
            state.stop('ShearSearch: a half sweep without a new map')

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _gauge(block, values):
        """The block as the DMRG step truncates it."""
        if block.factors is None:
            return values
        L, R = block.factors
        return tn.einsum('ij,jabm,mn->iabn', L.to(values.dtype), values, R.to(values.dtype))

    @staticmethod
    def _evaluate(frame, k, coeffs, pu, pv):
        """The expansion at the points (pu, pv) of shape (T, P): values of shape (ra, T*P, rb)."""
        bu, bv = frame.basis[k], frame.basis[k + 1]
        ra, nu, nv, rb = coeffs.shape
        pu, pv = pu.reshape(-1), pv.reshape(-1)
        if hasattr(bu, 'eval_sparse') and hasattr(bv, 'eval_sparse'):
            vu, iu = bu.eval_sparse(pu)
            vv, iv = bv.eval_sparse(pv)
            flat = coeffs.reshape(ra, nu * nv, rb)
            index = (iu[:, None, :] * nv + iv[None, :, :]).reshape(-1)
            weights = (vu[:, None, :] * vv[None, :, :]).reshape(-1, pu.shape[0]).to(coeffs.dtype)
            gathered = flat[:, index, :].reshape(ra, weights.shape[0], pu.shape[0], rb)
            return tn.einsum('asPb,sP->aPb', gathered, weights)
        Bu = bu(pu).to(coeffs.dtype)
        Bv = bv(pv).to(coeffs.dtype)
        return tn.einsum('aPqb,qP->aPb', tn.einsum('apqb,pP->aPqb', coeffs, Bu), Bv)

    def _objective(self, frame, block, k, coeffs, norm, family, params, chunk_elems=2e7):
        """
        Entropy of the singular values of the modelled block in the frame of every candidate (rows of
        ``params``), plus a penalty on lost norm. Returns the values and the singular values.
        """
        u0, v0 = frame.nodes[k].to(coeffs.dtype), frame.nodes[k + 1].to(coeffs.dtype)
        U, V = tn.meshgrid(u0, v0, indexing='ij')
        U, V = U.reshape(1, -1), V.reshape(1, -1)
        ra, _, _, rb = coeffs.shape
        nk, nk1 = u0.shape[0], v0.shape[0]
        P = U.shape[1]
        step = max(1, int(chunk_elems // (ra * rb * P * 16)))
        values, svals = [], []
        for t0 in range(0, params.shape[0], step):
            pr = params[t0:t0 + step]
            T = pr.shape[0]
            pu, pv = _map_points(family, pr, U, V)
            M = self._evaluate(frame, k, coeffs, pu, pv).reshape(ra, T, nk, nk1, rb).permute(1, 0, 2, 3, 4)
            lost = (0.995 - tn.linalg.norm(M.reshape(T, -1), dim=1) / norm).clamp_min(0.0)
            if block.factors is not None:
                L, R = block.factors
                M = tn.einsum('ij,tjabm,mn->tiabn', L.to(M.dtype), M, R.to(M.dtype))
            s = tn.linalg.svdvals(M.reshape(T, ra * nk, nk1 * rb))
            values.append(_entropy(s) + 50.0 * lost)
            svals.append(s)
        return tn.cat(values), tn.cat(svals)

    def _best_map(self, frame, block, k, coeffs, norm, families):
        """The best candidate of the allowed families: (family, parameters of Phi, predicted singular values)."""
        dtype, device = coeffs.dtype, coeffs.device

        def score(family, p):
            return float(self._objective(frame, block, k, coeffs, norm, family,
                                         tn.tensor([list(p)], dtype=dtype, device=device))[0][0])

        candidates = []
        for family in families:
            if family == 'rot':
                grid = tn.linspace(-0.5 * math.pi, 0.5 * math.pi, 37, dtype=dtype, device=device)[1:]
                vals = self._objective(frame, block, k, coeffs, norm, 'rot', grid[:, None])[0]
                i = int(tn.argmin(vals))
                t0 = float(grid[i])
                r = minimize_scalar(lambda t: score('rot', [t]), method='bounded', options={'xatol': 1e-7},
                                    bounds=(max(t0 - 0.09, -0.5 * math.pi), min(t0 + 0.09, 0.5 * math.pi)))
                candidates.append(('rot', [float(r.x)] if r.fun < float(vals[i]) else [t0]))
                continue
            width = 1 if family == 'lin' else 3
            grid = tn.linspace(-self.max_shear, self.max_shear, 61, dtype=dtype, device=device)
            params = tn.zeros((grid.numel(), width), dtype=dtype, device=device)
            params[:, 0] = grid
            vals = self._objective(frame, block, k, coeffs, norm, family, params)[0]
            i = int(tn.argmin(vals))
            c0 = float(grid[i])
            r = minimize_scalar(lambda c: score(family, [c] + [0.0] * (width - 1)), bounds=(c0 - 0.1, c0 + 0.1),
                                method='bounded', options={'xatol': 1e-7})
            c = [float(r.x) if r.fun < float(vals[i]) else c0]
            if width == 1:
                candidates.append((family, c))
                continue
            best = None
            for c2 in (-0.6, -0.3, 0.0, 0.3, 0.6):
                rr = minimize(lambda q: score(family, q), np.array([c[0], c2, 0.0]), method='Nelder-Mead',
                              options={'xatol': 1e-6, 'fatol': 1e-9, 'maxiter': 400})
                if best is None or rr.fun < best.fun:
                    best = rr
            candidates.append((family, [float(q) for q in best.x]))

        scored = []
        for family, p in candidates:
            val, s = self._objective(frame, block, k, coeffs, norm, family, tn.tensor([p], dtype=dtype, device=device))
            scored.append((float(val[0]), family, p, s[0]))
        _, family, p, s = min(scored, key=lambda item: item[0])
        return family, p, s
