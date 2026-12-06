"""
Implements cross approximation methods in the TT format :cite:p:`oseledets2010tt`, based on the density matrix renormalization group (DMRG) :cite:p:`savostyanov2011fast` and the alternating minimal energy (AMEn) :cite:p:`dolgov2014alternating` schemes.

The general entry point is :meth:`torchtt.TT.interpolate`. The functions :func:`function_interpolate` and :func:`dmrg_cross` are kept and run the same implementation.

A run can be observed and steered with hooks (:class:`Hook`, for example :class:`Validate`), and the way a block of function values is obtained can be replaced (:class:`Sampler`). Hooks and samplers see the run through :class:`State` and the blocks through :class:`Block`.

"""
import torch as tn
import numpy as np
import torchtt
import datetime
from torchtt._decomposition import QR, SVD, lr_orthogonal, rl_orthogonal, _bond_limit, _randn
from torchtt._iterative_solvers import BiCGSTAB_reset, gmres_restart
import opt_einsum as oe
import sys
from ._amen_approx import amen_approx, AmenCallbacks
from ._dmrg_approx import dmrg_approx, DmrgCallbacks
from ._cross import (Settings, Block, Sampler, Hook, State, Validate, _LegacyCallback, _tt_entries,
                     _build_one_core_eval_index, _build_two_core_eval_index)

__all__ = ['function_interpolate', 'dmrg_cross', 'Hook', 'Validate', 'Sampler', 'State', 'Block', 'Settings']


def _LU(M):
    """
    Perform an LU decomposition and returns L, U and a permutation vector P. 

    Args:
        M (torch.tensor): [description]

    Returns:
        tuple[torch.tensor,torch.tensor,torch.tensor]: L, U, P
    """
    LU, P = tn.linalg.lu_factor(M)
    P, L, U = tn.lu_unpack(LU, P)
    P = tn.reshape(tn.arange(P.shape[1],dtype=P.dtype,device=P.device),[1,-1]) @ P

    return L, U, tn.squeeze(P).to(tn.int64)


def _max_matrix(M):

    values, indices = M.flatten().topk(1)
    indices = [_unravel_index(i, M.shape, M.device) for i in indices]

    return values, indices


def _maxvol(M):
    """
    Maxvol

    Args:
        M (torch.tensor): input matrix.

    Returns:
        torch.tensor: indices of tha maxvol submatrix.
    """

    if M.shape[1] >= M.shape[0]:
        # more cols than row -> return all the row indices
        idx = tn.arange(M.shape[0], dtype=tn.int64, device=M.device)
        return idx
    else:
        L, U, P = _LU(M)
        idx = P[:M.shape[1]]

    Msub = M[idx, :]

    Mat = tn.linalg.solve(Msub.T, M.T).t()

    for i in range(100):
        val_max, idx_max = _max_matrix(tn.abs(Mat))
        idx_max = idx_max[0]
        if val_max <= 1+5e-2:
            idx = tn.sort(idx)[0]
            return idx
        Mat += tn.outer(Mat[:, idx_max[1]], Mat[idx[idx_max[1]]] -
                        Mat[idx_max[0], :])/Mat[idx_max[0], idx_max[1]]
        idx[idx_max[1]] = idx_max[0]
    return idx


def _unravel_index(idx, shape, device):
    idx = idx.to(device=device, dtype=tn.int64) if tn.is_tensor(idx) else tn.as_tensor(idx, dtype=tn.int64, device=device)
    try:
        tmp = tn.unravel_index(idx, shape)
    except Exception:
        tmp = np.unravel_index(idx.detach().cpu().numpy(), shape)
        tmp = tuple(tn.as_tensor(t, dtype=tn.int64, device=device) for t in tmp)

    return tuple(t.to(device=device, dtype=tn.int64) if tn.is_tensor(t) else tn.as_tensor(t, dtype=tn.int64, device=device) for t in tmp)


def _factorize_projection(mat):
    return tn.linalg.lu_factor(mat)


def _solve_projection(state_dict, key, idx, rhs, transpose=False):
    factor_key = key + '_lu'
    factors = state_dict.get(factor_key, None)
    if factors is None:
        factors = [None] * len(state_dict[key])
        state_dict[factor_key] = factors

    if factors[idx] is None:
        factors[idx] = _factorize_projection(state_dict[key][idx])

    lu, pivots = factors[idx]
    return tn.linalg.lu_solve(lu, pivots, rhs, adjoint=transpose)


def function_interpolate(function, x, eps=1e-9, start_tens=None, nswp=20, kick=2, kick2=0, dtype=tn.float64, rmax=sys.maxsize, method='dmrg', verbose=False, callback=None):
    """
    Interpolate a function using tensor train cross approximation :cite:p:`oseledets2010tt,savostyanov2011fast`.

    Prefer trying ``method='amen'`` when function evaluations are expensive or
    mode sizes are large; consider ``method='dmrg'`` when evaluations are cheap
    and mode sizes are small. See :ref:`interpolation-methods-label` for the
    tradeoffs and convergence guidance.

    The result is returned as the iteration leaves it, without rounding.
    :meth:`torchtt.TT.interpolate` runs the same implementation, rounds the result and accepts hooks and a sampler.

    Args:
        function (Callable): Function to interpolate.
        x (torchtt.TT or list[torchtt.TT]): The points at which to evaluate the function.
        eps (float, optional): The desired relative error. Defaults to 1e-9.
        start_tens (torchtt.TT, optional): Initial tensor train approximation. Defaults to None.
        nswp (int, optional): Number of sweeps. Defaults to 20.
        kick (int, optional): Rank enrichment. Defaults to 2.
        kick2 (int, optional): Secondary rank enrichment (meant for amen method). Defaults to 0.
        dtype (torch.dtype, optional): The datatype of the result. Defaults to tn.float64.
        rmax (int, optional): Maximum rank kept by the truncation (the enrichment is added on top). Defaults to sys.maxsize.
        method (str, optional): Method to use: 'dmrg' (density matrix renormalization group) or 'amen' (alternating minimal energy). Defaults to 'dmrg'.
        verbose (bool, optional): If True, display information. Defaults to False.
        callback (Callable, optional): optional hook invoked at the end of every sweep as
            ``callback(tt, sweep, error)``, where ``tt`` is the current approximation
            (``torchtt.TT``), ``sweep`` is the 0-based sweep index (int) and ``error`` is the
            convergence metric for that sweep (float). If it returns ``False`` the sweeping is
            stopped early; any other return value continues. Useful for logging or custom stopping
            criteria. Defaults to None.

    Raises:
        ValueError: If the method is not 'dmrg' or 'amen', ``kick`` is 0 with 'amen' or ``rmax`` is below 1.

    Returns:
        torchtt.TT: The interpolated tensor.
    """
    if method not in ('dmrg', 'amen'):
        raise ValueError("Method must be 'dmrg' or 'amen'.")
    if method == 'amen' and kick < 1:
        raise ValueError("The method 'amen' needs an enrichment rank `kick` of at least 1.")

    # the DMRG version has always promoted the argument values of a list `x` to hold `dtype`
    entries = _argument_function(function, x, promote_to=dtype if method == 'dmrg' else None)
    first = x[0] if isinstance(x, (list, tuple)) else x
    settings = Settings(eps=eps, nswp=nswp, rmax=rmax, kick=kick, kick2=kick2)
    hooks = [] if callback is None else [_LegacyCallback(callback, verbose)]

    result, _ = _cross_interpolate(entries, first.N, method, settings, dtype=dtype, device=first.cores[0].device,
                                   start=start_tens, hooks=hooks, verbose=verbose)
    return result


def _argument_function(function, x, promote_to=None):
    """
    A function of the entries of the TT tensor(s) `x` as a function of the multi-indices. For a list of `m` tensors
    the function gets the matrix of shape `n x m` of their entries, promoted to hold ``promote_to`` if given.
    """
    if not isinstance(x, (list, tuple)):
        return lambda indices: function(_tt_entries(x.cores, indices))

    def entries(indices):
        arguments = tn.stack([_tt_entries(xj.cores, indices) for xj in x], dim=1)
        if promote_to is not None:
            arguments = arguments.to(tn.promote_types(arguments.dtype, promote_to))
        return function(arguments)
    return entries


def _entrywise(function, dtype, device):
    """A function of `d` integer arguments as a function of the matrix of multi-indices: one call per entry."""
    def entries(indices):
        values = tn.zeros(indices.shape[0], dtype=dtype, device=device)
        for i in range(indices.shape[0]):
            values[i] = function(*indices[i, :])
        return values
    return entries


class AmenCrossCallbacks(AmenCallbacks):
    """
    The cross interpolation as an instance of the AMEn approximation skeleton (:func:`torchtt._amen_approx.amen_approx`).

    The solution, residual and enrichment blocks are function values at the pivots kept in ``state_dict``. Every
    block is requested from the run (``state``), which calls the sampler and the ``on_block`` events of the hooks.

    Args:
        state (torchtt.interpolate.State): the run (function, sampler, hooks, settings).
        N (list[int]): the shape of the tensor.
        dtype (torch.dtype): the dtype of the result.
        device (torch.device): the device of the result.
    """

    def __init__(self, state, N, dtype, device):
        self.state = state
        self.N = N
        self.d = len(N)
        self.dtype = dtype
        self.device = device

    @property
    def n_eval(self):
        return self.state.n_evals

    def _block(self, kind, k, I_left, I_right):
        return Block(self.state, kind, (k,), I_left, I_right)

    def _eval_function(self, kind, k, I_left, I_right):
        return self.state._sample(self._block(kind, k, I_left, I_right))

    def before_step(self, k, direction, state_dict, x_cores, z_cores, swp, last):
        blocks = []
        if direction == 'lr':
            blocks.append(self._block('solution', k, state_dict['Jy_left'][k], state_dict['Jy_right'][k+1]))
            if not last:
                blocks.append(self._block('residual', k, state_dict['Jz_left'][k], state_dict['Jz_right'][k+1]))
                if k < self.d-1:
                    blocks.append(self._block('enrichment', k, state_dict['Jy_left'][k], state_dict['Jz_right'][k+1]))
        elif swp > 0 and not last:
            blocks.append(self._block('residual', k, state_dict['Jz_left'][k], state_dict['Jz_right'][k+1]))
        return self.state._before_step(swp, direction, (k,), blocks, closing=last)

    def after_step(self, k, direction, state_dict, x_cores, z_cores, swp, last, dx):
        return self.state._after_step(dx)

    def after_sweep(self, state_dict, x_cores, z_cores, swp, last, max_dx, converged):
        return self.state._after_sweep(swp, max_dx, converged, closing=last)

    def update_parameters(self, params):
        # the hooks change the settings of the run, the skeleton reads its own parameters
        settings = self.state.settings
        params.nswp, params.eps, params.rmax, params.rank_cap = settings.nswp, settings.eps, settings.rmax, settings.rank_cap
        params.kickrank, params.kick2 = settings.kick, settings.kick2

    def compute_x_fwd(self, k, state_dict, x_cores, z_cores):
        I_left = state_dict['Jy_left'][k]
        I_right = state_dict['Jy_right'][k+1]

        rx_k = I_left.shape[0] if I_left.shape[1] > 0 else 1
        rx_k1 = I_right.shape[1] if I_right.shape[0] > 0 else 1

        res = self._eval_function('solution', k, I_left, I_right)
        res = _solve_projection(state_dict, 'Ps_left', k, tn.reshape(res, [rx_k, -1]))
        res = _solve_projection(state_dict, 'Ps_right', k+1, tn.reshape(res, [-1, rx_k1]).t(), transpose=True).t()
        res = tn.reshape(res, [rx_k, 1, self.N[k], rx_k1])

        norm_res = tn.linalg.norm(res)
        return res, norm_res

    def compute_x_bck(self, k, state_dict, x_cores, z_cores):
        I_left = state_dict['Jy_left'][k]
        I_right = state_dict['Jy_right'][k+1]

        rx_k = I_left.shape[0] if I_left.shape[1] > 0 else 1
        rx_k1 = I_right.shape[1] if I_right.shape[0] > 0 else 1

        res = self._eval_function('solution', k, I_left, I_right)
        res = _solve_projection(state_dict, 'Ps_left', k, tn.reshape(res, [rx_k, -1]))
        res = _solve_projection(state_dict, 'Ps_right', k+1, tn.reshape(res, [-1, rx_k1]).t(), transpose=True).t()
        res = tn.reshape(res, [rx_k, 1, self.N[k], rx_k1])

        norm_res = tn.linalg.norm(res)
        return res, norm_res

    def compute_z_bck(self, k, state_dict, x_cores, z_cores):
        I_left = state_dict['Jz_left'][k]
        I_right = state_dict['Jz_right'][k+1]

        rz_k = I_left.shape[0] if I_left.shape[1] > 0 else 1
        rz_k1 = I_right.shape[1] if I_right.shape[0] > 0 else 1

        fz = self._eval_function('residual', k, I_left, I_right)
        fz = _solve_projection(state_dict, 'Ps_z_left', k, tn.reshape(fz, [rz_k, -1]))
        fz = _solve_projection(state_dict, 'Ps_z_right', k+1, tn.reshape(fz, [-1, rz_k1]).t(), transpose=True).t()
        fz = tn.reshape(fz, [rz_k, self.N[k], rz_k1])

        cryz = oe.contract('zl,lmn,nr->zmr', state_dict['phizy_left'][k], tn.reshape(x_cores[k], [x_cores[k].shape[0], self.N[k], x_cores[k].shape[3]]), state_dict['phizy_right'][k+1])

        return fz - cryz

    def compute_z_fwd(self, k, state_dict, x_cores, z_cores, u, v):
        I_left = state_dict['Jz_left'][k]
        I_right = state_dict['Jz_right'][k+1]

        rz_k = I_left.shape[0] if I_left.shape[1] > 0 else 1
        rz_k1 = I_right.shape[1] if I_right.shape[0] > 0 else 1

        fz = self._eval_function('residual', k, I_left, I_right)
        fz = _solve_projection(state_dict, 'Ps_z_left', k, tn.reshape(fz, [rz_k, -1]))
        fz = _solve_projection(state_dict, 'Ps_z_right', k+1, tn.reshape(fz, [-1, rz_k1]).t(), transpose=True).t()
        fz = tn.reshape(fz, [rz_k, self.N[k], rz_k1])

        rx_k = u.shape[0] // self.N[k]
        rx_k1 = v.shape[0]
        core_u = tn.reshape(u@v.t(), [rx_k, self.N[k], rx_k1])
        cryz = oe.contract('zl,lmn,nr->zmr', state_dict['phizy_left'][k], core_u, state_dict['phizy_right'][k+1])

        cz_new = fz - cryz
        return cz_new

    def compute_enrichment(self, k, state_dict, x_cores, z_cores, u, v):
        I_left = state_dict['Jy_left'][k]
        I_right = state_dict['Jz_right'][k+1]

        rx_k = I_left.shape[0] if I_left.shape[1] > 0 else 1
        rz_k1 = I_right.shape[1] if I_right.shape[0] > 0 else 1

        fz = self._eval_function('enrichment', k, I_left, I_right)
        fz = _solve_projection(state_dict, 'Ps_left', k, tn.reshape(fz, [rx_k, -1]))
        fz = _solve_projection(state_dict, 'Ps_z_right', k+1, tn.reshape(fz, [-1, rz_k1]).t(), transpose=True).t()
        fs = tn.reshape(fz, [rx_k, self.N[k], rz_k1])

        rx_k = u.shape[0] // self.N[k]
        rx_k1 = v.shape[0]
        core_u = tn.reshape(u@v.t(), [rx_k, self.N[k], rx_k1])
        crys = oe.contract('lmn,nr->lmr', core_u, state_dict['phizy_right'][k+1])

        return fs - crys

    def update_phis_bck(self, k, state_dict, x_cores, z_cores, swp, last):
        core = tn.einsum('ijkl,lm->ijkm', x_cores[k], state_dict['Ps_right'][k+1])
        core = tn.reshape(core, [x_cores[k].shape[0], -1]).t()
        idx = _maxvol(core)
        tmp = _unravel_index(idx[:x_cores[k].shape[0]], (self.N[k], x_cores[k].shape[3]), self.device)

        idx_new = tn.vstack((tmp[0].reshape([1, -1]), state_dict['Jy_right'][k+1][:, tmp[1]]))
        state_dict['Jy_right'][k] = idx_new
        Ps_new = core[idx[:x_cores[k].shape[0]], :].t()
        norm_factor = 1.0 # Removed scaling
        state_dict['Ps_right'][k] = Ps_new
        state_dict['Ps_right_lu'][k] = _factorize_projection(Ps_new)

        if 'normx' in state_dict:
            normx_val = norm_factor
            state_dict['normx'][k-1] = normx_val



        if not last:
            core_z = tn.einsum('ijkl,lm->ijkm', z_cores[k], state_dict['Ps_z_right'][k+1])
            core_z = tn.reshape(core_z, [z_cores[k].shape[0], -1]).t()
            idx_z = _maxvol(core_z)
            tmp_z = _unravel_index(idx_z[:z_cores[k].shape[0]], (self.N[k], z_cores[k].shape[3]), self.device)

            idx_new_z = tn.vstack((tmp_z[0].reshape([1, -1]), state_dict['Jz_right'][k+1][:, tmp_z[1]]))
            state_dict['Jz_right'][k] = idx_new_z
            Ps_z_new = core_z[idx_z[:z_cores[k].shape[0]], :].t()
            state_dict['Ps_z_right'][k] = Ps_z_new
            state_dict['Ps_z_right_lu'][k] = _factorize_projection(Ps_z_new)

            core_y = tn.reshape(x_cores[k], [x_cores[k].shape[0], self.N[k], x_cores[k].shape[3]])
            cry = oe.contract('lmr,rt->lmt', core_y, state_dict['phizy_right'][k+1])
            cry = tn.reshape(cry, [x_cores[k].shape[0], -1]).t()
            state_dict['phizy_right'][k] = _solve_projection(state_dict, 'Ps_z_right', k, cry[idx_z[:z_cores[k].shape[0]], :]).t()

    def update_phis_fwd(self, k, state_dict, x_cores, z_cores, swp, last):
        core = tn.einsum('ij,jklm->iklm', state_dict['Ps_left'][k], x_cores[k])
        core = tn.reshape(core, [-1, x_cores[k].shape[3]])
        idx = _maxvol(core)
        tmp = _unravel_index(idx[:x_cores[k].shape[3]], (x_cores[k].shape[0], self.N[k]), self.device)

        idx_new = tn.hstack((state_dict['Jy_left'][k][tmp[0], :], tmp[1].reshape([-1, 1])))
        state_dict['Jy_left'][k+1] = idx_new

        Ps_new = core[idx[:x_cores[k].shape[3]], :]
        state_dict['Ps_left'][k+1] = Ps_new
        state_dict['Ps_left_lu'][k+1] = _factorize_projection(Ps_new)

        if 'normx' in state_dict:
            state_dict['normx'][k] = 1.0


        if not last:
            core_z = tn.einsum('ij,jklm->iklm', state_dict['Ps_z_left'][k], z_cores[k])
            core_z = tn.reshape(core_z, [-1, z_cores[k].shape[3]])
            idx_z = _maxvol(core_z)
            tmp_z = _unravel_index(idx_z[:z_cores[k].shape[3]], (z_cores[k].shape[0], self.N[k]), self.device)

            idx_new_z = tn.hstack((state_dict['Jz_left'][k][tmp_z[0], :], tmp_z[1].reshape([-1, 1])))
            state_dict['Jz_left'][k+1] = idx_new_z
            Ps_z_new = core_z[idx_z[:z_cores[k].shape[3]], :]
            state_dict['Ps_z_left'][k+1] = Ps_z_new
            state_dict['Ps_z_left_lu'][k+1] = _factorize_projection(Ps_z_new)

            core_y = tn.reshape(x_cores[k], [x_cores[k].shape[0], self.N[k], x_cores[k].shape[3]])
            cry = oe.contract('tl,lmr->tmr', state_dict['phizy_left'][k], core_y)
            cry = tn.reshape(cry, [-1, x_cores[k].shape[3]])
            state_dict['phizy_left'][k+1] = _solve_projection(state_dict, 'Ps_z_left', k+1, cry[idx_z[:z_cores[k].shape[3]], :])


class DmrgCrossCallbacks(DmrgCallbacks):
    """
    The cross interpolation as an instance of the two-site approximation skeleton (:func:`torchtt._dmrg_approx.dmrg_approx`).

    The two-site block is the function sampled at the pivots ``state_dict['Idx']`` and brought to the gauge of the
    interface factors ``state_dict['Ps']``. The block is requested from the run (``state``), which calls the
    sampler and the ``on_block`` events of the hooks.

    Args:
        state (torchtt.interpolate.State): the run (function, sampler, hooks, settings).
        N (list[int]): the shape of the tensor.
        dtype (torch.dtype): the dtype of the result.
        device (torch.device): the device of the result.
    """

    def __init__(self, state, N, dtype, device):
        self.state = state
        self.N = N
        self.d = len(N)
        self.dtype = dtype
        self.device = device

    def _block(self, k, state_dict):
        Ps = state_dict['Ps']
        return Block(self.state, 'solution', (k, k+1), state_dict['Idx'][k], state_dict['Idx'][k+2],
                     factors=(Ps[k], Ps[k+2]))

    def initialize(self, state_dict, cores, rank):
        d, N, dtype, device = self.d, self.N, self.dtype, self.device

        Ps = [tn.ones((1, 1), dtype=dtype, device=device)]+(d-1) * [None] + [tn.ones((1, 1), dtype=dtype, device=device)]
        # ortho
        Rm = tn.ones((1, 1), dtype=dtype, device=device)
        Idx = [tn.zeros((1, 0), dtype=tn.int64, device=device)]+(d-1)*[None] + [tn.zeros((0, 1), dtype=tn.int64, device=device)]
        for k in range(d-1, 0, -1):

            tmp = tn.einsum('ijk,kl->ijl', cores[k], Rm)
            tmp = tn.reshape(tmp, [rank[k], -1]).t()
            core, Rmat = QR(tmp)

            rnew = min(N[k]*rank[k+1], rank[k])
            Jk = _maxvol(core)
            # the rows of `core` run over the mode index first and the right pivots second
            tmp = _unravel_index(Jk[:rnew], (N[k], rank[k+1]), device)
            idx_new = tn.vstack((tmp[0].reshape([1, -1]), Idx[k+1][:, tmp[1]]))

            Idx[k] = idx_new+0

            Rm = core[Jk, :]

            core = tn.linalg.solve(Rm.T, core.T)
            Rm = (Rm@Rmat).t()
            cores[k] = tn.reshape(core, [rnew, N[k], rank[k+1]])
            core = tn.reshape(core, [-1, rank[k+1]]) @ Ps[k+1]
            core = tn.reshape(core, [rank[k], -1]).t()
            _, Ps[k] = QR(core)
        cores[0] = tn.einsum('ijk,kl->ijl', cores[0], Rm)

        state_dict['Ps'] = Ps
        state_dict['Idx'] = Idx

    def before_step(self, k, direction, state_dict, cores, rank, swp):
        return self.state._before_step(swp, direction, (k, k+1), [self._block(k, state_dict)])

    def after_step(self, k, direction, state_dict, cores, rank, swp, err):
        return self.state._after_step(err)

    def after_sweep(self, state_dict, cores, rank, swp, max_err, converged):
        return self.state._after_sweep(swp, max_err, converged)

    def update_parameters(self, params):
        # the hooks change the settings of the run, the skeleton reads its own parameters
        settings = self.state.settings
        params.nswp, params.eps, params.rmax, params.rank_cap = settings.nswp, settings.eps, settings.rmax, settings.rank_cap
        params.kick = settings.kick

    def compute_supercore(self, k, direction, state_dict, cores, rank):
        Ps = state_dict['Ps']
        block = self._block(k, state_dict)

        if self.state.verbose:
            print('\t\tnumber evaluations', block.size)

        supercore = self.state._sample(block)

        # multiply with P_k left and right
        return tn.einsum('ij,jklm,mn->ikln', Ps[k], supercore, Ps[k+2])

    def current_supercore(self, k, state_dict, cores, rank):
        Ps = state_dict['Ps']
        super_prev = tn.einsum('ijk,kmn->ijmn', cores[k], cores[k+1])
        return tn.einsum('ij,jklm,mn->ikln', Ps[k], super_prev, Ps[k+2])

    def split(self, k, direction, state_dict, cores, rank, U, V):
        N, device = self.N, self.device
        Ps, Idx = state_dict['Ps'], state_dict['Idx']

        U = tn.linalg.solve(Ps[k], tn.reshape(U, [rank[k], -1]))
        V = tn.linalg.solve(Ps[k+2].t(), tn.reshape(V, [rank[k+1]*N[k+1], rank[k+2]]).t()).t()

        V = tn.reshape(V, [rank[k+1], -1])
        U = tn.reshape(U, [-1, rank[k+1]])

        if direction == 'lr':
            # split cores
            Qmat, Rmat = QR(U)
            idx = _maxvol(Qmat)
            Sub = Qmat[idx, :]
            core = tn.linalg.solve(Sub.T, Qmat.T).t()
            core_next = Sub@Rmat@V
            cores[k] = tn.reshape(core, [rank[k], N[k], rank[k+1]])
            cores[k+1] = tn.reshape(core_next, [rank[k+1], N[k+1], rank[k+2]])

            # calc Ps
            tmp = tn.einsum('ij,jkl->ikl', Ps[k], cores[k])
            _, Ps[k+1] = QR(tn.reshape(tmp, [rank[k]*N[k], rank[k+1]]))

            # calc Idx
            tmp = _unravel_index(idx[:rank[k+1]], (rank[k], N[k]), device)
            idx_new = tn.hstack((Idx[k][tmp[0], :], tmp[1].reshape([-1, 1])))
            Idx[k+1] = idx_new+0
        else:
            # split cores
            Qmat, Rmat = QR(V.T)
            idx = _maxvol(Qmat)
            Sub = Qmat[idx, :]
            core_next = tn.linalg.solve(Sub.T, Qmat.T)
            core = U@(Sub@Rmat).t()
            cores[k] = tn.reshape(core, [rank[k], N[k], -1])
            cores[k+1] = tn.reshape(core_next, [-1, N[k+1], rank[k+2]])

            # calc Ps
            tmp = tn.einsum('ijk,kl->ijl', cores[k+1], Ps[k+2])
            _, tmp = QR(tn.reshape(tmp, [rank[k+1], -1]).t())
            Ps[k+1] = tmp

            # calc Idx
            tmp = _unravel_index(idx[:rank[k+1]], (N[k+1], rank[k+2]), device)
            idx_new = tn.vstack((tmp[0].reshape([1, -1]), Idx[k+2][:, tmp[1]]))
            Idx[k+1] = idx_new+0


#: The number of random entries ``start='peak'`` looks at.
_PEAK_CANDIDATES = 400


def _peak_cores(state, generator=None):
    """
    Rank 1 cores that select the entry with the largest absolute value among random entries (the evaluations are
    counted). The pivots of the first sweep then lie on it.
    """
    device = state.device
    columns = [tn.randint(0, n, (_PEAK_CANDIDATES,), generator=generator, dtype=tn.int64) for n in state.N]
    indices = tn.stack(columns, 1).to(device)
    values = state.evaluate(indices)
    best = indices[int(tn.argmax(tn.abs(values)))]
    cores = []
    for k, n in enumerate(state.N):
        core = tn.zeros((1, n, 1), dtype=state.dtype, device=device)
        core[0, best[k], 0] = 1.0
        cores.append(core)
    return cores


def _rank_limits(settings, d):
    """The largest rank allowed for every bond of the result: ``rmax`` and ``rank_cap`` together."""
    limits = []
    for i in range(d+1):
        limit = _bond_limit(settings.rmax, i)
        cap = _bond_limit(settings.rank_cap, i)
        limits.append(limit if cap is None else min(limit, cap))
    return limits


def _cross_interpolate(function, N, method, settings, dtype=tn.float64, device=None, frame=None, start=None, hooks=(),
                       sampler=None, generator=None, verbose=False, finalize=None):
    """
    The cross interpolation behind :meth:`torchtt.TT.interpolate`, :func:`function_interpolate` and :func:`dmrg_cross`.

    It prepares the initial approximation and the state of the run, hands over to the skeleton of the chosen
    method (:func:`torchtt._amen_approx.amen_approx` with :class:`AmenCrossCallbacks`, or
    :func:`torchtt._dmrg_approx.dmrg_approx` with :class:`DmrgCrossCallbacks`) and finalizes the result.

    Args:
        function (Callable): the entries of the tensor: called with an integer matrix of shape `n x d` (one
            multi-index per row), returns the `n` values.
        N (list[int]): the shape of the tensor.
        method (str): 'dmrg' or 'amen'.
        settings (torchtt.interpolate.Settings): the settings of the run.
        dtype (torch.dtype, optional): the dtype of the values and of the result. Defaults to torch.float64.
        device (torch.device, optional): the device of the indices, the values and the result. Defaults to None.
        frame (torchtt.functional.Frame, optional): the frame of a run of TTFunction (``state.frame``). Defaults to None.
        start (torchtt.TT or str, optional): the initial approximation: a TT tensor, None (random of rank 2) or
            ``'peak'`` (rank 1 at the largest of 400 random entries). Defaults to None.
        hooks (list[torchtt.interpolate.Hook], optional): the hooks. Defaults to ().
        sampler (torchtt.interpolate.Sampler, optional): fills the blocks (every entry is evaluated if None). Defaults to None.
        generator (torch.Generator, optional): source of the random numbers of the run (the global random stream if None). Defaults to None.
        verbose (bool, optional): display information. Defaults to False.
        finalize (bool or float, optional): round the result without further evaluations: True rounds with the accuracy ``settings.eps`` has at the end of the run, a number with that accuracy. Defaults to None.

    Raises:
        ValueError: The method is not 'dmrg' or 'amen', a hook does not work with the method or the initial approximation has the wrong shape.

    Returns:
        tuple[torchtt.TT, torchtt.interpolate.State]: the result and the final state of the run.
    """
    if method not in ('dmrg', 'amen'):
        raise ValueError("Method must be 'dmrg' or 'amen'.")

    hooks = list(hooks)
    for hook in hooks:
        if method not in getattr(hook, 'methods', ('amen', 'dmrg')):
            raise ValueError("The hook %s does not work with the method '%s'." % (type(hook).__name__, method))

    state = State(method, function, N, settings, dtype, device, frame, sampler, hooks, verbose)
    d, N = state.d, state.N

    if d == 1:
        # one mode: the tensor is evaluated in full
        cores = [tn.zeros((1, N[0], 1), dtype=dtype, device=device)]
        state._cores = lambda: cores
        state._emit('on_start')
        block = Block(state, 'solution', (0,), tn.zeros((1, 0), dtype=tn.int64, device=device), tn.zeros((0, 1), dtype=tn.int64, device=device))
        cores[0] = state._sample(block)
        state._ended_converged = True
    else:
        limits = _rank_limits(settings, d) if settings.rank_cap is not None else None

        # random init of the tensor
        if isinstance(start, str):
            if start != 'peak':
                raise ValueError("The initial approximation has to be a TT tensor, None or 'peak'.")
            cores = _peak_cores(state, generator)
            rank = [1] * (d + 1)
        elif start is None:
            rank_init = 2
            rank = [1]+[rank_init]*(d-1)+[1]
            if limits is not None:
                rank = [1]+[max(1, min(rank_init, limits[i])) for i in range(1, d)]+[1]
            if generator is None:
                cores = torchtt.random(N, rank, dtype, device).cores
            else:
                cores = [_randn([rank[i], N[i], rank[i+1]], dtype, device, generator) for i in range(d)]
        else:
            if start.is_ttm or list(start.N) != list(N):
                raise ValueError('The initial approximation has to be a TT tensor of the shape %s.' % (list(N)))
            if limits is not None and any(r > limit for r, limit in zip(start.R, limits)):
                start = start.round(0.0, limits)
            rank = start.R.copy()
            cores = [(c+0).to(dtype=dtype, device=device) for c in start.cores]

        if method == 'dmrg':
            cores, rank = rl_orthogonal(cores, rank, False)
            cores, rank = lr_orthogonal(cores, rank, False)

            state._cores = lambda: cores
            callbacks = DmrgCrossCallbacks(state, N, dtype, device)

            state._emit('on_start')
            # the settings as they are after `on_start`; later changes reach the skeleton through the callbacks
            dmrg_approx(N, d, cores, rank, dict(), callbacks, nswp=settings.nswp, eps=settings.eps, rmax=settings.rmax,
                        kick=settings.kick, rank_cap=settings.rank_cap, verbose=verbose, generator=generator)
        else:
            M_dummy = [1] * d
            N_list = list(N)

            Jy_left = [tn.zeros((1, 0), dtype=tn.int64, device=device)] + [None]*d
            Jy_right = [None]*d + [tn.zeros((0, 1), dtype=tn.int64, device=device)]
            Jz_left = [tn.zeros((1, 0), dtype=tn.int64, device=device)] + [None]*d
            Jz_right = [None]*d + [tn.zeros((0, 1), dtype=tn.int64, device=device)]

            phizy_left = [tn.ones((1, 1), dtype=dtype, device=device)] + [None]*d
            phizy_right = [None]*d + [tn.ones((1, 1), dtype=dtype, device=device)]

            state_dict = {
                'Jy_left': Jy_left,
                'Jy_right': Jy_right,
                'Jz_left': Jz_left,
                'Jz_right': Jz_right,
                'phizy_left': phizy_left,
                'phizy_right': phizy_right,
                'Ps_left': [tn.ones((1, 1), dtype=dtype, device=device)] + [None] * d,
                'Ps_right': [None] * d + [tn.ones((1, 1), dtype=dtype, device=device)],
                'Ps_z_left': [tn.ones((1, 1), dtype=dtype, device=device)] + [None] * d,
                'Ps_z_right': [None] * d + [tn.ones((1, 1), dtype=dtype, device=device)],
                'Ps_left_lu': [_factorize_projection(tn.ones((1, 1), dtype=dtype, device=device))] + [None] * d,
                'Ps_right_lu': [None] * d + [_factorize_projection(tn.ones((1, 1), dtype=dtype, device=device))],
                'Ps_z_left_lu': [_factorize_projection(tn.ones((1, 1), dtype=dtype, device=device))] + [None] * d,
                'Ps_z_right_lu': [None] * d + [_factorize_projection(tn.ones((1, 1), dtype=dtype, device=device))],
                'normx': np.ones((d-1)),
                'enable_x_bck': False
            }

            callbacks = AmenCrossCallbacks(state, N_list, dtype, device)

            x_cores = [tn.reshape(c, [c.shape[0], 1, c.shape[1], c.shape[2]]) for c in cores]
            state._cores = lambda: [tn.reshape(c, [c.shape[0], c.shape[2], c.shape[3]]) for c in x_cores]

            state._emit('on_start')
            # the settings as they are after `on_start`; later changes reach the skeleton through the callbacks
            rz = [1]+(d-1)*[settings.kick]+[1]
            amen_approx(M_dummy, N_list, d, x_cores, rank, rz, state_dict, callbacks, nswp=settings.nswp,
                        eps=settings.eps, rmax=settings.rmax, kickrank=settings.kick, kick2=settings.kick2,
                        rank_cap=settings.rank_cap, verbose=verbose, generator=generator)

            cores = [tn.reshape(c, [c.shape[0], c.shape[2], c.shape[3]]) for c in x_cores]

        if verbose:
            print('number of function calls ', state.n_evals)
            if method == 'dmrg':
                print()

    state.status = 'stopped' if state.stopped else ('converged' if state._ended_converged else 'max_sweeps')
    if d > 1 and state._last_change is not None and state._last_change == (state.sweep, state.direction):
        import warnings
        warnings.warn('The frame changed in the last half sweep of the run: the cores built before the change in that '
                      'half sweep belong to the old frame. Run more sweeps, or change the frame earlier.', RuntimeWarning)

    result = torchtt.TT(cores)
    if finalize is not None and finalize is not False:
        result = result.round(settings.eps if finalize is True else finalize, _rank_limits(settings, d))

    state._result = result
    state.direction = None
    state.sites = None
    state._emit('on_finish')

    return result, state


def _check_run_arguments(method, kick, rank_cap, round):
    """
    Check the arguments that every entry point of the cross interpolation shares.

    Raises:
        ValueError: Unknown method, AMEn without enrichment, `rank_cap` below 1 or a wrong `round`.

    Returns:
        bool or float: ``round``, with None turned into False.
    """
    if method not in ('dmrg', 'amen'):
        raise ValueError("Method must be 'dmrg' or 'amen'.")
    if method == 'amen' and kick < 1:
        raise ValueError("The method 'amen' needs an enrichment rank `kick` of at least 1.")
    if rank_cap is not None and min(rank_cap if isinstance(rank_cap, (list, tuple)) else [rank_cap]) < 1:
        raise ValueError('`rank_cap` has to be at least 1.')
    if round is None:
        round = False
    if round is not True and round is not False and not round > 0:
        raise ValueError('`round` has to be True, False or a positive accuracy.')
    return round


def _hook_list(hooks):
    """The hooks as a list: None gives no hooks and a single hook a list with it."""
    if hooks is None:
        return []
    if not isinstance(hooks, (list, tuple)):
        return [hooks]
    return list(hooks)


def _interpolate(function, x=None, shape=None, method='dmrg', eps=1e-9, nswp=20, rmax=sys.maxsize, rank_cap=None, kick=2, kick2=0,
                 start=None, dtype=tn.float64, device=None, vectorized=True, hooks=None, sampler=None, round=True, generator=None,
                 verbose=False):
    """
    Implementation of :meth:`torchtt.TT.interpolate` (see there for the arguments): checks the arguments, builds the
    function of the multi-indices and the settings and runs the cross interpolation.
    """
    if (x is None) == (shape is None):
        raise ValueError('Exactly one of `x` (the argument tensors) and `shape` (for a function of the indices) has to be given.')
    round = _check_run_arguments(method, kick, rank_cap, round)

    if x is not None:
        arguments = list(x) if isinstance(x, (list, tuple)) else [x]
        if len(arguments) == 0 or not all(isinstance(a, torchtt.TT) for a in arguments):
            raise ValueError('`x` has to be a torchtt.TT instance or a non-empty list of them.')
        if any(a.is_ttm or a.N != arguments[0].N for a in arguments):
            raise ValueError('The argument tensors have to be TT tensors (not TT matrices) of the same shape.')
        N = arguments[0].N
        if device is not None and tn.device(device).type != arguments[0].cores[0].device.type:
            raise ValueError('The argument tensors are on the device %s: `device` is only used together with `shape`.' % (
                arguments[0].cores[0].device))
        device = arguments[0].cores[0].device
        entries = _argument_function(function, x)
    else:
        N = [int(n) for n in shape]
        if len(N) == 0 or any(n < 1 for n in N):
            raise ValueError('`shape` has to be a non-empty list of positive mode sizes.')
        entries = function if vectorized else _entrywise(function, dtype, device)

    hooks = _hook_list(hooks)

    settings = Settings(eps=eps, nswp=nswp, rmax=rmax, rank_cap=rank_cap, kick=kick, kick2=kick2)

    result, _ = _cross_interpolate(entries, N, method, settings, dtype=dtype, device=device, start=start, hooks=hooks,
                                   sampler=sampler, generator=generator, verbose=verbose, finalize=round)
    return result


def dmrg_cross(function, N, eps=1e-9, nswp=10, x_start=None, kick=2, dtype=tn.float64, device=None, eval_vect=True, rmax=sys.maxsize, verbose=False, callback=None):
    """
    Approximate a tensor in the TT format given that the individual entries are given using a function.
    The function is given as a function handle taking as arguments a matrix of integer indices.

    The result is returned as the iteration leaves it, without rounding.
    :meth:`torchtt.TT.interpolate` (with the argument ``shape``) runs the same implementation, rounds the result and accepts hooks and a sampler.

    Example:

        .. code-block:: python

            func = lambda I: 1/(2+I[:,0]+I[:,1]+I[:,2]+I[:,3]).to(dtype=torch.float64)
            N = [20]*4
            x = torchtt.interpolate.dmrg_cross(func, N, eps = 1e-7)


    Args:
        function (Callable): function handle.
        N (list[int]): the shape of the tensor.
        eps (float, optional): the relative accuracy. Defaults to 1e-9.
        nswp (int, optional): number of iterations. Defaults to 10.
        x_start (torchtt.TT, optional): initial approximation of the output tensor (None coresponds to random initialization). Defaults to None.
        kick (int, optional): enrichment rank. Defaults to 2.
        dtype (torch.dtype, optional): the dtype of the result. Defaults to tn.float64.
        device (torch.device, optional): the device where the approximation will be stored. Defaults to None.
        eval_vect (bool, optional): if True the function is called with a matrix of indices (one multi-index per row), if False it is called for every entry with the indices as separate arguments. Defaults to True.
        rmax (int, optional): the maximum rank kept by the truncation (the enrichment is added on top). Defaults to the maximum possible integer.
        verbose (bool, optional): display debug information to the console. Defaults to False.
        callback (Callable, optional): optional hook invoked at the end of every sweep as
            ``callback(tt, sweep, error)``, where ``tt`` is the current approximation
            (``torchtt.TT``), ``sweep`` is the 0-based sweep index (int) and ``error`` is the
            convergence metric for that sweep (float). If it returns ``False`` the sweeping is
            stopped early; any other return value continues. Useful for logging or custom stopping
            criteria. Defaults to None.

    Returns:
        torchtt.TT: the result.

    """
    entries = function if eval_vect else _entrywise(function, dtype, device)
    settings = Settings(eps=eps, nswp=nswp, rmax=rmax, kick=kick)
    hooks = [] if callback is None else [_LegacyCallback(callback, verbose)]

    result, _ = _cross_interpolate(entries, N, 'dmrg', settings, dtype=dtype, device=device, start=x_start, hooks=hooks,
                                   verbose=verbose)
    return result
