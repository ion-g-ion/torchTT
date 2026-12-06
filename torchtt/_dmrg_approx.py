"""
Two-site (DMRG) approximation skeleton used by the cross interpolation.

The skeleton owns the sweeps, the splitting of the two-site block by a truncated SVD, the random enrichment and the
stopping. Everything that depends on the problem comes from a :class:`DmrgCallbacks` object. It is cut out of the
DMRG cross interpolation and is not meant as a general DMRG driver (`dmrg_matvec` sweeps differently).
"""
import sys
import numpy as np
import torch as tn
from torchtt._decomposition import QR, SVD, _bond_limit, _randn
from torchtt._amen_approx import _rank_chop_torch, _check_rank_limit


class DmrgParameters:
    """
    The parameters of a :func:`dmrg_approx` run. The skeleton builds them from its arguments and looks them up at
    every use, so :meth:`DmrgCallbacks.update_parameters` can change them while the run is going.

    Attributes:
        nswp (int): the maximum number of sweeps.
        eps (float): the tolerance.
        rmax (int or list[int]): the maximum rank kept by the truncation (a list gives one limit per rank).
        rank_cap (int or list[int]): hard limit of the rank, enrichment included (None for no limit).
        kick (int): the number of random directions added after the truncation.
    """

    __slots__ = ('nswp', 'eps', 'rmax', 'rank_cap', 'kick')

    def __init__(self, nswp, eps, rmax, rank_cap, kick):
        self.nswp = nswp
        self.eps = eps
        self.rmax = rmax
        self.rank_cap = rank_cap
        self.kick = kick

    def __repr__(self):
        return 'DmrgParameters(' + ', '.join('%s=%r' % (name, getattr(self, name)) for name in self.__slots__) + ')'

    def _check(self):
        """Reject values the method cannot run with."""
        if self.kick < 0:
            raise ValueError('The enrichment rank `kick` has to be at least 0 (got %r).' % (self.kick,))
        _check_rank_limit('rmax', self.rmax)
        _check_rank_limit('rank_cap', self.rank_cap)


class DmrgCallbacks:
    """
    Interface for providing the task-specific operations to the two-site approximation skeleton.
    """

    def initialize(self, state_dict, cores, rank):
        """Prepare the cores and the interface data before the first sweep (the cores are left-orthogonal)."""
        raise NotImplementedError

    def compute_supercore(self, k, direction, state_dict, cores, rank):
        """The new two-site block of the modes ``k, k+1`` as a 4d tensor, in the gauge where it is truncated."""
        raise NotImplementedError

    def current_supercore(self, k, state_dict, cores, rank):
        """The same block computed from the current cores, in the same gauge (used to measure the change)."""
        raise NotImplementedError

    def split(self, k, direction, state_dict, cores, rank, U, V):
        """Compute the cores ``k`` and ``k+1`` from the factors of the block and update the interface data."""
        raise NotImplementedError

    def before_step(self, k, direction, state_dict, cores, rank, swp):
        """Optional event before the step of the modes ``k, k+1``. Return False to end the run before it."""
        return None

    def after_step(self, k, direction, state_dict, cores, rank, swp, err):
        """Optional event after a step. Return False to end the run."""
        return None

    def after_sweep(self, state_dict, cores, rank, swp, max_err, converged):
        """
        Optional event after a sweep. Return False to end the run, True to continue although ``converged``.
        """
        return None

    def update_parameters(self, params):
        """
        Optional: change the parameters of the run (:class:`DmrgParameters`) in place. It is called before every
        step (after ``before_step``) and at the end of every sweep, before the convergence test and after
        ``after_sweep``.
        """
        pass


def dmrg_approx(N, d, cores, rank, state_dict, callbacks: DmrgCallbacks,
                nswp=20, eps=1e-9, rmax=sys.maxsize, kick=2, verbose=False, rank_cap=None, generator=None):
    """
    Two-site alternating approximation with random enrichment.

    Every sweep visits the pairs of neighbouring modes from left to right and back. For each pair the callbacks
    deliver the two-site block, which is split by a truncated SVD and enriched with random directions.

    Args:
        N (list[int]): mode dimensions.
        d (int): number of dimensions.
        cores (list[torch.tensor]): initial approximation cores (left-orthogonal). Updated in place.
        rank (list[int]): initial approximation ranks. Updated in place.
        state_dict (dict): state variables shared with the callbacks (interface matrices, index sets).
        callbacks (DmrgCallbacks): callback interface for the task-specific steps.
        nswp (int): number of sweeps.
        eps (float): tolerance.
        rmax (int or list[int]): maximum rank kept by the truncation (a list gives one limit per rank).
        kick (int): number of random directions added after the truncation.
        verbose (bool): output debug info.
        rank_cap (int or list[int], optional): hard limit of the rank that includes the enrichment (``rmax`` only
            limits the truncation). Defaults to None (no limit).
        generator (torch.Generator, optional): source of the random enrichment (the global random stream if
            None). Defaults to None.

    Returns:
        tuple[list[torch.tensor], list[int]]: the cores and the ranks.
    """
    dtype = cores[0].dtype
    device = cores[0].device

    # the arguments as an object the callbacks can change during the run
    params = DmrgParameters(nswp=nswp, eps=eps, rmax=rmax, rank_cap=rank_cap, kick=kick)
    params._check()

    def update_parameters():
        callbacks.update_parameters(params)
        params._check()

    callbacks.initialize(state_dict, cores, rank)

    stop = False
    swp = 0
    while swp < params.nswp and not stop:

        max_err = 0.0
        if verbose:
            print('Sweep %d: ' % (swp+1))

        for direction in ('lr', 'rl'):
            for k in (range(d-1) if direction == 'lr' else range(d-2, -1, -1)):
                if callbacks.before_step(k, direction, state_dict, cores, rank, swp) is False:
                    stop = True
                    break
                update_parameters()

                if verbose:
                    print('\t%s supercore %d,%d' % (direction.upper(), k+1, k+2))

                supercore = callbacks.compute_supercore(k, direction, state_dict, cores, rank)
                rank[k] = supercore.shape[0]
                rank[k+2] = supercore.shape[3]
                supercore = tn.reshape(supercore, [supercore.shape[0]*supercore.shape[1], -1])

                # split the super core with svd
                U, S, V = SVD(supercore)
                rnew = _rank_chop_torch(S, tn.linalg.norm(S)*params.eps/np.sqrt(d-1))+1
                rnew = min(S.shape[0], rnew)
                rnew = min(_bond_limit(params.rmax, k+1), rnew)
                n_kick = params.kick
                rank_cap = _bond_limit(params.rank_cap, k+1)
                if rank_cap is not None:
                    # hard limit: the enrichment only gets the room the truncation left
                    rnew = min(rank_cap, rnew)
                    n_kick = max(0, min(n_kick, rank_cap - rnew))
                U = U[:, :rnew]
                S = S[:rnew]
                V = V[:rnew, :]

                # kick the rank
                if direction == 'lr':
                    V = S[:, None] * V
                    UK = _randn((U.shape[0], n_kick), dtype, device, generator)
                    U, Rtemp = QR(tn.cat((U, UK), 1))
                    # Rtemp always has rnew+kick columns, but QR is rank limited: when the
                    # enriched block has fewer rows than columns, U (and hence the new rank)
                    # is narrower. V has to be padded to match Rtemp's columns, not U's.
                    radd = Rtemp.shape[1] - rnew
                    if radd > 0:
                        V = tn.cat((V, tn.zeros((radd, V.shape[1]), dtype=dtype, device=device)), 0)
                    V = Rtemp @ V
                else:
                    U = U * S[None, :]
                    VK = _randn((n_kick, V.shape[1]), dtype, device, generator)
                    V, Rtemp = QR(tn.cat((V, VK), 0).t())
                    radd = Rtemp.shape[1] - rnew
                    if radd > 0:
                        U = tn.cat((U, tn.zeros((U.shape[0], radd), dtype=dtype, device=device)), 1)
                    U = U @ Rtemp.T
                    V = V.t()

                # compute err (dx)
                super_prev = callbacks.current_supercore(k, state_dict, cores, rank)
                err = tn.linalg.norm(supercore.flatten()-super_prev.flatten())/tn.linalg.norm(supercore)
                max_err = max(max_err, err)

                # update the rank
                if verbose:
                    print('\t\trank updated %d -> %d, local error %e' % (rank[k+1], U.shape[1], err))
                rank[k+1] = U.shape[1]

                callbacks.split(k, direction, state_dict, cores, rank, U, V)

                if callbacks.after_step(k, direction, state_dict, cores, rank, swp, err) is False:
                    stop = True
                    break
            if stop:
                break
        if stop:
            break

        # exit condition
        update_parameters()
        converged = bool(max_err < params.eps)
        control = callbacks.after_sweep(state_dict, cores, rank, swp, max_err, converged)
        if control is False:
            break
        update_parameters()

        if converged and control is not True:
            if verbose:
                print('Max error %e < %e  ---->  DONE' % (max_err, params.eps))
            break
        else:
            if verbose:
                print('Max error %g' % (max_err))

        swp += 1

    return cores, rank
