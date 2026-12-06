"""
AMEN approximation skeleton for tensor computations.
"""
import torch as tn
import torchtt
from torchtt._decomposition import QR, SVD, rl_orthogonal, _bond_limit, _randn
import numpy as np
import datetime
import opt_einsum as oe


def _rank_chop_torch(s, eps):
    if tn.linalg.norm(s) == 0.0:
        return 1

    eps = tn.as_tensor(eps, dtype=s.dtype, device=s.device)
    if eps <= 0.0:
        return s.numel()

    sc = tn.cumsum(tn.abs(tn.flip(s, dims=[0]))**2, dim=0)
    sc = tn.flip(sc, dims=[0])
    r = int(tn.argmax((sc < eps**2).to(tn.int64)).item())
    r = r if r > 0 else 1
    return s.numel() if sc[-1] > eps**2 else r


class AmenParameters:
    """
    The parameters of an :func:`amen_approx` run. The skeleton builds them from its arguments and looks them up at
    every use, so :meth:`AmenCallbacks.update_parameters` can change them while the run is going.

    Attributes:
        nswp (int): the maximum number of sweeps.
        eps (float): the tolerance.
        rmax (int or list[int]): the maximum rank kept by the truncation (a list gives one limit per rank).
        rank_cap (int or list[int]): hard limit of the rank, enrichment included (None for no limit).
        kickrank (int): the rank of the residual, which is also the enrichment rank. The residual keeps the rank
            it has, so a change can lower it but not raise it.
        kick2 (int): additional random enrichment of the residual.
    """

    __slots__ = ('nswp', 'eps', 'rmax', 'rank_cap', 'kickrank', 'kick2')

    def __init__(self, nswp, eps, rmax, rank_cap, kickrank, kick2):
        self.nswp = nswp
        self.eps = eps
        self.rmax = rmax
        self.rank_cap = rank_cap
        self.kickrank = kickrank
        self.kick2 = kick2

    def __repr__(self):
        return 'AmenParameters(' + ', '.join('%s=%r' % (name, getattr(self, name)) for name in self.__slots__) + ')'

    def _check(self):
        """Reject values the method cannot run with."""
        if self.kickrank < 1:
            raise ValueError('The enrichment rank `kickrank` has to be at least 1 (got %r).' % (self.kickrank,))
        if self.kick2 < 0:
            raise ValueError('`kick2` has to be at least 0 (got %r).' % (self.kick2,))
        _check_rank_limit('rmax', self.rmax)
        _check_rank_limit('rank_cap', self.rank_cap)


def _check_rank_limit(name, limit):
    if limit is not None and min(limit if isinstance(limit, (list, tuple)) else [limit]) < 1:
        raise ValueError('`%s` has to be at least 1 (got %r).' % (name, limit))


class AmenCallbacks:
    """
    Interface for providing task-specific operations to the generic AMEN approximation skeleton.
    """
    def compute_z_bck(self, k, state_dict, x_cores, z_cores):
        raise NotImplementedError

    def update_phis_bck(self, k, state_dict, x_cores, z_cores, swp, last):
        raise NotImplementedError

    def compute_x_fwd(self, k, state_dict, x_cores, z_cores):
        raise NotImplementedError

    def compute_z_fwd(self, k, state_dict, x_cores, z_cores, u, v):
        raise NotImplementedError

    def compute_enrichment(self, k, state_dict, x_cores, z_cores, u, v):
        raise NotImplementedError

    def update_phis_fwd(self, k, state_dict, x_cores, z_cores, swp, last):
        raise NotImplementedError

    def pre_orthogonalize_bck(self, k, state_dict, x_cores, z_cores, swp, last):
        """Optional hook to execute before right-to-left core orthogonalization"""
        pass

    def compute_norm_bck(self, k, state_dict, x_cores, z_cores, swp, last):
        """Optional hook to extract current_norm during right-to-left sweep"""
        return None

    def pre_orthogonalize_fwd(self, k, state_dict, x_cores, z_cores, swp, last, v):
        """Optional hook to execute before left-to-right core orthogonalization"""
        pass

    def before_step(self, k, direction, state_dict, x_cores, z_cores, swp, last):
        """
        Optional event before the step at the core ``k`` (``direction`` is ``'rl'`` or ``'lr'``).
        Return False to end the run before the step.
        """
        return None

    def after_step(self, k, direction, state_dict, x_cores, z_cores, swp, last, dx):
        """
        Optional event after the step at the core ``k``. ``dx`` is the relative change of the core
        (None in the right-to-left half). Return False to end the run.
        """
        return None

    def after_sweep(self, state_dict, x_cores, z_cores, swp, last, max_dx, converged):
        """
        Optional event after a sweep. Return False to end the run, True to continue with a regular
        sweep although ``converged`` (it would otherwise be followed by the closing sweep).
        """
        return None

    def update_parameters(self, params):
        """
        Optional: change the parameters of the run (:class:`AmenParameters`) in place. It is called before every
        step (after ``before_step``) and at the end of every sweep, before the convergence test and after
        ``after_sweep``.
        """
        pass


def amen_approx(M, N, d, x_cores, rx, rz, state_dict, callbacks: AmenCallbacks,
                nswp=22, eps=1e-10, rmax=1024, kickrank=4, kick2=0, verbose=False, callback=None,
                rank_cap=None, generator=None):
    """
    General Alternating Minimal Energy (AMEN) approximation algorithm.

    Args:
        M (list[int]): row mode dimensions.
        N (list[int]): column mode dimensions.
        d (int): number of dimensions.
        x_cores (list[torch.tensor]): initial approximation cores.
        rx (list[int]): initial approximation ranks.
        rz (list[int]): initial enrichment ranks.
        state_dict (dict): state variables like Phis, norms, and evaluation grids.
        callbacks (AmenCallbacks): callback interface for task-specific steps.
        nswp (int): number of sweeps.
        eps (float): tolerance.
        rmax (list[int] or int): maximum rank allowed.
        kickrank (int): rank enlargement for error approximation.
        kick2 (int): additional random enrichment for Z.
        verbose (bool): output debug info.
        callback (Callable, optional): optional hook invoked at the end of every sweep as
            ``callback(tt, sweep, error)``, where ``tt`` is the current approximation
            (``torchtt.TT``), ``sweep`` is the 0-based sweep index (int) and ``error`` is the
            convergence metric for that sweep (float). If it returns ``False`` the sweeping is
            stopped early; any other return value continues. Useful for logging or custom stopping
            criteria. Defaults to None.
        rank_cap (list[int] or int, optional): hard limit of the rank that includes the enrichment (``rmax``
            only limits the truncation). Defaults to None (no limit).
        generator (torch.Generator, optional): source of the random numbers (the global random stream if
            None). Defaults to None.
    """
    dtype = x_cores[0].dtype
    device = x_cores[0].device

    # the arguments as an object the callbacks can change during the run
    params = AmenParameters(nswp=nswp, eps=eps, rmax=rmax, rank_cap=rank_cap, kickrank=kickrank, kick2=kick2)
    params._check()

    def update_parameters():
        callbacks.update_parameters(params)
        params._check()

    if generator is None:
        z_tt_cores = torchtt.random([(m, n) for m, n in zip(M, N)], rz, dtype, device=device).cores
    else:
        z_tt_cores = [_randn([rz[i], M[i], N[i], rz[i+1]], dtype, device, generator) for i in range(d)]
    z_cores = [tn.reshape(c, [c.shape[0], -1, c.shape[-1]]) for c in z_tt_cores]
    z_cores, rz = rl_orthogonal(z_cores, rz, False)
    z_cores = [tn.reshape(c, [c.shape[0], m, -1, c.shape[-1]]) for c, m in zip(z_cores, M)]

    last = False
    normx = np.ones((d-1))
    state_dict['normx'] = normx

    if verbose:
        print('Starting AMEn approximation with:\n\tepsilon: %g\n\tsweeps: %d\n' % (params.eps, params.nswp))

    stop = False
    swp = 0
    while swp < params.nswp:
        if verbose:
            print('\nStarting sweep %d %s...' % (swp+1, "(last one) " if last else ""))
            tme_sweep = datetime.datetime.now()

        # ---------------- Right-to-Left Sweep ----------------
        for k in range(d-1, 0, -1):
            if callbacks.before_step(k, 'rl', state_dict, x_cores, z_cores, swp, last) is False:
                stop = True
                break
            update_parameters()

            if not last:
                if swp > 0:
                    cz_new = callbacks.compute_z_bck(k, state_dict, x_cores, z_cores)
                    _, _, vz = SVD(tn.reshape(cz_new, [cz_new.shape[0], -1]))
                    cz_new = vz[:min(params.kickrank, vz.shape[0]), :].t()
                    if k < d-1:
                        cz_new = tn.cat((cz_new, _randn((cz_new.shape[0], params.kick2), dtype, device, generator)), 1)
                else:
                    cz_new = tn.reshape(z_cores[k], [rz[k], -1]).t()

                qz, _ = QR(cz_new)
                rz[k] = qz.shape[1]
                z_cores[k] = tn.reshape(qz.t(), [rz[k], M[k], N[k], rz[k+1]])

            # pre_orthogonalize hook
            callbacks.pre_orthogonalize_bck(k, state_dict, x_cores, z_cores, swp, last)

            compute_x_bck = getattr(callbacks, 'compute_x_bck', None)
            use_x_bck = callable(compute_x_bck) and state_dict.get('enable_x_bck', True)
            if use_x_bck:
                solution_now, _ = callbacks.compute_x_bck(k, state_dict, x_cores, z_cores)
                core = tn.reshape(solution_now, [rx[k], M[k]*N[k]*rx[k+1]]).t()
                Qmat, Rmat = QR(core)
            else:
                core = tn.reshape(x_cores[k], [rx[k], M[k]*N[k]*rx[k+1]]).t()
                Qmat, Rmat = QR(core)

            # Direct matrix product on the last dimension is faster than einsum / opt_einsum
            core_prev = x_cores[k-1] @ Rmat.T
            rx[k] = Qmat.shape[1]

            x_cores[k] = tn.reshape(Qmat.t(), [rx[k], M[k], N[k], rx[k+1]])
            x_cores[k-1] = core_prev[:]

            current_norm = callbacks.compute_norm_bck(k, state_dict, x_cores, z_cores, swp, last)
            
            if current_norm is not None:
                normx_val = current_norm.item() if isinstance(current_norm, tn.Tensor) else current_norm
                normx[k-1] = normx[k-1] * normx_val
                state_dict['normx'] = normx

            callbacks.update_phis_bck(k, state_dict, x_cores, z_cores, swp, last)

            if callbacks.after_step(k, 'rl', state_dict, x_cores, z_cores, swp, last, None) is False:
                stop = True
                break

        if stop:
            break

        max_dx = 0

        # ---------------- Left-to-Right Sweep ----------------
        for k in range(d):
            if callbacks.before_step(k, 'lr', state_dict, x_cores, z_cores, swp, last) is False:
                stop = True
                break
            update_parameters()

            if verbose:
                print('\tCore', k)
            previous_solution = x_cores[k]

            solution_now, norm_solution = callbacks.compute_x_fwd(k, state_dict, x_cores, z_cores)
            if solution_now.shape != previous_solution.shape:
                solution_now = tn.reshape(solution_now, previous_solution.shape)

            dx = tn.linalg.norm(solution_now - previous_solution) / tn.linalg.norm(solution_now)
            if verbose:
                print('\t\tdx = %g' % (dx))

            max_dx = max(dx, max_dx)

            solution_now = tn.reshape(solution_now, [rx[k]*M[k]*N[k], rx[k+1]])

            rank_cap = _bond_limit(params.rank_cap, k+1)
            if k < d-1:
                u, s, v = SVD(solution_now)
                r = _rank_chop_torch(s, norm_solution * params.eps / (d**(0.5 if last else 1.5)))
                r = min([r, tn.numel(s), _bond_limit(params.rmax, k+1)])
                if rank_cap is not None:
                    r = min(r, rank_cap)
            else:
                u, v = QR(solution_now)
                r = u.shape[1]
                s = tn.ones(r, dtype=dtype, device=device)

            u = u[:, :r]
            v = v[:, :r] * s[:r][None, :]

            # When rx[k]*M[k]*N[k] < rx[k+1], the SVD produces fewer rows in v
            # than rx[k+1].  Pad with zeros so that the enrichment concatenation
            # (which assumes v has rx[k+1] rows) stays consistent.
            if v.shape[0] < rx[k+1]:
                v = tn.cat((v, tn.zeros([rx[k+1] - v.shape[0], v.shape[1]], dtype=dtype, device=device)), 0)

            if not last:
                cz_new = callbacks.compute_z_fwd(k, state_dict, x_cores, z_cores, u, v)
                uz, _, _ = SVD(tn.reshape(cz_new, [rz[k]*M[k]*N[k], rz[k+1]]))
                cz_new = uz[:, :min(params.kickrank, uz.shape[1])]
                if k < d-1:
                    cz_new = tn.cat((cz_new, _randn((cz_new.shape[0], params.kick2), dtype, device, generator)), 1)

                qz, _ = QR(cz_new)
                rz[k+1] = qz.shape[1]
                z_cores[k] = tn.reshape(qz, [rz[k], M[k], N[k], rz[k+1]])

            if k < d-1:
                callbacks.pre_orthogonalize_fwd(k, state_dict, x_cores, z_cores, swp, last, v)

                # with a hard rank limit the enrichment only gets the room the truncation left
                n_room = None if rank_cap is None else rank_cap - u.shape[1]
                if not last and (n_room is None or n_room > 0):
                    uk = callbacks.compute_enrichment(k, state_dict, x_cores, z_cores, u, v)
                    uk = tn.reshape(uk, [u.shape[0], -1])
                    if n_room is not None and uk.shape[1] > n_room:
                        # keep the dominant directions of the enrichment
                        uk_u, uk_s, _ = SVD(uk)
                        uk = uk_u[:, :n_room] * uk_s[:n_room][None, :]
                    u, Rmat = QR(tn.cat((u, uk), 1))
                    r_add = uk.shape[-1]
                    v = tn.cat((v, tn.zeros([rx[k+1], r_add], dtype=dtype, device=device)), 1)
                    v = v @ Rmat.t()

                r = u.shape[1]
                # Reshape + matmul is faster than einsum / opt_einsum because it avoids overhead in tight loops
                v = tn.reshape(v.t() @ tn.reshape(x_cores[k+1], [v.shape[0], -1]),
                               [v.shape[1], x_cores[k+1].shape[1], x_cores[k+1].shape[2], x_cores[k+1].shape[3]])



                x_cores[k] = tn.reshape(u, [rx[k], M[k], N[k], r])
                x_cores[k+1] = tn.reshape(v, [r, M[k+1], N[k+1], rx[k+2]])
                rx[k+1] = r

                callbacks.update_phis_fwd(k, state_dict, x_cores, z_cores, swp, last)

            else:
                x_cores[k] = tn.reshape((u * s[:r][None, :]) @ v[:r, :].t(), [rx[k], M[k], N[k], rx[k+1]])

            if callbacks.after_step(k, 'lr', state_dict, x_cores, z_cores, swp, last, dx) is False:
                stop = True
                break

        if stop:
            break

        if verbose:
            print('Solution rank is', rx)
            print('Maxdx ', max_dx)
            tme_sweep = datetime.datetime.now() - tme_sweep
            print('Time ', tme_sweep)

        if callback is not None:
            if all(m == 1 for m in M):
                cb_cores = [tn.reshape(c, [c.shape[0], c.shape[2], c.shape[3]]) for c in x_cores]
            else:
                cb_cores = [c.clone() for c in x_cores]
            if callback(torchtt.TT(cb_cores), swp, float(max_dx)) is False:
                if verbose:
                    print('Callback requested an early stop.')
                break

        update_parameters()
        converged = bool(max_dx < params.eps)
        control = callbacks.after_sweep(state_dict, x_cores, z_cores, swp, last, max_dx, converged)
        if control is False:
            break
        update_parameters()

        if last:
            break

        if converged and control is not True:
            last = True

        swp += 1

    return x_cores, rx
