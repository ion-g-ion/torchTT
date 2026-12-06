"""
Shared parts of the cross interpolation methods (AMEn and DMRG): the settings of a run, its state (which also
evaluates the function and counts the evaluations), the blocks of values the methods ask for, how a block is filled
(the sampler) and the hooks that observe and steer a run.

"""
import sys
import torch as tn
import torchtt


class Settings:
    """
    The settings of a cross interpolation run.

    A hook can change them (``state.settings``). The iterations start with the settings as they are after
    ``on_start()`` and take them over again before every step and at the end of every sweep: a change made in
    ``before_step()`` acts on that step, a change in another event from the next step on (``eps`` and ``nswp``
    also in the convergence test at the end of the current sweep).

    Args:
        eps (float, optional): the relative accuracy. Defaults to 1e-9.
        nswp (int, optional): the maximum number of sweeps. Defaults to 20.
        rmax (int or list[int], optional): the maximum rank kept by the truncation. The enrichment is added on
            top of it, so during the iterations the rank can exceed ``rmax`` by the enrichment size. A list gives
            one limit per rank (`d + 1` entries). Defaults to the maximum possible integer.
        rank_cap (int or list[int], optional): hard limit of the rank, enrichment included. A list gives one
            limit per rank. ``None`` means no hard limit. Defaults to None.
        kick (int, optional): the enrichment rank. In the AMEn method this is the rank of the residual, which a
            change during the run can lower but not raise. Defaults to 2.
        kick2 (int, optional): additional random enrichment of the residual (AMEn only). Defaults to 0.
    """

    __slots__ = ('eps', 'nswp', 'rmax', 'rank_cap', 'kick', 'kick2')

    def __init__(self, eps=1e-9, nswp=20, rmax=sys.maxsize, rank_cap=None, kick=2, kick2=0):
        self.eps = eps
        self.nswp = nswp
        self.rmax = rmax
        self.rank_cap = rank_cap
        self.kick = kick
        self.kick2 = kick2

    def __repr__(self):
        return 'Settings(' + ', '.join('%s=%r' % (name, getattr(self, name)) for name in self.__slots__) + ')'


def _tt_entries(cores, indices):
    """
    The entries of a TT tensor at a list of multi-indices.

    Args:
        cores (list[torch.tensor]): the TT cores (3d).
        indices (torch.tensor): the multi-indices as rows of an integer matrix of shape `n x d`.

    Returns:
        torch.tensor: the `n` entries.
    """
    result = cores[0][0, indices[:, 0], :]
    for i in range(1, len(cores)):
        result = tn.einsum('ij,jil->il', result, cores[i][:, indices[:, i], :])
    return result[..., 0]


def _build_one_core_eval_index(I_left, I_curr, I_right, rank_l, rank_r, device):
    nk = I_curr.shape[0]
    n_eval = rank_l * nk * rank_r

    left_rows = tn.arange(rank_l, dtype=tn.int64, device=device).repeat_interleave(nk * rank_r)
    curr_col = I_curr.repeat_interleave(rank_r).repeat(rank_l).reshape(-1, 1)
    right_cols = tn.arange(rank_r, dtype=tn.int64, device=device).repeat(rank_l * nk)

    if I_left.shape[1] > 0:
        I3 = I_left[left_rows, :]
    else:
        I3 = tn.zeros((n_eval, 0), dtype=tn.int64, device=device)

    if I_right.shape[0] > 0:
        I4 = I_right[:, right_cols].t()
    else:
        I4 = tn.zeros((n_eval, 0), dtype=tn.int64, device=device)

    return tn.cat((I3, curr_col, I4), 1).to(dtype=tn.int64)


def _build_two_core_eval_index(Idx_left, Idx_right, rank_l, n_left, n_right, rank_r, device):
    n_eval = rank_l * n_left * n_right * rank_r

    left_rows = tn.arange(rank_l, dtype=tn.int64, device=device).repeat_interleave(n_left * n_right * rank_r)
    i_left = tn.arange(n_left, dtype=tn.int64, device=device).repeat_interleave(n_right * rank_r).repeat(rank_l).reshape(-1, 1)
    i_right = tn.arange(n_right, dtype=tn.int64, device=device).repeat_interleave(rank_r).repeat(rank_l * n_left).reshape(-1, 1)
    right_cols = tn.arange(rank_r, dtype=tn.int64, device=device).repeat(rank_l * n_left * n_right)

    if Idx_left.shape[1] > 0:
        I3 = Idx_left[left_rows, :]
    else:
        I3 = tn.zeros((n_eval, 0), dtype=tn.int64, device=device)

    if Idx_right.shape[0] > 0:
        I4 = Idx_right[:, right_cols].t()
    else:
        I4 = tn.zeros((n_eval, 0), dtype=tn.int64, device=device)

    return tn.cat((I3, i_left, i_right, I4), 1).to(dtype=tn.int64)


class Block:
    """
    A block of values that a cross method asks for.

    The block has one or two free modes (``sites``). The modes before them are fixed to the rows of ``left`` and
    the modes after them to the columns of ``right`` (the pivots). Its entries are ordered as a tensor of shape
    ``shape = (number of left pivots, mode size(s), number of right pivots)``.

    Attributes:
        kind (str): what the method uses the block for: ``'solution'`` (the approximation itself), ``'residual'``
            or ``'enrichment'`` (the last two only in the AMEn method).
        sites (tuple[int]): the free modes: ``(k,)`` or ``(k, k+1)``.
        left (torch.tensor): the left pivots, integer matrix of shape `r_left x k`.
        right (torch.tensor): the right pivots, integer matrix of shape `(d - k - len(sites)) x r_right`.
        shape (tuple[int]): the shape of the block.
        size (int): the number of entries.
        factors (tuple[torch.tensor] or None): the matrices ``(L, R)`` the method applies to the block before it
            truncates it (the DMRG method): ``einsum('ij,jabm,mn->iabn', L, values, R)``. None for the other blocks.
    """

    def __init__(self, state, kind, sites, left, right, factors=None):
        self._state = state
        self.factors = factors
        self.kind = kind
        self.sites = tuple(sites)
        self.left = left.to(device=state.device)
        self.right = right.to(device=state.device)
        rank_l = self.left.shape[0] if self.left.shape[1] > 0 else 1
        rank_r = self.right.shape[1] if self.right.shape[0] > 0 else 1
        self.shape = (rank_l,) + tuple(state.N[k] for k in self.sites) + (rank_r,)
        self.size = 1
        for n in self.shape:
            self.size *= n

    def __repr__(self):
        return 'Block(kind=%r, sites=%r, shape=%r)' % (self.kind, self.sites, self.shape)

    def indices(self, entries=None):
        """
        The multi-indices of the entries of the block.

        Args:
            entries (torch.tensor, optional): positions in the flattened (row-major) block. ``None`` means all of
                them. Defaults to None.

        Returns:
            torch.tensor: integer matrix with one multi-index of the full tensor per row.
        """
        device = self._state.device
        N = self._state.N
        if len(self.sites) == 1:
            I_curr = tn.arange(N[self.sites[0]], dtype=tn.int64, device=device)
            index = _build_one_core_eval_index(self.left, I_curr, self.right, self.shape[0], self.shape[-1], device)
        else:
            index = _build_two_core_eval_index(self.left, self.right, self.shape[0], N[self.sites[0]], N[self.sites[1]],
                                               self.shape[-1], device)
        if entries is None:
            return index
        entries = tn.as_tensor(entries, dtype=tn.int64, device=index.device).reshape(-1)
        return index[entries, :]

    def evaluate(self, entries=None):
        """
        Compute entries of the block from the function. The evaluations are counted.

        Args:
            entries (torch.tensor, optional): positions in the flattened (row-major) block. ``None`` means the
                whole block. Defaults to None.

        Returns:
            torch.tensor: the whole block (of shape ``shape``) or the vector of the requested entries.
        """
        values = self._state.evaluate(self.indices(entries))
        return tn.reshape(values, self.shape) if entries is None else values


class Sampler:
    """
    Fills the blocks a cross method asks for. This class evaluates every entry of a block.

    Subclass it to fill a block from fewer evaluations, for example from a low rank approximation of the block
    built out of some of its entries (obtained with ``block.evaluate(entries)``). The settings of a sampler are
    its own attributes.
    """

    def sample(self, state, block):
        """
        Fill a block.

        Args:
            state (torchtt.interpolate.State): the state of the run.
            block (torchtt.interpolate.Block): the block.

        Returns:
            torch.tensor: the values, of shape ``block.shape``.
        """
        return block.evaluate()

    def cost(self, state, block):
        """
        The number of evaluations ``sample()`` needs for a block (an upper bound is enough). It is used for
        ``state.step_cost``.

        Args:
            state (torchtt.interpolate.State): the state of the run.
            block (torchtt.interpolate.Block): the block.

        Returns:
            int: the number of evaluations.
        """
        return block.size

    def on_change(self, state, what):
        """
        Called when the interpolated tensor changes during the run (``what == 'frame'``: a hook changed the frame
        of the run, ``state.frame``). Values a sampler keeps from earlier blocks are stale then.

        Args:
            state (torchtt.interpolate.State): the state of the run.
            what (str): what changed.
        """


class Hook:
    """
    Base class of the hooks of a cross interpolation run. Override the events you need.

    Every event receives the state of the run (:class:`torchtt.interpolate.State`). A hook reads it, can change
    ``state.settings`` and steers the run with ``state.stop()`` and ``state.keep_going()``. Only ``on_block()``
    returns something. Several hooks are called in the order they were given.

    The two methods differ in their steps (see :class:`torchtt.interpolate.State`), so a hook that relies on
    one of them names it in the class attribute ``methods``.
    """

    #: The methods the hook works with. A run with another method refuses to start.
    methods = ('amen', 'dmrg')

    def on_start(self, state):
        """Called once, before the first sweep."""

    def before_step(self, state):
        """
        Called before every step. ``state.sites`` are the modes of the step and ``state.step_cost`` the number of
        evaluations it will ask for. Calling ``state.stop()`` here ends the run before they are spent.
        """

    def on_block(self, state, block, values):
        """
        Called for every block of values, after the sampler filled it.

        Args:
            state (torchtt.interpolate.State): the state of the run.
            block (torchtt.interpolate.Block): the block.
            values (torch.tensor): the values, of shape ``block.shape``.

        Returns:
            torch.tensor or None: values to use instead (same shape), or ``None`` to keep ``values`` (a hook can
            also change them in place).
        """
        return None

    def after_step(self, state):
        """Called after every step. ``state.step_change`` is the change of the updated block (if measured)."""

    def after_sweep(self, state):
        """
        Called after every sweep. ``state.change`` is the largest change of the sweep and ``state.converged``
        tells if it is below ``state.settings.eps``.
        """

    def on_change(self, state, what):
        """
        Called when the interpolated tensor changes during the run: ``what == 'frame'`` after
        ``state.push_shear()`` and ``state.pop_shear()``. Values kept from earlier evaluations are stale then.
        """

    def on_finish(self, state):
        """Called once at the end. ``state.tt()`` is the result."""


class State:
    """
    The state of a cross interpolation run, as the hooks and the sampler see it.

    A sweep goes over the modes in both directions. The methods differ in their steps:

    * ``'dmrg'``: a step belongs to two neighbouring modes (``sites = (k, k+1)``) and asks for one block of kind
      ``'solution'`` with two free modes. A sweep goes left to right and back.
    * ``'amen'``: a step belongs to one mode (``sites = (k,)``). A sweep first goes right to left, where a step
      asks for a ``'residual'`` block (from the second sweep on), and then left to right, where a step asks for
      a ``'solution'``, a ``'residual'`` and an ``'enrichment'`` block. When the run has converged, a closing
      sweep without residual and enrichment follows.

    Attributes:
        method (str): ``'amen'`` or ``'dmrg'``.
        d (int): the number of modes.
        N (list[int]): the shape of the tensor.
        dtype (torch.dtype): the dtype of the result.
        device (torch.device): the device of the result.
        settings (torchtt.interpolate.Settings): the settings of the run. They can be changed.
        frame (torchtt.functional.Frame): the grid points, the chain of shears and the bases of a run of
            :meth:`torchtt.functional.TTFunction.interpolate` or :meth:`~torchtt.functional.TTFunction.project`.
            None for the other runs.
        sampler (torchtt.interpolate.Sampler): fills the blocks.
        sweep (int): the current sweep (starting with 0).
        direction (str): the direction of the current half sweep: ``'lr'`` (left to right) or ``'rl'``.
        sites (tuple[int]): the modes of the current step: one for AMEn, two for DMRG.
        closing (bool): True during the closing sweep of AMEn (no enrichment, the run ends after it).
        step_cost (int): number of evaluations the current step asks for (an upper bound).
        step_change (float): the relative change of the block updated by the last step (``None`` if the step does
            not measure one).
        change (float): the largest relative change during the last finished sweep. This is what the methods
            compare with ``settings.eps``. It measures how much the approximation moved and is not an error.
        converged (bool): True if ``change`` of the last finished sweep is below ``settings.eps``.
        status (str): how the run ended: ``'converged'``, ``'stopped'`` (a hook asked for it) or ``'max_sweeps'``.
            ``None`` while the run is going.
        stop_reason (str): the reason given to ``stop()``.

    The frame can change during the run (``push_shear()``, ``pop_shear()``). A sweep in which it changed does not count as converged, and the run should not end right
    after a half sweep with a change: the cores built earlier in that half sweep belong to the old frame and are
    only rebuilt in the next one (a warning is issued otherwise).
    """

    def __init__(self, method, function, N, settings, dtype=tn.float64, device=None, frame=None, sampler=None, hooks=(),
                 verbose=False):
        self.method = method
        self.settings = settings
        self.frame = frame
        self.sampler = sampler if sampler is not None else Sampler()
        self.hooks = list(hooks)
        self.verbose = verbose
        self.N = [int(n) for n in N]
        self.d = len(self.N)
        self.dtype = dtype
        self.device = device
        self._function = function
        self._n_evals = 0

        self.sweep = 0
        self.direction = None
        self.sites = None
        self.closing = False
        self.step_cost = 0
        self.step_change = None
        self.change = None
        self.converged = False
        self.status = None
        self.stop_reason = None

        self._stop = False
        self._keep_going = False
        self._ended_converged = False
        self._cores = None
        self._result = None
        self._changed_in_sweep = False
        self._last_change = None
        self._change_stack = []

    # ------------------------------------------------------------------ what hooks read and call

    @property
    def n_evals(self):
        """int: the number of function evaluations so far."""
        return self._n_evals

    @property
    def ranks(self):
        """list[int]: the current TT rank."""
        cores = self._current_cores()
        return [1] + [c.shape[-1] for c in cores]

    @property
    def stopped(self):
        """bool: True if ``stop()`` was called."""
        return self._stop

    def tt(self):
        """
        The current approximation (at the end: the result).

        Returns:
            torchtt.TT: a copy of the approximation.
        """
        return torchtt.TT([c.clone() for c in self._current_cores()])

    def evaluate(self, indices):
        """
        Compute entries of the interpolated tensor. Every value a run uses comes from here, and the evaluations are
        counted in ``n_evals``.

        Args:
            indices (torch.tensor): the multi-indices as rows of an integer matrix of shape `n x d`.

        Raises:
            ValueError: The function did not return one value for every point.

        Returns:
            torch.tensor: the `n` values.
        """
        indices = tn.as_tensor(indices, dtype=tn.int64, device=self.device)
        values = self._function(indices)
        self._n_evals += indices.shape[0]
        if not tn.is_tensor(values):
            values = tn.as_tensor(values)
        if values.numel() != indices.shape[0]:
            raise ValueError('The function has to return one value for every point: it returned %d values for %d points.' % (
                values.numel(), indices.shape[0]))
        return tn.reshape(values, [-1]).to(dtype=self.dtype, device=self.device)

    def stop(self, reason=None):
        """
        Ask the run to end. Called in ``on_start()`` or ``before_step()``, the run ends before the (first) step
        and its evaluations. Called in another event, the current step is finished first. It takes precedence over
        ``keep_going()``.

        Args:
            reason (str, optional): stored in ``stop_reason``. Defaults to None.
        """
        if not self._stop:
            self.stop_reason = reason
        self._stop = True

    def keep_going(self):
        """
        Called in ``after_sweep()``: do not end the run because of ``converged`` after this sweep. The number of
        sweeps stays limited by ``settings.nswp``. It has no effect in the closing sweep of AMEn.
        """
        self._keep_going = True

    def push_shear(self, shear):
        """
        Change the frame of the run: append a shear at the end of its chain (see
        :meth:`torchtt.functional.Frame.push`). The hooks and the sampler get ``on_change(state, 'frame')`` and the
        current sweep does not count as converged.

        Args:
            shear (torchtt.functional.Transform): a shear with stored parameters.

        Raises:
            ValueError: The run has no frame.
        """
        if self.frame is None:
            raise ValueError('This run has no frame (use TTFunction.interpolate or TTFunction.project).')
        self.frame.push(shear)
        self._change_stack.append((self._changed_in_sweep, self._last_change))
        self._changed_in_sweep = True
        self._last_change = (self.sweep, self.direction)
        self._emit_change('frame')

    def pop_shear(self):
        """
        Undo the last ``push_shear()``: the frame is the one before it again, and the sweep counts as converged or
        not as if the shear had not been pushed. The hooks and the sampler get ``on_change(state, 'frame')``.
        """
        self.frame.pop()
        if self._change_stack:
            self._changed_in_sweep, self._last_change = self._change_stack.pop()
        self._emit_change('frame')

    # ------------------------------------------------------------------ used by the methods

    def _current_cores(self):
        if self._result is not None:
            return self._result.cores
        return self._cores()

    def _emit(self, event):
        for hook in self.hooks:
            method = getattr(hook, event, None)
            if method is not None:
                method(self)

    def _emit_change(self, what):
        method = getattr(self.sampler, 'on_change', None)
        if method is not None:
            method(self, what)
        for hook in self.hooks:
            method = getattr(hook, 'on_change', None)
            if method is not None:
                method(self, what)

    def _sample(self, block):
        """Fill a block: the sampler first, then the ``on_block`` events."""
        values = self.sampler.sample(self, block)
        self._check_block(values, block, self.sampler)
        for hook in self.hooks:
            method = getattr(hook, 'on_block', None)
            if method is None:
                continue
            new_values = method(self, block, values)
            if new_values is not None:
                self._check_block(new_values, block, hook)
                values = new_values
        return values.to(dtype=self.dtype, device=self.device)

    @staticmethod
    def _check_block(values, block, source):
        if not tn.is_tensor(values) or tuple(values.shape) != block.shape:
            raise ValueError('%s has to return a tensor of shape %s for %r (got %s).' % (
                type(source).__name__, block.shape, block, tuple(values.shape) if tn.is_tensor(values) else type(values).__name__))

    def _before_step(self, sweep, direction, sites, blocks, closing=False):
        """Returns False if the run has to end before the step."""
        if self._stop:
            # stopped in on_start: no step event
            return False
        self.sweep = sweep
        self.direction = direction
        self.sites = tuple(sites)
        self.closing = closing
        self.step_cost = sum(self.sampler.cost(self, block) for block in blocks)
        self._emit('before_step')
        return not self._stop

    def _after_step(self, step_change=None):
        """Returns False if the run has to end."""
        self.step_change = None if step_change is None else float(step_change)
        self._emit('after_step')
        return not self._stop

    def _after_sweep(self, sweep, change, converged, closing=False):
        """Returns False to end the run, True to go on although converged, None for the default."""
        self.sweep = sweep
        self.sites = None
        self.closing = closing
        self.change = float(change)
        # the approximation of another frame is not a converged approximation of this one
        changed, self._changed_in_sweep = self._changed_in_sweep, False
        self.converged = bool(converged) and not changed
        self._keep_going = False
        self._emit('after_sweep')
        if self._stop:
            return False
        if (self._keep_going or changed) and not closing:
            self._ended_converged = False
            return True
        self._ended_converged = self.converged or closing
        return None


class _LegacyCallback(Hook):
    """The ``callback(tt, sweep, error)`` argument of the older functions, as a hook."""

    def __init__(self, callback, verbose=False):
        self.callback = callback
        self.verbose = verbose

    def after_sweep(self, state):
        if self.callback(state.tt(), state.sweep, state.change) is False:
            if self.verbose:
                print('Callback requested an early stop.')
            state.stop('callback')


class Validate(Hook):
    """
    Hook that measures the error of the approximation on a fixed set of entries after every sweep.

    The convergence test of the cross methods looks at how much the approximation changed during a sweep. This
    hook compares the approximation with function values at entries that are computed once at the start (these
    evaluations are counted) and again when the frame of the run changes. The relative error is ``norm(approximation - values) / norm(values)`` over the set.

    With a tolerance the hook also steers the run: it ends the run as soon as the measured error is below the
    tolerance, and it keeps the run going when the method considers itself converged while the error is still
    above it.

    Example:

        .. code-block:: python

            check = torchtt.interpolate.Validate(n_points=2000, tol=1e-6)
            y = torchtt.TT.interpolate(function, x, eps=1e-8, hooks=[check])
            print(check.error, check.history)

    Args:
        n_points (int, optional): the number of random entries. Defaults to 1000.
        tol (float, optional): the tolerance for the measured error. ``None`` means that the hook only measures.
            Defaults to None.
        indices (torch.tensor, optional): the entries to use (integer matrix with one multi-index per row) instead
            of random ones. Defaults to None.
        seed (int, optional): the seed of the random entries. The hook has its own random generator, so it does
            not change the random numbers of the run. Defaults to 0.

    Attributes:
        error (float): the last measured error. After the run: the error of the returned tensor.
        history (list[float]): the error after every sweep.
        n_evals (int): the number of evaluations spent by the hook.
    """

    def __init__(self, n_points=1000, tol=None, indices=None, seed=0):
        self.n_points = n_points
        self.tol = tol
        self.indices = indices
        self.seed = seed
        self.error = None
        self.history = []
        self.n_evals = 0
        self._given = indices is not None

    def on_start(self, state):
        if self._given:
            indices = tn.as_tensor(self.indices, dtype=tn.int64, device=state.device)
        else:
            generator = tn.Generator().manual_seed(self.seed)
            columns = [tn.randint(0, n, (self.n_points,), generator=generator, dtype=tn.int64) for n in state.N]
            indices = tn.stack(columns, 1).to(state.device)
        self.indices = indices
        self._values = state.evaluate(indices)
        self._norm = tn.linalg.norm(self._values)
        self.n_evals = indices.shape[0]
        self.error = None
        self.history = []

    def measure(self, tt):
        """
        The relative error of a TT tensor on the entries of the hook.

        Args:
            tt (torchtt.TT): the tensor.

        Returns:
            float: the error.
        """
        difference = tn.linalg.norm(_tt_entries(tt.cores, self.indices) - self._values)
        return float(difference / self._norm) if self._norm > 0 else float(difference)

    def on_change(self, state, what):
        # the values belong to the old frame: evaluate them again
        self._values = state.evaluate(self.indices)
        self._norm = tn.linalg.norm(self._values)
        self.n_evals += self.indices.shape[0]

    def after_sweep(self, state):
        self.error = self.measure(state.tt())
        self.history.append(self.error)
        if self.tol is None:
            return
        if self.error <= self.tol:
            state.stop('validation error %.3e is below the tolerance %.3e' % (self.error, self.tol))
        elif state.converged:
            state.keep_going()

    def on_finish(self, state):
        self.error = self.measure(state.tt())
