"""
Continuous functions of several variables with the coefficients of a basis expansion stored in the TT format.

A :class:`TTFunction` is :math:`f(x) = g(T(x))`. The map :math:`T` is an optional chain of shears from the original
coordinates :math:`x` to the frame :math:`z`, and :math:`g` is a tensor product basis expansion in the frame.
:class:`Frame` holds the grid, the chain and the bases of the cross interpolation that builds such a function.

"""
import copy
import sys
import torch as tn
import torchtt
from torchtt._cross import Settings
from torchtt.interpolate import _cross_interpolate, _check_run_arguments, _hook_list, _rank_limits
from .transforms import Transform, ComposedTransform

__all__ = ['TTFunction', 'Frame']


def _apply_modes(cores, matrices):
    """The TT cores after the linear map ``matrices[k]`` (shape `m x n_k`) on every mode (None leaves a mode as it is)."""
    return [c if M is None else tn.einsum('mn,rns->rms', M.to(dtype=c.dtype, device=c.device), c)
            for c, M in zip(cores, matrices)]


def _solve_modes(cores, matrices):
    """The TT cores after the linear map ``inverse(matrices[k])`` on every mode."""
    result = []
    for c, M in zip(cores, matrices):
        r, n, s = c.shape
        rhs = c.permute(1, 0, 2).reshape(n, r * s)
        sol = tn.linalg.solve(M.to(dtype=c.dtype, device=c.device), rhs)
        result.append(sol.reshape(n, r, s).permute(1, 0, 2).contiguous())
    return result


def _same_basis(a, b):
    """True if the two univariate bases are the same functions."""
    if a is b:
        return True
    if type(a) is not type(b) or a.n != b.n or repr(a) != repr(b):
        return False
    for attribute in ('knots', '_centers', '_sigmas'):
        u, v = getattr(a, attribute, None), getattr(b, attribute, None)
        if (u is None) != (v is None):
            return False
        if u is not None and (u.shape != v.shape or not tn.equal(u.detach().cpu().double(), v.detach().cpu().double())):
            return False
    return True


def _same_transform(s, t):
    """True if the two transformations are the same map for the same parameters."""
    if s is t:
        return True
    if type(s) is not type(t) or getattr(s, 'dim', None) != getattr(t, 'dim', None):
        return False
    simple = (bool, int, float, str, tuple, type(None))
    if {k: v for k, v in vars(s).items() if not k.startswith('_') and isinstance(v, simple)} != \
       {k: v for k, v in vars(t).items() if not k.startswith('_') and isinstance(v, simple)}:
        return False
    ps, pt = getattr(s, 'stored_params', None), getattr(t, 'stored_params', None)
    if (ps is None) != (pt is None):
        return False
    if ps is not None and (ps.shape != pt.shape or not tn.equal(ps.detach().cpu().double(), pt.detach().cpu().double())):
        return False
    cs, ct = dict(s.named_children()), dict(t.named_children())
    return cs.keys() == ct.keys() and all(_same_transform(cs[k], ct[k]) for k in cs)


def _same_frame(s, t):
    """True if the two chains (None for no chain) are the same map."""
    if s is None or t is None:
        return s is None and t is None
    return _same_transform(s, t)


def _probe_points(nodes, n, generator_seed=0):
    """`n` points of the grid of nodes, chosen with a fixed seed (the global random stream is not used)."""
    gen = tn.Generator().manual_seed(generator_seed)
    columns = [nd[tn.randint(0, nd.shape[0], (n,), generator=gen).to(nd.device)] for nd in nodes]
    return tn.stack(columns, dim=1)


def _check_frame(transform, d, dtype, device, nodes):
    """
    Check the chain of a function. A chain whose parameters have another dtype or device is copied and converted.

    Raises:
        ValueError: The chain has the wrong dimension, no stored parameters or a Jacobian that is not 1.

    Returns:
        torchtt.functional.Transform or None: the chain.
    """
    if transform is None:
        return None
    if getattr(transform, 'dim', None) != d:
        raise ValueError('The transform acts on %s coordinates, the function has %d.' % (getattr(transform, 'dim', None), d))
    params = transform.params
    if params is None:
        raise ValueError('The transform has to store its parameters, for example TriangularShear(3, params=[...]).')
    if params.dtype != dtype or params.device != tn.device(device):
        transform = copy.deepcopy(transform).to(dtype=dtype, device=device)
    with tn.no_grad():
        _, det = transform(_probe_points(nodes, 8))
    det = tn.as_tensor(det, dtype=dtype)
    if not tn.allclose(det, tn.ones_like(det), rtol=0, atol=1e-10):
        raise ValueError('The transform must have unit Jacobian (a shear or a chain of shears): its determinant is not 1.')
    return transform


def _quadrature_rules(basis, quadrature):
    """
    One quadrature rule `(points, weights)` per coordinate.

    Args:
        basis (list[torchtt.functional.BaseBasis]): the bases.
        quadrature (None, int or list): None uses ``deg + 1`` Gauss points per knot interval of every basis, an int that
            many points per interval, a list gives one rule (a pair of points and weights) or one int per coordinate.

    Raises:
        ValueError: A basis has no quadrature rule and none was given.
    """
    if quadrature is None or isinstance(quadrature, int):
        quadrature = [quadrature] * len(basis)
    if len(quadrature) != len(basis):
        raise ValueError('One quadrature rule per coordinate is needed (%d), got %d.' % (len(basis), len(quadrature)))
    rules = []
    for b, q in zip(basis, quadrature):
        if q is None or isinstance(q, int):
            if not hasattr(b, 'quadrature'):
                raise ValueError('The basis %r has no quadrature rule: pass the points and weights in `quadrature`.' % (b,))
            q = b.quadrature(getattr(b, 'deg', 1) + 1 if q is None else q)
        rules.append((tn.as_tensor(q[0]), tn.as_tensor(q[1])))
    return rules


def _projection_maps(basis, rules):
    """
    The maps from values on the quadrature grid to coefficients and the basis values on the grid.

    For every coordinate the map is ``M^{-1} B^T W`` with the basis values ``B`` at the quadrature points, the weights
    ``W`` and ``M = B^T W B``: the weighted least-squares fit on the grid. ``M`` is the mass matrix whenever the rule
    integrates products of basis functions exactly (the default rule for B-splines does).

    Raises:
        ValueError: A rule has non-positive weights or too few points to determine the coefficients.

    Returns:
        tuple[list[torch.Tensor], list[torch.Tensor]]: the maps (shape `n x Q`) and the basis values (shape `Q x n`).
    """
    maps, evals = [], []
    for k, (b, (p, w)) in enumerate(zip(basis, rules)):
        if (w <= 0).any():
            raise ValueError('The quadrature weights of coordinate %d have to be positive.' % k)
        Bq = b(p).t().to(p.dtype)
        WB = w[:, None] * Bq
        if p.shape[0] < b.n or tn.linalg.matrix_rank(Bq) < b.n:
            raise ValueError('The quadrature rule of coordinate %d has too few points to determine the %d coefficients.' % (k, b.n))
        maps.append(tn.linalg.solve(Bq.t() @ WB, WB.t()))
        evals.append(Bq)
    return maps, evals


def _values_on_grid(function, points):
    """The frame values of a TTFunction on the tensor grid of `points` (one vector per coordinate): no evaluations."""
    return torchtt.TT(_apply_modes(function.coeffs.cores,
                                   [b(p.to(function.dtype)).t() for b, p in zip(function._basis, points)]))


def _start_values(start, d, transform, points):
    """
    The initial approximation of a cross run on the grid of `points`.

    A TT tensor is used as it is. A TTFunction with the requested chain (any bases) is evaluated on the grid.

    Raises:
        ValueError: The TTFunction has another number of variables or another chain.
    """
    if not isinstance(start, TTFunction):
        return start
    if start.d != d or not _same_frame(start._transform, transform):
        raise ValueError('The initial function has other shears than the ones requested.')
    return _values_on_grid(start, points)


class _Restricted(Transform):
    """
    The part of a chain that acts on some of the coordinates, for a chain that does not mix them with the others.

    The left-out coordinates are set to 0 before the chain is applied: they do not influence the kept ones.
    """

    def __init__(self, base, kept, d_full):
        super().__init__(len(kept))
        self.base = base
        self.kept = tuple(kept)
        self.d_full = d_full

    def input_requirement(self):
        return self.base.input_requirement()

    @property
    def params(self):
        return self.base.params

    def extra_repr(self):
        return 'kept=%s' % (self.kept,)

    def _pad(self, y):
        full = tn.zeros(y.shape[:-1] + (self.d_full,), dtype=y.dtype, device=y.device)
        full[..., list(self.kept)] = y
        return full

    def forward(self, x, params=None):
        z, _ = self.base(self._pad(x), params)
        return z[..., list(self.kept)], 1.0

    def inverse(self, z, params=None):
        return self.base.inverse(self._pad(z), params)[..., list(self.kept)]


class Frame:
    """
    The frame of a cross interpolation run of :meth:`TTFunction.interpolate` and :meth:`TTFunction.project`: the
    grid points of the frame coordinates, the chain of shears to them and the bases. Hooks and samplers find it in
    ``state.frame``.

    The entry with the multi-index `i` of the interpolated tensor is the function at the original point
    :math:`x = T^{-1}(z_i)`, where :math:`z_i` has the coordinates ``nodes[k][i[k]]`` (see :meth:`points`).

    The chain can grow during a run: a hook appends a shear with ``state.push_shear()`` (which calls :meth:`push`)
    and removes it again with ``state.pop_shear()``. With the bases and the fitting maps a hook can model a block
    as a function of the frame coordinates (``fit[k] @ values`` gives coefficients along coordinate `k`).

    Args:
        nodes (list[torch.Tensor]): the grid points of every frame coordinate.
        transform (torchtt.functional.Transform, optional): the chain from `x` to `z`, with stored parameters.
            Defaults to None (no chain: `x = z`).
        basis (list[torchtt.functional.BaseBasis], optional): the bases of the frame coordinates. Defaults to None.
        fit (list[torch.Tensor], optional): for every coordinate the matrix (shape `n_k x len(nodes[k])`) that maps
            values on the grid points to coefficients of the basis. Defaults to None.
    """

    def __init__(self, nodes, transform=None, basis=None, fit=None):
        self.nodes = [nd.detach() for nd in nodes]
        self.d = len(self.nodes)
        self.transform = transform
        self.basis = None if basis is None else list(basis)
        self.fit = None if fit is None else list(fit)
        self._stack = []

    def push(self, shear):
        """
        Append a transformation at the end of the chain: the new frame is ``shear`` applied to the old one.

        Args:
            shear (torchtt.functional.Transform): a shear with stored parameters.
        """
        if getattr(shear, 'dim', None) != self.d:
            raise ValueError('The shear acts on %s coordinates, the frame has %d.' % (getattr(shear, 'dim', None), self.d))
        if shear.params is None:
            raise ValueError('The shear has to store its parameters.')
        if shear.params.dtype != self.nodes[0].dtype or shear.params.device != self.nodes[0].device:
            shear = copy.deepcopy(shear).to(dtype=self.nodes[0].dtype, device=self.nodes[0].device)
        self._stack.append(self.transform)
        if self.transform is None:
            self.transform = shear
        else:
            chain = self.transform.transforms if isinstance(self.transform, ComposedTransform) else [self.transform]
            self.transform = ComposedTransform(list(chain) + [shear])

    def pop(self):
        """Remove the transformation appended last by :meth:`push`."""
        if not self._stack:
            raise ValueError('No shear was pushed.')
        self.transform = self._stack.pop()

    def points(self, indices):
        """
        The points of the given entries.

        Args:
            indices (torch.Tensor): the multi-indices as rows of an integer matrix of shape `n x d`.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: the frame points `z` and the original points `x`, both of shape `n x d`.
        """
        indices = indices.to(self.nodes[0].device)
        z = tn.stack([self.nodes[k][indices[:, k]] for k in range(self.d)], dim=1)
        if self.transform is None:
            return z, z
        with tn.no_grad():
            x = self.transform.inverse(z)
        return z, x


def _cross_on_frame(function, frame, method, settings, **kwargs):
    """
    The values of `function` at the original points of the grid of a frame, from the cross interpolation (the
    keyword arguments go to it). The points carry no autograd graph and the values are detached.
    """
    def entries(indices):
        values = function(frame.points(indices)[1])
        return values.detach() if tn.is_tensor(values) else values
    values, _ = _cross_interpolate(entries, [nd.shape[0] for nd in frame.nodes], method, settings,
                                   dtype=frame.nodes[0].dtype, device=frame.nodes[0].device, frame=frame, **kwargs)
    return values


class TTFunction:
    r"""
    A continuous function of `d` variables whose basis expansion has its coefficients in the TT format.

    The function is

    .. math::
        f(x) = g(T(x)), \qquad g(z) = \sum_{i_1, \dots, i_d} \mathsf{c}_{i_1 \dots i_d} \, b^{(1)}_{i_1}(z_1) \cdots b^{(d)}_{i_d}(z_d),

    where :math:`b^{(k)}` is the basis of coordinate `k` (:mod:`torchtt.functional`), the coefficients
    :math:`\mathsf{c}` are a :class:`torchtt.TT` and :math:`T` is an optional chain of shears that maps the original
    coordinates `x` to the frame `z` (:class:`TriangularShear`, :class:`TriangularPolyShear`, :class:`Rank1Shear`,
    :class:`PlaneShear` or a :class:`ComposedTransform` of them). The shears store their parameters. The chain has
    unit Jacobian, so integrals over `x` are integrals of `g` over `z`. A frame in which the function has low TT
    ranks makes the coefficients cheap to compute and store; :class:`ShearSearch` finds one during the cross
    interpolation.

    The constructor takes the values of `g` on the tensor grid of the interpolation points of the bases
    (``basis[k].interpolating_points()``), for example a tensor computed with :meth:`torchtt.TT.interpolate`, and
    computes the coefficients. :meth:`from_coeffs` takes the coefficients and :meth:`interpolate` computes the
    function from a Python function with cross interpolation.

    Examples:

        .. code-block:: python

            import torch
            import torchtt
            from torchtt.functional import BSplineBasis, TTFunction, TriangularShear

            basis = [BSplineBasis(torch.linspace(-6, 6, 40, dtype=torch.float64), deg=3)] * 3
            shear = TriangularShear(3, params=[0.8, 0.0, -0.5])

            # a Gaussian that is elongated along a sheared direction: rank 1 in the frame
            density = lambda x: torch.exp(-0.5 * (shear(x)[0] ** 2).sum(1))
            f = TTFunction.interpolate(density, basis, transform=shear, eps=1e-10)
            print(f.R, f.integrate())        # [1, 1, 1, 1], (2 pi)^(3/2)

            x = torch.randn(5, 3, dtype=torch.float64)
            print(f(x) - density(x))
            mean_0 = f.integrate(weight=lambda x: x[:, 0]) / f.integrate()

    Args:
        basis (list[torchtt.functional.BaseBasis]): the basis of every frame coordinate.
        values (torchtt.TT or torch.Tensor): the values of `g` on the grid of interpolation points, shape
            ``[b.n for b in basis]``.
        transform (torchtt.functional.Transform, optional): the chain of shears from `x` to `z`, with stored
            parameters. Defaults to None (`z = x`).

    Raises:
        ValueError: The values do not have the shape of the bases, or the chain does not fit (wrong dimension, no
            stored parameters, Jacobian not 1).
    """

    def __init__(self, basis, values, transform=None):
        basis = list(basis)
        if tn.is_tensor(values):
            values = torchtt.TT(values)
        if not isinstance(values, torchtt.TT) or values.is_ttm:
            raise ValueError('The values have to be a torchtt.TT tensor or a torch.Tensor.')
        if list(values.N) != [b.n for b in basis]:
            raise ValueError('The values have the shape %s, the bases need %s.' % (list(values.N), [b.n for b in basis]))
        matrices = [b.interpolating_points()[1] for b in basis]
        self._setup(basis, torchtt.TT(_solve_modes(values.cores, matrices)), transform)

    def _setup(self, basis, coeffs, transform):
        self._basis = basis
        self._coeffs = coeffs
        self._nodes = [b.interpolating_points()[0] for b in basis]
        self._transform = _check_frame(transform, len(basis), coeffs.cores[0].dtype, coeffs.cores[0].device, self._nodes)

    @classmethod
    def from_coeffs(cls, basis, coeffs, transform=None):
        """
        The function with the given coefficients.

        Args:
            basis (list[torchtt.functional.BaseBasis]): the basis of every frame coordinate.
            coeffs (torchtt.TT): the coefficients, shape ``[b.n for b in basis]``.
            transform (torchtt.functional.Transform, optional): the chain of shears from `x` to `z`. Defaults to None.

        Raises:
            ValueError: The coefficients do not have the shape of the bases or the chain does not fit.

        Returns:
            TTFunction: the function.
        """
        basis = list(basis)
        if not isinstance(coeffs, torchtt.TT) or coeffs.is_ttm:
            raise ValueError('The coefficients have to be a torchtt.TT tensor.')
        if list(coeffs.N) != [b.n for b in basis]:
            raise ValueError('The coefficients have the shape %s, the bases need %s.' % (list(coeffs.N), [b.n for b in basis]))
        f = cls.__new__(cls)
        f._setup(basis, coeffs, transform)
        return f

    def _new(self, coeffs):
        """A function with the bases and the chain of this one and other coefficients."""
        return TTFunction.from_coeffs(self._basis, coeffs, self._transform)

    # ------------------------------------------------------------------ properties

    @property
    def d(self):
        """int: the number of variables."""
        return len(self._basis)

    @property
    def N(self):
        """list[int]: the number of basis functions of every coordinate."""
        return list(self._coeffs.N)

    @property
    def R(self):
        """list[int]: the TT ranks of the coefficients."""
        return list(self._coeffs.R)

    @property
    def basis(self):
        """list[torchtt.functional.BaseBasis]: the bases of the frame coordinates."""
        return list(self._basis)

    @property
    def coeffs(self):
        """torchtt.TT: the coefficients."""
        return self._coeffs

    @property
    def values(self):
        """torchtt.TT: the values of `g` on the grid of interpolation points (what the constructor takes)."""
        return torchtt.TT(_apply_modes(self._coeffs.cores, [b.interpolating_points()[1] for b in self._basis]))

    @property
    def nodes(self):
        """list[torch.Tensor]: the interpolation points of every frame coordinate."""
        return list(self._nodes)

    @property
    def transform(self):
        """torchtt.functional.Transform or None: the chain of shears from `x` to `z` (``transform.params`` holds its
        numbers)."""
        return self._transform

    @property
    def dtype(self):
        """torch.dtype: the dtype of the coefficients."""
        return self._coeffs.cores[0].dtype

    @property
    def device(self):
        """torch.device: the device of the coefficients."""
        return self._coeffs.cores[0].device

    def __repr__(self):
        chain = 'None' if self._transform is None else type(self._transform).__name__
        return 'TTFunction(d=%d, N=%s, R=%s, transform=%s)' % (self.d, self.N, self.R, chain)

    # ------------------------------------------------------------------ evaluation

    def to_frame(self, x):
        """
        The frame points `z = T(x)`.

        Args:
            x (torch.Tensor): original points, shape `(..., d)`.

        Returns:
            torch.Tensor: the frame points, same shape.
        """
        if self._transform is None:
            return x
        return self._transform(x)[0]

    def from_frame(self, z):
        """
        The original points `x` with `T(x) = z`.

        Args:
            z (torch.Tensor): frame points, shape `(..., d)`.

        Returns:
            torch.Tensor: the original points, same shape.
        """
        if self._transform is None:
            return z
        return self._transform.inverse(z)

    def frame_values(self, z):
        """
        The values of `g` at frame points.

        Args:
            z (torch.Tensor): frame points, shape `(..., d)`.

        Returns:
            torch.Tensor: the values, shape `(...)`. Differentiable with respect to `z` and the coefficients.
        """
        if z.shape[-1] != self.d:
            raise ValueError('The points have %d coordinates, the function has %d.' % (z.shape[-1], self.d))
        batch = z.shape[:-1]
        z = z.reshape(-1, self.d)
        v = None
        for k, (b, c) in enumerate(zip(self._basis, self._coeffs.cores)):
            # the sum over mode k of the basis values times the core: shape (points, r, s)
            if hasattr(b, 'eval_sparse'):
                vals, idx = b.eval_sparse(z[:, k])
                t = tn.einsum('pb,rpbs->brs', vals.to(c.dtype), c[:, idx, :])
            else:
                t = tn.einsum('nb,rns->brs', b(z[:, k]).to(c.dtype), c)
            v = t[:, 0, :] if v is None else tn.einsum('br,brs->bs', v, t)
        return v[:, 0].reshape(batch)

    def __call__(self, x):
        """
        The values of the function at original points.

        Args:
            x (torch.Tensor): points, shape `(..., d)`.

        Returns:
            torch.Tensor: the values, shape `(...)`. Differentiable with respect to `x`, the coefficients and the
            parameters of the chain.
        """
        return self.frame_values(self.to_frame(x))

    def grad(self, x, create_graph=False):
        """
        The gradient of the function with respect to the original coordinates (chain rule through `T`).

        Args:
            x (torch.Tensor): points, shape `(..., d)`.
            create_graph (bool, optional): keep the graph of the gradient for higher derivatives. Defaults to False.

        Returns:
            torch.Tensor: the gradients, same shape as `x`.
        """
        with tn.enable_grad():
            xg = x if (create_graph and x.requires_grad) else x.detach().requires_grad_(True)
            y = self(xg)
            g, = tn.autograd.grad(y.sum(), xg, create_graph=create_graph)
        return g

    # ------------------------------------------------------------------ integration

    def integrate(self, dims=None, weight=None, quadrature=None, method='amen', eps=1e-10, nswp=20):
        r"""
        Integrate the function over all or some of the variables.

        * ``integrate()``: :math:`\int f(x) \, dx`, the integral of `g` over the frame (the chain has unit Jacobian).
        * ``integrate(dims=[...])``: integrate over the variables in ``dims`` and return a function of the others.
          The chain may not mix the integrated variables with the kept ones (a ``ValueError`` is raised otherwise,
          re-express the function first, see :meth:`reexpress`).
        * ``integrate(weight=h)``: :math:`\int h(x) f(x) \, dx`, for example moments with ``h = lambda x: x[:, 0]``.
          For a function `h`, `h` is interpolated on the tensor grid of quadrature points of the frame with the
          cross method (``method``, ``eps``, ``nswp``). A :class:`TTFunction` with the same bases and chain is
          integrated with the mass matrices of the bases instead.

        Args:
            dims (list[int], optional): the variables to integrate over. Defaults to None (all).
            weight (Callable or TTFunction, optional): the weight `h`, called with points of shape `n x d`. Defaults to None.
            quadrature (None, int or list, optional): the quadrature rules for a weight: None uses ``deg + 1``
                Gauss points per knot interval of every basis, an int that number of points, a list one rule
                (points, weights) or int per coordinate. Defaults to None.
            method (str, optional): the cross method for a weight. Defaults to 'amen'.
            eps (float, optional): the accuracy of the cross interpolation of a weight. Defaults to 1e-10.
            nswp (int, optional): the maximum number of sweeps for a weight. Defaults to 20.

        Raises:
            ValueError: Wrong variables, a chain that mixes integrated and kept variables, ``dims`` together with a weight.

        Returns:
            torch.Tensor or TTFunction: the integral (a scalar) or the function of the kept variables.
        """
        if weight is not None:
            if dims is not None:
                raise ValueError('Integration with a weight is only implemented over all variables.')
            return self._integrate_weighted(weight, quadrature, method, eps, nswp)

        dims = list(range(self.d)) if dims is None else sorted(set(int(k) for k in dims))
        if len(dims) == 0 or dims[0] < 0 or dims[-1] >= self.d:
            raise ValueError('The variables to integrate over have to be in 0..%d.' % (self.d - 1))
        weights = [b.integration_weights() for b in self._basis]

        if len(dims) == self.d:
            v = None
            for w, c in zip(weights, self._coeffs.cores):
                m = tn.einsum('n,rns->rs', w.to(dtype=c.dtype, device=c.device), c)
                v = m if v is None else v @ m
            return v[0, 0]

        kept = [k for k in range(self.d) if k not in dims]
        transform = self._restricted_chain(kept, dims)
        cores = []
        pending = None
        for k, c in enumerate(self._coeffs.cores):
            if k in dims:
                m = tn.einsum('n,rns->rs', weights[k].to(dtype=c.dtype, device=c.device), c)
                pending = m if pending is None else pending @ m
            else:
                cores.append(c if pending is None else tn.einsum('ab,bns->ans', pending, c))
                pending = None
        if pending is not None:
            cores[-1] = tn.einsum('rns,sb->rnb', cores[-1], pending)
        return TTFunction.from_coeffs([self._basis[k] for k in kept], torchtt.TT(cores), transform)

    def _restricted_chain(self, kept, dims):
        """The chain on the kept variables, after checking that it does not mix them with the integrated ones."""
        if self._transform is None:
            return None
        x = self.from_frame(_probe_points(self._nodes, 16)).detach().requires_grad_(True)
        with tn.enable_grad():
            z = self.to_frame(x)
            jac = tn.stack([tn.autograd.grad(z[:, i].sum(), x, retain_graph=True)[0] for i in range(self.d)], dim=1)
        scale = jac.abs().max()
        mixing = max(jac[:, kept][:, :, dims].abs().max(), jac[:, dims][:, :, kept].abs().max())
        if mixing > 1e-12 * scale:
            raise ValueError('The chain mixes the variables %s with %s: integrate over all of them or re-express the '
                             'function without the chain first.' % (dims, kept))
        det = tn.linalg.det(jac[:, dims][:, :, dims])
        if not tn.allclose(det.abs(), tn.ones_like(det), rtol=0, atol=1e-10):
            raise ValueError('The chain changes the volume of the variables %s: re-express the function first.' % (dims,))
        return _Restricted(self._transform, kept, self.d)

    def _integrate_weighted(self, weight, quadrature, method, eps, nswp):
        if isinstance(weight, TTFunction):
            if weight.d != self.d:
                raise ValueError('The weight has %d variables, the function %d.' % (weight.d, self.d))
            if self.same_frame(weight) and all(_same_basis(a, b) and hasattr(a, 'mass_matrix')
                                               for a, b in zip(self._basis, weight._basis)):
                gram = [b.mass_matrix() for b in self._basis]
                return torchtt.dot(torchtt.TT(_apply_modes(self._coeffs.cores, gram)), weight._coeffs)
        rules = _quadrature_rules(self._basis, quadrature)
        frame = Frame([p.to(device=self.device, dtype=self.dtype) for p, _ in rules], self._transform)
        values = _cross_on_frame(weight, frame, method, Settings(eps=eps, nswp=nswp), finalize=True)
        maps = [w.to(dtype=self.dtype, device=self.device)[:, None] * b(p.to(dtype=self.dtype, device=self.device)).t()
                for b, (p, w) in zip(self._basis, rules)]
        return torchtt.dot(torchtt.TT(_apply_modes(self._coeffs.cores, maps)), values)

    # ------------------------------------------------------------------ algebra

    def same_frame(self, other):
        """
        True if the other function has the same chain with the same parameters.

        Args:
            other (TTFunction): the other function.

        Returns:
            bool: whether the chains agree.
        """
        return _same_frame(self._transform, other._transform)

    def _check_compatible(self, other):
        if other.d != self.d or not all(_same_basis(a, b) for a, b in zip(self._basis, other._basis)):
            raise ValueError('The functions have different bases: re-express one of them first.')
        if not self.same_frame(other):
            raise ValueError('The functions have different chains: re-express one of them first.')

    def __add__(self, other):
        """The sum of two functions with the same bases and chain (the ranks add)."""
        if not isinstance(other, TTFunction):
            return NotImplemented
        self._check_compatible(other)
        return self._new(self._coeffs + other._coeffs)

    def __sub__(self, other):
        """The difference of two functions with the same bases and chain (the ranks add)."""
        if not isinstance(other, TTFunction):
            return NotImplemented
        self._check_compatible(other)
        return self._new(self._coeffs - other._coeffs)

    def __neg__(self):
        return self * -1.0

    def __mul__(self, other):
        """The function times a scalar."""
        if isinstance(other, TTFunction) or (tn.is_tensor(other) and other.numel() != 1):
            return NotImplemented
        cores = list(self._coeffs.cores)
        cores[0] = cores[0] * other
        return self._new(torchtt.TT(cores))

    __rmul__ = __mul__

    def __truediv__(self, other):
        """The function divided by a scalar."""
        if isinstance(other, TTFunction) or (tn.is_tensor(other) and other.numel() != 1):
            return NotImplemented
        return self * (1.0 / other)

    def round(self, eps=1e-12, rmax=sys.maxsize):
        """
        Lower the ranks of the coefficients (:meth:`torchtt.TT.round`).

        Args:
            eps (float, optional): the relative accuracy, in the norm of the coefficients. Defaults to 1e-12.
            rmax (int or list[int], optional): the maximum rank. Defaults to the maximum possible integer.

        Returns:
            TTFunction: the function with the rounded coefficients.
        """
        return self._new(self._coeffs.round(eps, rmax))

    def compose(self, transform):
        """
        The function `y -> f(S(y))` for a shear (or chain of shears) `S`: the chain becomes `T(S(y))`.

        Nothing is recomputed: the coefficients stay the same.

        Args:
            transform (torchtt.functional.Transform): the shear `S`, with stored parameters.

        Returns:
            TTFunction: the composed function.
        """
        if getattr(transform, 'dim', None) != self.d:
            raise ValueError('The transform acts on %s coordinates, the function has %d.' % (getattr(transform, 'dim', None), self.d))
        if self._transform is None:
            return TTFunction.from_coeffs(self._basis, self._coeffs, transform)
        rest = list(self._transform.transforms) if isinstance(self._transform, ComposedTransform) else [self._transform]
        return TTFunction.from_coeffs(self._basis, self._coeffs, ComposedTransform([transform] + rest))

    def reexpress(self, basis=None, transform=None, projection=False, quadrature=None, method='amen',
                  eps=1e-10, nswp=20, rmax=sys.maxsize, kick=2, kick2=0, hooks=None, sampler=None, generator=None,
                  verbose=False):
        """
        The same function with other bases and/or another chain, computed from this function.

        The original Python function is not called. Use it to change the frame (for example ``transform=None`` gives
        the function in the original coordinates, where it can be integrated over any of the variables) or the bases.
        By default this function is interpolated (:meth:`interpolate`). With ``projection=True`` it is projected
        (:meth:`project`), which keeps the integral and, with the same chain, needs no cross interpolation at all.

        In another frame, choose ``eps`` no smaller than the accuracy of this function: its approximation error is a
        pattern on the scale of the knot intervals along the old frame directions, which has high ranks in the new
        frame, and a smaller ``eps`` makes the cross resolve it (more sweeps and higher ranks, or no convergence
        within ``nswp``).

        Args:
            basis (list[torchtt.functional.BaseBasis], optional): the new bases. Defaults to None (the current ones).
            transform (torchtt.functional.Transform, optional): the new chain. Defaults to None (no chain: the
                original coordinates). Pass ``f.transform`` to keep the current one.
            projection (bool, optional): project instead of interpolating. Defaults to False.
            quadrature (None, int or list, optional): the quadrature rules of the projection (see :meth:`project`).
                Defaults to None.
            method, eps, nswp, rmax, kick, kick2, hooks, sampler, generator, verbose: as in :meth:`interpolate`.

        Returns:
            TTFunction: the function in the new bases and frame.
        """
        basis = self._basis if basis is None else basis
        common = dict(transform=transform, method=method, eps=eps, nswp=nswp, rmax=rmax, kick=kick,
                      kick2=kick2, hooks=hooks, sampler=sampler, generator=generator, verbose=verbose)
        if projection:
            return TTFunction.project(self, basis, quadrature=quadrature, **common)
        if quadrature is not None:
            raise ValueError('`quadrature` is only used with `projection=True`.')
        return TTFunction.interpolate(self, basis, **common)

    def to(self, device=None, dtype=None):
        """
        A copy on another device and/or with another dtype (coefficients, bases and chain).

        Args:
            device (torch.device, optional): the device. Defaults to None (unchanged).
            dtype (torch.dtype, optional): the dtype. Defaults to None (unchanged).

        Returns:
            TTFunction: the copy.
        """
        kwargs = {k: v for k, v in (('device', device), ('dtype', dtype)) if v is not None}
        basis = [copy.deepcopy(b).to(**kwargs) for b in self._basis]
        transform = None if self._transform is None else copy.deepcopy(self._transform).to(**kwargs)
        return TTFunction.from_coeffs(basis, self._coeffs.to(device, dtype), transform)

    # ------------------------------------------------------------------ construction by cross interpolation

    @classmethod
    def interpolate(cls, function, basis, transform=None, method='amen', eps=1e-9, nswp=20,
                    rmax=sys.maxsize, rank_cap=None, kick=2, kick2=0, start=None, hooks=None, sampler=None, round=True,
                    generator=None, verbose=False):
        """
        Compute a function from a Python function with cross interpolation (:meth:`torchtt.TT.interpolate`).

        The tensor of values of `g` on the grid of interpolation points of the bases is computed with the cross
        method: the entry with the multi-index `i` is ``function(x)`` at :math:`x = T^{-1}(z_i)`
        (the grid, the chain and the bases are the :class:`Frame` of the run, ``state.frame`` for hooks). The values
        are then turned into coefficients. Hooks and samplers work as for
        :meth:`torchtt.TT.interpolate`, for example :class:`torchtt.interpolate.Validate` to measure the error on
        additional grid points.

        Args:
            function (Callable): called with points `x` as a matrix of shape `n x d`, returns the `n` values. It is
                evaluated without an autograd graph for the points.
            basis (list[torchtt.functional.BaseBasis]): the basis of every frame coordinate. Their dtype and device
                are the ones of the result.
            transform (torchtt.functional.Transform, optional): the chain of shears from `x` to `z`, with stored
                parameters (it needs ``inverse``). Defaults to None (no chain).
            method (str, optional): ``'amen'`` or ``'dmrg'``. Defaults to 'amen'.
            eps (float, optional): the relative accuracy. Defaults to 1e-9.
            nswp (int, optional): the maximum number of sweeps. Defaults to 20.
            rmax (int or list[int], optional): the maximum rank kept by the truncation. Defaults to the maximum possible integer.
            rank_cap (int or list[int], optional): hard limit of the rank during the iterations. Defaults to None.
            kick (int, optional): the enrichment rank. Defaults to 2.
            kick2 (int, optional): additional random enrichment (only for ``'amen'``). Defaults to 0.
            start (torchtt.TT, TTFunction or str, optional): the initial approximation: values on the grid, a
                function with the same chain (any bases), which is evaluated on the grid, or ``'peak'`` (rank 1 at
                the largest of 400 random grid points, see :meth:`torchtt.TT.interpolate`; recommended with
                :class:`ShearSearch` for functions that are small on most of the grid). Defaults to None (random).
            hooks (torchtt.interpolate.Hook or list, optional): the hooks. Defaults to None.
            sampler (torchtt.interpolate.Sampler, optional): fills the blocks of values. Defaults to None.
            round (bool or float, optional): round the values at the end (no evaluations needed). Defaults to True.
            generator (torch.Generator, optional): source of the random numbers of the run. Defaults to None.
            verbose (bool, optional): display information. Defaults to False.

        Raises:
            ValueError: Wrong settings, a chain that does not fit, or a start function with another chain.

        Returns:
            TTFunction: the function, in the chain as it is at the end of the run (hooks such as
            :class:`ShearSearch` extend it).
        """
        basis = list(basis)
        round = _check_run_arguments(method, kick, rank_cap, round)
        points, matrices = zip(*[b.interpolating_points() for b in basis])
        dtype, device = points[0].dtype, points[0].device
        transform = _check_frame(transform, len(basis), dtype, device, points)
        start = _start_values(start, len(basis), transform, points)

        fit = [tn.linalg.inv(B.to(dtype)) for B in matrices]
        frame = Frame(points, transform, basis=basis, fit=fit)
        settings = Settings(eps=eps, nswp=nswp, rmax=rmax, rank_cap=rank_cap, kick=kick, kick2=kick2)
        values = _cross_on_frame(function, frame, method, settings, start=start, hooks=_hook_list(hooks), sampler=sampler,
                                 generator=generator, verbose=verbose, finalize=round)
        return cls(basis, values, frame.transform)

    @classmethod
    def project(cls, function, basis, transform=None, quadrature=None, method='amen', eps=1e-9, nswp=20,
                rmax=sys.maxsize, rank_cap=None, kick=2, kick2=0, start=None, hooks=None, sampler=None, round=True,
                generator=None, verbose=False, return_error=False):
        r"""
        Compute a function as the :math:`L^2` projection of a Python function or of a :class:`TTFunction`.

        The values of :math:`h(z) = \text{function}(T^{-1}(z))` are computed on the tensor grid of quadrature points of
        the bases with the cross method (:meth:`torchtt.TT.interpolate`, with the grid in a :class:`Frame`). The
        coefficients are then the weighted least-squares fit on this grid,

        .. math::
            \mathsf{c} = \left( \bigotimes_k M_k^{-1} B_k^\top W_k \right) \mathsf{h}, \qquad M_k = B_k^\top W_k B_k,

        with the basis values :math:`B_k` at the quadrature points of coordinate `k` and the weights :math:`W_k`. The
        map acts on every mode separately and keeps the ranks. With the default rule for B-splines :math:`M_k` is the
        mass matrix, and the result is the :math:`L^2` projection computed with the quadrature. The chain has unit
        Jacobian, so it is also the projection in the original coordinates.

        Compared with :meth:`interpolate`:

        * the integral is kept, :math:`\int f = \int h` with the quadrature, if the constants are in the span of
          the bases (B-splines with ``"clamped"`` ends); the approximation does not depend on where the interpolation
          points lie and copes better with kinks,
        * the grid has more points (``deg + 1`` per knot interval instead of about one), so the cross needs that
          many times more evaluations.

        A :class:`TTFunction` with the requested chain (any bases) is evaluated on the grid directly: no cross
        interpolation runs, and the cross arguments (``method``, ``hooks``, ...) are not used. This changes the bases,
        for example to refine or coarsen. A :class:`TTFunction` with another chain is treated like a Python function.

        Args:
            function (Callable or TTFunction): called with points `x` as a matrix of shape `n x d`, returns the `n` values.
            basis (list[torchtt.functional.BaseBasis]): the basis of every frame coordinate.
            transform (torchtt.functional.Transform, optional): the chain of shears from `x` to `z`, with stored
                parameters. Defaults to None.
            quadrature (None, int or list, optional): None uses ``deg + 1`` Gauss points per knot interval of every
                basis, an int that number of points per interval, a list one rule (points, weights) or one int per
                coordinate. A rule needs at least as many points as basis functions. Defaults to None.
            method, eps, nswp, rmax, rank_cap, kick, kick2, hooks, sampler, generator, verbose: the cross
                interpolation on the quadrature grid, as in :meth:`interpolate`.
            start (torchtt.TT, TTFunction or str, optional): the initial approximation: values on the quadrature
                grid, a function with the requested chain (any bases), evaluated on the grid, or ``'peak'`` (see
                :meth:`interpolate`). Defaults to None (random).
            round (bool or float, optional): round the values on the grid before the projection: True with ``eps``,
                a number with that accuracy. Defaults to True.
            return_error (bool, optional): also return the relative residual of the fit on the quadrature grid,
                :math:`\| \mathsf{h} - B \mathsf{c} \|_W / \| \mathsf{h} \|_W`, an estimate of the relative
                :math:`L^2` error that needs no further evaluations. It is measured against the values the cross
                computed, so it does not contain the error of the cross itself. Defaults to False.

        Raises:
            ValueError: Wrong settings, a chain that does not fit, a basis without quadrature rule and none given,
                a rule with too few points, or a start function with another chain.

        Returns:
            TTFunction or tuple[TTFunction, torch.Tensor]: the function, and the relative residual if
            ``return_error`` is True.
        """
        basis = list(basis)
        round = _check_run_arguments(method, kick, rank_cap, round)
        nodes = [b.interpolating_points()[0] for b in basis]
        dtype, device = nodes[0].dtype, nodes[0].device
        transform = _check_frame(transform, len(basis), dtype, device, nodes)
        rules = [(p.to(dtype=dtype, device=device), w.to(dtype=dtype, device=device))
                 for p, w in _quadrature_rules(basis, quadrature)]
        points = [p for p, _ in rules]
        maps, evals = _projection_maps(basis, rules)
        settings = Settings(eps=eps, nswp=nswp, rmax=rmax, rank_cap=rank_cap, kick=kick, kick2=kick2)

        if isinstance(function, TTFunction) and function.d == len(basis) and _same_frame(function._transform, transform):
            values = _values_on_grid(function, points)
            if round is not False:
                values = values.round(eps if round is True else round, _rank_limits(settings, len(basis)))
        else:
            start = _start_values(start, len(basis), transform, points)
            frame = Frame(points, transform, basis=basis, fit=maps)
            values = _cross_on_frame(function, frame, method, settings, start=start, hooks=_hook_list(hooks),
                                     sampler=sampler, generator=generator, verbose=verbose, finalize=round)
            transform = frame.transform

        coeffs = torchtt.TT(_apply_modes(values.cores, maps))
        result = cls.from_coeffs(basis, coeffs, transform)
        if not return_error:
            return result
        with tn.no_grad():
            # the residual h - B c on the quadrature grid in the norm of the weights
            W = torchtt.TT([w.sqrt().to(values.cores[0])[None, :, None] for _, w in rules])
            h = values.detach() * W
            fit = torchtt.TT(_apply_modes(coeffs.detach().cores, evals)) * W
            scale = h.norm()
            error = (h - fit).norm() / (scale if scale > 0 else 1.0)
        return result, error
