"""
Changes of coordinates :math:`z = T(x)` for functions of several variables.

The shears (:class:`TriangularShear`, :class:`TriangularPolyShear`, :class:`Rank1Shear`, :class:`PlaneShear` and a
:class:`ComposedTransform` of them) have unit Jacobian and an explicit inverse. They are the frames of
:class:`torchtt.functional.TTFunction`. :class:`AffineTransform` and :class:`SinhArcsinhWarp` change the volume and
are used by :class:`torchtt.nn.TTDensityLayer`, which includes the Jacobian in the density.

A transformation either stores its parameters (``params`` of the constructor: a function in a fixed frame) or gets
them with every call (``transform(x, params)``: the density layer, where a network supplies them per sample). A
vector passed to a call takes precedence over the stored one. The classes are also available from
:mod:`torchtt.nn`.

"""
import math
import torch as tn
import torch.nn as nn

__all__ = ['Transform', 'AffineTransform', 'Rank1Shear', 'TriangularShear', 'TriangularPolyShear', 'PlaneShear',
           'SinhArcsinhWarp', 'ComposedTransform', 'plane_rotation']


class Transform(nn.Module):
    """
    Base class of the transformations :math:`z = T(x)`.

    Args:
        dim (int): the number of coordinates.
        params (torch.Tensor or list[float], optional): the parameters to store (``input_requirement()`` entries).
            Defaults to None (pass them with every call).
    """

    def __init__(self, dim, params=None):
        super().__init__()
        self.dim = dim
        self.register_buffer('stored_params', None)
        if params is not None:
            self._store(params)

    def _store(self, params):
        params = params if tn.is_tensor(params) else tn.tensor(params, dtype=tn.float64)
        n = self.input_requirement()
        if tuple(params.shape) != (n,):
            raise ValueError('%s needs a vector of %d parameters, got shape %s.' % (type(self).__name__, n, tuple(params.shape)))
        self.stored_params = params

    @property
    def params(self):
        """torch.Tensor or None: the stored parameters."""
        return self.stored_params

    def _resolve(self, params):
        if params is not None:
            return params
        if self.stored_params is None:
            raise ValueError('%s has no stored parameters: pass them to the call or to the constructor (params=...).'
                             % type(self).__name__)
        return self.stored_params

    def input_requirement(self):
        """Returns the number of parameters of the transformation (per sample, for the density layer)."""
        raise NotImplementedError

    def forward(self, x, params=None):
        """
        Applies the transformation.

        Args:
            x (torch.Tensor): Input tensor of shape (..., dim).
            params (torch.Tensor, optional): Parameter tensor of shape (..., input_requirement). Defaults to None
                (the stored parameters).

        Returns:
            z (torch.Tensor): Transformed tensor.
            det_jac (torch.Tensor or float): Determinant of the Jacobian.
        """
        raise NotImplementedError

    def inverse(self, z, params=None):
        """
        Applies the inverse transformation (only implemented by the shears).

        Args:
            z (torch.Tensor): Transformed tensor of shape (..., dim).
            params (torch.Tensor, optional): Parameter tensor of shape (..., input_requirement). Defaults to None
                (the stored parameters).

        Returns:
            torch.Tensor: The tensor x with ``forward(x, params)[0] == z``.
        """
        raise NotImplementedError('%s has no inverse.' % type(self).__name__)

    def _repr_fields(self):
        return []

    def extra_repr(self):
        fields = ['dim=%d' % self.dim] + self._repr_fields()
        if self.stored_params is not None:
            p = self.stored_params.detach().reshape(-1)
            fields.append('params=[%s%s]' % (', '.join('%.4g' % v for v in p[:8].tolist()), ', ...' if p.numel() > 8 else ''))
        return ', '.join(fields)


class AffineTransform(Transform):
    """
    Affine transformation block:
    z = R(theta) diag(exp(a)) x + b

    Where R(theta) is a rotation matrix parameterized by Givens angles.
    det J = prod(exp(a))
    """
    def input_requirement(self):
        return self.dim * (self.dim - 1) // 2 + 2 * self.dim

    def _create_rotation_matrix(self, angles, device, dtype):
        batch_shape = angles.shape[:-1]
        R = tn.eye(self.dim, device=device, dtype=dtype)
        view_shape = [1] * len(batch_shape) + [self.dim, self.dim]
        R = R.view(*view_shape).repeat(*batch_shape, 1, 1)

        k = 0
        for i in range(self.dim):
            for j in range(i + 1, self.dim):
                theta = angles[..., k]
                c = tn.cos(theta).unsqueeze(-1)
                s = tn.sin(theta).unsqueeze(-1)
                R_i = R[..., :, i].clone()
                R_j = R[..., :, j].clone()
                R[..., :, i] = c * R_i + s * R_j
                R[..., :, j] = -s * R_i + c * R_j
                k += 1
        return R

    def forward(self, x, params=None):
        params = self._resolve(params)
        n_pairs = self.dim * (self.dim - 1) // 2
        angles = params[..., :n_pairs]
        scales = tn.exp(params[..., n_pairs:n_pairs+self.dim])
        offsets = params[..., n_pairs+self.dim:]

        R = self._create_rotation_matrix(angles, params.device, params.dtype)
        x = x * scales
        z = tn.einsum('...ij,...j->...i', R, x) + offsets
        det_jac = tn.prod(scales, dim=-1)
        return z, det_jac


class Rank1Shear(Transform):
    """
    Volume-preserving rank-1 nonlinear shear:
    z = x + u * g(v^T x + c)

    To ensure volume preservation (det J = 1), u is projected orthogonally to v such that v^T u = 0.
    The scalar function g(t) is a polynomial of degree D with no constant term: g(t) = sum_{p=1}^D alpha_p t^p.
    If clipping is applied, the displacement is squashed to prevent numerical overflow:
    g_clip(t) = clip * tanh(g(t) / clip).
    The parameters are (u, v, c, alpha).
    """
    def __init__(self, dim, degree=2, clip=None, params=None):
        super().__init__(dim)
        self.degree = degree
        self.clip = clip
        if params is not None:
            self._store(params)

    def input_requirement(self):
        return 2 * self.dim + 1 + self.degree

    def _repr_fields(self):
        return ['degree=%d' % self.degree] + ([] if self.clip is None else ['clip=%g' % self.clip])

    @staticmethod
    def _eval_poly(coeffs, t):
        g = tn.zeros(tn.broadcast_shapes(coeffs.shape[:-1], t.shape), dtype=t.dtype, device=t.device)
        for p in range(coeffs.shape[-1] - 1, -1, -1):
            g = (g + coeffs[..., p]) * t
        return g

    def forward(self, x, params=None):
        params = self._resolve(params)
        u = self._direction(params)
        g = self._amplitude((params[..., self.dim:2*self.dim] * x).sum(-1), params)
        z = x + u * g.unsqueeze(-1)
        return z, 1.0

    def _direction(self, params):
        """The direction u of the displacement, projected orthogonally to v."""
        u_raw = params[..., :self.dim]
        v = params[..., self.dim:2*self.dim]
        return u_raw - ((v * u_raw).sum(-1, keepdim=True) / ((v * v).sum(-1, keepdim=True) + 1e-12)) * v

    def _amplitude(self, t, params):
        """The amplitude g(t + c) of the displacement for t = v^T x (clipped if `clip` is set)."""
        c = params[..., 2*self.dim]
        alpha = params[..., 2*self.dim+1:]
        g = self._eval_poly(alpha, t + c)
        if self.clip is not None:
            g = self.clip * tn.tanh(g / self.clip)
        return g

    def inverse(self, z, params=None):
        """
        Inverse of the shear: x = z - u * g(v^T x + c).

        The displacement is orthogonal to v, so v^T x = v^T z. The projection of u leaves v^T u of the order of
        1e-12 (it is regularized against v = 0), so t = v^T x is recovered from v^T z = t + (v^T u) g(t + c) with a
        few fixed-point steps, which converge immediately since v^T u is tiny.
        """
        params = self._resolve(params)
        u = self._direction(params)
        v = params[..., self.dim:2*self.dim]
        vz = (v * z).sum(-1)
        vu = (v * u).sum(-1)
        t = vz
        for _ in range(3):
            t = vz - vu * self._amplitude(t, params)
        return z - u * self._amplitude(t, params).unsqueeze(-1)


class TriangularShear(Transform):
    """
    Unit upper-triangular linear shear z = U x (completes the affine family).
    The parameters are the entries above the diagonal of U, row by row.
    det J = 1.
    """
    def input_requirement(self):
        return self.dim * (self.dim - 1) // 2

    @classmethod
    def from_matrix(cls, U):
        """
        The shear z = U x of a unit upper-triangular matrix, with stored parameters.

        Args:
            U (torch.Tensor): matrix of shape (dim, dim). Only the entries above the diagonal are used.

        Returns:
            TriangularShear: the shear.
        """
        dim = U.shape[0]
        return cls(dim, params=U[tuple(tn.triu_indices(dim, dim, 1, device=U.device))])

    def forward(self, x, params=None):
        params = self._resolve(params)
        components = []
        k = 0
        for i in range(self.dim):
            xi = x[..., i]
            for j in range(i + 1, self.dim):
                xi = xi + params[..., k] * x[..., j]
                k += 1
            components.append(xi)
        z = tn.stack(tn.broadcast_tensors(*components), dim=-1)
        return z, 1.0

    def inverse(self, z, params=None):
        """
        Inverse of the shear by back substitution: x_i = z_i - sum_{j>i} a_ij x_j, from the last coordinate.
        """
        params = self._resolve(params)
        offsets = [i * self.dim - i * (i + 1) // 2 for i in range(self.dim)]
        components = [None] * self.dim
        for i in range(self.dim - 1, -1, -1):
            xi = z[..., i]
            for j in range(i + 1, self.dim):
                xi = xi - params[..., offsets[i] + j - i - 1] * components[j]
            components[i] = xi
        return tn.stack(tn.broadcast_tensors(*components), dim=-1)


class TriangularPolyShear(Transform):
    """
    Knothe-Rosenblatt-style triangular polynomial shear:
    z_i = x_i + sum_{j>i} q_{ij}(x_j)

    Each q_{ij}(t) is a polynomial of degree D_poly with no constant term: q_{ij}(t) = sum_{p=1}^{D_poly} beta_{ij,p} t^p.
    det J = 1.
    """
    def __init__(self, dim, degree, params=None):
        super().__init__(dim)
        self.degree = degree
        if params is not None:
            self._store(params)

    def input_requirement(self):
        return (self.dim * (self.dim - 1) // 2) * self.degree

    def _repr_fields(self):
        return ['degree=%d' % self.degree]

    def forward(self, x, params=None):
        params = self._resolve(params)
        n_pairs = self.dim * (self.dim - 1) // 2
        beta = params.reshape(*params.shape[:-1], n_pairs, self.degree)

        components = []
        k = 0
        for i in range(self.dim):
            xi = x[..., i]
            for j in range(i + 1, self.dim):
                xi = xi + Rank1Shear._eval_poly(beta[..., k, :], x[..., j])
                k += 1
            components.append(xi)
        z = tn.stack(tn.broadcast_tensors(*components), dim=-1)
        return z, 1.0

    def inverse(self, z, params=None):
        """
        Inverse of the shear by back substitution: x_i = z_i - sum_{j>i} q_ij(x_j), from the last coordinate.
        """
        params = self._resolve(params)
        n_pairs = self.dim * (self.dim - 1) // 2
        beta = params.reshape(*params.shape[:-1], n_pairs, self.degree)
        offsets = [i * self.dim - i * (i + 1) // 2 for i in range(self.dim)]
        components = [None] * self.dim
        for i in range(self.dim - 1, -1, -1):
            xi = z[..., i]
            for j in range(i + 1, self.dim):
                xi = xi - Rank1Shear._eval_poly(beta[..., offsets[i] + j - i - 1, :], components[j])
            components[i] = xi
        return tn.stack(tn.broadcast_tensors(*components), dim=-1)


class PlaneShear(Transform):
    r"""
    Shear of the two neighbouring coordinates :math:`(u, v) = (x_k, x_{k+1})`; the others are left as they are.

    * lower: :math:`(u, v) \mapsto (u, v + m(u))`,
    * upper: :math:`(u, v) \mapsto (u + m(v), v)`,

    with :math:`m(t) = \sum_{p=1}^{D} c_p \mathrm{He}_p(t)` in the probabilists' Hermite polynomials
    (:math:`t`, :math:`t^2 - 1`, :math:`t^3 - 3t`, ...). The parameters are :math:`c_1, \dots, c_D`. det J = 1 and the
    inverse negates the coefficients. These are the maps the cross interpolation finds
    (:class:`torchtt.functional.ShearSearch`); a rotation of the plane is three of them (:func:`plane_rotation`).

    Args:
        dim (int): the number of coordinates.
        k (int): the first coordinate of the plane (``0 <= k < dim - 1``).
        lower (bool, optional): lower (the second coordinate moves) or upper shear. Defaults to True.
        degree (int, optional): the degree D of m. Defaults to 3.
        params (torch.Tensor or list[float], optional): the coefficients to store. Defaults to None.
    """

    def __init__(self, dim, k, lower=True, degree=3, params=None):
        super().__init__(dim)
        if not 0 <= k < dim - 1:
            raise ValueError('The plane (k, k+1) has to lie in the %d coordinates, got k = %d.' % (dim, k))
        if degree < 1:
            raise ValueError('The degree has to be at least 1.')
        self.k = int(k)
        self.lower = bool(lower)
        self.degree = int(degree)
        if params is not None:
            self._store(params)

    def input_requirement(self):
        return self.degree

    def _repr_fields(self):
        return ['k=%d' % self.k, 'lower=%s' % self.lower, 'degree=%d' % self.degree]

    def _m(self, c, t):
        m = c[..., 0] * t
        he_prev, he = tn.ones_like(t), t
        for p in range(2, self.degree + 1):
            he_prev, he = he, t * he - (p - 1) * he_prev
            m = m + c[..., p - 1] * he
        return m

    def _apply(self, x, params, sign):
        c = self._resolve(params)
        columns = list(x.unbind(-1))
        u, v = columns[self.k], columns[self.k + 1]
        if self.lower:
            columns[self.k + 1] = v + sign * self._m(c, u)
        else:
            columns[self.k] = u + sign * self._m(c, v)
        return tn.stack(tn.broadcast_tensors(*columns), dim=-1)

    def forward(self, x, params=None):
        return self._apply(x, params, 1.0), 1.0

    def inverse(self, z, params=None):
        """Inverse of the shear: the same shear with the coefficients negated."""
        return self._apply(z, params, -1.0)


def plane_rotation(dim, k, theta):
    r"""
    The rotation of the plane :math:`(x_k, x_{k+1})` by the angle :math:`\theta`,
    :math:`(u, v) \mapsto (u \cos\theta - v \sin\theta, u \sin\theta + v \cos\theta)`, as three linear plane shears
    (upper :math:`-\tan(\theta/2)`, lower :math:`\sin\theta`, upper :math:`-\tan(\theta/2)`).

    Use :math:`|\theta| \le \pi/2`: the coefficients stay bounded (a rotation by :math:`\theta \pm \pi` differs only by
    the reflection :math:`(u, v) \mapsto (-u, -v)`).

    Args:
        dim (int): the number of coordinates.
        k (int): the first coordinate of the plane.
        theta (float): the angle.

    Returns:
        ComposedTransform: the three shears, with stored parameters.
    """
    a, b = -math.tan(0.5 * theta), math.sin(theta)
    return ComposedTransform([PlaneShear(dim, k, lower=False, degree=1, params=[a]),
                              PlaneShear(dim, k, lower=True, degree=1, params=[b]),
                              PlaneShear(dim, k, lower=False, degree=1, params=[a])])


class SinhArcsinhWarp(Transform):
    """
    Elementwise sinh-arcsinh warp:
    z_i = sinh(e^{s_i} asinh(x_i) + b_i)
    """
    def input_requirement(self):
        return 2 * self.dim

    def forward(self, x, params=None):
        params = self._resolve(params)
        sa_log_scale = params[..., :self.dim]
        sa_offset = params[..., self.dim:]
        a = tn.exp(sa_log_scale)
        inner = a * tn.asinh(x) + sa_offset
        det_jac = tn.prod(a * tn.cosh(inner) / tn.sqrt(1.0 + x*x), dim=-1)
        z = tn.sinh(inner)
        return z, det_jac


class ComposedTransform(Transform):
    """
    Chains multiple transformations: the first one is applied first.

    Without a parameter vector every transformation uses its stored parameters; with one, the vector is split in
    the order of the transformations. ``params`` is the concatenation of the stored parameters (None if one of
    them has none).
    """
    def __init__(self, transforms):
        dim = transforms[0].dim if transforms else 0
        super().__init__(dim)
        self.transforms = nn.ModuleList(transforms)

    def input_requirement(self):
        return sum(t.input_requirement() for t in self.transforms)

    @property
    def params(self):
        """torch.Tensor or None: the stored parameters of all transformations, in order."""
        stored = [t.params for t in self.transforms]
        if any(p is None for p in stored):
            return None
        if not stored:
            return tn.zeros(0, dtype=tn.float64)
        return tn.cat([p.reshape(-1) for p in stored])

    def extra_repr(self):
        return 'dim=%d' % self.dim

    def _pieces(self, params):
        """The parameters of every transformation: slices of `params`, or None (stored)."""
        if params is None:
            return [None] * len(self.transforms)
        pieces, sofar = [], 0
        for t in self.transforms:
            req = t.input_requirement()
            pieces.append(params[..., sofar:sofar + req])
            sofar += req
        return pieces

    def forward(self, x, params=None):
        det_jac = 1.0
        for t, p in zip(self.transforms, self._pieces(params)):
            x, dj = t(x, p)
            if isinstance(dj, tn.Tensor) or dj != 1.0:
                det_jac = det_jac * dj
        return x, det_jac

    def inverse(self, z, params=None):
        """
        Inverse of the chain: the inverses of the transformations in reverse order.
        """
        pieces = self._pieces(params)
        for t, p in zip(reversed(self.transforms), reversed(pieces)):
            z = t.inverse(z, p)
        return z
