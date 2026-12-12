"""Finite IEEE-754 binary64 interval matrices with outward rounding.

Matrix multiplication uses a rigorous 3-matmul Rump-Higham midpoint-radius
enclosure valid in standard IEEE-754 binary64 round-to-nearest mode without
changing hardware rounding flags (accounting for dot-product rounding factor
gamma_k and subnormal underflow 3*k*eta). Taylor remainders are bounded in
exact Fraction arithmetic. Nonfinite values fail closed.
"""
import math
import sys
from fractions import Fraction
import numpy as np

_U = 2.0 ** -53
_ETA = 2.0 ** -1074
DEFAULT_TAYLOR_ORDER = 16


def check_binary64():
    import ctypes
    if sys.float_info.radix!=2 or sys.float_info.mant_dig!=53 or np.finfo(np.float64).nmant!=52:
        raise FloatingPointError("unsupported binary64 environment")
    try:
        rounding=ctypes.CDLL(None).fegetround()
    except (AttributeError,OSError) as error:
        raise FloatingPointError("cannot verify round-to-nearest environment") from error
    if rounding!=0 or float(np.nextafter(0.,1.))!=_ETA or _ETA*2.==0.:
        raise FloatingPointError("unsupported rounding or subnormal environment")


def scalar_bounds(value):
    value = value.item() if isinstance(value, np.generic) else value
    q = Fraction(value)
    f = float(q)
    if not math.isfinite(f):
        raise OverflowError('nonfinite interval endpoint')
    fq = Fraction(f)
    return (float(np.nextafter(f, -np.inf)) if fq > q else f,
            float(np.nextafter(f, np.inf)) if fq < q else f)


def _finite(x):
    if not np.all(np.isfinite(x)):
        raise OverflowError('nonfinite interval operation')
    return x


class Iv:
    __slots__ = ('lo', 'hi', 'ulp')

    def __init__(self, lo, hi, ulp=2):
        self.lo = _finite(np.asarray(lo, float))
        self.hi = _finite(np.asarray(hi, float))
        self.ulp = ulp
        if self.lo.shape != self.hi.shape or np.any(self.lo > self.hi):
            raise ValueError('invalid interval matrix')

    @staticmethod
    def of(A, ulp=2):
        a = np.asarray(A)
        if a.dtype.kind == 'f':
            return Iv(a.copy(), a.copy(), ulp)
        lo, hi = np.empty(a.shape), np.empty(a.shape)
        for idx in np.ndindex(a.shape):
            lo[idx], hi[idx] = scalar_bounds(a[idx])
        return Iv(lo, hi, ulp)

    def down(self, x):
        return _finite(np.nextafter(x, -np.inf))

    def up(self, x):
        return _finite(np.nextafter(x, np.inf))

    def mul(self, other):
        check_binary64()
        n, k = self.lo.shape
        if other.lo.shape[0] != k:
            raise ValueError('matrix dimensions disagree')
        m = other.lo.shape[1]
        if k == 0 or n == 0 or m == 0:
            z = np.zeros((n, m))
            return Iv(z, z, self.ulp)
        # Midpoint and guaranteed outward radius in binary64 round-to-nearest.
        ac = _finite(0.5 * self.lo + 0.5 * self.hi)
        ar = self.up(np.maximum(ac - self.lo, self.hi - ac))
        bc = _finite(0.5 * other.lo + 0.5 * other.hi)
        br = self.up(np.maximum(bc - other.lo, other.hi - bc))

        # Higham/Rump dot-product rounding factor gamma_k = (k+2)*u / (1 - (k+2)*u).
        ku = (k + 2) * _U
        if ku >= 0.5:
            raise OverflowError('inner dimension exceeds binary64 error-bound range')
        gk = float(np.nextafter(ku / (1.0 - ku), np.inf))
        inv_1mg = float(np.nextafter(1.0 / (1.0 - gk), np.inf))
        underflow = float(np.nextafter(3.0 * k * _ETA, np.inf))

        a_abs = np.abs(ac)
        b_abs = np.abs(bc)
        b_rad1 = self.up(self.up(gk * b_abs) + br)
        b_tot = self.up(b_abs + br)

        # 3 BLAS matrix multiplications: center + combined error/radius terms.
        cc = _finite(ac @ bc)
        r1 = _finite(a_abs @ b_rad1)
        r2 = _finite(ar @ b_tot)
        rad = self.up(inv_1mg * self.up(self.up(r1 + r2) + underflow))

        lo = self.down(cc - rad)
        hi = self.up(cc + rad)
        return Iv(lo, hi, self.ulp)

    def add(self, other):
        return Iv(self.down(self.lo + other.lo), self.up(self.hi + other.hi), self.ulp)

    def scale(self, c):
        cl, ch = scalar_bounds(c)
        ps = [a * b for a in (self.lo, self.hi) for b in (cl, ch)]
        return Iv(np.minimum.reduce([self.down(p) for p in ps]),
                  np.maximum.reduce([self.up(p) for p in ps]), self.ulp)

    def add_scalar_widen(self, r):
        if r < 0:
            raise ValueError('negative radius')
        _, bound = scalar_bounds(r)
        return Iv(self.down(self.lo - bound), self.up(self.hi + bound), self.ulp)


def norm_upper(box):
    values = np.maximum(np.abs(box.lo), np.abs(box.hi))
    row = np.zeros(values.shape[0])
    for j in range(values.shape[1]):
        row = np.nextafter(row + values[:, j], np.inf)
    return float(np.max(row, initial=0.0))


def _scaled(A, t, ulp):
    t = Fraction(t)
    B, s = Iv.of(A, ulp).scale(t), 0
    while norm_upper(B) > .5:
        B, s = B.scale(Fraction(1, 2)), s + 1
    return B, t / 2 ** s, s


def expm_and_int_iv(A, h, ulp=2, order=DEFAULT_TAYLOR_ORDER, budget=None):
    """Compute (exp(h*A), int_0^h exp(v*A) dv) in one shared scaling-and-squaring pass."""
    B, step, s = _scaled(A, h, ulp)
    n, N = B.lo.shape[0], order
    eye = Iv.of(np.eye(n), ulp)
    term_e = eye
    total_e = eye
    term_i = eye
    total_i = eye
    for k in range(1, N):
        if budget: budget.tick()
        term_e = term_e.mul(B).scale(Fraction(1, k))
        total_e = total_e.add(term_e)
        term_i = term_i.mul(B).scale(Fraction(1, k + 1))
        total_i = total_i.add(term_i)
    b = Fraction(norm_upper(B))
    tail_e = b ** N / math.factorial(N) / (1 - b / (N + 1))
    tail_i = abs(step) * b ** N / math.factorial(N + 1) / (1 - b / (N + 2))
    E = total_e.add_scalar_widen(tail_e)
    I = total_i.scale(step).add_scalar_widen(tail_i)
    for _ in range(s):
        if budget: budget.tick()
        I = eye.add(E).mul(I)
        E = E.mul(E)
    return E, I


def expm_iv(A, tau, ulp=2, order=DEFAULT_TAYLOR_ORDER):
    E, _ = expm_and_int_iv(A, tau, ulp=ulp, order=order)
    return E


def int_expm_iv(A, h, ulp=2, order=DEFAULT_TAYLOR_ORDER):
    _, I = expm_and_int_iv(A, h, ulp=ulp, order=order)
    return I


def neumann_worst(R, lo, hi):
    box = Iv(lo, hi)
    R = np.asarray(R)
    if box.lo.ndim != 2 or box.lo.shape[0] != box.lo.shape[1] or R.shape != box.lo.shape:
        raise ValueError("Neumann verification requires equally sized square matrices")
    product = Iv.of(R).mul(box)
    eye = np.eye(product.lo.shape[0])
    residual = Iv(np.nextafter(eye - product.hi, -np.inf),
                  np.nextafter(eye - product.lo, np.inf))
    return norm_upper(residual)
