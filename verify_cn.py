"""KFM-GLN.9 (Theorem T9.1): Exact p-local SNF for arbitrary cyclic group rings Z_p[C_n],
n = p^a * m with gcd(p, m) = 1, via unramified Hensel decomposition:
    Z_p[C_n]  ~  prod_{r=1}^s O_r[C_{p^a}],   O_r = Z_p[w] / (f_r(w)), deg(f_r) = d_r.

Verifies BOTH:
  - Split unramified factors (d_r = 1, e.g. p=3, m=2; p=5, m=4) via direct GLN.8
  - Inert / non-split unramified factors (d_r > 1, e.g. p=2, m=3,5,7; p=3, m=5,7)
    via unramified polynomial-ring GLN.8 over S_d^(r) = (O_r / p^d)[t] / (t^{p^{a-1}}),
cross-verified 100% against direct integer SNF of the full kn x kn C_n-circulant matrix!
"""
from collections import Counter
from math import inf, gcd, comb
import os, sys, time, random, json
import sympy as S

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import verify_gln5 as old
import verify_gln6 as gl
import verify_gln7 as g7
import verify_gln8 as g8


# ---------- 1. Unramified factor arithmetic O_r / p^q = (Z/p^q)[w]/(f_r(w)) ----------

def factor_xm_minus_1_mod_p(m, p):
    """Return list of monic irreducible factors of x^m - 1 over F_p as low-to-high coeff tuples."""
    x = S.Symbol('x')
    _, factors = S.factor_list(x**m - 1, modulus=p)
    out = []
    for fac, mult in factors:
        assert mult == 1, "gcd(p, m) must be 1 for separable factorization"
        poly = S.Poly(fac, x, modulus=p)
        coeffs = [int(c) % p for c in reversed(poly.all_coeffs())]
        out.append(tuple(coeffs))
    return out


def _poly_mul_mod(a, b, q):
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    out[i + j] = (out[i + j] + x * y) % q
    return gl.trim(out)


def _poly_divmod_monic(a, f, q):
    """Divide a by monic polynomial f over Z/qZ. Returns (quot, rem)."""
    a = [x % q for x in a]
    df = len(f) - 1
    assert f[df] % q == 1
    if len(a) < len(f):
        return [], gl.trim(a)
    quot = [0] * (len(a) - df)
    for i in range(len(a) - 1, df - 1, -1):
        c = a[i] % q
        if c:
            quot[i - df] = c
            for j in range(df + 1):
                a[i - df + j] = (a[i - df + j] - c * f[j]) % q
    return gl.trim(quot), gl.trim(a[:df])


def _poly_xgcd_fp(a, b, p):
    """Extended GCD over F_p[x]; returns (g_monic, u, v) with u*a + v*b = g_monic."""
    x = S.Symbol('x')
    pa = S.Poly(list(reversed(a)), x, domain=S.GF(p))
    pb = S.Poly(list(reversed(b)), x, domain=S.GF(p))
    u, v, g = S.gcdex(pa, pb)
    def to_list(P):
        if P.is_zero:
            return []
        return [int(c) % p for c in reversed(P.all_coeffs())]
    return to_list(g), to_list(u), to_list(v)


def hensel_lift_factorization(m, p, Q):
    """Lift x^m - 1 = prod f_r(x) from F_p[x] to (Z/p^Q)[x] via quadratic Hensel lifting."""
    mod_p_factors = [list(f) for f in factor_xm_minus_1_mod_p(m, p)]
    if len(mod_p_factors) == 1:
        f = [(-1) % (p**Q)] + [0] * (m - 1) + [1]
        return [f]

    def lift_pair(A, B, target_poly, p, Q):
        # Lift A * B = target_poly mod p^Q (A, B monic, coprime mod p)
        g, U, V = _poly_xgcd_fp(A, B, p)
        assert g == [1]
        cur_q = p
        while cur_q < p ** Q:
            next_q = min(cur_q * cur_q, p ** Q)
            # Lift A, B
            AB = _poly_mul_mod(A, B, next_q)
            diff = [( (target_poly[i] if i < len(target_poly) else 0) - (AB[i] if i < len(AB) else 0) ) % next_q
                    for i in range(max(len(target_poly), len(AB)))]
            diff = gl.trim(diff)
            # diff = U*A*diff + V*B*diff -> A' = A + (V*diff mod A), B' = B + (U*diff mod B)
            _, rA = _poly_divmod_monic(_poly_mul_mod(V, diff, next_q), A, next_q)
            _, rB = _poly_divmod_monic(_poly_mul_mod(U, diff, next_q), B, next_q)
            A = [( (A[i] if i < len(A) else 0) + (rA[i] if i < len(rA) else 0) ) % next_q for i in range(len(A))]
            B = [( (B[i] if i < len(B) else 0) + (rB[i] if i < len(rB) else 0) ) % next_q for i in range(len(B))]
            # Lift Bezout U, V: U*A + V*B = 1 mod next_q
            if next_q < p ** Q:
                UA = _poly_mul_mod(U, A, next_q)
                VB = _poly_mul_mod(V, B, next_q)
                n_uv = max(len(UA), len(VB), 1)
                err = [((1 if i == 0 else 0) - (UA[i] if i < len(UA) else 0) - (VB[i] if i < len(VB) else 0)) % next_q for i in range(n_uv)]
                err = gl.trim(err)
                # U' = U + (U*err mod B), V' = V + (V*err mod A) + quot*A? Simpler: q_b, r_b = divmod(U*err, B); U' = U + r_b; V' = V + V*err + q_b*A
                qb, rb = _poly_divmod_monic(_poly_mul_mod(U, err, next_q), B, next_q)
                U = gl.trim([((U[i] if i < len(U) else 0) + (rb[i] if i < len(rb) else 0)) % next_q for i in range(max(len(U), len(rb)))])
                Verr = _poly_mul_mod(V, err, next_q)
                qbA = _poly_mul_mod(qb, A, next_q)
                n_v = max(len(V), len(Verr), len(qbA))
                V = gl.trim([((V[i] if i < len(V) else 0) + (Verr[i] if i < len(Verr) else 0) + (qbA[i] if i < len(qbA) else 0)) % next_q for i in range(n_v)])
            cur_q = next_q
        return A, B

    # Recursive binary tree lifting
    def split_lift(facs, target_poly):
        if len(facs) == 1:
            return [target_poly]
        mid = len(facs) // 2
        A0 = [1]
        for f in facs[:mid]:
            A0 = _poly_mul_mod(A0, f, p)
        B0 = [1]
        for f in facs[mid:]:
            B0 = _poly_mul_mod(B0, f, p)
        A, B = lift_pair(A0, B0, target_poly, p, Q)
        return split_lift(facs[:mid], A) + split_lift(facs[mid:], B)

    target = [(-1) % (p**Q)] + [0] * (m - 1) + [1]
    lifted = split_lift(mod_p_factors, target)
    # Verify exact product mod p^Q
    prod = [1]
    for f in lifted:
        prod = _poly_mul_mod(prod, f, p**Q)
    assert prod == target
    return lifted


class UnramRing:
    """Unramified quotient ring O_r / p^Q = (Z/p^Q)[w]/(f(w)), deg(f) = d."""
    def __init__(self, p, f_lifted, Q):
        self.p = p
        self.f = f_lifted
        self.d = len(f_lifted) - 1
        self.Q = Q
        self.q = p ** Q
        self.zero = (0,) * self.d
        self.one = (1,) + (0,) * (self.d - 1)

    def red(self, a, q=None):
        if q is None:
            q = self.q
        return tuple((a[j] if j < len(a) else 0) % q for j in range(self.d))

    def is_zero(self, a):
        return all(x == 0 for x in a)

    def is_unit(self, a):
        return any(x % self.p != 0 for x in a)

    def val(self, a):
        return min((g7.vp_int(x, self.p) for x in a if x), default=inf)

    def add(self, a, b, q=None):
        if q is None:
            q = self.q
        return tuple((x + y) % q for x, y in zip(a, b))

    def sub(self, a, b, q=None):
        if q is None:
            q = self.q
        return tuple((x - y) % q for x, y in zip(a, b))

    def mul(self, a, b, q=None):
        if q is None:
            q = self.q
        d = self.d
        if d == 1:
            return ((a[0] * b[0]) % q,)
        P = [0] * (2 * d - 1)
        for i, x in enumerate(a):
            if x:
                for j, y in enumerate(b):
                    if y:
                        P[i + j] = (P[i + j] + x * y) % q
        f = self.f
        for deg in range(2 * d - 2, d - 1, -1):
            c = P[deg]
            if c:
                for j in range(d):
                    P[deg - d + j] = (P[deg - d + j] - c * f[j]) % q
        return tuple(P[:d])

    def inv(self, a, q=None):
        if q is None:
            q = self.q
        p = self.p
        if self.d == 1:
            return (pow(a[0], -1, q),)
        # Invert mod p via xgcd over F_p[w]
        g, u, _ = _poly_xgcd_fp(list(a), [c % p for c in self.f], p)
        assert g == [1]
        v = self.red(u, p)
        cur = p
        while cur < q:
            nxt = min(cur * cur, q)
            av = self.mul(a, v, nxt)
            two_minus = self.sub((2 % nxt,) + (0,) * (self.d - 1), av, nxt)
            v = self.mul(v, two_minus, nxt)
            cur = nxt
        assert self.mul(a, v, q) == self.one
        return v

    def pow_w(self, exp, q=None):
        if q is None:
            q = self.q
        if self.d == 1:
            w = (-self.f[0]) % q
            return (pow(w, exp, q),)
        base = (0, 1) + (0,) * (self.d - 2)
        res = self.one
        while exp:
            if exp & 1:
                res = self.mul(res, base, q)
            exp >>= 1
            if exp:
                base = self.mul(base, base, q)
        return res


# ---------- 2. Ramified DVR over O_r: O_r[pi] / (pi^T) ----------

class UnramDVR:
    """Power-basis arithmetic in O_r[zeta_{p^i}] / pi^T, uniformizer pi = zeta_{p^i} - 1 (or p for i=0).
    Elements are e-tuples of d-tuples (each coeff in O_r / p^{ceil((T-j)/e)}).
    """
    def __init__(self, U: UnramRing, i: int):
        self.U = U
        self.p = U.p
        self.i = i
        self.e = gl.e(U.p, i)
        if i == 0:
            self.f = [-U.p, 1]
        else:
            self.f = [sum(comb(j * (U.p ** (i - 1)), l) for j in range(U.p) if j * (U.p ** (i - 1)) >= l)
                      for l in range(self.e + 1)]
        self.zero = (U.zero,) * self.e
        self.one = (U.one,) + (U.zero,) * (self.e - 1)

    def red(self, A, T):
        p, e, U = self.p, self.e, self.U
        out = []
        for j in range(e):
            h = max(0, (T - j + e - 1) // e)
            if h == 0 or j >= len(A):
                out.append(U.zero)
            else:
                out.append(U.red(A[j], p ** h))
        return tuple(out)

    def val(self, A):
        e, U = self.e, self.U
        return min((e * U.val(x) + j for j, x in enumerate(A) if not U.is_zero(x)), default=inf)

    def add(self, A, B, T):
        U = self.U
        return self.red([U.add(x, y) for x, y in zip(A, B)], T)

    def sub(self, A, B, T):
        U = self.U
        return self.red([U.sub(x, y) for x, y in zip(A, B)], T)

    def mul(self, A, B, T):
        e, f, U = self.e, self.f, self.U
        q = self.p ** ((T + e - 1) // e)
        P = [U.zero] * (2 * e - 1)
        for i, x in enumerate(A):
            if not U.is_zero(x):
                for j, y in enumerate(B):
                    if not U.is_zero(y):
                        P[i + j] = U.add(P[i + j], U.mul(x, y, q), q)
        for deg in range(2 * e - 2, e - 1, -1):
            c = P[deg]
            if not U.is_zero(c):
                for j in range(e):
                    fj = f[j] % q
                    if fj:
                        scaled = tuple((val * fj) % q for val in c)
                        P[deg - e + j] = U.sub(P[deg - e + j], scaled, q)
        return self.red(P, T)

    def mulpi(self, A, T):
        e, f, U = self.e, self.f, self.U
        q = self.p ** ((T + e - 1) // e)
        last = A[-1]
        out = []
        for j in range(e):
            prev = A[j - 1] if j else U.zero
            fj = f[j] % q
            if fj and not U.is_zero(last):
                sub_term = tuple((val * fj) % q for val in last)
                out.append(U.sub(prev, sub_term, q))
            else:
                out.append(prev)
        return self.red(out, T)

    def pow(self, A, n, T):
        R = self.red(self.one, T)
        while n:
            if n & 1:
                R = self.mul(R, A, T)
            n >>= 1
            if n:
                A = self.mul(A, A, T)
        return R

    def ppow(self, b, T):
        if b >= T:
            return self.zero
        return self.pow(self.mulpi(self.one, T), b, T)

    def divpi(self, A, T):
        assert T >= 1
        U, f, p, e = self.U, self.f, self.p, self.e
        assert all(x % p == 0 for x in A[0])
        z = tuple(x // f[0] for x in A[0])
        q = p ** ((T + e - 1) // e)
        out = []
        for j in range(e):
            nxt = A[j + 1] if j + 1 < e else U.zero
            fj1 = f[j + 1]
            sub_term = tuple((val * fj1) % q for val in z)
            out.append(U.sub(nxt, sub_term, q))
        return self.red(out, T - 1)

    def divpow(self, A, b, T):
        assert b <= T
        if self.e == 1:
            z = (-self.f[0]) ** b
            return self.red([tuple(x // z for x in A[0])], T - b)
        for j in range(b):
            A = self.divpi(A, T - j)
        return A

    def inv(self, A, T):
        assert T >= 1 and self.val(A) == 0
        v0 = self.U.inv(A[0], self.p)
        v = self.red([v0], 1)
        n = 1
        while n < T:
            n = min(2 * n, T)
            two = self.red([(2 % self.p**((n+self.e-1)//self.e),) + (0,)*(self.U.d-1)], n)
            v = self.mul(v, self.sub(two, self.mul(A, v, n), n), n)
        assert self.mul(A, v, T) == self.red(self.one, T)
        return v

    def unitp(self, T):
        # pi^e = -p * sum(f_j/p * pi^j)
        U = self.U
        q = self.p ** ((T + self.e - 1) // self.e)
        coeffs = [((-x // self.p) % q,) + (0,) * (U.d - 1) for x in self.f[:-1]]
        return self.inv(self.red(coeffs, T), T)

    def eval_unram(self, F_u, T):
        """Evaluate F_u = [M_0, ..., M_{p^a - 1}] (entries in O_r) at zeta_{p^i} = 1 + pi."""
        k = len(F_u[0])
        A = [[self.zero for _ in range(k)] for _ in range(k)]
        for M in reversed(F_u):
            for r in range(k):
                for s in range(k):
                    z = A[r][s]
                    if self.i:
                        z = self.add(z, self.mulpi(z, T), T)
                    A[r][s] = self.add(z, self.red([M[r][s]], T), T)
        return A


# ---------- 3. Polynomial arithmetic over S_d^(r) = (O_r / p^d)[t] / (t^D) ----------

def u_trim(a, U):
    i = len(a)
    while i and U.is_zero(a[i - 1]):
        i -= 1
    return a[:i]

def u_red(a, U, q, D):
    return u_trim([U.red(v, q) for v in a[:D]], U)

def u_add(a, b, U, q, D):
    n = min(D, max(len(a), len(b)))
    return u_trim([U.add(a[i] if i < len(a) else U.zero, b[i] if i < len(b) else U.zero, q) for i in range(n)], U)

def u_sub(a, b, U, q, D):
    n = min(D, max(len(a), len(b)))
    return u_trim([U.sub(a[i] if i < len(a) else U.zero, b[i] if i < len(b) else U.zero, q) for i in range(n)], U)

def u_mul(a, b, U, q, D):
    if not a or not b or not D:
        return []
    a = a[:D]; b = b[:D]
    n = min(D, len(a) + len(b) - 1)
    out = [U.zero] * n
    for i, x in enumerate(a):
        if not U.is_zero(x):
            for j, y in enumerate(b[:n - i]):
                if not U.is_zero(y):
                    out[i + j] = U.add(out[i + j], U.mul(x, y, q), q)
    return u_trim(out, U)

def u_inv_unit(a, U, q, D):
    assert a and U.is_unit(a[0])
    v = [U.inv(a[0], q)]
    if len(a) == 1:
        return v
    n = 1
    two = [(2 % q,) + (0,) * (U.d - 1)]
    while n < D:
        n = min(2 * n, D)
        av = u_mul(a[:n], v, U, q, n)
        v = u_mul(v, u_sub(two, av, U, q, n), U, q, n)
    return v

def u_order(a, U, D):
    for j, x in enumerate(a):
        if U.is_unit(x):
            return j
    return D

def u_shift(a, s, U, D):
    return ([U.zero] * s + a[:D - s]) if a and s < D else []

def u_divp(a, U, qnext):
    p = U.p
    return u_trim([tuple((x // p) % qnext for x in c) for c in a], U)


def poly_length_unram(G, U, depth, D):
    """Exact O_r-length of coker G over S_depth^(r) = (O_r / p^depth)[t]/(t^D).
    Note: Z_p-length is d_r * (O_r-length)!
    Uses exact unit-pivot deletion (T8.1) at every layer d = depth, ..., 1.
    """
    if not G:
        return 0
    p = U.p
    q = p ** depth
    G = [[u_red(v, U, q, D) for v in row] for row in G]
    L = 0
    for d in range(depth, 0, -1):
        q = p ** d
        # Exact unit-pivot deletion over S_d^(r)
        m = len(G)
        if m == 0:
            break
        l = len(G[0])
        active_rows = list(range(m))
        active_cols = list(range(l))
        while active_rows and active_cols:
            best = None
            best_pos = None
            for r in active_rows:
                row = G[r]
                for c in active_cols:
                    val = row[c]
                    if val and U.is_unit(val[0]):
                        score = len(val)
                        if best is None or score < best:
                            best = score
                            best_pos = (r, c)
                            if score == 1:
                                break
                if best == 1:
                    break
            if best_pos is None:
                break
            pr, pc = best_pos
            inv_u = u_inv_unit(G[pr][pc], U, q, D)
            piv_row = {c: u_mul(G[pr][c], inv_u, U, q, D) for c in active_cols if c != pc and G[pr][c]}
            if piv_row:
                for r in active_rows:
                    if r == pr or not G[r][pc]:
                        continue
                    f = G[r][pc]
                    for c, pv in piv_row.items():
                        G[r][c] = u_sub(G[r][c], u_mul(f, pv, U, q, D), U, q, D)
            active_rows.remove(pr)
            active_cols.remove(pc)
        if not active_rows:
            break
        keep_cols = [c for c in active_cols if any(G[r][c] for r in active_rows)]
        G = [[G[r][c] for c in keep_cols] for r in active_rows]
        m = len(G)
        l = len(G[0]) if m else 0
        if l == 0:
            L += d * m * D
            break

        # Diagonalize mod p over F_{p^{d_r}}[t]/(t^D)
        piv = []
        for j in range(min(m, l)):
            s, ii, jj = D, j, j
            for i in range(j, m):
                for b in range(j, l):
                    if G[i][b]:
                        v = u_order(G[i][b], U, D)
                        if v < s:
                            s, ii, jj = v, i, b
                            if s == 1:
                                break
                if s == 1:
                    break
            if s == D:
                break
            if ii != j:
                G[j], G[ii] = G[ii], G[j]
            if jj != j:
                for row in G:
                    row[j], row[jj] = row[jj], row[j]
            inv = u_inv_unit(u_red(G[j][j][s:], U, p, D), U, p, D)
            G[j] = [u_mul(x, inv, U, q, D) if x else [] for x in G[j]]
            nz_j = [(b, G[j][b]) for b in range(l) if G[j][b]]
            for i in range(j + 1, m):
                if not G[i][j]:
                    continue
                f = u_red(G[i][j][s:], U, p, D)
                if f:
                    for b, y in nz_j:
                        G[i][b] = u_sub(G[i][b], u_mul(y, f, U, q, D), U, q, D)
            if d > 1:
                nz_col_j = [(i, G[i][j]) for i in range(m) if G[i][j]]
                for b in range(j + 1, l):
                    if not G[j][b]:
                        continue
                    f = u_red(G[j][b][s:], U, p, D)
                    if f:
                        for i, y in nz_col_j:
                            G[i][b] = u_sub(G[i][b], u_mul(y, f, U, q, D), U, q, D)
            piv.append(s)
        r = len(piv)
        L += sum(piv) + (m - r) * D
        if d == 1:
            break
        qnext = q // p
        Z = [[] for _ in range(m)]
        for j in range(l):
            if j < r:
                for i in range(m):
                    Z[i].append(u_red(G[i][j], U, qnext, D))
                if piv[j] > 0:
                    sh = D - piv[j]
                    for i in range(m):
                        v = G[i][j]
                        Z[i].append(u_divp(u_shift(v, sh, U, D), U, qnext) if v else [])
            else:
                for i in range(m):
                    v = G[i][j]
                    Z[i].append(u_divp(v, U, qnext) if v else [])
        keep = [j for j in range(len(Z[0])) if any(Z[i][j] for i in range(m))]
        G = [[row[j] for j in keep] for row in Z]
    return L


def solve_unram_factor(U: UnramRing, a: int, F_u, max_T=512):
    """Solve exact O_r-SNF profile of F_u in M_k(O_r[C_{p^a}]) using GLN.7+8 over O_r.
    Returns Counter of p-valuations (each multiplied by d_r for Z_p-SNF!).
    """
    p = U.p
    k = len(F_u[0])
    # Extract branches i = 0..a via finite-precision diagonalization over UnramDVR
    bs = []
    for i in range(a + 1):
        D = UnramDVR(U, i)
        c = gl.c(p, a, i)
        T = max(1, c)
        # Ensure U has enough precision
        while T <= max_T:
            assert (T + D.e - 1) // D.e <= U.Q
            A = D.eval_unram(F_u, T)
            B = g7.diagonal(D, A, T, c)
            finite = [b for b in B.vals if b != inf]
            if len(finite) == k:
                R = g7.need(max(finite, default=0), D.e, c, k, k)
                if T >= R:
                    bs.append(B)
                    break
                T = R
            else:
                # For singular check in test harness, lift T up to U.Q * D.e
                if T >= U.Q * D.e:
                    bs.append(B)
                    break
                T = min(2 * T, U.Q * D.e)
    # Ambient O_r-profile
    H = Counter()
    for B in bs:
        e = B.D.e
        for b in B.vals:
            if b == inf:
                H[inf] += e
            else:
                q_b, rem = divmod(b, e)
                H[q_b] += e - rem
                if rem:
                    H[q_b + 1] += rem
    if a == 0:
        return Counter({v: cnt * U.d for v, cnt in H.items()})

    # Defect via poly_length_unram
    D_deg = p ** (a - 1)
    q_mod = p ** a
    d_total = k * (p ** a - 1) // (p - 1)

    def u_phi(i):
        raw = gl.phi_trunc(p, a, i)
        return [(x % q_mod,) + (0,) * (U.d - 1) for x in raw]

    def defect_u(h):
        m_rows = 2 * k * (a + 1)
        cols = []
        for i in range(a + 1):
            f_i = u_phi(i)
            c_i = gl.c(p, a, i)
            tc = [U.zero] * c_i + [U.one] if (i > 0 and c_i < D_deg) else None
            for l_idx in range(2 * k):
                row = i * 2 * k + l_idx
                if f_i:
                    z = [[] for _ in range(m_rows)]; z[row] = f_i; cols.append(z)
                if tc is not None:
                    z = [[] for _ in range(m_rows)]; z[row] = tc; cols.append(z)
        for l_idx in range(2 * k):
            z = [[] for _ in range(m_rows)]
            for i in range(a + 1):
                z[i * 2 * k + l_idx] = [U.one]
            cols.append(z)
        for i, B in enumerate(bs):
            for j in range(k):
                pair_vec = g7.pair(B, h, j)
                z = [[] for _ in range(m_rows)]
                z[2 * k * i:2 * k * (i + 1)] = [u_red(list(v), U, q_mod, D_deg) for v in pair_vec]
                cols.append(z)
        G = [list(row) for row in zip(*cols)]
        return d_total - poly_length_unram(G, U, a, D_deg)

    ts = set()
    for B in bs:
        e, c = B.D.e, B.c
        for b in B.vals:
            if b != inf:
                ts.update(range(max(1, (b - c) // e + 1), (b + c + e - 1) // e + 1))
    cache = {0: 0}
    def f_h(h):
        if h not in cache:
            cache[h] = defect_u(h)
        return cache[h]
    for t in sorted(ts):
        delta = f_h(t) - f_h(t - 1)
        H[t - 1] += delta
        H[t] -= delta
    assert all(x >= 0 for x in H.values())
    # Scale multiplicities by d_r = [O_r : Z_p] to get exact Z_p-SNF!
    return Counter({v: cnt * U.d for v, cnt in (+H).items()})


def solve_cn(F, p, a, m, Q=24):
    """Exact p-local SNF of C_n-circulant F (n = p^a * m, gcd(p, m) = 1) via Theorem T9.1."""
    assert gcd(p, m) == 1
    n = (p ** a) * m
    pa = p ** a
    k = F[0].rows
    factors = hensel_lift_factorization(m, p, Q)

    # CRT isomorphism C_n -> C_{p^a} x C_m:
    # j mod n corresponds to (u = j mod p^a, v = j mod m), since gcd(p^a, m) = 1!
    total = Counter()
    for f_lifted in factors:
        U = UnramRing(p, f_lifted, Q)
        # Project F onto O_r[C_{p^a}]: F_u[u] = sum_{j ≡ u (mod p^a)} F_j * w^{j mod m}
        w_pows = [U.pow_w(v) for v in range(m)]
        F_u = [[[U.zero for _ in range(k)] for _ in range(k)] for _ in range(pa)]
        for j in range(n):
            u = j % pa
            v = j % m
            wv = w_pows[v]
            Fj = F[j]
            for r in range(k):
                for s in range(k):
                    val = int(Fj[r, s])
                    if val:
                        term = tuple((c * val) % U.q for c in wv)
                        F_u[u][r][s] = U.add(F_u[u][r][s], term)
        total += solve_unram_factor(U, a, F_u)
    return +total


def main():
    rng = random.Random(20261231)
    t0 = time.perf_counter()
    counts = Counter()

    # Test arbitrary C_n = C_{p^a * m} across split (d_r=1) and inert (d_r>1) unramified factors!
    configs = [
        # (p, a, m, k, num_cases)
        (2, 1, 3, 1, 8),   # C_6, d_r = 1, 2
        (2, 1, 3, 2, 6),   # C_6, k=2 (N=12), noncommuting
        (2, 2, 3, 1, 8),   # C_12, d_r = 1, 2
        (2, 2, 3, 2, 5),   # C_12, k=2 (N=24)
        (2, 1, 5, 1, 6),   # C_10, d_r = 1, 4
        (2, 2, 5, 1, 5),   # C_20, d_r = 1, 4
        (2, 1, 7, 1, 5),   # C_14, d_r = 1, 3, 3
        (2, 3, 3, 1, 5),   # C_24, a=3 (gluing defect active!), d_r = 1, 2
        (3, 1, 2, 2, 6),   # C_6, split d_r = 1, 1, k=2
        (3, 2, 2, 1, 6),   # C_18, split d_r = 1, 1
        (3, 1, 5, 1, 5),   # C_15, d_r = 1, 4
        (5, 1, 4, 1, 5),   # C_20, fully split d_r = 1, 1, 1, 1
        (5, 1, 3, 1, 5),   # C_15, d_r = 1, 2
    ]

    for p, a, m, k, num in configs:
        n = (p ** a) * m
        for idx in range(num):
            # Generate random structured matrices (include noncommuting & moderate p-valuations)
            F = [S.Matrix(k, k, [rng.randrange(-3, 4) for _ in range(k * k)]) for _ in range(n)]
            if idx % 3 == 0:
                F = [M * (p ** (1 + idx % 2)) for M in F]
            if idx % 4 == 1:
                F[0] += S.eye(k) * (p ** (a + 1))
            H_cn = solve_cn(F, p, a, m, Q=20)
            H_ref = old.snf(old.circ(F), p)
            assert H_cn == H_ref, f'MISMATCH on C_{n} (p={p}, a={a}, m={m}, k={k}): {H_cn} vs {H_ref}'
            counts['cn_exact_snf_match'] += 1
            if any(F[i] * F[j] != F[j] * F[i] for i in range(min(n, 4)) for j in range(i)):
                counts['cn_noncommuting'] += 1
        print(f'C_{n} (p={p}, a={a}, m={m}, k={k}): {num}/{num} PASS', file=sys.stderr, flush=True)

    res = {
        'status': 'PASS',
        'counts': dict(counts),
        'configs_tested': len(configs),
        'seconds': round(time.perf_counter() - t0, 3),
    }
    print(json.dumps(res, indent=2))
    out_path = os.path.join(os.path.dirname(__file__), 'KFM_GLN_9_Cn_results.json')
    with open(out_path, 'w') as fp:
        json.dump(res, fp, indent=2)


if __name__ == '__main__':
    main()
