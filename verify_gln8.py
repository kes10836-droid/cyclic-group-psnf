"""KFM-GLN.8: Exact unit-pivot (s_j = 0) Schur-complement deletion over S_d,
branch-local pre-reduction with diagonal ideal theorem (f*U_bot ~ f*I_k) & h-state memoization,
and zero-trust verification.
"""
from collections import Counter
from math import inf
import os, sys, time, random, json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sympy as S
import verify_gln5 as old
import verify_gln6 as gl
import verify_gln7 as g7
from t01_reference import fmt


def inv_unit_ring(a, p, depth, D):
    """Exact inverse of unit a in S_depth = (Z/p^depth)[t]/(t^D), where a[0] % p != 0.
    Uses Newton lifting in degree over Z/p^depth: O(log D) truncated products.
    """
    q = p ** depth
    assert a and (a[0] % p != 0)
    v = [pow(a[0], -1, q)]
    if len(a) == 1:
        return v
    n = 1
    while n < D:
        n = min(2 * n, D)
        av = gl.mul(a[:n], v, q, n)
        two_minus = gl.sub([2 % q], av, q, n)
        v = gl.mul(v, two_minus, q, n)
    return v


def _eliminate_unit_pivots(G, p, d, D, stats=None):
    """Exhaustively eliminate all unit pivots (s = 0, i.e. G[i][j][0] % p != 0)
    EXACTLY over S_d = (Z/p^d)[t]/(t^D), permanently deleting the pivot row and column.
    Uses Markowitz sparsity ordering to minimize fill-in.
    """
    q = p ** d
    m = len(G)
    if not m:
        return []
    l = len(G[0])
    if not l:
        return G

    active_rows = list(range(m))
    active_cols = list(range(l))

    while active_rows and active_cols:
        row_nnz = {}
        col_nnz = {c: 0 for c in active_cols}
        for r in active_rows:
            cnt = 0
            row = G[r]
            for c in active_cols:
                if row[c]:
                    cnt += 1
                    col_nnz[c] += 1
            row_nnz[r] = cnt

        best = None
        best_pos = None
        for r in active_rows:
            row = G[r]
            rn = row_nnz[r] - 1
            for c in active_cols:
                val = row[c]
                if val and (val[0] % p != 0):
                    score = (rn * (col_nnz[c] - 1), len(val), rn)
                    if best is None or score < best:
                        best = score
                        best_pos = (r, c)
                        if score == (0, 1, 0):
                            break
            if best == (0, 1, 0):
                break

        if best_pos is None:
            break

        pr, pc = best_pos
        u = G[pr][pc]
        if stats is not None:
            stats['unit_pivots_deleted'] = stats.get('unit_pivots_deleted', 0) + 1

        inv_u = None if u == [1] else inv_unit_ring(u, p, d, D)

        piv_row = {}
        row_p = G[pr]
        for c in active_cols:
            if c == pc:
                continue
            v = row_p[c]
            if v:
                piv_row[c] = v if inv_u is None else gl.mul(v, inv_u, q, D)

        if piv_row:
            for r in active_rows:
                if r == pr:
                    continue
                f = G[r][pc]
                if not f:
                    continue
                row_r = G[r]
                for c, pv in piv_row.items():
                    prod = gl.mul(f, pv, q, D)
                    if prod:
                        row_r[c] = gl.sub(row_r[c], prod, q, D)

        active_rows.remove(pr)
        active_cols.remove(pc)

    if not active_rows:
        return []
    keep_cols = [c for c in active_cols if any(G[r][c] for r in active_rows)]
    return [[G[r][c] for c in keep_cols] for r in active_rows]


def poly_length_v8(G, p, depth, D, stats=None):
    """Exact length of coker G over S_depth = (Z/p^depth)[t]/(t^D).
    At every layer d = depth, ..., 1:
      1) Exhaustively delete all unit pivots (s = 0) EXACTLY over S_d (permanently shrinking rows & cols).
      2) Diagonalize remaining non-unit pivots (s >= 1) mod p (skipping redundant column ops at d == 1)
         and perform exact p-colon lift to S_{d-1}.
    """
    if not G:
        return 0
    m = len(G)
    l = len(G[0])
    q = p ** depth
    G = [[gl.red(v, q, D) for v in row] for row in G]
    L = 0
    if stats is None:
        stats = {}
    stats.setdefault('layers', 0)
    stats.setdefault('max_rows_after_unit', 0)
    stats.setdefault('max_cols_after_unit', 0)
    stats.setdefault('unit_pivots_deleted', 0)

    for d in range(depth, 0, -1):
        q = p ** d
        stats['layers'] += 1

        # Step 1: Exact unit-pivot deletion over S_d
        G = _eliminate_unit_pivots(G, p, d, D, stats)
        m = len(G)
        if m == 0:
            break
        l = len(G[0])
        stats['max_rows_after_unit'] = max(stats['max_rows_after_unit'], m)
        stats['max_cols_after_unit'] = max(stats['max_cols_after_unit'], l)

        if l == 0:
            L += d * m * D
            break

        # Step 2: Diagonalize remaining entries mod p (all have order >= 1)
        piv = []
        for j in range(min(m, l)):
            s, ii, jj = D, j, j
            for i in range(j, m):
                row_i = G[i]
                for b in range(j, l):
                    entry = row_i[b]
                    if entry:
                        v = gl.order(entry, p, D)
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
            inv = gl.inv_unit(gl.red(G[j][j][s:], p, D), p, D)
            G[j] = [gl.mul(x, inv, q, D) if x else [] for x in G[j]]
            row_j = G[j]
            # Pre-collect nonzero entries of row_j for sparse row elimination
            nz_j = [(b, row_j[b]) for b in range(l) if row_j[b]]
            for i in range(j + 1, m):
                if not G[i][j]:
                    continue
                f = gl.red(G[i][j][s:], p, D)
                if f:
                    row_i = G[i]
                    for b, y in nz_j:
                        row_i[b] = gl.sub(row_i[b], gl.mul(y, f, q, D), q, D)
            if d > 1:
                # Column operations are only needed when lifting to d-1 (at d == 1, G[i][j] = 0 mod p for i > j)
                nz_col_j = [(i, G[i][j]) for i in range(m) if G[i][j]]
                for b in range(j + 1, l):
                    if not row_j[b]:
                        continue
                    f = gl.red(row_j[b][s:], p, D)
                    if f:
                        for i, y in nz_col_j:
                            G[i][b] = gl.sub(G[i][b], gl.mul(y, f, q, D), q, D)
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
                    Z[i].append(gl.red(G[i][j], qnext, D))
                if piv[j] > 0:
                    sh = D - piv[j]
                    for i in range(m):
                        v = G[i][j]
                        Z[i].append(gl.divp(gl.shift(v, sh, D), p, qnext) if v else [])
            else:
                for i in range(m):
                    v = G[i][j]
                    Z[i].append(gl.divp(v, p, qnext) if v else [])
        keep = [j for j in range(len(Z[0])) if any(Z[i][j] for i in range(m))]
        G = [[row[j] for j in keep] for row in Z]
    return L


def _branch_state(B, h):
    """Canonical h-reuse key for branch B: entries outside |b - e*h| < c are constant."""
    e = B.D.e
    c = B.c
    H = e * h
    st = []
    for b in B.vals:
        if b == inf or b - H >= c:
            st.append(-1)   # constant (V, 0)
        elif H - b >= c:
            st.append(-2)   # constant (0, Ui)
        else:
            st.append(h)    # active window
    return tuple(st)


def _reduce_branch_block(p, a, i, B, h):
    """Exact S_a-unimodular local elimination of branch i's k pair columns!
    Theorem T8.2 (Diagonal Ideal Compression):
      Since U = [U_top; U_bot] in GL_{2k}(S_a) is invertible, U_bot has right inverse W_right
      (U_bot * W_right = I_k). Thus colspan_{S_a}(f * U_bot) == colspan_{S_a}(f * I_k) and
      colspan_{S_a}(t^{c_i} * U_bot) == colspan_{S_a}(t^{c_i} * I_k)!
      This replaces 2k dense columns per ideal generator by k purely diagonal 1-entry columns!
    """
    D = p ** (a - 1)
    q = p ** a
    k = len(B.vals)
    m = 2 * k

    P_cols = [[gl.red(list(v), q, D) for v in g7.pair(B, h, j)] for j in range(k)]
    f = list(gl.phi_trunc(p, a, i))
    c_i = gl.c(p, a, i)
    has_tc = (i > 0 and c_i < D)
    tc = [0] * c_i + [1] if has_tc else None

    P = [[P_cols[j][r] for j in range(k)] for r in range(m)]
    U = [[([1] if r == col else []) for col in range(m)] for r in range(m)]

    active_rows = list(range(m))
    used_cols = set()
    for _ in range(k):
        best = None
        best_pos = None
        for r in active_rows:
            for j in range(k):
                if j in used_cols:
                    continue
                val = P[r][j]
                if val and (val[0] % p != 0):
                    score = (len(val), sum(1 for c in range(k) if c not in used_cols and P[r][c]))
                    if best is None or score < best:
                        best = score
                        best_pos = (r, j)
                        if score == (1, 1):
                            break
            if best == (1, 1):
                break
        if best_pos is None:
            break
        pr, pc = best_pos
        u = P[pr][pc]
        inv_u = None if u == [1] else inv_unit_ring(u, p, a, D)
        if inv_u is not None:
            for j in range(k):
                if P[pr][j]:
                    P[pr][j] = gl.mul(P[pr][j], inv_u, q, D)
            for col in range(m):
                if U[pr][col]:
                    U[pr][col] = gl.mul(U[pr][col], inv_u, q, D)
        for r in active_rows:
            if r == pr:
                continue
            fac = P[r][pc]
            if not fac:
                continue
            P[r][pc] = []
            for j in range(k):
                if j != pc and P[pr][j]:
                    P[r][j] = gl.sub(P[r][j], gl.mul(fac, P[pr][j], q, D), q, D)
            for col in range(m):
                if U[pr][col]:
                    U[r][col] = gl.sub(U[r][col], gl.mul(fac, U[pr][col], q, D), q, D)
        active_rows.remove(pr)
        used_cols.add(pc)

    nr = len(active_rows)
    U_bot = [U[r] for r in active_rows]
    # Exact diagonal ideal columns (Theorem T8.2): f * I_{nr} and (if has_tc) tc * I_{nr}!
    C_cols = []
    if f:
        for r in range(nr):
            col = [[] for _ in range(nr)]
            col[r] = f
            C_cols.append(col)
    if has_tc:
        for r in range(nr):
            col = [[] for _ in range(nr)]
            col[r] = tc
            C_cols.append(col)
    for j in range(k):
        if j not in used_cols:
            col_p = [P[r][j] for r in active_rows]
            if any(col_p):
                C_cols.append(col_p)
    return U_bot, C_cols


def defect_v8(p, a, bs, h, branch_cache=None, stats=None):
    """Fast exact defect via branch-local unit-pivot elimination + diagonal ideal compression + h-state memoization."""
    if a == 0:
        return 0
    k = len(bs[0].vals)
    d = k * (p ** a - 1) // (p - 1)
    if branch_cache is None:
        branch_cache = {}

    U_blocks = []
    C_blocks = []
    total_rows = 0
    total_local_cols = 0
    for i, B in enumerate(bs[:a + 1]):
        key = (i, _branch_state(B, h))
        if key in branch_cache:
            U_bot, C_cols = branch_cache[key]
            if stats is not None:
                stats['branch_cache_hits'] = stats.get('branch_cache_hits', 0) + 1
        else:
            U_bot, C_cols = _reduce_branch_block(p, a, i, B, h)
            branch_cache[key] = (U_bot, C_cols)
            if stats is not None:
                stats['branch_cache_misses'] = stats.get('branch_cache_misses', 0) + 1
        U_blocks.append(U_bot)
        C_blocks.append(C_cols)
        total_rows += len(U_bot)
        total_local_cols += len(C_cols)

    total_cols = 2 * k + total_local_cols
    G = [[[] for _ in range(total_cols)] for _ in range(total_rows)]
    r_off = 0
    c_off = 2 * k
    for U_bot, C_cols in zip(U_blocks, C_blocks):
        nr = len(U_bot)
        for r in range(nr):
            G[r_off + r][:2 * k] = U_bot[r]
        for j, col in enumerate(C_cols):
            for r in range(nr):
                if col[r]:
                    G[r_off + r][c_off + j] = col[r]
        r_off += nr
        c_off += len(C_cols)

    l = poly_length_v8(G, p, a, p ** (a - 1), stats)
    z = d - l
    assert 0 <= z <= d, (p, a, h, z, d)
    return z


def profile_v8(p, a, bs, stats=None):
    """Full p-SNF profile using GLN.8 fast glue with h-state branch memoization."""
    H = old.ambient(bs, a)
    ts = set()
    for i, B in enumerate(bs[:a + 1]):
        e = B.D.e
        c = B.c
        for b in B.vals:
            if b != inf:
                ts.update(range(max(1, (b - c) // e + 1), (b + c + e - 1) // e + 1))
    cache = {0: 0}
    branch_cache = {}
    def f(h):
        if h not in cache:
            cache[h] = defect_v8(p, a, bs, h, branch_cache, stats)
        return cache[h]
    for t in sorted(ts):
        delta = f(t) - f(t - 1)
        H[t - 1] += delta
        H[t] -= delta
    assert all(x >= 0 for x in H.values()) and sum(H.values()) == len(bs[0].vals) * (p ** a)
    return +H, cache


def main():
    rng = random.Random(20261231)
    t0 = time.perf_counter()
    counts = Counter()

    # 1. Verify exact unit inversion over S_d = (Z/p^d)[t]/(t^D)
    for p, d, D in [(2, 1, 8), (2, 4, 16), (2, 6, 32), (3, 3, 9), (5, 2, 10)]:
        q = p ** d
        for _ in range(30):
            a = [rng.randrange(1, p) + p * rng.randrange(q // p)] + [rng.randrange(q) for _ in range(D - 1)]
            a = gl.trim(a)
            inv = inv_unit_ring(a, p, d, D)
            assert gl.mul(a, inv, q, D) == [1]
            counts['ring_unit_inv_checks'] += 1
    print('unit inversion checks PASS', file=sys.stderr, flush=True)

    # 2. Verify poly_length_v8 vs gl.poly_length AND exact dense image_len_mod on 150 random modules
    for p, a, D, m, l, num in [(2, 1, 5, 3, 4, 20), (2, 2, 5, 3, 4, 30), (2, 3, 7, 3, 4, 30),
                                (3, 2, 5, 3, 5, 30), (3, 3, 6, 2, 4, 20), (5, 2, 4, 4, 3, 20)]:
        q = p ** a
        for n in range(num):
            G = [[[rng.randrange(q) for _ in range(D)] for _ in range(l)] for _ in range(m)]
            if n % 4 == 0:
                G = [[gl.red([p * x for x in f], q, D) for f in row] for row in G]
            if n % 5 == 0:
                for row in G:
                    row[-1] = []
            if n % 7 == 0:
                G = [[[] for _ in range(l)] for _ in range(m)]
            z8 = poly_length_v8(G, p, a, D)
            z6 = gl.poly_length(G, p, a, D)
            actual = a * m * D - old.image_len_mod(gl.expand(G, D, q), p, a)
            assert z8 == z6 == actual, (p, a, D, m, l, z8, z6, actual)
            counts['generic_poly_length_checks'] += 1
    print('generic poly_length_v8 checks PASS', file=sys.stderr, flush=True)

    # 3. Verify profile_v8 vs g7.profile AND direct integer SNF on all 97 GLN.7 global cases
    cases = []
    for p, a, k, n in [(2, 1, 2, 12), (2, 2, 1, 12), (2, 2, 2, 12), (2, 3, 1, 12), (2, 3, 2, 12),
                        (2, 4, 1, 8), (2, 4, 2, 6), (3, 2, 1, 10), (3, 2, 2, 8), (5, 2, 1, 4)]:
        for j in range(n):
            cases.append((p, a, old.rand_F(p, a, k, rng, j % 8)))
    F = [S.zeros(2) for _ in range(8)]
    F[0] = S.Matrix([[1, 2], [0, 1]]) * 2**120
    F[1] = S.Matrix([[0, 1], [1, 0]]) * 2**120
    cases.append((2, 3, F))

    agg_stats = {}
    for idx, (p, a, F) in enumerate(cases):
        k = F[0].rows
        bs = []
        for i in range(a + 1):
            D = g7.DVR(p, i)
            c = gl.c(p, a, i)
            B, _ = g7.adaptive(D, F, c, certify=True)
            bs.append(B)
        H8, cache8 = profile_v8(p, a, bs, agg_stats)
        H7, cache7 = g7.profile(p, a, bs)
        H0 = old.snf(old.circ(F), p)
        assert H8 == H7 == H0, (p, a, k, H8, H7, H0)
        assert cache8 == cache7
        counts['global_snf_match'] += 1
        counts['global_defect_match'] += len(cache8)
    print('97/97 global SNF checks PASS', file=sys.stderr, flush=True)

    # 4. Large analytic families up to N = 256 (matching GLN.6)
    large_results = {}
    for p, a, s in [(2, 6, 2), (2, 7, 2), (3, 4, 2), (2, 8, 3)]:
        n = p ** a
        d = p ** s
        bs = []
        vals_list = [n - d] + [-d] * a
        for i, val in enumerate(vals_list):
            D = g7.DVR(p, i)
            c = gl.c(p, a, i)
            b = g7.vp_int(val, p) * D.e
            T = g7.need(b, D.e, c, 1, 1)
            B = g7.diagonal(D, [[D.integer(val, T)]], T, c)
            bs.append(B)
        st = {}
        t1 = time.perf_counter()
        H8, cache8 = profile_v8(p, a, bs, st)
        sec = time.perf_counter() - t1
        assert H8 == Counter({0: 1, s: n - 2, 2 * s: 1})
        for h, z in cache8.items():
            assert z == max(0, min(h, 2 * s - h))
        counts['large_analytic_families'] += 1
        large_results[f'large_{p}_{a}'] = {'p': p, 'a': a, 'N': n, 'seconds': round(sec, 4), 'stats': st}
        print(f'Large ({p},{a}) N={n}: {sec:.4f}s stats={st}', file=sys.stderr, flush=True)

    res = {
        'status': 'PASS',
        'counts': dict(counts),
        'agg_stats': agg_stats,
        'large_analytic': large_results,
        'seconds': round(time.perf_counter() - t0, 3),
    }
    print(json.dumps(res, indent=2))
    out_path = os.path.join(os.path.dirname(__file__), 'KFM_GLN_8_results.json')
    with open(out_path, 'w') as fp:
        json.dump(res, fp, indent=2)


if __name__ == '__main__':
    main()
