"""RTM compression of a layer applied to an MPS, in blocks of the U(1) charge.

This is the zip of ``asoc.compress`` on the blocks of ``u1.blocks``. ``compress(W, B, chi,
env)`` first runs through the chain once for the environments K_j of the guide, W and B.
The zip then runs back. At site j it forms M = B_j W_j C, one matrix M_l per charge l >= 0,
takes the row space of K_j M_l in every block, fills the free room with the leading right
singular directions of what is left of M, and passes C = M V^H on.

What makes it fast:

- the largest block of a bond-chi MPS is a small fraction of chi, and the blocks l < 0
  are never formed;
- the row space comes from two passes of CholeskyQR per block. The eigendecomposition of
  a Gram matrix is used only for the blocks in which a Cholesky factorization fails;
- the fill is a randomized SVD whose size per block is guessed from the MPS before it;
- norms and tests of all blocks are read from the GPU in one go.

A core C or environment K is a dict {l: (matrix, rows)}. The rows of block l are the pairs
(MPS bond state, MPO bond state) with charges lb + lw = l, listed as (lb, lw, offset, n_b,
n_w) in the order of ascending lb. For l = 0 only lb >= 0 is kept, since the rest are
conjugates.
"""
from __future__ import annotations

import math

import torch

from ..compress import _svd
from .blocks import SIZE, BlockMPS

__all__ = ["compress", "sdc_compress", "canonical_for"]

SQRT2 = math.sqrt(2.0)
LIVE = 1e-7             # relative singular values of K M below this are rounding
FILL = 1e-7             # directions of the fill below this times |M| are dropped
CHOLESKY = 1e-6         # smallest diag(L) / max(diag L) for which CholeskyQR is trusted
ON_HOST = 128           # eigh of matrices up to this size is faster on the CPU


# ------------------------------------------------------- the matrix M = B_j W_j C

def _rows(l, nb, wl):
    """Return the rows of charge l, [(lb, lw, offset, n_b, n_w)], and their number."""
    out, o = [], 0
    for lw in sorted(wl, reverse=True):
        lb = l - lw
        if abs(lb) < len(nb) and nb[abs(lb)] and not (l == 0 and lb < 0):
            out.append((lb, lw, o, nb[abs(lb)], wl[lw]))
            o += nb[abs(lb)] * wl[lw]
    return out, o


def _columns(l, nc, s):
    """Return the columns of charge l, {group g: (offset, size of g, n_c)}, and their number.

    For l = 0 the order is d = 0, then right charge +1, then -1."""
    out, o = {}, 0
    for g in ((0, 1, 2) if l else (1, 1 + s, 1 - s)):
        r = abs(l + s * (g - 1))
        if r < len(nc) and nc[r]:
            out[g] = (o, SIZE[g], nc[r])
            o += SIZE[g] * nc[r]
    return out, o


def _core_block(core, ly, lw):
    """Return the core at bond charges (ly, lw) as an n_y x (n_w n_c) matrix, or None."""
    l = ly + lw
    conj = l < 0 or (l == 0 and ly < 0)
    if conj:
        ly, lw, l = -ly, -lw, -l
    if l in core:
        m, rows = core[l]
        for lb, q, o, nb, nw in rows:
            if (lb, q) == (ly, lw):
                x = m[o:o + nb * nw].reshape(nb, nw * m.shape[1])
                return x.conj() if conj else x
    return None


def site_matrix(site, W, core, nb, nc, s):
    """Return (M, rows, columns), dicts over the charge l >= 0, for M = site . W . core.

    ``nb`` and ``nc`` are the dims of the bond on the left and of the core's new bond."""
    c128, wr = torch.complex128, W.right
    M, rows, cols = {}, {}, {}
    for l in range(len(nb) + 2):
        rl, nr = _rows(l, nb, W.left)
        cl, ncol = _columns(l, nc, s)
        if nr and ncol:
            M[l] = torch.zeros((nr, ncol), dtype=c128, device=W.device)
            rows[l], cols[l] = {(lb, lw): (o, a, b) for lb, lw, o, a, b in rl}, cl

    joined = {}

    def right_of(ly):
        """Return all core blocks at bond charge ly, side by side, and {lw: (offset, n_w, n_c)}."""
        if ly not in joined:
            parts, where, o = [], {}, 0
            for lw in sorted(wr):
                p = _core_block(core, ly, lw)
                if p is not None:
                    parts.append(p)
                    where[lw] = (o, wr[lw], nc[abs(ly + lw)])
                    o += p.shape[1]
            if len(parts) > 1:
                parts = [torch.cat(parts, dim=1)]
            joined[ly] = parts[0].resolve_conj() if parts else None, where
        return joined[ly]

    for lb in range(-W.lmax, len(nb)):
        low = 0 if lb >= 0 else 1                   # the smallest charge of the rows needed
        if abs(lb) >= len(nb) or not nb[abs(lb)] or lb + W.lmax < low:
            continue
        n_b, X = nb[abs(lb)], {}
        for g in (0, 1, 2):                         # X[g] = site block . core
            ly = lb + s * (g - 1)
            conj = lb < 0 or ly < 0
            a = site.get((-lb, 2 - g) if conj else (lb, g))
            if a is None:
                continue
            r, where = right_of(ly)
            need = [lw for lw in where if W.reaches(lb, g, lw, low, s)]
            if not need:
                continue
            a = (a.conj() if conj else a).reshape(-1, a.shape[2]).to(c128)
            start, (o, nw, n_c) = where[need[0]][0], where[need[-1]]
            X[g] = a @ r[:, start:o + nw * n_c], where, start, set(need)
        if W.passes:                                # the layer does nothing here: reorder only
            for g, (x, where, start, need) in X.items():
                for lw in need:
                    l = lb + lw
                    if l in M and (lb, lw) in rows[l] and g in cols[l]:
                        (o, nw, n_c), (co, d, _), ro = where[lw], cols[l][g], rows[l][lb, lw][0]
                        y = x[:, o - start:o - start + nw * n_c].view(n_b, d, nw, n_c)
                        M[l][ro:ro + n_b * nw, co:co + d * n_c].view(n_b, nw, d, n_c).copy_(
                            y.permute(0, 2, 1, 3))
            continue
        for mu, (w, w_rows, w_cols, ncol) in W.mu.items():
            if abs(lb + mu) >= len(nc) or not nc[abs(lb + mu)]:
                continue
            n_c = nc[abs(lb + mu)]
            to = [r for r in w_rows if lb + r[0] >= low and lb + r[0] in M]
            src = [c for c in w_cols if c[0] in X and c[1] in X[c[0]][3]]
            if not to or not src:
                continue

            def take(g, lw, nw):
                x, where, start, _ = X[g]
                o = where[lw][0] - start
                return x[:, o:o + nw * n_c]

            if len(src) == 1 and src[0][3] == 1 and ncol == src[0][4]:
                g, lw, _, _, nw = src[0]
                T = take(g, lw, nw).view(n_b, nw, n_c)
            else:
                T = torch.zeros((n_b, ncol, n_c), dtype=c128, device=W.device)
                for g, lw, o, d, nw in src:
                    T[:, o:o + d * nw].view(n_b, d, nw, n_c).copy_(
                        take(g, lw, nw).view(n_b, d, nw, n_c))
            Y = torch.matmul(w, T)
            for lw, g, o, nw, d in to:
                l = lb + lw
                if (lb, lw) in rows[l] and g in cols[l]:
                    ro, co = rows[l][lb, lw][0], cols[l][g][0]
                    M[l][ro:ro + n_b * nw, co:co + d * n_c].view(n_b, nw, d, n_c).copy_(
                        Y[:, o:o + nw * d].view(n_b, nw, d, n_c))
    return M, rows, cols


# ------------------------------------------------------ charge 0 in real arithmetic
#
# The rows of M_0 with lb = 0 are their own conjugates, and each row with lb > 0 stands for
# itself and its conjugate at -lb. The columns are d = 0, then the pair of right charge +1
# and -1, which are conjugates too. In the columns [d = 0, sqrt2 Re, sqrt2 Im] the block is real.

def _own(rows):
    """Return the number of rows of charge 0 that are their own conjugates (they come first)."""
    return rows[0, 0][1] * rows[0, 0][2] if (0, 0) in rows else 0


def _pair_columns(cols, s):
    """Return the number of d = 0 columns and the slices of right charge +1 and -1."""
    n = cols[1][1] * cols[1][2] if 1 in cols else 0
    if 1 + s not in cols:
        return n, None, None
    (p, _, m), (q, _, _) = cols[1 + s], cols[1 - s]
    return n, slice(p, p + m), slice(q, q + m)


def _real_block(M, rows, cols, s):
    """Return M_0 as a real matrix with the same Gram matrix as the block with all its rows."""
    k = _own(rows)
    n, plus, minus = _pair_columns(cols, s)
    Y = M[:, :n]
    if plus is not None:
        p, q = M[:, plus], M[:, minus]
        Y = torch.cat([Y, (p + q) / SQRT2, (p - q) / (1j * SQRT2)], dim=1)
    return torch.cat([Y[:k].real, SQRT2 * Y[k:].real, SQRT2 * Y[k:].imag], dim=0)


def _real_KM(K, M, rows, cols, s):
    """Return K_0 M_0 in the real columns."""
    k = _own(rows)
    n, plus, minus = _pair_columns(cols, s)
    X, Z = K[k:].mT @ M[k:], K[:k].mT @ M[:k]
    a = 2 * X[:, :n].real + Z[:, :n].real
    if plus is None:
        return a
    b = X[:, plus] + X[:, minus].conj() + Z[:, plus]
    return torch.cat([a, SQRT2 * b.real, SQRT2 * b.imag], dim=1)


def _split_real(V, cols, s):
    """Return the real rows V as the blocks of d = 0 and of right charge +1 (None if absent)."""
    n, plus, _ = _pair_columns(cols, s)
    if plus is None:
        return V[:, :n], None
    m = plus.stop - plus.start
    return V[:, :n], torch.complex(V[:, n:n + m], V[:, n + m:]) / SQRT2


def _real_MV(M, v, vp, cols, s):
    """Return M_0 V_0^H for the blocks of ``_split_real``."""
    n, plus, minus = _pair_columns(cols, s)
    out = M[:, :n] @ v.mT.to(M.dtype) if n else 0
    return out if vp is None else out + M[:, plus] @ vp.mH + M[:, minus] @ vp.mT


# ---------------------------------------------------------------------- row spaces

def _eigh(G):
    """Return ``torch.linalg.eigh(G)``, small matrices on the CPU.

    If it fails, it is repeated on the other device with G scaled to 1."""
    cpu = G.device.type == "cpu" or G.shape[0] <= ON_HOST
    try:
        w, U = torch.linalg.eigh(G.cpu() if cpu else G)
    except torch.linalg.LinAlgError as err:
        top = float(G.abs().max())
        if not math.isfinite(top):
            raise FloatingPointError("non-finite Gram matrix") from err
        H = 0.5 * (G + G.mH) / top
        w, U = torch.linalg.eigh(H if cpu else H.cpu())
        w = w * top
    return w.to(G.device), U.to(G.device)


def _cholqr(A):
    """Return (Q, info, diag L) with A A^H = L L^H and Q = L^{-1} A, one pass of CholeskyQR."""
    L, info = torch.linalg.cholesky_ex(A @ A.mH)
    return torch.linalg.solve_triangular(L, A, upper=False), info, torch.diagonal(L).real


def _orthonormal(A):
    """Return orthonormal rows with the span of A, by CholeskyQR2, or Householder QR if it fails."""
    Q = A
    for least in (1e-7, 0.3):               # after the first pass the rows are nearly orthonormal
        Q, info, d = _cholqr(Q)
        if int(info) or not float(d.min()) > least * float(d.max()):
            return torch.linalg.qr(A.mH)[0].mH
    return Q


def _right(A, exact):
    """Return (S, Vh) of A, descending, from the smaller Gram matrix or, with ``exact``, by SVD."""
    if exact:
        return _svd(A)[1:]
    wide = A.shape[0] < A.shape[1]
    w, U = _eigh(A @ A.mH if wide else A.mH @ A)
    S, Vh = torch.sqrt(torch.clamp(w.flip(0), min=0.0)), U.flip(1).mH
    return S, (Vh @ A) / torch.clamp(S, min=1e-300)[:, None] if wide else Vh


def _weight(l):
    """Return the number of states that one direction of charge l stands for."""
    return 2 if l else 1


def _choose(S, floor, room):
    """Return {l: number kept} and their total: the largest values of all blocks above ``floor``."""
    flat, cand, i = torch.cat(list(S.values())).cpu().tolist(), [], 0
    for l, v in S.items():
        cand += [(x, l) for x in flat[i:i + len(v)] if x > floor]
        i += len(v)
    kept, used = {}, 0
    for _, l in sorted(cand, reverse=True):
        if used + _weight(l) > room:
            break
        kept[l], used = kept.get(l, 0) + 1, used + _weight(l)
    return kept, used


def _fill(P, room, floor, guess, rng, exact):
    """Return {l: rows}, the leading right singular directions of the blocks P_l.

    All blocks compete for ``room`` states. A large block is treated by subspace iteration
    (two steps) on a random start of ``guess[l]`` columns or so, repeated with twice as many
    where the choice comes close to that number."""
    S, V, size, todo = {}, {}, {}, list(P)
    total = sum(_weight(l) * n for l, n in guess.items()) or 1
    while todo:
        for l in todo:
            A, n = P[l], min(P[l].shape)
            k = size.setdefault(l, int(1.25 * room * guess.get(l, 0) / total) + 16)
            if exact or n <= 96 or k > 0.6 * n:
                S[l], V[l] = _right(A, exact)
                size[l] = n
                continue
            X = torch.randn((A.shape[1], k), dtype=A.dtype, device=A.device, generator=rng)
            for _ in range(2):
                X = _orthonormal((A.mH @ (A @ X)).mH).mH
            Y = A @ X
            w, U = _eigh(Y.mH @ Y)
            S[l], V[l] = torch.sqrt(torch.clamp(w.flip(0), min=0.0)), (X @ U.flip(1)).mH
        kept, _ = _choose(S, floor, room)
        todo = [l for l, r in kept.items() if r > 0.9 * size[l] and size[l] < min(P[l].shape)]
        for l in todo:
            size[l] = min(2 * size[l], min(P[l].shape))
    return {l: V[l][:r] for l, r in kept.items()}


def _tests(q, more=None):
    """Return {l: [min and max of diag L, info, more[l]]} of the passes q = {l: _cholqr(...)}.

    A block without a pass (None) counts as failed. Everything is read from the GPU at once."""
    out = []
    for l, x in q.items():
        d, info = (x[2], x[1]) if x else (more[l].new_zeros(1), more[l].new_ones(()))
        out.append(torch.stack([d.min(), d.max(), info.to(torch.float64), more[l] if more else d[0]]))
    return dict(zip(q, torch.stack(out).cpu().tolist()))


def _row_space(KM, chi, exact):
    """Return {l: orthonormal rows} spanning the rows of K M, at most ``chi`` states."""
    floor = 1e-13 if exact else LIVE
    if sum(_weight(l) * k.shape[0] for l, k in KM.items()) > chi:
        sv = {l: _right(k, exact) for l, k in KM.items()}               # rank all blocks together
        top = max(float(S[0]) for S, _ in sv.values())
        if not (top > 0 and math.isfinite(top)):
            raise FloatingPointError("the environment vanishes or is not finite")
        kept, _ = _choose({l: S for l, (S, _) in sv.items()}, floor * top, chi)
        return {l: _orthonormal(sv[l][1][:n]) for l, n in kept.items()}

    # Everything fits: the whole row space, block by block, by CholeskyQR2 where it is safe.
    q = {l: _cholqr(k) if k.shape[0] <= k.shape[1] else None for l, k in KM.items()}
    test = _tests(q, {l: torch.linalg.matrix_norm(k) for l, k in KM.items()})
    norm = {l: t[3] for l, t in test.items()}
    if not all(math.isfinite(x) for x in norm.values()):
        raise FloatingPointError("the environment is not finite")
    done = {l: t[:2] for l, t in test.items() if t[2] == 0 and math.isfinite(t[0] + t[1])}
    # a lower bound of the largest singular value of K M
    top = max([x / math.sqrt(min(KM[l].shape)) for l, x in norm.items()] + [t[1] for t in done.values()])
    if not top > 0:
        raise FloatingPointError("the environment vanishes")
    good = [l for l, t in done.items() if t[0] > CHOLESKY * top]
    empty = [l for l, x in norm.items() if x <= floor * top]
    V = {}
    if good:
        # diag(L) does not reveal the rank, so the second pass is tested as well
        q2 = {l: _cholqr(q[l][0]) for l in good}
        V = {l: q2[l][0] for l, t in _tests(q2).items() if t[2] == 0 and 0.9 < t[0] and t[1] < 1.1}
    sv = {l: _right(KM[l], exact) for l in KM if l not in V and l not in empty}
    top = max([top] + [float(S[0]) for S, _ in sv.values()])
    for l, (S, Vh) in sv.items():
        n = int((S > floor * top).sum())
        if n:
            V[l] = _orthonormal(Vh[:n])
    return V


def _select(M, rows, cols, KM, chi, fill, s, guess, rng, exact):
    """Return the new site as orthonormal rows {l: V_l}, at most ``chi`` states.

    First the row space of K M, then the fill. V_0 is in the real columns."""
    width = {l: m.shape[1] for l, m in M.items()}
    room = min(chi, sum(_weight(l) * n for l, n in width.items()))
    V = {} if KM is None else _row_space(KM, chi, exact)
    used = sum(_weight(l) * v.shape[0] for l, v in V.items())
    # with a full bond, a fill of less than about 1 % of it is not worth its time
    slack = chi // 100 + 1 if room == chi and KM is not None and not exact else 0
    if (fill or KM is None) and used < room - slack:
        P, n2 = {}, 0.0
        for l, m in M.items():
            a = m if l else _real_block(m, rows[0], cols[0], s)
            n2 = n2 + _weight(l) * torch.sum(a.abs() ** 2)
            P[l] = a - (a @ V[l].mH) @ V[l] if l in V else a
        left = {l: max(n - (V[l].shape[0] if l in V else 0), 0) for l, n in guess.items()}
        if not any(left.values()):
            left = guess
        new = _fill(P, room - used, (1e-14 if exact else FILL) * math.sqrt(float(n2)),
                    {l: left.get(l, 0) for l in P}, rng, exact)
        for l, v in new.items():
            V[l] = _orthonormal(torch.cat([V[l], v]) if l in V else v)
    return V


# -------------------------------------------------------------------------- passes

def _start(device):
    return {0: (torch.ones((1, 1), dtype=torch.complex128, device=device), [(0, 0, 0, 1, 1)])}


def _normalized(C, rows, pend):
    """Return the core with norm 1. The norm goes to ``pend``."""
    n2 = 0.0
    for l, m in C.items():
        k = 0 if l else _own(rows[0])               # rows that stand for themselves only
        n2 = n2 + 2 * torch.sum(m.abs() ** 2)
        if k:
            n2 = n2 - torch.sum(m[:k].abs() ** 2)
    n = torch.sqrt(n2)
    pend.append(n)
    return {l: (m / n, [(lb, lw, *r) for (lb, lw), r in rows[l].items()]) for l, m in C.items()}


def _site_norm(site):
    n2 = [(1 if k == (0, 1) else 2) * torch.sum(x.abs() ** 2) for k, x in site.items()]
    return torch.sqrt(sum(n2))


def _environments(B, W, env, reverse, transpose):
    """Return the environments K_j on the left of every site, for a zip in direction ``reverse``."""
    a, nb, s = B.view(not reverse)
    e, ne, _ = env.view(not reverse)
    Ws = W.sites(not reverse, transpose)
    core, pend = _start(W.device), []
    out = [core]
    for j in range(len(a) - 1, 0, -1):
        M, rows, cols = site_matrix(a[j], Ws[j], core, nb[j], ne[j + 1], s)
        C = {}
        for l, m in M.items():
            if l < len(ne[j]) and ne[j][l]:
                v = []
                for g in cols[l]:
                    x = e[j][0, 1 + s].conj() if l == 0 and g == 1 - s else e[j][l, g]
                    v.append(x.reshape(ne[j][l], -1).to(m.dtype))
                C[l] = m @ torch.cat(v, dim=1).mT
        core = _normalized(C, rows, pend)
        out.append(core)
    return out


def _zip(B, W, chi, rng, K=None, fill=True, reverse=False, transpose=False, exact=False):
    """Return (W B at bond <= chi, log of its norm, cores), zipped from the right or, with
    ``reverse``, from the left. ``K``: the environments, None to keep the largest singular
    values of M itself. B must be canonical for this direction."""
    a, nb, s = B.view(reverse)
    Ws = W.sites(reverse, transpose)
    N = len(a)
    core, pend, out, cores, dims = _start(W.device), [], [None] * N, [None] * N, [None] * N + [(1,)]
    for j in range(N - 1, -1, -1):
        M, rows, cols = site_matrix(a[j], Ws[j], core, nb[j], dims[j + 1], s)
        KM = None
        if K is not None:
            KM = {l: K[j][l][0].mT @ m if l else _real_KM(K[j][0][0], m, rows[0], cols[0], s)
                  for l, m in M.items() if l in K[j]}
        V = _select(M, rows, cols, KM, chi, fill, s, dict(enumerate(nb[j])), rng, exact)
        dims[j] = tuple(V[l].shape[0] if l in V else 0 for l in range(max(V) + 1))
        site, C = {}, {}
        for l, v in V.items():
            if l:
                C[l] = M[l] @ v.mH
                for g, (o, d, n) in cols[l].items():
                    site[l, g] = v[:, o:o + d * n].reshape(-1, d, n)
            else:
                v0, vp = _split_real(v, cols[0], s)
                C[0] = _real_MV(M[0], v0, vp, cols[0], s)
                if v0.shape[1]:
                    site[0, 1] = v0.reshape(v.shape[0], 2, -1)
                if vp is not None:
                    site[0, 1 + s] = vp.reshape(v.shape[0], 1, -1)
        core = _normalized(C, rows, pend)
        out[j], cores[j] = site, core
    c = core[0][0].reshape(1, -1).real              # the last core, 1 x r, goes into the first site
    first = {k: (c.to(x.dtype) @ x.reshape(x.shape[0], -1)).reshape(1, *x.shape[1:])
             for k, x in out[0].items()}
    n = _site_norm(first)
    out[0], dims[0] = {k: x / n for k, x in first.items()}, (1,)
    lg = float(torch.log(torch.stack(pend + [n])).sum())
    if not math.isfinite(lg):
        raise FloatingPointError("non-finite norm in the zip")
    return BlockMPS.from_view(out, dims, reverse), lg, cores


def compress(W, B, chi, env, rng, *, reverse=False, transpose=False, exact=False):
    """Return the message W B (``transpose``: W^T B) at bond ``chi``, by RTM against ``env``.

    Messages are pairs (BlockMPS, log). ``reverse`` zips from the left. B must be in the
    form of ``canonical_for(B, reverse)``, and the result is in the form for the other
    direction. ``rng`` is the torch.Generator of the randomized fill. ``exact`` replaces
    the Gram matrices and the randomized SVD by full SVDs, for checks to rounding."""
    K = _environments(B[0], W, env[0], reverse, transpose)
    out, lg, _ = _zip(B[0], W, chi, rng, K, reverse=reverse, transpose=transpose, exact=exact)
    return out, B[1] + lg


def sdc_compress(W, B, chi, rng, *, exact=False):
    """Return W B at bond ``chi`` without a guide, by successive deterministic compression.

    The zip from the right gives a compressed form of everything right of each bond, and the
    zip from the left keeps the row space seen by it. Left-canonical in and out."""
    _, _, cores = _zip(B[0], W, chi, rng, exact=exact)
    K = [_start(W.device)] + cores[:0:-1]
    out, lg, _ = _zip(B[0], W, chi, rng, K, fill=False, reverse=True, exact=exact)
    return out, B[1] + lg


def canonical_for(B, reverse):
    """Return the message in left-canonical form, or right-canonical with ``reverse``."""
    a, dims, s = B[0].view(reverse)
    R, out, new, pend = None, [], [(1,)], []
    for j, site in enumerate(a):
        if R is not None:
            site = {(l, g): (R[l].to(x.dtype) @ x.reshape(x.shape[0], -1)).reshape(-1, *x.shape[1:])
                    for (l, g), x in site.items() if l in R}
        if j == len(a) - 1:
            pend.append(_site_norm(site))
            out.append({k: x / pend[-1] for k, x in site.items()})
            new.append((1,))
            break
        q_site, R, n2, d = {}, {}, 0.0, []
        for r in range(len(dims[j + 1])):
            keys = [(r - s * (g - 1), g) for g in (0, 1, 2) if (r - s * (g - 1), g) in site]
            if not dims[j + 1][r] or not keys:
                d.append(0)
                continue
            # at charge 0 a complex block stands for itself and its conjugate: stack Re and Im
            split = [r == 0 and k != (0, 1) for k in keys]
            parts = []
            for k, two in zip(keys, split):
                x = site[k].reshape(-1, site[k].shape[2])
                parts += [SQRT2 * x.real, SQRT2 * x.imag] if two else [x]
            q, R[r] = torch.linalg.qr(torch.cat(parts))
            o = 0
            for k, two in zip(keys, split):
                shape = site[k].shape[:2]
                m = shape[0] * shape[1]
                x = torch.complex(q[o:o + m], q[o + m:o + 2 * m]) / SQRT2 if two else q[o:o + m]
                q_site[k] = x.reshape(*shape, -1)
                o += 2 * m if two else m
            n2 = n2 + _weight(r) * torch.sum(R[r].abs() ** 2)
            d.append(R[r].shape[0])
        pend.append(torch.sqrt(n2))
        R = {r: x / pend[-1] for r, x in R.items()}
        out.append(q_site)
        new.append(tuple(d))
    return BlockMPS.from_view(out, new, reverse), B[1] + float(torch.log(torch.stack(pend)).sum())
