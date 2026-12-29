"""Compression of an MPO layer applied to a snake MPS.

``apply_compress(W, B, chi, env)`` compresses the product W B to bond dimension ``chi``
in one zip from the right, or from the left with ``reverse``. At site j the local
tensor is M = B_j W_j C, where C is the core carried in from the right. M is treated
as a matrix with the left bonds as rows and (physical, new right bond) as columns.

There are two modes.

* RTM compression, with a guide ``env``. A left-to-right pass stores the left
  environments E of the guide, W and B (called ``K`` in the code). On the return
  pass, E M is the reduced transition matrix (RTM). It has at most chi rows, so a QR
  of (E M)^H gives an orthonormal basis V_g of its whole row space. The QR is
  CholeskyQR2 by default, and Householder QR when CholeskyQR2 fails or when
  ``cholqr=False``. If E M is rank-deficient, its resolved singular directions are
  kept instead.
  If room remains, V_g is supplemented by the fill: the leading right singular
  vectors V_f of M (I - V_g^H V_g), found by randomized SVD when ``rfill`` is set.
  The combined basis is then reorthogonalized. V becomes the new site and M V^H is
  passed to the left. Since E M V^H V = E M, the overlap with the guide is preserved,
  and V V^H = I keeps the growing right block right-canonical.
* Without a guide: the SVD of M, keeping the chi largest singular values (zip-up).
  This is also the fallback when an RTM environment vanishes.

``sdc_compress`` is successive deterministic compression, used for the first pass.
"""
from __future__ import annotations

import math

import torch

__all__ = ["apply_compress", "sdc_compress"]


def _norm(x):
    return float(torch.linalg.norm(x))


def _svd(M):
    """Return (U, S, Vh), the thin SVD of M, computed robustly.

    M is scaled to unit norm first and S is scaled back. When torch's gesdd fails to
    converge, LAPACK gesvd is used through scipy."""
    nm = _norm(M)
    if not math.isfinite(nm):
        # torch's CUDA SVD does not raise on a non-finite input, so stop here.
        raise FloatingPointError(f"non-finite matrix {tuple(M.shape)} handed to the SVD")
    if nm == 0.0:
        # An exactly zero block. Some LAPACK builds (OpenBLAS on aarch64) abort in
        # DLASCL on it.
        m, n = M.shape
        k = min(m, n)
        eye = lambda a, b: torch.eye(a, b, dtype=M.dtype, device=M.device)  # noqa: E731
        return eye(m, k), torch.zeros(k, dtype=M.real.dtype, device=M.device), eye(k, n)
    A = M / nm
    try:
        U, S, Vh = torch.linalg.svd(A, full_matrices=False)
    except torch.linalg.LinAlgError:
        import scipy.linalg as sla
        u, sv, vh = sla.svd(A.detach().cpu().numpy(), full_matrices=False, lapack_driver="gesvd")
        U, S, Vh = (torch.as_tensor(x, device=M.device) for x in (u, sv, vh))
    return U, S * nm, Vh


def _left_canonical(mps):
    """Return the MPS in left-canonical form, with its scale moved into the log."""
    sites, lg = mps
    out, R = [], None
    for A in sites:
        if R is not None:
            A = torch.tensordot(R, A, dims=([1], [0]))
        left, d, right = A.shape
        Q, R = torch.linalg.qr(A.reshape(left * d, right))
        out.append(Q.reshape(left, d, Q.shape[1]))
    last = torch.tensordot(out[-1], R, dims=([2], [0]))
    nv = _norm(last)
    out[-1] = last / nv
    return out, lg + math.log(nv)


def _floors(dtype, gram):
    """Return (gram_floor, live), two relative thresholds on singular values.

    gram_floor is the smallest relative singular value that a Gram-based decomposition
    still resolves. live is the ratio used by the rank test of QR or SVD without a Gram
    matrix. In double precision they are 1e-7 and 1e-10 (1e-7 with gram).

    Single precision (float32 or complex64 compute) resolves about sqrt(eps) ~ 3e-4
    through a Gram matrix and about 1e-6 directly, so its floors are 1e-3 and 1e-5."""
    if dtype in (torch.float32, torch.complex64):
        return 1e-3, (1e-3 if gram else 1e-5)
    return 1e-7, (1e-7 if gram else 1e-10)


def _right(M, gram):
    """Return (S, Vh), the singular values and right singular vectors of M, descending.

    U is never needed, since the core is M V^H. With ``gram``, both come from the eigh
    of the n x n Gram matrix M^H M."""
    if not gram:
        _, S, Vh = _svd(M)
        return S, Vh
    G = M.conj().T @ M
    G = 0.5 * (G + G.conj().T)
    try:
        w, Vc = torch.linalg.eigh(G)
    except torch.linalg.LinAlgError:
        # cuSOLVER's eigh can fail on a rank-deficient Gram matrix (many equal zero
        # eigenvalues). Retry from the other triangle, then fall back to the SVD.
        try:
            w, Vc = torch.linalg.eigh(G, UPLO="U")
        except torch.linalg.LinAlgError:
            _, S, Vh = _svd(M)
            return S, Vh
    w, Vc = w.flip(0), Vc.flip(1)
    return torch.sqrt(torch.clamp(w, min=0.0)), Vc.conj().T


def _cholqr_rows(A, live=0.0):
    """Return V with orthonormal rows spanning the row space of A, by CholeskyQR2.

    A and V are r x n with r <= n. Each of the two passes factors G = A A^H = L L^H
    and sets A <- L^{-1} A. A pass costs GEMMs, one r x r Cholesky and a triangular
    solve, in place of a Householder QR of A^H. dR = diag(L) of the first pass is the
    |diag(R)| that a QR of A^H gives.

    Return None when a Cholesky fails, when dR.min() <= live * dR.max(), or when the
    first pass leaves Q Q^H further than 0.1 from the identity, which is more than the
    second pass repairs. The caller then uses Householder QR. The ratio test uses
    max(live, 1e-6) in double precision and max(live, 1e-2) in single precision. Below
    that, diag(L) of A A^H no longer resolves |diag R|."""
    G = A @ A.conj().T
    L, info = torch.linalg.cholesky_ex(0.5 * (G + G.conj().T))
    dR = torch.diagonal(L).real.detach().cpu().numpy() if int(info) == 0 else None
    # diag(L) estimates |diag R| reliably only while the condition number of G (that
    # of A, squared) stays well inside double precision. Above 1e6 in A, leave the call
    # and the rank decision to Householder QR.
    floor = 1e-6 if A.dtype not in (torch.float32, torch.complex64) else 1e-2
    if dR is None or not (dR.size and dR.max() > 0 and dR.min() > max(live, floor) * dR.max()):
        return None
    Q = torch.linalg.solve_triangular(L, A, upper=False)
    G2 = Q @ Q.conj().T
    eye = torch.eye(G2.shape[0], dtype=G2.dtype, device=G2.device)
    if float(torch.abs(G2 - eye).max()) > 0.1:
        return None
    L2, info = torch.linalg.cholesky_ex(0.5 * (G2 + G2.conj().T))
    if int(info) != 0:
        return None
    return torch.linalg.solve_triangular(L2, Q, upper=False)


def _top_right(P, k, q, gram):
    """Return (S, Vh) for the k largest singular values of P, by a randomized method.

    The range finder works on the Gram matrix G = P^H P. It starts from a fixed-seed
    Gaussian block of k + p columns, with oversampling p = max(16, k // 8), and runs q
    power iterations, each followed by a QR. The eigh of G projected on that subspace
    gives the result. When k + p reaches the column count of P, the function falls back
    to ``_right``, which returns every singular value."""
    n = P.shape[1]
    m = k + max(16, k // 8)
    if m >= n:
        return _right(P, gram)
    G = P.conj().T @ P
    G = 0.5 * (G + G.conj().T)
    gen = torch.Generator(device=P.device).manual_seed(0)
    Y = torch.randn(n, m, generator=gen, device=P.device, dtype=P.real.dtype).to(P.dtype)
    Y = G @ Y
    try:
        # Householder here even with cholqr. Y = G Q inherits the spread of G (squared
        # singular values), and the small directions of its span are set by rounding,
        # which CholeskyQR would resolve differently.
        for _ in range(q):
            Y, _ = torch.linalg.qr(Y)
            Y = G @ Y
        Q, _ = torch.linalg.qr(Y)
        H = Q.conj().T @ G @ Q
        w, U = torch.linalg.eigh(0.5 * (H + H.conj().T))
    except torch.linalg.LinAlgError:
        return _right(P, gram)                 # e.g. a rank-deficient remainder
    if not bool(torch.isfinite(w).all()):
        return _right(P, gram)
    w, U = w.flip(0)[:k], U.flip(1)[:, :k]
    return torch.sqrt(torch.clamp(w, min=0.0)), (Q @ U).conj().T


def _rank(S, chi, rel):
    """Return the number of singular values above rel * S[0], at least 1 and at most chi.

    It costs one device-to-host read."""
    S_h = S.detach().cpu().numpy()
    if not (S_h.size and S_h[0] > 0):
        return 1
    return max(1, min(chi, int((S_h > rel * S_h[0]).sum())))


def sdc_compress(W, B, chi, cutoff=1e-13, gram=False, thin=False):
    """Return W B truncated to bond ``chi`` by successive deterministic compression.

    The method follows quimb's SDC (arXiv 2601.19650). A right-to-left pass replaces
    the part of the untruncated product to the right of every bond by its U S factor,
    with at most chi columns. A left-to-right pass then picks each new site from the
    leading left singular vectors of (new left part) x W B x (right factor). Each bond
    is thus truncated with the exact Gram matrix of both sides, unlike zip-up, which
    sees only the left side.

    The right pass reads true weights only if B is left-canonical, that is, if the part
    left of every bond is an isometry. Otherwise its spectra are flat and its cuts are
    arbitrary. The result is left-canonical too.

    ``thin`` (with ``gram``) gives the same truncation at a lower cost. The
    right pass's block G is (chi D) x (d k). Its U S is computed as G V^H, with V from
    the eigh of the Gram matrix G^H G of the d k side instead of G G^H of the chi D
    side. The left pass's block has at most
    chi columns (k <= chi), so nothing is truncated there. A Householder QR gives its
    column space, and the SVD is used when the QR finds it rank-deficient."""
    sites, lg = B
    N = len(sites)
    dev, dt = sites[0].device, sites[0].dtype
    # The untruncated product site T_j = sites[j] W[j], with indices (b, w, o, b', w'),
    # is never stored: at bond 256 on 11x11, the N of them take 121 GiB.
    F = [None] * (N + 1)
    F[N] = torch.ones((1, 1, 1), dtype=dt, device=dev)                       # (b', w', k)
    for j in range(N - 1, 0, -1):
        G = torch.einsum("woix,bixk->bwok", W[j], torch.einsum("biy,yxk->bixk", sites[j], F[j + 1]))
        b, w, o, k = G.shape
        Gm = G.reshape(b * w, o * k)
        if thin and gram and Gm.shape[0] > Gm.shape[1]:
            S, Vh = _right(Gm, True)                     # Gram on the o k side
            r = _rank(S, chi, max(cutoff, _floors(dt, True)[0]))
            Fj = Gm @ Vh[:r].conj().T                    # = U S
        else:
            S, Vh = _right(Gm.conj().T, gram)            # left singular vectors of Gm are Vh^H
            r = _rank(S, chi, max(cutoff, _floors(dt, True)[0]) if gram else cutoff)
            U = Vh[:r].conj().T
            Fj = U * S[:r].to(dt)
        F[j] = (Fj / torch.linalg.norm(Fj)).reshape(b, w, r)
    L = torch.ones((1, 1, 1), dtype=dt, device=dev)                           # (r, b, w)
    out = []
    lg_t = torch.zeros((), dtype=torch.float64, device=dev)
    for j in range(N):
        Tj = torch.einsum("rwiy,woix->royx", torch.einsum("rbw,biy->rwiy", L, sites[j]), W[j])
        r0, o, y, x = Tj.shape
        if j == N - 1:
            A = Tj.reshape(r0, o, 1)
            nA = torch.linalg.norm(A)
            out.append(A / nA)
            lg_t = lg_t + torch.log(nA)
            break
        Mj = torch.einsum("royx,yxk->rok", Tj, F[j + 1]).reshape(r0 * o, -1)
        U = None
        if thin and Mj.shape[1] <= min(chi, Mj.shape[0]):
            Q, R = torch.linalg.qr(Mj)
            dR = torch.abs(torch.diagonal(R)).detach().cpu().numpy()
            if dR.size and dR.max() > 0 and dR.min() > _floors(dt, gram)[1] * dR.max():
                U, r = Q, Q.shape[1]
        if U is None:
            S, Vh = _right(Mj.conj().T, gram)
            r = _rank(S, chi, max(cutoff, _floors(dt, True)[0]) if gram else cutoff)
            U = Vh[:r].conj().T                                              # (r0 o, r)
        A = U.reshape(r0, o, r)
        out.append(A)
        L = torch.einsum("roR,royx->Ryx", A.conj(), Tj)
        nL = torch.linalg.norm(L)
        L = L / nL
        lg_t = lg_t + torch.log(nL)
    return out, lg + float(lg_t)


class _DegenerateError(Exception):
    """The environment of an RTM zip vanished or overflowed at some cut."""


def _reverse(mps):
    """Return the MPS with its sites in reverse order and each site's bonds swapped."""
    return [a.permute(2, 1, 0) for a in mps[0][::-1]], mps[1]


def _canonical_for(mps, reverse):
    """Return ``mps`` in the canonical form that a zip in direction ``reverse`` reads.

    This is left-canonical for a zip from the right (``reverse`` False) and
    right-canonical for a zip from the left."""
    if not reverse:
        return _left_canonical(mps)
    return _reverse(_left_canonical(_reverse(mps)))


def apply_compress(W, B, chi, env=None, cutoff=1e-13, transpose=False,
                   stats=None, gram=False, reverse=False, rfill=None,
                   cholqr=True):
    """Return the MPS W B compressed to bond ``chi``, by RTM against ``env`` or by zip-up.

    This wraps ``_apply_compress``. If the environment of an RTM zip vanishes or
    overflows at a cut, that layer falls back to zip-up without an environment, and the
    fallback is counted in ``stats['fallback']``.

    Options:

    - ``env`` (default None): the guide MPS for RTM compression. None gives zip-up.
    - ``cutoff`` (default 1e-13): relative singular-value cutoff.
    - ``transpose`` (default False): apply W^T, the down direction.
    - ``stats`` (default None): a dict that counts the fallbacks.
    - ``gram`` (default False): singular vectors from Gram matrices.
    - ``reverse`` (default False): run the same zip from the left.
    - ``rfill`` (default None): number of power iterations of the randomized fill.
      None computes every singular value of the remainder.
    - ``cholqr`` (default True): CholeskyQR2 for the RTM row space, with Householder
      QR when it fails.
    """
    if reverse:
        # Run the same zip from the left on the mirrored chain.
        Wr = [w.permute(3, 1, 2, 0) for w in W[::-1]]
        er = None if env is None else _reverse(env)
        return _reverse(apply_compress(Wr, _reverse(B), chi, er, cutoff, transpose,
                                       stats, gram, rfill=rfill, cholqr=cholqr))
    if env is None:
        return _apply_compress(W, B, chi, None, cutoff, transpose, gram)
    try:
        return _apply_compress(W, B, chi, env, cutoff, transpose, gram, rfill, cholqr)
    except _DegenerateError:
        if stats is not None:
            stats["fallback"] = stats.get("fallback", 0) + 1
        return _apply_compress(W, B, chi, None, cutoff, transpose, gram)


def _apply_compress(W, B, chi, env=None, cutoff=1e-13, transpose=False,
                    gram=False, rfill=None, cholqr=True):
    """Return the MPS W B truncated to bond ``chi``, by zip-up or by RTM against ``env``.

    Without ``env`` this is zip-up. With ``env`` it is RTM compression (K Q) with fill.
    ``transpose`` applies W^T, with input and output swapped: the down direction.

    Without ``env``, B is first brought to left-canonical form. With ``env``, B is used
    as is and must already be left-canonical, as ``sweep_mpos`` keeps it. K M does not
    depend on the gauge left of site j, but the fill's SVD of the remainder of M reads
    true weights only in an orthonormal left frame."""
    if transpose:
        W = [w.permute(0, 2, 1, 3) for w in W]
    sites, lg = _left_canonical(B) if env is None else B
    N = len(sites)
    dev = W[0].device
    one = torch.ones((1, 1, 1), dtype=sites[0].dtype, device=dev)
    if env is not None:
        Ls, L = [one], one
        for j in range(N - 1):
            L = torch.einsum("ewb,eof,woix,biy->fxy", L, env[0][j], W[j], sites[j])
            L = L / torch.linalg.norm(L)          # NaN surfaces below
            Ls.append(L)
    gfloor, live = _floors(sites[0].dtype, gram)
    single = sites[0].dtype in (torch.float32, torch.complex64)
    cut = max(cutoff, gfloor if gram else 1e-6 if single else 0.0)
    C, out = one, []
    lg_t = torch.zeros((), dtype=torch.float64, device=dev)
    for j in range(N - 1, -1, -1):
        X = torch.einsum("biy,woix,yxc->bwoc", sites[j], W[j], C)
        bl, wl, d, c = X.shape
        M = X.reshape(bl * wl, d * c)
        if env is None:
            S, Vh = _right(M, gram)
            V = Vh[:_rank(S, chi, cut)]
        else:
            K = Ls[j]                                    # (e, w, b)
            KM = K.permute(0, 2, 1).reshape(K.shape[0], bl * wl) @ M
            V = None
            if KM.shape[0] <= chi:
                # K M has at most chi rows. RTM keeps its whole row space, so a QR
                # of (K M)^H gives it exactly. The SVD is needed only when the rank
                # falls short.
                if cholqr:                     # same rows by CholeskyQR2, if it works
                    V = _cholqr_rows(KM, live)
                if V is None:
                    Q, R = torch.linalg.qr(KM.conj().T)
                    dR = torch.abs(torch.diagonal(R)).detach().cpu().numpy()
                    if dR.size and dR.max() > 0 and dR.min() > live * dR.max():
                        V = Q.conj().T
                    elif not dR.size or (dR != dR).any():          # NaN
                        raise _DegenerateError
            if V is None:
                S, Vh = _right(KM, gram)
                if not bool(torch.isfinite(S).all()):
                    raise _DegenerateError
                V = Vh[:_rank(S, chi, live)]
            r = V.shape[0]
            room = chi - r
            if r < min(chi, d * c) and room > 0:
                P = M - (M @ V.conj().T) @ V
                if rfill is None:
                    S2, W2 = _right(P, gram)
                else:                           # only the directions the fill keeps
                    S2, W2 = _top_right(P, room, rfill, gram)
                S2h = S2.detach().cpu().numpy()
                nM = float(torch.linalg.norm(M))
                # The randomized fill reads singular values off a Gram matrix, so, as
                # with gram, they are resolved only above ~1e-7 of the largest.
                cut2 = cut if rfill is None else max(cut, gfloor)
                r2 = min(room, int((S2h > cut2 * nM).sum()))
                if r2 > 0:
                    V = torch.cat([V, W2[:r2]], dim=0)
                    # Householder even with cholqr. Rows from a Gram-based fill leak
                    # into the span of V (by ~eps lambda_max / lambda_k), so this
                    # block can be ill-conditioned. Its new directions are then partly
                    # set by rounding, which CholeskyQR would set apart.
                    Qv, _ = torch.linalg.qr(V.conj().T)
                    V = Qv.conj().T
        out.append(V.reshape(V.shape[0], d, c))
        C = (M @ V.conj().T).reshape(bl, wl, V.shape[0])
        nC = torch.linalg.norm(C)
        C = C / nC
        lg_t = lg_t + torch.log(nC)
    lg_add = float(lg_t)                                # one read per compression
    if not math.isfinite(lg_add):
        if env is not None:
            raise _DegenerateError
        raise FloatingPointError("non-finite norm in zip-up")
    lg += lg_add
    out = out[::-1]
    out[0] = torch.einsum("c,cxd->xd", C.reshape(-1), out[0]).unsqueeze(0)
    n0 = _norm(out[0])
    out[0] = out[0] / n0
    return out, lg + math.log(n0)
