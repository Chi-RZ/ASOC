"""The alternating sweep along time, and its growth to longer circuits.

``sweep_mpos`` contracts the closed network <<O| W_K ... W_1 |rho_0>>. A first pass
goes up the layers by successive deterministic compression (SDC). Then half-sweeps
alternate between down and up. A down half-sweep makes the observable messages T, each
layer compressed against the state message below it. An up half-sweep makes the state
messages B, each layer compressed against the observable message above it. Every layer
is compressed by one RTM zip (``compress.apply_compress``). Each cut k is read as
<<T_k|B_k>> as soon as its message is made. The value is the overlap <<O|rho_K>> at the
final cut of the last forward (up) half-sweep.

The zip direction alternates with the layer: layer m zips from the right for even m
and from the left for odd m. The message one layer makes is then already in the
canonical form that the next layer's zip reads, so no extra canonicalization is needed
between layers.

``grow_init`` starts a longer circuit from a converged shorter one. The state messages
are kept up to the glue cut, and the new layers are inserted between the two
boundaries.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from .compress import _canonical_for, _left_canonical, _norm, apply_compress, sdc_compress

__all__ = ["sweep_mpos", "grow_init", "pair"]


def pair(A, B):
    """Return the overlap <<A|B>> = sum_x A(x) B(x) of two real Pauli-basis MPS.

    The product is bilinear: A is not complex-conjugated."""
    v = torch.ones((1, 1), dtype=A[0][0].dtype, device=A[0][0].device)
    s = 0.0
    for a, b in zip(A[0], B[0]):
        v = torch.einsum("ab,axc,bxd->cd", v, a, b)
        nv = _norm(v)
        if nv == 0.0:
            return 0j       # the overlap is exactly zero
        v = v / nv
        s += math.log(nv)
    return complex(v.reshape(-1)[0].item()) * math.exp(A[1] + B[1] + s)


def _cast(mps, dtype):
    """Return the MPS with every site cast to ``dtype``.

    No copy is made if the sites already have that dtype. A complex MPS cast to a real
    precision takes the complex type of that precision (float32 -> complex64), so no
    imaginary part is dropped."""
    if dtype is None:
        return mps
    if mps[0][0].is_complex() and not dtype.is_complex:
        dtype = {torch.float32: torch.complex64, torch.float64: torch.complex128}[dtype]
    if mps[0][0].dtype == dtype:
        return mps
    return [a.to(dtype) for a in mps[0]], mps[1]


def _zips_left(m):
    """Return True if layer m zips from the left (odd m), False if from the right."""
    return m % 2 == 1


def sweep_mpos(mpos, B0, TK, *, chi, sweeps, first="sdc_thin", init=None, tol=None, min_halves=4,
               gram=True, cholqr=True, rfill=2, cutoff=1e-13,
               store=torch.float32, progress=None):
    """Return (value, info) for the closed network <TK| mpos[K-1] ... mpos[0] |B0>.

    ``mpos`` holds the K layers W_1..W_K, each an MPO with sites (l, o, i, r). ``B0`` is
    vec rho_0 and ``TK`` is vec O, each an MPS (sites, log).

    Pass 1 builds the state messages B_1..B_K by SDC. Then up to ``sweeps`` half-sweeps
    follow, the odd ones down and the even ones up. The value is the overlap <TK|B_K>
    at the final cut K of the last up (forward) half-sweep. When ``sweeps`` is 1 there
    is no up half-sweep, and the value is the overlap <T_0|B0> where the down half-sweep
    ends. The mean over cuts is ``info["cuts"][h].mean()``.

    Options:

    - ``chi``: the bond dimension of the messages.
    - ``sweeps``: the largest number of half-sweeps.
    - ``first`` (default 'sdc_thin'): the first pass, 'sdc_thin' or 'sdc'.
    - ``init`` (default None): the K + 1 state messages of an earlier run
      (``info["B"]``, or the output of ``grow_init``). They replace pass 1, and the
      first down half-sweep grows them to ``chi``.
    - ``tol`` (default None): stop after an up half-sweep h >= max(4, ``min_halves``)
      whose mean over cuts moved less than ``tol`` from that of the up half-sweep
      h - 2. Only forward sweeps are compared, since a down and an up half-sweep can
      sit on either side of the value.
    - ``min_halves`` (default 4): see ``tol``.
    - ``gram`` (default True): singular vectors from the eigendecomposition of Gram
      matrices.
    - ``cholqr`` (default True): CholeskyQR2 for the RTM row space, with Householder
      QR when it fails or when False.
    - ``rfill`` (default 2): the fill by randomized SVD with this many power
      iterations.
    - ``cutoff`` (default 1e-13): relative singular-value cutoff of the fill. The fill
      tops the bond up from the state when the RTM row space is short of ``chi``.
    - ``store`` (default torch.float32): the dtype of the messages kept between
      layers. Each message is cast down when stored and back to the compute dtype
      when read, so every contraction runs in full precision. B0 and TK stay in full
      precision. None keeps the compute dtype.
    - ``progress`` (default None): called as ``progress(half, cuts, secs, bonds)``
      after every half-sweep.

    ``gram``, ``cholqr``, ``rfill`` and ``cutoff`` are passed to
    ``compress.apply_compress``. The defaults are the settings of the paper's runs.
    For a check to rounding, pass first='sdc', gram=False, rfill=None, store=None.

    info holds:

    - "cuts": one array of K + 1 overlaps per half-sweep.
    - "p1": the pass-1 value <TK|B_K>.
    - "B", "T": the last messages, as stored.
    - "secs": the wall time of pass 1 (or of taking ``init``), then of each half-sweep.
    - "bonds": per half-sweep, the largest bond of each cut's message.
    - "fallback": the number of layers whose RTM zip fell back to zip-up, if any.
    """
    K = len(mpos)
    info = {"cuts": [], "secs": [], "bonds": []}
    B0 = _left_canonical(B0)                       # layer 0 zips from the right
    TK = _canonical_for(TK, _zips_left(K - 1))
    full = B0[0][0].dtype

    def keep(m):
        return _cast(m, store)

    def read(m):
        return _cast(m, full)

    kw = dict(cutoff=cutoff, stats=info, gram=gram, rfill=rfill, cholqr=cholqr)
    t0 = time.perf_counter()
    if init is not None:
        if len(init) != K + 1 or any(m is None for m in init[1:]):
            raise ValueError(f"init must hold K + 1 = {K + 1} state messages "
                             "(info['B'] or grow_init)")
        B = [B0] + [keep(m) for m in init[1:]]
        info["p1"] = complex("nan")
    else:
        if first not in ("sdc", "sdc_thin"):
            raise ValueError(first)
        B = [B0]
        cur = B0
        for k in range(K):
            cur = sdc_compress(mpos[k], cur, chi, cutoff=cutoff, gram=gram,
                               thin=first == "sdc_thin")
            B.append(keep(cur))
        info["p1"] = pair(cur, TK)
    info["secs"].append(time.perf_counter() - t0)
    T = [None] * (K + 1)
    T[K] = TK
    for half in range(1, sweeps + 1):
        t0 = time.perf_counter()
        cuts = np.zeros(K + 1, dtype=complex)
        bonds = np.zeros(K + 1, dtype=np.int64)
        if half % 2:                        # down: T_{k-1} from W_k^T T_k, guided by B_{k-1}
            prev = T[K]
            cuts[K] = pair(prev, read(B[K]))
            bonds[K] = max(a.shape[2] for a in prev[0])
            for k in range(K, 0, -1):
                env = read(B[k - 1])
                prev = apply_compress(mpos[k - 1], prev, chi, env=env, transpose=True,
                                      reverse=_zips_left(k - 1), **kw)
                T[k - 1] = keep(prev)
                cuts[k - 1] = pair(prev, env)
                bonds[k - 1] = max(a.shape[2] for a in prev[0])
        else:                                       # up: B_k from W_k B_{k-1}, guided by T_k
            prev = B[0]
            cuts[0] = pair(read(T[0]), prev)
            bonds[0] = max(a.shape[2] for a in prev[0])
            for k in range(1, K + 1):
                env = read(T[k])
                prev = apply_compress(mpos[k - 1], prev, chi, env=env,
                                      reverse=_zips_left(k - 1), **kw)
                B[k] = keep(prev)
                cuts[k] = pair(env, prev)
                bonds[k] = max(a.shape[2] for a in prev[0])
        info["cuts"].append(cuts)
        info["secs"].append(time.perf_counter() - t0)
        info["bonds"].append(bonds)
        if progress:
            progress(half, cuts, info["secs"][-1], bonds)
        if (tol is not None and half % 2 == 0 and half >= max(4, min_halves)
                and abs(cuts.mean() - info["cuts"][-3].mean()) < tol):
            break
    info["B"], info["T"] = B, T
    if not info["cuts"]:
        return info["p1"], info
    ups = info["cuts"][1::2]                       # the up half-sweeps (even halves)
    return complex(ups[-1][-1] if ups else info["cuts"][-1][0]), info


def grow_init(mpos, B0, B_old, T_old, shift, chi, *, glue=None, gram=True,
              cholqr=True, rfill=2, cutoff=1e-13, store=torch.float32):
    """Return the state messages B_0..B_K that start a longer run of ``sweep_mpos``.

    The result is passed as ``sweep_mpos(init=...)``. The longer run has
    K = K_old + ``shift`` layers of the same periodic circuit, where ``shift`` is a
    whole number of Trotter steps. It starts from a shorter run's messages
    ``B_old`` = B_0..B_K_old and ``T_old`` = T_0..T_K_old, that is, ``info["B"]`` and
    ``info["T"]`` after an up half-sweep.

    A state message depends only on the layers below it, and an observable message only
    on the layers above it. So B_c = B_old[c] up to the ``glue`` cut. Above it, each
    new layer is compressed by RTM against T_old[c - shift], the old observable message
    at the same distance from the measurement. Every T_old[c] must be present, which
    means the shorter run has done at least one down half-sweep.

    Options:

    - ``glue`` (default K_old, which keeps every old state): the last cut whose old
      state message is kept.
    - ``gram``, ``cholqr``, ``rfill``, ``cutoff``, ``store``: as in ``sweep_mpos``,
      with the same defaults.
    """
    K, K_old = len(mpos), len(B_old) - 1
    glue = K_old if glue is None else glue
    if K != K_old + shift:
        raise ValueError(f"len(mpos) = {K} is not K_old + shift = {K_old + shift}")
    if not shift <= glue <= K_old:
        raise ValueError(f"glue = {glue} must lie between shift = {shift} and K_old = {K_old}")
    full = B0[0][0].dtype
    out = [B0] + [_cast(B_old[c], store) for c in range(1, glue + 1)]
    prev = _cast(out[glue], full)
    for c in range(glue + 1, K + 1):
        old = T_old[c - shift]
        if old is None:
            raise ValueError(f"T_old[{c - shift}] is missing: run a down half-sweep first")
        prev = apply_compress(mpos[c - 1], prev, chi, env=_cast(old, full), cutoff=cutoff,
                              gram=gram, reverse=_zips_left(c - 1), rfill=rfill, cholqr=cholqr)
        out.append(_cast(prev, store))
    return out
