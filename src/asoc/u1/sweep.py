"""The alternating sweep in blocks of the U(1) charge, and its growth to longer circuits.

``sweep_mpos_u1`` is ``asoc.sweep_mpos`` for a network built from ``BlockMPO`` layers, with
the same order of the layers and the same direction of every zip. It differs in what it
stores. A down half-sweep makes T_k from the guides B_k, and the up half-sweep that follows
makes every B_k again. So B_k is dropped as soon as T_k exists, and T_k as soon as B_k
exists. About one message per layer is held at any time, half of what both families take.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from ..sweep import _zips_left
from .blocks import pair
from .compress import canonical_for, compress, sdc_compress
from .storage import Store

__all__ = ["sweep_mpos_u1", "grow_init_u1"]


def sweep_mpos_u1(mpos, B0, TK, *, chi, sweeps, init=None, tol=None, min_halves=4, keep_top=0,
                  store=None, seed=7, exact=False, progress=None):
    """Return (value, info) for the closed network <<TK| mpos[K-1] ... mpos[0] |B0>>.

    ``mpos`` holds the K layers (BlockMPO). ``B0`` and ``TK`` are messages (BlockMPS, log).
    The value is the overlap <<TK|B_K>> at the final cut of the last up half-sweep.

    Options:

    - ``chi``: the bond dimension, with the states of charge -l counted.
    - ``sweeps``: the largest number of half-sweeps, an even number.
    - ``init`` (default None): stored state messages from ``grow_init_u1``, or ``info["B"]``
      of a run of the same circuit, whose sweeps then go on. None starts from a first pass
      by SDC. The list is used up.
    - ``tol`` (default None): stop after an up half-sweep h >= ``min_halves`` whose value
      differs by at most ``tol`` from that of the up half-sweep h - 2.
    - ``min_halves`` (default 4): see ``tol``.
    - ``keep_top`` (default 0): keep the observable messages of this many layers below the
      top. ``grow_init_u1`` needs as many as the layers it adds.
    - ``store`` (default None): the ``Store`` of the messages. None keeps them in single
      precision on the device.
    - ``seed`` (default 7): seed of the randomized fill.
    - ``exact`` (default False): full SVDs in place of Gram matrices and the randomized
      fill, for checks to rounding together with ``Store(64)``.
    - ``progress`` (default None): called as ``progress(half, cuts, secs, bonds)`` after
      every half-sweep.

    info holds "cuts", "secs" and "bonds" as in ``sweep_mpos``, the values at the end of
    every half-sweep ("ends"), the stored messages "B" and "T" (None where dropped) and the
    "store" that holds them."""
    if sweeps < 2 or sweeps % 2:
        raise ValueError("sweeps must be even: the value is read after an up half-sweep")
    K, store = len(mpos), Store() if store is None else store
    if not 0 <= keep_top <= K:
        raise ValueError(f"keep_top = {keep_top} must lie between 0 and K = {K}")
    rng = torch.Generator(device=B0[0].device).manual_seed(seed)
    B0, TK = canonical_for(B0, False), canonical_for(TK, _zips_left(K - 1))
    info = {"cuts": [], "secs": [], "bonds": [], "ends": []}
    t0 = time.perf_counter()
    B, T = [store.put(B0, exact=True)] + [None] * K, [None] * (K + 1)
    if init is None:
        cur = B0
        for k in range(K):
            cur = sdc_compress(mpos[k], cur, chi, rng, exact=exact)
            B[k + 1] = store.put(cur)
    else:
        if len(init) != K + 1 or any(m is None for m in init[1:]):
            raise ValueError(f"init must hold K + 1 = {K + 1} state messages "
                             "(info['B'] or grow_init_u1)")
        B[1:] = init[1:]
        init[:] = [None] * (K + 1)
    info["secs"].append(time.perf_counter() - t0)

    for half in range(1, sweeps + 1):
        t0 = time.perf_counter()
        cuts, bonds = np.zeros(K + 1), np.zeros(K + 1, dtype=np.int64)
        if half % 2:                        # down: T_{k-1} from W_k^T T_k, guided by B_{k-1}
            prev, T[K] = TK, store.put(TK, exact=True)
            cuts[K], bonds[K] = pair(prev, store.get(B[K])), max(prev[0].bonds())
            B[K] = None
            for k in range(K, 0, -1):
                for ahead in range(max(k - 3, 0), k - 1):
                    store.prefetch(B[ahead])
                env = store.get(B[k - 1])
                prev = compress(mpos[k - 1], prev, chi, env, rng, reverse=_zips_left(k - 1),
                                transpose=True, exact=exact)
                cuts[k - 1], bonds[k - 1] = pair(prev, env), max(prev[0].bonds())
                T[k - 1] = store.put(prev)
                if k > 1:
                    B[k - 1] = None
        else:                               # up: B_k from W_k B_{k-1}, guided by T_k
            prev = B0
            cuts[0], bonds[0] = pair(store.get(T[0]), prev), max(prev[0].bonds())
            T[0] = None
            for k in range(1, K + 1):
                for ahead in range(k + 1, min(k + 3, K + 1)):
                    store.prefetch(T[ahead])
                env = store.get(T[k])
                prev = compress(mpos[k - 1], prev, chi, env, rng, reverse=_zips_left(k - 1),
                                exact=exact)
                cuts[k], bonds[k] = pair(env, prev), max(prev[0].bonds())
                B[k] = store.put(prev)
                if k < K - keep_top:
                    T[k] = None
        info["cuts"].append(cuts)
        info["bonds"].append(bonds)
        info["ends"].append(float(cuts[0] if half % 2 else cuts[-1]))
        info["secs"].append(time.perf_counter() - t0)
        if progress:
            progress(half, cuts, info["secs"][-1], bonds)
        if (tol is not None and half % 2 == 0 and half >= max(4, min_halves)
                and abs(info["ends"][-1] - info["ends"][-3]) <= tol):
            break
    info.update(B=B, T=T, store=store)
    return info["ends"][-1], info


def grow_init_u1(mpos, info, chi, *, seed=7, exact=False):
    """Return the state messages that start a longer run of ``sweep_mpos_u1(init=...)``.

    ``info`` is that of a run with K_old layers, and ``mpos`` has K > K_old layers of the
    same periodic circuit, longer by whole Trotter steps. As in ``asoc.grow_init``, the
    state messages of the old run are kept, and each new layer c is compressed against the
    old observable message at the same distance from the measurement, T_{c - (K - K_old)}.
    The old run must have been given ``keep_top`` >= K - K_old. Its messages are used up.
    The guides are those of the longer circuit as long as the evolution at most doubles."""
    B, T, store = info["B"], info["T"], info["store"]
    K, K_old = len(mpos), len(B) - 1
    shift = K - K_old
    if not 0 < shift <= K_old or any(m is None for m in T[K_old + 1 - shift:]):
        raise ValueError(f"the run with K_old = {K_old} layers did not keep the observable messages "
                         f"of its top {shift} layers (keep_top)")
    out = B + [None] * shift
    prev = canonical_for(store.get(B[K_old]), _zips_left(K_old))
    rng = torch.Generator(device=prev[0].device).manual_seed(seed)
    for c in range(K_old + 1, K + 1):
        if c < K - 1:
            store.prefetch(T[c + 1 - shift])
        env = store.get(T[c - shift])
        prev = compress(mpos[c - 1], prev, chi, env, rng, reverse=_zips_left(c - 1), exact=exact)
        out[c] = store.put(prev)
        T[c - shift] = None
    info["B"] = info["T"] = None
    return out
