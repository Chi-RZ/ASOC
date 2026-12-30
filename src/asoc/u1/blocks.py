"""MPS and MPO layers in blocks of the U(1) charge.

The charge. A folded leg is |a><b| with a, b = 0, 1. H conserves sum_j Z_j, so ket and
bra conserve their particle numbers separately, and the difference d = n_ket - n_bra is
a charge of the folded network: d = -1 for |0><1|, 0 for |0><0| and |1><1|, +1 for
|1><0|. These three groups of a physical leg are numbered g = 0, 1, 2, so d = g - 1.
rho_0 and O are diagonal here, so every bond of an MPS or MPO carries a definite charge.

Hermiticity. rho and O are Hermitian and every layer maps Hermitian operators to
Hermitian operators. Swapping ket and bra with a complex conjugation therefore leaves
every message unchanged, and it maps charge l to -l. Bond state k of charge -l is chosen
as the image of bond state k of charge l, and a state of charge 0 is its own image. Then

    block(-l, 2 - g) = conj(block(l, g)),      block(0, 1) is real.

Only blocks with both bond charges >= 0 are stored. Charge 0 is compressed in real
arithmetic, and each charge l > 0 in complex arithmetic, where every kept direction
stands for the two states of charge l and -l.

The code without blocks (``asoc.sweep``) works in the real Pauli basis, which uses the
Hermiticity but not the charge. The bond dimension counts the same states in both.
"""
from __future__ import annotations

import math

import numpy as np
import torch

__all__ = ["BlockMPS", "BlockMPO", "pair"]

GROUPS = ((1,), (0, 3), (2,))               # index 2 a + b of |a><b| in the groups g = 0, 1, 2
SIZE = (1, 2, 1)                            # their dimensions


class BlockMPS:
    """The sites of an MPS in blocks.

    ``dims[j]`` lists the number of states of charge 0, 1, 2, ... on bond j. A state of
    charge l > 0 counts twice in the bond dimension, for l and -l (``bonds``).
    ``sites[j]`` maps (l, g) to the block (left bond of charge l, group g, right bond of
    charge l + g - 1). ``flat`` holds the same numbers in one real tensor, which is what
    is stored and moved."""

    def __init__(self, dims, sites=None, flat=None):
        self.dims, self._sites, self._flat = [tuple(d) for d in dims], sites, flat

    def __len__(self):
        return len(self.dims) - 1

    @property
    def device(self):
        x = self._flat if self._flat is not None else next(iter(self._sites[0].values()))
        return x.device

    def bonds(self):
        """Return the dimension of every bond, with the charges l < 0 included."""
        return [2 * sum(d) - d[0] for d in self.dims]

    def keys(self, j):
        """Return the blocks of site j in storage order: the complex ones, then the real one."""
        L, R = self.dims[j], self.dims[j + 1]
        out = [(l, g) for l in range(len(L)) for g in (0, 1, 2)
               if (l, g) != (0, 1) and 0 <= l + g - 1 < len(R) and L[l] and R[l + g - 1]]
        return out + ([(0, 1)] if L[0] and R[0] else [])

    def shape(self, j, l, g):
        return self.dims[j][l], SIZE[g], self.dims[j + 1][l + g - 1]

    @property
    def sites(self):
        if self._sites is None:
            f, out, o = self._flat, [], 0
            for j in range(len(self)):
                t = {}
                for k in self.keys(j):
                    sh = self.shape(j, *k)
                    n = math.prod(sh)
                    if k == (0, 1):
                        t[k] = f[o:o + n].view(sh)
                        o += n + n % 2              # complex blocks start at even offsets
                    else:
                        t[k] = torch.view_as_complex(f[o:o + 2 * n].view(*sh, 2))
                        o += 2 * n
                out.append(t)
            self._sites = out
        return self._sites

    @property
    def flat(self):
        if self._flat is None:
            parts = []
            for j, t in enumerate(self._sites):
                for k in self.keys(j):
                    a = t[k]
                    if k != (0, 1):
                        a = torch.view_as_real(a.resolve_conj().contiguous())
                    parts.append(a.reshape(-1))
                    if a.numel() % 2:
                        parts.append(a.new_zeros(1))
            self._flat = torch.cat(parts)
        return self._flat

    def view(self, reverse):
        """Return (sites, dims, s) of the chain (s = 1) or of its mirror image (s = -1).

        In both, block (l, g) has the charge l on its left and l + s (g - 1) on its right."""
        if not reverse:
            return self.sites, self.dims, 1
        return [{(l + g - 1, g): a.permute(2, 1, 0) for (l, g), a in t.items()}
                for t in self.sites[::-1]], self.dims[::-1], -1

    @classmethod
    def from_view(cls, sites, dims, reverse):
        if not reverse:
            return cls(dims, sites)
        return cls(dims[::-1], [{(l - (g - 1), g): a.permute(2, 1, 0) for (l, g), a in t.items()}
                                for t in sites[::-1]])


def pair(A, B):
    """Return the overlap <<A|B>> of two messages (BlockMPS, log).

    It is the sum of A times B over all folded legs. A is not complex-conjugated."""
    v, pend = {0: torch.ones((1, 1), dtype=torch.float64, device=A[0].device)}, []
    for x, y in zip(A[0].sites, B[0].sites):
        new = {}
        for k in x:
            if k not in y or k[0] not in v:
                continue
            r, q = k[0] + k[1] - 1, y[k]
            t = v[k[0]].to(q.dtype) @ q.reshape(q.shape[0], -1)
            m = x[k].reshape(-1, x[k].shape[2]).mT @ t.reshape(-1, q.shape[2])
            if r == 0:                              # the block from charge -1 adds the conjugate
                m = 2 * m.real if k[0] else m.real
            new[r] = new[r] + m if r in new else m
        n = torch.sqrt(sum((2 if l else 1) * torch.sum(m.abs() ** 2) for l, m in new.items()))
        pend.append(n)
        v = {l: m / n for l, m in new.items()}
    c, lg = torch.stack([v[0].reshape(()), torch.log(torch.stack(pend)).sum()]).tolist()
    return c * math.exp(A[1] + B[1] + lg)


# ----------------------------------------------------------------- the layers

def _by_charge(charges):
    """Return {charge: the indices that carry it}."""
    out = {}
    for k, q in enumerate(charges):
        out.setdefault(q, []).append(k)
    return out


def _images(charges):
    """Return, for every bond index, its image under ket-bra conjugation."""
    by = _by_charge(charges)
    return [by[-q][by[q].index(k)] for k, q in enumerate(charges)]


class _Site:
    """One MPO site as the matrices that ``compress.site_matrix`` multiplies.

    The site tensor w (left, out, in, right) is split into one matrix for every charge
    mu = (left charge) + s (out charge) = s (in charge) + (right charge). ``mu[mu]`` holds
    (matrix, rows, columns, number of columns), with rows (left charge, out group, offset,
    sizes) and columns (in group, right charge, offset, sizes). ``passes`` marks a site on
    which the layer does nothing."""

    def __init__(self, w, left, right, s, device):
        L, R = _by_charge(left), _by_charge(right)
        self.left, self.right = {q: len(k) for q, k in L.items()}, {q: len(k) for q, k in R.items()}
        self.lmax, self.device, self.mu = max(abs(q) for q in L), device, {}
        eye = np.einsum("ab,oi->aoib", np.eye(w.shape[0]), np.eye(4))
        self.passes = w.shape == eye.shape and np.abs(w - eye).max() < 1e-14
        if self.passes:
            return
        kept = 0.0
        for mu in range(-4, 5):
            rows = [(q, g) for q in sorted(L) for g in range(3) if q + s * (g - 1) == mu]
            cols = [(g, q) for g in range(3) for q in sorted(R) if s * (g - 1) + q == mu]
            b = {(r, c): w[np.ix_(L[r[0]], GROUPS[r[1]], GROUPS[c[0]], R[c[1]])]
                 for r in rows for c in cols}
            rows = [r for r in rows if any(np.abs(b[r, c]).max() > 1e-15 for c in cols)]
            cols = [c for c in cols if any(np.abs(b[r, c]).max() > 1e-15 for r in rows)]
            if not rows:
                continue
            m = np.block([[b[r, c].reshape(len(L[r[0]]) * SIZE[r[1]], -1) for c in cols]
                          for r in rows])
            kept += np.sum(np.abs(m) ** 2)
            ro, co, o = [], [], 0
            for q, g in rows:
                ro.append((q, g, o, len(L[q]), SIZE[g]))
                o += len(L[q]) * SIZE[g]
            o = 0
            for g, q in cols:
                co.append((g, q, o, SIZE[g], len(R[q])))
                o += SIZE[g] * len(R[q])
            self.mu[mu] = torch.as_tensor(m, dtype=torch.complex128, device=device), ro, co, o
        if abs(kept - np.sum(np.abs(w) ** 2)) > 1e-10 * kept:
            raise ValueError("the layer does not conserve the charge")

    def reaches(self, lb, g, q, low, s):
        """Return True if the input (group g, right charge q) reaches a row of charge >= low."""
        if self.passes:
            return lb + q >= low
        m = self.mu.get(s * (g - 1) + q)
        return (m is not None and any(c[:2] == (g, q) for c in m[2])
                and any(lb + r[0] >= low for r in m[1]))


class BlockMPO:
    """One folded MPO layer, given by its dense sites and the charges of its bonds.

    ``W[j]`` is the site tensor (l, o, i, r) with o, i in the order |0><0|, |0><1|,
    |1><0|, |1><1|. ``charges[j]`` lists the charge of every index of bond j (0..N). The
    bond basis must be such that ket-bra conjugation maps index k of charge q to index k
    of charge -q, counted within the charge."""

    def __init__(self, W, charges, device="cpu"):
        swap = (0, 2, 1, 3)
        images = [_images(q) for q in charges]
        for w, left, right in zip(W, images, images[1:]):
            if np.abs(w.conj() - w[np.ix_(left, swap, swap, right)]).max() > 1e-12:
                raise ValueError("the layer is not Hermitian in this bond basis")
        self.W, self.charges, self.device, self._made = W, charges, device, {}

    def sites(self, reverse, transpose):
        """Return the sites of the layer or its transpose, for the chain or its mirror image."""
        if (reverse, transpose) not in self._made:
            self._made[reverse, transpose] = self._make(reverse, transpose)
        return self._made[reverse, transpose]

    def _make(self, reverse, transpose):
        out = []
        for w, l, r in zip(self.W, self.charges, self.charges[1:]):
            if transpose:
                w, l, r = w.transpose(0, 2, 1, 3), [-q for q in l], [-q for q in r]
            if reverse:
                w, l, r = w.transpose(3, 1, 2, 0), r, l
            out.append(_Site(w, l, r, -1 if reverse else 1, self.device))
        return out[::-1] if reverse else out
