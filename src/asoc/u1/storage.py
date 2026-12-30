"""Where the messages of a sweep wait, and in which precision.

A sweep holds about one message per layer, thousands of them on 97 qubits, while the GPU
needs one at a time. ``Store`` keeps them in double or single precision or rounded to 16 or
12 bits, on the device, in host memory or in files. Files are written and read ahead by
threads, so the sweep does not wait for the disk.

Rounding: each row of a block (one state of the left bond) is divided by its largest entry
and rounded to an integer. The scale of the row is kept in single precision. The contraction
itself always runs in double precision.
"""
from __future__ import annotations

import collections
import shutil
import tempfile
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .blocks import BlockMPS

__all__ = ["Store"]

PART = 1 << 25          # numbers rounded at a time, which bounds the extra memory on the GPU


def _row_lengths(dims):
    """Return the length of every row of the flat tensor of a BlockMPS, in storage order.

    The padding number after a real block of odd size is a row of its own."""
    mps, out = BlockMPS(dims, []), []
    for j in range(len(mps)):
        for k in mps.keys(j):
            r, d, s = mps.shape(j, *k)
            out.append(np.full(r, d * s * (1 if k == (0, 1) else 2)))
            if k == (0, 1) and r * d * s % 2:
                out.append(np.ones(1, dtype=int))
    return np.concatenate(out)


def _parts(lengths, device):
    """Yield (rows, numbers, row of each number) as slices of about PART numbers."""
    end = np.cumsum(lengths)
    L, a = torch.as_tensor(lengths, device=device), 0
    while a < len(lengths):
        start = end[a - 1] if a else 0
        b = max(a + 1, int(np.searchsorted(end, start + PART, side="right")))
        row = torch.repeat_interleave(torch.arange(b - a, device=device), L[a:b])
        yield slice(a, b), slice(int(start), int(end[b - 1])), row
        a = b


def _to_bytes(q):
    """Return 12-bit integers as bytes, two numbers in three bytes."""
    a, b = q[0::2] + 2048, q[1::2] + 2048
    x = torch.stack([a & 0xFF, (a >> 8) | ((b & 0xF) << 4), b >> 4], dim=1)
    return x.to(torch.uint8).reshape(-1)


def _from_bytes(p):
    x, y, z = p.view(-1, 3).to(torch.int16).unbind(1)
    return torch.stack([x | ((y & 0xF) << 8), (y >> 4) | (z << 4)], dim=1).reshape(-1) - 2048


def pack(mps, bits):
    """Return the BlockMPS as (dims, numbers, scales, bits) for bits = 64, 32, 16 or 12."""
    f = mps.flat
    if bits >= 32:
        return mps.dims, f.to(torch.float64 if bits == 64 else torch.float32), None, bits
    top, L = 2 ** (bits - 1) - 1, _row_lengths(mps.dims)
    q = torch.zeros(len(f) + len(f) % 2, dtype=torch.int16, device=f.device)
    scale = torch.empty(len(L), dtype=torch.float32, device=f.device)
    for rows, nums, row in _parts(L, f.device):
        x = f[nums]
        s = torch.zeros(rows.stop - rows.start, dtype=x.dtype, device=f.device)
        scale[rows] = s.scatter_reduce_(0, row, x.abs(), "amax").to(torch.float32).clamp_min_(1e-30)
        x = (x / scale[rows].to(x.dtype)[row]).mul_(top).round_().clamp_(-top, top)
        q[nums] = x.to(torch.int16)
    return mps.dims, _to_bytes(q) if bits == 12 else q, scale, bits


def unpack(packed, device):
    """Return the BlockMPS of ``pack`` in double precision on ``device``."""
    dims, q, scale, bits = packed
    q = q.to(device)
    if bits >= 32:
        return BlockMPS(dims, flat=q.to(torch.float64))
    q = _from_bytes(q) if bits == 12 else q
    scale, L = scale.to(device, torch.float64) / (2 ** (bits - 1) - 1), _row_lengths(dims)
    f = torch.empty(int(L.sum()), dtype=torch.float64, device=device)
    for rows, nums, row in _parts(L, device):
        f[nums] = q[nums].to(torch.float64).mul_(scale[rows][row])
    return BlockMPS(dims, flat=f)


class _Held:
    """A stored message: in memory (``data``) or in a file (``path``)."""
    __slots__ = ("data", "path", "log", "device", "nbytes", "__weakref__")


class Store:
    """Storage of the messages of a sweep.

    - ``bits`` (default 32): 64, 32, 16 or 12 bits per real number. The two ends of the
      network are always kept in double precision.
    - ``offload`` (default False): move the messages to host memory.
    - ``directory`` (default None): with ``offload``, messages beyond ``ram_gb`` GiB of host
      memory go to files in a new folder there, which is removed at the end. This should be a
      fast local disk.
    - ``threads`` (default 4): threads that write and read the files.

    A message frees its memory or its file as soon as the sweep drops it."""

    def __init__(self, bits=32, *, offload=False, directory=None, ram_gb=64.0, threads=4):
        if bits not in (12, 16, 32, 64):
            raise ValueError("bits must be 12, 16, 32 or 64")
        self.bits, self.offload = bits, offload or directory is not None
        self.room = float("inf") if directory is None else ram_gb * 2 ** 30
        self.dir, self.count, self.used, self.peak = None, 0, 0, 0
        self.writing, self.reading = collections.deque(), collections.OrderedDict()
        if directory is not None:
            Path(directory).mkdir(parents=True, exist_ok=True)
            self.dir = Path(tempfile.mkdtemp(prefix="asoc_", dir=directory))
            self.pool = ThreadPoolExecutor(threads)
            weakref.finalize(self, shutil.rmtree, self.dir, ignore_errors=True)

    def put(self, message, exact=False):
        """Store a message (BlockMPS, log) and return its handle. ``exact`` keeps 64 bits."""
        h = _Held()
        dims, q, scale, bits = pack(message[0], 64 if exact else self.bits)
        h.device, h.log, h.path = q.device, message[1], None
        if self.offload:
            q, scale = q.cpu(), None if scale is None else scale.cpu()
        h.data = dims, q, scale, bits
        h.nbytes = sum(x.numel() * x.element_size() for x in (q, scale) if x is not None)
        self.used += h.nbytes
        self.peak = max(self.peak, self.used)
        weakref.finalize(h, self._forget, h.nbytes)
        if self.dir is not None:
            if h.nbytes <= self.room:
                self.room -= h.nbytes
                weakref.finalize(h, self._free, h.nbytes)
            else:
                h.path = self.dir / f"{self.count}.pt"
                self.count += 1
                while len(self.writing) > 2:        # at most three messages wait for their file
                    self.writing.popleft().result()
                self.writing.append(self.pool.submit(self._write, h))
                weakref.finalize(h, h.path.unlink, missing_ok=True)
        return h

    def _forget(self, n):
        self.used -= n

    def _free(self, n):
        self.room += n

    @staticmethod
    def _write(h):
        torch.save(h.data, h.path)
        h.data = None                                   # from here on the file is the message

    @staticmethod
    def _read(path):
        return torch.load(path, weights_only=True)

    def prefetch(self, h):
        """Start to load a message that will be read soon."""
        if h is not None and h.data is None and h.path not in self.reading:
            self.reading[h.path] = self.pool.submit(self._read, h.path)
            while len(self.reading) > 8:
                self.reading.popitem(last=False)

    def get(self, h):
        """Return the message (BlockMPS, log) of a handle, in double precision on its device."""
        data = h.data
        if data is None:
            load = self.reading.pop(h.path, None)
            data = load.result() if load else self._read(h.path)
        return unpack(data, h.device), h.log
