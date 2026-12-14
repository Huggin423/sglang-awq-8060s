"""AWQ group-128 FP16 dequantization into normal or output-major physical layout."""
from functools import lru_cache

import logging

import torch
import triton
import triton.language as tl


_seen = set()


def log_first_use(path, k, n, m):
    key = (path, k, n)
    if key not in _seen:
        _seen.add(key)
        logging.getLogger(__name__).warning("COURSE_AWQ_DISPATCH path=%s m=%s k=%s n=%s", path, m, k, n)


@lru_cache(maxsize=8)
def is_target_gpu(device):
    props = torch.cuda.get_device_properties(device)
    return getattr(props, "gcnArchName", "").split(":")[0] == "gfx1151"


@triton.jit
def _unpack(q, z, s, out, K: tl.constexpr, N: tl.constexpr, MAJOR_N: tl.constexpr,
            PAD: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    k = tl.program_id(1) * BK + tl.arange(0, BK)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    shift = 4 * ((n % 2) * 4 + n // 2 % 4)
    mask = (k[:, None] < K) & (n[None, :] < N)
    words = tl.load(q + k[:, None] * (N // 8) + n[None, :] // 8, mask, 0)
    group = tl.program_id(1) * BK // 128
    zeros = tl.load(z + group * (N // 8) + n // 8, n < N, 0)
    scales = tl.load(s + group * N + n, n < N, 0)
    v = (((words >> shift[None, :]) & 15) - ((zeros >> shift) & 15)[None, :]) * scales[None, :]
    if MAJOR_N:
        offset = n[None, :] * (K + PAD) + k[:, None]
    else:
        offset = k[:, None] * (N + PAD) + n[None, :]
    tl.store(out + offset, v, mask)


def dequant(q, scales, zeros, *, transpose=False, pad=0, bk=8, bn=256, warps=4):
    k, n = q.shape[0], q.shape[1] * 8
    dims = (n, k + pad) if transpose else (k, n + pad)
    w = torch.empty(dims, device=q.device, dtype=scales.dtype)
    _unpack[(triton.cdiv(n, bn), triton.cdiv(k, bk))](q, zeros, scales, w, k, n, transpose, pad,
                                                       bk, bn, num_warps=warps)
    return w[:, :k].T if transpose else w[:, :n]
