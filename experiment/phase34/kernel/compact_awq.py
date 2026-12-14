"""Split-K projection from native group-128 int4 AWQ weights, for short M on gfx1151."""
import torch
import triton
import triton.language as tl


@triton.jit
def _awq_partial(x, weights, scales, zeros, parts, m, K: tl.constexpr, N: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    part = tl.program_id(2)
    shift = ((col % 2) * 4 + col // 2 % 4) * 4
    acc = tl.full((BM, BN), 0, tl.float32)
    for g in tl.static_range(SPLIT // 128):
        group = part * (SPLIT // 128) + g
        scale = tl.load(scales + group * N + col)
        zero = (tl.load(zeros + group * (N // 8) + col // 8) >> shift) & 15
        for sub in tl.static_range(128 // BK):
            k = group * 128 + sub * BK + tl.arange(0, BK)
            a = tl.load(x + row[:, None] * K + k[None, :], row[:, None] < m, 0)
            word = tl.load(weights + k[:, None] * (N // 8) + col[None, :] // 8)
            quant = ((word >> shift[None, :]) & 15) - zero[None, :]
            b = (quant.to(tl.float16) * scale[None, :]).to(tl.float16)
            acc = tl.dot(a, b, acc)
    tl.store(parts + (part * m + row[:, None]) * N + col[None, :], acc, row[:, None] < m)


@triton.jit
def _awq_merge(parts, out, elements, groups: tl.constexpr, RG: tl.constexpr, B: tl.constexpr):
    col = tl.program_id(0) * B + tl.arange(0, B)
    g = tl.arange(0, RG)
    off = g[:, None] * elements + col[None, :]
    v = tl.load(parts + off, (g[:, None] < groups) & (col[None, :] < elements), 0)
    tl.store(out + col, tl.sum(v, axis=0), col < elements)


def split_awq(x, q, s, z):
    m, k = x.shape
    n = q.shape[1] * 8
    split = 512
    assert k % split == 0 and n % 64 == 0 and x.is_contiguous()
    groups = k // split
    partial = torch.empty((groups, m, n), device=x.device, dtype=torch.float32)
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    _awq_partial[(triton.cdiv(m, 16), n // 64, groups)](
        x, q, s, z, partial, m, k, n, 16, 64, 32, split, num_warps=4, num_stages=1)
    _awq_merge[(triton.cdiv(m*n, 128),)](
        partial, out, m*n, groups, triton.next_power_of_2(groups), 128, num_warps=4)
    return out
