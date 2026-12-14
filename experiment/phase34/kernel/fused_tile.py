"""Asymmetric-AWQ GEMM directly from the SGLang source layout (no repack)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _gemm(x,q,s,z,y,M,K:tl.constexpr,N:tl.constexpr,
          BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    m=tl.program_id(0)*BM+tl.arange(0,BM)
    n=tl.program_id(1)*BN+tl.arange(0,BN)
    lane=(n%2)*16+((n//2)%4)*4
    acc=tl.full((BM,BN),0,tl.float32)
    for group in range(K//128):
        zero_word=tl.load(z+group*(N//8)+n//8)
        zero=(zero_word>>lane)&15
        scale=tl.load(s+group*N+n)
        for sub in tl.static_range(128//BK):
            k=group*128+sub*BK+tl.arange(0,BK)
            a=tl.load(x+m[:,None]*K+k[None,:],m[:,None]<M,0)
            word=tl.load(q+k[:,None]*(N//8)+n[None,:]//8)
            v=((word>>lane[None,:])&15)-zero[None,:]
            b=(v.to(tl.float16)*scale[None,:]).to(tl.float16)
            acc=tl.dot(a,b,acc)
    tl.store(y+m[:,None]*N+n[None,:],acc,m[:,None]<M)


def fused(x,q,s,z,bm,bn,bk,w):
    m,k=x.shape;n=q.shape[1]*8
    assert n%bn==0 and k%128==0 and x.is_contiguous()
    y=torch.empty((m,n),device=x.device,dtype=x.dtype)
    _gemm[(triton.cdiv(m,bm),n//bn)](x,q,s,z,y,m,k,n,bm,bn,bk,num_warps=w,num_stages=1)
    return y
